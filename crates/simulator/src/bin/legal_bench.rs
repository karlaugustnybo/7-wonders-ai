//! Legal-move generation in isolation: time `legal_actions_into` for every
//! seat of a fixed set of positions, and hash what it returns.
//!
//! The positions come from random-agent games with fixed seeds, so every
//! build times the same work. The checksum covers every action in order: two
//! builds that print the same checksum generated identical move lists.
//!
//! Each pass also times the frozen generator in `engine::reference`, in the
//! same process and alternating with the current one, so the speedup is
//! measured on equal footing (same warm-up, same machine load).
//!
//!     legal_bench                 # all groups, 5 repeats
//!     legal_bench --repeats 50    # longer, for a sampling profiler

use std::hash::{DefaultHasher, Hash, Hasher};
use std::time::Instant;

use clap::Parser;
use content::BaseContent;
use engine::actions::{Action, legal_actions_into};
use engine::rules::setup_with_leaders;
use engine::state::{GameConfig, GameState, WonderSidePolicy};
use engine::types::{ExpansionSet, PlayerId, Seed};
use simulator::{seeded_random_agents, visited_states};

#[derive(Parser, Debug)]
#[command(name = "legal_bench", about = "Time legal-move generation")]
struct Args {
    /// Timed passes over every position (median is reported).
    #[arg(long, default_value_t = 5)]
    repeats: usize,
    /// Games sampled per group.
    #[arg(long, default_value_t = 60)]
    games: u64,
    /// Run only the group with this name (e.g. all/7p/random), to profile it.
    #[arg(long)]
    group: Option<String>,
}

struct Group {
    name: &'static str,
    players: u8,
    sides: WonderSidePolicy,
    all_expansions: bool,
}

const GROUPS: &[Group] = &[
    Group {
        name: "base/3p/day",
        players: 3,
        sides: WonderSidePolicy::Day,
        all_expansions: false,
    },
    Group {
        name: "base/4p/random",
        players: 4,
        sides: WonderSidePolicy::Random,
        all_expansions: false,
    },
    Group {
        name: "base/5p/night",
        players: 5,
        sides: WonderSidePolicy::Night,
        all_expansions: false,
    },
    Group {
        name: "base/7p/day",
        players: 7,
        sides: WonderSidePolicy::Day,
        all_expansions: false,
    },
    Group {
        name: "all/7p/random",
        players: 7,
        sides: WonderSidePolicy::Random,
        all_expansions: true,
    },
];

fn main() {
    let args = Args::parse();
    assert!(args.repeats > 0, "--repeats must be positive");
    let content = BaseContent::build();
    println!(
        "{:<16} {:>7} {:>9} {:>11} {:>10} {:>10} {:>8}  checksum",
        "group", "states", "calls", "actions", "ns/call", "ref ns", "speedup"
    );
    let mut total_secs = 0.0;
    let mut total_reference_secs = 0.0;
    let mut total_calls = 0u64;
    let mut total_hash = DefaultHasher::new();
    let selected = GROUPS
        .iter()
        .filter(|group| args.group.as_ref().is_none_or(|name| name == group.name));
    for group in selected {
        let states = sample(&content, group, args.games);
        let calls: u64 = states.iter().map(|s| s.num_players() as u64).sum();
        let (actions, hash) = checksum(&states, legal_actions_into);
        let reference = checksum(&states, engine::reference::legal_actions_into);
        assert_eq!(
            (actions, hash),
            reference,
            "{}: differs from the reference",
            group.name
        );
        let (secs, reference_secs) = time(&states, args.repeats);
        println!(
            "{:<16} {:>7} {:>9} {:>11} {:>10.1} {:>10.1} {:>7.2}x  {hash:016x}",
            group.name,
            states.len(),
            calls,
            actions,
            secs * 1e9 / calls as f64,
            reference_secs * 1e9 / calls as f64,
            reference_secs / secs
        );
        total_secs += secs;
        total_reference_secs += reference_secs;
        total_calls += calls;
        hash.hash(&mut total_hash);
    }
    println!(
        "{:<16} {:>7} {:>9} {:>11} {:>10.1} {:>10.1} {:>7.2}x  {:016x}",
        "total",
        "",
        total_calls,
        "",
        total_secs * 1e9 / total_calls as f64,
        total_reference_secs * 1e9 / total_calls as f64,
        total_reference_secs / total_secs,
        total_hash.finish()
    );
}

/// Every position visited by `games` random-agent games of `group`.
fn sample(content: &BaseContent, group: &Group, games: u64) -> Vec<GameState> {
    let mut config = GameConfig::standard(group.players);
    config.wonder_sides = group.sides;
    if group.all_expansions {
        config.expansions = ExpansionSet {
            leaders: true,
            cities: true,
            armada: true,
            edifice: true,
            babel: true,
            great_projects: true,
            promos: true,
        };
        config.starting_coins = 6;
    }
    let mut states = Vec::new();
    for game in 0..games {
        let seed = Seed(9_000_011u64.wrapping_mul(game + 1));
        let state = setup_with_leaders(
            config.clone(),
            content.cards.clone(),
            content.wonders.clone(),
            content.leaders.clone(),
            content.edifice.clone(),
            content.babel.clone(),
            content.great_projects.clone(),
            seed,
        )
        .expect("setup failed");
        let mut agents = seeded_random_agents(seed, group.players);
        states.extend(visited_states(state, &mut agents, 10_000).expect("game failed"));
    }
    states
}

/// A legal-move generator: the current one or the frozen reference.
type Generator = fn(&GameState, PlayerId, &mut Vec<Action>);

/// Number of actions generated over every seat of `states`, and a hash of
/// all of them in order.
fn checksum(states: &[GameState], generate: Generator) -> (u64, u64) {
    let mut hasher = DefaultHasher::new();
    let mut legal = Vec::new();
    let mut actions = 0u64;
    for state in states {
        for seat in 0..state.num_players() {
            generate(state, seat as PlayerId, &mut legal);
            actions += legal.len() as u64;
            legal.hash(&mut hasher);
        }
    }
    (actions, hasher.finish())
}

/// Median seconds of one pass over every seat of `states`, for the current
/// generator and the reference, the two passes alternating.
fn time(states: &[GameState], repeats: usize) -> (f64, f64) {
    let mut secs = Vec::with_capacity(repeats);
    let mut reference_secs = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        secs.push(pass(states, legal_actions_into));
        reference_secs.push(pass(states, engine::reference::legal_actions_into));
    }
    (median(&mut secs), median(&mut reference_secs))
}

/// Seconds to generate every seat's moves in `states` once.
fn pass(states: &[GameState], generate: Generator) -> f64 {
    let mut legal = Vec::new();
    let start = Instant::now();
    for state in states {
        for seat in 0..state.num_players() {
            generate(state, seat as PlayerId, &mut legal);
            std::hint::black_box(&legal);
        }
    }
    start.elapsed().as_secs_f64()
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}
