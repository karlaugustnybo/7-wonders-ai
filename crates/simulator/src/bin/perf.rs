//! Simulator speed benchmark with a correctness fingerprint.
//!
//! Runs a fixed suite of single-threaded workloads, reports the median of
//! several repeats, and hashes the outcomes (scores, ranks, decision counts) of
//! the first `FINGERPRINT_GAMES` games of each workload. A speed change is only
//! an optimization if every fingerprint still matches the baseline: a changed
//! fingerprint means game semantics (or RNG consumption) changed.
//!
//! Usage (see BENCHMARK.md):
//!     perf                      # full suite, compare to bench/perf-baseline.json
//!     perf --quick              # ~5x fewer games, for the inner loop
//!     perf --only rollout       # workloads whose name contains "rollout"
//!     perf --log                # append the run to bench/perf-history.jsonl
//!     perf --write-baseline     # make this run the new baseline

use std::fs;
use std::path::PathBuf;
use std::process::{Command, ExitCode};
use std::time::Instant;

use agents::{Agent, make_agent};
use clap::Parser;
use content::BaseContent;
use engine::actions::{PlayerAction, legal_actions_into};
use engine::rules::{advance, setup_with_leaders};
use engine::scoring::{final_ranks, final_score};
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{ExpansionSet, PlayerId, Seed};
use serde_json::{Value, json};
use simulator::{GameResult, play_game_with_leaders, seeded_random_agents};

/// Games per workload that feed the fingerprint. Fixed so quick and full runs
/// produce comparable fingerprints.
const FINGERPRINT_GAMES: u64 = 200;
const SCHEMA: u64 = 1;

#[derive(Parser, Debug)]
#[command(name = "perf", about = "7 Wonders simulator speed benchmark")]
struct Args {
    /// Run ~5x fewer games and 3 repeats (inner-loop mode).
    #[arg(long)]
    quick: bool,
    /// Only run workloads whose name contains this substring.
    #[arg(long)]
    only: Option<String>,
    /// Timed repeats per workload (median is reported). Default 5, quick 3.
    #[arg(long)]
    repeats: Option<usize>,
    /// Baseline to compare against.
    #[arg(long, default_value = "bench/perf-baseline.json")]
    baseline: PathBuf,
    /// Overwrite the baseline with this run (refused if fingerprints differ,
    /// unless --accept-semantics-change).
    #[arg(long)]
    write_baseline: bool,
    /// Allow --write-baseline when fingerprints changed (intentional rules fix).
    #[arg(long)]
    accept_semantics_change: bool,
    /// Append this run to bench/perf-history.jsonl.
    #[arg(long)]
    log: bool,
}

#[derive(Clone, Copy)]
enum Kind {
    /// Full games, every seat a seeded RandomAgent.
    Random,
    /// Full games, every seat the HeuristicAgent (legal-action + eval heavy).
    Heuristic,
    /// MCTS-shaped: clone one mid-game state, finish it with random play.
    Rollout,
}

struct Workload {
    name: &'static str,
    kind: Kind,
    players: u8,
    all_expansions: bool,
    games: u64,
}

const WORKLOADS: &[Workload] = &[
    Workload {
        name: "random/base/3p",
        kind: Kind::Random,
        players: 3,
        all_expansions: false,
        games: 10_000,
    },
    Workload {
        name: "random/base/7p",
        kind: Kind::Random,
        players: 7,
        all_expansions: false,
        games: 5_000,
    },
    Workload {
        name: "random/all/7p",
        kind: Kind::Random,
        players: 7,
        all_expansions: true,
        games: 3_000,
    },
    Workload {
        name: "heuristic/base/7p",
        kind: Kind::Heuristic,
        players: 7,
        all_expansions: false,
        games: 1_000,
    },
    Workload {
        name: "rollout/base/7p",
        kind: Kind::Rollout,
        players: 7,
        all_expansions: false,
        games: 5_000,
    },
];

struct Ctx {
    content: BaseContent,
}

impl Ctx {
    fn config(&self, w: &Workload) -> GameConfig {
        let mut config = GameConfig::standard(w.players);
        if w.all_expansions {
            config.expansions = ExpansionSet {
                leaders: true,
                cities: true,
                armada: true,
                edifice: true,
                babel: true,
                great_projects: true,
                // Kept off so the perf fingerprint stays comparable.
                expert_leaders: false,
                promos: false,
                additional_wonders: false,
            };
            config.starting_coins = 6;
        }
        config
    }

    fn play(&self, config: &GameConfig, seed: Seed, agents: &mut [Box<dyn Agent>]) -> GameResult {
        let c = &self.content;
        play_game_with_leaders(
            config.clone(),
            c.cards.clone(),
            c.wonders.clone(),
            c.leaders.clone(),
            c.edifice.clone(),
            c.babel.clone(),
            c.great_projects.clone(),
            seed,
            agents,
        )
        .expect("benchmark game failed")
    }

    fn setup(&self, config: &GameConfig, seed: Seed) -> GameState {
        let c = &self.content;
        setup_with_leaders(
            config.clone(),
            c.cards.clone(),
            c.wonders.clone(),
            c.leaders.clone(),
            c.edifice.clone(),
            c.babel.clone(),
            c.great_projects.clone(),
            seed,
        )
        .expect("setup failed")
    }
}

/// Drive a base-game state forward with the given agents until it ends or
/// `max_steps` joint actions have been applied. Returns decisions made.
fn drive(state: &mut GameState, agents: &mut [Box<dyn Agent>], max_steps: usize) -> u64 {
    let n = state.num_players();
    let mut decisions = 0;
    let mut legal = Vec::new();
    let mut joint = Vec::with_capacity(n);
    for _ in 0..max_steps {
        if !matches!(
            state.phase,
            GamePhase::Drafting { .. } | GamePhase::DiscardBuild { .. }
        ) {
            break;
        }
        joint.clear();
        for (p, agent) in agents.iter_mut().enumerate().take(n) {
            legal_actions_into(state, p as PlayerId, &mut legal);
            // A seat with nothing to do this step sits it out.
            if legal.is_empty() {
                continue;
            }
            joint.push(PlayerAction {
                player: p as PlayerId,
                action: agent.choose(state, p as PlayerId, &legal),
            });
            decisions += 1;
        }
        if advance(state, &joint).expect("advance failed") {
            break;
        }
    }
    decisions
}

/// FNV-1a, so fingerprints are stable across Rust versions and platforms.
struct Fnv(u64);
impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf2_9ce4_8422_2325)
    }
    fn bytes(&mut self, b: &[u8]) {
        for &x in b {
            self.0 ^= x as u64;
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
    fn outcome(&mut self, scores: &[i16], ranks: &[u8], decisions: u64) {
        for s in scores {
            self.bytes(&s.to_le_bytes());
        }
        self.bytes(ranks);
        self.bytes(&decisions.to_le_bytes());
    }
}

/// Run a workload once. Returns (decisions, fingerprint over the first
/// FINGERPRINT_GAMES games).
fn run_once(ctx: &Ctx, w: &Workload, games: u64) -> (u64, u64) {
    let config = ctx.config(w);
    let mut fp = Fnv::new();
    let mut decisions = 0u64;
    match w.kind {
        Kind::Random | Kind::Heuristic => {
            for g in 0..games {
                let seed = Seed(1_000_003u64.wrapping_mul(g + 1));
                let mut agents: Vec<Box<dyn Agent>> = match w.kind {
                    Kind::Random => seeded_random_agents(seed, w.players),
                    _ => (0..w.players).map(|_| make_agent("heuristic", 0)).collect(),
                };
                let r = ctx.play(&config, seed, &mut agents);
                decisions += r.decisions;
                if g < FINGERPRINT_GAMES {
                    fp.outcome(&r.scores, &r.ranks, r.decisions);
                }
            }
        }
        Kind::Rollout => {
            // Root: a fixed deal advanced 8 turns into Age I by random play.
            // Root construction is part of the timing but negligible.
            let mut root = ctx.setup(&config, Seed(424_242));
            let mut opening = seeded_random_agents(Seed(7), w.players);
            drive(&mut root, &mut opening, 8);
            for g in 0..games {
                let mut state = root.clone();
                let mut agents = seeded_random_agents(Seed(g + 1), w.players);
                let d = drive(&mut state, &mut agents, usize::MAX);
                decisions += d;
                if g < FINGERPRINT_GAMES {
                    let n = state.num_players();
                    let scores: Vec<i16> =
                        (0..n).map(|p| final_score(&state, p as PlayerId)).collect();
                    fp.outcome(&scores, &final_ranks(&state), d);
                }
            }
        }
    }
    (decisions, fp.0)
}

fn median(xs: &mut [f64]) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let m = xs.len() / 2;
    if xs.len() % 2 == 1 {
        xs[m]
    } else {
        (xs[m - 1] + xs[m]) / 2.0
    }
}

fn git(args: &[&str]) -> String {
    Command::new("git")
        .args(args)
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn main() -> ExitCode {
    let args = Args::parse();
    let repeats = args
        .repeats
        .unwrap_or(if args.quick { 3 } else { 5 })
        .max(1);
    let ctx = Ctx {
        content: BaseContent::build(),
    };
    let baseline: Option<Value> = fs::read_to_string(&args.baseline)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok());

    println!(
        "perf — {} mode, {} repeats, single thread{}",
        if args.quick { "quick" } else { "full" },
        repeats,
        if baseline.is_some() {
            format!(", baseline {}", args.baseline.display())
        } else {
            String::new()
        }
    );
    println!(
        "{:<20} {:>7} {:>11} {:>12} {:>7} {:>9}  fingerprint",
        "workload", "games", "games/s", "decisions/s", "spread", "vs base"
    );

    let mut results = serde_json::Map::new();
    let mut fingerprint_changed = false;
    for w in WORKLOADS {
        if args
            .only
            .as_ref()
            .is_some_and(|f| !w.name.contains(f.as_str()))
        {
            continue;
        }
        let games = if args.quick {
            (w.games / 5).max(FINGERPRINT_GAMES)
        } else {
            w.games
        };
        let mut times = Vec::with_capacity(repeats);
        let mut first: Option<(u64, u64)> = None;
        for _ in 0..repeats {
            let t = Instant::now();
            let out = run_once(&ctx, w, games);
            times.push(t.elapsed().as_secs_f64());
            match first {
                None => first = Some(out),
                Some(f) => assert_eq!(f, out, "{}: nondeterministic across repeats", w.name),
            }
        }
        let (decisions, fp) = first.unwrap();
        let min = times.iter().cloned().fold(f64::INFINITY, f64::min);
        let max = times.iter().cloned().fold(0.0, f64::max);
        let med = median(&mut times);
        let gps = games as f64 / med;
        let fp_hex = format!("{fp:016x}");

        let base = baseline.as_ref().and_then(|b| b["workloads"].get(w.name));
        let vs = base
            .and_then(|b| b["games_per_sec"].as_f64())
            .map(|b| format!("{:+.1}%", (gps / b - 1.0) * 100.0))
            .unwrap_or_else(|| "-".into());
        let fp_status = match base.and_then(|b| b["fingerprint"].as_str()) {
            None => "",
            Some(b) if b == fp_hex => " ok",
            Some(_) => {
                fingerprint_changed = true;
                " CHANGED"
            }
        };
        println!(
            "{:<20} {:>7} {:>11.1} {:>12.0} {:>6.1}% {:>9}  {}{}",
            w.name,
            games,
            gps,
            decisions as f64 / med,
            (max - min) / med * 100.0,
            vs,
            fp_hex,
            fp_status
        );
        results.insert(
            w.name.to_string(),
            json!({
                "games": games,
                "decisions": decisions,
                "median_secs": med,
                "min_secs": min,
                "max_secs": max,
                "games_per_sec": gps,
                "decisions_per_sec": decisions as f64 / med,
                "fingerprint": fp_hex,
            }),
        );
    }

    let run = json!({
        "schema": SCHEMA,
        "commit": git(&["rev-parse", "--short", "HEAD"]),
        "dirty": !git(&["status", "--porcelain", "--untracked-files=no"]).is_empty(),
        "unix_time": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        "quick": args.quick,
        "repeats": repeats,
        "workloads": results,
    });

    if fingerprint_changed {
        println!();
        println!("FINGERPRINT CHANGED: game outcomes differ from the baseline.");
        println!("This is a semantics change, not an optimization. Revert it, or if it is");
        println!("an intentional rules fix, verify it and rerun with");
        println!("--write-baseline --accept-semantics-change.");
    }

    if args.log {
        let line = serde_json::to_string(&run).unwrap() + "\n";
        let path = "bench/perf-history.jsonl";
        let mut prev = fs::read_to_string(path).unwrap_or_default();
        prev.push_str(&line);
        fs::write(path, prev).expect("write history");
        println!("appended to {path}");
    }
    if args.write_baseline {
        if fingerprint_changed && !args.accept_semantics_change {
            eprintln!("refusing to write baseline: fingerprints changed");
            return ExitCode::FAILURE;
        }
        if args.quick || args.only.is_some() {
            eprintln!("refusing to write baseline from a --quick or --only run");
            return ExitCode::FAILURE;
        }
        fs::write(
            &args.baseline,
            serde_json::to_string_pretty(&run).unwrap() + "\n",
        )
        .expect("write baseline");
        println!("wrote baseline {}", args.baseline.display());
    }

    if fingerprint_changed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
