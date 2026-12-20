//! Differential test: the legal-move generator must return exactly what the
//! frozen pre-speedup copy in `engine::reference` returns (the same actions,
//! payments and order) on every position of many games, in every phase.
//!
//! Games mix random and heuristic seats over every player count, both board
//! sides and the expansions, and each position is also checked with every
//! seat's treasury redrawn, so rich seats exercise many payment splits.
//! `LEGAL_DIFF_GAMES` raises the game count for a longer run in release.

use agents::{Agent, make_agent};
use content::BaseContent;
use engine::actions::{
    LeaderPlayerAction, PlayerAction, leader_legal_actions, legal_actions_into,
};
use engine::reference;
use engine::rng::RngState;
use engine::rules::{advance, advance_leader_recruitment, setup_with_leaders};
use engine::state::{GameConfig, GamePhase, GameState, WonderSidePolicy};
use engine::types::{ExpansionSet, PlayerId, Seed};

#[test]
fn legal_moves_match_the_reference() {
    let games: u64 = std::env::var("LEGAL_DIFF_GAMES")
        .ok()
        .map(|g| g.parse().expect("LEGAL_DIFF_GAMES is a count"))
        .unwrap_or(600);
    let content = BaseContent::build();
    let mut positions = 0u64;
    let mut seat_checks = 0u64;
    for game in 0..games {
        let (state, mut agents) = deal(&content, game);
        let (p, s) = play_and_compare(state, &mut agents, game);
        positions += p;
        seat_checks += s;
    }
    // Guard against a driver that silently stops early.
    assert!(positions > games * 15, "only {positions} positions checked");
    eprintln!("{games} games, {positions} positions, {seat_checks} seat checks");
}

/// Game `game`'s configuration, deal and seats, varied by its index.
fn deal(content: &BaseContent, game: u64) -> (GameState, Vec<Box<dyn Agent>>) {
    let players = 3 + (game % 5) as u8;
    let mut config = GameConfig::standard(players);
    config.wonder_sides = match game % 3 {
        0 => WonderSidePolicy::Day,
        1 => WonderSidePolicy::Night,
        _ => WonderSidePolicy::Random,
    };
    // Every other game plays the expansions, half of those with the promos.
    if game % 2 == 1 {
        config.expansions = ExpansionSet {
            leaders: true,
            cities: true,
            armada: true,
            edifice: true,
            babel: true,
            great_projects: true,
            promos: game % 4 == 1,
        };
        config.starting_coins = 6;
    }
    let seed = Seed(0x5eed_0000 + game);
    let state = setup_with_leaders(
        config,
        content.cards.clone(),
        content.wonders.clone(),
        content.leaders.clone(),
        content.edifice.clone(),
        content.babel.clone(),
        content.great_projects.clone(),
        seed,
    )
    .expect("setup");
    // Heuristic seats build far more than random ones, so cities grow the
    // production and powers that make payments interesting.
    let agents = (0..players)
        .map(|seat| {
            let name = if (game + seat as u64) % 3 == 0 {
                "heuristic"
            } else {
                "random"
            };
            make_agent(name, seed.0 * 31 + seat as u64)
        })
        .collect();
    (state, agents)
}

/// Play `state` out, comparing both generators on every position (and on a
/// copy with redrawn treasuries) before each step. Returns the positions
/// and seat lists compared.
fn play_and_compare(
    mut state: GameState,
    agents: &mut [Box<dyn Agent>],
    game: u64,
) -> (u64, u64) {
    let n = state.num_players();
    let mut rng = RngState::from_seed(game ^ 0xc0ffee);
    let mut positions = 0;
    let mut seat_checks = 0;
    let mut legal = Vec::new();
    // A game is at most a few hundred steps; the bound catches a stuck loop.
    for _ in 0..1_000 {
        positions += 1;
        let mut rich = state.clone();
        for seat in 0..n {
            rich.player_mut(seat as PlayerId).coins = rng.range(40) as u16;
        }
        seat_checks += compare(&state, game) + compare(&rich, game);
        if state.phase.is_leader_phase() {
            let mut joint = Vec::with_capacity(n);
            for (p, agent) in agents.iter_mut().enumerate() {
                let legal = leader_legal_actions(&state, p as PlayerId);
                if legal.is_empty() {
                    continue;
                }
                let action = agent.choose_leader_action(&state, p as PlayerId, &legal);
                joint.push(LeaderPlayerAction {
                    player: p as PlayerId,
                    action,
                });
            }
            advance_leader_recruitment(&mut state, &joint).expect("leader step");
            continue;
        }
        if matches!(state.phase, GamePhase::GameOver) {
            return (positions, seat_checks);
        }
        let mut joint = Vec::with_capacity(n);
        for (p, agent) in agents.iter_mut().enumerate() {
            legal_actions_into(&state, p as PlayerId, &mut legal);
            if legal.is_empty() {
                continue;
            }
            let action = agent.choose(&state, p as PlayerId, &legal);
            joint.push(PlayerAction {
                player: p as PlayerId,
                action,
            });
        }
        if advance(&mut state, &joint).expect("step") {
            return (positions, seat_checks);
        }
    }
    panic!("game {game} did not end");
}

/// Compare both generators for every seat of `state`; returns the seats.
fn compare(state: &GameState, game: u64) -> u64 {
    let n = state.num_players();
    let (mut new, mut old) = (Vec::new(), Vec::new());
    for seat in 0..n as PlayerId {
        if state.phase.is_leader_phase() {
            assert_eq!(
                leader_legal_actions(state, seat),
                reference::leader_legal_actions(state, seat),
                "game {game}, seat {seat}, phase {:?}: leader actions differ",
                state.phase
            );
            continue;
        }
        legal_actions_into(state, seat, &mut new);
        reference::legal_actions_into(state, seat, &mut old);
        if new != old {
            let first = new.iter().zip(&old).position(|(a, b)| a != b);
            panic!(
                "game {game}, seat {seat}, phase {:?}: {} actions vs {} in the reference; \
                 first difference at {first:?}: {:?} vs {:?}",
                state.phase,
                new.len(),
                old.len(),
                first.map(|i| &new[i]),
                first.map(|i| &old[i]),
            );
        }
    }
    n as u64
}
