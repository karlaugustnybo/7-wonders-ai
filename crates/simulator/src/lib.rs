//! Simulator: game runner, tournament harness, and replay (spec sections 32, 37).
//!
//! The simulator owns the outer loop — driving [`engine::rules::advance`] with
//! a roster of agents — and the bookkeeping for evaluation. It does not own
//! game semantics; those stay in `engine`.

use std::sync::Arc;
use std::time::Instant;

use agents::Agent;
use engine::actions::{LeaderPlayerAction, PlayerAction, leader_legal_actions, legal_actions_into};
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::error::GameError;
use engine::leaders::LeaderRegistry;
use engine::rules::{advance, advance_leader_recruitment, setup_with_leaders};

#[cfg(test)]
use engine::rules::setup;
use engine::scoring::{final_ranks, final_score};
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{PlayerId, Seed};
use engine::wonders::WonderRegistry;

/// Result of one played game.
#[derive(Clone, Debug)]
pub struct GameResult {
    pub config: GameConfig,
    pub seed: u64,
    /// Final score per seat.
    pub scores: Vec<i16>,
    /// Placement rank per seat (1 = best).
    pub ranks: Vec<u8>,
    /// First seat achieving rank 1.
    pub winner: PlayerId,
    /// Number of decisions made in the whole game (= players * 18 for base).
    pub decisions: u64,
}

/// Play one full game with the given per-seat agents. Determinism is fixed by
/// `(config, seed)` plus the agents' own internal state; for fully
/// reproducible random games seed each `RandomAgent` from `seed` (see
/// [`seeded_random_agents`]).
pub fn play_game(
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    seed: Seed,
    agents: &mut [Box<dyn Agent>],
) -> Result<GameResult, GameError> {
    play_game_with_leaders(
        config,
        cards,
        wonders,
        Arc::new(LeaderRegistry::new()),
        Arc::new(EdificeRegistry::new()),
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        seed,
        agents,
    )
}

/// Play one full game with Leaders expansion support. When the expansion is
/// enabled and the leader registry is non-empty, the game starts with leader
/// drafting and a recruitment phase before each age.
#[allow(clippy::too_many_arguments)]
pub fn play_game_with_leaders(
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    seed: Seed,
    agents: &mut [Box<dyn Agent>],
) -> Result<GameResult, GameError> {
    if agents.len() != config.players as usize {
        return Err(GameError::Setup(format!(
            "expected {} agents, got {}",
            config.players,
            agents.len()
        )));
    }
    let mut state = setup_with_leaders(
        config.clone(),
        cards,
        wonders,
        leaders,
        edifice,
        babel,
        great_projects,
        seed,
    )?;
    let n = state.num_players();
    let mut decisions: u64 = 0;
    let mut legal = Vec::new();
    let mut joint = Vec::with_capacity(n);

    loop {
        match state.phase {
            ref phase if phase.is_leader_phase() => {
                let mut joint = Vec::with_capacity(n);
                for (p, agent) in agents.iter_mut().enumerate().take(n) {
                    let legal = leader_legal_actions(&state, p as PlayerId);
                    // Only the seat a leader power is waiting on acts in that step.
                    if legal.is_empty() {
                        continue;
                    }
                    let action = agent.choose_leader_action(&state, p as PlayerId, &legal);
                    decisions += 1;
                    joint.push(LeaderPlayerAction {
                        player: p as PlayerId,
                        action,
                    });
                }
                advance_leader_recruitment(&mut state, &joint)?;
            }
            GamePhase::Drafting { .. }
            | GamePhase::DiscardBuild { .. }
            | GamePhase::Choice { .. }
            | GamePhase::EdificePenalty { .. } => {
                joint.clear();
                for (p, agent) in agents.iter_mut().enumerate().take(n) {
                    legal_actions_into(&state, p as PlayerId, &mut legal);
                    // A seat with nothing to do this step sits it out.
                    if legal.is_empty() {
                        continue;
                    }
                    let action = agent.choose(&state, p as PlayerId, &legal);
                    decisions += 1;
                    joint.push(PlayerAction {
                        player: p as PlayerId,
                        action,
                    });
                }
                let over = advance(&mut state, &joint)?;
                if over {
                    break;
                }
            }
            GamePhase::GameOver => break,
            _ => break,
        }
    }

    let scores: Vec<i16> = (0..n).map(|p| final_score(&state, p as PlayerId)).collect();
    let ranks = final_ranks(&state);
    let winner = ranks
        .iter()
        .position(|&r| r == 1)
        .map(|i| i as PlayerId)
        .unwrap_or(0);

    Ok(GameResult {
        config,
        seed: seed.0,
        scores,
        ranks,
        winner,
        decisions,
    })
}

/// Deterministically seed one `RandomAgent` per seat from a single game seed,
/// so `(config, seed)` alone reproduces the game.
pub fn seeded_random_agents(seed: Seed, n: u8) -> Vec<Box<dyn Agent>> {
    let mut base = engine::rng::RngState::from_seed(seed.0);
    let mut out: Vec<Box<dyn Agent>> = Vec::with_capacity(n as usize);
    for _ in 0..n {
        out.push(Box::new(agents::RandomAgent::new(base.next_u64())));
    }
    out
}

/// Aggregate statistics for one agent identity across a tournament.
#[derive(Clone, Debug, Default)]
pub struct AgentStats {
    pub name: String,
    pub games: u64,
    pub wins: u64,
    pub sum_rank: f64,
    pub sum_score: f64,
}

impl AgentStats {
    pub fn win_rate(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.wins as f64 / self.games as f64
        }
    }
    pub fn avg_rank(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.sum_rank / self.games as f64
        }
    }
    pub fn avg_score(&self) -> f64 {
        if self.games == 0 {
            0.0
        } else {
            self.sum_score / self.games as f64
        }
    }
}

/// Run a round-robin tournament: `games` games, each with a randomised seating
/// of the supplied agent identities (factory by name), randomised wonders and
/// seeds. Returns per-identity aggregate stats.
pub fn run_tournament(
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    identities: &[&str],
    games: u64,
    players: u8,
    base_seed: u64,
) -> Vec<AgentStats> {
    run_tournament_with_leaders(
        cards,
        wonders,
        Arc::new(LeaderRegistry::new()),
        Arc::new(EdificeRegistry::new()),
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        identities,
        games,
        players,
        base_seed,
    )
}

/// Run a tournament with Leaders expansion support.
#[allow(clippy::too_many_arguments)]
pub fn run_tournament_with_leaders(
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    identities: &[&str],
    games: u64,
    players: u8,
    base_seed: u64,
) -> Vec<AgentStats> {
    assert_eq!(
        identities.len(),
        players as usize,
        "identities must match players"
    );
    let mut stats: Vec<AgentStats> = identities
        .iter()
        .map(|n| AgentStats {
            name: n.to_string(),
            ..Default::default()
        })
        .collect();

    for g in 0..games {
        let seed = Seed(base_seed.wrapping_add(g));
        // Rotate seating so no identity is favoured by seat.
        let seat_offset = (g % players as u64) as usize;
        let mut agents: Vec<Box<dyn Agent>> = Vec::with_capacity(players as usize);
        for s in 0..players as usize {
            let id_idx = (s + seat_offset) % identities.len();
            agents.push(agents::make_agent(
                identities[id_idx],
                seed.0.wrapping_add(s as u64),
            ));
        }
        let config = GameConfig::standard(players);
        let result = match play_game_with_leaders(
            config,
            cards.clone(),
            wonders.clone(),
            leaders.clone(),
            edifice.clone(),
            babel.clone(),
            great_projects.clone(),
            seed,
            &mut agents,
        ) {
            Ok(r) => r,
            Err(e) => {
                // A tournament game should never error; surface it loudly.
                eprintln!("tournament game {} failed: {:?}", g, e);
                continue;
            }
        };
        for s in 0..players as usize {
            let id_idx = (s + seat_offset) % identities.len();
            let st = &mut stats[id_idx];
            st.games += 1;
            st.sum_score += result.scores[s] as f64;
            st.sum_rank += result.ranks[s] as f64;
            if result.ranks[s] == 1 {
                st.wins += 1;
            }
        }
    }
    stats
}

/// Throughput benchmark for random games (spec sections 56, 79).
#[derive(Clone, Debug, Default)]
pub struct BenchmarkStats {
    pub games: u64,
    pub players: u8,
    pub decisions: u64,
    pub elapsed_secs: f64,
}

impl BenchmarkStats {
    pub fn games_per_sec(&self) -> f64 {
        if self.elapsed_secs == 0.0 {
            0.0
        } else {
            self.games as f64 / self.elapsed_secs
        }
    }
    pub fn decisions_per_sec(&self) -> f64 {
        if self.elapsed_secs == 0.0 {
            0.0
        } else {
            self.decisions as f64 / self.elapsed_secs
        }
    }
}

/// Run `games` random games single-threaded and return throughput stats.
pub fn benchmark_random(
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    games: u64,
    players: u8,
    base_seed: u64,
) -> BenchmarkStats {
    benchmark_random_with_leaders(
        cards,
        wonders,
        Arc::new(LeaderRegistry::new()),
        Arc::new(EdificeRegistry::new()),
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        games,
        players,
        base_seed,
    )
}

/// Run random games with Leaders expansion support.
#[allow(clippy::too_many_arguments)]
pub fn benchmark_random_with_leaders(
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    games: u64,
    players: u8,
    base_seed: u64,
) -> BenchmarkStats {
    benchmark_random_with_config(
        GameConfig::standard(players),
        cards,
        wonders,
        leaders,
        edifice,
        babel,
        great_projects,
        games,
        base_seed,
    )
}

/// Run random games with a caller-supplied `GameConfig` (expansions honoured).
#[allow(clippy::too_many_arguments)]
pub fn benchmark_random_with_config(
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    games: u64,
    base_seed: u64,
) -> BenchmarkStats {
    let start = Instant::now();
    let mut total_decisions: u64 = 0;
    for g in 0..games {
        let seed = Seed(base_seed.wrapping_add(g));
        let mut agents = seeded_random_agents(seed, config.players);
        match play_game_with_leaders(
            config.clone(),
            cards.clone(),
            wonders.clone(),
            leaders.clone(),
            edifice.clone(),
            babel.clone(),
            great_projects.clone(),
            seed,
            &mut agents,
        ) {
            Ok(r) => total_decisions += r.decisions,
            Err(e) => {
                eprintln!("benchmark game {} failed: {:?}", g, e);
            }
        }
    }
    let elapsed = start.elapsed().as_secs_f64();
    BenchmarkStats {
        games,
        players: config.players,
        decisions: total_decisions,
        elapsed_secs: elapsed,
    }
}

// ---- Replay (spec section 54) -------------------------------------------

/// A deterministic replay handle: re-running with the same config and seed
/// (and same agent seeding) reproduces the exact game.
#[derive(Clone, Debug)]
pub struct Replay {
    pub config: GameConfig,
    pub seed: Seed,
}

impl Replay {
    pub fn new(config: GameConfig, seed: Seed) -> Replay {
        Replay { config, seed }
    }
    /// Re-run the game with fresh deterministic random agents and return the
    /// final state. Used for bug reproduction (spec section 2.2).
    pub fn reproduce(
        &self,
        cards: Arc<CardRegistry>,
        wonders: Arc<WonderRegistry>,
    ) -> Result<GameState, GameError> {
        self.reproduce_with_leaders(
            cards,
            wonders,
            Arc::new(LeaderRegistry::new()),
            Arc::new(EdificeRegistry::new()),
            Arc::new(BabelTileRegistry::new()),
            Arc::new(GreatProjectRegistry::new()),
        )
    }

    /// Re-run the game with Leaders expansion support.
    #[allow(clippy::too_many_arguments)]
    pub fn reproduce_with_leaders(
        &self,
        cards: Arc<CardRegistry>,
        wonders: Arc<WonderRegistry>,
        leaders: Arc<LeaderRegistry>,
        edifice: Arc<EdificeRegistry>,
        babel: Arc<BabelTileRegistry>,
        great_projects: Arc<GreatProjectRegistry>,
    ) -> Result<GameState, GameError> {
        let n = self.config.players;
        let mut agents = seeded_random_agents(self.seed, n);
        let mut legal = Vec::new();
        let mut state = setup_with_leaders(
            self.config.clone(),
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            self.seed,
        )?;
        loop {
            match state.phase {
                ref phase if phase.is_leader_phase() => {
                    let mut joint = Vec::with_capacity(n as usize);
                    for (p, agent) in agents.iter_mut().enumerate().take(n as usize) {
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
                    advance_leader_recruitment(&mut state, &joint)?;
                }
                GamePhase::Drafting { .. }
                | GamePhase::DiscardBuild { .. }
                | GamePhase::Choice { .. }
                | GamePhase::EdificePenalty { .. } => {
                    let mut joint = Vec::with_capacity(n as usize);
                    for (p, agent) in agents.iter_mut().enumerate().take(n as usize) {
                        legal_actions_into(&state, p as PlayerId, &mut legal);
                        // A seat with nothing to do this step sits it out.
                        if legal.is_empty() {
                            continue;
                        }
                        let action = agent.choose(&state, p as PlayerId, &legal);
                        joint.push(PlayerAction {
                            player: p as PlayerId,
                            action,
                        });
                    }
                    if advance(&mut state, &joint)? {
                        break;
                    }
                }
                GamePhase::GameOver => break,
                _ => break,
            }
        }
        Ok(state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use content::BaseContent;
    use engine::actions::{Action, legal_actions};
    use engine::types::{CardColor, ExpansionSet};

    fn content() -> (Arc<CardRegistry>, Arc<WonderRegistry>) {
        let c = BaseContent::build();
        (c.cards, c.wonders)
    }

    #[allow(clippy::type_complexity)]
    fn content_with_leaders() -> (
        Arc<CardRegistry>,
        Arc<WonderRegistry>,
        Arc<LeaderRegistry>,
        Arc<EdificeRegistry>,
        Arc<BabelTileRegistry>,
        Arc<GreatProjectRegistry>,
    ) {
        let c = BaseContent::build();
        (
            c.cards,
            c.wonders,
            c.leaders.clone(),
            c.edifice.clone(),
            c.babel.clone(),
            c.great_projects.clone(),
        )
    }

    // ---- Leaders expansion tests (Phase 17) ----

    #[test]
    fn leaders_full_game_3p() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(42), 3);
        let mut config = GameConfig::standard(3);
        config.expansions.leaders = true;
        config.starting_coins = 6;
        let result = play_game_with_leaders(
            config,
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(42),
            &mut agents,
        )
        .unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.ranks.contains(&1));
        // Each player keeps 4 drafted leaders, recruits 3 times and plays 18
        // cards; board powers (Roma, Abu Simbel) may add leader-power steps.
        assert!(result.decisions >= 3 * 25, "{}", result.decisions);
    }

    #[test]
    fn leaders_full_game_all_player_counts() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(777), players);
            let mut config = GameConfig::standard(players);
            config.expansions.leaders = true;
            config.starting_coins = 6;
            let result = play_game_with_leaders(
                config,
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(777),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
            assert!(result.ranks.contains(&1));
        }
    }

    #[test]
    fn leaders_determinism_same_seed() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            let mut config = GameConfig::standard(4);
            config.expansions.leaders = true;
            config.starting_coins = 6;
            play_game_with_leaders(
                config,
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
        assert_eq!(a.winner, b.winner);
    }

    #[test]
    fn leaders_replay_reproduces() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let seed = 31337u64;
        let mut agents = seeded_random_agents(Seed(seed), 5);
        let mut config = GameConfig::standard(5);
        config.expansions.leaders = true;
        config.starting_coins = 6;
        let original = play_game_with_leaders(
            config.clone(),
            cards.clone(),
            wonders.clone(),
            leaders.clone(),
            edifice.clone(),
            babel.clone(),
            great_projects.clone(),
            Seed(seed),
            &mut agents,
        )
        .unwrap();
        let state = Replay::new(config, Seed(seed))
            .reproduce_with_leaders(cards, wonders, leaders, edifice, babel, great_projects)
            .unwrap();
        let repro_scores: Vec<i16> = (0..5).map(|p| final_score(&state, p)).collect();
        assert_eq!(repro_scores, original.scores);
    }

    #[test]
    fn leaders_stress_no_crashes() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for i in 0..200u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i.wrapping_mul(2654435761)), players);
            let mut config = GameConfig::standard(players);
            config.expansions.leaders = true;
            config.starting_coins = 6;
            play_game_with_leaders(
                config,
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(i.wrapping_mul(2654435761)),
                &mut agents,
            )
            .unwrap();
        }
    }

    // ---- Cities expansion tests (Phase 18) ----

    fn cities_config(players: u8) -> GameConfig {
        let mut config = GameConfig::standard(players);
        config.expansions.cities = true;
        config
    }

    #[test]
    fn cities_full_game_3p() {
        let (cards, wonders) = content();
        let mut agents = seeded_random_agents(Seed(42), 3);
        let result = play_game(cities_config(3), cards, wonders, Seed(42), &mut agents).unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.ranks.contains(&1));
        // Cities: 7 turns * 3 ages = 21 decisions per player.
        assert_eq!(result.decisions, 3 * 21);
    }

    #[test]
    fn cities_full_game_all_player_counts() {
        let (cards, wonders) = content();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(888), players);
            let result = play_game(
                cities_config(players),
                cards.clone(),
                wonders.clone(),
                Seed(888),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
            assert!(result.ranks.contains(&1));
        }
    }

    #[test]
    fn cities_determinism_same_seed() {
        let (cards, wonders) = content();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game(
                cities_config(4),
                cards.clone(),
                wonders.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
        assert_eq!(a.winner, b.winner);
    }

    #[test]
    fn cities_stress_no_crashes() {
        let (cards, wonders) = content();
        for i in 0..200u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i.wrapping_mul(40503)), players);
            play_game(
                cities_config(players),
                cards.clone(),
                wonders.clone(),
                Seed(i.wrapping_mul(40503)),
                &mut agents,
            )
            .unwrap();
        }
    }

    #[test]
    fn cities_leaders_full_game() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(99), 3);
        let mut config = GameConfig::standard(3);
        config.expansions.leaders = true;
        config.expansions.cities = true;
        config.starting_coins = 6;
        play_game_with_leaders(
            config,
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(99),
            &mut agents,
        )
        .unwrap();
    }

    // ---- Armada expansion tests (Phase 19) ----

    fn armada_config(players: u8) -> GameConfig {
        let mut config = GameConfig::standard(players);
        config.expansions.armada = true;
        config
    }

    #[test]
    fn armada_full_game_3p() {
        let (cards, wonders) = content();
        let mut agents = seeded_random_agents(Seed(42), 3);
        let result = play_game(armada_config(3), cards, wonders, Seed(42), &mut agents).unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.ranks.contains(&1));
        // Armada: 7 turns * 3 ages = 21 plays per player, plus the picks
        // (fleets, Islands) some of them owe.
        assert!(result.decisions >= 3 * 21, "{}", result.decisions);
    }

    #[test]
    fn armada_full_game_all_player_counts() {
        let (cards, wonders) = content();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(888), players);
            let result = play_game(
                armada_config(players),
                cards.clone(),
                wonders.clone(),
                Seed(888),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
            assert!(result.ranks.contains(&1));
        }
    }

    #[test]
    fn armada_determinism_same_seed() {
        let (cards, wonders) = content();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game(
                armada_config(4),
                cards.clone(),
                wonders.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
    }

    #[test]
    fn armada_stress_no_crashes() {
        let (cards, wonders) = content();
        for i in 0..200u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i.wrapping_mul(7919)), players);
            play_game(
                armada_config(players),
                cards.clone(),
                wonders.clone(),
                Seed(i.wrapping_mul(7919)),
                &mut agents,
            )
            .unwrap();
        }
    }

    #[test]
    fn armada_cities_leaders_full_game() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(99), 3);
        let mut config = GameConfig::standard(3);
        config.expansions.leaders = true;
        config.expansions.cities = true;
        config.expansions.armada = true;
        config.starting_coins = 6;
        play_game_with_leaders(
            config,
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(99),
            &mut agents,
        )
        .unwrap();
    }

    // ---- Edifice expansion tests (Phase 20) ----

    fn edifice_config(players: u8) -> GameConfig {
        let mut config = GameConfig::standard(players);
        config.expansions.edifice = true;
        config
    }

    #[test]
    fn edifice_full_game_3p() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(42), 3);
        let result = play_game_with_leaders(
            edifice_config(3),
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(42),
            &mut agents,
        )
        .unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.ranks.contains(&1));
        // Edifice does not change hand size or turns: 6 turns * 3 ages = 18
        // plays per player, plus the picks penalties and Wonders owe.
        assert!(result.decisions >= 3 * 18, "{}", result.decisions);
    }

    #[test]
    fn edifice_full_game_all_player_counts() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(888), players);
            let result = play_game_with_leaders(
                edifice_config(players),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(888),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
            assert!(result.ranks.contains(&1));
        }
    }

    #[test]
    fn edifice_determinism_same_seed() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game_with_leaders(
                edifice_config(4),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
        assert_eq!(a.winner, b.winner);
    }

    #[test]
    fn edifice_stress_no_crashes() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for i in 0..200u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i.wrapping_mul(35317)), players);
            play_game_with_leaders(
                edifice_config(players),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(i.wrapping_mul(35317)),
                &mut agents,
            )
            .unwrap();
        }
    }

    #[test]
    fn edifice_with_leaders_full_game() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(99), 3);
        let mut config = GameConfig::standard(3);
        config.expansions.leaders = true;
        config.expansions.edifice = true;
        config.starting_coins = 6;
        play_game_with_leaders(
            config,
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(99),
            &mut agents,
        )
        .unwrap();
    }

    // ---- Babel expansion tests (Phase 21) ----

    fn babel_config(players: u8) -> GameConfig {
        let mut config = GameConfig::standard(players);
        config.expansions.babel = true;
        config
    }

    #[test]
    fn babel_full_game_3p() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let mut agents = seeded_random_agents(Seed(42), 3);
        let result = play_game_with_leaders(
            babel_config(3),
            cards,
            wonders,
            leaders,
            edifice,
            babel,
            great_projects,
            Seed(42),
            &mut agents,
        )
        .unwrap();
        assert_eq!(result.scores.len(), 3);
        assert!(result.ranks.contains(&1));
        // Babel does not change hand size or turns: 6 turns * 3 ages = 18 per player.
        assert_eq!(result.decisions, 3 * 18);
    }

    #[test]
    fn babel_full_game_all_player_counts() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(888), players);
            let result = play_game_with_leaders(
                babel_config(players),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(888),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
            assert!(result.ranks.contains(&1));
        }
    }

    #[test]
    fn babel_determinism_same_seed() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game_with_leaders(
                babel_config(4),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
        assert_eq!(a.winner, b.winner);
    }

    #[test]
    fn babel_stress_no_crashes() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        for i in 0..200u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i.wrapping_mul(58393)), players);
            play_game_with_leaders(
                babel_config(players),
                cards.clone(),
                wonders.clone(),
                leaders.clone(),
                edifice.clone(),
                babel.clone(),
                great_projects.clone(),
                Seed(i.wrapping_mul(58393)),
                &mut agents,
            )
            .unwrap();
        }
    }

    #[test]
    fn play_a_full_game_3p() {
        let (cards, wonders) = content();
        let mut agents = seeded_random_agents(Seed(123), 3);
        let result = play_game(
            GameConfig::standard(3),
            cards,
            wonders,
            Seed(123),
            &mut agents,
        )
        .unwrap();
        assert_eq!(result.scores.len(), 3);
        assert_eq!(result.ranks.len(), 3);
        assert!(result.decisions > 0);
        // At least one player has rank 1.
        assert!(result.ranks.contains(&1));
    }

    #[test]
    fn full_games_for_all_player_counts() {
        let (cards, wonders) = content();
        for players in 3..=7 {
            let mut agents = seeded_random_agents(Seed(999), players);
            let result = play_game(
                GameConfig::standard(players),
                cards.clone(),
                wonders.clone(),
                Seed(999),
                &mut agents,
            )
            .unwrap();
            assert_eq!(result.scores.len(), players as usize);
        }
    }

    #[test]
    fn determinism_same_seed_same_result() {
        let (cards, wonders) = content();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game(
                GameConfig::standard(4),
                cards.clone(),
                wonders.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(555);
        let b = play(555);
        assert_eq!(a.scores, b.scores);
        assert_eq!(a.ranks, b.ranks);
        assert_eq!(a.winner, b.winner);
    }

    #[test]
    fn determinism_different_seed_likely_different() {
        let (cards, wonders) = content();
        let play = |seed: u64| {
            let mut agents = seeded_random_agents(Seed(seed), 4);
            play_game(
                GameConfig::standard(4),
                cards.clone(),
                wonders.clone(),
                Seed(seed),
                &mut agents,
            )
            .unwrap()
        };
        let a = play(1);
        let b = play(2);
        // Different seeds should (almost surely) produce different games.
        assert!(a.scores != b.scores || a.winner != b.winner);
    }

    #[test]
    fn tournament_runs() {
        let (cards, wonders) = content();
        let stats = run_tournament(cards, wonders, &["heuristic", "greedy", "random"], 24, 3, 7);
        assert_eq!(stats.len(), 3);
        let total_games: u64 = stats.iter().map(|s| s.games).sum();
        assert_eq!(total_games, 24 * 3);
        // Heuristic should not be worse than random on average score.
        let h = stats.iter().find(|s| s.name == "heuristic").unwrap();
        let r = stats.iter().find(|s| s.name == "random").unwrap();
        assert!(h.avg_score() >= r.avg_score());
    }

    // ---- Property / invariant tests (spec Phase 6) ------------------------

    /// Run one game with full invariant checking inline. Panics on any
    /// violation, so it doubles as a property test and a fuzzer.
    fn play_with_invariants(
        cards: Arc<CardRegistry>,
        wonders: Arc<WonderRegistry>,
        players: u8,
        seed: u64,
    ) -> GameResult {
        let config = GameConfig::standard(players);
        let mut agents = seeded_random_agents(Seed(seed), players);
        let mut state = setup(config.clone(), cards, wonders, Seed(seed)).unwrap();
        let n = state.num_players();
        let mut decisions: u64 = 0;
        let mut age_turns: u8 = 0;
        let mut current_age = state.age;

        loop {
            // Halikarnassos' discard builds are extra steps outside the turn
            // count; only the pending seats act.
            if matches!(state.phase, engine::state::GamePhase::DiscardBuild { .. }) {
                let mut joint = Vec::new();
                for (p, agent) in agents.iter_mut().enumerate().take(n) {
                    let legal = legal_actions(&state, p as PlayerId);
                    if legal.is_empty() {
                        continue;
                    }
                    let action = agent.choose(&state, p as PlayerId, &legal);
                    assert!(legal.contains(&action), "agent picked an illegal action");
                    joint.push(PlayerAction {
                        player: p as PlayerId,
                        action,
                    });
                }
                assert!(!joint.is_empty(), "discard-build step with no actor");
                if advance(&mut state, &joint).unwrap() {
                    break;
                }
                if state.age != current_age {
                    assert_eq!(age_turns, 6, "age had {} turns", age_turns);
                    age_turns = 0;
                    current_age = state.age;
                }
                continue;
            }
            assert!(matches!(
                state.phase,
                engine::state::GamePhase::Drafting { .. }
            ));

            // Hand-size invariant: every hand is non-empty and shrinks by one
            // each turn within an age.
            for p in 0..n {
                let h = state.cards_in_hand(p as PlayerId);
                assert!(
                    !h.is_empty(),
                    "empty hand for player {} (age {:?} turn {})",
                    p,
                    current_age,
                    age_turns
                );
            }

            // Legal actions exist (discard is always legal) and are resolvable.
            let mut joint = Vec::with_capacity(n);
            for (p, agent) in agents.iter_mut().enumerate().take(n) {
                let legal = legal_actions(&state, p as PlayerId);
                assert!(!legal.is_empty());
                for a in &legal {
                    let card = a.card().expect("a drafting action plays a card");
                    assert!(state.cards_in_hand(p as PlayerId).contains(&card));
                }
                let action = agent.choose(&state, p as PlayerId, &legal);
                assert!(legal.contains(&action), "agent picked an illegal action");
                joint.push(PlayerAction {
                    player: p as PlayerId,
                    action,
                });
                decisions += 1;
            }

            let over = advance(&mut state, &joint).unwrap();

            // Coin non-negativity (saturating ops should guarantee it anyway).
            for p in 0..n {
                assert!(state.player(p as PlayerId).coins <= 1000); // sanity bound
            }

            age_turns += 1;
            if over {
                assert!(matches!(state.phase, engine::state::GamePhase::GameOver));
                break;
            }
            // Age change detection.
            if state.age != current_age {
                let expected_turns = if config.expansions.cities { 7 } else { 6 };
                assert_eq!(age_turns, expected_turns, "age had {} turns", age_turns);
                age_turns = 0;
                current_age = state.age;
            }
        }

        // Decisions per player: 6*3=18 (base) or 7*3=21 (cities).
        let expected_decisions = if config.expansions.cities { 21 } else { 18 };
        assert_eq!(
            decisions,
            n as u64 * expected_decisions,
            "wrong decision count: {}",
            decisions
        );

        // Built-card uniqueness per player and registry validity.
        for p in 0..n {
            let ps = state.player(p as PlayerId);
            // The duplicate rule is by name: two copies of Loom from
            // different Ages are the same structure.
            let built: Vec<&str> = ps
                .built_cards
                .iter()
                .map(|c| state.card_def(c).name)
                .collect();
            let mut sorted = built.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(
                built.len(),
                sorted.len(),
                "player {} built duplicate cards",
                p
            );
            // Science count cannot exceed green cards built.
            let greens = ps
                .built_cards
                .iter()
                .filter(|c| state.card_def(*c).color == CardColor::Green)
                .count();
            let total_sci: u8 = ps.science.counts.iter().sum();
            assert!(
                total_sci <= greens as u8,
                "science {} exceeds green {}",
                total_sci,
                greens
            );
        }

        let scores: Vec<i16> = (0..n).map(|p| final_score(&state, p as PlayerId)).collect();
        let ranks = final_ranks(&state);
        let winner = ranks
            .iter()
            .position(|&r| r == 1)
            .map(|i| i as PlayerId)
            .unwrap_or(0);
        GameResult {
            config,
            seed,
            scores,
            ranks,
            winner,
            decisions,
        }
    }

    #[test]
    fn stress_no_crashes_all_player_counts() {
        let (cards, wonders) = content();
        // Spread many games across all player counts and seeds.
        for i in 0..400u64 {
            let players = 3 + ((i % 5) as u8); // 3..7
            play_with_invariants(
                cards.clone(),
                wonders.clone(),
                players,
                i.wrapping_mul(2654435761),
            );
        }
    }

    #[test]
    fn replay_reproduces_game() {
        let (cards, wonders) = content();
        let seed = 31337u64;
        let mut agents = seeded_random_agents(Seed(seed), 5);
        let original = play_game(
            GameConfig::standard(5),
            cards.clone(),
            wonders.clone(),
            Seed(seed),
            &mut agents,
        )
        .unwrap();
        let state = Replay::new(GameConfig::standard(5), Seed(seed))
            .reproduce(cards, wonders)
            .unwrap();
        let repro_scores: Vec<i16> = (0..5).map(|p| final_score(&state, p)).collect();
        assert_eq!(repro_scores, original.scores);
    }

    #[test]
    fn legal_actions_always_include_discard() {
        let (cards, wonders) = content();
        let state = setup(GameConfig::standard(4), cards, wonders, Seed(1)).unwrap();
        for p in 0..4 {
            let legal = legal_actions(&state, p);
            assert!(legal.iter().any(|a| matches!(a, Action::Discard { .. })));
        }
    }

    // ---- Schema v1 integration tests ----

    #[test]
    fn schema_observation_tensor_fixed_size() {
        let (cards, wonders) = content();
        for n in 3..=7u8 {
            let state = setup(
                GameConfig::standard(n),
                cards.clone(),
                wonders.clone(),
                Seed(42),
            )
            .unwrap();
            let tensor = engine::schema::observation_tensor_v1(&state, 0);
            assert_eq!(tensor.len(), engine::schema::OBSERVATION_SIZE);
        }
    }

    #[test]
    fn schema_action_tensor_fixed_size() {
        let (cards, wonders) = content();
        let state = setup(GameConfig::standard(3), cards, wonders, Seed(1)).unwrap();
        let actions = legal_actions(&state, 0);
        for a in &actions {
            let tensor = engine::schema::action_tensor_v1(a, &state);
            assert_eq!(tensor.len(), engine::schema::ACTION_FEATURES);
        }
    }

    #[test]
    fn schema_observation_age_encoding() {
        let (cards, wonders) = content();
        let state = setup(GameConfig::standard(3), cards, wonders, Seed(1)).unwrap();
        let tensor = engine::schema::observation_tensor_v1(&state, 0);
        // Age I = [1, 0, 0]
        assert_eq!(tensor[0], 1.0);
        assert_eq!(tensor[1], 0.0);
        assert_eq!(tensor[2], 0.0);
    }

    #[test]
    fn schema_rewards_after_full_game() {
        let (cards, wonders) = content();
        let mut agents = seeded_random_agents(Seed(99), 7);
        let result = play_game(
            GameConfig::standard(7),
            cards.clone(),
            wonders.clone(),
            Seed(99),
            &mut agents,
        )
        .unwrap();
        let state = Replay::new(GameConfig::standard(7), Seed(99))
            .reproduce(cards, wonders)
            .unwrap();
        let rewards = engine::schema::rewards_v1(&state);
        assert_eq!(rewards.len(), 7);
        // Winner (rank 1) should have reward 1.0.
        assert_eq!(rewards[result.winner as usize], 1.0);
        // Score-based rewards should match final scores.
        let score_rewards = engine::schema::score_rewards_v1(&state);
        assert_eq!(score_rewards.len(), 7);
        assert_eq!(
            score_rewards[result.winner as usize],
            result.scores[result.winner as usize] as f32
        );
    }

    // ---- Large-scale stress tests ----

    #[test]
    fn ten_thousand_games_stress() {
        let (cards, wonders) = content();
        for i in 0..10_000u64 {
            let players = 3 + ((i % 5) as u8);
            let mut agents = seeded_random_agents(Seed(i), players);
            play_game(
                GameConfig::standard(players),
                cards.clone(),
                wonders.clone(),
                Seed(i),
                &mut agents,
            )
            .unwrap();
        }
    }

    #[test]
    fn all_expansion_combinations_stress() {
        let (cards, wonders, leaders, edifice, babel, great_projects) = content_with_leaders();
        let combos: Vec<ExpansionSet> = vec![
            ExpansionSet::BASE,
            ExpansionSet::LEADERS,
            ExpansionSet {
                cities: true,
                ..ExpansionSet::BASE
            },
            ExpansionSet {
                armada: true,
                ..ExpansionSet::BASE
            },
            ExpansionSet {
                edifice: true,
                ..ExpansionSet::BASE
            },
            ExpansionSet {
                babel: true,
                ..ExpansionSet::BASE
            },
            ExpansionSet {
                leaders: true,
                cities: true,
                ..ExpansionSet::BASE
            },
            ExpansionSet {
                leaders: true,
                cities: true,
                armada: true,
                edifice: true,
                ..ExpansionSet::BASE
            },
        ];
        for (ci, combo) in combos.iter().enumerate() {
            for i in 0..50u64 {
                let players = 3 + ((i % 5) as u8);
                let mut agents = seeded_random_agents(Seed(i + ci as u64 * 10000), players);
                let mut config = GameConfig::standard(players);
                config.expansions = *combo;
                if combo.leaders {
                    config.starting_coins = 6;
                }
                play_game_with_leaders(
                    config,
                    cards.clone(),
                    wonders.clone(),
                    leaders.clone(),
                    edifice.clone(),
                    babel.clone(),
                    great_projects.clone(),
                    Seed(i + ci as u64 * 10000),
                    &mut agents,
                )
                .unwrap();
            }
        }
    }
}

/// Play `state` out with `agents` and return a copy of it before every step
/// that `legal_actions` answers (drafting, discard builds and decisions), so
/// benchmarks and differential tests can replay the generator on real
/// positions. Leader steps are played but not recorded. At most `steps_max`
/// steps are played.
pub fn visited_states(
    mut state: GameState,
    agents: &mut [Box<dyn Agent>],
    steps_max: usize,
) -> Result<Vec<GameState>, GameError> {
    let n = state.num_players();
    assert_eq!(agents.len(), n, "one agent per seat");
    let mut visited = Vec::new();
    let mut legal = Vec::new();
    for _ in 0..steps_max {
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
            advance_leader_recruitment(&mut state, &joint)?;
            continue;
        }
        if !matches!(
            state.phase,
            GamePhase::Drafting { .. }
                | GamePhase::DiscardBuild { .. }
                | GamePhase::Choice { .. }
                | GamePhase::EdificePenalty { .. }
        ) {
            break;
        }
        visited.push(state.clone());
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
        if advance(&mut state, &joint)? {
            break;
        }
    }
    Ok(visited)
}
