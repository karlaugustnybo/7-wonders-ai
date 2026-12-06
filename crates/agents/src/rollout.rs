//! Monte Carlo rollout agent: plays each candidate move to the end of the
//! game many times and keeps the one with the best average outcome: rank
//! (winning) or own final score (points), chosen by [`Objective`].
//!
//! Every rollout first samples a world consistent with what the player can
//! see: the other players' hands are reshuffled from the pool of cards the
//! player cannot see, and the RNG that deals later ages is reseeded, so the
//! agent never reads hidden cards. (The discard pile stays as it is; in the
//! base game only Halikarnassos ever looks at it.) Then the candidate move is
//! played alongside the opponents' simultaneous choices, and the rest of the
//! game is played by the tuned heuristic in every seat.
//!
//! All candidates share the same sampled worlds (common random numbers), so
//! their differences are not drowned by deal luck. Outside the base game's
//! drafting phase it defers to the tuned heuristic.

use engine::actions::{Action, LeaderRecruitAction, PlayerAction, legal_actions_into};
use engine::rng::RngState;
use engine::rules::advance;
use engine::scoring::{final_ranks, final_score};
use engine::state::{GamePhase, GameState};
use engine::types::{ExpansionSet, PlayerId};

use crate::{Agent, HeuristicAgent};

/// A base game is 18 drafting turns plus a few discard-build steps; a rollout
/// that runs longer than this means the engine is stuck.
const ROLLOUT_STEPS_MAX: usize = 64;
/// Score margin's weight next to rank score, only to break ties between
/// candidates that finish at the same ranks.
const MARGIN_TIE_BREAK: f64 = 1e-4;

/// What a rollout's final position is worth to the deciding player.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Objective {
    /// Share of opponents beaten (ties half); score margin breaks ties.
    Rank,
    /// Own final score, ignoring the opponents entirely.
    Points,
}

pub struct RolloutAgent {
    objective: Objective,
    /// Plays every seat inside rollouts.
    policy: HeuristicAgent,
    /// Rollouts per decision, split evenly across candidates.
    rollouts_per_decision: usize,
    rng: RngState,
    name: &'static str,
}

impl RolloutAgent {
    pub fn new(
        seed: u64,
        rollouts_per_decision: usize,
        objective: Objective,
        name: &'static str,
    ) -> RolloutAgent {
        assert!(rollouts_per_decision >= 1, "need at least one rollout");
        RolloutAgent {
            objective,
            policy: HeuristicAgent::tuned(),
            rollouts_per_decision,
            rng: RngState::from_seed(seed),
            name,
        }
    }
}

impl Agent for RolloutAgent {
    fn choose(&mut self, state: &GameState, player: PlayerId, legal: &[Action]) -> Action {
        let base_drafting = state.config.expansions == ExpansionSet::BASE
            && matches!(state.phase, GamePhase::Drafting { .. });
        if !base_drafting {
            return self.policy.choose(state, player, legal);
        }
        let candidates = distinct_candidates(legal);
        assert!(
            !candidates.is_empty(),
            "choose called without legal actions"
        );
        if candidates.len() == 1 {
            return legal[candidates[0]].clone();
        }
        let worlds = (self.rollouts_per_decision / candidates.len()).max(1);
        let mut totals = vec![0.0f64; candidates.len()];
        for _ in 0..worlds {
            let world_seed = self.rng.next_u64();
            for (total, &index) in totals.iter_mut().zip(&candidates) {
                *total += rollout(
                    &mut self.policy,
                    self.objective,
                    state,
                    player,
                    &legal[index],
                    world_seed,
                );
            }
        }
        let mut best = 0;
        for c in 1..candidates.len() {
            if totals[c] > totals[best] {
                best = c;
            }
        }
        legal[candidates[best]].clone()
    }

    fn name(&self) -> &'static str {
        self.name
    }

    fn choose_leader_action(
        &mut self,
        state: &GameState,
        player: PlayerId,
        legal: &[LeaderRecruitAction],
    ) -> LeaderRecruitAction {
        self.policy.choose_leader_action(state, player, legal)
    }
}

/// One index per distinct move: the same card built, buried or discarded is
/// one move whatever the payment split, so keep the cheapest split (the first
/// on ties). Payment splits can number in the hundreds; moves stay near 3 per
/// card in hand.
fn distinct_candidates(legal: &[Action]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for (i, action) in legal.iter().enumerate() {
        match out.iter_mut().find(|j| same_move(&legal[**j], action)) {
            Some(j) => {
                if coins(action) < coins(&legal[*j]) {
                    *j = i;
                }
            }
            None => out.push(i),
        }
    }
    out
}

fn same_move(a: &Action, b: &Action) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b) && a.card() == b.card()
}

fn coins(action: &Action) -> u16 {
    match action {
        Action::BuildCard { payment, .. } | Action::BuildWonder { payment, .. } => payment.coins,
        Action::Discard { .. }
        | Action::DiscardForFleet { .. }
        | Action::BuildBabelTile { .. }
        | Action::Choose(_) => 0,
    }
}

/// Value under `objective` for `me` after playing `action` in one sampled
/// world and finishing the game with `policy`.
fn rollout(
    policy: &mut HeuristicAgent,
    objective: Objective,
    state: &GameState,
    me: PlayerId,
    action: &Action,
    world_seed: u64,
) -> f64 {
    let mut world = state.clone();
    determinize(&mut world, me, world_seed);

    let n = world.num_players();
    let mut legal = Vec::new();
    let mut joint = Vec::with_capacity(n);
    let mut over = false;
    for step in 0..ROLLOUT_STEPS_MAX {
        joint.clear();
        for p in 0..n as PlayerId {
            if step == 0 && p == me {
                joint.push(PlayerAction {
                    player: p,
                    action: action.clone(),
                });
                continue;
            }
            legal_actions_into(&world, p, &mut legal);
            // A seat with nothing to do this step sits it out.
            if !legal.is_empty() {
                joint.push(PlayerAction {
                    player: p,
                    action: policy.choose(&world, p, &legal),
                });
            }
        }
        if advance(&mut world, &joint).expect("rollout advance failed") {
            over = true;
            break;
        }
    }
    assert!(over, "rollout did not finish in {ROLLOUT_STEPS_MAX} steps");

    if objective == Objective::Points {
        return final_score(&world, me) as f64;
    }
    let ranks = final_ranks(&world);
    let me = me as usize;
    let mut beaten = 0.0f64;
    let mut others_score = 0.0f64;
    for p in (0..n).filter(|&p| p != me) {
        if ranks[p] > ranks[me] {
            beaten += 1.0;
        } else if ranks[p] == ranks[me] {
            beaten += 0.5;
        }
        others_score += final_score(&world, p as PlayerId) as f64;
    }
    let others = (n - 1) as f64;
    let margin = final_score(&world, me as PlayerId) as f64 - others_score / others;
    beaten / others + MARGIN_TIE_BREAK * margin
}

/// Turn `world` into one sample of what `me` cannot see: the other players'
/// hands are redealt from the cards hidden from `me`, and the RNG that deals
/// later ages is reseeded. The same `world_seed` gives the same sample, so
/// search can compare candidate moves in shared worlds.
pub fn determinize(world: &mut GameState, me: PlayerId, world_seed: u64) {
    let mut rng = RngState::from_seed(world_seed);
    resample_hidden_hands(world, me, &mut rng);
    world.rng = RngState::from_seed(rng.next_u64());
}

/// Deal the other players' hands afresh from the cards `me` cannot see,
/// keeping every hand's size.
fn resample_hidden_hands(world: &mut GameState, me: PlayerId, rng: &mut RngState) {
    let mut pool = Vec::new();
    for (p, hand) in world.hands.iter().enumerate() {
        if p != me as usize {
            pool.extend_from_slice(hand);
        }
    }
    rng.shuffle(&mut pool);
    let mut cards = pool.into_iter();
    for (p, hand) in world.hands.iter_mut().enumerate() {
        if p != me as usize {
            let size = hand.len();
            hand.clear();
            hand.extend(cards.by_ref().take(size));
        }
    }
    assert!(
        cards.next().is_none(),
        "resampled pool must refill hands exactly"
    );
}
