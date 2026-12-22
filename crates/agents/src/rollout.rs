//! Monte Carlo rollout agent: plays each candidate move to the end of the
//! game many times and keeps the one with the best average outcome: rank
//! (winning) or own final score (points), chosen by [`Objective`].
//!
//! Every rollout first samples a world consistent with what the player can
//! see: the hands it has not held this age are reshuffled among themselves,
//! the hands it passed on keep their cards (it remembers them), and the RNG
//! that deals later ages is reseeded. (Face-down cards are the one leak: the
//! discard pile stays as it is, and a remembered hand keeps its real cards,
//! so the agent knows which card went face down from it.) Then the candidate move is
//! played alongside the opponents' simultaneous choices, and the rest of the
//! game is played by the tuned heuristic in every seat.
//!
//! All candidates share the same sampled worlds (common random numbers), so
//! their differences are not drowned by deal luck. Outside the base game's
//! drafting phase it defers to the tuned heuristic.

use engine::actions::{Action, LeaderRecruitAction, PlayerAction, legal_actions_into};
use engine::rng::RngState;
use engine::rules::advance;
use engine::schema_v3::hand_known_v3;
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
        | Action::Choose(_)
        | Action::Leader(_) => 0,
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

/// Turn `world` into one sample of what `me` cannot see: the hands `me` has
/// not held this age are redealt from the cards hidden in them, and the RNG
/// that deals later ages is reseeded. The same `world_seed` gives the same
/// sample, so search can compare candidate moves in shared worlds.
///
/// A hand `me` already held keeps its real cards. `me` saw every card in it
/// and has watched its later holders build in public; what it cannot see is
/// which card went face down (a discard or a wonder stage). Keeping the real
/// hand treats those as known, the same leak as leaving the discard pile
/// as it is.
pub fn determinize(world: &mut GameState, me: PlayerId, world_seed: u64) {
    let unseen: Vec<bool> = (0..world.num_players())
        .map(|seat| seat != me as usize && !hand_known_v3(world, me, seat))
        .collect();
    let seen = world.player(me).leaders_seen;
    resample(world, &unseen, Some(me), seen, world_seed);
}

/// Turn `world` into one sample of a game nobody has looked at yet: every
/// hand, `me`'s too, is redealt from the cards in them, and the RNG that
/// deals later ages is reseeded. For choices made before the first hand is
/// seen, such as a board's side; the same `world_seed` gives the same deal.
pub fn deal_afresh(world: &mut GameState, world_seed: u64) {
    let unseen = vec![true; world.num_players()];
    for player in &mut world.players {
        player.leaders_seen = 0;
    }
    resample(world, &unseen, None, 0, world_seed);
    let drafts = world.players.iter_mut();
    let drafts = drafts
        .map(|p| std::mem::take(&mut p.leader_draft))
        .collect();
    world.give_leader_drafts(drafts);
}

fn resample(
    world: &mut GameState,
    unseen: &[bool],
    me: Option<PlayerId>,
    leaders_seen: u64,
    world_seed: u64,
) {
    let mut rng = RngState::from_seed(world_seed);
    resample_hands(world, unseen, &mut rng);
    if world.config.expansions.leaders {
        resample_leaders(world, me, leaders_seen, &mut rng);
    }
    world.rng = RngState::from_seed(rng.next_u64());
}

/// Deal the `unseen` hands afresh from the cards in them, keeping every
/// hand's size.
fn resample_hands(world: &mut GameState, unseen: &[bool], rng: &mut RngState) {
    let mut pool = Vec::new();
    for (hand, _) in world.hands.iter().zip(unseen).filter(|(_, u)| **u) {
        pool.extend_from_slice(hand);
    }
    rng.shuffle(&mut pool);
    let mut cards = pool.into_iter();
    for (hand, _) in world.hands.iter_mut().zip(unseen).filter(|(_, u)| **u) {
        let size = hand.len();
        hand.clear();
        hand.extend(cards.by_ref().take(size));
    }
    assert!(
        cards.next().is_none(),
        "resampled pool must refill hands exactly"
    );
}

/// Deal the leaders in every hand but `me`'s, and the box, afresh, keeping
/// every hand's size. The ones `me` saw pass (a bit each in `seen`) go to
/// other hands before unseen ones do: they were dealt, so not in the box.
///
/// Leaders others sold or buried face down stay out of the pool, though
/// `me` cannot know which those are.
fn resample_leaders(world: &mut GameState, me: Option<PlayerId>, seen: u64, rng: &mut RngState) {
    let mut pool = std::mem::take(&mut world.leader_box);
    // Each hidden leader's place: the seat, and whether in its draft hand.
    let mut places = Vec::new();
    for (seat, player) in world.players.iter_mut().enumerate() {
        if Some(seat as PlayerId) == me {
            continue;
        }
        for (hand, draft) in [
            (&mut player.leader_hand, false),
            (&mut player.leader_draft, true),
        ] {
            places.resize(places.len() + hand.len(), (seat, draft));
            pool.append(hand);
        }
    }
    // The pool's order says who held what, so shuffle it before sorting.
    rng.shuffle(&mut pool);
    rng.shuffle(&mut places);
    pool.sort_by_key(|leader| seen & (1 << leader.0) == 0);
    let boxed = pool.split_off(places.len());
    for (leader, (seat, draft)) in pool.into_iter().zip(places) {
        let player = &mut world.players[seat];
        let hand = if draft {
            &mut player.leader_draft
        } else {
            &mut player.leader_hand
        };
        hand.push(leader);
    }
    world.leader_box = boxed;
}

#[cfg(test)]
mod tests {
    use super::*;
    use content::BaseContent;
    use engine::rules::setup;
    use engine::state::GameConfig;
    use engine::types::Seed;

    /// Play `turns` drafting turns of a 3-player game with the tuned heuristic.
    fn after_turns(turns: usize) -> GameState {
        let content = BaseContent::build();
        let mut state = setup(
            GameConfig::standard(3),
            content.cards.clone(),
            content.wonders.clone(),
            Seed(7),
        )
        .unwrap();
        let mut policy = HeuristicAgent::tuned();
        let mut legal = Vec::new();
        for _ in 0..turns {
            let mut joint = Vec::new();
            for p in 0..3 {
                legal_actions_into(&state, p, &mut legal);
                if !legal.is_empty() {
                    let action = policy.choose(&state, p, &legal);
                    joint.push(PlayerAction { player: p, action });
                }
            }
            assert!(!advance(&mut state, &joint).unwrap());
        }
        state
    }

    fn sorted(hand: &[engine::types::CardId]) -> Vec<engine::types::CardId> {
        let mut hand = hand.to_vec();
        hand.sort_by_key(|c| c.0);
        hand
    }

    #[test]
    fn first_turn_reshuffles_both_other_hands() {
        let state = after_turns(0);
        let mut changed = false;
        for seed in 0..32 {
            let mut world = state.clone();
            determinize(&mut world, 0, seed);
            assert_eq!(world.hands[0], state.hands[0], "own hand is known");
            let mut before = [state.hands[1].clone(), state.hands[2].clone()].concat();
            let mut after = [world.hands[1].clone(), world.hands[2].clone()].concat();
            before.sort_by_key(|c| c.0);
            after.sort_by_key(|c| c.0);
            assert_eq!(before, after, "the hidden cards stay the same multiset");
            changed |= sorted(&world.hands[1]) != sorted(&state.hands[1]);
        }
        assert!(changed, "unseen hands must be resampled");
    }

    #[test]
    fn passed_hand_keeps_its_cards() {
        // Turn 2 of Age I passes left: seat 0's first hand is now at seat 1,
        // and the hand at seat 2 is still unseen by seat 0.
        let state = after_turns(1);
        assert!(hand_known_v3(&state, 0, 1));
        assert!(!hand_known_v3(&state, 0, 2));
        for seed in 0..32 {
            let mut world = state.clone();
            determinize(&mut world, 0, seed);
            assert_eq!(world.hands[1], state.hands[1]);
            assert_eq!(
                sorted(&world.hands[2]),
                sorted(&state.hands[2]),
                "a lone unseen hand has one deal"
            );
        }
    }

    #[test]
    fn every_hand_is_known_once_all_were_held() {
        // From turn 3 on, every 3-player hand has passed through seat 0.
        let state = after_turns(2);
        for seat in 1..3 {
            assert!(hand_known_v3(&state, 0, seat));
        }
        let mut world = state.clone();
        determinize(&mut world, 0, 1);
        assert_eq!(world.hands, state.hands);
    }
}
