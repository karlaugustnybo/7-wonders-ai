//! What schema v3 lacks for the Leaders expansion: blocks to append to its
//! observation and action features, so a base-game network keeps its columns
//! and starts with the new ones at zero.
//!
//! ## Observation block (`LEADER_OBSERVATION` floats)
//!
//! ```text
//! [ phase (4) | draft round (1) | seats (7 × 59) | own hand (55) | own draft hand (55) ]
//! ```
//!
//! Seats are in `seat_order_v3` order. A seat's block is one flag per leader
//! face up in its city, then how many leaders it holds and has entombed, its
//! discount on leaders and whether they are free. What the leaders do to
//! prices, production and points already shows in v3's columns and in the
//! legal moves.
//!
//! ## Action block (`LEADER_ACTION` floats)
//!
//! ```text
//! [ plays a leader | keep | recruit | entomb | cost | points now ]
//! ```
//!
//! A leader action also fills v3's own columns: its gains when it recruits or
//! keeps the leader, the stage, its gains and payment when it buries one, and
//! v3's Discard type when it sells one. Its id follows the cards'.

use crate::actions::{Action, LeaderRecruitAction, leader_cost};
use crate::effects::Effect;
use crate::leaders::LeaderEffect;
use crate::schema_v3::{
    ACTION_FEATURES_V3, SEATS_V3, Writer, card_vocab_size_v3, encode_gain, encode_payment,
    seat_order_v3,
};
use crate::scoring::leader_points_now;
use crate::state::{GamePhase, GameState};
use crate::types::{LeaderId, PlayerId};

/// Leader ids the registry holds: 34 Standard, 6 of Cities, 15 Expert.
pub const LEADERS: usize = 55;
const PHASES: usize = 4;
const SEAT: usize = LEADERS + 4;
pub const LEADER_OBSERVATION: usize = PHASES + 1 + SEATS_V3 * SEAT + 2 * LEADERS;
pub const LEADER_ACTION: usize = 6;

/// Ids `action_id` can return, padding included, with leaders in play.
pub fn vocab_size(state: &GameState) -> usize {
    card_vocab_size_v3(state) + LEADERS
}

/// The id of a leader action: after the cards'.
pub fn leader_id(state: &GameState, leader: LeaderId) -> u32 {
    card_vocab_size_v3(state) as u32 + leader.0
}

/// Encode what `viewer` sees of the leaders into `out`.
pub fn encode_observation(state: &GameState, viewer: PlayerId, out: &mut [f32]) {
    assert_eq!(out.len(), LEADER_OBSERVATION);
    assert_eq!(state.leaders.count(), LEADERS, "a flag per leader");
    out.fill(0.0);
    let mut w = Writer { out, at: 0 };
    let (phase, round) = match state.phase {
        GamePhase::LeaderDraft { round } => (1, round),
        GamePhase::LeaderRecruitment { .. } => (2, 0),
        GamePhase::LeaderPower { .. } => (3, 0),
        _ => (0, 0),
    };
    w.one_hot(phase, PHASES);
    w.push(f32::from(round) / 3.0);
    let (order, count) = seat_order_v3(state, viewer);
    for (slot, &seat) in order[..count].iter().enumerate() {
        w.at = PHASES + 1 + slot * SEAT;
        let p = state.player(seat);
        flags(&mut w, &p.recruited_leaders);
        w.push(p.leader_hand.len() as f32 / 4.0);
        w.push(p.entombed_leaders.len() as f32);
        w.push(f32::from(p.leader_discount) / 2.0);
        w.flag(p.free_leader_recruitment);
    }
    w.at = PHASES + 1 + SEATS_V3 * SEAT;
    let me = state.player(viewer);
    flags(&mut w, &me.leader_hand);
    flags(&mut w, &me.leader_draft);
    debug_assert_eq!(w.at, LEADER_OBSERVATION);
}

/// One flag per leader id for the ones in `leaders`.
fn flags(w: &mut Writer, leaders: &[LeaderId]) {
    for leader in leaders {
        w.out[w.at + leader.0 as usize] = 1.0;
    }
    w.at += LEADERS;
}

/// Encode a leader action into its v3 columns `base` and the block `extra`.
/// For any other action only `extra` is written, as zeros.
pub fn encode_action(
    state: &GameState,
    player: PlayerId,
    action: &Action,
    base: &mut [f32],
    extra: &mut [f32],
) {
    assert_eq!(base.len(), ACTION_FEATURES_V3);
    assert_eq!(extra.len(), LEADER_ACTION);
    extra.fill(0.0);
    let Action::Leader(play) = action else {
        return;
    };
    base.fill(0.0);
    let leader = play.leader();
    let def = state.leader_def(leader);
    // v3: type (4), card colour (8), card age, chains, stage, gain, payment.
    const STAGE: usize = 4 + 8 + 1 + 1;
    let mut w = Writer { out: base, at: 0 };
    match play {
        LeaderRecruitAction::Keep { .. } | LeaderRecruitAction::Recruit { .. } => {
            if matches!(play, LeaderRecruitAction::Recruit { .. }) {
                w.one_hot(0, 4);
            }
            w.at = STAGE + 1;
            encode_gain(&mut w, state, player, &gains(&def.effect));
        }
        LeaderRecruitAction::Discard { .. } => w.one_hot(2, 4),
        LeaderRecruitAction::BuildWonderWithLeader {
            stage,
            option,
            payment,
            ..
        } => {
            w.one_hot(1, 4);
            w.at = STAGE;
            w.push((f32::from(*stage) + 1.0) / 4.0);
            let wonder = state.wonder_def(state.player(player).wonder);
            let effects = wonder.stage_effects(*stage as usize, *option);
            encode_gain(&mut w, state, player, effects);
            encode_payment(&mut w, payment);
        }
        LeaderRecruitAction::Entomb { .. } => {
            w.at = STAGE + 1;
            let points = Effect::VictoryPoints(def.cost.entomb_points());
            encode_gain(&mut w, state, player, &[points]);
        }
    }
    let mut w = Writer { out: extra, at: 0 };
    w.flag(true);
    w.flag(matches!(play, LeaderRecruitAction::Keep { .. }));
    w.flag(matches!(play, LeaderRecruitAction::Recruit { .. }));
    w.flag(matches!(play, LeaderRecruitAction::Entomb { .. }));
    w.push(f32::from(leader_cost(state, player, leader)) / 5.0);
    w.push(f32::from(leader_points_now(state, player, leader)) / 5.0);
}

/// A leader's effect as card effects, for the gain summary; one that has no
/// such form counts as a special effect there.
pub fn gains(effect: &LeaderEffect) -> Vec<Effect> {
    match effect {
        LeaderEffect::Standard(effects) => effects.clone(),
        LeaderEffect::Science(symbol) => vec![Effect::Science(*symbol)],
        LeaderEffect::FlatVp(points) => vec![Effect::VictoryPoints(*points)],
        _ => vec![Effect::Diplomacy],
    }
}
