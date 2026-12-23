//! What schema v3 lacks for the Edifice expansion: blocks to append to its
//! observation and action features, after `schema_leaders`' where Leaders is
//! in play too, so a network trained without Edifice keeps its columns and
//! starts with the new ones at zero.
//!
//! ## Observation block (`EDIFICE_OBSERVATION` floats)
//!
//! ```text
//! [ Edifices in play (15 flags) | pawns left (3) | constructed (3)
//! | this Age's: cost, penalty (coins, card, tokens), debt, whether the
//!   viewer faces it, whether they can pay it (7)
//! | what the viewer must pick: a pawn's Age, a card, tokens (3)
//! | seats (7 × 12): pawns, joined, debts and victory tokens, per Age ]
//! ```
//!
//! Seats are in `seat_order_v3` order. Every Edifice lies open from setup,
//! so nothing here is hidden.
//!
//! ## Action block (`EDIFICE_ACTION` floats)
//!
//! ```text
//! [ joins | cost | takes the last pawn | pawns left
//! | picks an Age, a card, tokens (3) | pawns taken, per Age (3)
//! | their reward is certain | that reward (gain, 25) | its points now
//! | the penalty joining escapes (coins, card, tokens) | tokens lost (3) ]
//! ```
//!
//! A card an unfinished Edifice takes also fills v3's columns, its gains
//! negated: the player loses them. Its id is one of its own, after every
//! other id, so that losing a card is never read as playing it. The other
//! picks name no card and share the last id: 0 would mean padding, which a
//! network cannot choose.

use crate::actions::{Action, LeaderRecruitAction, Pick, leader_age};
use crate::edifice::{
    DEBT_POINTS, Penalty, can_pay_penalty, is_constructed, participation_cost, pawn_count,
};
use crate::effects::Effect;
use crate::schema_leaders;
use crate::schema_v3::{
    ACTION_FEATURES_V3, PASS_GAIN_FEATURES_V3, SEATS_V3, Writer, card_vocab_size_v3, encode_gain,
    seat_order_v3,
};
use crate::state::{Decision, GameState};
use crate::types::{Age, CardId, PlayerId};

/// Edifice ids the registry holds, five per Age.
pub const EDIFICES: usize = 15;
const AGES: usize = 3;
const CURRENT: usize = 7;
const PICKS: usize = 3;
const SEAT: usize = 4 * AGES;
const SEATS_AT: usize = EDIFICES + 2 * AGES + CURRENT + PICKS;
pub const EDIFICE_OBSERVATION: usize = SEATS_AT + SEATS_V3 * SEAT;
const GAIN: usize = PASS_GAIN_FEATURES_V3;
pub const EDIFICE_ACTION: usize = 4 + PICKS + AGES + 1 + GAIN + 1 + 3 + AGES;

/// Ids `action_id` can return, padding included, with Edifices in play.
pub fn vocab_size(state: &GameState) -> usize {
    pick_id(state) as usize + 1
}

/// The id of a pick that names no card: a pawn's Age, or tokens to lose.
pub fn pick_id(state: &GameState) -> u32 {
    (first_removed_id(state) + state.cards.len()) as u32
}

/// The id of returning `card` to an unfinished Edifice.
pub fn removed_id(state: &GameState, card: CardId) -> u32 {
    first_removed_id(state) as u32 + card.0
}

fn first_removed_id(state: &GameState) -> usize {
    if state.config.expansions.leaders {
        schema_leaders::vocab_size(state)
    } else {
        card_vocab_size_v3(state)
    }
}

/// Encode what `viewer` sees of the Edifices into `out`.
pub fn encode_observation(state: &GameState, viewer: PlayerId, out: &mut [f32]) {
    assert_eq!(out.len(), EDIFICE_OBSERVATION);
    assert_eq!(state.edifice.count(), EDIFICES, "a flag per Edifice");
    out.fill(0.0);
    for id in state.edifice_cards.iter().flatten() {
        out[*id as usize] = 1.0;
    }
    let mut w = Writer { out, at: EDIFICES };
    let pawns = f32::from(pawn_count(state.config.players));
    for left in state.edifice_pawns_remaining {
        w.push(f32::from(left) / pawns);
    }
    for age in Age::ALL {
        w.flag(is_constructed(state, age));
    }
    encode_current(&mut w, state, viewer);
    let pick = state.player(viewer).decisions.first();
    w.flag(matches!(pick, Some(Decision::PawnAge)));
    w.flag(matches!(pick, Some(Decision::RemoveCard(_))));
    w.flag(matches!(pick, Some(Decision::LoseVictoryTokens(_))));
    debug_assert_eq!(w.at, SEATS_AT);
    let (order, count) = seat_order_v3(state, viewer);
    for &seat in &order[..count] {
        let p = state.player(seat);
        for age in 0..AGES {
            w.push(f32::from(p.edifice.pawns[age]));
        }
        for age in 0..AGES {
            w.flag(p.edifice.participated[age]);
        }
        for age in 0..AGES {
            w.push(f32::from(p.edifice.debts[age]));
        }
        for age in 0..AGES {
            w.push(f32::from(p.victory_tokens[age]) / 2.0);
        }
    }
}

/// What this Age's Edifice costs to join, and what it takes when unfinished.
fn encode_current(w: &mut Writer, state: &GameState, viewer: PlayerId) {
    // A recruitment's stages join the coming Age's.
    let age = leader_age(state);
    let index = age.index();
    let id = state.edifice_cards[index].expect("every Age has an Edifice");
    let penalty = state.edifice.get(id).penalty;
    w.push(f32::from(participation_cost(state, age)) / 5.0);
    encode_penalty(w, penalty);
    w.push(f32::from(DEBT_POINTS[index]) / 5.0);
    let spared = is_constructed(state, age) || state.player(viewer).edifice.pawns[index] > 0;
    w.flag(!spared);
    w.flag(can_pay_penalty(state, viewer, penalty));
}

fn encode_penalty(w: &mut Writer, penalty: Penalty) {
    let (coins, cards, tokens) = match penalty {
        Penalty::Coins(coins) => (f32::from(coins) / 5.0, 0.0, 0.0),
        Penalty::RemoveCard(_) => (0.0, 1.0, 0.0),
        Penalty::LoseVictoryTokens(n) => (0.0, 0.0, f32::from(n) / 2.0),
    };
    w.push(coins);
    w.push(cards);
    w.push(tokens);
}

/// Encode what `action` does with the Edifices into the block `extra`, and a
/// card it returns into v3's columns `base` too.
pub fn encode_action(
    state: &GameState,
    player: PlayerId,
    action: &Action,
    base: &mut [f32],
    extra: &mut [f32],
) {
    assert_eq!(base.len(), ACTION_FEATURES_V3);
    assert_eq!(extra.len(), EDIFICE_ACTION);
    extra.fill(0.0);
    match action {
        Action::BuildWonder {
            stage,
            option,
            edifice,
            ..
        }
        | Action::Leader(LeaderRecruitAction::BuildWonderWithLeader {
            stage,
            option,
            edifice,
            ..
        }) => {
            let wonder = state.wonder_def(state.player(player).wonder);
            let effects = wonder.stage_effects(*stage as usize, *option);
            encode_stage(state, player, effects, *edifice, extra);
        }
        Action::Choose(Pick::Age(age)) => {
            extra[4] = 1.0;
            let mut pawns = [0; AGES];
            pawns[age.index()] = 1;
            encode_pawns(state, player, pawns, is_constructed(state, *age), extra);
        }
        Action::Choose(Pick::Card(card)) => {
            extra[5] = 1.0;
            encode_removed(state, player, *card, base);
        }
        Action::Choose(Pick::Tokens(tokens)) => {
            extra[6] = 1.0;
            for (slot, &lost) in extra[EDIFICE_ACTION - AGES..].iter_mut().zip(tokens) {
                *slot = f32::from(lost);
            }
        }
        _ => {}
    }
}

/// A Wonder stage: the pawn its builder pays for, and the ones it gives (Ur).
fn encode_stage(
    state: &GameState,
    player: PlayerId,
    effects: &[Effect],
    joins: bool,
    extra: &mut [f32],
) {
    let mut pawns = [0u8; AGES];
    for effect in effects {
        if let Effect::EdificePawn(Some(age)) = effect {
            pawns[age.index()] += 1;
        }
    }
    let mut certain = Age::ALL
        .iter()
        .any(|&age| pawns[age.index()] > 0 && is_constructed(state, age));
    if joins {
        let age = leader_age(state);
        let index = age.index();
        let left = state.edifice_pawns_remaining[index];
        let held = state.player(player).edifice.pawns[index];
        let last = left == 1;
        let mut w = Writer { out: extra, at: 0 };
        w.flag(true);
        w.push(f32::from(participation_cost(state, age)) / 5.0);
        w.flag(last);
        w.push(f32::from(left) / f32::from(pawn_count(state.config.players)));
        if held == 0 {
            let id = state.edifice_cards[index].expect("every Age has an Edifice");
            w.at = EDIFICE_ACTION - AGES - 3;
            encode_penalty(&mut w, state.edifice.get(id).penalty);
        }
        // The last pawn pays the ones held before it too.
        pawns[index] += if last { 1 + held } else { 1 };
        certain |= last;
    }
    if pawns != [0; AGES] {
        encode_pawns(state, player, pawns, certain, extra);
    }
}

/// `pawns` taken per Age, and the reward they bring.
fn encode_pawns(
    state: &GameState,
    player: PlayerId,
    pawns: [u8; AGES],
    certain: bool,
    extra: &mut [f32],
) {
    let mut w = Writer {
        out: extra,
        at: 4 + PICKS,
    };
    let mut rewards: Vec<Effect> = Vec::new();
    for (age, &count) in pawns.iter().enumerate() {
        w.push(f32::from(count));
        let id = state.edifice_cards[age].expect("every Age has an Edifice");
        for _ in 0..count {
            rewards.extend_from_slice(&state.edifice.get(id).reward);
        }
    }
    w.flag(certain);
    encode_gain(&mut w, state, player, &rewards);
    let points: i16 = rewards
        .iter()
        .map(|reward| reward_points(state, player, reward))
        .sum();
    w.push(f32::from(points) / 5.0);
}

/// What `reward` adds to `player`'s score if the game ended now.
fn reward_points(state: &GameState, player: PlayerId, reward: &Effect) -> i16 {
    match reward {
        Effect::VictoryToken(age) => match age {
            Age::I => 1,
            Age::II => 3,
            Age::III => 5,
        },
        Effect::DiscardDefeatTokens => i16::from(state.player(player).defeat_tokens),
        scored => crate::apply::points_per_value(state, player, scored),
    }
}

/// The built `card` an unfinished Edifice takes: its Age, its chains and,
/// negated, its gains.
fn encode_removed(state: &GameState, player: PlayerId, card: CardId, base: &mut [f32]) {
    // v3: type (4), card colour (8), card age, chains, stage, gain, payment.
    const AGE: usize = 4 + 8;
    let def = state.card_def(card);
    base.fill(0.0);
    let mut w = Writer { out: base, at: AGE };
    w.push((def.age.index() as f32 + 1.0) / 3.0);
    w.push(def.chains_to.len() as f32 / 2.0);
    w.push(0.0);
    let gain = w.at;
    encode_gain(&mut w, state, player, &def.effects);
    for value in &mut base[gain..gain + GAIN] {
        *value = -*value;
    }
}
