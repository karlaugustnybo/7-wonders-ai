//! ML schema v3: observation and per-action features for action-scoring
//! policies.
//!
//! v1/v2 encode a `PublicPlayerView` and leave production, colour counts and
//! discounts as zeros, and they identify a card only by `id / 100`. v3 reads
//! [`GameState`] directly and describes each legal action by what it *gains*
//! the player (effects of the built card or Wonder stage) plus how it is paid,
//! next to an integer card id for a learned embedding.
//!
//! The encoders write into caller-owned slices so a batched environment can
//! fill one preallocated buffer without allocating per decision.
//!
//! ## Observation v3 (`OBSERVATION_SIZE_V3` floats)
//!
//! ```text
//! [ global (7) | seats (7 × 42) | hand colours (8) ]
//! ```
//!
//! Seats are ordered by distance from the viewer: self, left, right, left²,
//! right², left³, right³. Seats beyond the player count are zero (their
//! `present` flag is 0).
//!
//! ## Action v3 (`ACTION_FEATURES_V3` floats + one card id)
//!
//! ```text
//! [ type (4) | card colour (8) | card age (1) | chains (1) | stage (1) |
//!   gain (25) | payment (6) ]
//! ```
//!
//! `gain` summarises what the action adds: the card's effects for a build,
//! the stage's effects for a Wonder, nothing for a discard or Babel tile.
//! The card id is reported separately as `id + 1`; 0 is reserved for padding.

use crate::actions::Action;
use crate::apply::{count_category, points_per_value, target_seats};
use crate::effects::Effect;
use crate::payment::{FreeReason, PaymentPlan};
use crate::scoring::final_score;
use crate::state::{GamePhase, GameState};
use crate::types::{Age, CardColor, Direction, PlayerId, ResourceCategory};

pub const OBSERVATION_SCHEMA_V3: &str = "observation_schema_v3";
pub const ACTION_SCHEMA_V3: &str = "action_schema_v3";

pub const GLOBAL_FEATURES_V3: usize = 7;
pub const SEAT_FEATURES_V3: usize = 42;
pub const SEATS_V3: usize = 7;
pub const HAND_FEATURES_V3: usize = 8;
pub const OBSERVATION_SIZE_V3: usize =
    GLOBAL_FEATURES_V3 + SEATS_V3 * SEAT_FEATURES_V3 + HAND_FEATURES_V3;

/// Other seats in `hands_v3`, in `seat_order_v3` order without the viewer.
pub const HAND_SEATS_V3: usize = SEATS_V3 - 1;
/// Card slots per hand in `hands_v3`; a base-game hand starts with 7.
pub const HAND_CARDS_V3: usize = 7;

const GAIN_FEATURES_V3: usize = 25;
/// Optional per-action block from `encode_pass_gain_v3`.
pub const PASS_GAIN_FEATURES_V3: usize = GAIN_FEATURES_V3;
pub const ACTION_FEATURES_V3: usize = 4 + 8 + 1 + 1 + 1 + GAIN_FEATURES_V3 + 6;

const COLORS: [CardColor; 8] = [
    CardColor::Brown,
    CardColor::Grey,
    CardColor::Blue,
    CardColor::Yellow,
    CardColor::Red,
    CardColor::Green,
    CardColor::Purple,
    CardColor::Black,
];

/// Number of distinct card ids the action encoder can emit, padding included.
/// Size a card embedding table with this.
pub fn card_vocab_size_v3(state: &GameState) -> usize {
    state.cards.len() + 1
}

/// The integer card id reported for `action` (`id + 1`; 0 means padding,
/// also returned for an [`Action::Choose`], which plays no card and whose id
/// `schema_edifice` gives).
pub fn action_card_id_v3(action: &Action) -> u32 {
    action.card().map_or(0, |card| card.0 + 1)
}

/// Seats ordered by distance from `viewer`: self, left, right, left², right², ….
/// Each seat appears once, so the result has `num_players` entries.
pub fn seat_order_v3(state: &GameState, viewer: PlayerId) -> ([PlayerId; SEATS_V3], usize) {
    let n = state.num_players();
    assert!(n <= SEATS_V3, "schema v3 supports at most {SEATS_V3} seats");
    let mut order = [viewer; SEATS_V3];
    let mut count = 1;
    let (mut left, mut right) = (viewer, viewer);
    // At most n - 1 steps per side; each step adds at most one new seat.
    for _ in 1..n {
        left = state.left(left);
        if !order[..count].contains(&left) {
            order[count] = left;
            count += 1;
        }
        right = state.right(right);
        if !order[..count].contains(&right) {
            order[count] = right;
            count += 1;
        }
        if count == n {
            break;
        }
    }
    assert_eq!(count, n, "seat order must cover every seat");
    (order, count)
}

/// Encode `viewer`'s observation into `out` (length `OBSERVATION_SIZE_V3`).
pub fn encode_observation_v3(state: &GameState, viewer: PlayerId, out: &mut [f32]) {
    let n = state.num_players();
    let scores: [i16; SEATS_V3] = std::array::from_fn(|seat| {
        if seat < n {
            final_score(state, seat as PlayerId)
        } else {
            0
        }
    });
    let mut seats = [0.0f32; SEATS_V3 * SEAT_FEATURES_V3];
    encode_seats_v3(state, &scores[..n], &mut seats[..n * SEAT_FEATURES_V3]);
    encode_observation_from_seats_v3(state, viewer, &seats[..n * SEAT_FEATURES_V3], out);
}

/// Every seat's block of the observation in seat id order, so a batch can
/// encode a table's seats once and share them between its viewers
/// (`encode_observation_from_seats_v3`). `scores` holds each seat's
/// `final_score`; `out` has `num_players * SEAT_FEATURES_V3` floats.
pub fn encode_seats_v3(state: &GameState, scores: &[i16], out: &mut [f32]) {
    let n = state.num_players();
    assert_eq!(scores.len(), n);
    assert_eq!(out.len(), n * SEAT_FEATURES_V3);
    out.fill(0.0);
    for (seat, block) in out
        .as_chunks_mut::<SEAT_FEATURES_V3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let mut w = Writer { out: block, at: 0 };
        encode_seat(&mut w, state, seat as PlayerId, scores[seat]);
    }
}

/// `viewer`'s observation from seat blocks made by `encode_seats_v3` for
/// the same state; equal to `encode_observation_v3`.
pub fn encode_observation_from_seats_v3(
    state: &GameState,
    viewer: PlayerId,
    seats: &[f32],
    out: &mut [f32],
) {
    assert_eq!(out.len(), OBSERVATION_SIZE_V3);
    assert_eq!(seats.len(), state.num_players() * SEAT_FEATURES_V3);
    out.fill(0.0);
    let mut w = Writer { out, at: 0 };

    let age = match state.age {
        Age::I => 0,
        Age::II => 1,
        Age::III => 2,
    };
    w.one_hot(age, 3);
    w.push(state.turn as f32 / 6.0);
    w.push(state.num_players() as f32 / 7.0);
    let hand = &state.hands[viewer as usize];
    w.push(hand.len() as f32 / 7.0);
    w.push(state.discarded.len() as f32 / 20.0);
    debug_assert_eq!(w.at, GLOBAL_FEATURES_V3);

    let (order, count) = seat_order_v3(state, viewer);
    for (slot, &seat) in order[..count].iter().enumerate() {
        let source = seat as usize * SEAT_FEATURES_V3;
        let target = GLOBAL_FEATURES_V3 + slot * SEAT_FEATURES_V3;
        w.out[target..target + SEAT_FEATURES_V3]
            .copy_from_slice(&seats[source..source + SEAT_FEATURES_V3]);
    }
    w.at = GLOBAL_FEATURES_V3 + SEATS_V3 * SEAT_FEATURES_V3;

    let mut colors = [0u8; 8];
    for &card in hand {
        colors[color_index(state.card_def(card).color)] += 1;
    }
    for c in colors {
        w.push(c as f32 / 3.0);
    }
    debug_assert_eq!(w.at, OBSERVATION_SIZE_V3);
}

fn encode_seat(w: &mut Writer, state: &GameState, seat: PlayerId, score: i16) {
    let start = w.at;
    let p = state.player(seat);
    w.push(1.0); // present
    w.push(p.coins as f32 / 10.0);
    w.push(p.military_strength as f32 / 5.0);
    w.push(p.military_points() as f32 / 10.0);
    for c in p.science.counts {
        w.push(c as f32 / 4.0);
    }
    w.push(p.science.wildcards as f32 / 2.0);

    let mut colors = [0u8; 8];
    for id in p.built_cards.iter() {
        colors[color_index(state.card_def(id).color)] += 1;
    }
    for c in colors {
        w.push(c as f32 / 5.0);
    }

    for r in 0..7 {
        w.push(p.production.fixed[r] as f32 / 3.0);
    }
    for r in 0..7 {
        w.push(p.production.choice_supply(1 << r) as f32 / 3.0);
    }

    let mut discounts = [0.0f32; 4]; // left raw, left manufactured, right raw, right manufactured
    for d in &p.discounts {
        let base = if d.direction == Direction::Left { 0 } else { 2 };
        let (raw, manufactured) = match d.category {
            ResourceCategory::Raw => (true, false),
            ResourceCategory::Manufactured => (false, true),
            ResourceCategory::Any => (true, true),
        };
        if raw {
            discounts[base] = 1.0;
        }
        if manufactured {
            discounts[base + 1] = 1.0;
        }
    }
    for d in discounts {
        w.push(d);
    }

    w.push(p.wonder_stages.built() as f32 / 4.0);
    w.push((p.wonder_stages.max - p.wonder_stages.built()) as f32 / 4.0);
    w.flag(p.can_play_last_card);
    w.flag(p.free_first_of_color);
    w.flag(p.free_first_of_age);
    w.flag(p.free_last_of_age);
    w.flag(p.built_card_this_age);
    w.push(score as f32 / 50.0);
    debug_assert_eq!(w.at - start, SEAT_FEATURES_V3);
}

/// Encode one legal action of `player` into `out` (length `ACTION_FEATURES_V3`).
pub fn encode_action_v3(state: &GameState, player: PlayerId, action: &Action, out: &mut [f32]) {
    assert_eq!(out.len(), ACTION_FEATURES_V3);
    out.fill(0.0);
    let mut w = Writer { out, at: 0 };
    // v3 predates the Armada and Edifice choices: a pick encodes as all
    // zeros, and the naval and Edifice parts only through the payment
    // (`schema_edifice` adds the Edifice's).
    let Some(card) = action.card() else {
        return;
    };
    let def = state.card_def(card);

    let kind = match action {
        Action::BuildCard { .. } => 0,
        Action::BuildWonder { .. } => 1,
        Action::Discard { .. } | Action::DiscardForFleet { .. } => 2,
        Action::BuildBabelTile { .. } => 3,
        Action::Choose(_) | Action::Leader(_) => unreachable!("it plays no card"),
    };
    w.one_hot(kind, 4);
    // The card's identity matters for every type (denying it to a neighbour),
    // so its colour is set even when it is buried or discarded.
    w.one_hot(color_index(def.color), 8);
    w.push(match def.age {
        Age::I => 1.0 / 3.0,
        Age::II => 2.0 / 3.0,
        Age::III => 1.0,
    });
    w.push(def.chains_to.len() as f32 / 2.0);

    match action {
        Action::BuildCard { payment, .. } => {
            w.push(0.0);
            encode_gain(&mut w, state, player, &def.effects);
            encode_payment(&mut w, payment);
        }
        Action::BuildWonder {
            stage,
            option,
            payment,
            ..
        } => {
            w.push((*stage as f32 + 1.0) / 4.0);
            let wonder = state.wonder_def(state.player(player).wonder);
            let effects = wonder.stage_effects(*stage as usize, *option);
            encode_gain(&mut w, state, player, effects);
            encode_payment(&mut w, payment);
        }
        Action::Discard { .. }
        | Action::DiscardForFleet { .. }
        | Action::Choose(_)
        | Action::Leader(_) => {}
        Action::BuildBabelTile { tile, .. } => w.push((*tile as f32 + 1.0) / 10.0),
    }
    debug_assert!(w.at <= ACTION_FEATURES_V3);
}

/// What the action's card would give the seat this hand passes to next, as
/// the same gain summary `encode_action_v3` gives the player: the card every
/// action takes out of the hand is the one that neighbour no longer gets.
/// `out` has `PASS_GAIN_FEATURES_V3` floats; all zero for an action without
/// a card.
pub fn encode_pass_gain_v3(state: &GameState, player: PlayerId, action: &Action, out: &mut [f32]) {
    assert_eq!(out.len(), PASS_GAIN_FEATURES_V3);
    out.fill(0.0);
    let Some(card) = action.card() else {
        return;
    };
    let next = match state.age.pass_direction() {
        Direction::Left => state.left(player),
        Direction::Right => state.right(player),
    };
    let mut w = Writer { out, at: 0 };
    encode_gain(&mut w, state, next, &state.card_def(card).effects);
    debug_assert_eq!(w.at, PASS_GAIN_FEATURES_V3);
}

/// Write the `GAIN_FEATURES_V3` summary of `effects` as gained by `player` now.
pub(crate) fn encode_gain(w: &mut Writer, state: &GameState, player: PlayerId, effects: &[Effect]) {
    let start = w.at;
    let mut vp_flat = 0i32;
    let mut vp_conditional = 0i32;
    let mut shields = 0i32;
    let mut science = [0u8; 3];
    let mut wildcard = 0u8;
    let mut fixed = [0u8; 7];
    let mut choice = [0u8; 7];
    let mut coins = 0i32;
    let mut discount_raw = 0u8;
    let mut discount_manufactured = 0u8;
    let mut special = 0u8;
    for effect in effects {
        match effect {
            Effect::VictoryPoints(n) => vp_flat += *n as i32,
            Effect::PointsPer { .. } | Effect::VictoryPointsIfWonderComplete(_) => {
                vp_conditional += points_per_value(state, player, effect) as i32;
            }
            Effect::Military(n) => shields += *n as i32,
            Effect::Science(s) => science[s.index()] += 1,
            Effect::WildcardScience => wildcard += 1,
            Effect::Produce(r) => fixed[r.index()] += 1,
            Effect::ProduceChoice(c) => {
                for (r, slot) in choice.iter_mut().enumerate() {
                    if c.allowed.0 & (1 << r) != 0 {
                        *slot += c.amount;
                    }
                }
            }
            Effect::Coins(n) => coins += *n as i32,
            Effect::CoinsPer {
                target,
                category,
                multiplier,
            } => {
                let count: i32 = target_seats(state, player, *target)
                    .into_iter()
                    .map(|seat| count_category(state, seat, *category) as i32)
                    .sum();
                coins += count * *multiplier as i32;
            }
            Effect::Discount { category, .. } => match category {
                ResourceCategory::Raw => discount_raw += 1,
                ResourceCategory::Manufactured => discount_manufactured += 1,
                ResourceCategory::Any => {
                    discount_raw += 1;
                    discount_manufactured += 1;
                }
            },
            _ => special += 1,
        }
    }
    w.push(vp_flat as f32 / 5.0);
    w.push(vp_conditional as f32 / 5.0);
    w.push(shields as f32 / 2.0);
    for s in science {
        w.push(s as f32);
    }
    w.push(wildcard as f32);
    for r in fixed {
        w.push(r as f32);
    }
    for r in choice {
        w.push(r as f32);
    }
    w.push(coins as f32 / 5.0);
    w.push(discount_raw as f32 / 2.0);
    w.push(discount_manufactured as f32 / 2.0);
    w.push(special as f32);
    debug_assert_eq!(w.at - start, GAIN_FEATURES_V3);
}

pub(crate) fn encode_payment(w: &mut Writer, payment: &PaymentPlan) {
    w.push(payment.coins_left as f32 / 5.0);
    w.push(payment.coins_right as f32 / 5.0);
    w.push(payment.coins as f32 / 5.0);
    let free = match payment.free {
        FreeReason::Paid => 0,
        FreeReason::Chain => 1,
        FreeReason::Wonder | FreeReason::Discard => 2,
    };
    w.one_hot(free, 3);
}

fn color_index(color: CardColor) -> usize {
    COLORS
        .iter()
        .position(|&c| c == color)
        .expect("every colour is in COLORS")
}

/// Sequential writer over a zeroed slice; overruns panic via slice indexing.
pub(crate) struct Writer<'a> {
    pub(crate) out: &'a mut [f32],
    pub(crate) at: usize,
}

impl Writer<'_> {
    pub(crate) fn push(&mut self, value: f32) {
        self.out[self.at] = value;
        self.at += 1;
    }

    pub(crate) fn flag(&mut self, value: bool) {
        self.push(if value { 1.0 } else { 0.0 });
    }

    pub(crate) fn one_hot(&mut self, index: usize, width: usize) {
        assert!(index < width);
        self.out[self.at + index] = 1.0;
        self.at += width;
    }
}

/// Encode every action in `actions` for `player` as rows of
/// `ACTION_FEATURES_V3`, returning the rows and their card ids.
pub fn action_tensors_v3(
    state: &GameState,
    player: PlayerId,
    actions: &[Action],
) -> (Vec<f32>, Vec<u32>) {
    let mut features = vec![0.0; actions.len() * ACTION_FEATURES_V3];
    let (rows, rest) = features.as_chunks_mut::<ACTION_FEATURES_V3>();
    debug_assert!(rest.is_empty());
    for (action, row) in actions.iter().zip(rows) {
        encode_action_v3(state, player, action, row);
    }
    let ids = actions.iter().map(action_card_id_v3).collect();
    (features, ids)
}

/// Whether `viewer` held the hand now at `seat` earlier this age, and so
/// knows its cards. Hands rotate once per drafting turn, starting at turn
/// 1, so on turn `t` the hand at `seat` has passed through the `t - 1`
/// seats behind it.
pub fn hand_known_v3(state: &GameState, viewer: PlayerId, seat: usize) -> bool {
    let GamePhase::Drafting { age, turn } = state.phase else {
        return false;
    };
    let n = state.num_players();
    let viewer = viewer as usize;
    // How far `seat` sits downstream of `viewer` in this age's passing direction.
    let distance = match age.pass_direction() {
        Direction::Left => (seat + n - viewer) % n,
        Direction::Right => (viewer + n - seat) % n,
    };
    assert!(turn >= 1, "drafting turns start at 1");
    distance >= 1 && distance < turn as usize
}

/// The other seats' hands as card ids + 1 (0 = empty slot), one row of
/// `HAND_CARDS_V3` per seat in `seat_order_v3` order without the viewer
/// (left, right, left², …): `HAND_SEATS_V3 * HAND_CARDS_V3` ids in `out`.
///
/// Without `oracle` only hands the viewer held this age are written, which
/// is exactly what a player remembers; the rest stay 0. With `oracle` every
/// hand is written. That is hidden information, for a critic that trains
/// on it and is never used to act.
pub fn encode_hands_v3(state: &GameState, viewer: PlayerId, oracle: bool, out: &mut [i32]) {
    assert_eq!(out.len(), HAND_SEATS_V3 * HAND_CARDS_V3);
    out.fill(0);
    let (order, count) = seat_order_v3(state, viewer);
    for (slot, &seat) in order[1..count].iter().enumerate() {
        if !oracle && !hand_known_v3(state, viewer, seat as usize) {
            continue;
        }
        let hand = &state.hands[seat as usize];
        assert!(hand.len() <= HAND_CARDS_V3, "a hand outgrew HAND_CARDS_V3");
        let row = &mut out[slot * HAND_CARDS_V3..(slot + 1) * HAND_CARDS_V3];
        for (id, card) in row.iter_mut().zip(hand) {
            *id = card.0 as i32 + 1;
        }
    }
}

/// Convenience wrapper returning a fresh observation vector.
pub fn observation_tensor_v3(state: &GameState, viewer: PlayerId) -> Vec<f32> {
    let mut out = vec![0.0; OBSERVATION_SIZE_V3];
    encode_observation_v3(state, viewer, &mut out);
    out
}
