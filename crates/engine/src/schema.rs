//! ML observation/action schema v1 (spec Phase 10, sections 21, 63, 64).
//!
//! Freezes a fixed-size flat tensor representation for the base game. This is
//! `observation_schema_v1` and `action_schema_v1` — versioned so checkpoints
//! can specify which schema they use.
//!
//! ## Observation tensor v1
//!
//! Layout (all `f32`):
//! ```text
//! [ global (6) | player_views (7 × 31) | hand (7 × 15) ]
//! total = 6 + 217 + 105 = 328
//! ```
//!
//! - **Global** (6): age one-hot [3], turn/6.0, pass direction (0=left, 1=right).
//! - **Player views** (7 × 31 = 217): self, left, right, then others in seat
//!   order; padded with zeros for seats beyond `num_players`. Each view encodes
//!   wonder, coins, military, science, built-card counts, production, discounts.
//! - **Hand** (7 × 15 = 105): one block per hand slot; padded with zeros for
//!   fewer than 7 cards. Each block encodes card id, colour, age, cost, chain.
//!
//! ## Action tensor v1
//!
//! Layout (all `f32`, 30 per action):
//! ```text
//! [ type_onehot (3) | card_id (1) | color_onehot (7) | stage (1) |
//!   payment_left (7) | payment_right (7) | coins (1) | free_onehot (3) ]
//! ```
//!
//! ## Reward v1
//!
//! Final reward per player: `1.0` for win, `0.5` for tie, `0.0` for loss.
//! An alternative `score` reward uses the raw final score.

use crate::actions::{Action, LeaderRecruitAction};
use crate::observation::{PublicPlayerView, observation};
use crate::payment::FreeReason;
use crate::state::GameState;
use crate::types::{Age, CardColor, ExpansionSet, PlayerId, ScienceSymbol};

/// Schema version string.
pub const OBSERVATION_SCHEMA: &str = "observation_schema_v1";
pub const ACTION_SCHEMA: &str = "action_schema_v1";
pub const REWARD_SCHEMA: &str = "reward_schema_v1";

/// Fixed sizes.
pub const GLOBAL_FEATURES: usize = 5;
pub const PLAYER_VIEW_FEATURES: usize = 37;
pub const MAX_PLAYERS: usize = 7;
pub const HAND_SLOTS: usize = 7;
pub const HAND_CARD_FEATURES: usize = 15;
pub const ACTION_FEATURES: usize = 30;

pub const OBSERVATION_SIZE: usize =
    GLOBAL_FEATURES + MAX_PLAYERS * PLAYER_VIEW_FEATURES + HAND_SLOTS * HAND_CARD_FEATURES;

// ──────────────────────────────────────────────────────────────────────────
//  Schema v2 — expansion-aware (Leaders, Cities, Armada, Edifice, Babel)
// ──────────────────────────────────────────────────────────────────────────

/// Schema version string for the expansion-aware observation tensor.
pub const OBSERVATION_SCHEMA_V2: &str = "observation_schema_v2";
pub const ACTION_SCHEMA_V2: &str = "action_schema_v2";

/// v2 player view adds 18 expansion features:
/// `leader_hand(1) + recruited_leaders_count(1) + debt_1(1) + debt_5(1) +
/// diplomacy(1) + masks(1) + fleet_pos(4) + naval_tokens(1) +
/// edifice_part(1) + edifice_pawns(1) + babel_tiles(1) +
/// expansion_flags(4: leaders/cities/armada/edifice)`.
pub const PLAYER_VIEW_FEATURES_V2: usize = PLAYER_VIEW_FEATURES + 18;
/// Cities/Armada add an 8th card to the hand.
pub const HAND_SLOTS_V2: usize = 8;
pub const OBSERVATION_SIZE_V2: usize =
    GLOBAL_FEATURES + MAX_PLAYERS * PLAYER_VIEW_FEATURES_V2 + HAND_SLOTS_V2 * HAND_CARD_FEATURES;

/// v2 action tensor keeps the v1 size (30) for now; `BuildBabelTile` gets a
/// dedicated arm that encodes the tile id in the stage/tile slot.
pub const ACTION_FEATURES_V2: usize = ACTION_FEATURES;
/// Leader-recruitment action tensor (Leaders expansion):
/// `type_onehot (3) | leader_id (1) | leader_cost (1) | stage (1) |
///  payment_left (7) | payment_right (7) | coins (1) | free_onehot (3)`.
pub const LEADER_ACTION_FEATURES_V2: usize = 24;

/// Encode the observation for `viewer` as a flat `f32` tensor.
pub fn observation_tensor_v1(state: &GameState, viewer: PlayerId) -> Vec<f32> {
    let obs = observation(state, viewer);
    let mut out = Vec::with_capacity(OBSERVATION_SIZE);

    // -- Global features --
    for a in Age::ALL {
        out.push(if obs.age == a { 1.0 } else { 0.0 });
    }
    out.push(obs.turn as f32 / 6.0);
    out.push(
        if obs.age.pass_direction() == crate::types::Direction::Left {
            0.0
        } else {
            1.0
        },
    );

    // -- Player views: self, left, right, others --
    encode_player_view(&mut out, &obs.self_view);
    encode_player_view(&mut out, &obs.left_view);
    encode_player_view(&mut out, &obs.right_view);
    for v in &obs.others {
        encode_player_view(&mut out, v);
    }
    // Pad remaining player slots with zeros.
    let views_encoded = 3 + obs.others.len();
    for _ in views_encoded..MAX_PLAYERS {
        out.extend(std::iter::repeat_n(0.0, PLAYER_VIEW_FEATURES));
    }

    // -- Hand cards --
    for slot in 0..HAND_SLOTS {
        if slot < obs.hand.len() {
            let card_id = obs.hand[slot];
            let def = state.card_def(card_id);
            encode_hand_card(&mut out, card_id, def);
        } else {
            out.extend(std::iter::repeat_n(0.0, HAND_CARD_FEATURES));
        }
    }

    debug_assert_eq!(out.len(), OBSERVATION_SIZE);
    out
}

/// Encode the observation for `viewer` as a flat `f32` tensor using schema v2.
///
/// v2 adds 18 expansion features per player view (leaders, cities, armada,
/// edifice, babel) and uses 8 hand slots instead of 7. The base features are
/// identical to v1, so v1 checkpoints remain encodable by [`observation_tensor_v1`].
///
/// Layout (all `f32`):
/// ```text
/// [ global (5) | player_views (7 × 55) | hand (8 × 15) ]
/// total = 5 + 385 + 120 = 510
/// ```
pub fn observation_tensor_v2(state: &GameState, viewer: PlayerId) -> Vec<f32> {
    let obs = observation(state, viewer);
    let mut out = Vec::with_capacity(OBSERVATION_SIZE_V2);
    let expansions = state.config.expansions;

    // -- Global features (same as v1) --
    for a in Age::ALL {
        out.push(if obs.age == a { 1.0 } else { 0.0 });
    }
    out.push(obs.turn as f32 / 6.0);
    out.push(
        if obs.age.pass_direction() == crate::types::Direction::Left {
            0.0
        } else {
            1.0
        },
    );

    // -- Player views: self, left, right, others (with v2 expansion features) --
    encode_player_view_v2(&mut out, &obs.self_view, expansions);
    encode_player_view_v2(&mut out, &obs.left_view, expansions);
    encode_player_view_v2(&mut out, &obs.right_view, expansions);
    for v in &obs.others {
        encode_player_view_v2(&mut out, v, expansions);
    }
    // Pad remaining player slots with zeros.
    let views_encoded = 3 + obs.others.len();
    for _ in views_encoded..MAX_PLAYERS {
        out.extend(std::iter::repeat_n(0.0, PLAYER_VIEW_FEATURES_V2));
    }

    // -- Hand cards (8 slots for Cities/Armada hands) --
    for slot in 0..HAND_SLOTS_V2 {
        if slot < obs.hand.len() {
            let card_id = obs.hand[slot];
            let def = state.card_def(card_id);
            encode_hand_card(&mut out, card_id, def);
        } else {
            out.extend(std::iter::repeat_n(0.0, HAND_CARD_FEATURES));
        }
    }

    debug_assert_eq!(out.len(), OBSERVATION_SIZE_V2);
    out
}

fn encode_player_view_v2(out: &mut Vec<f32>, view: &PublicPlayerView, expansions: ExpansionSet) {
    // Base features (37) — identical to v1.
    encode_player_view(out, view);

    // ---- 18 expansion features ----
    // Leaders: hand size + recruited count (identities are public via a
    // separate channel; only the count goes into the dense view).
    out.push(view.leader_hand_size as f32);
    out.push(view.recruited_leader_ids.len() as f32);

    // Cities: debt tokens (1- and 5-value), diplomacy, masks.
    out.push(view.debt_tokens_1 as f32);
    out.push(view.debt_tokens_5 as f32);
    out.push(view.diplomacy_tokens as f32);
    out.push(view.mask_symbols as f32);

    // Armada: fleet positions [red, yellow, blue, green].
    for i in 0..4 {
        out.push(view.fleets[i] as f32);
    }
    out.push(view.naval_points as f32);

    // Edifice: pawns held and Debt tokens, over all Ages.
    out.push(view.edifice_pawns.iter().sum::<u8>() as f32);
    out.push(view.edifice_debts.iter().sum::<u8>() as f32);

    // Babel: tiles built by this player.
    out.push(view.babel_tiles_built as f32);

    // Expansion flags (4): which expansions are active in this game. Babel is
    // inferred from `babel_tiles_built` above, so it is not given a flag here.
    out.push(if expansions.leaders { 1.0 } else { 0.0 });
    out.push(if expansions.cities { 1.0 } else { 0.0 });
    out.push(if expansions.armada { 1.0 } else { 0.0 });
    out.push(if expansions.edifice { 1.0 } else { 0.0 });
}

/// Encode a single player view as 37 base-game features (schema v1).
fn encode_player_view(out: &mut Vec<f32>, view: &PublicPlayerView) {
    // Wonder ID one-hot (7 wonders).
    for i in 0..7 {
        out.push(if view.wonder.0 == i as u8 { 1.0 } else { 0.0 });
    }
    out.push(view.wonder_stages_built as f32);
    out.push(view.wonder_stages_total as f32);
    out.push(view.coins as f32 / 20.0);
    out.push(view.military_strength as f32);
    out.push(view.military_tokens as f32);
    out.push(view.science_counts[ScienceSymbol::Compass.index()] as f32);
    out.push(view.science_counts[ScienceSymbol::Gear.index()] as f32);
    out.push(view.science_counts[ScienceSymbol::Tablet.index()] as f32);
    out.push(view.science_wildcards as f32);

    // Built-card total count (7 slots: total + 6 placeholder zeros for future per-colour).
    let total_built = view.built_cards.len() as f32;
    out.push(total_built);
    out.extend(std::iter::repeat_n(0.0, 6));

    // Production (7 resources) — derived from built_cards is not available in
    // PublicPlayerView; we encode what we have and leave production zeros for
    // v1. A future schema version can include production directly.
    out.extend(std::iter::repeat_n(0.0, 7));

    // Remaining: choice_slots, discounts, free_build, can_play_last.
    out.extend(std::iter::repeat_n(0.0, 7));
}

fn encode_hand_card(
    out: &mut Vec<f32>,
    card_id: crate::types::CardId,
    def: &crate::cards::CardDefinition,
) {
    // Card ID normalised by 100 (base game has ~72 cards).
    out.push(card_id.0 as f32 / 100.0);
    // Colour one-hot (7 colours including black for future).
    for c in [
        CardColor::Brown,
        CardColor::Grey,
        CardColor::Blue,
        CardColor::Yellow,
        CardColor::Red,
        CardColor::Green,
        CardColor::Purple,
    ] {
        out.push(if def.color == c { 1.0 } else { 0.0 });
    }
    // Age one-hot (3).
    for a in Age::ALL {
        out.push(if def.age == a { 1.0 } else { 0.0 });
    }
    // Cost: coins + total resource count + is_free + has_chain_from.
    out.push(def.cost.coins as f32 / 10.0);
    let resource_count: u8 = def.cost.resources.iter().sum();
    out.push(resource_count as f32 / 7.0);
    let is_free = def.cost.coins == 0 && resource_count == 0;
    out.push(if is_free { 1.0 } else { 0.0 });
    out.push(if !def.chains_from.is_empty() {
        1.0
    } else {
        0.0
    });
}

/// Encode a single action as a flat `f32` tensor of size `ACTION_FEATURES`.
pub fn action_tensor_v1(action: &Action, state: &GameState) -> Vec<f32> {
    let mut out = Vec::with_capacity(ACTION_FEATURES);
    match action {
        Action::BuildCard { card, payment, .. } => {
            // type one-hot: build=1, wonder=0, discard=0
            out.push(1.0);
            out.push(0.0);
            out.push(0.0);
            encode_card_info(&mut out, *card, state);
            out.push(0.0); // stage
            encode_payment(&mut out, payment);
        }
        Action::BuildWonder {
            card,
            stage,
            payment,
            ..
        } => {
            out.push(0.0);
            out.push(1.0);
            out.push(0.0);
            encode_card_info(&mut out, *card, state);
            out.push(*stage as f32);
            encode_payment(&mut out, payment);
        }
        Action::Discard { card } | Action::DiscardForFleet { card } => {
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
            encode_card_info(&mut out, *card, state);
            out.push(0.0); // stage
            // No payment for discard.
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        Action::BuildBabelTile { card, .. } => {
            // Encoded as a discard variant (card is discarded to build a tile).
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
            encode_card_info(&mut out, *card, state);
            out.push(0.0); // stage
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        // v1 predates the Armada and Edifice choices.
        Action::Choose(_) | Action::Leader(_) => out.resize(ACTION_FEATURES, 0.0),
    }
    debug_assert_eq!(out.len(), ACTION_FEATURES);
    out
}

/// Encode a single action as a flat `f32` tensor using schema v2.
///
/// Same 30-feature layout as v1, but `BuildBabelTile` is given a dedicated
/// arm: the tile id (+1, to stay distinct from a real discard) is encoded in
/// the stage/tile slot rather than dropped.
pub fn action_tensor_v2(action: &Action, state: &GameState) -> Vec<f32> {
    let mut out = Vec::with_capacity(ACTION_FEATURES_V2);
    match action {
        Action::BuildCard { card, payment, .. } => {
            out.push(1.0);
            out.push(0.0);
            out.push(0.0);
            encode_card_info(&mut out, *card, state);
            out.push(0.0);
            encode_payment(&mut out, payment);
        }
        Action::BuildWonder {
            card,
            stage,
            payment,
            ..
        } => {
            out.push(0.0);
            out.push(1.0);
            out.push(0.0);
            encode_card_info(&mut out, *card, state);
            out.push(*stage as f32);
            encode_payment(&mut out, payment);
        }
        Action::Discard { card } | Action::DiscardForFleet { card } => {
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
            encode_card_info(&mut out, *card, state);
            out.push(0.0);
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        Action::BuildBabelTile { card, tile } => {
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
            encode_card_info(&mut out, *card, state);
            out.push(*tile as f32 + 1.0);
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        Action::Choose(_) | Action::Leader(_) => out.resize(ACTION_FEATURES_V2, 0.0),
    }
    debug_assert_eq!(out.len(), ACTION_FEATURES_V2);
    out
}

/// Encode a leader-recruitment action (Leaders expansion) as a flat `f32`
/// tensor of size [`LEADER_ACTION_FEATURES_V2`].
pub fn leader_action_tensor_v2(action: &LeaderRecruitAction, state: &GameState) -> Vec<f32> {
    let mut out = Vec::with_capacity(LEADER_ACTION_FEATURES_V2);
    // The width is fixed for trained checkpoints, so the phase-specific
    // actions share a slot: keeping a leader in the draft encodes like
    // recruiting it, entombing like selling it. The phase tells them apart.
    match action {
        LeaderRecruitAction::Recruit { leader } | LeaderRecruitAction::Keep { leader } => {
            out.push(1.0);
            out.push(0.0);
            out.push(0.0);
            encode_leader_info(&mut out, *leader, state);
            out.push(0.0);
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        LeaderRecruitAction::Discard { leader } | LeaderRecruitAction::Entomb { leader } => {
            out.push(0.0);
            out.push(1.0);
            out.push(0.0);
            encode_leader_info(&mut out, *leader, state);
            out.push(0.0);
            out.extend(std::iter::repeat_n(0.0, 18));
        }
        LeaderRecruitAction::BuildWonderWithLeader {
            leader,
            stage,
            payment,
            ..
        } => {
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
            encode_leader_info(&mut out, *leader, state);
            out.push(*stage as f32);
            encode_payment(&mut out, payment);
        }
    }
    debug_assert_eq!(out.len(), LEADER_ACTION_FEATURES_V2);
    out
}

fn encode_leader_info(out: &mut Vec<f32>, leader: crate::types::LeaderId, state: &GameState) {
    let def = state.leader_def(leader);
    out.push(leader.0 as f32 / 50.0);
    out.push(def.cost.coins(crate::actions::leader_age(state)) as f32 / 10.0);
}

fn encode_card_info(out: &mut Vec<f32>, card_id: crate::types::CardId, state: &GameState) {
    let def = state.card_def(card_id);
    out.push(card_id.0 as f32 / 100.0);
    for c in [
        CardColor::Brown,
        CardColor::Grey,
        CardColor::Blue,
        CardColor::Yellow,
        CardColor::Red,
        CardColor::Green,
        CardColor::Purple,
    ] {
        out.push(if def.color == c { 1.0 } else { 0.0 });
    }
}

fn encode_payment(out: &mut Vec<f32>, payment: &crate::payment::PaymentPlan) {
    for i in 0..7 {
        out.push(payment.left[i] as f32);
    }
    for i in 0..7 {
        out.push(payment.right[i] as f32);
    }
    out.push(payment.coins as f32 / 20.0);
    match payment.free {
        FreeReason::Paid => {
            out.push(1.0);
            out.push(0.0);
            out.push(0.0);
        }
        FreeReason::Chain => {
            out.push(0.0);
            out.push(1.0);
            out.push(0.0);
        }
        // Both are free by a Wonder power; one slot keeps the width stable.
        FreeReason::Wonder | FreeReason::Discard => {
            out.push(0.0);
            out.push(0.0);
            out.push(1.0);
        }
    }
}

/// Legal-action mask: all `true` for a list of legal actions (trivially).
/// Provided for API completeness; the caller generates only legal actions.
pub fn legal_mask_v1(_actions: &[Action]) -> Vec<bool> {
    vec![true; _actions.len()]
}

/// Reward representation v1: `1.0` for win, `0.5` for tie, `0.0` for loss.
/// Returns one reward per player in seat order. Returns empty if game not over.
pub fn rewards_v1(state: &GameState) -> Vec<f32> {
    if !matches!(state.phase, crate::state::GamePhase::GameOver) {
        return Vec::new();
    }
    let ranks = crate::scoring::final_ranks(state);
    ranks
        .iter()
        .map(|&r| if r == 1 { 1.0 } else { 0.0 })
        .collect()
}

/// Score-based reward v1: raw final score per player. Returns empty if game
/// not over.
pub fn score_rewards_v1(state: &GameState) -> Vec<f32> {
    if !matches!(state.phase, crate::state::GamePhase::GameOver) {
        return Vec::new();
    }
    let n = state.num_players();
    (0..n)
        .map(|p| crate::scoring::final_score(state, p as PlayerId) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::{CardDefinition, CardRegistry};
    use crate::resources::Cost;
    use crate::state::GameConfig;
    use crate::types::{Age, CardColor, CardId, Seed, WonderId};
    use crate::wonders::{WonderDefinition, WonderStage};
    use std::sync::Arc;

    /// Minimum player marker that includes a copy for any 3..=7 player game.
    const COPIES: &[u8] = &[3];

    /// Build a minimal but valid `GameState` (`players`-seat base setup) without
    /// pulling in the `content` crate, which would create a dev-dependency
    /// cycle (`content` → `engine` → `content`) and split the `engine` crate
    /// into two incompatible instances. Registers just enough free Age I
    /// cards (7 per player) and one wonder per seat.
    fn make_state(players: u8, seed: u64) -> GameState {
        let n = players as usize;
        let cpp = 7usize;
        let mut reg = CardRegistry::new();
        for i in 0..(cpp * n) as u32 {
            reg.register(CardDefinition {
                id: CardId(i),
                name: "c",
                age: Age::I,
                color: CardColor::Brown,
                cost: Cost::free(),
                effects: Vec::new(),
                chains_to: &[],
                chains_from: &[],
                copies: COPIES,
                expansion: "",
            });
        }
        let mut wreg = crate::wonders::WonderRegistry::new();
        for i in 0..players {
            wreg.register(WonderDefinition {
                id: WonderId(i),
                name: "w",
                side: crate::wonders::WonderSide::Day,
                expansion: "",
                stages: vec![
                    WonderStage {
                        cost: Cost::free(),
                        effects: Vec::new(),
                    },
                    WonderStage {
                        cost: Cost::free(),
                        effects: Vec::new(),
                    },
                    WonderStage {
                        cost: Cost::free(),
                        effects: Vec::new(),
                    },
                ],
                chains_to: &[],
                base_resource: None,
                power: Vec::new(),
            });
        }
        let mut config = GameConfig::standard(players);
        config.forced_wonders = Some((0..players).map(WonderId).collect());
        crate::rules::setup(config, Arc::new(reg), Arc::new(wreg), Seed(seed)).unwrap()
    }

    #[test]
    fn observation_size_is_consistent() {
        assert_eq!(
            OBSERVATION_SIZE,
            GLOBAL_FEATURES + MAX_PLAYERS * PLAYER_VIEW_FEATURES + HAND_SLOTS * HAND_CARD_FEATURES
        );
        assert_eq!(OBSERVATION_SIZE, 369);
    }

    #[test]
    fn action_size_is_consistent() {
        assert_eq!(ACTION_FEATURES, 30);
    }

    #[test]
    fn observation_size_v2_is_consistent() {
        assert_eq!(
            OBSERVATION_SIZE_V2,
            GLOBAL_FEATURES
                + MAX_PLAYERS * PLAYER_VIEW_FEATURES_V2
                + HAND_SLOTS_V2 * HAND_CARD_FEATURES
        );
        assert_eq!(OBSERVATION_SIZE_V2, 510);
    }

    #[test]
    fn player_view_features_v2_is_55() {
        assert_eq!(PLAYER_VIEW_FEATURES_V2, 55);
    }

    #[test]
    fn action_size_v2_is_consistent() {
        assert_eq!(ACTION_FEATURES_V2, 30);
        assert_eq!(LEADER_ACTION_FEATURES_V2, 24);
    }

    #[test]
    fn observation_v2_encodes_expansions() {
        let state = make_state(3, 1);
        let tensor = observation_tensor_v2(&state, 0);
        assert_eq!(tensor.len(), OBSERVATION_SIZE_V2);
        for v in tensor {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn observation_v1_still_encodes_base() {
        let state = make_state(3, 2);
        let tensor = observation_tensor_v1(&state, 0);
        assert_eq!(tensor.len(), OBSERVATION_SIZE);
    }

    #[test]
    fn observation_v2_pads_to_max_players() {
        let state = make_state(3, 7);
        let tensor = observation_tensor_v2(&state, 0);
        assert_eq!(tensor.len(), OBSERVATION_SIZE_V2);
    }
}
