//! Exports for the GPU engine (`py7wonders_ml.gpu_engine`), which reimplements
//! the base game in PyTorch and is tested against this engine step by step.
//!
//! `base_content()` hands over the card and Wonder definitions, so the GPU
//! tables are built from the reference data rather than a second copy.
//! `encode_state` writes one table's primitive state as `i32` words (layout
//! below); everything else the GPU engine keeps (production, science,
//! discounts, pending points) it derives from the built cards and stages.

use engine::effects::Effect;
use engine::resources::Cost;
use engine::state::{GamePhase, GameState};
use engine::types::{CardCategory, Direction, ResourceCategory, Target};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use content::BaseContent;

/// Words before the seats: phase, age index, turn, discard pile length,
/// retired flag, then the RNG's four u64 words as eight u32 halves (low first).
pub const HEADER_WORDS: usize = 16;
/// Words per seat: wonder id, stages built, coins, victory tokens (3),
/// defeat tokens, built a card this age, discard builds owed, hand length,
/// hand (`HAND_MAX`), built count, built card ids (`BUILT_MAX`), padding.
pub const SEAT_WORDS: usize = 48;
pub const HAND_MAX: usize = 7;
pub const BUILT_MAX: usize = 28;
/// The base game deals at most 21 cards per seat, 147 at seven players.
pub const PILE_MAX: usize = 152;

pub fn state_words(players: usize) -> usize {
    HEADER_WORDS + players * SEAT_WORDS + PILE_MAX
}

/// Write `state` into `out` (`state_words(players)` words). Unused slots hold -1.
/// Fails on anything the GPU engine does not model: expansions, decisions,
/// out-of-order stages.
pub fn encode_state(state: &GameState, retired: bool, out: &mut [i32]) -> PyResult<()> {
    let players = state.num_players();
    assert_eq!(out.len(), state_words(players), "caller sizes the output");
    out.fill(-1);
    let phase = match &state.phase {
        GamePhase::Drafting { .. } => 0,
        GamePhase::DiscardBuild { .. } => 1,
        GamePhase::GameOver => 2,
        other => {
            return Err(PyValueError::new_err(format!(
                "the GPU engine models base-game phases only, not {other:?}"
            )));
        }
    };
    if state.discarded.len() > PILE_MAX {
        return Err(PyValueError::new_err("discard pile exceeds PILE_MAX"));
    }
    out[0] = phase;
    out[1] = state.age.index() as i32;
    out[2] = i32::from(state.turn);
    out[3] = state.discarded.len() as i32;
    out[4] = i32::from(retired);
    for (i, word) in state.rng.words().iter().enumerate() {
        out[5 + 2 * i] = (*word & 0xFFFF_FFFF) as u32 as i32;
        out[6 + 2 * i] = (*word >> 32) as u32 as i32;
    }
    for p in 0..players {
        let seat = &mut out[HEADER_WORDS + p * SEAT_WORDS..HEADER_WORDS + (p + 1) * SEAT_WORDS];
        let player = &state.players[p];
        let stages = &player.wonder_stages;
        let built_stages = stages.built();
        if stages.any_order || u32::from(stages.built_mask) != (1u32 << built_stages) - 1 {
            return Err(PyValueError::new_err(
                "the GPU engine builds stages in order",
            ));
        }
        if !player.decisions.is_empty() {
            return Err(PyValueError::new_err("the GPU engine has no decisions"));
        }
        let hand = &state.hands[p];
        let built: Vec<_> = player.built_cards.iter().collect();
        if hand.len() > HAND_MAX || built.len() > BUILT_MAX {
            return Err(PyValueError::new_err(
                "hand or city exceeds the export's slots",
            ));
        }
        seat[0] = player.wonder.0 as i32;
        seat[1] = i32::from(built_stages);
        seat[2] = i32::from(player.coins);
        for age in 0..3 {
            seat[3 + age] = i32::from(player.victory_tokens[age]);
        }
        seat[6] = i32::from(player.defeat_tokens);
        seat[7] = i32::from(player.built_card_this_age);
        seat[8] = i32::from(player.discard_builds_owed);
        seat[9] = hand.len() as i32;
        for (slot, card) in hand.iter().enumerate() {
            seat[10 + slot] = card.0 as i32;
        }
        seat[10 + HAND_MAX] = built.len() as i32;
        for (slot, card) in built.iter().enumerate() {
            seat[11 + HAND_MAX + slot] = card.0 as i32;
        }
    }
    let pile = &mut out[HEADER_WORDS + players * SEAT_WORDS..];
    for (slot, card) in state.discarded.iter().enumerate() {
        pile[slot] = card.0 as i32;
    }
    Ok(())
}

/// The base game's cards and Wonder sides as plain Python data:
/// `{"cards": [...], "wonders": [...]}`. Each card is a dict with `id`,
/// `name`, `age` (0-2), `color` (index), `cost` (coins then 7 resources),
/// `effects`, `chain_sources` (ids whose building makes this card free),
/// `chains_to` (how many cards this one makes free),
/// `copies` and `expansion`; each Wonder side has `id`, `name`, `night`,
/// `expansion`, `base_resource` (-1 for none), `stages` (cost, effects) and
/// `power`. Effects are tuples `(kind, a, b, c)`; kinds outside the base
/// game come back as `("other", ...)` for the caller to reject.
#[pyfunction]
pub fn base_content(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let content = BaseContent::build();
    let cards = pyo3::types::PyList::empty(py);
    for def in content.cards.all() {
        if def.name.is_empty() {
            continue;
        }
        let card = PyDict::new(py);
        card.set_item("id", def.id.0)?;
        card.set_item("name", def.name)?;
        card.set_item("age", def.age.index())?;
        card.set_item("color", def.color as usize)?;
        card.set_item("cost", cost_words(&def.cost))?;
        card.set_item("effects", effects_to_py(&def.effects))?;
        let sources: Vec<u32> = content
            .cards
            .chain_sources(def.id)
            .iter()
            .map(|c| c.0)
            .collect();
        card.set_item("chain_sources", sources)?;
        card.set_item("chains_to", def.chains_to.len())?;
        card.set_item("copies", def.copies.to_vec())?;
        card.set_item("expansion", def.expansion)?;
        cards.append(card)?;
    }
    let wonders = pyo3::types::PyList::empty(py);
    for def in content.wonders.all() {
        if def.name.is_empty() {
            continue;
        }
        let wonder = PyDict::new(py);
        wonder.set_item("id", def.id.0)?;
        wonder.set_item("name", def.name)?;
        wonder.set_item("night", def.side == engine::wonders::WonderSide::Night)?;
        wonder.set_item("expansion", def.expansion)?;
        wonder.set_item(
            "base_resource",
            def.base_resource.map_or(-1, |r| r.index() as i32),
        )?;
        let stages: Vec<(Vec<i32>, Vec<EffectWords>)> = def
            .stages
            .iter()
            .map(|s| (cost_words(&s.cost), effects_to_py(&s.effects)))
            .collect();
        wonder.set_item("stages", stages)?;
        wonder.set_item("power", effects_to_py(&def.power))?;
        wonder.set_item("chains_to", def.chains_to.to_vec())?;
        wonders.append(wonder)?;
    }
    let out = PyDict::new(py);
    out.set_item("cards", cards)?;
    out.set_item("wonders", wonders)?;
    Ok(out.into_any().unbind())
}

fn cost_words(cost: &Cost) -> Vec<i32> {
    let mut words = vec![i32::from(cost.coins)];
    words.extend(cost.resources.iter().map(|&n| i32::from(n)));
    words
}

/// An effect as `(kind, a, b, c)`; see `base_content`.
type EffectWords = (String, i32, i32, i32);

fn effects_to_py(effects: &[Effect]) -> Vec<EffectWords> {
    effects.iter().map(effect_to_py).collect()
}

fn effect_to_py(effect: &Effect) -> EffectWords {
    let kind = |name: &str, a: i32, b: i32, c: i32| (name.to_string(), a, b, c);
    match effect {
        Effect::Coins(n) => kind("coins", i32::from(*n), 0, 0),
        Effect::VictoryPoints(n) => kind("vp", i32::from(*n), 0, 0),
        Effect::Produce(r) => kind("produce", r.index() as i32, 0, 0),
        Effect::ProduceChoice(choice) => kind(
            "choice",
            i32::from(choice.allowed.0),
            i32::from(choice.amount),
            0,
        ),
        Effect::Military(n) => kind("military", i32::from(*n), 0, 0),
        Effect::Science(s) => kind("science", s.index() as i32, 0, 0),
        Effect::Discount {
            direction,
            category,
        } => kind(
            "discount",
            direction_index(*direction),
            resource_category_index(*category),
            0,
        ),
        Effect::PointsPer {
            target,
            category,
            multiplier,
        } => kind(
            "points_per",
            target_index(*target),
            category_index(*category),
            i32::from(*multiplier),
        ),
        Effect::CoinsPer {
            target,
            category,
            multiplier,
        } => kind(
            "coins_per",
            target_index(*target),
            category_index(*category),
            i32::from(*multiplier),
        ),
        Effect::WildcardScience => kind("wildcard", 0, 0, 0),
        Effect::VictoryPointsIfWonderComplete(n) => kind("vp_if_complete", i32::from(*n), 0, 0),
        Effect::PlayLastCard => kind("play_last_card", 0, 0, 0),
        Effect::BuildFromDiscard => kind("build_from_discard", 0, 0, 0),
        Effect::FreeFirstCardOfEachColor => kind("free_first_of_color", 0, 0, 0),
        Effect::FreeFirstCardOfEachAge => kind("free_first_of_age", 0, 0, 0),
        Effect::FreeLastCardOfEachAge => kind("free_last_of_age", 0, 0, 0),
        other => (format!("other:{other:?}"), 0, 0, 0),
    }
}

fn direction_index(direction: Direction) -> i32 {
    match direction {
        Direction::Left => 0,
        Direction::Right => 1,
    }
}

fn resource_category_index(category: ResourceCategory) -> i32 {
    match category {
        ResourceCategory::Raw => 0,
        ResourceCategory::Manufactured => 1,
        ResourceCategory::Any => 2,
    }
}

/// Self, Left, Right, Neighbours, SelfAndNeighbours as 0-4.
fn target_index(target: Target) -> i32 {
    match target {
        Target::Self_ => 0,
        Target::Left => 1,
        Target::Right => 2,
        Target::Neighbours => 3,
        Target::SelfAndNeighbours => 4,
    }
}

/// The eight colours as 0-7 (CardColor order), Wonder stages 8, any colour 9.
fn category_index(category: CardCategory) -> i32 {
    match category {
        CardCategory::Brown => 0,
        CardCategory::Grey => 1,
        CardCategory::Blue => 2,
        CardCategory::Yellow => 3,
        CardCategory::Red => 4,
        CardCategory::Green => 5,
        CardCategory::Purple => 6,
        CardCategory::Black => 7,
        CardCategory::Wonder => 8,
        CardCategory::Any => 9,
    }
}
