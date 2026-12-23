//! Exports for the GPU engine (`py7wonders_ml.gpu_engine`, with Leaders in
//! `gpu_leaders` and Edifice in `gpu_edifice`), which reimplements the game in
//! PyTorch and is tested against this engine step by step.
//!
//! `base_content()` hands over the card and Wonder definitions, so the GPU
//! tables are built from the reference data rather than a second copy.
//! `encode_state` writes one table's primitive state as `i32` words (layout
//! below); everything else the GPU engine keeps (production, science,
//! discounts, pending points) it derives from the built cards and stages.

use engine::edifice::Penalty;
use engine::effects::Effect;
use engine::leaders::{LeaderCost, LeaderEffect};
use engine::resources::Cost;
use engine::schema_leaders;
use engine::state::{Decision, GamePhase, GameState, PlayerState};
use engine::types::{
    Age, CardCategory, Direction, ExpansionSet, LeaderId, ResourceCategory, Target,
};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use content::BaseContent;

/// Words before the seats: phase, age index, turn, discard pile length,
/// retired flag, then the RNG's four u64 words as eight u32 halves (low first).
pub const HEADER_WORDS: usize = 16;
/// Words per seat: wonder id, stages built, coins, victory tokens (3),
/// defeat tokens, built a card this age, discard builds owed, hand length,
/// hand (`HAND_MAX`), built count, built card ids (`BUILT_MAX`), the
/// stages built with their second effect (a bit each), padding.
pub const SEAT_WORDS: usize = 48;
pub const HAND_MAX: usize = 7;
pub const BUILT_MAX: usize = 28;
/// The base game deals at most 21 cards per seat, 147 at seven players.
pub const PILE_MAX: usize = 152;

/// Leaders, after the pile: the box's length and its leaders in order, then
/// per seat a hand, a draft hand and the recruited leaders (each a length
/// and its slots), leaders entombed, their points, recruitments and
/// entombments owed, and whether the bank's bonus was paid this turn.
pub const LEADER_BOX_MAX: usize = schema_leaders::LEADERS;
pub const LEADER_HAND_MAX: usize = 7;
pub const LEADER_DRAFT_MAX: usize = 4;
pub const LEADER_SEAT_WORDS: usize = 3 + 2 * LEADER_HAND_MAX + LEADER_DRAFT_MAX + 5;

/// Edifice, after the pile: the Edifice of each Age and the pawns left on
/// each, then per seat its pawns, whether it joined and its debts (each per
/// Age), and what it must pick (0 nothing, 1 a pawn's Age, 2 a card, 3 tokens).
pub const EDIFICE_TABLE_WORDS: usize = 6;
pub const EDIFICE_SEAT_WORDS: usize = 3 * 3 + 1;

pub fn state_words(players: usize, expansions: ExpansionSet) -> usize {
    let mut words = HEADER_WORDS + players * SEAT_WORDS + PILE_MAX;
    if expansions.leaders {
        words += 1 + LEADER_BOX_MAX + players * LEADER_SEAT_WORDS;
    }
    if expansions.edifice {
        words += EDIFICE_TABLE_WORDS + players * EDIFICE_SEAT_WORDS;
    }
    words
}

/// Write `state` into `out` (`state_words` words). Unused slots hold -1.
/// Fails on anything the GPU engine does not model: other expansions and
/// their decisions, Leaders with Edifice, out-of-order stages.
pub fn encode_state(state: &GameState, retired: bool, out: &mut [i32]) -> PyResult<()> {
    let players = state.num_players();
    let expansions = state.config.expansions;
    assert_eq!(
        out.len(),
        state_words(players, expansions),
        "caller sizes the output"
    );
    if expansions.leaders && expansions.edifice {
        return Err(PyValueError::new_err(
            "the GPU engine plays Leaders or Edifice, not both",
        ));
    }
    out.fill(-1);
    let phase = match &state.phase {
        GamePhase::Drafting { .. } => 0,
        GamePhase::DiscardBuild { .. } => 1,
        GamePhase::GameOver => 2,
        GamePhase::LeaderDraft { .. } => 3,
        GamePhase::LeaderRecruitment { .. } => 4,
        GamePhase::LeaderPower { .. } => 5,
        GamePhase::Choice { .. } if expansions.edifice => 6,
        GamePhase::EdificePenalty { .. } => 7,
        other => {
            return Err(PyValueError::new_err(format!(
                "the GPU engine does not model {other:?}"
            )));
        }
    };
    if state.discarded.len() > PILE_MAX {
        return Err(PyValueError::new_err("discard pile exceeds PILE_MAX"));
    }
    out[0] = phase;
    out[1] = state.age.index() as i32;
    // Turn 0: the steps a recruitment opens before the Age's first turn.
    out[2] = match state.phase {
        GamePhase::LeaderPower { turn: 0, .. } | GamePhase::DiscardBuild { turn: 0, .. } => 0,
        _ => i32::from(state.turn),
    };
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
        seat[11 + HAND_MAX + BUILT_MAX] = i32::from(stages.second_mask);
    }
    let pile = &mut out[HEADER_WORDS + players * SEAT_WORDS..];
    for (slot, card) in state.discarded.iter().enumerate() {
        pile[slot] = card.0 as i32;
    }
    if expansions.leaders {
        encode_leaders(state, &mut pile[PILE_MAX..])?;
    }
    if expansions.edifice {
        encode_edifices(state, &mut pile[PILE_MAX..])?;
    }
    Ok(())
}

/// The Edifice words of `state`, laid out as at `EDIFICE_TABLE_WORDS`.
fn encode_edifices(state: &GameState, out: &mut [i32]) -> PyResult<()> {
    let (table, seats) = out.split_at_mut(EDIFICE_TABLE_WORDS);
    for age in Age::ALL {
        let index = age.index();
        let id = state.edifice_cards[index].expect("every Age has an Edifice");
        table[index] = i32::from(id);
        table[3 + index] = i32::from(state.edifice_pawns_remaining[index]);
    }
    for (player, seat) in state
        .players
        .iter()
        .zip(seats.chunks_mut(EDIFICE_SEAT_WORDS))
    {
        for age in 0..3 {
            seat[age] = i32::from(player.edifice.pawns[age]);
            seat[3 + age] = i32::from(player.edifice.participated[age]);
            seat[6 + age] = i32::from(player.edifice.debts[age]);
        }
        seat[9] = pick_word(player)?;
    }
    Ok(())
}

/// What `player` must pick; see `EDIFICE_TABLE_WORDS`. What a card or token
/// pick asks for follows from the Edifice.
fn pick_word(player: &PlayerState) -> PyResult<i32> {
    match player.decisions.as_slice() {
        [] => Ok(0),
        [Decision::PawnAge] => Ok(1),
        [Decision::RemoveCard(_)] => Ok(2),
        [Decision::LoseVictoryTokens(_)] => Ok(3),
        other => Err(PyValueError::new_err(format!(
            "the GPU engine does not model {other:?}"
        ))),
    }
}

/// The leader words of `state`, laid out as at `LEADER_BOX_MAX`.
fn encode_leaders(state: &GameState, out: &mut [i32]) -> PyResult<()> {
    let (boxed, seats) = out.split_at_mut(1 + LEADER_BOX_MAX);
    list_words(&state.leader_box, boxed)?;
    for (player, seat) in state
        .players
        .iter()
        .zip(seats.chunks_mut(LEADER_SEAT_WORDS))
    {
        let (hand, rest) = seat.split_at_mut(1 + LEADER_HAND_MAX);
        let (draft, rest) = rest.split_at_mut(1 + LEADER_DRAFT_MAX);
        let (recruited, rest) = rest.split_at_mut(1 + LEADER_HAND_MAX);
        list_words(&player.leader_hand, hand)?;
        list_words(&player.leader_draft, draft)?;
        list_words(&player.recruited_leaders, recruited)?;
        rest[0] = player.entombed_leaders.len() as i32;
        rest[1] = player
            .entombed_leaders
            .iter()
            .map(|&leader| i32::from(state.leader_def(leader).cost.entomb_points()))
            .sum();
        rest[2] = i32::from(player.leader_recruits_pending);
        rest[3] = i32::from(player.entombs_pending);
        rest[4] = i32::from(player.bank_bonus_used);
    }
    Ok(())
}

/// `leaders`' length, then their ids.
fn list_words(leaders: &[LeaderId], out: &mut [i32]) -> PyResult<()> {
    if leaders.len() >= out.len() {
        return Err(PyValueError::new_err(
            "more leaders than the export's slots",
        ));
    }
    out[0] = leaders.len() as i32;
    for (slot, leader) in leaders.iter().enumerate() {
        out[1 + slot] = leader.0 as i32;
    }
    Ok(())
}

/// The base game's cards and Wonder sides as plain Python data:
/// `{"cards": [...], "wonders": [...]}`. Each card is a dict with `id`,
/// `name`, `age` (0-2), `color` (index), `cost` (coins then 7 resources),
/// `effects`, `chain_sources` (ids whose building makes this card free),
/// `chains_to` (how many cards this one makes free),
/// `copies` and `expansion`; each Wonder side has `id`, `name`, `night`,
/// `expansion`, `base_resource` (-1 for none), `stages` (cost, effects),
/// `second_effects` (per stage, what its builder may take instead; empty for
/// an ordinary stage) and `power`. Effects are tuples `(kind, a, b, c)`; kinds outside the base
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
            .enumerate()
            .map(|(i, s)| (cost_words(&s.cost), effects_to_py(def.stage_effects(i, 0))))
            .collect();
        wonder.set_item("stages", stages)?;
        let second: Vec<Vec<EffectWords>> = (0..def.num_stages())
            .map(|i| match def.stage_options(i) {
                1 => Vec::new(),
                _ => effects_to_py(def.stage_effects(i, 1)),
            })
            .collect();
        wonder.set_item("second_effects", second)?;
        wonder.set_item("power", effects_to_py(&def.power))?;
        wonder.set_item("chains_to", def.chains_to.to_vec())?;
        wonders.append(wonder)?;
    }
    let out = PyDict::new(py);
    out.set_item("cards", cards)?;
    out.set_item("wonders", wonders)?;
    Ok(out.into_any().unbind())
}

/// The leaders as plain Python data, in id order: `id`, `name`, `expansion`,
/// `cost` (-1 for the Age's number), `entomb_points`, `gains` (what recruiting
/// it shows as gained, effect tuples as in `base_content`) and `power`, a
/// tuple `(kind, a, b)` for what card effects cannot say (`"none"` if all is
/// in `gains`). `first_id` is the embedding id of leader 0.
#[pyfunction]
pub fn leader_content(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let content = BaseContent::build();
    let leaders = pyo3::types::PyList::empty(py);
    for def in content.leaders.all() {
        let leader = PyDict::new(py);
        leader.set_item("id", def.id.0)?;
        leader.set_item("name", def.name)?;
        leader.set_item("expansion", def.expansion)?;
        let cost = match def.cost {
            LeaderCost::Coins(coins) => i32::from(coins),
            LeaderCost::Age => -1,
        };
        leader.set_item("cost", cost)?;
        leader.set_item("entomb_points", def.cost.entomb_points())?;
        leader.set_item("gains", effects_to_py(&schema_leaders::gains(&def.effect)))?;
        leader.set_item("power", leader_power(&def.effect))?;
        leaders.append(leader)?;
    }
    let out = PyDict::new(py);
    out.set_item("first_id", content.cards.all().len() + 1)?;
    out.set_item("leaders", leaders)?;
    Ok(out.into_any().unbind())
}

/// The Edifices as plain Python data, in id order: `id`, `name`, `age` (0-2),
/// `cost`, `reward` (effect tuples as in `base_content`) and `penalty`, a
/// tuple `(kind, a)`: `coins` and `tokens` with how many, `card` with the
/// colour. `first_removed_id` is the embedding id of giving card 0 back at a
/// table without Leaders, and `pick_id` that of a pick that names no card.
#[pyfunction]
pub fn edifice_content(py: Python<'_>) -> PyResult<Py<PyAny>> {
    let content = BaseContent::build();
    let edifices = pyo3::types::PyList::empty(py);
    for id in 0..content.edifice.count() as u8 {
        let def = content.edifice.get(id);
        let edifice = PyDict::new(py);
        edifice.set_item("id", def.id)?;
        edifice.set_item("name", def.name)?;
        edifice.set_item("age", def.age.index())?;
        edifice.set_item("cost", def.cost)?;
        edifice.set_item("reward", effects_to_py(&def.reward))?;
        let penalty = match def.penalty {
            Penalty::Coins(coins) => ("coins", usize::from(coins)),
            Penalty::RemoveCard(color) => ("card", color as usize),
            Penalty::LoseVictoryTokens(n) => ("tokens", usize::from(n)),
        };
        edifice.set_item("penalty", penalty)?;
        edifices.append(edifice)?;
    }
    let out = PyDict::new(py);
    out.set_item("first_removed_id", content.cards.all().len() + 1)?;
    out.set_item("pick_id", 2 * content.cards.all().len() + 1)?;
    out.set_item("edifices", edifices)?;
    Ok(out.into_any().unbind())
}

/// A leader's effect as `(kind, a, b)`; see `leader_content`. Categories are
/// `category_index`'s, sets of them bit masks.
fn leader_power(effect: &LeaderEffect) -> (String, i32, i32) {
    let kind = |name: &str, a: i32, b: i32| (name.to_string(), a, b);
    match effect {
        LeaderEffect::Standard(_) | LeaderEffect::FlatVp(_) | LeaderEffect::Science(_) => {
            kind("none", 0, 0)
        }
        LeaderEffect::VpPerWonderStage(n) => kind(
            "points_per",
            category_index(CardCategory::Wonder),
            i32::from(*n),
        ),
        LeaderEffect::VpPerCard {
            category,
            multiplier,
        } => kind(
            "points_per",
            category_index(*category),
            i32::from(*multiplier),
        ),
        LeaderEffect::VpPerCardSet {
            categories,
            multiplier,
        } => {
            let mask = categories
                .iter()
                .fold(0, |mask, &category| mask | 1 << category_index(category));
            kind("points_per_set", mask, i32::from(*multiplier))
        }
        LeaderEffect::VpIfMostCards { category, points } => kind(
            "points_if_most",
            category_index(*category),
            i32::from(*points),
        ),
        LeaderEffect::VpBonusPerVictoryToken(n) => kind("points_per_token", i32::from(*n), 0),
        LeaderEffect::VpPerThreeCoins(n) => kind("points_per_3_coins", i32::from(*n), 0),
        LeaderEffect::VpWithoutDefeats(n) => kind("points_without_defeats", i32::from(*n), 0),
        LeaderEffect::VpIfOnlyLeader(n) => kind("points_if_only", i32::from(*n), 0),
        LeaderEffect::VpPerTokenPair => kind("points_per_token_pair", 0, 0),
        LeaderEffect::VpIfRichest(n) => kind("points_if_richest", i32::from(*n), 0),
        LeaderEffect::VpBonusPerScienceSet(n) => kind("set_bonus", i32::from(*n), 0),
        LeaderEffect::ScienceSwap => kind("swap", 0, 0),
        LeaderEffect::ScienceMostOwned => kind("most_owned", 0, 0),
        LeaderEffect::BankPurchase => kind("bank_purchase", 0, 0),
        LeaderEffect::FreeLeaderRecruitment => kind("free_leaders", 0, 0),
        LeaderEffect::FreePurpleCards => kind("free_purple", 0, 0),
        LeaderEffect::FreeBuildFromDiscard => kind("solomon", 0, 0),
        LeaderEffect::CoinsPerYellowBuilt(n) => kind("coins_per_yellow", i32::from(*n), 0),
        LeaderEffect::CoinsPerVictoryToken(n) => kind("coins_per_token", i32::from(*n), 0),
        LeaderEffect::CoinsPerChainBuild(n) => kind("coins_per_chain", i32::from(*n), 0),
        LeaderEffect::FewerResources(category) => kind("fewer", category_index(*category), 0),
        LeaderEffect::VictoryTokenNow => kind("token_now", 0, 0),
        LeaderEffect::ClearDefeats => kind("clear_defeats", 0, 0),
        LeaderEffect::BankBonus(n) => kind("bank_bonus", i32::from(*n), 0),
        LeaderEffect::TradeRefund => kind("trade_refund", 0, 0),
        LeaderEffect::DeflectDefeats => kind("deflect_defeats", 0, 0),
        // Dealt only with Cities, which the GPU engine does not play.
        LeaderEffect::CoinsAndLossPerAge(_)
        | LeaderEffect::CoinsPerBlackBuilt(_)
        | LeaderEffect::FreeBlackCardPerAge
        | LeaderEffect::WonderStageCoins => kind("cities", 0, 0),
    }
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
        Effect::FreeLeaders => kind("free_leaders", 0, 0, 0),
        Effect::LeaderDiscount { own, neighbours } => kind(
            "leader_discount",
            i32::from(*own),
            i32::from(*neighbours),
            0,
        ),
        Effect::DrawLeaders(n) => kind("draw_leaders", i32::from(*n), 0, 0),
        Effect::RecruitLeader => kind("recruit_leader", 0, 0, 0),
        Effect::EntombLeader => kind("entomb_leader", 0, 0, 0),
        // The Age, -1 where the player picks it.
        Effect::EdificePawn(age) => kind(
            "edifice_pawn",
            age.map_or(-1, |age| age.index() as i32),
            0,
            0,
        ),
        Effect::VictoryToken(age) => kind("victory_token", age.index() as i32, 0, 0),
        Effect::DiscardDefeatTokens => kind("clear_defeats", 0, 0, 0),
        Effect::PointsPerBrownGreySet(n) => kind("points_per_brown_grey_set", i32::from(*n), 0, 0),
        Effect::PointsPerDistinctColor(n) => kind("points_per_color", i32::from(*n), 0, 0),
        Effect::CopyGuild => kind("copy_guild", 0, 0, 0),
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
