//! `track` and `table_view`: rebuild a real table from one seat's log
//! (`agents::tracker`) and describe it for the table-tracker app.
//!
//! ```python
//! steps = [
//!     # Leaders only: four draft rounds, then a recruitment before each age.
//!     ("draft", hand_leader_ids, kept_leader_id),
//!     ("recruit", hand_leader_ids, [(seat, "recruit", leader_id, 0, 0),
//!                                   (seat, "wonder", None, 1, 0), ...], drawn_leader_ids),
//!     ("turn", hand_ids, [(seat, "build", card_id, coins_left, coins_right, olympia_free),
//!                         (seat, "wonder", None, 2, 0, False), ...], drawn_leader_ids),
//!     ("discard_build", seat, card_id),  # or None: declined
//!     ("leader_power", [(seat, "entomb", leader_id, 0, 0)]),
//!     # Edifice only: every seat that owes a choice. Ur's pawn goes to an Age, a
//!     # penalty takes a card or victory tokens (how many of each Age's).
//!     ("choose", [(seat, "age", [2]), (seat, "card", [card_id]), (seat, "tokens", [1, 1, 0])]),
//! ]
//! try:
//!     state = py7wonders.track(wonder_ids, viewer, steps, current_hand_ids,
//!                              leaders=True, leader_hand=current_leader_ids)
//! except ValueError as error:
//!     step, message = error.args
//! view = py7wonders.table_view(state, viewer)
//! venv.load(0, state)   # continue it in a VecEnv: policy, search
//! ```

use agents::snapshot::{
    self, EdificeSeat, EdificeStep, Edifices, LeaderStep, Leaders, Seat, Snapshot,
};
use agents::tracker::{self, LeaderPlay, LeaderPlayKind, Log, Play, PlayKind, Step};
use content::BaseContent;
use engine::actions::{Action, LeaderRecruitAction, Pick, leader_legal_actions, legal_actions};
use engine::edifice::{Penalty, is_constructed};
use engine::effects::Effect;
use engine::leaders::{LeaderCost, LeaderEffect};
use engine::payment::FreeReason;
use engine::scoring::score_breakdown;
use engine::state::{GamePhase, GameState};
use engine::types::{Age, CardCategory, CardId, LeaderId, PlayerId, Resource, Target, WonderId};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

use crate::PyGameState;

/// A play as Python passes it: seat, kind, card or None, coins to the left
/// and right neighbours, built free with Olympia. The kinds are "build",
/// "discard", "wonder" and, for a stage's second effect where it offers two
/// (Carthage), "wonder_second"; "wonder_join" and "wonder_second_join" also
/// join the Age's Edifice.
type PlayTuple = (u8, String, Option<u32>, u16, u16, bool);
/// A leader play: seat, kind ("recruit", "wonder", "wonder_second",
/// "discard", "entomb"; a stage may join the Edifice as in [`PlayTuple`]),
/// leader or None, coins to the left and right neighbours.
type LeaderPlayTuple = (u8, String, Option<u32>, u16, u16);
/// An Edifice choice: seat, kind ("age", "card", "tokens"), and what it picks:
/// the Age (1-3), the card given up, or how many tokens of each Age.
type PickTuple = (u8, String, Vec<u32>);

/// Rebuild the game a seat logged; raises `ValueError(step, message)` when
/// no game fits the log. With `before`, the table just before that step,
/// its hidden cards still guessed from the whole log (`tracker::track_before`).
/// With `fill_seed`, the hidden cards are a seeded uniform guess in place of
/// the lowest ids (`Log::fill_seed`). `last_card_first` is BGA's order at an
/// age's end (`Log::last_card_first`). `edifices` are the three Ages' Edifices
/// (`edifice_catalog` ids) at an Edifice table.
// Python passes each of these by name, so their count does not hurt the call sites.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (wonders, viewer, steps, hand=None, leaders=false, leader_hand=None, before=None, pile=None, fill_seed=None, last_card_first=false, expert_leaders=false, leaders_unseen=false, edifices=None))]
pub fn track(
    wonders: Vec<u8>,
    viewer: u8,
    steps: Vec<Bound<'_, PyAny>>,
    hand: Option<Vec<u32>>,
    leaders: bool,
    leader_hand: Option<Vec<u32>>,
    before: Option<usize>,
    pile: Option<Vec<u32>>,
    fill_seed: Option<u64>,
    last_card_first: bool,
    expert_leaders: bool,
    leaders_unseen: bool,
    edifices: Option<[u8; 3]>,
) -> PyResult<PyGameState> {
    if steps.len() > tracker::STEPS_MAX {
        return Err(PyValueError::new_err((
            0usize,
            "the log is longer than any game",
        )));
    }
    let content = BaseContent::build();
    let steps = steps
        .iter()
        .enumerate()
        .map(|(index, step)| {
            parse_step(step).map_err(|message| PyValueError::new_err((index, message)))
        })
        .collect::<PyResult<Vec<Step>>>()?;
    let log = Log {
        wonders: wonders.into_iter().map(WonderId).collect(),
        viewer: viewer as PlayerId,
        steps,
        hand: hand.map(cards),
        leaders,
        expert_leaders,
        leaders_unseen,
        leader_hand: leader_hand.map(leader_ids),
        pile: pile.map(cards),
        fill_seed,
        last_card_first,
        edifices,
    };
    check_ids(&log, content.cards.len(), content.wonders.count())?;
    let (cards, wonders) = (content.cards, content.wonders);
    let (leaders, edifices) = (content.leaders, content.edifice);
    match before {
        None => tracker::track(&log, cards, wonders, leaders, edifices),
        Some(index) => tracker::track_before(&log, index, cards, wonders, leaders, edifices),
    }
    .map(PyGameState)
    .map_err(|error| PyValueError::new_err((error.step, error.message)))
}

/// `(card ids, stages built, coins, victories per age, defeats, bits of the
/// stages whose second effect was taken)`.
type SeatTuple = (Vec<u32>, u8, u16, [u8; 3], u8, u8);

/// Of a Leaders table: `(Expert leaders in the deck, the viewer's hand,
/// leaders seen passing in the draft, step, each seat's leaders)`. The step is
/// `"recruit"` or `"leader_power"` when the viewer is asked for it, and a
/// seat's leaders are those recruited and those entombed since.
type LeadersTuple = (
    bool,
    Vec<u32>,
    Vec<u32>,
    Option<String>,
    Vec<(Vec<u32>, Vec<u32>)>,
);

/// Of an Edifice table: `(the Ages' Edifices, pawns left on each, step, per
/// seat its pawns, whether it paid to join and its debts, each per Age)`. The
/// step is `"age"` when the viewer picks a pawn's Age, `"penalty"` when they
/// give up a card or tokens.
type EdificesTuple = ([u8; 3], [u8; 3], Option<String>, Vec<EdificeSeatTuple>);
type EdificeSeatTuple = ([u8; 3], [bool; 3], [u8; 3]);

/// A table rebuilt from how it stands (`agents::snapshot`), for when its log
/// does not replay. `hands` holds what is known of each hand, the viewer's
/// whole; `pile` is the whole discard pile when the viewer builds from it.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (wonders, viewer, age, turn, seats, hands, discarded, pile=None, seed=0, leaders=None, edifices=None))]
pub fn table_state(
    wonders: Vec<u8>,
    viewer: u8,
    age: u8,
    turn: u8,
    seats: Vec<SeatTuple>,
    hands: Vec<Vec<u32>>,
    discarded: usize,
    pile: Option<Vec<u32>>,
    seed: u64,
    leaders: Option<LeadersTuple>,
    edifices: Option<EdificesTuple>,
) -> PyResult<PyGameState> {
    let content = BaseContent::build();
    let count = content.cards.len();
    let known = |ids: &[u32]| ids.iter().all(|&id| (id as usize) < count);
    if !seats.iter().all(|seat| known(&seat.0))
        || !hands.iter().all(|hand| known(hand))
        || !pile.iter().all(|pile| known(pile))
    {
        return Err(PyValueError::new_err("unknown card id"));
    }
    if wonders
        .iter()
        .any(|&id| usize::from(id) >= content.wonders.count())
    {
        return Err(PyValueError::new_err("unknown wonder id"));
    }
    let age = *Age::ALL
        .get(usize::from(age).wrapping_sub(1))
        .ok_or_else(|| PyValueError::new_err(format!("there is no age {age}")))?;
    let (leaders, seat_leaders) = match leaders {
        Some(told) => {
            let (leaders, each) = parse_leaders(told, content.leaders.count())?;
            (Some(leaders), each)
        }
        None => (None, vec![Default::default(); seats.len()]),
    };
    if seat_leaders.len() != seats.len() {
        return Err(PyValueError::new_err("every seat needs its leaders"));
    }
    let snapshot = Snapshot {
        wonders: wonders.into_iter().map(WonderId).collect(),
        viewer: viewer as PlayerId,
        age,
        turn,
        seats: seats
            .into_iter()
            .zip(seat_leaders)
            .map(|(seat, (leaders, entombed))| {
                let (built, stages, coins, victories, defeats, second_effects) = seat;
                Seat {
                    cards: cards(built),
                    stages,
                    second_effects,
                    coins,
                    victories,
                    defeats,
                    leaders,
                    entombed,
                }
            })
            .collect(),
        hands: hands.into_iter().map(cards).collect(),
        discarded,
        pile: pile.map(cards),
        leaders,
        edifices: edifices.map(parse_edifices).transpose()?,
        seed,
    };
    snapshot::rebuild(
        &snapshot,
        content.cards,
        content.wonders,
        content.leaders,
        content.edifice,
    )
    .map(PyGameState)
    .map_err(PyValueError::new_err)
}

fn parse_edifices(told: EdificesTuple) -> PyResult<Edifices> {
    let (cards, pawns_left, step, seats) = told;
    let step = match step.as_deref() {
        None => None,
        Some("age") => Some(EdificeStep::PawnAge),
        Some("penalty") => Some(EdificeStep::Penalty),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "{other:?} is not an Edifice step"
            )));
        }
    };
    let seats = seats
        .into_iter()
        .map(|(pawns, participated, debts)| EdificeSeat {
            pawns,
            participated,
            debts,
        })
        .collect();
    Ok(Edifices {
        cards,
        pawns_left,
        seats,
        step,
    })
}

type SeatLeaders = (Vec<LeaderId>, Vec<LeaderId>);

fn parse_leaders(told: LeadersTuple, count: usize) -> PyResult<(Leaders, Vec<SeatLeaders>)> {
    let (expert, hand, seen, step, seats) = told;
    let step = match step.as_deref() {
        None => None,
        Some("recruit") => Some(LeaderStep::Recruitment),
        Some("leader_power") => Some(LeaderStep::Power),
        Some(other) => {
            return Err(PyValueError::new_err(format!(
                "{other:?} is not a leader step"
            )));
        }
    };
    let known = |ids: &[u32]| ids.iter().all(|&id| (id as usize) < count);
    if !seats.iter().all(|(a, b)| known(a) && known(b)) || !known(&hand) || !known(&seen) {
        return Err(PyValueError::new_err("unknown leader id"));
    }
    let leaders = Leaders {
        expert,
        hand: leader_ids(hand),
        seen: leader_ids(seen),
        step,
    };
    let seats = seats
        .into_iter()
        .map(|(recruited, entombed)| (leader_ids(recruited), leader_ids(entombed)))
        .collect();
    Ok((leaders, seats))
}

fn cards(ids: Vec<u32>) -> Vec<CardId> {
    ids.into_iter().map(CardId).collect()
}

fn leader_ids(ids: Vec<u32>) -> Vec<LeaderId> {
    ids.into_iter().map(LeaderId).collect()
}

fn parse_step(step: &Bound<'_, PyAny>) -> Result<Step, String> {
    let kind: String = step
        .get_item(0)
        .and_then(|kind| kind.extract())
        .map_err(|_| "a step starts with its kind".to_string())?;
    match kind.as_str() {
        "turn" => {
            let (_, hand, plays, drawn): (String, Option<Vec<u32>>, Vec<PlayTuple>, Vec<u32>) =
                step.extract().map_err(|e| {
                    format!("a turn is (\"turn\", hand, plays, drawn leaders): {e}")
                })?;
            Ok(Step::Turn {
                hand: hand.map(cards),
                plays: plays
                    .into_iter()
                    .map(parse_play)
                    .collect::<Result<_, _>>()?,
                drawn: leader_ids(drawn),
            })
        }
        "draft" => {
            let (_, hand, keep): (String, Vec<u32>, Option<u32>) = step
                .extract()
                .map_err(|e| format!("a draft round is (\"draft\", hand, kept leader): {e}"))?;
            Ok(Step::Draft {
                hand: leader_ids(hand),
                keep: keep.map(LeaderId),
            })
        }
        "recruit" => {
            let (_, hand, plays, drawn): (String, Vec<u32>, Vec<LeaderPlayTuple>, Vec<u32>) =
                step.extract().map_err(|e| {
                    format!("a recruitment is (\"recruit\", hand, plays, drawn leaders): {e}")
                })?;
            Ok(Step::Recruit {
                hand: leader_ids(hand),
                plays: parse_leader_plays(plays)?,
                drawn: leader_ids(drawn),
            })
        }
        "leader_power" => {
            let (_, plays): (String, Vec<LeaderPlayTuple>) = step
                .extract()
                .map_err(|e| format!("a leader power is (\"leader_power\", plays): {e}"))?;
            Ok(Step::LeaderPower {
                plays: parse_leader_plays(plays)?,
            })
        }
        "discard_build" => {
            let (_, seat, card): (String, u8, Option<u32>) = step
                .extract()
                .map_err(|e| format!("a discard build is (\"discard_build\", seat, card): {e}"))?;
            Ok(Step::DiscardBuild {
                seat: seat as PlayerId,
                card: card.map(CardId),
            })
        }
        "choose" => {
            let (_, picks): (String, Vec<PickTuple>) = step
                .extract()
                .map_err(|e| format!("a choice is (\"choose\", picks): {e}"))?;
            Ok(Step::Choose {
                picks: picks
                    .into_iter()
                    .map(parse_pick)
                    .collect::<Result<_, _>>()?,
            })
        }
        other => Err(format!("unknown step kind {other:?}")),
    }
}

fn parse_pick((seat, kind, picked): PickTuple) -> Result<(PlayerId, Pick), String> {
    let small = |n: u32| u8::try_from(n).map_err(|_| format!("{n} is too large to pick"));
    let pick = match (kind.as_str(), picked.as_slice()) {
        ("age", &[age]) => Age::ALL
            .get((age as usize).wrapping_sub(1))
            .map(|&age| Pick::Age(age))
            .ok_or_else(|| format!("there is no age {age}"))?,
        ("card", &[card]) => Pick::Card(CardId(card)),
        ("tokens", &[first, second, third]) => {
            Pick::Tokens([small(first)?, small(second)?, small(third)?])
        }
        _ => return Err(format!("unknown choice {kind:?} {picked:?}")),
    };
    Ok((seat as PlayerId, pick))
}

/// Whether a stage's play kind joins the Age's Edifice, and which of the
/// stage's effects it takes; `None` for any other kind.
fn stage_kind(kind: &str) -> Option<(u8, bool)> {
    STAGE_KINDS
        .iter()
        .find(|(name, ..)| *name == kind)
        .map(|&(_, option, joins)| (option, joins))
}

fn parse_play(
    (seat, kind, card, coins_left, coins_right, wonder_free): PlayTuple,
) -> Result<Play, String> {
    let kind = match kind.as_str() {
        "build" => PlayKind::Build,
        "discard" => PlayKind::Discard,
        other => {
            let (option, joins) =
                stage_kind(other).ok_or_else(|| format!("unknown play kind {other:?}"))?;
            PlayKind::Wonder { option, joins }
        }
    };
    Ok(Play {
        seat: seat as PlayerId,
        kind,
        card: card.map(CardId),
        coins_left,
        coins_right,
        wonder_free,
    })
}

fn parse_leader_plays(plays: Vec<LeaderPlayTuple>) -> Result<Vec<LeaderPlay>, String> {
    plays
        .into_iter()
        .map(|(seat, kind, leader, coins_left, coins_right)| {
            let kind = match kind.as_str() {
                "recruit" => LeaderPlayKind::Recruit,
                "discard" => LeaderPlayKind::Discard,
                "entomb" => LeaderPlayKind::Entomb,
                other => {
                    let (option, joins) = stage_kind(other)
                        .ok_or_else(|| format!("unknown leader play kind {other:?}"))?;
                    LeaderPlayKind::Wonder { option, joins }
                }
            };
            Ok(LeaderPlay {
                seat: seat as PlayerId,
                kind,
                leader: leader.map(LeaderId),
                coins_left,
                coins_right,
            })
        })
        .collect()
}

/// Reject ids outside the registries before the engine indexes with them.
/// The tracker checks leader ids itself.
fn check_ids(log: &Log, cards_len: usize, wonders_len: usize) -> PyResult<()> {
    let fail = |step: usize, message: String| Err(PyValueError::new_err((step, message)));
    if let Some(wonder) = log.wonders.iter().find(|w| w.0 as usize >= wonders_len) {
        return fail(0, format!("unknown wonder id {}", wonder.0));
    }
    let bad = |card: &CardId| card.0 as usize >= cards_len;
    for (index, step) in log.steps.iter().enumerate() {
        let ids: Vec<CardId> = match step {
            Step::Turn { hand, plays, .. } => hand
                .iter()
                .flatten()
                .copied()
                .chain(plays.iter().filter_map(|play| play.card))
                .collect(),
            Step::DiscardBuild { card, .. } => card.iter().copied().collect(),
            Step::Choose { picks } => picks
                .iter()
                .filter_map(|(_, pick)| match pick {
                    Pick::Card(card) => Some(*card),
                    _ => None,
                })
                .collect(),
            Step::Draft { .. } | Step::Recruit { .. } | Step::LeaderPower { .. } => Vec::new(),
        };
        if let Some(card) = ids.iter().find(|card| bad(card)) {
            return fail(index, format!("unknown card id {}", card.0));
        }
    }
    let pending = log.hand.iter().chain(&log.pile).flatten();
    if let Some(card) = pending.into_iter().find(|card| bad(card)) {
        return fail(log.steps.len(), format!("unknown card id {}", card.0));
    }
    Ok(())
}

/// How `seat` could play `card` now: `(kind, coins_left, coins_right,
/// free)` with `free` one of "paid", "chain", "wonder" (Olympia), each way
/// once. The card need not be in the seat's tracked hand, whose hidden cards
/// are a guess; `card=None` asks for the wonder stage and discard, which
/// any card allows.
#[pyfunction]
#[pyo3(signature = (state, seat, card=None))]
pub fn play_options(
    state: &PyGameState,
    seat: usize,
    card: Option<u32>,
) -> PyResult<Vec<(&'static str, u16, u16, &'static str)>> {
    let mut state = state.0.clone();
    if seat >= state.num_players() {
        return Err(PyValueError::new_err(format!(
            "seat {seat} is not at the table"
        )));
    }
    if card.is_some_and(|card| card as usize >= state.cards.len()) {
        return Err(PyValueError::new_err("unknown card id"));
    }
    let hand = &mut state.hands[seat];
    let Some(&held) = hand.first() else {
        return Ok(Vec::new());
    };
    let card = CardId(card.unwrap_or(held.0));
    if !hand.contains(&card) {
        hand[0] = card;
    }
    let mut options = Vec::new();
    for action in legal_actions(&state, seat as PlayerId) {
        let option = match action {
            Action::BuildCard {
                card: c,
                payment,
                naval: false,
            } if c == card => (
                "build",
                payment.coins_left,
                payment.coins_right,
                free_name(payment.free),
            ),
            Action::BuildWonder {
                card: c,
                option,
                payment,
                naval: false,
                edifice,
                ..
            } if c == card => (
                wonder_kind(option, edifice),
                payment.coins_left,
                payment.coins_right,
                free_name(payment.free),
            ),
            Action::Discard { card: c } if c == card => ("discard", 0, 0, "paid"),
            _ => continue,
        };
        if !options.contains(&option) {
            options.push(option);
        }
    }
    Ok(options)
}

/// How `seat` could play `leader` on the leader step now: `(kind,
/// coins_left, coins_right)` with `kind` one of "recruit", "wonder",
/// "discard", "entomb" or another stage kind ([`STAGE_KINDS`]), each way once. Like [`play_options`], the leader
/// need not be in the seat's tracked hand, whose hidden leaders are a
/// guess; `leader=None` asks how a face-down leader could go (a wonder
/// stage or a sale).
#[pyfunction]
#[pyo3(signature = (state, seat, leader=None))]
pub fn leader_play_options(
    state: &PyGameState,
    seat: usize,
    leader: Option<u32>,
) -> PyResult<Vec<(&'static str, u16, u16)>> {
    let mut state = state.0.clone();
    if seat >= state.num_players() {
        return Err(PyValueError::new_err(format!(
            "seat {seat} is not at the table"
        )));
    }
    if leader.is_some_and(|leader| leader as usize >= state.leaders.count()) {
        return Err(PyValueError::new_err("unknown leader id"));
    }
    let player = &mut state.players[seat];
    let entombing = player.entombs_pending > 0;
    let held = if entombing {
        &player.recruited_leaders
    } else {
        &player.leader_hand
    };
    let Some(&first) = held.first() else {
        return Ok(Vec::new());
    };
    let leader = LeaderId(leader.unwrap_or(first.0));
    if !entombing && !player.leader_hand.contains(&leader) {
        player.leader_hand[0] = leader;
    }
    let mut options = Vec::new();
    for action in leader_legal_actions(&state, seat as PlayerId) {
        let option = match action {
            LeaderRecruitAction::Recruit { leader: l } if l == leader => ("recruit", 0, 0),
            LeaderRecruitAction::Discard { leader: l } if l == leader => ("discard", 0, 0),
            LeaderRecruitAction::Entomb { leader: l } if l == leader => ("entomb", 0, 0),
            LeaderRecruitAction::BuildWonderWithLeader {
                leader: l,
                option,
                payment,
                naval: false,
                edifice,
                ..
            } if l == leader => (
                wonder_kind(option, edifice),
                payment.coins_left,
                payment.coins_right,
            ),
            _ => continue,
        };
        if !options.contains(&option) {
            options.push(option);
        }
    }
    Ok(options)
}

/// The play kinds that build a stage: name, which of its effects it takes,
/// whether it joins the Age's Edifice.
const STAGE_KINDS: [(&str, u8, bool); 4] = [
    ("wonder", 0, false),
    ("wonder_second", 1, false),
    ("wonder_join", 0, true),
    ("wonder_second_join", 1, true),
];

/// The play kind of building a stage for its `option`-th effect.
fn wonder_kind(option: u8, joins: bool) -> &'static str {
    STAGE_KINDS
        .iter()
        .find(|&&(_, o, j)| (o, j) == (option, joins))
        .expect("a stage offers at most two effects")
        .0
}

fn free_name(free: FreeReason) -> &'static str {
    match free {
        FreeReason::Paid => "paid",
        FreeReason::Chain => "chain",
        FreeReason::Wonder => "wonder",
        FreeReason::Discard => "discard",
    }
}

/// A card for the pickers: id, name, age (1-3), colour, effects.
type CatalogCard = (u32, &'static str, usize, String, Vec<EffectTuple>);
/// One effect for the app to draw: kind, amount, and the names it refers to
/// (resources, a science symbol, a direction and category, ...). A kind the
/// app has no symbol for is "other" with the effect's debug text as name.
type EffectTuple = (&'static str, i32, Vec<String>);
/// A wonder board side for the pickers: id, name, side.
type CatalogWonder = (u8, &'static str, String);

/// The base game's cards and wonder boards for the app's pickers:
/// `(cards, wonders)`, cards as `(id, name, age, colour, effects)` and boards as
/// `(id, name, side)`, both in id order. Names repeat across ages and sides.
#[pyfunction]
pub fn catalog() -> (Vec<CatalogCard>, Vec<CatalogWonder>) {
    let content = BaseContent::build();
    let cards = content
        .cards
        .all()
        .iter()
        .filter(|def| !def.name.is_empty() && def.expansion.is_empty())
        .map(|def| {
            (
                def.id.0,
                def.name,
                def.age.index() + 1,
                format!("{:?}", def.color).to_lowercase(),
                def.effects.iter().map(effect_tuple).collect(),
            )
        })
        .collect();
    (cards, boards_of(""))
}

/// The boards BGA's additional wonders add to the base game's (Carthage), as
/// `catalog` lists them.
#[pyfunction]
pub fn additional_boards() -> Vec<CatalogWonder> {
    boards_of("additional")
}

/// An Edifice for the pickers: id, name, age (1-3), cost to join, the reward
/// per pawn, and the penalty: kind ("coins", "card", "tokens"), how many, and
/// the colour of the card given up.
type CatalogEdifice = (
    u8,
    &'static str,
    usize,
    u16,
    Vec<EffectTuple>,
    (&'static str, u16, String),
);

/// The Edifice expansion for the app's pickers: `(edifices, boards)`, its
/// cards in id order and its board (Ur) as `catalog` lists boards.
#[pyfunction]
pub fn edifice_catalog() -> (Vec<CatalogEdifice>, Vec<CatalogWonder>) {
    let registry = BaseContent::build().edifice;
    let edifices = (0..registry.count() as u8)
        .map(|id| {
            let def = registry.get(id);
            let penalty = match def.penalty {
                Penalty::Coins(coins) => ("coins", coins, String::new()),
                Penalty::RemoveCard(color) => ("card", 1, format!("{color:?}").to_lowercase()),
                Penalty::LoseVictoryTokens(count) => ("tokens", count.into(), String::new()),
            };
            let reward = def.reward.iter().map(effect_tuple).collect();
            let age = def.age.index() + 1;
            (id, def.name, age, def.cost, reward, penalty)
        })
        .collect();
    (edifices, boards_of("edifice"))
}

fn boards_of(expansion: &str) -> Vec<CatalogWonder> {
    BaseContent::build()
        .wonders
        .all()
        .iter()
        .filter(|def| def.expansion == expansion)
        .map(|def| (def.id.0, def.name, format!("{:?}", def.side).to_lowercase()))
        .collect()
}

/// A leader for the pickers: id, name, cost in coins (None when it costs
/// the age's number), effects.
type CatalogLeader = (u32, &'static str, Option<u16>, Vec<EffectTuple>);

/// The Leaders expansion for the app's pickers: `(leaders, boards)`, the
/// Leaders deck as `(id, name, cost, effects)` and its boards (Roma, Abu
/// Simbel) as `(id, name, side)`, both in id order.
#[pyfunction]
#[pyo3(signature = (expert=false))]
pub fn leader_catalog(expert: bool) -> (Vec<CatalogLeader>, Vec<CatalogWonder>) {
    let content = BaseContent::build();
    let dealt = |expansion: &str| expansion.is_empty() || expert && expansion == "leaders-expert";
    let leaders = content
        .leaders
        .all()
        .iter()
        .filter(|def| !def.name.is_empty() && dealt(def.expansion))
        .map(|def| {
            let cost = match def.cost {
                LeaderCost::Coins(coins) => Some(coins),
                LeaderCost::Age => None,
            };
            let effects = match &def.effect {
                LeaderEffect::Standard(effects) => effects.iter().map(effect_tuple).collect(),
                special => vec![leader_effect_tuple(special)],
            };
            (def.id.0, def.name, cost, effects)
        })
        .collect();
    (leaders, boards_of("leaders"))
}

fn effect_tuple(effect: &Effect) -> EffectTuple {
    let lower = |name: String| name.to_lowercase();
    match *effect {
        Effect::Coins(n) => ("coins", n.into(), vec![]),
        Effect::VictoryPoints(n) => ("points", n.into(), vec![]),
        Effect::Produce(r) => ("produce", 1, vec![lower(format!("{r:?}"))]),
        Effect::ProduceChoice(ref choice) => (
            "choice",
            choice.amount.into(),
            Resource::ALL
                .iter()
                .filter(|r| choice.allowed.contains(**r))
                .map(|r| lower(format!("{r:?}")))
                .collect(),
        ),
        Effect::Military(n) => ("shields", n.into(), vec![]),
        Effect::Science(symbol) => ("science", 1, vec![lower(format!("{symbol:?}"))]),
        Effect::WildcardScience => ("science_any", 1, vec![]),
        Effect::Discount {
            direction,
            category,
        } => (
            "discount",
            1,
            vec![
                lower(format!("{direction:?}")),
                lower(format!("{category:?}")),
            ],
        ),
        Effect::PointsPer {
            target,
            category,
            multiplier,
        } => (
            "points_per",
            multiplier.into(),
            vec![target_name(target).into(), lower(format!("{category:?}"))],
        ),
        Effect::CoinsPer {
            target,
            category,
            multiplier,
        } => (
            "coins_per",
            multiplier.into(),
            vec![target_name(target).into(), lower(format!("{category:?}"))],
        ),
        Effect::VictoryPointsIfWonderComplete(n) => ("points_if_wonder", n.into(), vec![]),
        ref other => ("other", 0, vec![format!("{other:?}")]),
    }
}

/// A leader's own effect for the app: the kinds it can draw as symbols, or
/// "other" with one plain sentence.
fn leader_effect_tuple(effect: &LeaderEffect) -> EffectTuple {
    let lower = |name: String| name.to_lowercase();
    let sentence = |text: String| ("other", 0, vec![text]);
    match effect {
        LeaderEffect::Science(symbol) => ("science", 1, vec![lower(format!("{symbol:?}"))]),
        LeaderEffect::FlatVp(n) => ("points", (*n).into(), vec![]),
        LeaderEffect::VpPerCard {
            category,
            multiplier,
        } => (
            "points_per",
            (*multiplier).into(),
            vec!["self".into(), lower(format!("{category:?}"))],
        ),
        LeaderEffect::VpPerWonderStage(n) => {
            sentence(format!("{n} points per wonder stage you built."))
        }
        LeaderEffect::VpBonusPerVictoryToken(n) => {
            sentence(format!("{n} more point per military victory token."))
        }
        LeaderEffect::VpBonusPerScienceSet(n) => {
            sentence(format!("{n} more points per set of three science symbols."))
        }
        LeaderEffect::VpPerCardSet {
            categories,
            multiplier,
        } => {
            let colours: Vec<String> = categories.iter().map(|c| lower(format!("{c:?}"))).collect();
            sentence(format!(
                "{multiplier} points per set of {} cards.",
                colours.join(", ")
            ))
        }
        LeaderEffect::VictoryTokenNow => {
            sentence("A military victory token of the current age.".into())
        }
        LeaderEffect::ClearDefeats => sentence(
            "Discard your military defeats; every other player discards a victory token.".into(),
        ),
        LeaderEffect::BankBonus(n) => sentence(format!(
            "{n} more coin with the first ones you take from the bank each turn."
        )),
        LeaderEffect::TradeRefund => {
            sentence("1 coin back per neighbour you buy from, each turn.".into())
        }
        LeaderEffect::DeflectDefeats => {
            sentence("Your military defeats go to the neighbour who won.".into())
        }
        LeaderEffect::ScienceSwap => {
            sentence("At the end, change one science symbol into another.".into())
        }
        LeaderEffect::ScienceMostOwned => {
            sentence("At the end, one more of the science symbol you have most of.".into())
        }
        LeaderEffect::VpWithoutDefeats(n) => {
            sentence(format!("{n} points without military defeats."))
        }
        LeaderEffect::VpIfOnlyLeader(n) => {
            sentence(format!("{n} points if this is your only leader face up."))
        }
        LeaderEffect::VpPerTokenPair => {
            sentence("The value of one token per pair of equal victory tokens.".into())
        }
        LeaderEffect::VpIfRichest(n) => {
            sentence(format!("{n} points with more coins than each neighbour."))
        }
        LeaderEffect::VpIfMostCards { category, points } => sentence(format!(
            "{points} points with more {} cards than each neighbour.",
            lower(format!("{category:?}"))
        )),
        LeaderEffect::VpPerThreeCoins(n) => sentence(format!("{n} more point per 3 coins.")),
        LeaderEffect::BankPurchase => {
            sentence("Once a turn, buy any resource from the bank for 1 coin.".into())
        }
        LeaderEffect::FreeLeaderRecruitment => sentence("Recruits later leaders for free.".into()),
        LeaderEffect::FreePurpleCards => sentence("Builds guilds for free.".into()),
        LeaderEffect::FreeBuildFromDiscard => {
            sentence("Builds one card from the discard pile for free.".into())
        }
        LeaderEffect::CoinsPerYellowBuilt(n) => {
            sentence(format!("{n} coins for each yellow card built from now on."))
        }
        LeaderEffect::CoinsPerVictoryToken(n) => {
            sentence(format!("{n} coins for each military victory from now on."))
        }
        LeaderEffect::CoinsPerChainBuild(n) => sentence(format!(
            "{n} coins for each card built by chain from now on."
        )),
        LeaderEffect::FewerResources(CardCategory::Wonder) => {
            sentence("Wonder stages cost one resource less.".into())
        }
        LeaderEffect::FewerResources(category) => sentence(format!(
            "{} cards cost one resource less.",
            capital(&lower(format!("{category:?}")))
        )),
        other => sentence(format!("{other:?}")),
    }
}

fn capital(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().chain(chars).collect())
        .unwrap_or_default()
}

fn target_name(target: Target) -> &'static str {
    match target {
        Target::Self_ => "self",
        Target::Left => "left",
        Target::Right => "right",
        Target::Neighbours => "neighbours",
        Target::SelfAndNeighbours => "self_and_neighbours",
    }
}

/// Everything the app shows about a tracked table: what comes next, each
/// seat's public state and points so far, and the viewer's hand.
#[pyfunction]
pub fn table_view<'py>(
    py: Python<'py>,
    state: &PyGameState,
    viewer: u8,
) -> PyResult<Bound<'py, PyDict>> {
    let state = &state.0;
    let view = PyDict::new(py);
    let (next, age, turn) = match state.phase {
        GamePhase::LeaderDraft { round } => ("draft", 1, round + 1),
        GamePhase::LeaderRecruitment { age } => ("recruit", age.index() + 1, 0),
        GamePhase::LeaderPower { age, turn } => ("leader_power", age.index() + 1, turn),
        GamePhase::Drafting { age, turn } => ("turn", age.index() + 1, turn),
        GamePhase::DiscardBuild { age, turn } => ("discard_build", age.index() + 1, turn),
        GamePhase::GameOver => ("game_over", 3, 0),
        GamePhase::Choice { age, turn } => ("choose", age.index() + 1, turn),
        GamePhase::EdificePenalty { age } => ("choose", age.index() + 1, 0),
        GamePhase::Setup | GamePhase::AgeSetup => {
            return Err(PyValueError::new_err("the game is not set up"));
        }
    };
    view.set_item("next", next)?;
    view.set_item("age", age)?;
    view.set_item("turn", turn)?;
    // As `usize`: pyo3 turns a `Vec<u8>` into `bytes`.
    let leader_phase = state.phase.is_leader_phase();
    let acting: Vec<usize> = (0..state.num_players())
        .filter(|&seat| match leader_phase {
            true => !leader_legal_actions(state, seat as PlayerId).is_empty(),
            false => !legal_actions(state, seat as PlayerId).is_empty(),
        })
        .collect();
    view.set_item("acting", acting)?;
    // What each acting seat can answer at an Edifice choice.
    let picks: Vec<Vec<PickView>> = (0..state.num_players())
        .map(|seat| match next {
            "choose" => legal_actions(state, seat as PlayerId)
                .iter()
                .filter_map(pick_view)
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    view.set_item("picks", picks)?;
    let edifices: Vec<(u8, u8, bool)> = Age::ALL
        .into_iter()
        .filter_map(|age| {
            let id = state.edifice_cards[age.index()]?;
            let pawns = state.edifice_pawns_remaining[age.index()];
            Some((id, pawns, is_constructed(state, age)))
        })
        .collect();
    view.set_item("edifices", edifices)?;
    view.set_item("discarded", state.discarded.len())?;
    let hand: Vec<u32> = state.hands[viewer as usize]
        .iter()
        .map(|card| card.0)
        .collect();
    view.set_item("hand", hand)?;
    let me = &state.players[viewer as usize];
    view.set_item("leader_hand", ids(&me.leader_hand))?;
    view.set_item("leader_draft", ids(&me.leader_draft))?;
    let seats = PyList::empty(py);
    for seat in 0..state.num_players() {
        seats.append(seat_view(py, state, seat)?)?;
    }
    view.set_item("seats", seats)?;
    Ok(view)
}

/// A choice as a `"choose"` step takes it: kind and what it picks.
type PickView = (&'static str, Vec<u32>);

fn pick_view(action: &Action) -> Option<PickView> {
    let Action::Choose(pick) = action else {
        return None;
    };
    match pick {
        Pick::Age(age) => Some(("age", vec![age.index() as u32 + 1])),
        Pick::Card(card) => Some(("card", vec![card.0])),
        Pick::Tokens(tokens) => Some(("tokens", tokens.map(u32::from).to_vec())),
        Pick::Fleets(_) | Pick::Island(_) => None,
    }
}

fn seat_view<'py>(py: Python<'py>, state: &GameState, seat: usize) -> PyResult<Bound<'py, PyDict>> {
    let player = &state.players[seat];
    let points = score_breakdown(state, seat as PlayerId);
    let dict = PyDict::new(py);
    dict.set_item("wonder", player.wonder.0)?;
    dict.set_item("stages_built", player.wonder_stages.built())?;
    dict.set_item("stages_total", player.wonder_stages.max)?;
    // A bit per stage built for the second of the two effects it offers.
    dict.set_item("second_effects", player.wonder_stages.second_mask)?;
    dict.set_item("coins", player.coins)?;
    dict.set_item("shields", player.shields())?;
    dict.set_item("military_points", player.military_points())?;
    dict.set_item("victories", player.victory_tokens.map(usize::from))?;
    dict.set_item("defeats", player.defeat_tokens)?;
    dict.set_item(
        "cards",
        player
            .built_cards
            .iter()
            .map(|card| card.0)
            .collect::<Vec<u32>>(),
    )?;
    dict.set_item("hand_size", state.hands[seat].len())?;
    dict.set_item("leaders", ids(&player.recruited_leaders))?;
    dict.set_item("entombed", ids(&player.entombed_leaders))?;
    dict.set_item("leader_hand_size", player.leader_hand.len())?;
    dict.set_item("pawns", player.edifice.pawns.map(usize::from))?;
    dict.set_item("debts", player.edifice.debts.map(usize::from))?;
    // Leaders the seat's next wonder stage draws from the box (Roma, Night).
    let wonder = state.wonder_def(player.wonder);
    let draws = wonder
        .stages
        .get(player.wonder_stages.built() as usize)
        .map_or(0, |stage| {
            stage
                .effects
                .iter()
                .map(|effect| match effect {
                    Effect::DrawLeaders(n) => *n,
                    _ => 0,
                })
                .sum()
        });
    dict.set_item("next_stage_draws", draws)?;
    let power = match state.phase {
        GamePhase::LeaderPower { .. } if player.entombs_pending > 0 => Some("entomb"),
        GamePhase::LeaderPower { .. } if player.leader_recruits_pending > 0 => Some("recruit"),
        _ => None,
    };
    dict.set_item("leader_power", power)?;
    let breakdown = PyDict::new(py);
    breakdown.set_item("civilian", points.civilian)?;
    breakdown.set_item("military", points.military)?;
    breakdown.set_item("treasury", points.treasury)?;
    breakdown.set_item("science", points.science)?;
    breakdown.set_item("commercial", points.commercial)?;
    breakdown.set_item("guild", points.guild)?;
    breakdown.set_item("wonder", points.wonder)?;
    breakdown.set_item("edifice", points.edifice)?;
    breakdown.set_item("total", points.total())?;
    dict.set_item("points", breakdown)?;
    Ok(dict)
}

fn ids(leaders: &[LeaderId]) -> Vec<u32> {
    leaders.iter().map(|leader| leader.0).collect()
}
