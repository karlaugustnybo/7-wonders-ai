//! Table tracker: rebuild a real game, base or with Leaders, from one
//! seat's view.
//!
//! A player at a real table logs what they see: their own hand each turn
//! (and the card passed to them after an age's last turn), every face-up
//! build with the coins paid to each neighbour, and that a seat played a
//! card face down (a wonder stage or a discard) without which card.
//! [`track`] turns that log into a `GameState` the engine can continue. The
//! viewer's hands and every public play match the log exactly; each hidden
//! card is some card consistent with what the viewer saw.
//!
//! Each age is solved before it is replayed. The hand dealt to seat `c` is a
//! chain of positions 0..7: position `t - 1` is the card played from it on
//! turn `t`, position 6 the card left over after turn 6. A sighting of the
//! chain fixes the multiset of its remaining positions, and a face-up play
//! fixes one position. Positions between two sightings share the difference
//! of the two hands; positions before the first sighting share the cards of
//! the age's deck that nothing pins. Which free position takes which card of
//! its pool changes nothing the viewer can see, except the discard pile that
//! Halikarnassos builds from, so a discard build first claims its card for a
//! face-down discard that could have held it.
//!
//! The rebuilt world deals the viewer exactly the hands they saw, so the
//! engine's own knowledge model (`hand_known_v3`, [`crate::determinize`])
//! applies to it unchanged. Like `determinize`, it treats the cards played
//! face down from hands the viewer held as known: here they are one
//! consistent guess, as are the Age III guilds nobody has seen. The guess
//! takes the lowest ids first, or, with [`Log::fill_seed`], a seeded
//! shuffle of each pool: a spectator's rebuild then draws its hidden cards
//! uniformly in place of always the same ones.
//!
//! With Leaders, the leader draft is solved once, before the game is
//! replayed ([`leaders`]): the viewer logs each draft hand and the leader
//! they kept, then every recruitment, where leaders recruited face up are
//! seen and the ones sold or buried under a wonder stage are not.

pub(crate) mod leaders;

use std::sync::Arc;

use engine::actions::{Action, Pick, PlayerAction, decisions_into, legal_actions_into};
use engine::babel::{BabelTileRegistry, GreatProjectRegistry};
use engine::cards::CardRegistry;
use engine::edifice::EdificeRegistry;
use engine::leaders::LeaderRegistry;
use engine::payment::FreeReason;
use engine::rng::RngState;
use engine::rules::{
    LEADERS_STARTING_COINS, TURNS_PER_AGE, advance, decline_discard_build, setup_with_leaders,
};
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{Age, CardColor, CardId, Direction, LeaderId, PlayerId, Seed, WonderId};
use engine::wonders::WonderRegistry;

/// Cards dealt to each seat per age in the base game.
const HAND_SIZE: usize = 7;
/// Drafting turns per age, plus Babylon (Night)'s extra turn.
const TURNS_MAX: usize = HAND_SIZE;
/// Upper bound on logged steps: per age 7 turns, a recruitment and a few
/// discard builds, leader powers or Edifice choices, plus the leader draft.
pub const STEPS_MAX: usize = 3 * (TURNS_MAX + 9) + leaders::DRAFT_ROUNDS;

/// How a seat played its card on a turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayKind {
    Build,
    /// Build the next stage, taking its `option`-th effect where it offers
    /// two (Carthage), else 0. A seat that `joins` also pays for a pawn of
    /// the Age's Edifice.
    Wonder {
        option: u8,
        joins: bool,
    },
    Discard,
}

/// One seat's play on one drafting turn.
#[derive(Clone, Debug)]
pub struct Play {
    pub seat: PlayerId,
    pub kind: PlayKind,
    /// The card, or `None` for a card another seat played face down.
    pub card: Option<CardId>,
    /// Coins paid to the left and right neighbours for their resources.
    pub coins_left: u16,
    pub coins_right: u16,
    /// Built free with Olympia's power rather than paid for.
    pub wonder_free: bool,
}

/// One step of the game as the viewer logs it.
#[derive(Clone, Debug)]
pub enum Step {
    /// A drafting turn: every seat that holds cards plays one. `hand` is the
    /// viewer's hand before playing.
    Turn {
        hand: Option<Vec<CardId>>,
        plays: Vec<Play>,
        /// Leaders the viewer drew from the box (Roma, Night).
        drawn: Vec<LeaderId>,
    },
    /// Halikarnassos (or Solomon) builds `card` from the discard pile, or
    /// declines to (None).
    DiscardBuild {
        seat: PlayerId,
        card: Option<CardId>,
    },
    /// A leader draft round: the viewer keeps `keep` from `hand` and passes
    /// the rest. What the other seats keep is hidden. The hand is empty when
    /// only the kept leader is known, and with [`Log::leaders_unseen`], where
    /// `keep` is None too.
    Draft {
        hand: Vec<LeaderId>,
        keep: Option<LeaderId>,
    },
    /// The recruitment before an age. `hand` is the viewer's leaders before
    /// playing.
    Recruit {
        hand: Vec<LeaderId>,
        plays: Vec<LeaderPlay>,
        /// Leaders the viewer drew from the box (Roma, Night).
        drawn: Vec<LeaderId>,
    },
    /// A leader power after a turn or a recruitment: Roma recruits another
    /// leader, Abu Simbel entombs a recruited one.
    LeaderPower { plays: Vec<LeaderPlay> },
    /// Edifice: every seat that owes a choice makes it, face up. Ur (Day)
    /// picks the Age of its pawn; an unfinished Edifice's penalty takes a
    /// card or victory tokens of the seat's choice.
    Choose { picks: Vec<(PlayerId, Pick)> },
}

/// How a seat played a leader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeaderPlayKind {
    Recruit,
    /// Bury the leader to build the next wonder stage (see [`PlayKind::Wonder`]).
    Wonder {
        option: u8,
        joins: bool,
    },
    /// Sell the leader for 3 coins.
    Discard,
    Entomb,
}

/// One seat's leader play on a recruitment or leader power.
#[derive(Clone, Debug)]
pub struct LeaderPlay {
    pub seat: PlayerId,
    pub kind: LeaderPlayKind,
    /// The leader, or `None` for one another seat played face down.
    pub leader: Option<LeaderId>,
    /// Coins paid to the neighbours for a wonder stage's resources.
    pub coins_left: u16,
    pub coins_right: u16,
}

/// A real game seen from seat `viewer`.
#[derive(Clone, Debug)]
pub struct Log {
    /// The wonder board of every seat, clockwise; seat `p + 1` sits on
    /// `p`'s left. A `WonderId` names one side of a board.
    pub wonders: Vec<WonderId>,
    pub viewer: PlayerId,
    pub steps: Vec<Step>,
    /// The viewer's hand on the turn now being played, not yet in `steps`.
    pub hand: Option<Vec<CardId>>,
    /// Played with the Leaders expansion.
    pub leaders: bool,
    /// The Expert leaders are shuffled into the Leaders deck.
    pub expert_leaders: bool,
    /// Watched from outside: no seat's draft, leader hand or draws are
    /// logged, the viewer's included.
    pub leaders_unseen: bool,
    /// The viewer's leaders on the leader step now being played, not yet in
    /// `steps`: the draft hand they pick from, or the leaders they hold at a
    /// recruitment.
    pub leader_hand: Option<Vec<LeaderId>>,
    /// The whole discard pile at a pending discard build, when the viewer
    /// can see it (BGA shows it to the seat that builds from it). Every card
    /// in it was discarded by now, which pins face-down discards.
    pub pile: Option<Vec<CardId>>,
    /// Shuffle each pool of hidden cards over its free positions, and pick
    /// the unseen Age III guilds, with this seed. `None` gives them out
    /// lowest id first.
    pub fill_seed: Option<u64>,
    /// Played on BGA, where Babylon (Night) plays its last card before
    /// Halikarnassos picks from the discard pile at an age's end, and so may
    /// add to it. The official rules, and the engine, have the pick first.
    pub last_card_first: bool,
    /// Played with the Edifice expansion: the Edifice of each Age, by id.
    pub edifices: Option<[u8; 3]>,
}

impl Log {
    /// Whether the log knows the leaders `seat` holds.
    fn sees_leaders_of(&self, seat: PlayerId) -> bool {
        seat == self.viewer && !self.leaders_unseen
    }
}

/// Why a log cannot be a real game, and the step that shows it (`steps.len()`
/// for the current hand).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrackError {
    pub step: usize,
    pub message: String,
}

/// Rebuild the game `log` describes. The state is ready for the step after
/// the log: the next drafting turn, discard build or leader step, or the
/// game's end.
pub fn track(
    log: &Log,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifices: Arc<EdificeRegistry>,
) -> Result<GameState, TrackError> {
    track_until(log, log.steps.len(), cards, wonders, leaders, edifices)
}

/// The table just before step `index` of `log`, with every hidden card
/// guessed from the whole log, so the plays of step `index` and later are
/// legal from it. Replaying only the steps before `index` would guess the
/// hidden hands without them. `log.hand` must be `None`: the viewer's hand
/// at `index` is in the log.
pub fn track_before(
    log: &Log,
    index: usize,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifices: Arc<EdificeRegistry>,
) -> Result<GameState, TrackError> {
    let fail = |message: &str| TrackError {
        step: index.min(log.steps.len()),
        message: message.into(),
    };
    if index >= log.steps.len() {
        return Err(fail("there is no such step to stop before"));
    }
    if log.hand.is_some() || log.leader_hand.is_some() || log.pile.is_some() {
        return Err(fail(
            "a log replayed up to a step carries no pending hand or pile",
        ));
    }
    track_until(log, index, cards, wonders, leaders, edifices)
}

/// [`track`], replaying only the steps before `stop` (solving every age
/// with the whole log). The checks on the log's end run only when `stop`
/// is the log's length.
fn track_until(
    log: &Log,
    stop: usize,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifices: Arc<EdificeRegistry>,
) -> Result<GameState, TrackError> {
    assert!(stop <= log.steps.len(), "stop {stop} is past the log's end");
    let fail = |message: String| TrackError { step: 0, message };
    let players = log.wonders.len();
    if !(3..=7).contains(&players) {
        return Err(fail(format!("a table seats 3 to 7 players, not {players}")));
    }
    if log.viewer as usize >= players {
        return Err(fail(format!("seat {} is not at the table", log.viewer)));
    }
    if log.steps.len() > STEPS_MAX {
        return Err(fail(format!("a game has at most {STEPS_MAX} steps")));
    }
    let mut config = GameConfig::standard(players as u8);
    config.forced_wonders = Some(log.wonders.clone());
    config.expansions.leaders = log.leaders;
    if log.leaders {
        config.starting_coins = LEADERS_STARTING_COINS;
    }
    config.expansions.expert_leaders = log.expert_leaders;
    config.expansions.edifice = log.edifices.is_some();
    let mut state = setup_with_leaders(
        config,
        cards,
        wonders,
        leaders,
        edifices,
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        Seed(0),
    )
    .map_err(|e| fail(e.to_string()))?;
    if let Some(edifices) = log.edifices {
        lay_edifices(&mut state, edifices).map_err(fail)?;
    }
    leaders::check_ids(&state, log)?;
    let draft = if log.leaders {
        let draft = leaders::solve_draft(&state, log)?;
        leaders::deal_draft(&mut state, &draft);
        draft
    } else {
        Vec::new()
    };
    let mut next = 0;
    let mut tracked = None;
    // Each pass replays one step between ages or one whole age, so the
    // steps and the three ages bound the passes.
    for _ in 0..log.steps.len() + Age::ALL.len() + 1 {
        match state.phase {
            GamePhase::GameOver => break,
            GamePhase::Drafting { age, turn: 1 } if tracked != Some(age) => {
                let (after, end) = track_age(&state, log, next, stop)?;
                state = after;
                next = end;
                tracked = Some(age);
            }
            _ if next < stop => {
                leaders::replay_between(&mut state, log, &draft, next).map_err(|message| {
                    TrackError {
                        step: next,
                        message,
                    }
                })?;
                next += 1;
            }
            _ => break,
        }
    }
    if next < stop {
        return Err(TrackError {
            step: next,
            message: "the game ended before this step".into(),
        });
    }
    if stop < log.steps.len() {
        return Ok(state);
    }
    if log.hand.is_some() && state.phase == GamePhase::GameOver {
        return Err(TrackError {
            step: log.steps.len(),
            message: "the game is over; there is no hand to play".into(),
        });
    }
    leaders::check_pending(&state, log).map_err(|message| TrackError {
        step: log.steps.len(),
        message,
    })?;
    Ok(state)
}

/// Put the logged Edifice of each Age on the table in place of the ones setup
/// drew.
fn lay_edifices(state: &mut GameState, edifices: [u8; 3]) -> Result<(), String> {
    for age in Age::ALL {
        let id = edifices[age.index()];
        if !state.edifice.for_age(age).contains(&id) {
            return Err(format!("{id} is not an Age {age:?} Edifice"));
        }
        state.edifice_cards[age.index()] = Some(id);
    }
    Ok(())
}

/// Solve and replay the age `start` begins, from step `first`. Returns the
/// state after the age's last logged step and the index of the next step,
/// or, when the age runs past `stop`, the state before step `stop` and
/// `stop`.
///
/// The window holds six turns, and a seventh when the log shows Babylon
/// (Night)'s extra turn after them (a turn fewer seats play); the replay
/// still widens it if it finds that turn due. A log that ends inside the
/// age adds the viewer's current hand as a sighting.
fn track_age(
    start: &GameState,
    log: &Log,
    first: usize,
    stop: usize,
) -> Result<(GameState, usize), TrackError> {
    let (state, end, chains) = solve_and_replay_age(start, log, first)?;
    if end <= stop {
        return Ok((state, end));
    }
    // The solve saw the whole age; replay only up to `stop` with its hands.
    let mut state = start.clone();
    state.hands = chains.iter().map(|chain| chain.to_vec()).collect();
    replay(&mut state, log, first..stop, &chains)?;
    Ok((state, stop))
}

/// [`track_age`] for the whole age: also returns the solved hands.
fn solve_and_replay_age(
    start: &GameState,
    log: &Log,
    first: usize,
) -> Result<(GameState, usize, Chains), TrackError> {
    let age = start.age;
    let mut end = window_end(&log.steps, first, TURNS_MAX - 1);
    // Solve the extra turn with the six: until it is seen, Babylon's kept
    // card looks discarded, and a discard build after the sixth turn could
    // claim it.
    let extra_turn = matches!(
        log.steps.get(end),
        Some(Step::Turn { plays, .. }) if plays.len() < start.num_players()
    );
    if extra_turn {
        end = window_end(&log.steps, first, TURNS_MAX);
    }
    let mut pending = None;
    let mut widened = extra_turn;
    for _ in 0..3 {
        let hand = pending.zip(log.hand.as_deref());
        let chains = solve_age(start, &log.steps[first..end], first, log, hand)?;
        let mut state = start.clone();
        state.hands = chains.iter().map(|chain| chain.to_vec()).collect();
        replay(&mut state, log, first..end, &chains)?;
        let GamePhase::Drafting { age: now, turn } = state.phase else {
            return Ok((state, end, chains));
        };
        if now == age && turn as usize == TURNS_MAX && end < log.steps.len() && !widened {
            end = window_end(&log.steps, first, TURNS_MAX);
            widened = true;
        } else if now == age && end == log.steps.len() && log.hand.is_some() && pending.is_none() {
            pending = Some(turn);
        } else {
            return Ok((state, end, chains));
        }
    }
    unreachable!("an age widens and takes the current hand at most once each")
}

/// The index after the `turns`-th `Turn` step from `first` and the discard
/// builds and leader powers that follow it: the next turn, the next age's
/// recruitment, or the end of the log.
fn window_end(steps: &[Step], first: usize, turns: usize) -> usize {
    let mut seen = 0;
    for (index, step) in steps.iter().enumerate().skip(first) {
        if matches!(step, Step::Draft { .. } | Step::Recruit { .. }) {
            return index;
        }
        if matches!(step, Step::Turn { .. }) {
            if seen == turns {
                return index;
            }
            seen += 1;
        }
    }
    steps.len()
}

/// The seat whose dealt hand seat `seat` holds on turn `turn` of `age`.
fn chain_at(seat: PlayerId, turn: usize, age: Age, players: usize) -> usize {
    // Hands stop passing after the sixth turn: Babylon (Night)'s extra turn
    // plays the card left in its own hand.
    let moves = (turn.min(TURNS_MAX - 1) - 1) % players;
    match age.pass_direction() {
        // Passing left moves hand i to seat i + 1.
        Direction::Left => (seat as usize + players - moves) % players,
        Direction::Right => (seat as usize + moves) % players,
    }
}

/// What the log says about one dealt hand.
#[derive(Clone, Default)]
struct ChainLog {
    fixed: [Option<CardId>; HAND_SIZE],
    /// The step that logged each fixed card.
    fixed_step: [usize; HAND_SIZE],
    /// Turn after which the card at each position lies in the discard pile.
    discarded_after: [Option<usize>; HAND_SIZE],
    /// Positions a seat played, seen or not.
    played: [bool; HAND_SIZE],
    /// Hands seen, by position.
    sightings: Vec<Sighting>,
}

/// The cards left in a hand from `position` on, sorted, as logged by `step`.
#[derive(Clone)]
struct Sighting {
    position: usize,
    cards: Vec<CardId>,
    step: usize,
}

/// Spots tried for the claimed discards of an age before giving up; a real
/// game needs a handful.
const CLAIM_TRIES_MAX: usize = 20_000;

/// A discard build of `card` after turn `turn` (`usize::MAX`: in a later
/// age), from step `step`.
struct Claim {
    card: CardId,
    turn: usize,
    step: usize,
}

/// Every dealt hand of the age, as cards by position.
type Chains = Vec<[CardId; HAND_SIZE]>;

/// Assign every position of every dealt hand of the age `start` begins.
fn solve_age(
    start: &GameState,
    steps: &[Step],
    first: usize,
    log: &Log,
    hand: Option<(u8, &[CardId])>,
) -> Result<Chains, TrackError> {
    let (chain_logs, claims) = read_age(start, steps, first, log, hand)?;
    let players = start.num_players();
    let mut bins = Vec::new();
    let mut pinned = vec![0u8; start.cards.len()];
    let mut prefix = Vec::new();
    for (chain, chain_log) in chain_logs.iter().enumerate() {
        segment_bins(start, chain, chain_log, &mut bins, &mut pinned, &mut prefix)?;
    }
    let global = deck_bin(start, &pinned, prefix).map_err(|(card, message)| TrackError {
        step: first_mention(steps, first, card),
        message,
    })?;
    bins.push(global);
    let mut chains = vec![[CardId(u32::MAX); HAND_SIZE]; players];
    for (chain, chain_log) in chain_logs.iter().enumerate() {
        for (position, card) in chain_log.fixed.iter().enumerate() {
            if let Some(card) = card {
                chains[chain][position] = *card;
            }
        }
    }
    let returned = returned_cards(start, log);
    claim_discards(
        start,
        &chain_logs,
        &claims,
        &returned,
        &mut bins,
        &mut chains,
    )?;
    // One stream per age, so an age's guess does not depend on how often an
    // earlier age was solved.
    let mut rng = log.fill_seed.map(|seed| {
        RngState::from_seed(seed ^ (start.age as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
    });
    for bin in &mut bins {
        bin.fill(&mut chains, rng.as_mut());
    }
    assert!(
        chains.iter().flatten().all(|card| card.0 != u32::MAX),
        "every position of every hand holds a card"
    );
    Ok(chains)
}

/// Collect each dealt hand's fixed cards, discards and sightings from the
/// age's steps, and the discard builds to satisfy.
fn read_age(
    start: &GameState,
    steps: &[Step],
    first: usize,
    log: &Log,
    hand: Option<(u8, &[CardId])>,
) -> Result<(Vec<ChainLog>, Vec<Claim>), TrackError> {
    let players = start.num_players();
    let age = start.age;
    let mut chains = vec![ChainLog::default(); players];
    let mut claims = Vec::new();
    let mut turn = 0;
    for (offset, step) in steps.iter().enumerate() {
        let step_index = first + offset;
        let fail = |message: String| TrackError {
            step: step_index,
            message,
        };
        match step {
            Step::Turn { hand, plays, .. } => {
                turn += 1;
                if let Some(hand) = hand {
                    let chain = chain_at(log.viewer, turn, age, players);
                    sight(&mut chains[chain], turn - 1, hand, step_index).map_err(fail)?;
                }
                for play in plays {
                    read_play(&mut chains, play, turn, age, players, step_index).map_err(fail)?;
                }
            }
            // A card from an earlier age was claimed when that age was solved.
            Step::DiscardBuild {
                card: Some(card), ..
            } if start.card_def(*card).age == age => claims.push(Claim {
                card: *card,
                turn,
                step: step_index,
            }),
            Step::DiscardBuild { .. }
            | Step::Draft { .. }
            | Step::Recruit { .. }
            | Step::LeaderPower { .. }
            | Step::Choose { .. } => {}
        }
    }
    // A later age's discard build of this age's card can use any discard.
    for (step_index, step) in log.steps.iter().enumerate().skip(first + steps.len()) {
        if let Step::DiscardBuild {
            card: Some(card), ..
        } = step
            && start.card_def(*card).age == age
        {
            claims.push(Claim {
                card: *card,
                turn: usize::MAX,
                step: step_index,
            });
        }
    }
    // The pile seen at the log's end holds this age's cards from discards made
    // by now: this age's turn when the log ends in it, any turn otherwise.
    if let Some(pile) = &log.pile {
        let ends_here = first + steps.len() == log.steps.len();
        for card in pile.iter().filter(|card| start.card_def(**card).age == age) {
            claims.push(Claim {
                card: *card,
                turn: if ends_here { turn } else { usize::MAX },
                step: log.steps.len(),
            });
        }
    }
    // The cards nobody played on a seventh turn are discarded after the sixth.
    for chain in &mut chains {
        if !chain.played[HAND_SIZE - 1] {
            chain.discarded_after[HAND_SIZE - 1] = Some(TURNS_MAX - 1);
        }
    }
    if let Some((turn, cards)) = hand {
        let chain = chain_at(log.viewer, turn as usize, age, players);
        let step = log.steps.len();
        sight(&mut chains[chain], turn as usize - 1, cards, step)
            .map_err(|message| TrackError { step, message })?;
    }
    Ok((chains, claims))
}

/// Record `play` on turn `turn` in the hand it came from.
fn read_play(
    chains: &mut [ChainLog],
    play: &Play,
    turn: usize,
    age: Age,
    players: usize,
    step: usize,
) -> Result<(), String> {
    if play.seat as usize >= players {
        return Err(format!("seat {} is not at the table", play.seat));
    }
    if play.kind == PlayKind::Build && play.card.is_none() {
        return Err(format!("seat {} built a card: which one?", play.seat));
    }
    let chain = &mut chains[chain_at(play.seat, turn, age, players)];
    let position = turn - 1;
    if position >= HAND_SIZE {
        return Err("an age has at most seven turns".into());
    }
    chain.fixed[position] = play.card;
    chain.fixed_step[position] = step;
    chain.played[position] = true;
    if play.kind == PlayKind::Discard {
        chain.discarded_after[position] = Some(turn);
    }
    Ok(())
}

/// Record that the viewer saw `cards` left in a hand from `position` on.
fn sight(
    chain: &mut ChainLog,
    position: usize,
    cards: &[CardId],
    step: usize,
) -> Result<(), String> {
    let size = HAND_SIZE - position;
    if cards.len() != size {
        return Err(format!(
            "the hand on turn {} holds {size} cards, not {}",
            position + 1,
            cards.len()
        ));
    }
    let mut cards = cards.to_vec();
    cards.sort_by_key(|card| card.0);
    match chain
        .sightings
        .iter()
        .find(|seen| seen.position == position)
    {
        Some(earlier) if earlier.cards != cards => Err(format!(
            "two different hands were logged for turn {}",
            position + 1
        )),
        Some(_) => Ok(()),
        None => {
            chain.sightings.push(Sighting {
                position,
                cards,
                step,
            });
            chain.sightings.sort_by_key(|seen| seen.position);
            Ok(())
        }
    }
}

/// Cards to share among free positions: every `required` card goes to one,
/// and `optional_take` of the `optional` cards (Age III's unseen guilds).
#[derive(Clone)]
struct Bin {
    required: Vec<u8>,
    optional: Vec<u8>,
    optional_take: usize,
    /// `(chain, position)` of each free position.
    free: Vec<(usize, usize)>,
}

impl Bin {
    fn holds(&self, card: CardId) -> bool {
        let id = card.0 as usize;
        self.required[id] > 0 || (self.optional[id] > 0 && self.optional_take > 0)
    }

    fn take(&mut self, card: CardId) {
        let id = card.0 as usize;
        if self.required[id] > 0 {
            self.required[id] -= 1;
        } else {
            assert!(
                self.optional[id] > 0 && self.optional_take > 0,
                "take what the bin holds"
            );
            self.optional[id] -= 1;
            self.optional_take -= 1;
        }
    }

    /// Give the free positions the required cards and `optional_take` of
    /// the optional ones: lowest id first, or shuffled by `rng`.
    fn fill(&mut self, chains: &mut Chains, rng: Option<&mut RngState>) {
        let mut cards = Vec::with_capacity(self.free.len());
        for (id, &count) in self.required.iter().enumerate() {
            cards.extend(std::iter::repeat_n(CardId(id as u32), count as usize));
        }
        let mut optional = Vec::new();
        for (id, &count) in self.optional.iter().enumerate() {
            optional.extend(std::iter::repeat_n(CardId(id as u32), count as usize));
        }
        assert!(
            self.optional_take <= optional.len(),
            "a bin takes no more optional cards than it holds"
        );
        if let Some(rng) = rng {
            rng.shuffle(&mut optional);
            cards.extend_from_slice(&optional[..self.optional_take]);
            rng.shuffle(&mut cards);
        } else {
            cards.extend_from_slice(&optional[..self.optional_take]);
        }
        assert_eq!(
            cards.len(),
            self.free.len(),
            "a bin holds one card per free position"
        );
        for (&(chain, position), card) in self.free.iter().zip(cards) {
            chains[chain][position] = card;
        }
    }
}

/// Split one hand's positions into bins by its sightings. Positions before
/// the first sighting go to `prefix`, for the deck bin; every card the hand
/// is known to hold is added to `pinned`.
fn segment_bins(
    state: &GameState,
    chain: usize,
    chain_log: &ChainLog,
    bins: &mut Vec<Bin>,
    pinned: &mut [u8],
    prefix: &mut Vec<(usize, usize)>,
) -> Result<(), TrackError> {
    let first_seen = chain_log
        .sightings
        .first()
        .map_or(HAND_SIZE, |seen| seen.position);
    for (position, fixed) in chain_log.fixed.iter().enumerate().take(first_seen) {
        match fixed {
            Some(card) => pinned[card.0 as usize] += 1,
            None => prefix.push((chain, position)),
        }
    }
    if let Some(seen) = chain_log.sightings.first() {
        for card in &seen.cards {
            pinned[card.0 as usize] += 1;
        }
    }
    for (index, seen) in chain_log.sightings.iter().enumerate() {
        let later = chain_log.sightings.get(index + 1);
        let until = later.map_or(HAND_SIZE, |later| later.position);
        let mut cards = counts(state, &seen.cards);
        if let Some(later) = later {
            remove_later_hand(state, &mut cards, seen, later)?;
        }
        let mut free = Vec::new();
        for at in seen.position..until {
            match chain_log.fixed[at] {
                Some(card) if cards[card.0 as usize] == 0 => {
                    return Err(TrackError {
                        step: chain_log.fixed_step[at].max(seen.step),
                        message: format!(
                            "{} was played on turn {} from a hand that did not hold it",
                            state.card_def(card).name,
                            at + 1
                        ),
                    });
                }
                Some(card) => cards[card.0 as usize] -= 1,
                None => free.push((chain, at)),
            }
        }
        bins.push(Bin {
            optional: vec![0; cards.len()],
            required: cards,
            optional_take: 0,
            free,
        });
    }
    Ok(())
}

/// Take a later sighting of the same hand out of `cards`, the counts of
/// `seen`, leaving the cards played in between.
fn remove_later_hand(
    state: &GameState,
    cards: &mut [u8],
    seen: &Sighting,
    later: &Sighting,
) -> Result<(), TrackError> {
    for card in &later.cards {
        let slot = &mut cards[card.0 as usize];
        if *slot == 0 {
            return Err(TrackError {
                step: later.step.max(seen.step),
                message: format!(
                    "the hand on turn {} holds {}, which the same hand on turn {} did not",
                    later.position + 1,
                    state.card_def(*card).name,
                    seen.position + 1
                ),
            });
        }
        *slot -= 1;
    }
    Ok(())
}

/// Card counts of `cards`, indexed by card id.
fn counts(state: &GameState, cards: &[CardId]) -> Vec<u8> {
    let mut out = vec![0u8; state.cards.len()];
    for card in cards {
        out[card.0 as usize] += 1;
    }
    out
}

/// The step of the window (`steps` from log index `first`) that first logs
/// `card`: where a deck-wide error is reported, so the app points at the
/// entry to fix. Otherwise the window's end: the pending hand, or a later
/// age's discard build.
fn first_mention(steps: &[Step], first: usize, card: CardId) -> usize {
    let logged = |step: &Step| match step {
        Step::Turn { hand, plays, .. } => {
            hand.iter().flatten().any(|&c| c == card)
                || plays.iter().any(|play| play.card == Some(card))
        }
        Step::DiscardBuild { card: c, .. } => *c == Some(card),
        Step::Choose { picks } => picks.iter().any(|(_, pick)| *pick == Pick::Card(card)),
        Step::Draft { .. } | Step::Recruit { .. } | Step::LeaderPower { .. } => false,
    };
    steps
        .iter()
        .position(logged)
        .map_or(first + steps.len(), |index| first + index)
}

/// The age's deck minus every pinned card, for the positions nothing pins.
/// Age III deals `players + 2` of its guilds; the unseen ones are optional.
/// An error names the card it is about, for `first_mention`.
fn deck_bin(
    state: &GameState,
    pinned: &[u8],
    free: Vec<(usize, usize)>,
) -> Result<Bin, (CardId, String)> {
    let players = state.num_players();
    for def in state.cards.all() {
        let in_deck = !def.name.is_empty() && def.age == state.age && def.expansion.is_empty();
        if pinned[def.id.0 as usize] > 0 && !in_deck {
            return Err((
                def.id,
                format!("{} is not in the Age {:?} deck", def.name, state.age),
            ));
        }
    }
    let mut required = vec![0u8; state.cards.len()];
    let mut optional = vec![0u8; state.cards.len()];
    for def in state.cards.all() {
        if def.name.is_empty() || def.age != state.age || !def.expansion.is_empty() {
            continue;
        }
        let copies = def
            .copies
            .iter()
            .filter(|&&marker| marker as usize <= players)
            .count() as u8;
        let id = def.id.0 as usize;
        if copies < pinned[id] {
            let message = if copies == 0 {
                format!("a {players}-player game has no {}", def.name)
            } else {
                format!(
                    "a {players}-player game has {copies} {} in this age, but {} were logged",
                    def.name, pinned[id]
                )
            };
            return Err((def.id, message));
        }
        let unseen = copies - pinned[id];
        if state.age == Age::III && def.color == CardColor::Purple {
            optional[id] = unseen;
        } else {
            required[id] = unseen;
        }
    }
    let required_total: usize = required.iter().map(|&count| count as usize).sum();
    if required_total > free.len() {
        // Report it where the last guild by id was logged: any of them is
        // one too many, and the app needs one step to point at.
        let guild = state
            .cards
            .all()
            .iter()
            .rev()
            .find(|def| pinned[def.id.0 as usize] > 0 && def.color == CardColor::Purple)
            .map_or(CardId(0), |def| def.id);
        return Err((
            guild,
            format!(
                "too many guilds were logged: an age deals {} of them",
                players + 2
            ),
        ));
    }
    let optional_take = free.len() - required_total;
    let optional_total: usize = optional.iter().map(|&count| count as usize).sum();
    assert!(
        optional_take <= optional_total,
        "the deck fills every free position"
    );
    Ok(Bin {
        required,
        optional,
        optional_take,
        free,
    })
}

/// The cards of `start`'s age that an Edifice's penalty sends from a city to
/// the discard pile, with the step that does: in log order.
fn returned_cards(start: &GameState, log: &Log) -> Vec<(CardId, usize)> {
    let mut returned = Vec::new();
    for (index, step) in log.steps.iter().enumerate() {
        let Step::Choose { picks } = step else {
            continue;
        };
        for (_, pick) in picks {
            if let Pick::Card(card) = pick
                && start.card_def(*card).age == start.age
            {
                returned.push((*card, index));
            }
        }
    }
    returned
}

/// Put every card of this age that Halikarnassos builds from the discard
/// pile, now or in a later age, there first: as a logged discard, or claimed
/// for a face-down discard whose bin holds it. `returned` cards
/// ([`returned_cards`]) lie there from their step on.
fn claim_discards(
    start: &GameState,
    chain_logs: &[ChainLog],
    claims: &[Claim],
    returned: &[(CardId, usize)],
    bins: &mut [Bin],
    chains: &mut Chains,
) -> Result<(), TrackError> {
    // Cards of this age reach the pile only in this age, so it starts empty.
    let mut pile = vec![0u8; start.cards.len()];
    let mut known_added = vec![[false; HAND_SIZE]; chain_logs.len()];
    let mut hidden = Vec::new();
    let mut returned = returned.iter().peekable();
    for claim in claims {
        while let Some((card, _)) = returned.next_if(|(_, step)| *step < claim.step) {
            pile[card.0 as usize] += 1;
        }
        // Add every logged discard made by now.
        for (chain, chain_log) in chain_logs.iter().enumerate() {
            for position in 0..HAND_SIZE {
                let made =
                    chain_log.discarded_after[position].is_some_and(|turn| turn <= claim.turn);
                if let (true, false, Some(card)) = (
                    made,
                    known_added[chain][position],
                    chain_log.fixed[position],
                ) {
                    pile[card.0 as usize] += 1;
                    known_added[chain][position] = true;
                }
            }
        }
        let id = claim.card.0 as usize;
        if pile[id] > 0 {
            pile[id] -= 1;
        } else {
            hidden.push(claim);
        }
    }
    let mut search = ClaimSearch {
        chain_logs,
        claims: &hidden,
        tries_left: CLAIM_TRIES_MAX,
        deepest: 0,
    };
    if search.place(0, bins, chains) {
        return Ok(());
    }
    let claim = hidden[search.deepest];
    Err(TrackError {
        step: claim.step,
        message: format!(
            "{} cannot be in the discard pile here",
            start.card_def(claim.card).name
        ),
    })
}

/// Finds a face-down discard for every claimed card. Two copies of a card can
/// lie in different bins, and taking the wrong one leaves a later claim
/// without a spot, so a claim that fails sends the one before it elsewhere.
struct ClaimSearch<'a> {
    chain_logs: &'a [ChainLog],
    /// In log order, so the discards made by each are among the next one's.
    claims: &'a [&'a Claim],
    tries_left: usize,
    /// The first claim no attempt got past, to report.
    deepest: usize,
}

impl ClaimSearch<'_> {
    /// Place the claims from `index` on; on failure `bins` and `chains` are
    /// as they were. As deep as there are claims, at most a pile's cards.
    fn place(&mut self, index: usize, bins: &mut [Bin], chains: &mut Chains) -> bool {
        let Some(claim) = self.claims.get(index) else {
            return true;
        };
        self.deepest = self.deepest.max(index);
        for bin in 0..bins.len() {
            if self.tries_left == 0 {
                return false;
            }
            if !bins[bin].holds(claim.card) {
                continue;
            }
            // Any discard made by then does: later claims can use it as well.
            let made = |&(chain, position): &(usize, usize)| {
                self.chain_logs[chain].discarded_after[position]
                    .is_some_and(|turn| turn <= claim.turn)
            };
            let Some(place) = bins[bin].free.iter().position(made) else {
                continue;
            };
            self.tries_left -= 1;
            let saved = bins[bin].clone();
            let (chain, position) = bins[bin].free.remove(place);
            bins[bin].take(claim.card);
            let before = std::mem::replace(&mut chains[chain][position], claim.card);
            if self.place(index + 1, bins, chains) {
                return true;
            }
            chains[chain][position] = before;
            bins[bin] = saved;
        }
        false
    }
}

/// At an age's end with both owed, put Babylon (Night)'s extra turn before the
/// builds from the discard pile, which stay owed until it is played
/// ([`Log::last_card_first`]). Any other state is left alone.
pub fn open_last_card(state: &mut GameState) {
    let GamePhase::DiscardBuild { age, turn } = state.phase else {
        return;
    };
    if turn == TURNS_PER_AGE && state.hands.iter().any(|hand| !hand.is_empty()) {
        state.turn = turn + 1;
        state.phase = GamePhase::Drafting {
            age,
            turn: turn + 1,
        };
    }
}

/// Play the age's logged steps `window` on `state`, whose hands are
/// `chains`.
fn replay(
    state: &mut GameState,
    log: &Log,
    window: std::ops::Range<usize>,
    chains: &Chains,
) -> Result<(), TrackError> {
    let mut legal = Vec::new();
    let mut turn = 0;
    for index in window {
        let fail = |message: String| TrackError {
            step: index,
            message,
        };
        match &log.steps[index] {
            Step::Turn { plays, .. } => {
                turn += 1;
                let joint = turn_actions(state, plays, turn, chains, &mut legal).map_err(fail)?;
                leaders::play_settled(state, log, index, |state| {
                    let before = leaders::hands(state);
                    advance(state, &joint).map_err(|e| e.to_string())?;
                    leaders::patch_draws(state, &before, log, index)
                })
                .map_err(fail)?;
            }
            Step::DiscardBuild { seat, card } => {
                if let Some(at) = state.discarded.iter().position(|c| Some(*c) == *card) {
                    // Two ages have a Loom, a Glassworks and a Press. Of two
                    // alike in the pile the engine offers the first.
                    state.discarded.swap(0, at);
                }
                play_discard_build(state, *seat, *card, &mut legal).map_err(fail)?;
            }
            Step::LeaderPower { plays } => {
                leaders::power(state, log, index, plays).map_err(fail)?;
            }
            Step::Choose { picks } => choose(state, picks).map_err(fail)?,
            Step::Draft { .. } | Step::Recruit { .. } => return Err(fail(expected_step(state))),
        }
        if log.last_card_first {
            open_last_card(state);
        }
    }
    Ok(())
}

/// Play the choices `picks` of every seat that owes one.
fn choose(state: &mut GameState, picks: &[(PlayerId, Pick)]) -> Result<(), String> {
    let (GamePhase::Choice { .. } | GamePhase::EdificePenalty { .. }) = state.phase else {
        return Err(expected_step(state));
    };
    let mut legal = Vec::new();
    let mut joint = Vec::with_capacity(picks.len());
    for &(player, pick) in picks {
        if player as usize >= state.num_players() {
            return Err(format!("seat {player} is not at the table"));
        }
        let action = Action::Choose(pick);
        decisions_into(state, player, &mut legal);
        if !legal.contains(&action) {
            return Err(format!("seat {player} cannot choose {pick:?}"));
        }
        joint.push(PlayerAction { player, action });
    }
    advance(state, &joint)
        .map(|_| ())
        .map_err(|e| e.to_string())
}

/// The joint action of drafting turn `turn`: each acting seat plays once.
fn turn_actions(
    state: &GameState,
    plays: &[Play],
    turn: usize,
    chains: &Chains,
    legal: &mut Vec<Action>,
) -> Result<Vec<PlayerAction>, String> {
    let GamePhase::Drafting { .. } = state.phase else {
        return Err(expected_step(state));
    };
    let players = state.num_players();
    let mut joint = Vec::with_capacity(plays.len());
    for seat in 0..players as PlayerId {
        legal_actions_into(state, seat, legal);
        let mine: Vec<&Play> = plays.iter().filter(|play| play.seat == seat).collect();
        match (legal.is_empty(), mine.as_slice()) {
            (true, []) => {}
            (true, [_, ..]) => return Err(format!("seat {seat} holds no cards this turn")),
            (false, []) => return Err(format!("seat {seat}'s play is missing")),
            (false, [_, _, ..]) => return Err(format!("seat {seat} played twice")),
            (false, [play]) => {
                let card = play
                    .card
                    .unwrap_or(chains[chain_at(seat, turn, state.age, players)][turn - 1]);
                let action =
                    find_action(legal, play, card).ok_or_else(|| no_action(state, play, card))?;
                joint.push(PlayerAction {
                    player: seat,
                    action,
                });
            }
        }
    }
    Ok(joint)
}

/// The legal action that matches `play` of `card`. Olympia's free build is
/// taken only when the log says so; any other plan with the logged coins
/// leaves the same state.
fn find_action(legal: &[Action], play: &Play, card: CardId) -> Option<Action> {
    let coins = |left: u16, right: u16| left == play.coins_left && right == play.coins_right;
    let mut found = legal.iter().filter(|action| match (play.kind, action) {
        (
            PlayKind::Build,
            Action::BuildCard {
                card: c,
                payment,
                naval: false,
            },
        ) => {
            *c == card
                && coins(payment.coins_left, payment.coins_right)
                && (payment.free == FreeReason::Wonder) == play.wonder_free
        }
        (
            PlayKind::Wonder { option, joins },
            Action::BuildWonder {
                card: c,
                option: o,
                payment,
                naval: false,
                edifice,
                ..
            },
        ) => {
            *c == card
                && *o == option
                && *edifice == joins
                && coins(payment.coins_left, payment.coins_right)
        }
        (PlayKind::Discard, Action::Discard { card: c }) => *c == card,
        _ => false,
    });
    found.next().cloned()
}

fn no_action(state: &GameState, play: &Play, card: CardId) -> String {
    let name = state.card_def(card).name;
    let seat = play.seat;
    let paying = format!(
        "paying {} left and {} right",
        play.coins_left, play.coins_right
    );
    match play.kind {
        PlayKind::Build if play.wonder_free => {
            format!("seat {seat} cannot build {name} free with Olympia")
        }
        PlayKind::Build => format!("seat {seat} cannot build {name} {paying}"),
        PlayKind::Wonder { joins: true, .. } => {
            format!("seat {seat} cannot build a wonder stage and join the Edifice {paying}")
        }
        PlayKind::Wonder { .. } => format!("seat {seat} cannot build a wonder stage {paying}"),
        PlayKind::Discard => format!("seat {seat} cannot discard {name}"),
    }
}

/// Halikarnassos builds `card` from the discard pile, or declines to (None).
fn play_discard_build(
    state: &mut GameState,
    seat: PlayerId,
    card: Option<CardId>,
    legal: &mut Vec<Action>,
) -> Result<(), String> {
    if let Some(card) = card {
        let joint = discard_build_action(state, seat, card, legal)?;
        return advance(state, &joint)
            .map(|_| ())
            .map_err(|e| e.to_string());
    }
    // BGA asks even when the pile holds nothing to build, where the engine
    // has moved on by itself: then there is nothing left to decline.
    let GamePhase::DiscardBuild { .. } = state.phase else {
        return Ok(());
    };
    decline_discard_build(state).map_err(|e| e.to_string())
}

/// The joint action of Halikarnassos building `card` from the discard pile.
fn discard_build_action(
    state: &GameState,
    seat: PlayerId,
    card: CardId,
    legal: &mut Vec<Action>,
) -> Result<Vec<PlayerAction>, String> {
    let GamePhase::DiscardBuild { .. } = state.phase else {
        return Err(expected_step(state));
    };
    if seat as usize >= state.num_players() {
        return Err(format!("seat {seat} is not at the table"));
    }
    legal_actions_into(state, seat, legal);
    let action = legal
        .iter()
        .find(|action| matches!(action, Action::BuildCard { card: c, .. } if *c == card))
        .cloned()
        .ok_or_else(|| {
            format!(
                "seat {seat} cannot build {} from the discard pile",
                state.card_def(card).name
            )
        })?;
    Ok(vec![PlayerAction {
        player: seat,
        action,
    }])
}

/// What the state expects next, for a step of the wrong kind.
fn expected_step(state: &GameState) -> String {
    match state.phase {
        GamePhase::Drafting { .. } => "a turn comes next".into(),
        GamePhase::DiscardBuild { .. } => "a build from the discard pile comes next".into(),
        GamePhase::LeaderDraft { .. } => "a leader draft round comes next".into(),
        GamePhase::LeaderRecruitment { .. } => "the leader recruitment comes next".into(),
        GamePhase::LeaderPower { .. } => {
            "a leader power comes next: Roma recruits or Abu Simbel entombs".into()
        }
        GamePhase::Choice { .. } => "Ur picks the Age of its pawn next".into(),
        GamePhase::EdificePenalty { .. } => "the unfinished Edifice's penalty comes next".into(),
        GamePhase::GameOver => "the game is over".into(),
        _ => "this step does not fit the game".into(),
    }
}
