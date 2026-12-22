//! Top-level rules API and game lifecycle (spec sections 11, 19, Phase 5).
//!
//! The engine API is intentionally small:
//!
//! - [`setup`] builds a fresh, deal-ready `GameState`.
//! - [`legal_actions`], [`resolve_actions`], [`observation`], [`final_rewards`]
//!   are the spec's core entry points.
//! - [`advance`] drives one drafting turn: resolve a joint action, rotate
//!   hands, and advance the turn / age / military / end-of-game bookkeeping.

use std::sync::Arc;

use crate::actions::{
    Action, JointAction, LeaderJointAction, LeaderPlayerAction, PlayerAction, discard_builder,
    has_discard_build, has_pick, resolve_actions, resolve_choices, resolve_discard_build,
    resolve_leader_actions,
};
use crate::babel::{BabelTileRegistry, GreatProjectRegistry};
use crate::cards::CardRegistry;
use crate::edifice::EdificeRegistry;
use crate::error::GameError;
use crate::leaders::LeaderRegistry;
use crate::military::resolve_conflict;
use crate::state::{GameConfig, GamePhase, GameState, PlayerState, WonderSidePolicy};
use crate::types::{Age, CardColor, CardId, Direction, LeaderId, PlayerId, Seed, WonderId};
use crate::wonders::{WonderRegistry, WonderSide};

/// Turns per age in the base game (each player starts with 7 cards and plays
/// one per turn; the 7th is discarded).
pub const TURNS_PER_AGE: u8 = 6;

/// Build a fresh game state: validate config, assign wonders, grant starting
/// coins, shuffle and deal Age I.
pub fn setup(
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    seed: Seed,
) -> Result<GameState, GameError> {
    setup_with_leaders(
        config,
        cards,
        wonders,
        Arc::new(LeaderRegistry::new()),
        Arc::new(EdificeRegistry::new()),
        Arc::new(BabelTileRegistry::new()),
        Arc::new(GreatProjectRegistry::new()),
        seed,
    )
}

/// Build a fresh game state with Leaders expansion support.
#[allow(clippy::too_many_arguments)]
pub fn setup_with_leaders(
    config: GameConfig,
    cards: Arc<CardRegistry>,
    wonders: Arc<WonderRegistry>,
    leaders: Arc<LeaderRegistry>,
    edifice: Arc<EdificeRegistry>,
    babel: Arc<BabelTileRegistry>,
    great_projects: Arc<GreatProjectRegistry>,
    seed: Seed,
) -> Result<GameState, GameError> {
    config.validate().map_err(GameError::Setup)?;
    if !(3..=7).contains(&config.players) {
        return Err(GameError::Setup("players must be 3..=7".into()));
    }
    let n = config.players as usize;

    let mut rng = crate::rng::RngState::from_seed(seed.0);

    // Assign wonders (forced or random subset).
    let wonder_ids: Vec<WonderId> = match &config.forced_wonders {
        Some(w) => w.clone(),
        None => deal_wonders(&wonders, &config, &mut rng),
    };
    if wonder_ids.len() != n {
        return Err(GameError::Setup(format!(
            "need {} wonders, have {}",
            n,
            wonder_ids.len()
        )));
    }

    let mut players = Vec::with_capacity(n);
    for wid in &wonder_ids {
        let Some(def) = wonders.try_get(*wid) else {
            return Err(GameError::Setup(format!("unknown wonder id {}", wid.0)));
        };
        let mut player = PlayerState::new(*wid, def.num_stages() as u8, config.starting_coins);
        // The resource printed on the board is produced from the start.
        if let Some(resource) = def.base_resource {
            player.production.add_fixed(resource, 1);
            player.trade_production.add_fixed(resource, 1);
        }
        players.push(player);
    }

    let mut state = GameState {
        config,
        age: Age::I,
        turn: 1,
        phase: GamePhase::Setup,
        players,
        hands: vec![Vec::new(); n],
        // Sized for a whole game so turns do not reallocate: at most every
        // card is discarded, and one card per seat is left over each age.
        discarded: Vec::with_capacity(n * 7 * 3),
        last_age_unclaimed: Vec::with_capacity(n * 3),
        rng,
        cards,
        wonders,
        leaders,
        edifice,
        edifice_cards: [None; 3],
        edifice_pawns_remaining: [0; 3],
        island_decks: Default::default(),
        tax: Default::default(),
        pending_losses: Vec::new(),
        babel,
        great_projects,
        great_project_cards: [None; 3],
        great_project_tokens_remaining: [0; 3],
        active_babel_tiles: Vec::new(),
        leader_box: Vec::new(),
    };

    // Edifice expansion: select one random edifice per age and set pawn counts.
    if state.config.expansions.edifice && state.edifice.count() > 0 {
        for age in Age::ALL {
            let pool = state.edifice.for_age(age);
            if pool.is_empty() {
                continue;
            }
            let pick = state.rng.range(pool.len());
            state.edifice_cards[age.index()] = Some(pool[pick]);
        }
        state.edifice_pawns_remaining = [crate::edifice::pawn_count(state.config.players); 3];
    }

    // Armada expansion: one shuffled Island deck per level.
    if state.config.expansions.armada {
        let cards = Arc::clone(&state.cards);
        for island in &cards.islands {
            state.island_decks[island.level as usize].push(island.id);
        }
        for deck in &mut state.island_decks {
            state.rng.shuffle(deck);
        }
    }

    // Babel expansion: select one random Great Project per age and set token counts.
    if state.config.expansions.babel && state.great_projects.count() > 0 {
        for age in Age::ALL {
            let pool = state.great_projects.for_age(age);
            if pool.is_empty() {
                continue;
            }
            let pick = state.rng.range(pool.len());
            state.great_project_cards[age.index()] = Some(pool[pick]);
        }
        state.great_project_tokens_remaining = great_project_token_counts(state.config.players);
    }

    // Babel expansion: draft babel tiles (3 per player, pick-one-pass like leaders).
    if state.config.expansions.babel && state.babel.count() > 0 {
        draft_babel_tiles(&mut state);
    }

    // Board powers (Roma's leader costs) hold from the start.
    let boards = Arc::clone(&state.wonders);
    for p in 0..n as PlayerId {
        for effect in &boards.get(state.player(p).wonder).power {
            crate::apply::apply_board_power(&mut state, p, effect);
        }
    }

    // Leaders expansion: draft leaders if enabled.
    if state.config.expansions.leaders && state.leaders.count() > 0 {
        deal_leader_draft(&mut state);
        state.phase = GamePhase::LeaderDraft { round: 0 };
    } else {
        deal_age(&mut state, Age::I);
        state.phase = GamePhase::Drafting {
            age: Age::I,
            turn: 1,
        };
    }
    Ok(state)
}

/// Deal one distinct Wonder board per seat from the boards of the enabled
/// modules, then pick each board's side by `config.wonder_sides`.
fn deal_wonders(
    wonders: &WonderRegistry,
    config: &GameConfig,
    rng: &mut crate::rng::RngState,
) -> Vec<WonderId> {
    // Every board has a Day side, so Day ids enumerate the boards.
    let mut boards: Vec<WonderId> = wonders
        .all()
        .iter()
        .filter(|d| {
            !d.name.is_empty()
                && d.side == WonderSide::Day
                && is_expansion_enabled(d.expansion, &config.expansions)
        })
        .map(|d| d.id)
        .collect();
    rng.shuffle(&mut boards);
    boards.truncate(config.players as usize);
    for id in boards.iter_mut() {
        let night = match config.wonder_sides {
            WonderSidePolicy::Day => false,
            WonderSidePolicy::Night => true,
            WonderSidePolicy::Random => rng.range(2) == 1,
        };
        if night {
            let name = wonders.get(*id).name;
            // Boards without a transcribed Night side stay on Day.
            *id = wonders.find(name, WonderSide::Night).unwrap_or(*id);
        }
    }
    boards
}

/// Coins each player starts a Leaders game with, in place of the base game's
/// 3 (`GameConfig::starting_coins`).
pub const LEADERS_STARTING_COINS: u16 = 6;

/// Leaders each player drafts.
pub const LEADERS_PER_PLAYER: usize = 4;

/// Deal the leader draft: 4 leaders per player from the shuffled deck (with
/// the Cities bonus leaders when Cities is in play). The rest stay in the
/// box.
fn deal_leader_draft(state: &mut GameState) {
    let mut deck: Vec<LeaderId> = state
        .leaders
        .all()
        .iter()
        .filter(|d| {
            !d.name.is_empty() && is_expansion_enabled(d.expansion, &state.config.expansions)
        })
        .map(|d| d.id)
        .collect();
    assert!(deck.len() >= LEADERS_PER_PLAYER * state.num_players());
    state.rng.shuffle(&mut deck);
    let drafts = (0..state.num_players())
        .map(|_| deck.split_off(deck.len() - LEADERS_PER_PLAYER))
        .collect();
    state.give_leader_drafts(drafts);
    state.leader_box = deck;
}

/// Draft Babel tiles: deal 3 per player, then simulate the pick-one-pass
/// draft (like leaders).  Each round: every player randomly keeps one tile
/// from their hand and passes the rest to the right.  After 3 rounds each
/// player has 3 Babel tiles.
fn draft_babel_tiles(state: &mut GameState) {
    let n = state.num_players();
    let mut all_tiles: Vec<u8> = (0..state.babel.count() as u8).collect();
    state.rng.shuffle(&mut all_tiles);
    let per_player = 3;
    let needed = n * per_player;
    if all_tiles.len() < needed {
        return;
    }

    // Deal initial hands of 3.
    let mut hands: Vec<Vec<u8>> = (0..n)
        .map(|p| {
            let start = p * per_player;
            all_tiles[start..start + per_player].to_vec()
        })
        .collect();

    // Pick-one-pass-right, 3 rounds.
    let mut kept: Vec<Vec<u8>> = vec![Vec::new(); n];
    for _round in 0..per_player {
        let mut new_hands: Vec<Vec<u8>> = vec![Vec::new(); n];
        for p in 0..n {
            if hands[p].is_empty() {
                continue;
            }
            let pick_idx = state.rng.range(hands[p].len());
            let picked = hands[p].swap_remove(pick_idx);
            kept[p].push(picked);
            let right = (p + n - 1) % n;
            new_hands[right].append(&mut hands[p]);
        }
        hands = new_hands;
    }

    for p in 0..n {
        state.players[p].babel_tiles = std::mem::take(&mut kept[p]);
    }
}

/// Cards dealt per player: 7, plus one each for Cities and Armada (their
/// rulebooks: 9 cards when both are in play).
fn cards_per_player(config: &GameConfig) -> usize {
    7 + usize::from(config.expansions.cities) + usize::from(config.expansions.armada)
}

/// Turns per age: one fewer than the cards dealt. Babylon (Night) adds one
/// more turn for its owner (see [`advance`]).
pub(crate) fn turns_for_age(config: &GameConfig) -> u8 {
    cards_per_player(config) as u8 - 1
}

/// Number of Great Project participation tokens per age for `players` players
/// (Babel expansion). The rules specify N-1 tokens per age.
fn great_project_token_counts(players: u8) -> [u8; 3] {
    let n = players.saturating_sub(1);
    [n, n, n]
}

/// Debt penalty (VP) for a Great Project failure, per age (Babel expansion).
fn great_project_debt_penalty(age: Age) -> i16 {
    match age {
        Age::I => 2,
        Age::II => 3,
        Age::III => 5,
    }
}

/// Shuffle the `age` deck and deal cards to each player.
fn deal_age(state: &mut GameState, age: Age) {
    let n = state.num_players();
    let cpp = cards_per_player(&state.config);
    // The age's copies for this player count, minus disabled expansions.
    let mut deck = Vec::with_capacity(cpp * n + 2 * n);
    for def in state.cards.all() {
        if def.name.is_empty()
            || def.age != age
            || !is_expansion_enabled(def.expansion, &state.config.expansions)
        {
            continue;
        }
        for &marker in def.copies {
            if marker as usize <= n {
                deck.push(def.id);
            }
        }
    }

    // Cities: randomly select exactly N black cards (one per player).
    if state.config.expansions.cities {
        let mut black: Vec<CardId> = deck
            .iter()
            .filter(|&&id| state.card_def(id).color == CardColor::Black)
            .copied()
            .collect();
        deck.retain(|&id| state.card_def(id).color != CardColor::Black);
        state.rng.shuffle(&mut black);
        black.truncate(n);
        deck.extend(black);
    }

    // Armada: randomly select N armada cards (one per player).
    if state.config.expansions.armada {
        let mut armada: Vec<CardId> = deck
            .iter()
            .filter(|&&id| state.card_def(id).expansion == "armada")
            .copied()
            .collect();
        deck.retain(|&id| state.card_def(id).expansion != "armada");
        state.rng.shuffle(&mut armada);
        armada.truncate(n);
        deck.extend(armada);
    }

    // Age III: N + 2 guilds drawn at random from the enabled modules' guilds.
    if age == Age::III {
        let mut guilds: Vec<CardId> = deck
            .iter()
            .filter(|&&id| state.card_def(id).color == CardColor::Purple)
            .copied()
            .collect();
        deck.retain(|&id| state.card_def(id).color != CardColor::Purple);
        state.rng.shuffle(&mut guilds);
        guilds.truncate(n + 2);
        deck.extend(guilds);
    }

    state.rng.shuffle(&mut deck);
    debug_assert!(
        deck.len() >= cpp * n,
        "age {:?} deck {} < {}*{} = {}",
        age,
        deck.len(),
        cpp,
        n,
        cpp * n
    );
    state.hands.resize_with(n, Vec::new);
    for (p, hand) in state.hands.iter_mut().enumerate() {
        hand.clear();
        hand.extend(deck.iter().skip(p).step_by(n).take(cpp));
    }
    state.age = age;
    state.turn = 1;
    for p in state.players.iter_mut() {
        p.built_card_this_age = false;
    }
}

/// Whether a card whose `expansion` field is `exp` should be included given
/// the currently enabled expansion set.
fn is_expansion_enabled(exp: &str, set: &crate::types::ExpansionSet) -> bool {
    match exp {
        "" => true,
        "leaders" => set.leaders,
        "leaders-expert" => set.leaders && set.expert_leaders,
        "cities" => set.cities,
        "armada" => set.armada,
        "edifice" => set.edifice,
        "additional" => set.additional_wonders || set.edifice,
        "babel" => set.babel,
        "great_projects" => set.great_projects,
        "promo" => set.promos,
        // Promos printed for Cities (Shadow Guild) need both.
        "promo-cities" => set.promos && set.cities,
        _ => true,
    }
}

/// Rotate hands in the current age's passing direction.
fn rotate_hands(state: &mut GameState) {
    // Passing left moves hand i to seat i + 1.
    match state.age.pass_direction() {
        Direction::Left => state.hands.rotate_right(1),
        Direction::Right => state.hands.rotate_left(1),
    }
}

/// Drive one step of an Age: a drafting turn or a Halikarnassos discard
/// build. Resolves the joint action, then advances the turn / age / military
/// / end-of-game bookkeeping.
///
/// A seat with no legal actions sits the step out and must not appear in
/// `joint`; every other seat acts exactly once.
///
/// Returns `true` when the game has ended (phase == `GameOver`).
pub fn advance(state: &mut GameState, joint: &JointAction) -> Result<bool, GameError> {
    match state.phase {
        GamePhase::Drafting { age, turn } => {
            start_bank_turn(state);
            resolve_actions(state, joint)?;

            // Babel expansion: reset per-turn Great Project participation flags.
            if state.config.expansions.babel {
                for p in 0..state.num_players() {
                    state.players[p].great_project_participated = false;
                }
                // Apply active Babel tile rule modifications.
                apply_babel_tiles(state);
            }

            // After the last turn nobody passes: each seat discards the card
            // left in its own hand, which Babylon (Night) plays instead.
            if turn < turns_for_age(&state.config) {
                rotate_hands(state);
            }
            end_turn(state, age, turn)
        }
        GamePhase::DiscardBuild { age, turn } => {
            resolve_discard_build(state, joint)?;
            if turn == 0 {
                // Solomon builds before the Age's first turn. The rules do not
                // say whether that is Olympia (Night)'s first card of the Age;
                // on BGA it is not, and the power still waits.
                for p in &mut state.players {
                    p.built_card_this_age = false;
                }
            }
            // A Forging Agency may still be waiting for its build.
            after_step(state, age, turn)
        }
        GamePhase::Choice { age, turn } => {
            resolve_choices(state, joint)?;
            after_step(state, age, turn)
        }
        GamePhase::EdificePenalty { age } => {
            resolve_choices(state, joint)?;
            if open_decisions(state) {
                return Ok(false);
            }
            finish_age(state, age)
        }
        GamePhase::GameOver => Err(GameError::GameOver),
        _ => Err(GameError::WrongPhase),
    }
}

/// A new turn begins: Berenice's extra coin is due again. The steps a turn
/// opens (powers, discard builds, conflicts) belong to it, and so, as on
/// BGA, does the recruitment that follows an Age's last turn.
fn start_bank_turn(state: &mut GameState) {
    for p in &mut state.players {
        p.bank_bonus_used = false;
    }
}

/// Bookkeeping after a drafting turn resolves and hands rotate.
fn end_turn(state: &mut GameState, age: Age, turn: u8) -> Result<bool, GameError> {
    if turn == turns_for_age(&state.config) {
        // Age end: everyone discards the card left in their hand, except a
        // Babylon (Night) owner, who plays it in an extra turn.
        for p in 0..state.num_players() {
            if state.players[p].can_play_last_card {
                continue;
            }
            if let Some(card) = state.hands[p].pop() {
                state.discarded.push(card);
                state.last_age_unclaimed.push(card);
            }
            debug_assert!(state.hands[p].is_empty());
        }
    }

    // Roma and Abu Simbel stages owe leader powers; Halikarnassos stages
    // owe a build from the discard pile.
    after_step(state, age, turn)
}

/// Whether any seat owes a discard build it can make; [`discard_builder`]
/// says which acts next. A seat with nothing buildable in the discard pile
/// loses its builds: the pile only shrinks until the step ends.
fn open_discard_build(state: &mut GameState) -> bool {
    for p in 0..state.num_players() as PlayerId {
        if state.player(p).discard_builds_owed != 0 && !has_discard_build(state, p) {
            state.player_mut(p).discard_builds_owed = 0;
        }
    }
    discard_builder(state).is_some()
}

/// Let the seat whose discard build is pending go without it, as its rule
/// ("may build") allows. Not a move the agents are offered: it exists to
/// replay games in which people declined.
pub fn decline_discard_build(state: &mut GameState) -> Result<(), GameError> {
    let GamePhase::DiscardBuild { age, turn } = state.phase else {
        return Err(GameError::WrongPhase);
    };
    let builder = discard_builder(state).ok_or(GameError::WrongPhase)?;
    let owed = &mut state.player_mut(builder).discard_builds_owed;
    *owed &= *owed - 1; // the lowest bit: the power that resolves first
    after_step(state, age, turn)?;
    Ok(())
}

/// Move to the next drafting turn, Babylon's extra turn, or the Age end.
fn next_turn_or_age_end(state: &mut GameState, age: Age, turn: u8) -> Result<bool, GameError> {
    let last_turn = turns_for_age(&state.config);
    let extra_turn = turn == last_turn && state.hands.iter().any(|h| !h.is_empty());
    if turn < last_turn || extra_turn {
        state.turn = turn + 1;
        state.phase = GamePhase::Drafting {
            age,
            turn: turn + 1,
        };
        return Ok(false);
    }
    debug_assert!(state.hands.iter().all(|h| h.is_empty()));
    end_age(state, age)
}

/// Resolve the end of `age`. An unfinished Edifice first punishes the
/// players without a pawn; a card or tokens to give up wait for their
/// choice.
fn end_age(state: &mut GameState, age: Age) -> Result<bool, GameError> {
    if state.config.expansions.edifice && crate::edifice::apply_penalties(state, age) {
        state.phase = GamePhase::EdificePenalty { age };
        return Ok(false);
    }
    finish_age(state, age)
}

/// The rest of the Age end: projects, conflicts, then deal the next Age or
/// end the game.
fn finish_age(state: &mut GameState, age: Age) -> Result<bool, GameError> {
    // Babel expansion: resolve Great Projects before military conflict.
    if state.config.expansions.babel {
        resolve_great_project(state, age);
    }

    // Military conflict.
    let fought = resolve_conflict(state, age);

    // Armada: Boardings are Military Conflicts too, then the Naval Conflict.
    if state.config.expansions.armada {
        crate::armada::resolve_boardings(state, age, fought);
        crate::armada::resolve_naval_conflict(state, age);
    }

    match age.next() {
        Some(next_age) => {
            // Babel expansion: reset per-age Great Project tokens.
            if state.config.expansions.babel {
                for p in 0..state.num_players() {
                    state.players[p].great_project_tokens = 0;
                    state.players[p].great_project_participated = false;
                }
            }
            if state.config.expansions.leaders {
                state.phase = GamePhase::LeaderRecruitment { age: next_age };
            } else {
                deal_age(state, next_age);
                state.phase = GamePhase::Drafting {
                    age: next_age,
                    turn: 1,
                };
            }
            Ok(false)
        }
        None => {
            state.phase = GamePhase::GameOver;
            Ok(true)
        }
    }
}

/// Drive one step of a leader phase ([`GamePhase::is_leader_phase`]): a
/// draft round, the recruitment before an Age, or a Roma / Abu Simbel power.
/// Seats with no legal leader action sit the step out.
///
/// Returns `true` when the game has ended (should not happen during
/// recruitment, but kept for API symmetry with [`advance`]).
pub fn advance_leader_recruitment(
    state: &mut GameState,
    joint: &LeaderJointAction,
) -> Result<bool, GameError> {
    let age = match state.phase {
        GamePhase::LeaderRecruitment { age } => age,
        GamePhase::LeaderDraft { round } => {
            resolve_leader_actions(state, joint)?;
            pass_leader_draft(state);
            state.phase = if (round as usize) + 1 < LEADERS_PER_PLAYER {
                GamePhase::LeaderDraft { round: round + 1 }
            } else {
                GamePhase::LeaderRecruitment { age: Age::I }
            };
            return Ok(false);
        }
        GamePhase::LeaderPower { age, turn } => {
            resolve_leader_actions(state, joint)?;
            return after_step(state, age, turn);
        }
        GamePhase::GameOver => return Err(GameError::GameOver),
        _ => return Err(GameError::WrongPhase),
    };

    resolve_leader_actions(state, joint)?;

    // Before Age III each player holds 2 leaders and recruits 1; the other
    // returns to the box, unless Roma (Night) can still recruit it.
    if age == Age::III {
        for p in 0..state.num_players() as PlayerId {
            if !can_recruit_later(state, p) {
                let hand = std::mem::take(&mut state.player_mut(p).leader_hand);
                state.leader_box.extend(hand);
            }
        }
    }

    // Reset Caligula's once-per-Age free build.
    for p in 0..state.num_players() {
        state.players[p].free_black_used = false;
    }

    // Babel expansion: reset per-age Great Project tokens.
    if state.config.expansions.babel {
        for p in 0..state.num_players() {
            state.players[p].great_project_tokens = 0;
            state.players[p].great_project_participated = false;
        }
    }

    deal_age(state, age);
    after_step(state, age, 0)
}

/// [`advance`] in any phase, for joint actions from
/// [`crate::actions::decisions_into`].
pub fn advance_decisions(state: &mut GameState, joint: &JointAction) -> Result<bool, GameError> {
    if !state.phase.is_leader_phase() {
        return advance(state, joint);
    }
    let plays = joint
        .iter()
        .map(|chosen| match &chosen.action {
            Action::Leader(play) => Ok(LeaderPlayerAction {
                player: chosen.player,
                action: play.clone(),
            }),
            _ => Err(GameError::IllegalAction {
                player: chosen.player,
            }),
        })
        .collect::<Result<LeaderJointAction, _>>()?;
    advance_leader_recruitment(state, &plays)
}

/// Pass every remaining draft hand to the right.
fn pass_leader_draft(state: &mut GameState) {
    let mut drafts: Vec<Vec<LeaderId>> = state
        .players
        .iter_mut()
        .map(|p| std::mem::take(&mut p.leader_draft))
        .collect();
    // Passing right moves hand i to seat i - 1, as in `rotate_hands`.
    drafts.rotate_left(1);
    state.give_leader_drafts(drafts);
}

/// Whether `player` owes or may still earn an extra recruitment (Roma Night).
fn can_recruit_later(state: &GameState, player: PlayerId) -> bool {
    let p = state.player(player);
    let wonder = state.wonder_def(p.wonder);
    let stages = &p.wonder_stages;
    p.leader_recruits_pending > 0
        || (0..stages.max).any(|stage| {
            !stages.is_built(stage)
                && wonder.stages[stage as usize]
                    .effects
                    .contains(&crate::effects::Effect::RecruitLeader)
        })
}

/// After a turn (or, with `turn` 0, after recruitment): open the owed
/// leader powers, the choices effects ask for, the Armada explorations and
/// the discard builds, in that order. Then the turn's coin losses and tax
/// land, and play moves on.
fn after_step(state: &mut GameState, age: Age, turn: u8) -> Result<bool, GameError> {
    if open_leader_power(state) {
        state.phase = GamePhase::LeaderPower { age, turn };
        return Ok(false);
    }
    if open_decisions(state) || crate::armada::open_exploration(state) {
        state.phase = GamePhase::Choice { age, turn };
        return Ok(false);
    }
    if open_discard_build(state) {
        state.phase = GamePhase::DiscardBuild { age, turn };
        return Ok(false);
    }
    crate::apply::settle_losses(state);
    next_turn_or_age_end(state, age, turn)
}

/// Whether any seat owes a decision. A decision with nothing to pick (no
/// fleet left to advance) is dropped.
fn open_decisions(state: &mut GameState) -> bool {
    let mut open = false;
    for p in 0..state.num_players() as PlayerId {
        while !state.player(p).decisions.is_empty() && !has_pick(state, p) {
            state.player_mut(p).decisions.remove(0);
        }
        open |= !state.player(p).decisions.is_empty();
    }
    open
}

/// Whether any seat owes a leader power it can use. A power with nothing to
/// act on (no recruited leader to entomb, no affordable leader to recruit)
/// is lost.
fn open_leader_power(state: &mut GameState) -> bool {
    let mut open = false;
    for p in 0..state.num_players() as PlayerId {
        let player = state.player(p);
        let entomb = player.entombs_pending > 0 && !player.recruited_leaders.is_empty();
        let cost = |leader| crate::actions::leader_cost(state, p, leader);
        let recruit = player.leader_recruits_pending > 0
            && player.leader_hand.iter().any(|&l| cost(l) <= player.coins);
        let player = state.player_mut(p);
        if !entomb {
            player.entombs_pending = 0;
        }
        if !recruit {
            player.leader_recruits_pending = 0;
        }
        open |= entomb || recruit;
    }
    open
}

/// Resolve the Great Project for `age` at age end (Babel expansion).
///
/// If any participation tokens remain on the Great Project card, construction
/// failed: players without a participation token suffer the age's debt penalty.
/// If all tokens were taken, construction succeeded and rewards were already
/// applied when the last token was taken (in `try_great_project_participate`).
fn resolve_great_project(state: &mut GameState, age: Age) {
    let tokens_left = state.great_project_tokens_remaining[age.index()];

    if tokens_left > 0 {
        // Construction failed: non-participants suffer the penalty.
        let penalty = great_project_debt_penalty(age);
        for p in 0..state.num_players() {
            if state.players[p].great_project_tokens == 0 {
                if penalty == 5 {
                    state.players[p].debt_tokens_5 =
                        state.players[p].debt_tokens_5.saturating_add(1);
                } else {
                    state.players[p].debt_tokens_1 =
                        state.players[p].debt_tokens_1.saturating_add(penalty as u8);
                }
            }
        }
    }
    // If tokens_left == 0 the project succeeded and rewards were already
    // applied when the last token was taken.
}

/// Babel expansion: apply active Babel tile rule modifications.
///
/// Tiles built during the turn are already tracked in `active_babel_tiles`.
/// The full rule modifications are complex and not yet implemented; this
/// function is the hook where they would be applied. Each
/// [`crate::babel::BabelTileEffect`] variant modifies the rules as follows:
///
/// - `Tax(n)`: all players pay `n` coins (× current age) when building
///   matching structures.
/// - `FreeMilitary`: ignore the resource cost of military (red) structures
///   and wonder stages (coins still required).
/// - `ChainSharing`: both neighbours' buildings may be used for free-chain
///   construction (not just one's own).
/// - `CommerceModifier`: modify commerce rules (rebates/increases on
///   neighbour resource purchases).
/// - `ResourceRestriction`: restrict resource production (e.g. brown
///   double-resource cards become unusable).
/// - `VpBonus(n)`: flat victory-point bonus granted at game end.
/// - `CoinBonus(n)`: coin bonus granted when conditions are met.
/// - `MilitaryTokenMod`: modify military victory/defeat token values.
fn apply_babel_tiles(state: &GameState) {
    // Active tiles are tracked in `state.active_babel_tiles`. Rule
    // modifications per `BabelTileEffect` are documented in the doc-comment
    // above; not yet applied (simplified).
    for &tile_id in &state.active_babel_tiles {
        // Confirm the tile exists in the registry.
        let _tile = state.babel.get(tile_id);
    }
}

// ---- spec core API re-exports ---------------------------------------------

pub use crate::actions::leader_legal_actions;
pub use crate::actions::legal_actions;
pub use crate::observation::observation;
pub use crate::scoring::final_rewards;

/// Convenience: build a `PlayerAction`.
pub fn player_action(player: PlayerId, action: Action) -> PlayerAction {
    PlayerAction { player, action }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;

    /// A minimal 2-card-per-age registry is impossible via content; instead we
    /// sanity-check turn accounting with a 3-player real base game set up in
    /// the integration tests. Here we only test pure helpers.
    #[test]
    fn turns_per_age_is_six() {
        assert_eq!(TURNS_PER_AGE, 6);
    }
}
