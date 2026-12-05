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
    Action, DISCARD_COIN_REWARD, JointAction, LeaderJointAction, PlayerAction, has_discard_build,
    resolve_actions, resolve_discard_build,
};
use crate::apply::apply_leader_effect;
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
        babel,
        great_projects,
        great_project_cards: [None; 3],
        great_project_tokens_remaining: [0; 3],
        active_babel_tiles: Vec::new(),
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
        state.edifice_pawns_remaining = edifice_pawn_counts(state.config.players);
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

    // Leaders expansion: draft leaders if enabled.
    if state.config.expansions.leaders && state.leaders.count() > 0 {
        draft_leaders(&mut state);
        state.phase = GamePhase::LeaderRecruitment { age: Age::I };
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

/// Draft leader cards: deal 4 per player, then simulate the pick-one-pass
/// draft.  Each round: every player randomly keeps one leader from their hand
/// and passes the rest to the right.  After 4 rounds each player has 4 leaders.
fn draft_leaders(state: &mut GameState) {
    let n = state.num_players();
    let mut all_leaders: Vec<LeaderId> = (0..state.leaders.count() as u32).map(LeaderId).collect();
    state.rng.shuffle(&mut all_leaders);
    let per_player = 4;

    // Deal initial hands of 4.
    let mut hands: Vec<Vec<LeaderId>> = (0..n)
        .map(|p| {
            let start = p * per_player;
            let end = (start + per_player).min(all_leaders.len());
            all_leaders[start..end].to_vec()
        })
        .collect();

    // Pick-one-pass-right, 4 rounds.  In each round every player keeps one
    // randomly chosen leader and passes the rest to their right.
    let mut kept: Vec<Vec<LeaderId>> = vec![Vec::new(); n];
    for _round in 0..per_player {
        let mut new_hands: Vec<Vec<LeaderId>> = vec![Vec::new(); n];
        for p in 0..n {
            if hands[p].is_empty() {
                continue;
            }
            // Randomly pick one to keep.
            let pick_idx = state.rng.range(hands[p].len());
            let picked = hands[p].swap_remove(pick_idx);
            kept[p].push(picked);
            // Pass remaining to the right (counterclockwise = right).
            let right = (p + n - 1) % n;
            new_hands[right].append(&mut hands[p]);
        }
        hands = new_hands;
    }

    for p in 0..n {
        state.players[p].leader_hand = std::mem::take(&mut kept[p]);
    }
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

/// Cards dealt per player: base game = 7, Cities expansion = 8.
fn cards_per_player(config: &GameConfig) -> usize {
    if config.expansions.cities || config.expansions.armada {
        8
    } else {
        7
    }
}

/// Turns per age: base game = 6, Cities expansion = 7. Babylon (Night)
/// adds one more turn for its owner (see [`advance`]).
pub(crate) fn turns_for_age(config: &GameConfig) -> u8 {
    if config.expansions.cities || config.expansions.armada {
        7
    } else {
        6
    }
}

/// Number of participation pawns per age for `players` players (Edifice).
///
/// | players | 3 | 4 | 5 | 6 | 7 |
/// | pawns   | 2 | 3 | 3 | 4 | 5 |
fn edifice_pawn_counts(players: u8) -> [u8; 3] {
    let n = match players {
        3 => 2,
        4 => 3,
        5 => 3,
        6 => 4,
        7 => 5,
        _ => 3,
    };
    [n, n, n]
}

/// Number of Great Project participation tokens per age for `players` players
/// (Babel expansion). The rules specify N-1 tokens per age.
fn great_project_token_counts(players: u8) -> [u8; 3] {
    let n = players.saturating_sub(1);
    [n, n, n]
}

/// Debt penalty (VP) for an edifice failure, per age.
fn edifice_debt_penalty(age: Age) -> i16 {
    match age {
        Age::I => 2,
        Age::II => 3,
        Age::III => 5,
    }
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
        "cities" => set.cities,
        "armada" => set.armada,
        "edifice" => set.edifice,
        "babel" => set.babel,
        "great_projects" => set.great_projects,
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
            resolve_actions(state, joint)?;

            // Babel expansion: reset per-turn Great Project participation flags.
            if state.config.expansions.babel {
                for p in 0..state.num_players() {
                    state.players[p].great_project_participated = false;
                }
                // Apply active Babel tile rule modifications.
                apply_babel_tiles(state);
            }

            rotate_hands(state);
            end_turn(state, age, turn)
        }
        GamePhase::DiscardBuild { age, turn } => {
            resolve_discard_build(state, joint)?;
            next_turn_or_age_end(state, age, turn)
        }
        GamePhase::GameOver => Err(GameError::GameOver),
        _ => Err(GameError::WrongPhase),
    }
}

/// Bookkeeping after a drafting turn resolves and hands rotate.
fn end_turn(state: &mut GameState, age: Age, turn: u8) -> Result<bool, GameError> {
    if turn == turns_for_age(&state.config) {
        // Age end: everyone discards the card they were passed, except a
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

    // Halikarnassos: a stage built this turn owes a build from the discard
    // pile. With nothing buildable there, the power is lost.
    let mut discard_build = false;
    for p in 0..state.num_players() as PlayerId {
        if !state.player(p).discard_build_pending {
            continue;
        }
        if has_discard_build(state, p) {
            discard_build = true;
        } else {
            state.player_mut(p).discard_build_pending = false;
        }
    }
    if discard_build {
        state.phase = GamePhase::DiscardBuild { age, turn };
        return Ok(false);
    }
    next_turn_or_age_end(state, age, turn)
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

/// Resolve the end of `age`: expansion projects, conflicts, then deal the
/// next Age or end the game.
fn end_age(state: &mut GameState, age: Age) -> Result<bool, GameError> {
    // Edifice expansion: resolve edifice before military conflict.
    if state.config.expansions.edifice {
        resolve_edifice(state, age);
    }

    // Babel expansion: resolve Great Projects before military conflict.
    if state.config.expansions.babel {
        resolve_great_project(state, age);
    }

    // Military conflict.
    state.phase = GamePhase::MilitaryResolution { age };
    resolve_conflict(state, age);

    // Naval conflict (Armada expansion).
    if state.config.expansions.armada {
        state.phase = GamePhase::NavalResolution { age };
        crate::military::resolve_naval_conflict(state, age);
    }

    match age.next() {
        Some(next_age) => {
            // Reset per-age edifice participation flags.
            if state.config.expansions.edifice {
                for p in 0..state.num_players() {
                    state.players[p].edifice_participated = false;
                }
            }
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

/// Resolve the leader recruitment phase: apply all players' leader actions
/// simultaneously, then deal the age deck and transition to Drafting.
///
/// Returns `true` when the game has ended (should not happen during
/// recruitment, but kept for API symmetry with [`advance`]).
pub fn advance_leader_recruitment(
    state: &mut GameState,
    joint: &LeaderJointAction,
) -> Result<bool, GameError> {
    let age = match state.phase {
        GamePhase::LeaderRecruitment { age } => age,
        GamePhase::GameOver => return Err(GameError::GameOver),
        _ => return Err(GameError::WrongPhase),
    };

    resolve_leader_recruitment(state, joint)?;

    // Special case: before Age III, each player has 2 leaders; the second
    // is returned to the box (discarded without coins).  This happens
    // automatically because we only process one action per player.
    // Any remaining leaders in hand after the last recruitment are also
    // returned to the box.
    if age == Age::III {
        for p in 0..state.num_players() {
            state.players[p].leader_hand.clear();
        }
    }

    // Reset per-age edifice participation flags.
    if state.config.expansions.edifice {
        for p in 0..state.num_players() {
            state.players[p].edifice_participated = false;
        }
    }

    // Babel expansion: reset per-age Great Project tokens.
    if state.config.expansions.babel {
        for p in 0..state.num_players() {
            state.players[p].great_project_tokens = 0;
            state.players[p].great_project_participated = false;
        }
    }

    deal_age(state, age);
    state.phase = GamePhase::Drafting { age, turn: 1 };
    Ok(false)
}

/// Resolve the edifice for `age` at age end (Edifice expansion).
///
/// If any participation pawns remain on the edifice card, construction fails:
/// players without a participation pawn suffer the age's debt penalty. If all
/// pawns were taken, construction succeeded and participants gain the reward
/// (rewards are applied when the last pawn is taken, not here).
fn resolve_edifice(state: &mut GameState, age: Age) {
    let pawns_left = state.edifice_pawns_remaining[age.index()];

    if pawns_left > 0 {
        // Construction failed: non-participants suffer the penalty.
        let penalty = edifice_debt_penalty(age);
        for p in 0..state.num_players() {
            if state.players[p].edifice_pawns == 0 {
                // Apply debt via the existing debt-token system.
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
    // If pawns_left == 0 the edifice was constructed and rewards were already
    // applied when the last pawn was taken.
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

/// Validate and apply all leader-recruitment actions simultaneously.
fn resolve_leader_recruitment(
    state: &mut GameState,
    joint: &LeaderJointAction,
) -> Result<(), GameError> {
    // ---- Phase 0: validate every action against the pre-turn state. -------
    for pa in joint {
        let hand = &state.player(pa.player).leader_hand;
        let leader = match &pa.action {
            crate::actions::LeaderRecruitAction::Recruit { leader } => *leader,
            crate::actions::LeaderRecruitAction::Discard { leader } => *leader,
            crate::actions::LeaderRecruitAction::BuildWonderWithLeader { leader, .. } => *leader,
        };
        if !hand.contains(&leader) {
            return Err(GameError::LeaderNotInHand {
                player: pa.player,
                leader,
            });
        }
        match &pa.action {
            crate::actions::LeaderRecruitAction::Recruit { leader } => {
                let p = state.player(pa.player);
                let def = state.leader_def(*leader);
                let cost = if p.free_leader_recruitment {
                    0
                } else {
                    def.cost
                };
                if p.coins < cost {
                    return Err(GameError::LeaderCostInfeasible {
                        player: pa.player,
                        leader: *leader,
                    });
                }
            }
            crate::actions::LeaderRecruitAction::Discard { .. } => {}
            crate::actions::LeaderRecruitAction::BuildWonderWithLeader {
                leader: _,
                stage,
                payment,
            } => {
                let p = state.player(pa.player);
                let wonder = state.wonder_def(p.wonder);
                if (*stage as usize) >= wonder.num_stages()
                    || *stage != p.wonder_stages.next_stage_index()
                {
                    return Err(GameError::WonderComplete { player: pa.player });
                }
                // Validate payment (only Paid is allowed for wonder builds).
                if payment.free != crate::payment::FreeReason::Paid {
                    return Err(GameError::InvalidFreeBuild {
                        player: pa.player,
                        card: CardId(0),
                    });
                }
                let cost = wonder.stage(*stage as usize).unwrap().cost.clone();
                if !validate_wonder_payment(state, pa.player, &cost, payment) {
                    return Err(GameError::PaymentInfeasible {
                        player: pa.player,
                        card: CardId(0),
                    });
                }
            }
        }
    }

    // ---- Phase 1: apply all actions. --------------------------------------
    for pa in joint {
        let leader = match &pa.action {
            crate::actions::LeaderRecruitAction::Recruit { leader } => *leader,
            crate::actions::LeaderRecruitAction::Discard { leader } => *leader,
            crate::actions::LeaderRecruitAction::BuildWonderWithLeader { leader, .. } => *leader,
        };
        // Remove the leader from the player's hand.
        let hand = &mut state.player_mut(pa.player).leader_hand;
        if let Some(pos) = hand.iter().position(|&l| l == leader) {
            hand.remove(pos);
        }

        match &pa.action {
            crate::actions::LeaderRecruitAction::Recruit { leader } => {
                let p = state.player(pa.player);
                let def = state.leader_def(*leader);
                let cost = if p.free_leader_recruitment {
                    0
                } else {
                    def.cost
                };
                state.player_mut(pa.player).coins -= cost;
                // Apply the leader's effect.
                let effect = state.leader_def(*leader).effect.clone();
                apply_leader_effect(state, pa.player, &effect, *leader);
                state.player_mut(pa.player).recruited_leaders.push(*leader);
            }
            crate::actions::LeaderRecruitAction::Discard { .. } => {
                state.player_mut(pa.player).coins = state
                    .player(pa.player)
                    .coins
                    .saturating_add(DISCARD_COIN_REWARD);
            }
            crate::actions::LeaderRecruitAction::BuildWonderWithLeader {
                stage, payment, ..
            } => {
                // Pay for the wonder stage (purchase coins go to neighbours).
                crate::actions::apply_payment(state, pa.player, payment);
                // Apply wonder stage effects.
                let stage_effects = state
                    .wonder_def(state.player(pa.player).wonder)
                    .stage(*stage as usize)
                    .unwrap()
                    .effects
                    .clone();
                for eff in &stage_effects {
                    crate::apply::apply_immediate(state, pa.player, eff);
                }
                state.player_mut(pa.player).wonder_stages.build_next();
                // Armada expansion: advance the wonder-linked fleet.
                if state.config.expansions.armada {
                    let p = state.player_mut(pa.player);
                    if let Some(fleet) = p.wonder_fleet {
                        let idx = fleet.index();
                        if p.fleet_positions[idx] < 6 {
                            p.fleet_positions[idx] += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

/// Validate that a payment plan is feasible for a wonder-stage cost.
fn validate_wonder_payment(
    state: &GameState,
    player: PlayerId,
    cost: &crate::resources::Cost,
    plan: &crate::payment::PaymentPlan,
) -> bool {
    let p = state.player(player);
    if plan.coins > p.coins {
        return false;
    }
    let mut own = [0u8; 7];
    for i in 0..7 {
        own[i] = cost.resources[i]
            .saturating_sub(plan.left[i])
            .saturating_sub(plan.right[i]);
    }
    if !crate::payment::can_produce(&p.production, &own) {
        return false;
    }
    let left_prod = &state.player(state.left(player)).production;
    if !crate::payment::can_produce(left_prod, &plan.left) {
        return false;
    }
    let right_prod = &state.player(state.right(player)).production;
    crate::payment::can_produce(right_prod, &plan.right)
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
