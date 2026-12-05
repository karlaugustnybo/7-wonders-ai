//! Action model and the legal-action generator (spec sections 17, 19, 20).
//!
//! 7 Wonders is a simultaneous game: every player chooses one action per
//! drafting turn without seeing the others' choices. The engine therefore
//! exposes [`legal_actions`] per player and resolves a full [`JointAction`]
//! at once via [`resolve_actions`].

use crate::apply::{apply_deferred, apply_immediate};
use crate::error::GameError;

use crate::payment::{FreeReason, PaymentContext, PaymentPlan, payment_options};
use crate::state::{GamePhase, GameState};
use crate::types::{CardId, LeaderId, PlayerId, StageIndex};

/// A single player action (spec section 17).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Action {
    /// Build a structure from the hand, paying `payment`.
    BuildCard { card: CardId, payment: PaymentPlan },
    /// Bury `card` to build the next wonder `stage`, paying `payment`.
    BuildWonder {
        card: CardId,
        stage: StageIndex,
        payment: PaymentPlan,
    },
    /// Discard `card` to the discard pile and gain 3 coins.
    Discard { card: CardId },
    /// Babel expansion: discard `card` to build Babel tile `tile` onto the
    /// Babel board.
    BuildBabelTile { card: CardId, tile: u8 },
}

impl Action {
    /// The hand card this action consumes.
    pub fn card(&self) -> CardId {
        match self {
            Action::BuildCard { card, .. }
            | Action::BuildWonder { card, .. }
            | Action::Discard { card }
            | Action::BuildBabelTile { card, .. } => *card,
        }
    }
}

/// A player paired with their chosen action.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct PlayerAction {
    pub player: PlayerId,
    pub action: Action,
}

/// One action per player, resolved simultaneously.
pub type JointAction = Vec<PlayerAction>;

/// Coins granted for discarding a card.
pub const DISCARD_COIN_REWARD: u16 = 3;

/// Generate every legal action for `player` in the current state.
///
/// The returned actions are guaranteed resolvable. Distinct payment plans
/// (including left vs right purchases) are distinct actions, per the spec.
/// An empty list means the player sits this step out: their hand is empty
/// (Babylon's extra turn) or they owe no discard build.
pub fn legal_actions(state: &GameState, player: PlayerId) -> Vec<Action> {
    let mut out = Vec::new();
    legal_actions_into(state, player, &mut out);
    out
}

/// [`legal_actions`] into a reused buffer: `out` is cleared, then filled.
/// Hot loops should keep one buffer, since the list often has hundreds of
/// entries.
pub fn legal_actions_into(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    out.clear();
    match state.phase {
        GamePhase::Drafting { .. } => hand_actions(state, player, out),
        GamePhase::DiscardBuild { .. } => discard_build_actions(state, player, out),
        _ => {}
    }
}

/// Drafting turn: every way to play each card in the hand.
fn hand_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    let p = state.player(player);
    let hand = &state.hands[player as usize];
    let payments = PaymentContext::new(state, player);
    // Per-thread scratch for payment plans, so pricing does not allocate.
    // pool[..stage_end] holds the wonder-stage plans; each card's plans
    // follow them.
    let mut pool = PLAN_POOL.take();
    pool.clear();
    // The next wonder stage costs the same whichever card is buried.
    let stage_idx = p.wonder_stages.next_stage_index();
    if let Some(stage) = state.wonder_def(p.wonder).stage(stage_idx as usize) {
        payments.options_into(&stage.cost, &mut pool);
    }
    let stage_end = pool.len();
    let babel = state.config.expansions.babel;

    out.reserve(hand.len() * (3 + stage_end));
    for &card in hand {
        // Discard is always legal.
        out.push(Action::Discard { card });

        // Build structure — forbidden if the player already built a card
        // with this name (the Age I and Age II grey cards share names).
        if !p.has_built_name(state.card_def(card).name) {
            // One free build at most: a chain, else an Olympia power. Paying
            // stays legal alongside it.
            if is_chainable_from(state, player, card) {
                out.push(Action::BuildCard {
                    card,
                    payment: PaymentPlan::free(),
                });
            } else if !state.card_def(card).cost.is_free() && is_wonder_free(state, player, card) {
                out.push(Action::BuildCard {
                    card,
                    payment: PaymentPlan::wonder(),
                });
            }
            // Paid builds: one action per feasible payment plan.
            pool.truncate(stage_end);
            payments.options_into(&state.card_def(card).cost, &mut pool);
            out.extend(
                pool[stage_end..]
                    .iter()
                    .map(|&payment| Action::BuildCard { card, payment }),
            );
        }

        // Build wonder stage — always allowed (burying a duplicate is legal),
        // provided the wonder is not complete.
        out.extend(
            pool[..stage_end]
                .iter()
                .map(|&payment| Action::BuildWonder {
                    card,
                    stage: stage_idx,
                    payment,
                }),
        );

        // Babel expansion: discard card to build a Babel tile.
        if babel {
            for &tile in &p.babel_tiles {
                out.push(Action::BuildBabelTile { card, tile });
            }
        }
    }
    PLAN_POOL.set(pool);
}

/// Halikarnassos step: one free build per distinct card name in the discard
/// pile that the player has not built yet.
fn discard_build_actions(state: &GameState, player: PlayerId, out: &mut Vec<Action>) {
    let p = state.player(player);
    if !p.discard_build_pending {
        return;
    }
    let mut seen: Vec<&'static str> = Vec::new();
    for &card in &state.discarded {
        let name = state.card_def(card).name;
        if p.has_built_name(name) || seen.contains(&name) {
            continue;
        }
        seen.push(name);
        out.push(Action::BuildCard {
            card,
            payment: PaymentPlan::discard(),
        });
    }
}

/// Whether `player` has any card in the discard pile they could build.
pub(crate) fn has_discard_build(state: &GameState, player: PlayerId) -> bool {
    let p = state.player(player);
    state
        .discarded
        .iter()
        .any(|&card| !p.has_built_name(state.card_def(card).name))
}

/// Whether an Olympia power makes `card` free for `player` this turn.
fn is_wonder_free(state: &GameState, player: PlayerId, card: CardId) -> bool {
    let p = state.player(player);
    if p.free_first_of_age && !p.built_card_this_age {
        return true;
    }
    if p.free_last_of_age && state.turn == crate::rules::turns_for_age(&state.config) {
        return true;
    }
    if p.free_first_of_color {
        let color = state.card_def(card).color;
        return !p
            .built_cards
            .iter()
            .any(|id| state.card_def(id).color == color);
    }
    false
}

thread_local! {
    static PLAN_POOL: std::cell::Cell<Vec<PaymentPlan>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Whether `player` may build `card` for free via chaining: either one of the
/// player's built cards lists its name in `chains_to`, or its `chains_from`
/// names a card the player has built.
fn is_chainable_from(state: &GameState, player: PlayerId, card: CardId) -> bool {
    state
        .cards
        .chain_sources(card)
        .intersects(&state.player(player).built_cards)
}

/// Validate that `plan` is feasible for `player` to pay `cost` in `state`.
fn validate_payment(
    state: &GameState,
    player: PlayerId,
    cost: &crate::resources::Cost,
    plan: &PaymentPlan,
) -> bool {
    match plan.free {
        // Free builds are checked by the caller, which knows the reason.
        FreeReason::Chain | FreeReason::Wonder | FreeReason::Discard => true,
        FreeReason::Paid => {
            let p = state.player(player);
            if plan.coins > p.coins {
                return false;
            }
            // own part = required - left - right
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
    }
}

/// Resolve a simultaneous joint action, mutating `state`.
///
/// All actions are validated against the pre-turn state first; if any is
/// invalid the state is left unchanged and an error is returned. Effects are
/// then applied in two phases (structural, then coin-per) so that
/// `CoinsPer` effects see every card built this turn.
pub fn resolve_actions(state: &mut GameState, joint: &JointAction) -> Result<(), GameError> {
    // ---- Phase 0: validate every action against the pre-turn state. -------
    // Exactly the seats holding cards act, once each.
    check_seats(state, joint, |state, player| {
        !state.hands[player as usize].is_empty()
    })?;
    for pa in joint {
        let hand = &state.hands[pa.player as usize];
        let card = pa.action.card();
        if !hand.contains(&card) {
            return Err(GameError::CardNotInHand {
                player: pa.player,
                card,
            });
        }
        match &pa.action {
            Action::BuildCard { card, payment } => {
                let p = state.player(pa.player);
                if p.has_built_name(state.card_def(*card).name) {
                    return Err(GameError::AlreadyBuilt {
                        player: pa.player,
                        card: *card,
                    });
                }
                let free_valid = match payment.free {
                    FreeReason::Paid => true,
                    FreeReason::Chain => is_chainable_from(state, pa.player, *card),
                    FreeReason::Wonder => is_wonder_free(state, pa.player, *card),
                    FreeReason::Discard => false,
                };
                if !free_valid {
                    return Err(GameError::InvalidFreeBuild {
                        player: pa.player,
                        card: *card,
                    });
                }
                match payment.free {
                    FreeReason::Chain | FreeReason::Wonder | FreeReason::Discard => {}
                    FreeReason::Paid => {
                        let cost = state.card_def(*card).cost.clone();
                        if !validate_payment(state, pa.player, &cost, payment) {
                            return Err(GameError::PaymentInfeasible {
                                player: pa.player,
                                card: *card,
                            });
                        }
                    }
                }
            }
            Action::BuildWonder {
                card,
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
                match payment.free {
                    FreeReason::Chain | FreeReason::Wonder | FreeReason::Discard => {
                        return Err(GameError::InvalidFreeBuild {
                            player: pa.player,
                            card: *card,
                        });
                    }
                    FreeReason::Paid => {
                        let cost = wonder.stage(*stage as usize).unwrap().cost.clone();
                        if !validate_payment(state, pa.player, &cost, payment) {
                            return Err(GameError::PaymentInfeasible {
                                player: pa.player,
                                card: *card,
                            });
                        }
                    }
                }
            }
            Action::BuildBabelTile { tile, .. } => {
                let p = state.player(pa.player);
                if !p.babel_tiles.contains(tile) {
                    return Err(GameError::InvalidFreeBuild {
                        player: pa.player,
                        card,
                    });
                }
            }
            Action::Discard { .. } => {}
        }
    }

    // ---- Phase 1: structural — add builds, apply non-CoinsPer effects. -----
    let mut deferred_coins: Vec<(PlayerId, Vec<crate::effects::Effect>)> = Vec::new();

    for pa in joint {
        let card = pa.action.card();
        // Remove the card from the player's hand (consumed).
        let hand = &mut state.hands[pa.player as usize];
        if let Some(pos) = hand.iter().position(|c| *c == card) {
            hand.remove(pos);
        }

        match &pa.action {
            Action::BuildCard { card, payment } => {
                apply_payment(state, pa.player, payment);
                let deferred = build_card(state, pa.player, *card);
                if !deferred.is_empty() {
                    deferred_coins.push((pa.player, deferred));
                }
            }
            Action::BuildWonder { stage, payment, .. } => {
                apply_payment(state, pa.player, payment);
                let wonders = std::sync::Arc::clone(&state.wonders);
                let stage_effects = &wonders
                    .get(state.player(pa.player).wonder)
                    .stage(*stage as usize)
                    .unwrap()
                    .effects;
                let mut deferred = Vec::new();
                for eff in stage_effects {
                    if let Some(deferred_eff) = apply_immediate(state, pa.player, eff) {
                        deferred.push(deferred_eff);
                    }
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
                // Edifice expansion: auto-participate when building a wonder
                // stage (simplified — no player choice for now).
                try_edifice_participate(state, pa.player);
                if !deferred.is_empty() {
                    deferred_coins.push((pa.player, deferred));
                }
            }
            Action::Discard { card } => {
                state.discarded.push(*card);
                let p = state.player_mut(pa.player);
                p.coins = p.coins.saturating_add(DISCARD_COIN_REWARD);
            }
            Action::BuildBabelTile { card, tile } => {
                // Discard the card (no coin reward) and build the tile.
                state.discarded.push(*card);
                // Remove the tile from the player's hand.
                let p = state.player_mut(pa.player);
                if let Some(pos) = p.babel_tiles.iter().position(|&t| t == *tile) {
                    p.babel_tiles.remove(pos);
                }
                p.babel_tiles_built += 1;
                // Queue the tile for the Babel board (placed after all actions resolve).
                state.active_babel_tiles.push(*tile);
            }
        }
    }

    // ---- Phase 2: coin-per effects against the post-build state. ----------
    for (player, effects) in deferred_coins {
        for eff in &effects {
            apply_deferred(state, player, eff);
        }
    }

    Ok(())
}

/// Resolve the Halikarnassos step: each player owing a discard build takes
/// one card from the discard pile and builds it for free.
pub fn resolve_discard_build(state: &mut GameState, joint: &JointAction) -> Result<(), GameError> {
    check_seats(state, joint, |state, player| {
        state.player(player).discard_build_pending
    })?;
    for pa in joint {
        let Action::BuildCard { card, payment } = &pa.action else {
            return Err(GameError::WrongPhase);
        };
        if payment.free != FreeReason::Discard {
            return Err(GameError::InvalidFreeBuild {
                player: pa.player,
                card: *card,
            });
        }
        if !state.discarded.contains(card) {
            return Err(GameError::CardNotInHand {
                player: pa.player,
                card: *card,
            });
        }
        if state
            .player(pa.player)
            .has_built_name(state.card_def(*card).name)
        {
            return Err(GameError::AlreadyBuilt {
                player: pa.player,
                card: *card,
            });
        }
    }
    let mut deferred_coins = Vec::new();
    for pa in joint {
        let card = pa.action.card();
        // Only one Halikarnassos is ever in play, so two players never race
        // for the same discarded copy.
        let pos = state.discarded.iter().position(|&c| c == card);
        let pos = pos.expect("validated: card is in the discard pile");
        state.discarded.remove(pos);
        state.player_mut(pa.player).discard_build_pending = false;
        deferred_coins.push((pa.player, build_card(state, pa.player, card)));
    }
    for (player, effects) in deferred_coins {
        for eff in &effects {
            apply_deferred(state, player, eff);
        }
    }
    Ok(())
}

/// Check that `joint` holds one action for every seat where `must_act` holds
/// and none for any other seat.
fn check_seats(
    state: &GameState,
    joint: &JointAction,
    must_act: impl Fn(&GameState, PlayerId) -> bool,
) -> Result<(), GameError> {
    let mut acted = [false; 8];
    for pa in joint {
        let seat = pa.player as usize;
        if seat >= state.num_players() || !must_act(state, pa.player) {
            return Err(GameError::IllegalAction { player: pa.player });
        }
        if acted[seat] {
            return Err(GameError::DuplicateAction { player: pa.player });
        }
        acted[seat] = true;
    }
    for player in 0..state.num_players() as PlayerId {
        if !acted[player as usize] && must_act(state, player) {
            return Err(GameError::MissingAction { player });
        }
    }
    Ok(())
}

/// Put `card` into `player`'s city and apply its immediate effects. Returns
/// the effects deferred to the coin phase.
fn build_card(
    state: &mut GameState,
    player: PlayerId,
    card: CardId,
) -> Vec<crate::effects::Effect> {
    // Borrow the definition from a registry handle so effects can mutate the
    // state without cloning them.
    let cards = std::sync::Arc::clone(&state.cards);
    let def = cards.get(card);
    let mut deferred = Vec::new();
    for eff in &def.effects {
        if let Some(deferred_eff) = apply_immediate(state, player, eff) {
            deferred.push(deferred_eff);
        }
    }
    let p = state.player_mut(player);
    p.built_cards.insert(card);
    p.built_names.push(def.name);
    p.built_card_this_age = true;
    // Babel expansion: Great Project participation.
    try_great_project_participate(state, player, def.color);
    // Armada expansion: advance the matching fleet when building a
    // Red/Yellow/Blue/Green card (simplified — no naval construction cost
    // payment for now).
    if state.config.expansions.armada {
        let fleet_idx = match def.color {
            crate::types::CardColor::Red => Some(0),
            crate::types::CardColor::Yellow => Some(1),
            crate::types::CardColor::Blue => Some(2),
            crate::types::CardColor::Green => Some(3),
            _ => None,
        };
        if let Some(idx) = fleet_idx {
            let p = state.player_mut(player);
            if p.fleet_positions[idx] < 6 {
                p.fleet_positions[idx] += 1;
            }
        }
    }
    deferred
}

/// Subtract coins for a paid plan (free builds cost nothing).
/// Purchase coins go to the respective neighbours; the card/wonder coin cost
/// goes to the bank.
pub(crate) fn apply_payment(state: &mut GameState, player: PlayerId, plan: &PaymentPlan) {
    if plan.free == FreeReason::Paid {
        let left = state.left(player);
        let right = state.right(player);
        state.player_mut(player).coins = state.player(player).coins.saturating_sub(plan.coins);
        if plan.coins_left > 0 {
            state.player_mut(left).coins = state.player(left).coins.saturating_add(plan.coins_left);
        }
        if plan.coins_right > 0 {
            state.player_mut(right).coins =
                state.player(right).coins.saturating_add(plan.coins_right);
        }
    }
}

/// Babel expansion: attempt Great Project participation when `player` builds a
/// card of `color`. Auto-participates (simplified: no player choice) if the
/// Great Project for the current age matches `color`, tokens remain, the player
/// hasn't participated this turn, and the participation cost is affordable.
fn try_great_project_participate(
    state: &mut GameState,
    player: PlayerId,
    color: crate::types::CardColor,
) {
    if !state.config.expansions.babel {
        return;
    }
    let age_idx = state.age.index();
    let gp_id = match state.great_project_cards[age_idx] {
        Some(id) => id,
        None => return,
    };
    // Extract all needed data from the Great Project definition to avoid
    // holding an immutable borrow across the mutable state updates.
    let (gp_color, gp_cost, gp_reward) = {
        let gp = state.great_projects.get(gp_id);
        (gp.color, gp.participation_cost.clone(), gp.reward.clone())
    };
    if gp_color != color {
        return;
    }
    if state.player(player).great_project_participated {
        return;
    }
    if state.great_project_tokens_remaining[age_idx] == 0 {
        return;
    }
    // Simplified: auto-participate if the coin portion of the participation
    // cost is affordable. Resource costs are checked against fixed production.
    let p = state.player(player);
    if p.coins < gp_cost.coins {
        return;
    }
    // Check fixed production covers the resource cost (simplified — no
    // neighbor purchases for participation).
    for (i, &need) in gp_cost.resources.iter().enumerate() {
        if p.production.fixed[i] < need {
            return;
        }
    }
    // Participate: deduct coins, take a token.
    let coin_cost = gp_cost.coins;
    state.player_mut(player).coins -= coin_cost;
    state.player_mut(player).great_project_participated = true;
    state.player_mut(player).great_project_tokens += 1;
    state.great_project_tokens_remaining[age_idx] -= 1;

    // If this was the last token, the project succeeds: grant rewards to all
    // participants immediately.
    if state.great_project_tokens_remaining[age_idx] == 0 {
        for p in 0..state.num_players() {
            let pid = p as PlayerId;
            let tokens = state.player(pid).great_project_tokens;
            for _ in 0..tokens {
                for eff in &gp_reward {
                    apply_immediate(state, pid, eff);
                }
            }
        }
    }
}

/// Edifice expansion: attempt edifice participation when `player` builds a
/// wonder stage. Auto-participates (simplified: no player choice) if the
/// edifice for the current age has pawns remaining and the player hasn't
/// participated this turn. When the last pawn is taken the edifice is
/// constructed and rewards are granted to all participants immediately.
fn try_edifice_participate(state: &mut GameState, player: PlayerId) {
    if !state.config.expansions.edifice {
        return;
    }
    let age_idx = state.age.index();
    if state.player(player).edifice_participated {
        return;
    }
    if state.edifice_pawns_remaining[age_idx] == 0 {
        return;
    }
    // Auto-participate: take a pawn.
    state.player_mut(player).edifice_participated = true;
    state.player_mut(player).edifice_pawns += 1;
    state.edifice_pawns_remaining[age_idx] -= 1;

    // If all pawns taken, the edifice is constructed — grant rewards to all
    // participants immediately.
    if state.edifice_pawns_remaining[age_idx] == 0
        && let Some(edifice_id) = state.edifice_cards[age_idx]
    {
        let reward = state.edifice.get(edifice_id).reward.clone();
        for p in 0..state.num_players() {
            let pid = p as PlayerId;
            let pawns = state.player(pid).edifice_pawns;
            for _ in 0..pawns {
                for eff in &reward {
                    apply_immediate(state, pid, eff);
                }
            }
        }
    }
}

/// A compact mask over an action list, for ML consumption (Phase 10).
pub type ActionMask = Vec<bool>;

/// Build a mask of which entries in `actions` are legal for `player`.
pub fn action_mask(state: &GameState, player: PlayerId, actions: &[Action]) -> ActionMask {
    let legal = legal_actions(state, player);
    actions.iter().map(|a| legal.contains(a)).collect()
}

// ──────────────────────────────────────────────────────────────────────────
//  Leader recruitment (Phase 17 — Leaders expansion)
// ──────────────────────────────────────────────────────────────────────────

/// One of the three actions available during the Leader Recruitment phase.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum LeaderRecruitAction {
    /// Recruit the leader: pay its coin cost and place it face-up.
    Recruit { leader: LeaderId },
    /// Discard the leader to gain 3 coins.
    Discard { leader: LeaderId },
    /// Use the leader as a wonder-stage construction marker.
    BuildWonderWithLeader {
        leader: LeaderId,
        stage: StageIndex,
        payment: PaymentPlan,
    },
}

/// A player paired with their chosen leader-recruitment action.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct LeaderPlayerAction {
    pub player: PlayerId,
    pub action: LeaderRecruitAction,
}

/// One leader-recruitment action per player, resolved simultaneously.
pub type LeaderJointAction = Vec<LeaderPlayerAction>;

/// Generate every legal leader-recruitment action for `player`.
pub fn leader_legal_actions(state: &GameState, player: PlayerId) -> Vec<LeaderRecruitAction> {
    let p = state.player(player);
    let mut out = Vec::new();
    for &leader in &p.leader_hand {
        // Discard is always legal.
        out.push(LeaderRecruitAction::Discard { leader });

        // Recruit: legal if the player can afford the cost (or has free recruitment).
        let def = state.leader_def(leader);
        let cost = if p.free_leader_recruitment {
            0
        } else {
            def.cost
        };
        if p.coins >= cost {
            out.push(LeaderRecruitAction::Recruit { leader });
        }

        // Build wonder stage with leader as marker.
        let stage_idx = p.wonder_stages.next_stage_index();
        if (stage_idx as usize) < state.wonder_def(p.wonder).num_stages() {
            let stage = state
                .wonder_def(p.wonder)
                .stage(stage_idx as usize)
                .unwrap();
            for plan in payment_options(state, player, &stage.cost) {
                out.push(LeaderRecruitAction::BuildWonderWithLeader {
                    leader,
                    stage: stage_idx,
                    payment: plan,
                });
            }
        }
    }
    out
}
