//! Action model and the legal-action generator (spec sections 17, 19, 20).
//!
//! 7 Wonders is a simultaneous game: every player chooses one action per
//! drafting turn without seeing the others' choices. The engine therefore
//! exposes [`legal_actions`] per player and resolves a full [`JointAction`]
//! at once via [`resolve_actions`].

use crate::apply::{apply_deferred, apply_immediate};
use crate::error::GameError;
use crate::payment::{payment_options, FreeReason, PaymentPlan};
use crate::state::GameState;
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
pub fn legal_actions(state: &GameState, player: PlayerId) -> Vec<Action> {
    let mut out = Vec::new();
    let hand: Vec<CardId> = state.hands[player as usize].clone();
    let p = state.player(player);

    for card in hand {
        let def = state.card_def(card);

        // Discard is always legal.
        out.push(Action::Discard { card });

        // Build structure — forbidden if the player already built this card.
        let already_built = p.built_cards.contains(card);
        if !already_built {
            // Chain free-build: a built card links to this one.
            if is_chainable_from(state, player, def) {
                out.push(Action::BuildCard {
                    card,
                    payment: PaymentPlan::free(),
                });
            }
            // Wonder-credit free-build.
            if p.free_build_credits > 0 {
                out.push(Action::BuildCard {
                    card,
                    payment: PaymentPlan::credit(),
                });
            }
            // Paid builds: one action per feasible payment plan.
            for plan in payment_options(state, player, &def.cost) {
                out.push(Action::BuildCard {
                    card,
                    payment: plan,
                });
            }
        }

        // Build wonder stage — always allowed (burying a duplicate is legal),
        // provided the wonder is not complete.
        let stage_idx = p.wonder_stages.next_stage_index();
        if (stage_idx as usize) < state.wonder_def(p.wonder).num_stages() {
            let stage = state
                .wonder_def(p.wonder)
                .stage(stage_idx as usize)
                .unwrap();
            for plan in payment_options(state, player, &stage.cost) {
                out.push(Action::BuildWonder {
                    card,
                    stage: stage_idx,
                    payment: plan,
                });
            }
        }

        // Babel expansion: discard card to build a Babel tile.
        if state.config.expansions.babel {
            for &tile in &p.babel_tiles {
                out.push(Action::BuildBabelTile { card, tile });
            }
        }
    }

    out
}

/// Whether `player` may build `def` for free via chaining: either one of the
/// player's built cards lists `def.name` in its `chains_to`, or `def.chains_from`
/// contains a name the player has built.
fn is_chainable_from(
    state: &GameState,
    player: PlayerId,
    def: &crate::cards::CardDefinition,
) -> bool {
    let p = state.player(player);
    // Forward: this card's `chains_from` names a built card.
    for name in def.chains_from {
        if p.has_built_name(name) {
            return true;
        }
    }
    // Reverse: a built card's `chains_to` names this card.
    for built_id in p.built_cards.iter() {
        let built = state.card_def(built_id);
        for name in built.chains_to {
            if *name == def.name {
                return true;
            }
        }
    }
    false
}

/// Validate that `plan` is feasible for `player` to pay `cost` in `state`.
fn validate_payment(
    state: &GameState,
    player: PlayerId,
    cost: &crate::resources::Cost,
    plan: &PaymentPlan,
) -> bool {
    match plan.free {
        FreeReason::Chain | FreeReason::Credit => true, // cost waived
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
                if p.built_cards.contains(*card) {
                    return Err(GameError::AlreadyBuilt {
                        player: pa.player,
                        card: *card,
                    });
                }
                match payment.free {
                    FreeReason::Chain => {
                        if !is_chainable_from(state, pa.player, state.card_def(*card)) {
                            return Err(GameError::InvalidFreeBuild {
                                player: pa.player,
                                card: *card,
                            });
                        }
                    }
                    FreeReason::Credit => {
                        if state.player(pa.player).free_build_credits == 0 {
                            return Err(GameError::InvalidFreeBuild {
                                player: pa.player,
                                card: *card,
                            });
                        }
                    }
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
                    FreeReason::Chain => {
                        return Err(GameError::InvalidFreeBuild {
                            player: pa.player,
                            card: *card,
                        });
                    }
                    FreeReason::Credit => {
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
                let (name, effects, color) = {
                    let def = state.card_def(*card);
                    (def.name, def.effects.clone(), def.color)
                };
                let mut deferred = Vec::new();
                for eff in &effects {
                    if let Some(deferred_eff) = apply_immediate(state, pa.player, eff) {
                        deferred.push(deferred_eff);
                    }
                }
                {
                    let p = state.player_mut(pa.player);
                    p.built_cards.insert(*card);
                    p.built_names.push(name);
                }
                // Babel expansion: Great Project participation.
                try_great_project_participate(state, pa.player, color);
                // Armada expansion: advance the matching fleet when building a
                // Red/Yellow/Blue/Green card (simplified — no naval
                // construction cost payment for now).
                if state.config.expansions.armada {
                    let fleet_idx = match color {
                        crate::types::CardColor::Red => Some(0),
                        crate::types::CardColor::Yellow => Some(1),
                        crate::types::CardColor::Blue => Some(2),
                        crate::types::CardColor::Green => Some(3),
                        _ => None,
                    };
                    if let Some(idx) = fleet_idx {
                        let p = state.player_mut(pa.player);
                        if p.fleet_positions[idx] < 6 {
                            p.fleet_positions[idx] += 1;
                        }
                    }
                }
                if !deferred.is_empty() {
                    deferred_coins.push((pa.player, deferred));
                }
            }
            Action::BuildWonder { stage, payment, .. } => {
                apply_payment(state, pa.player, payment);
                let stage_effects = {
                    let w = state.wonder_def(state.player(pa.player).wonder);
                    w.stage(*stage as usize).unwrap().effects.clone()
                };
                let mut deferred = Vec::new();
                for eff in &stage_effects {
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

/// Subtract coins for a paid plan (chain/credit builds cost nothing).
fn apply_payment(state: &mut GameState, player: PlayerId, plan: &PaymentPlan) {
    if plan.free == FreeReason::Paid {
        let p = state.player_mut(player);
        p.coins = p.coins.saturating_sub(plan.coins);
    } else if plan.free == FreeReason::Credit {
        let p = state.player_mut(player);
        p.free_build_credits = p.free_build_credits.saturating_sub(1);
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
    if state.edifice_pawns_remaining[age_idx] == 0 {
        if let Some(edifice_id) = state.edifice_cards[age_idx] {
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
