//! Effect application.
//!
//! Effects are applied in two phases per drafting turn to respect simultaneous
//! resolution (spec section 19):
//!
//! 1. **Structural phase** — production, science, shields, discounts, flat VPs,
//!    pending `PointsPer` effects, Wonder powers and wildcards are applied
//!    immediately. `CoinsPer` effects are *deferred* (collected), because they
//!    count other players' cards and must see the full set of cards built this
//!    turn.
//! 2. **Coin phase** — deferred `CoinsPer` effects are resolved against the
//!    post-build table state, so a neighbour's card built this turn is counted.

use crate::effects::Effect;
use crate::resources::Discount;
use crate::state::{GameState, PlayerState};
use crate::types::{CardCategory, PlayerId, Target};

/// Apply an effect immediately (structural phase). `CoinsPer` effects are not
/// applied here; they are returned to the caller for the coin phase.
///
/// Returns `Some(effect)` iff `effect` is a deferred `CoinsPer`.
pub fn apply_immediate(state: &mut GameState, player: PlayerId, effect: &Effect) -> Option<Effect> {
    let p = state.player_mut(player);
    match effect {
        Effect::Coins(n) => {
            if *n >= 0 {
                p.coins = p.coins.saturating_add(*n as u16);
            } else {
                let d = (-(*n)) as u16;
                p.coins = p.coins.saturating_sub(d);
            }
            None
        }
        Effect::VictoryPoints(n) => {
            p.flat_vp += n;
            None
        }
        Effect::Produce(r) => {
            p.production.add_fixed(*r, 1);
            None
        }
        Effect::ProduceChoice(choice) => {
            p.production.add_choice(choice.clone());
            None
        }
        Effect::Military(n) => {
            p.military_strength += *n as i16;
            None
        }
        Effect::Science(sym) => {
            p.science.add_symbol(*sym);
            None
        }
        Effect::Discount {
            direction,
            category,
        } => {
            p.discounts.push(Discount {
                direction: *direction,
                category: *category,
            });
            None
        }
        Effect::PointsPer { .. } | Effect::VictoryPointsIfWonderComplete(_) => {
            p.pending_vp_effects.push(effect.clone());
            None
        }
        Effect::CoinsPer { .. } => Some(effect.clone()),
        Effect::WildcardScience => {
            p.science.add_wildcard();
            None
        }
        Effect::PlayLastCard => {
            p.can_play_last_card = true;
            None
        }
        Effect::BuildFromDiscard => {
            p.discard_build_pending = true;
            None
        }
        Effect::FreeFirstCardOfEachColor => {
            p.free_first_of_color = true;
            None
        }
        Effect::FreeFirstCardOfEachAge => {
            p.free_first_of_age = true;
            None
        }
        Effect::FreeLastCardOfEachAge => {
            p.free_last_of_age = true;
            None
        }

        // ---- Cities expansion effects (Phase 18) ----
        Effect::MonetaryLoss(_amount) => {
            // Deferred — resolved in the coin phase against all opponents.
            Some(effect.clone())
        }
        Effect::Diplomacy => {
            p.diplomacy_tokens = p.diplomacy_tokens.saturating_add(1);
            None
        }
        Effect::MaskScience => {
            p.mask_symbols = p.mask_symbols.saturating_add(1);
            None
        }
        Effect::CommercialRebate { direction } => {
            match direction {
                crate::types::Direction::Left => p.rebate_left = true,
                crate::types::Direction::Right => p.rebate_right = true,
            }
            None
        }
        Effect::ProduceMissing => {
            // This is a production choice that allows any resource the player
            // doesn't already produce. For simplicity we model it as a full
            // resource choice (the constraints are checked at payment time).
            p.production.add_choice(crate::resources::Choice::new(
                1,
                crate::resources::ResourceSet::ALL,
            ));
            None
        }
        Effect::FreeWonderStages => {
            p.free_wonder_stages = true;
            None
        }

        // ---- Armada expansion effects (Phase 19) ----
        Effect::NavalShields(n) => {
            p.naval_shields_bonus = p.naval_shields_bonus.saturating_add(*n as i16);
            None
        }
        Effect::AdvanceFleet { color } => {
            // Advance the specified fleet (or let player choose — for now advance red as default).
            let fleet = color.unwrap_or(crate::types::FleetColor::Red);
            if p.fleet_positions[fleet.index()] < 6 {
                p.fleet_positions[fleet.index()] += 1;
            }
            None
        }
        Effect::Boarding { direction } => {
            let n = state.num_players() as u8;
            let target = match direction {
                crate::types::ExtendedDirection::RightRight => {
                    ((player as i32 + 2) % n as i32) as PlayerId
                }
                crate::types::ExtendedDirection::LeftLeft => {
                    ((player as i32 - 2 + n as i32 * 2) % n as i32) as PlayerId
                }
            };
            state.player_mut(player).boarding_targets.push(target);
            None
        }
        Effect::DrawIsland { level } => {
            // Simplified: just record that an island was drawn.
            // Full island deck management is handled elsewhere.
            let _ = level;
            None
        }
        Effect::ScienceMostOwned => {
            // Grant the science symbol the player has most of.
            let counts = p.science.counts;
            let max_idx = counts
                .iter()
                .enumerate()
                .max_by_key(|&(_, c)| *c)
                .map(|(i, _)| i)
                .unwrap_or(0);
            p.science
                .add_symbol(crate::types::ScienceSymbol::ALL[max_idx]);
            None
        }
        Effect::PirateTax => {
            // Deferred — resolved in coin phase.
            Some(effect.clone())
        }
        Effect::PointsPerCommercialLevel { multiplier: _ } => {
            p.pending_vp_effects.push(effect.clone());
            None
        }
    }
}

/// Count the number of built cards matching `category` for `player`.
pub fn count_category(state: &GameState, player: PlayerId, category: CardCategory) -> i16 {
    if category == CardCategory::Wonder {
        return state.player(player).wonder_stages.built() as i16;
    }
    let p = state.player(player);
    let mut n = 0i16;
    for id in p.built_cards.iter() {
        let def = state.card_def(id);
        if category.matches_color(def.color) {
            n += 1;
        }
    }
    n
}

/// Resolve a target into a list of seat ids whose cards contribute to the
/// count for `viewer`.
pub fn target_seats(state: &GameState, viewer: PlayerId, target: Target) -> Vec<PlayerId> {
    match target {
        Target::Self_ => vec![viewer],
        Target::Left => vec![state.left(viewer)],
        Target::Right => vec![state.right(viewer)],
        Target::Neighbours => vec![state.left(viewer), state.right(viewer)],
        Target::SelfAndNeighbours => vec![viewer, state.left(viewer), state.right(viewer)],
    }
}

/// Apply a deferred `CoinsPer` effect: add `multiplier * count` coins.
pub fn apply_coins_per(state: &mut GameState, player: PlayerId, effect: &Effect) {
    if let Effect::CoinsPer {
        target,
        category,
        multiplier,
    } = effect
    {
        let seats = target_seats(state, player, *target);
        let mut total: i32 = 0;
        for seat in seats {
            total += count_category(state, seat, *category) as i32;
        }
        let grant = total * (*multiplier as i32);
        let p = state.player_mut(player);
        if grant >= 0 {
            p.coins = p.coins.saturating_add(grant as u16);
        } else {
            p.coins = p.coins.saturating_sub((-grant) as u16);
        }
    }
}

/// Apply a deferred Cities-era effect (`MonetaryLoss`): all opponents pay
/// coins to the bank or take debt tokens.  This is resolved in the coin phase.
pub fn apply_monetary_loss(state: &mut GameState, player: PlayerId, effect: &Effect) {
    if let Effect::MonetaryLoss(amount) = effect {
        let loss = *amount as u16;
        let n = state.num_players() as u8;
        for opp in 0..n {
            if opp == player {
                continue;
            }
            let p = state.player_mut(opp);
            let owed = loss;
            if p.coins >= owed {
                p.coins -= owed;
            } else {
                let remaining = owed - p.coins;
                p.coins = 0;
                // Convert remaining unpaid coins to -1 debt tokens.
                // If remaining >= 5, use a -5 token first.
                let mut remaining = remaining;
                while remaining >= 5 {
                    p.debt_tokens_5 = p.debt_tokens_5.saturating_add(1);
                    remaining -= 5;
                }
                if remaining > 0 {
                    p.debt_tokens_1 = p.debt_tokens_1.saturating_add(remaining as u8);
                }
            }
        }
    }
}

/// Apply any deferred effect (dispatch to `apply_coins_per` or
/// `apply_monetary_loss` as appropriate).
pub fn apply_deferred(state: &mut GameState, player: PlayerId, effect: &Effect) {
    match effect {
        Effect::CoinsPer { .. } => apply_coins_per(state, player, effect),
        Effect::MonetaryLoss(_) => apply_monetary_loss(state, player, effect),
        Effect::PirateTax => apply_pirate_tax(state, player, effect),
        _ => {}
    }
}

/// Apply a deferred Armada `PirateTax` effect: all other players lose 1 coin
/// per their own commercial (yellow) fleet level, taking debt tokens for any
/// unpaid portion. Resolved in the coin phase.
fn apply_pirate_tax(state: &mut GameState, player: PlayerId, _effect: &Effect) {
    let n = state.num_players() as u8;
    for opp in 0..n {
        if opp == player {
            continue;
        }
        let opp_commercial =
            state.player(opp).fleet_positions[crate::types::FleetColor::Yellow.index()];
        let loss = opp_commercial as u16;
        let p = state.player_mut(opp);
        if p.coins >= loss {
            p.coins -= loss;
        } else {
            let remaining = loss - p.coins;
            p.coins = 0;
            // Convert to debt tokens
            let mut remaining = remaining;
            while remaining >= 5 {
                p.debt_tokens_5 = p.debt_tokens_5.saturating_add(1);
                remaining -= 5;
            }
            if remaining > 0 {
                p.debt_tokens_1 = p.debt_tokens_1.saturating_add(remaining as u8);
            }
        }
    }
}

/// Compute the victory points contributed by a conditional end-game effect
/// (`PointsPer` or `VictoryPointsIfWonderComplete`).
pub fn points_per_value(state: &GameState, player: PlayerId, effect: &Effect) -> i16 {
    match effect {
        Effect::PointsPer {
            target,
            category,
            multiplier,
        } => {
            let seats = target_seats(state, player, *target);
            let mut total: i32 = 0;
            for seat in seats {
                total += count_category(state, seat, *category) as i32;
            }
            (total * (*multiplier as i32)) as i16
        }
        Effect::VictoryPointsIfWonderComplete(n)
            if state.player(player).wonder_stages.is_complete() =>
        {
            *n
        }
        _ => 0,
    }
}

// ──────────────────────────────────────────────────────────────────────────
//  Leader effect application (Phase 17 — Leaders expansion)
// ──────────────────────────────────────────────────────────────────────────

use crate::leaders::LeaderEffect;
use crate::types::LeaderId;

/// Apply a leader's effect when the leader is recruited. Immediate effects
/// (coins, science, flags) are applied here; end-game VP effects are
/// deferred to [`crate::scoring::score_breakdown`] which iterates
/// `recruited_leaders`.
pub fn apply_leader_effect(
    state: &mut GameState,
    player: PlayerId,
    effect: &LeaderEffect,
    _leader: LeaderId,
) {
    // Standard effects reuse the regular Effect pipeline (needs &mut state).
    if let LeaderEffect::Standard(effects) = effect {
        for eff in effects {
            apply_immediate(state, player, eff);
        }
        return;
    }

    let p = state.player_mut(player);
    match effect {
        LeaderEffect::Science(sym) => {
            p.science.add_symbol(*sym);
        }
        LeaderEffect::FlatVp(n) => {
            p.flat_vp += n;
        }
        // Flag-based effects — set the corresponding player flag.
        LeaderEffect::FreeLeaderRecruitment => {
            p.free_leader_recruitment = true;
        }
        LeaderEffect::FreeGuilds => {
            p.free_guilds = true;
        }
        LeaderEffect::FreeBuildFromDiscard => {
            p.free_build_from_discard = true;
        }
        LeaderEffect::DefeatTokensToNeighbor => {
            p.defeat_tokens_to_neighbor = true;
        }
        LeaderEffect::CoinPerPurchase => {
            p.coin_per_purchase = true;
        }
        LeaderEffect::CoinsPerYellowBuilt(n) => {
            p.coins_per_yellow = *n;
        }
        LeaderEffect::CoinsPerVictoryToken(n) => {
            p.coins_per_victory_token = *n;
        }
        LeaderEffect::CoinsPerChainBuild(n) => {
            p.coins_per_chain_build = *n;
        }
        LeaderEffect::DiscountResource { category } => {
            p.resource_discount_category = Some(*category);
        }
        LeaderEffect::DiscountWonderResource => {
            p.wonder_resource_discount = true;
        }
        LeaderEffect::CheapPurchaseOncePerTurn => {
            // Bilkis: the ability is implicit in having the leader recruited.
            // `cheap_purchase_used` is reset each turn by the game loop.
        }
        // End-game VP effects — not applied here; scored at game end.
        LeaderEffect::VpPerWonderStage(_)
        | LeaderEffect::VpBonusPerVictoryToken(_)
        | LeaderEffect::VpBonusPerScienceSet(_)
        | LeaderEffect::VpPerCardSet { .. }
        | LeaderEffect::VpPerCard { .. }
        | LeaderEffect::VpPerThreeCoins(_) => {
            // Deferred to scoring.
        }
        // Standard was already handled by the early return above.
        LeaderEffect::Standard(_) => {}
    }
}

// Silence unused warning in stubs for not-yet-used expansion hooks.
#[allow(dead_code)]
fn _unused(_p: &PlayerState) {}
