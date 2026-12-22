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
use crate::state::{Decision, DiscardBuild, GameState, PlayerState};
use crate::types::{CardCategory, CardColor, ExtendedDirection, PlayerId, Target};

/// Apply an effect immediately (structural phase). `CoinsPer` effects are not
/// applied here; they are returned to the caller for the coin phase.
///
/// Returns `Some(effect)` iff `effect` is a deferred `CoinsPer`.
pub fn apply_immediate(state: &mut GameState, player: PlayerId, effect: &Effect) -> Option<Effect> {
    let p = state.player_mut(player);
    match effect {
        Effect::Coins(n) => {
            if *n >= 0 {
                p.gain_from_bank(*n as u16);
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
            // Both boards print the same effect; the FAQ orders them by board.
            let power = match state.wonder_def(state.player(player).wonder).name {
                "Carthage" => DiscardBuild::Carthage,
                _ => DiscardBuild::Halikarnassos,
            };
            state.player_mut(player).owe_discard_build(power);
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
        // Coins moving to or from other players wait for the end of the turn.
        Effect::MonetaryLoss(_)
        | Effect::MonetaryLossPerVictoryToken(_)
        | Effect::MonetaryLossPerWonderStage(_)
        | Effect::CoinsToNeighbours(_)
        | Effect::CoinsToOthers(_) => Some(effect.clone()),
        Effect::Raid(age) => {
            // A raid token is not a won conflict, so Nero pays nothing.
            p.victory_tokens[age.index()] += 1;
            for neighbour in [state.left(player), state.right(player)] {
                take_debt(state.player_mut(neighbour), 1);
            }
            None
        }
        Effect::PointsPerVictoryToken { .. } => {
            p.pending_vp_effects.push(effect.clone());
            None
        }
        Effect::CoinsPerVictoryToken(n) => {
            let coins = *n as u16 * p.victory_token_count() as u16;
            p.gain_from_bank(coins);
            None
        }
        Effect::RedeemDefeatTokens(n) => {
            let coins = *n as u16 * p.defeat_tokens as u16;
            p.gain_from_bank(coins);
            p.defeat_tokens = 0;
            None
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
        Effect::StartingResourceRebate => {
            p.starting_resource_rebate = true;
            None
        }
        // Both read the player's current Brown, Grey and starting resources,
        // so payment derives them per turn (`payment::own_production`).
        Effect::ProduceExtraOwned => {
            p.produce_extra_owned = true;
            None
        }
        Effect::ProduceMissing => {
            p.produce_missing = true;
            None
        }
        Effect::FreeWonderStages => {
            p.free_wonder_stages = true;
            None
        }
        Effect::BuildFromDiscardLast => {
            p.owe_discard_build(DiscardBuild::ForgingAgency);
            None
        }

        // ---- Armada expansion effects (Phase 19) ----
        Effect::NavalShields(n) => {
            p.armada.naval_shields += i16::from(*n);
            None
        }
        Effect::AdvanceFleet(fleet) => {
            // A fleet at the top has nowhere to go (Topaz islands).
            if p.armada.fleet(*fleet) < crate::armada::FLEET_TOP {
                crate::armada::advance_fleet(state, player, *fleet);
            }
            None
        }
        Effect::AdvanceFleets(n) => {
            p.decisions.push(Decision::Fleets(*n));
            None
        }
        Effect::Boarding { direction } => {
            let target = crate::armada::far_seat(state, player, *direction);
            state.player_mut(player).armada.boardings.push(target);
            None
        }
        Effect::DrawIsland { level } => {
            crate::armada::draw_island(state, player, *level);
            None
        }
        Effect::ScienceMostOwned => {
            p.armada.science_most_owned += 1;
            None
        }
        Effect::Pirate => Some(effect.clone()),
        Effect::FarTrade {
            direction,
            purchases,
        } => {
            p.armada.far_trade[far_index(*direction)] += purchases;
            None
        }
        Effect::PointsPerCommercialLevel { .. }
        | Effect::PointsPerIsland(_)
        | Effect::PointsPerChosenColor
        | Effect::PointsPerBrownGreySet(_)
        | Effect::PointsPerDistinctColor(_)
        | Effect::CopyGuild => {
            p.pending_vp_effects.push(effect.clone());
            None
        }
        Effect::PirateImmunity => {
            p.armada.pirate_immune = true;
            None
        }
        Effect::NavalOptOut => {
            p.armada.naval_opt_out = true;
            None
        }
        Effect::NavalConstructionDiscount => {
            p.armada.naval_discount = true;
            None
        }
        Effect::CoinPerFleetAdvance => {
            p.armada.coin_per_advance = true;
            None
        }
        Effect::WonderAdvancesAnyFleet => {
            p.armada.wonder_any_fleet = true;
            None
        }

        // ---- Edifice expansion effects ----
        Effect::OneOf(options) => {
            p.decisions.push(Decision::OneOf(options));
            None
        }
        Effect::VictoryToken(age) => {
            // Taken from the reserve, not won: Nero pays nothing.
            p.victory_tokens[age.index()] += 1;
            None
        }
        Effect::DiscardDefeatTokens => {
            p.defeat_tokens = 0;
            None
        }
        Effect::EdificePawn(Some(age)) => {
            crate::edifice::gain_pawn(state, player, *age);
            None
        }
        Effect::EdificePawn(None) => {
            p.decisions.push(Decision::PawnAge);
            None
        }
        // Board powers are applied once at setup by `apply_board_power`.
        Effect::FreeLeaders | Effect::LeaderDiscount { .. } | Effect::StagesAnyOrder => None,
        Effect::DrawLeaders(n) => {
            draw_leaders(state, player, *n);
            None
        }
        Effect::RecruitLeader => {
            p.leader_recruits_pending += 1;
            None
        }
        Effect::EntombLeader => {
            p.entombs_pending += 1;
            None
        }
    }
}

/// Apply a Wonder board's power, printed on the board rather than on a
/// stage, at setup.
pub fn apply_board_power(state: &mut GameState, player: PlayerId, effect: &Effect) {
    match effect {
        Effect::FreeLeaders => state.player_mut(player).free_leader_recruitment = true,
        Effect::StagesAnyOrder => state.player_mut(player).wonder_stages.any_order = true,
        Effect::LeaderDiscount { own, neighbours } => {
            state.player_mut(player).leader_discount += *own as u16;
            let (left, right) = (state.left(player), state.right(player));
            state.player_mut(left).leader_discount += *neighbours as u16;
            state.player_mut(right).leader_discount += *neighbours as u16;
        }
        other => panic!("{other:?} is not a board power"),
    }
}

/// Move up to `n` random leaders from the box into `player`'s leader hand.
fn draw_leaders(state: &mut GameState, player: PlayerId, n: u8) {
    for _ in 0..n {
        if state.leader_box.is_empty() {
            break;
        }
        let index = state.rng.range(state.leader_box.len());
        let leader = state.leader_box.swap_remove(index);
        let player = state.player_mut(player);
        player.leaders_seen |= 1 << leader.0;
        player.leader_hand.push(leader);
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
            p.gain_from_bank(grant as u16);
        } else {
            p.coins = p.coins.saturating_sub((-grant) as u16);
        }
    }
}

/// Resolve the effects deferred to the coin phase, as `(owner, effects)`
/// pairs: coin gains now, coin losses queued for the very end of the turn,
/// since "losing Coins always happens after gaining Coins" (Cities
/// rulebook), after discard builds (Armada rulebook, turn order).
pub fn resolve_deferred(state: &mut GameState, deferred: &[(PlayerId, Vec<Effect>)]) {
    for (player, effects) in deferred {
        for effect in effects {
            if effect.is_coin_loss() {
                state.pending_losses.push((*player, effect.clone()));
            } else {
                apply_deferred(state, *player, effect);
            }
        }
    }
}

/// End of the turn: apply the queued coin losses, then collect the tax.
pub fn settle_losses(state: &mut GameState) {
    let losses = std::mem::take(&mut state.pending_losses);
    for (player, effect) in &losses {
        apply_deferred(state, *player, effect);
    }
    crate::armada::collect_tax(state);
}

fn far_index(direction: ExtendedDirection) -> usize {
    match direction {
        ExtendedDirection::RightRight => 0,
        ExtendedDirection::LeftLeft => 1,
    }
}

/// Apply one deferred effect owned by `player`.
fn apply_deferred(state: &mut GameState, player: PlayerId, effect: &Effect) {
    let n = state.num_players() as PlayerId;
    let others = (0..n).filter(move |&seat| seat != player);
    match effect {
        Effect::CoinsPer { .. } => apply_coins_per(state, player, effect),
        Effect::CoinsToNeighbours(coins) => {
            for seat in [state.left(player), state.right(player)] {
                let p = state.player_mut(seat);
                p.gain_from_bank(*coins as u16);
            }
        }
        Effect::CoinsToOthers(coins) => {
            for seat in others {
                let p = state.player_mut(seat);
                p.gain_from_bank(*coins as u16);
            }
        }
        Effect::MonetaryLoss(amount) => {
            for seat in others {
                lose_coins(state, seat, *amount as u16);
            }
        }
        Effect::MonetaryLossPerVictoryToken(per) => {
            for seat in others {
                let tokens = state.player(seat).victory_token_count() as u16;
                lose_coins(state, seat, *per as u16 * tokens);
            }
        }
        Effect::MonetaryLossPerWonderStage(per) => {
            for seat in others {
                let stages = state.player(seat).wonder_stages.built() as u16;
                lose_coins(state, seat, *per as u16 * stages);
            }
        }
        Effect::Pirate => crate::armada::pirate(state, player),
        other => panic!("{other:?} is not a deferred effect"),
    }
}

/// `player` loses `amount` coins. With Cities, each coin they cannot pay
/// becomes a Debt worth -1; without it, the rest is simply not lost.
///
/// The Cities rulebook lets a player take Debt even when they could pay; the
/// engine always pays as much as possible, which never scores worse at game
/// end.
pub fn lose_coins(state: &mut GameState, player: PlayerId, amount: u16) {
    let cities = state.config.expansions.cities;
    let p = state.player_mut(player);
    let paid = amount.min(p.coins);
    p.coins -= paid;
    if cities {
        take_debt(p, amount - paid);
    }
}

/// Add `debt` points of Debt, using -5 tokens where possible.
pub fn take_debt(p: &mut PlayerState, debt: u16) {
    let fives = (debt / 5) as u8;
    let ones = (debt % 5) as u8;
    p.debt_tokens_5 = p.debt_tokens_5.saturating_add(fives);
    p.debt_tokens_1 = p.debt_tokens_1.saturating_add(ones);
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
        Effect::PointsPerVictoryToken {
            target,
            age,
            points,
        } => {
            let tokens: i16 = target_seats(state, player, *target)
                .into_iter()
                .map(|seat| {
                    let held = state.player(seat).victory_tokens;
                    match age {
                        Some(age) => held[age.index()] as i16,
                        None => held.iter().map(|&n| n as i16).sum(),
                    }
                })
                .sum();
            tokens * *points as i16
        }
        Effect::PointsPerCommercialLevel { multiplier } => {
            let level = state.player(player).armada.commercial_level();
            i16::from(level) * i16::from(*multiplier)
        }
        Effect::PointsPerIsland(n) => {
            state.player(player).armada.islands.len() as i16 * i16::from(*n)
        }
        Effect::PointsPerChosenColor => CardColor::ALL
            .iter()
            .map(|&color| count_color(state, player, color))
            .max()
            .unwrap_or(0),
        Effect::PointsPerBrownGreySet(n) => {
            let brown = count_color(state, player, CardColor::Brown);
            let grey = count_color(state, player, CardColor::Grey);
            brown.min(grey) * i16::from(*n)
        }
        Effect::PointsPerDistinctColor(n) => {
            let colors = CardColor::ALL
                .iter()
                .filter(|&&color| count_color(state, player, color) > 0)
                .count();
            colors as i16 * i16::from(*n)
        }
        Effect::CopyGuild => copied_guild_points(state, player),
        _ => 0,
    }
}

fn count_color(state: &GameState, player: PlayerId, color: CardColor) -> i16 {
    let p = state.player(player);
    p.built_cards
        .iter()
        .filter(|&id| state.card_def(id).color == color)
        .count() as i16
}

/// Agora: the points of the player's best Purple card, scored once more.
/// A Scientists Guild counts the science its wildcard would add again.
fn copied_guild_points(state: &GameState, player: PlayerId) -> i16 {
    let p = state.player(player);
    let guild_points = |id| {
        state
            .card_def(id)
            .effects
            .iter()
            .map(|effect| match effect {
                Effect::WildcardScience => {
                    let mut science = p.science.clone();
                    science.add_wildcard();
                    crate::science::science_score(&science)
                        - crate::science::science_score(&p.science)
                }
                Effect::CopyGuild => panic!("a guild copies a guild"),
                other => points_per_value(state, player, other),
            })
            .sum::<i16>()
    };
    p.built_cards
        .iter()
        .filter(|&id| state.card_def(id).color == CardColor::Purple)
        .map(guild_points)
        .max()
        .unwrap_or(0)
}

/// Undo a built card's lasting effects when an Edifice penalty returns it
/// to the discard pile. One-shot effects (coins, tokens, fleet advances,
/// islands) stay. The card leaves the city.
pub fn remove_card(state: &mut GameState, player: PlayerId, card: crate::types::CardId) {
    let cards = std::sync::Arc::clone(&state.cards);
    let def = cards.get(card);
    let trade = matches!(def.color, CardColor::Brown | CardColor::Grey);
    let p = state.player_mut(player);
    assert!(p.built_cards.contains(card), "removing an unbuilt card");
    for effect in &def.effects {
        remove_card_effect(p, effect, trade);
    }
    p.built_cards.remove(card);
    let name = p.built_names.iter().position(|&n| n == def.name);
    p.built_names
        .remove(name.expect("built cards keep their names"));
    state.discarded.push(card);
}

fn remove_card_effect(p: &mut PlayerState, effect: &Effect, trade: bool) {
    match effect {
        Effect::Produce(r) => {
            p.production.remove_fixed(*r, 1);
            if trade {
                p.trade_production.remove_fixed(*r, 1);
            }
        }
        Effect::ProduceChoice(choice) => {
            p.production.remove_choice(choice);
            if trade {
                p.trade_production.remove_choice(choice);
            }
        }
        Effect::Military(n) => p.military_strength -= i16::from(*n),
        Effect::NavalShields(n) => p.armada.naval_shields -= i16::from(*n),
        Effect::Science(symbol) => p.science.counts[symbol.index()] -= 1,
        Effect::WildcardScience => p.science.wildcards -= 1,
        Effect::MaskScience => p.mask_symbols -= 1,
        Effect::ScienceMostOwned => p.armada.science_most_owned -= 1,
        Effect::VictoryPoints(n) => p.flat_vp -= n,
        Effect::Discount {
            direction,
            category,
        } => {
            let discount = Discount {
                direction: *direction,
                category: *category,
            };
            let pos = p.discounts.iter().position(|d| *d == discount);
            p.discounts
                .remove(pos.expect("built cards keep their discount"));
        }
        Effect::FarTrade {
            direction,
            purchases,
        } => p.armada.far_trade[far_index(*direction)] -= purchases,
        // Each of these flags comes from one card only.
        Effect::CommercialRebate { direction } => match direction {
            crate::types::Direction::Left => p.rebate_left = false,
            crate::types::Direction::Right => p.rebate_right = false,
        },
        Effect::StartingResourceRebate => p.starting_resource_rebate = false,
        Effect::ProduceExtraOwned => p.produce_extra_owned = false,
        Effect::ProduceMissing => p.produce_missing = false,
        Effect::FreeWonderStages => p.free_wonder_stages = false,
        Effect::PointsPer { .. }
        | Effect::VictoryPointsIfWonderComplete(_)
        | Effect::PointsPerVictoryToken { .. }
        | Effect::PointsPerCommercialLevel { .. } => {
            let pos = p.pending_vp_effects.iter().position(|e| e == effect);
            p.pending_vp_effects
                .remove(pos.expect("built cards keep their scoring"));
        }
        Effect::Coins(_)
        | Effect::CoinsPer { .. }
        | Effect::MonetaryLoss(_)
        | Effect::MonetaryLossPerVictoryToken(_)
        | Effect::MonetaryLossPerWonderStage(_)
        | Effect::CoinsToNeighbours(_)
        | Effect::CoinsToOthers(_)
        | Effect::Raid(_)
        | Effect::CoinsPerVictoryToken(_)
        | Effect::RedeemDefeatTokens(_)
        | Effect::Diplomacy
        | Effect::BuildFromDiscardLast
        | Effect::Boarding { .. }
        | Effect::DrawIsland { .. }
        | Effect::Pirate
        | Effect::AdvanceFleets(_) => {}
        other => panic!("cannot return a card with {other:?}"),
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
            let deferred = apply_immediate(state, player, eff);
            assert!(deferred.is_none(), "leader {eff:?} needs the coin phase");
        }
        return;
    }
    if let LeaderEffect::CoinsAndLossPerAge(coins) = effect {
        let p = state.player_mut(player);
        p.gain_from_bank(*coins);
        let age = crate::actions::leader_age(state).index() as u16 + 1;
        let n = state.num_players() as PlayerId;
        for seat in (0..n).filter(|&seat| seat != player) {
            lose_coins(state, seat, age);
        }
        return;
    }

    if let LeaderEffect::VictoryTokenNow = effect {
        let age = crate::actions::leader_age(state);
        crate::military::gain_victory_token(state, player, age);
        return;
    }
    if let LeaderEffect::ClearDefeats = effect {
        state.player_mut(player).defeat_tokens = 0;
        let n = state.num_players() as PlayerId;
        for seat in (0..n).filter(|&seat| seat != player) {
            // The rules let each player choose; the least valuable token is
            // what they give up unless a pair matters to Gorgo.
            let tokens = &mut state.player_mut(seat).victory_tokens;
            if let Some(held) = tokens.iter_mut().find(|held| **held > 0) {
                *held -= 1;
            }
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
        LeaderEffect::FreePurpleCards => {
            p.free_purple_cards = true;
        }
        // Solomon builds right after recruitment; `advance_leader_recruitment`
        // opens the discard-build step.
        LeaderEffect::FreeBuildFromDiscard => {
            p.owe_discard_build(DiscardBuild::Solomon);
        }
        LeaderEffect::BankPurchase => {
            p.bank_purchase = true;
        }
        LeaderEffect::CoinsPerYellowBuilt(n) => {
            p.coins_per_yellow += *n;
        }
        LeaderEffect::CoinsPerVictoryToken(n) => {
            p.coins_per_victory_token += *n;
        }
        LeaderEffect::CoinsPerChainBuild(n) => {
            p.coins_per_chain_build += *n;
        }
        LeaderEffect::FewerResources(category) => {
            p.fewer_resources.push(*category);
        }
        LeaderEffect::CoinsPerBlackBuilt(n) => {
            p.coins_per_black += *n;
        }
        LeaderEffect::FreeBlackCardPerAge => {
            p.free_black_per_age = true;
        }
        LeaderEffect::WonderStageCoins => {
            p.wonder_stage_coins = true;
        }
        LeaderEffect::BankBonus(n) => p.bank_bonus += *n,
        LeaderEffect::TradeRefund => p.trade_refund = true,
        LeaderEffect::DeflectDefeats => p.deflects_defeats = true,
        // End-game VP effects — not applied here; scored at game end.
        LeaderEffect::ScienceSwap
        | LeaderEffect::ScienceMostOwned
        | LeaderEffect::VpWithoutDefeats(_)
        | LeaderEffect::VpIfOnlyLeader(_)
        | LeaderEffect::VpPerTokenPair
        | LeaderEffect::VpIfRichest(_)
        | LeaderEffect::VpIfMostCards { .. }
        | LeaderEffect::VpPerWonderStage(_)
        | LeaderEffect::VpBonusPerVictoryToken(_)
        | LeaderEffect::VpBonusPerScienceSet(_)
        | LeaderEffect::VpPerCardSet { .. }
        | LeaderEffect::VpPerCard { .. }
        | LeaderEffect::VpPerThreeCoins(_) => {
            // Deferred to scoring.
        }
        // Handled by the early returns above.
        LeaderEffect::Standard(_)
        | LeaderEffect::CoinsAndLossPerAge(_)
        | LeaderEffect::VictoryTokenNow
        | LeaderEffect::ClearDefeats => {}
    }
}

/// End a leader's ongoing effect when it is entombed at Abu Simbel. One-shot
/// effects (coins, tokens, a Solomon build) stay; lasting ones are undone.
/// End-game effects stop because scoring reads only `recruited_leaders`.
pub fn remove_leader_effect(state: &mut GameState, player: PlayerId, effect: &LeaderEffect) {
    let p = state.player_mut(player);
    match effect {
        LeaderEffect::Standard(effects) => {
            for eff in effects {
                match eff {
                    Effect::Military(n) => p.military_strength -= *n as i16,
                    Effect::VictoryPoints(n) => p.flat_vp -= n,
                    Effect::Coins(_) | Effect::Diplomacy => {}
                    other => panic!("cannot entomb a leader with {other:?}"),
                }
            }
        }
        LeaderEffect::Science(sym) => p.science.counts[sym.index()] -= 1,
        LeaderEffect::FlatVp(n) => p.flat_vp -= n,
        // Abu Simbel and Roma are different boards, so Maecenas is the only
        // source of free recruitment an Abu Simbel player can lose.
        LeaderEffect::FreeLeaderRecruitment => p.free_leader_recruitment = false,
        LeaderEffect::FreePurpleCards => p.free_purple_cards = false,
        LeaderEffect::BankPurchase => p.bank_purchase = false,
        LeaderEffect::CoinsPerYellowBuilt(n) => p.coins_per_yellow -= n,
        LeaderEffect::CoinsPerVictoryToken(n) => p.coins_per_victory_token -= n,
        LeaderEffect::CoinsPerChainBuild(n) => p.coins_per_chain_build -= n,
        LeaderEffect::CoinsPerBlackBuilt(n) => p.coins_per_black -= n,
        LeaderEffect::FewerResources(category) => {
            let pos = p.fewer_resources.iter().position(|c| c == category);
            p.fewer_resources
                .remove(pos.expect("recruited leaders keep their discount"));
        }
        LeaderEffect::FreeBlackCardPerAge => p.free_black_per_age = false,
        LeaderEffect::WonderStageCoins => p.wonder_stage_coins = false,
        LeaderEffect::BankBonus(n) => p.bank_bonus -= n,
        LeaderEffect::TradeRefund => p.trade_refund = false,
        LeaderEffect::DeflectDefeats => p.deflects_defeats = false,
        LeaderEffect::FreeBuildFromDiscard
        | LeaderEffect::CoinsAndLossPerAge(_)
        | LeaderEffect::VictoryTokenNow
        | LeaderEffect::ClearDefeats => {}
        LeaderEffect::ScienceSwap
        | LeaderEffect::ScienceMostOwned
        | LeaderEffect::VpWithoutDefeats(_)
        | LeaderEffect::VpIfOnlyLeader(_)
        | LeaderEffect::VpPerTokenPair
        | LeaderEffect::VpIfRichest(_)
        | LeaderEffect::VpIfMostCards { .. }
        | LeaderEffect::VpPerWonderStage(_)
        | LeaderEffect::VpBonusPerVictoryToken(_)
        | LeaderEffect::VpBonusPerScienceSet(_)
        | LeaderEffect::VpPerCardSet { .. }
        | LeaderEffect::VpPerCard { .. }
        | LeaderEffect::VpPerThreeCoins(_) => {}
    }
}
