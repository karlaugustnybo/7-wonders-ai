//! Cities rules that touch trading, coins, military and science, checked on
//! real content. Card powers are switched on through the player flags their
//! effects set, so each test reaches the rule directly.

use std::sync::Arc;

use content::BaseContent;
use engine::actions::{Action, PlayerAction, legal_actions};
use engine::apply::{apply_immediate, lose_coins};
use engine::effects::Effect;
use engine::military::resolve_conflict;
use engine::payment::{PaymentPlan, payment_options};
use engine::resources::{Cost, Discount};
use engine::rules::{advance, setup};
use engine::scoring::score_breakdown;
use engine::state::{DiscardBuild, GameConfig, GamePhase, GameState};
use engine::types::{
    Age, CardId, Direction, PlayerId, Resource, ResourceCategory, ScienceSymbol, Seed, Target,
};
use engine::wonders::WonderSide;

/// Olympia (Clay), Gizah (Stone) and Rhodos (Ore), Day sides.
fn game() -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(3);
    config.expansions.cities = true;
    let ids = ["Olympia", "Gizah", "Rhodos"]
        .iter()
        .map(|name| content.wonders.find(name, WonderSide::Day).unwrap())
        .collect();
    config.forced_wonders = Some(ids);
    setup(config, content.cards, Arc::clone(&content.wonders), Seed(5)).expect("setup")
}

fn card(state: &GameState, name: &str) -> CardId {
    let def = state.cards.all().iter().find(|d| d.name == name);
    def.unwrap_or_else(|| panic!("no card {name}")).id
}

fn start_resource(state: &GameState, player: PlayerId) -> Resource {
    let wonder = state.player(player).wonder;
    state.wonder_def(wonder).base_resource.unwrap()
}

/// The single plan buying one `resource` from `direction`.
fn buy_one(state: &GameState, resource: Resource, direction: Direction) -> PaymentPlan {
    let plans = payment_options(state, 0, &Cost::one(resource));
    let bought = |plan: &PaymentPlan| match direction {
        Direction::Left => plan.left[resource.index()],
        Direction::Right => plan.right[resource.index()],
    };
    let mut plans = plans.into_iter().filter(|plan| bought(plan) == 1);
    let plan = plans.next().expect("a plan buys from that side");
    assert!(plans.next().is_none());
    plan
}

/// Seat `player` plays `name` from its hand; the others discard.
fn play(state: &mut GameState, plays: &[(PlayerId, &str)]) {
    for &(player, name) in plays {
        let id = card(state, name);
        state.hands[player as usize][0] = id;
    }
    let mut joint = Vec::new();
    for player in 0..3 {
        let legal = legal_actions(state, player);
        let wanted = plays.iter().find(|&&(p, _)| p == player);
        let action = match wanted {
            Some(&(_, name)) => {
                let id = card(state, name);
                let build =
                    |a: &&Action| matches!(a, Action::BuildCard { card, .. } if *card == id);
                legal.iter().find(build).expect("build is legal").clone()
            }
            None => legal
                .iter()
                .find(|a| matches!(a, Action::Discard { .. }))
                .unwrap()
                .clone(),
        };
        joint.push(PlayerAction { player, action });
    }
    advance(state, &joint).expect("advance");
}

#[test]
fn neighbours_sell_only_brown_grey_and_starting_resources() {
    let mut state = game();
    state.player_mut(0).coins = 10;
    // Glass from a Yellow card or Wonder stage is not for sale.
    let right = state.right(0);
    state
        .player_mut(right)
        .production
        .add_fixed(Resource::Glass, 1);
    assert!(payment_options(&state, 0, &Cost::one(Resource::Glass)).is_empty());

    // From a Grey card it is.
    play(&mut state, &[(right, "Glassworks")]);
    let plan = buy_one(&state, Resource::Glass, Direction::Right);
    assert_eq!(plan.coins, 2);
}

#[test]
fn clandestine_wharf_takes_one_coin_off_one_purchase() {
    let mut state = game();
    let left = start_resource(&state, state.left(0));
    state.player_mut(0).rebate_left = true;
    let plan = buy_one(&state, left, Direction::Left);
    assert_eq!((plan.coins, plan.coins_left), (1, 1));
    // Once per turn: two resources from the left still save one coin.
    let mut two = Cost::one(left);
    two.add_resource(Resource::Glass);
    state
        .player_mut(state.left(0))
        .trade_production
        .add_fixed(Resource::Glass, 1);
    let plans = payment_options(&state, 0, &two);
    assert_eq!(plans.iter().map(|p| p.coins).min(), Some(3));
    // It stacks with a trading post: the first resource is free.
    let discount = Discount {
        direction: Direction::Left,
        category: ResourceCategory::Raw,
    };
    state.player_mut(0).discounts.push(discount);
    assert_eq!(buy_one(&state, left, Direction::Left).coins, 0);
    // The other side pays full price.
    let right = start_resource(&state, state.right(0));
    assert_eq!(buy_one(&state, right, Direction::Right).coins, 2);
}

#[test]
fn smugglers_cache_discounts_only_the_starting_resource() {
    let mut state = game();
    state.player_mut(0).starting_resource_rebate = true;
    let left_seat = state.left(0);
    let left = start_resource(&state, left_seat);
    assert_eq!(buy_one(&state, left, Direction::Left).coins, 1);
    // A second unit of it comes from a card at full price.
    state
        .player_mut(left_seat)
        .trade_production
        .add_fixed(left, 1);
    let mut two = Cost::one(left);
    two.add_resource(left);
    let plans = payment_options(&state, 0, &two);
    let both_left = plans.iter().find(|p| p.left[left.index()] == 2).unwrap();
    assert_eq!(both_left.coins, 3);
    // Other resources from that neighbour are not discounted.
    state
        .player_mut(left_seat)
        .trade_production
        .add_fixed(Resource::Glass, 1);
    assert_eq!(buy_one(&state, Resource::Glass, Direction::Left).coins, 2);
}

#[test]
fn secret_warehouse_doubles_an_owned_resource() {
    let mut state = game();
    state.player_mut(0).coins = 0;
    let own = start_resource(&state, 0);
    let mut two = Cost::one(own);
    two.add_resource(own);
    assert!(payment_options(&state, 0, &two).is_empty());
    state.player_mut(0).produce_extra_owned = true;
    assert_eq!(
        payment_options(&state, 0, &two),
        vec![PaymentPlan::own_only(0)]
    );
    // Not a resource the player lacks.
    assert!(payment_options(&state, 0, &Cost::one(Resource::Glass)).is_empty());
}

#[test]
fn black_market_makes_one_missing_resource() {
    let mut state = game();
    state.player_mut(0).coins = 0;
    // Yellow production does not count as owned.
    state.player_mut(0).production.add_fixed(Resource::Glass, 1);
    state.player_mut(0).produce_missing = true;
    let mut glass = Cost::one(Resource::Glass);
    glass.add_resource(Resource::Glass);
    assert_eq!(
        payment_options(&state, 0, &glass),
        vec![PaymentPlan::own_only(0)]
    );
    // Only one per turn, and never a resource the player already makes.
    let mut two = Cost::one(Resource::Loom);
    two.add_resource(Resource::Papyrus);
    assert!(payment_options(&state, 0, &two).is_empty());
    let own = start_resource(&state, 0);
    let mut owned = Cost::one(own);
    owned.add_resource(own);
    assert!(payment_options(&state, 0, &owned).is_empty());
}

#[test]
fn architect_firm_waives_wonder_resources() {
    let mut state = game();
    state.player_mut(0).coins = 0;
    let stage = |state: &GameState| {
        legal_actions(state, 0)
            .into_iter()
            .any(|a| matches!(a, Action::BuildWonder { .. }))
    };
    assert!(!stage(&state));
    state.player_mut(0).free_wonder_stages = true;
    assert!(stage(&state));
}

#[test]
fn coins_are_gained_before_they_are_lost() {
    let mut state = game();
    state.player_mut(2).coins = 0;
    // Seat 1's Dive pays seat 2 a coin before seat 0's Hideout takes one.
    play(
        &mut state,
        &[(0, "Hideout"), (1, "Dive"), (2, "Raider Camp")],
    );
    let seat2 = state.player(2);
    assert_eq!((seat2.coins, seat2.debt_tokens_1), (0, 0));
    // The raid: a Victory token for seat 2 and a Debt for each neighbour.
    assert_eq!(seat2.victory_tokens, [1, 0, 0]);
    assert_eq!(state.player(0).debt_tokens_1, 1);
    assert_eq!(state.player(1).debt_tokens_1, 1);
    // Seat 1: 3 + 6 (Dive) - 1 (Hideout).
    assert_eq!(state.player(1).coins, 8);
}

#[test]
fn unpaid_coins_become_debt() {
    let mut state = game();
    state.player_mut(0).coins = 2;
    lose_coins(&mut state, 0, 8);
    let p = state.player(0);
    assert_eq!((p.coins, p.debt_tokens_5, p.debt_tokens_1), (0, 1, 1));
    assert_eq!(score_breakdown(&state, 0).debt, -6);
}

#[test]
fn victory_token_cards_score_tokens_of_their_age() {
    let mut state = game();
    let effects = [
        (Some(Age::I), 2),   // Cells
        (Some(Age::II), 3),  // Guardhouse
        (Some(Age::III), 4), // Prison
        (None, 1),           // Slave Market
    ];
    for (age, points) in effects {
        let target = Target::Self_;
        apply_immediate(
            &mut state,
            0,
            &Effect::PointsPerVictoryToken {
                target,
                age,
                points,
            },
        );
    }
    state.player_mut(0).victory_tokens = [2, 1, 1];
    // 2·2 + 1·3 + 1·4 + 4·1.
    assert_eq!(score_breakdown(&state, 0).commercial, 15);
}

#[test]
fn two_participants_face_each_other_once() {
    let mut state = game();
    state.player_mut(0).diplomacy_tokens = 1;
    state.player_mut(1).military_strength = 3;
    let _ = resolve_conflict(&mut state, Age::II);
    assert_eq!(state.player(0).diplomacy_tokens, 0);
    assert_eq!(state.player(0).victory_tokens, [0, 0, 0]);
    assert_eq!(state.player(0).defeat_tokens, 0);
    assert_eq!(state.player(1).victory_tokens, [0, 1, 0]);
    assert_eq!(state.player(2).defeat_tokens, 1);
}

#[test]
fn a_mask_copies_each_neighbour_card_once() {
    let mut state = game();
    let scriptorium = card(&state, "Scriptorium");
    let left = state.left(0);
    state.player_mut(left).built_cards.insert(scriptorium);
    state.player_mut(0).mask_symbols = 2;
    // One Tablet to copy: 1 point, not 4.
    assert_eq!(score_breakdown(&state, 0).science, 1);
    // The same card on the other side is another copy.
    let right = state.right(0);
    state.player_mut(right).built_cards.insert(scriptorium);
    assert_eq!(score_breakdown(&state, 0).science, 4);
    // With a Compass and a Gear, one mask completes a set: 3 + 7.
    state
        .player_mut(0)
        .science
        .add_symbol(ScienceSymbol::Compass);
    state.player_mut(0).science.add_symbol(ScienceSymbol::Gear);
    state.player_mut(0).mask_symbols = 1;
    assert_eq!(score_breakdown(&state, 0).science, 10);
}

#[test]
fn forging_agency_builds_after_halikarnassos_whatever_the_seats() {
    let mut state = game();
    state
        .player_mut(0)
        .owe_discard_build(DiscardBuild::ForgingAgency);
    state
        .player_mut(1)
        .owe_discard_build(DiscardBuild::Halikarnassos);
    play(&mut state, &[]);

    let build = |state: &mut GameState, player: PlayerId| {
        assert!(
            matches!(state.phase, GamePhase::DiscardBuild { turn: 1, .. }),
            "seat {player}: {:?}, discard {:?}",
            state.phase,
            state.discarded
        );
        for other in (0..3).filter(|&p| p != player) {
            assert!(legal_actions(state, other).is_empty(), "seat {other} waits");
        }
        let action = legal_actions(state, player)[0].clone();
        advance(state, &vec![PlayerAction { player, action }]).expect("discard build");
    };
    build(&mut state, 1);
    build(&mut state, 0);
    assert!(matches!(state.phase, GamePhase::Drafting { turn: 2, .. }));
}
