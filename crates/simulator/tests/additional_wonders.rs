//! Carthage, the board BGA's "additional wonders" adds: when it is dealt, and
//! the choice between two effects its builder makes with the card.

use content::BaseContent;
use engine::actions::{Action, PlayerAction, legal_actions};
use engine::rules::{advance, setup};
use engine::scoring::score_breakdown;
use engine::state::{GameConfig, GamePhase, GameState, WonderSidePolicy};
use engine::types::{PlayerId, Resource, Seed};
use engine::wonders::WonderSide;

fn deal(config: GameConfig, seed: u64) -> GameState {
    let content = BaseContent::build();
    setup(config, content.cards, content.wonders, Seed(seed)).expect("setup")
}

/// Carthage in seat 0 with every resource, its first `built` stages built
/// with their first effect.
fn carthage(side: WonderSide, built: u8) -> GameState {
    let wonders = BaseContent::build().wonders;
    let mut config = GameConfig::standard(3);
    let seats = [
        ("Carthage", side),
        ("Gizah", WonderSide::Day),
        ("Rhodos", WonderSide::Day),
    ];
    config.forced_wonders = Some(seats.map(|(n, s)| wonders.find(n, s).unwrap()).to_vec());
    let mut state = deal(config, 7);
    for resource in Resource::ALL {
        state.player_mut(0).production.add_fixed(resource, 4);
    }
    for _ in 0..built {
        build(&mut state, 0);
    }
    state
}

fn stage_builds(state: &GameState) -> Vec<Action> {
    let mut legal = legal_actions(state, 0);
    legal.retain(|action| matches!(action, Action::BuildWonder { .. }));
    legal
}

/// Seat 0 builds its next stage for its `option`-th effect; the others discard.
fn build(state: &mut GameState, option: u8) {
    let action = stage_builds(state)
        .into_iter()
        .find(|action| matches!(action, Action::BuildWonder { option: o, .. } if *o == option))
        .expect("the stage offers this effect");
    let mut joint = vec![PlayerAction { player: 0, action }];
    for player in 1..3 as PlayerId {
        let card = state.hands[usize::from(player)][0];
        let action = Action::Discard { card };
        joint.push(PlayerAction { player, action });
    }
    advance(state, &joint).expect("turn");
}

/// Coins, shields and points from the board gained by building the next stage.
fn gains(state: &GameState, option: u8) -> (i32, i32, i32) {
    let mut after = state.clone();
    build(&mut after, option);
    let read = |state: &GameState| {
        let player = state.player(0);
        let points = score_breakdown(state, 0).wonder;
        (
            i32::from(player.coins),
            i32::from(player.military_strength),
            i32::from(points),
        )
    };
    let (before, after) = (read(state), read(&after));
    (after.0 - before.0, after.1 - before.1, after.2 - before.2)
}

#[test]
fn carthage_is_dealt_only_with_the_additional_wonders() {
    for additional in [false, true] {
        let (mut dealt, mut sides) = (0, [0, 0]);
        for seed in 0..200 {
            let mut config = GameConfig::standard(4);
            config.wonder_sides = WonderSidePolicy::Random;
            config.expansions.additional_wonders = additional;
            let state = deal(config, seed);
            let boards = state.players.iter().map(|p| state.wonder_def(p.wonder));
            for board in boards.filter(|board| !board.expansion.is_empty()) {
                assert_eq!(board.name, "Carthage");
                dealt += 1;
                sides[usize::from(board.side == WonderSide::Night)] += 1;
            }
        }
        match additional {
            false => assert_eq!(dealt, 0),
            // Half the tables: four of the eight boards.
            true => {
                assert!((70..130).contains(&dealt), "dealt at {dealt} of 200");
                assert!(sides[0] > 20 && sides[1] > 20, "sides {sides:?}");
            }
        }
    }
}

#[test]
fn day_offers_coins_or_a_shield_on_the_second_stage() {
    let state = carthage(WonderSide::Day, 0);
    let held = state.hands[0].len();
    assert_eq!(stage_builds(&state).len(), held, "one way per card");
    let state = carthage(WonderSide::Day, 1);
    let held = state.hands[0].len();
    assert_eq!(stage_builds(&state).len(), 2 * held, "two ways per card");
    assert_eq!(gains(&state, 0), (7, 0, 2));
    assert_eq!(gains(&state, 1), (0, 1, 2));
}

#[test]
fn night_offers_coins_and_points_or_two_shields_first() {
    let state = carthage(WonderSide::Night, 0);
    assert_eq!(gains(&state, 0), (7, 0, 4));
    assert_eq!(gains(&state, 1), (0, 2, 0));
}

#[test]
fn night_ends_with_a_build_from_the_pile_or_a_science_symbol() {
    let state = carthage(WonderSide::Night, 1);
    let mut from_pile = state.clone();
    build(&mut from_pile, 0);
    assert!(matches!(from_pile.phase, GamePhase::DiscardBuild { .. }));
    assert_eq!(from_pile.player(0).science.wildcards, 0);

    let mut symbol = state;
    build(&mut symbol, 1);
    assert!(matches!(symbol.phase, GamePhase::Drafting { .. }));
    assert_eq!(symbol.player(0).science.wildcards, 1);
    assert_eq!(symbol.player(0).wonder_stages.second_mask, 0b10);
}
