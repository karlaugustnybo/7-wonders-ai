//! Armada rules checked on real content: naval construction, Taxes,
//! Pirates, exploration, far trade, Naval Conflicts and Boarding.

use std::sync::Arc;

use content::BaseContent;
use engine::actions::{Action, Pick, PlayerAction, legal_actions};
use engine::apply::apply_immediate;
use engine::armada::{resolve_boardings, resolve_naval_conflict};
use engine::effects::Effect;
use engine::military;
use engine::rules::{advance, setup};
use engine::scoring::score_breakdown;
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{Age, CardId, ExtendedDirection, FleetColor, PlayerId, Resource, Seed};
use engine::wonders::WonderSide;

const BOARDS_3P: [&str; 3] = ["Alexandria", "Rhodos", "Olympia"];

fn game(boards: &[&str]) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(boards.len() as u8);
    config.expansions.armada = true;
    let ids = boards
        .iter()
        .map(|name| content.wonders.find(name, WonderSide::Day).unwrap())
        .collect();
    config.forced_wonders = Some(ids);
    setup(config, content.cards, Arc::clone(&content.wonders), Seed(7)).expect("setup")
}

fn card(state: &GameState, name: &str) -> CardId {
    let def = state.cards.all().iter().find(|d| d.name == name);
    def.unwrap_or_else(|| panic!("no card {name}")).id
}

fn coins(state: &GameState) -> Vec<u16> {
    (0..state.num_players() as PlayerId)
        .map(|p| state.player(p).coins)
        .collect()
}

fn fleet(state: &GameState, player: PlayerId, fleet: FleetColor) -> u8 {
    state.player(player).armada.fleet(fleet)
}

fn set_fleet(state: &mut GameState, player: PlayerId, fleet: FleetColor, space: u8) {
    state.player_mut(player).armada.fleets[fleet.index()] = space;
}

/// Seat 0 holds `name` and builds it the first legal way matching `naval`.
fn build_action(state: &mut GameState, name: &str, naval: bool) -> Action {
    let id = card(state, name);
    state.hands[0][0] = id;
    let legal = legal_actions(state, 0);
    let wanted = |a: &&Action| matches!(a, Action::BuildCard { card, naval: n, .. } if *card == id && *n == naval);
    legal.iter().find(wanted).expect("build is legal").clone()
}

/// A drafting turn: seat 0 plays `action`, every other seat discards.
fn turn(state: &mut GameState, action: Action) {
    let mut joint = vec![PlayerAction { player: 0, action }];
    for player in 1..state.num_players() as PlayerId {
        let card = state.hands[player as usize][0];
        let action = Action::Discard { card };
        joint.push(PlayerAction { player, action });
    }
    advance(state, &joint).expect("turn");
}

/// Seat 0 answers its pending decision; nobody else acts.
fn pick(state: &mut GameState, pick: Pick) {
    assert!(matches!(state.phase, GamePhase::Choice { .. }));
    let action = Action::Choose(pick);
    assert!(
        legal_actions(state, 0).contains(&action),
        "{pick:?} is legal"
    );
    advance(state, &vec![PlayerAction { player: 0, action }]).expect("pick");
}

#[test]
fn naval_construction_pays_the_shipyard_and_advances_the_card_fleet() {
    let mut state = game(&BOARDS_3P);
    // Red space 1 costs Wood; Coastal Defenses costs Glass (Alexandria's).
    state.player_mut(0).production.add_fixed(Resource::Wood, 1);
    let action = build_action(&mut state, "Coastal Defenses", true);
    let Action::BuildCard { payment, .. } = &action else {
        unreachable!()
    };
    assert_eq!(payment.coins, 0);
    turn(&mut state, action);
    assert_eq!(fleet(&state, 0, FleetColor::Red), 1);
    // One naval symbol from the card, one from Red space 1.
    assert_eq!(state.player(0).armada.naval_strength(), 2);
}

#[test]
fn only_red_yellow_blue_and_green_cards_take_a_naval_construction() {
    let mut state = game(&BOARDS_3P);
    let id = card(&state, "Lumber Yard");
    state.hands[0][0] = id;
    let legal = legal_actions(&state, 0);
    assert!(
        legal
            .iter()
            .any(|a| matches!(a, Action::BuildCard { card, .. } if *card == id))
    );
    assert!(
        !legal
            .iter()
            .any(|a| matches!(a, Action::BuildCard { naval: true, .. }))
    );
}

#[test]
fn a_tax_charges_everyone_else_less_their_commercial_level() {
    let mut state = game(&BOARDS_3P);
    set_fleet(&mut state, 0, FleetColor::Yellow, 1);
    set_fleet(&mut state, 2, FleetColor::Yellow, 1);
    let before = coins(&state);
    let card = state.hands[0][0];
    turn(&mut state, Action::DiscardForFleet { card });
    assert_eq!(fleet(&state, 0, FleetColor::Yellow), 2);
    // Yellow space 2 pays 2 coins and raises a Tax of 1; selling for the
    // fleet pays no coins.
    assert_eq!(
        coins(&state),
        [before[0] + 2, before[1] + 3 - 1, before[2] + 3]
    );
}

#[test]
fn pirates_take_the_commercial_level_except_from_foggy_island() {
    let mut state = game(&BOARDS_3P);
    set_fleet(&mut state, 1, FleetColor::Yellow, 3);
    set_fleet(&mut state, 2, FleetColor::Yellow, 3);
    state.player_mut(2).armada.pirate_immune = true;
    let before = coins(&state);
    let action = build_action(&mut state, "Pirate Hideout", false);
    turn(&mut state, action);
    assert_eq!(
        coins(&state),
        [before[0] + 3, before[1] + 3 - 2, before[2] + 3]
    );
}

#[test]
fn a_blue_card_advances_a_chosen_fleet_and_green_explores_an_island() {
    let mut state = game(&BOARDS_3P);
    set_fleet(&mut state, 0, FleetColor::Green, 1);
    let action = build_action(&mut state, "Dry Hold", false);
    turn(&mut state, action);
    // Every open fleet is offered, one at a time.
    assert_eq!(legal_actions(&state, 0).len(), 4);
    pick(&mut state, Pick::Fleets(1 << FleetColor::Green.index()));
    assert_eq!(fleet(&state, 0, FleetColor::Green), 2);

    // Green space 2 explores level 1: a lone explorer sees four cards.
    let offer = legal_actions(&state, 0);
    assert_eq!(offer.len(), 4);
    assert_eq!(state.island_decks[0].len(), 5);
    let Action::Choose(Pick::Island(island)) = offer[0] else {
        panic!("an Island offer: {offer:?}");
    };
    pick(&mut state, Pick::Island(island));
    assert_eq!(state.player(0).armada.islands, [island]);
    assert_eq!(state.island_decks[0].len(), 8);
    assert!(matches!(state.phase, GamePhase::Drafting { turn: 2, .. }));
}

#[test]
fn an_emporium_buys_from_the_seat_two_away_for_one_coin() {
    // Seat 3, two to the right of seat 0, is the only Glass producer.
    let mut state = game(&["Gizah", "Rhodos", "Olympia", "Alexandria", "Ephesos"]);
    let id = card(&state, "Coastal Defenses");
    state.hands[0][0] = id;
    let builds = |state: &GameState| {
        legal_actions(state, 0)
            .into_iter()
            .filter(|a| matches!(a, Action::BuildCard { card, naval: false, .. } if *card == id))
            .collect::<Vec<_>>()
    };
    assert!(builds(&state).is_empty());

    let trade = Effect::FarTrade {
        direction: ExtendedDirection::RightRight,
        purchases: 1,
    };
    assert!(apply_immediate(&mut state, 0, &trade).is_none());
    let builds = builds(&state);
    assert_eq!(builds.len(), 1);
    let Action::BuildCard { payment, .. } = &builds[0] else {
        unreachable!()
    };
    assert_eq!(payment.far_right[Resource::Glass.index()], 1);
    assert_eq!(payment.coins, 1);

    let before = coins(&state);
    turn(&mut state, builds[0].clone());
    assert_eq!(state.player(0).coins, before[0] - 1);
    assert_eq!(state.player(3).coins, before[3] + 3 + 1);
}

#[test]
fn naval_conflicts_reward_first_and_second_and_punish_last() {
    let mut state = game(&["Gizah", "Rhodos", "Olympia", "Alexandria"]);
    for (player, shields) in [(0, 5), (1, 3), (2, 1), (3, 1)] {
        state.player_mut(player).armada.naval_shields = shields;
    }
    resolve_naval_conflict(&mut state, Age::II);
    let points: Vec<i16> = (0..4)
        .map(|p| state.player(p).armada.naval_points)
        .collect();
    assert_eq!(points, [5, 3, -2, -2]);
    assert_eq!(score_breakdown(&state, 0).naval, 5);
}

#[test]
fn forgotten_oasis_sits_out_a_conflict_it_would_lose() {
    let mut state = game(&BOARDS_3P);
    for (player, shields) in [(0, 5), (1, 3), (2, 1)] {
        state.player_mut(player).armada.naval_shields = shields;
    }
    state.player_mut(2).armada.naval_opt_out = true;
    resolve_naval_conflict(&mut state, Age::II);
    let points: Vec<i16> = (0..3)
        .map(|p| state.player(p).armada.naval_points)
        .collect();
    assert_eq!(points, [5, -2, 0]);
}

#[test]
fn boarding_is_one_more_military_conflict_once_per_pair() {
    let mut state = game(&["Gizah", "Rhodos", "Olympia", "Alexandria", "Ephesos"]);
    state.player_mut(0).military_strength = 1;
    state.player_mut(2).military_strength = 3;
    state.player_mut(0).armada.boardings.push(2);
    resolve_boardings(&mut state, Age::I, 0);
    assert_eq!(state.player(2).victory_tokens, [1, 0, 0]);
    assert_eq!(state.player(0).defeat_tokens, 1);
    assert!(state.player(0).armada.boardings.is_empty());

    // Seat 1's Diplomacy made seats 0 and 2 neighbours: they already fought.
    state.player_mut(0).armada.boardings.push(2);
    resolve_boardings(&mut state, Age::I, military::pair(0, 2));
    assert_eq!(state.player(0).defeat_tokens, 1);
}

#[test]
fn the_most_owned_science_symbol_is_copied_at_game_end() {
    let mut state = game(&BOARDS_3P);
    let science = &mut state.player_mut(0).science;
    science.counts = [2, 1, 0];
    let before = score_breakdown(&state, 0).science;
    state.player_mut(0).armada.science_most_owned = 1;
    assert_eq!(before, 4 + 1);
    assert_eq!(score_breakdown(&state, 0).science, 9 + 1);
}

#[test]
fn siracusa_builds_its_stages_in_any_order_and_others_do_not() {
    let content = BaseContent::build();
    let siracusa = content.wonders.find("Siracusa", WonderSide::Day).unwrap();
    let mut config = GameConfig::standard(3);
    config.expansions.armada = true;
    let gizah = content.wonders.find("Gizah", WonderSide::Day).unwrap();
    let rhodos = content.wonders.find("Rhodos", WonderSide::Day).unwrap();
    config.forced_wonders = Some(vec![siracusa, gizah, rhodos]);
    let mut state = setup(config, content.cards, content.wonders, Seed(7)).expect("setup");
    let stages = |state: &GameState, player: PlayerId| {
        let mut stages: Vec<u8> = legal_actions(state, player)
            .iter()
            .filter_map(|a| match a {
                Action::BuildWonder { stage, .. } => Some(*stage),
                _ => None,
            })
            .collect();
        stages.sort();
        stages.dedup();
        stages
    };
    for player in 0..2 {
        for resource in Resource::ALL {
            state.player_mut(player).production.add_fixed(resource, 3);
        }
    }
    assert_eq!(stages(&state, 0), [0, 1, 2]);
    assert_eq!(stages(&state, 1), [0]);

    let action = legal_actions(&state, 0)
        .into_iter()
        .find(|a| matches!(a, Action::BuildWonder { stage: 2, .. }))
        .unwrap();
    turn(&mut state, action);
    // The stage's fleet advance now waits on a pick; stages 0 and 1 stay open.
    let built = &state.player(0).wonder_stages;
    assert_eq!(built.buildable().collect::<Vec<_>>(), [0, 1]);
}
