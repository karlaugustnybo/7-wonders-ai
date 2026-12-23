//! Edifice rules checked on real content: simultaneous participation, the
//! reward per pawn, and the penalties of an unfinished Edifice.

use content::BaseContent;
use engine::actions::{Action, Pick, PlayerAction, legal_actions};
use engine::edifice::{apply_penalties, participate};
use engine::rules::{advance, setup_with_leaders};
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{Age, CardId, PlayerId, Resource, Seed};
use engine::wonders::WonderSide;

/// A 3-player Edifice game with `edifice` as the Age I Edifice.
fn game(edifice: &str) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(3);
    config.expansions.edifice = true;
    let ids = ["Gizah", "Rhodos", "Olympia"]
        .iter()
        .map(|name| content.wonders.find(name, WonderSide::Day).unwrap())
        .collect();
    config.forced_wonders = Some(ids);
    let mut state = setup_with_leaders(
        config,
        content.cards,
        content.wonders,
        content.leaders,
        content.edifice,
        content.babel,
        content.great_projects,
        Seed(7),
    )
    .expect("setup");
    let id = (0..state.edifice.count() as u8)
        .find(|&id| state.edifice.get(id).name == edifice)
        .unwrap_or_else(|| panic!("no Edifice {edifice}"));
    state.edifice_cards[Age::I.index()] = Some(id);
    state
}

fn card(state: &GameState, name: &str) -> CardId {
    let def = state.cards.all().iter().find(|d| d.name == name);
    def.unwrap_or_else(|| panic!("no card {name}")).id
}

fn coins(state: &GameState) -> Vec<u16> {
    (0..3).map(|p| state.player(p).coins).collect()
}

fn discard_all(state: &mut GameState) {
    let joint: Vec<_> = (0..3 as PlayerId)
        .map(|player| {
            let card = state.hands[player as usize][0];
            PlayerAction {
                player,
                action: Action::Discard { card },
            }
        })
        .collect();
    advance(state, &joint).expect("turn");
}

#[test]
fn simultaneous_participants_past_the_last_pawn_all_take_one() {
    let mut state = game("Money Changer");
    assert_eq!(state.edifice_pawns_remaining[Age::I.index()], 2);
    let before = coins(&state);
    let mut joint = Vec::new();
    for player in 0..3 as PlayerId {
        for resource in Resource::ALL {
            state.player_mut(player).production.add_fixed(resource, 3);
        }
        let legal = legal_actions(&state, player);
        let stage = legal.iter().find(|a| {
            matches!(a, Action::BuildWonder { edifice: true, payment, .. } if payment.coins == 1)
        });
        let action = stage.expect("a stage that participates").clone();
        joint.push(PlayerAction { player, action });
    }
    advance(&mut state, &joint).expect("turn");

    // Two pawns for three participants: the third comes from the box,
    // and everyone gets the reward once the last pawn is taken.
    assert_eq!(state.edifice_pawns_remaining[Age::I.index()], 0);
    let gained: Vec<i32> = (0..3)
        .map(|p| state.player(p).coins as i32 - before[p as usize] as i32)
        .collect();
    assert_eq!(gained, [3, 3, 3]);
    assert!(
        legal_actions(&state, 0)
            .iter()
            .all(|a| !matches!(a, Action::BuildWonder { edifice: true, .. }))
    );
}

#[test]
fn nero_is_paid_for_a_victory_token_an_edifice_gives() {
    let mut state = game("Outpost");
    state.player_mut(0).coins_per_victory_token = 2;
    let before = coins(&state);
    participate(&mut state, &[0, 1], Age::I);
    assert_eq!(coins(&state), [before[0] + 2, before[1], before[2]]);
    assert_eq!(state.player(1).victory_token_count(), 1);
}

#[test]
fn an_unfinished_edifice_charges_coins_or_a_debt() {
    let mut state = game("Money Changer");
    state.player_mut(0).edifice.pawns[0] = 1;
    state.player_mut(1).coins = 2;
    state.player_mut(2).coins = 1;
    assert!(!apply_penalties(&mut state, Age::I));
    assert_eq!(coins(&state), [3, 0, 1]);
    let debts: Vec<u8> = (0..3).map(|p| state.player(p).edifice.debts[0]).collect();
    assert_eq!(debts, [0, 0, 1]);
}

#[test]
fn a_card_penalty_waits_for_the_choice_before_the_age_ends() {
    let mut state = game("Outpost");
    let red = card(&state, "Stockade");
    // Built as play would: in the city, by name, with its one shield.
    let seat = state.player_mut(1);
    seat.built_cards.insert(red);
    seat.built_names.push("Stockade");
    seat.military_strength += 1;
    while matches!(state.phase, GamePhase::Drafting { age: Age::I, .. }) {
        discard_all(&mut state);
    }
    assert_eq!(state.phase, GamePhase::EdificePenalty { age: Age::I });
    // Seats without a Red card take a debt; seat 1 picks its Red card.
    assert!(legal_actions(&state, 0).is_empty());
    let action = Action::Choose(Pick::Card(red));
    assert_eq!(legal_actions(&state, 1), std::slice::from_ref(&action));
    advance(&mut state, &vec![PlayerAction { player: 1, action }]).expect("pick");

    assert!(!state.player(1).built_cards.contains(red));
    assert!(state.discarded.contains(&red));
    let debts: Vec<u8> = (0..3).map(|p| state.player(p).edifice.debts[0]).collect();
    assert_eq!(debts, [1, 0, 1]);
    assert!(matches!(
        state.phase,
        GamePhase::Drafting { age: Age::II, .. }
    ));
}
