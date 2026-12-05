//! Second Edition rules that need real card and board content: setup,
//! Wonder powers, the guild draw, and the name-based duplicate rule.
//!
//! Wonder powers are switched on by setting the player flag their stage
//! effect sets, so each test reaches the rule without having to script the
//! resources for a stage build.

use std::sync::Arc;

use content::BaseContent;
use engine::actions::{Action, PlayerAction, legal_actions};
use engine::effects::Effect;
use engine::error::GameError;
use engine::payment::{FreeReason, PaymentPlan};
use engine::rules::{advance, setup};
use engine::scoring::score_breakdown;
use engine::state::{GameConfig, GamePhase, GameState, WonderSidePolicy};
use engine::types::{Age, CardColor, CardId, PlayerId, Seed};
use engine::wonders::WonderSide;

fn game(players: u8, boards: &[(&str, WonderSide)], seed: u64) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(players);
    if !boards.is_empty() {
        let ids = boards
            .iter()
            .map(|&(name, side)| content.wonders.find(name, side).expect("board exists"))
            .collect();
        config.forced_wonders = Some(ids);
    }
    setup(
        config,
        content.cards,
        Arc::clone(&content.wonders),
        Seed(seed),
    )
    .expect("setup")
}

const BOARDS_3P: &[(&str, WonderSide)] = &[
    ("Olympia", WonderSide::Day),
    ("Gizah", WonderSide::Day),
    ("Rhodos", WonderSide::Day),
];

fn card_id(state: &GameState, name: &str, age: Age) -> CardId {
    state
        .cards
        .all()
        .iter()
        .find(|d| d.name == name && d.age == age && d.expansion.is_empty())
        .unwrap_or_else(|| panic!("no {name} in age {age:?}"))
        .id
}

/// Every seat that has something to do discards (or takes its first action).
fn discard_joint(state: &GameState) -> Vec<PlayerAction> {
    let mut joint = Vec::new();
    for p in 0..state.num_players() as PlayerId {
        let legal = legal_actions(state, p);
        let Some(first) = legal.first() else {
            continue;
        };
        let action = legal
            .iter()
            .find(|a| matches!(a, Action::Discard { .. }))
            .unwrap_or(first)
            .clone();
        joint.push(PlayerAction { player: p, action });
    }
    joint
}

/// Joint where seat 0 takes `action` and everyone else discards.
fn joint_with(state: &GameState, action: Action) -> Vec<PlayerAction> {
    let mut joint = discard_joint(state);
    joint[0] = PlayerAction { player: 0, action };
    joint
}

fn step_until_age(state: &mut GameState, age: Age) {
    for _ in 0..64 {
        if state.age == age && matches!(state.phase, GamePhase::Drafting { .. }) {
            return;
        }
        let joint = discard_joint(state);
        advance(state, &joint).expect("advance");
    }
    panic!("did not reach age {age:?}");
}

#[test]
fn setup_deals_base_day_boards_and_their_starting_resource() {
    for seed in 0..32 {
        let state = game(7, &[], seed);
        let mut names: Vec<&str> = Vec::new();
        for p in 0..7 {
            let player = state.player(p);
            let def = state.wonder_def(player.wonder);
            assert_eq!(def.expansion, "", "seed {seed}: expansion board dealt");
            assert_eq!(def.side, WonderSide::Day, "seed {seed}");
            let resource = def.base_resource.expect("base boards produce a resource");
            assert_eq!(player.production.fixed_count(resource), 1, "{}", def.name);
            names.push(def.name);
        }
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), 7, "seed {seed}: a board was dealt twice");
    }
}

#[test]
fn random_side_policy_deals_both_sides() {
    let content = BaseContent::build();
    let mut sides = [0u32; 2];
    for seed in 0..16 {
        let mut config = GameConfig::standard(7);
        config.wonder_sides = WonderSidePolicy::Random;
        let state = setup(
            config,
            content.cards.clone(),
            content.wonders.clone(),
            Seed(seed),
        )
        .expect("setup");
        for p in 0..7 {
            match state.wonder_def(state.player(p).wonder).side {
                WonderSide::Day => sides[0] += 1,
                WonderSide::Night => sides[1] += 1,
            }
        }
    }
    assert!(sides[0] > 0 && sides[1] > 0, "sides {sides:?}");
}

#[test]
fn age_three_deck_holds_n_plus_two_guilds() {
    for players in [3u8, 5, 7] {
        let mut state = game(players, &[], 7);
        step_until_age(&mut state, Age::III);
        let dealt: Vec<CardId> = state.hands.iter().flatten().copied().collect();
        assert_eq!(dealt.len(), 7 * players as usize);
        let guilds = dealt
            .iter()
            .filter(|&&id| state.card_def(id).color == CardColor::Purple)
            .count();
        assert_eq!(guilds, players as usize + 2, "players {players}");
    }
}

#[test]
fn babylon_night_plays_the_last_card_on_an_extra_turn() {
    let boards = [
        ("Babylon", WonderSide::Night),
        ("Gizah", WonderSide::Day),
        ("Rhodos", WonderSide::Day),
    ];
    let mut state = game(3, &boards, 1);
    state.player_mut(0).can_play_last_card = true;
    for _ in 0..6 {
        let joint = discard_joint(&state);
        advance(&mut state, &joint).expect("advance");
    }
    // Everyone else's last card went to the discard pile; Babylon still
    // holds one and acts alone.
    assert_eq!(state.age, Age::I);
    assert!(matches!(state.phase, GamePhase::Drafting { turn: 7, .. }));
    assert_eq!(state.hands[0].len(), 1);
    assert!(legal_actions(&state, 1).is_empty());

    // Seats with no card may not act, and Babylon may not skip.
    let other = PlayerAction {
        player: 1,
        action: Action::Discard {
            card: state.hands[0][0],
        },
    };
    assert_eq!(
        advance(&mut state.clone(), &vec![other]),
        Err(GameError::IllegalAction { player: 1 })
    );
    assert_eq!(
        advance(&mut state.clone(), &Vec::new()),
        Err(GameError::MissingAction { player: 0 })
    );

    let joint = discard_joint(&state);
    assert_eq!(joint.len(), 1);
    advance(&mut state, &joint).expect("extra turn");
    assert_eq!(state.age, Age::II);
}

#[test]
fn halikarnassos_builds_free_from_the_discard_pile() {
    let boards = [
        ("Halikarnassos", WonderSide::Day),
        ("Gizah", WonderSide::Day),
        ("Rhodos", WonderSide::Day),
    ];
    let mut state = game(3, &boards, 2);
    state.player_mut(0).discard_build_pending = true;
    let joint = discard_joint(&state);
    advance(&mut state, &joint).expect("advance");

    assert!(matches!(
        state.phase,
        GamePhase::DiscardBuild { turn: 1, .. }
    ));
    assert!(legal_actions(&state, 1).is_empty());
    let legal = legal_actions(&state, 0);
    assert!(!legal.is_empty());
    for action in &legal {
        let Action::BuildCard { card, payment } = action else {
            panic!("discard build offers only builds: {action:?}");
        };
        assert_eq!(payment.free, FreeReason::Discard);
        assert!(state.discarded.contains(card));
    }

    let coins = state.player(0).coins;
    let card = legal[0].card();
    let joint = vec![PlayerAction {
        player: 0,
        action: legal[0].clone(),
    }];
    advance(&mut state, &joint).expect("discard build");
    assert!(state.player(0).has_built_name(state.card_def(card).name));
    assert_eq!(state.discarded.len(), 2);
    assert_eq!(state.player(0).coins, coins);
    assert!(!state.player(0).discard_build_pending);
    assert!(matches!(state.phase, GamePhase::Drafting { turn: 2, .. }));
}

#[test]
fn olympia_day_builds_the_first_card_of_each_colour_free() {
    let mut state = game(3, BOARDS_3P, 3);
    state.player_mut(0).free_first_of_color = true;
    let baths = card_id(&state, "Baths", Age::I);
    state.hands[0][0] = baths;
    let free_baths = Action::BuildCard {
        card: baths,
        payment: PaymentPlan::wonder(),
    };
    assert!(legal_actions(&state, 0).contains(&free_baths));

    let coins = state.player(0).coins;
    let joint = joint_with(&state, free_baths);
    advance(&mut state, &joint).expect("free build");
    assert!(state.player(0).has_built_name("Baths"));
    assert_eq!(state.player(0).coins, coins);

    // Blue is now taken; red is not.
    let aqueduct = card_id(&state, "Aqueduct", Age::II);
    let stockade = card_id(&state, "Stockade", Age::I);
    state.hands[0][0] = aqueduct;
    state.hands[0][1] = stockade;
    let legal = legal_actions(&state, 0);
    let wonder_free = |card: CardId| {
        legal.iter().any(|a| {
            matches!(a, Action::BuildCard { card: c, payment }
                if *c == card && payment.free == FreeReason::Wonder)
        })
    };
    assert!(!wonder_free(aqueduct));
    assert!(wonder_free(stockade));
}

#[test]
fn a_structure_name_can_be_built_only_once() {
    let mut state = game(3, BOARDS_3P, 4);
    let loom_one = card_id(&state, "Loom", Age::I);
    let loom_two = card_id(&state, "Loom", Age::II);
    state.hands[0][0] = loom_one;
    let build_one = Action::BuildCard {
        card: loom_one,
        payment: PaymentPlan::own_only(0),
    };
    let joint = joint_with(&state, build_one);
    advance(&mut state, &joint).expect("build Loom");

    // Loom from Age II is a different card with the same name.
    state.hands[0][0] = loom_two;
    assert!(
        !legal_actions(&state, 0)
            .iter()
            .any(|a| matches!(a, Action::BuildCard { card, .. } if *card == loom_two))
    );
    let build_two = Action::BuildCard {
        card: loom_two,
        payment: PaymentPlan::own_only(0),
    };
    let joint = joint_with(&state, build_two);
    assert_eq!(
        advance(&mut state, &joint),
        Err(GameError::AlreadyBuilt {
            player: 0,
            card: loom_two
        })
    );
}

#[test]
fn decorators_guild_scores_only_with_a_complete_wonder() {
    let mut state = game(3, BOARDS_3P, 5);
    state
        .player_mut(0)
        .pending_vp_effects
        .push(Effect::VictoryPointsIfWonderComplete(7));
    let before = score_breakdown(&state, 0).commercial;
    let stages = &mut state.player_mut(0).wonder_stages;
    stages.built = stages.max;
    assert_eq!(score_breakdown(&state, 0).commercial, before + 7);
}
