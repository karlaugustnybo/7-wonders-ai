//! The 15 Expert leaders, by the effects sheet of the Second Edition
//! (`docs/rules/official`, leaders-effects).

use content::BaseContent;
use engine::actions::{LeaderPlayerAction, LeaderRecruitAction, leader_legal_actions};
use engine::rules::{advance_leader_recruitment, setup_with_leaders};
use engine::scoring::score_breakdown;
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::{Age, CardColor, ExpansionSet, LeaderId, PlayerId, Seed};

const EXPERTS: [&str; 15] = [
    "Aganice",
    "Agrippina",
    "Berenice",
    "Cornelia",
    "Cynisca",
    "Enheduanna",
    "Eurypyle",
    "Gorgo",
    "Hatshepsut",
    "Makeda",
    "Nitocris",
    "Phryne",
    "Telesilla",
    "Theano",
    "Tomyris",
];

fn game(players: u8, seed: u64, expert_leaders: bool) -> GameState {
    let content = BaseContent::build();
    let mut config = GameConfig::standard(players);
    config.starting_coins = 6;
    config.expansions = ExpansionSet {
        expert_leaders,
        ..ExpansionSet::LEADERS
    };
    setup_with_leaders(
        config,
        content.cards,
        content.wonders,
        content.leaders,
        content.edifice,
        content.babel,
        content.great_projects,
        Seed(seed),
    )
    .expect("setup")
}

fn named(state: &GameState, name: &str) -> LeaderId {
    let all = state.leaders.all();
    all.iter().find(|d| d.name == name).expect(name).id
}

/// The first legal action that sells or keeps, for every seat.
fn passive(state: &GameState) -> Vec<LeaderPlayerAction> {
    let seats = 0..state.num_players() as PlayerId;
    seats
        .filter_map(|player| {
            let legal = leader_legal_actions(state, player);
            let sold = legal
                .iter()
                .find(|a| matches!(a, LeaderRecruitAction::Discard { .. }));
            let action = sold.or(legal.first())?.clone();
            Some(LeaderPlayerAction { player, action })
        })
        .collect()
}

/// A drafted game before `age`'s recruitment, seat 0 holding `name` first.
fn before(age: Age, name: &str) -> GameState {
    let mut state = game(3, 9, true);
    for _ in 0..4 {
        let joint = passive(&state);
        advance_leader_recruitment(&mut state, &joint).expect("draft");
    }
    state.phase = GamePhase::LeaderRecruitment { age };
    state.age = age;
    let leader = named(&state, name);
    state.player_mut(0).leader_hand[0] = leader;
    state.player_mut(0).coins = 10;
    state
}

/// Seat 0 recruits `name` before `age`; the others sell a leader.
fn recruited(age: Age, name: &str, prepare: impl FnOnce(&mut GameState)) -> GameState {
    let mut state = before(age, name);
    prepare(&mut state);
    let mut joint = passive(&state);
    let leader = named(&state, name);
    joint[0].action = LeaderRecruitAction::Recruit { leader };
    advance_leader_recruitment(&mut state, &joint).expect(name);
    state
}

fn build(state: &mut GameState, player: PlayerId, color: CardColor, count: usize) {
    let ids: Vec<_> = state
        .cards
        .playable_cards()
        .filter(|d| d.color == color && d.expansion.is_empty())
        .map(|d| d.id)
        .filter(|&id| (0..3).all(|p| !state.player(p).built_cards.contains(id)))
        .take(count)
        .collect();
    assert_eq!(ids.len(), count, "enough {color:?} cards");
    for id in ids {
        state.player_mut(player).built_cards.insert(id);
    }
}

#[test]
fn the_expert_deck_is_dealt_only_when_asked_for() {
    for (expert, expected) in [(false, 0), (true, EXPERTS.len())] {
        let mut seen = std::collections::BTreeSet::new();
        for seed in 0..60 {
            let state = game(7, seed, expert);
            let drafts = state.players.iter().flat_map(|p| &p.leader_draft);
            seen.extend(drafts.map(|&l| state.leader_def(l).name));
        }
        let dealt = EXPERTS.iter().filter(|name| seen.contains(*name)).count();
        assert_eq!(dealt, expected, "expert deck {expert}");
        assert_eq!(seen.len(), 34 + expected);
    }
}

#[test]
fn most_expert_leaders_cost_the_age() {
    for (age, cost) in [(Age::I, 1), (Age::II, 2), (Age::III, 3)] {
        assert_eq!(recruited(age, "Makeda", |_| {}).player(0).coins, 10 - cost);
    }
    assert_eq!(recruited(Age::I, "Gorgo", |_| {}).player(0).coins, 5);
}

#[test]
fn nitocris_takes_the_ages_victory_token_and_nero_pays_for_it() {
    let state = recruited(Age::II, "Nitocris", |s| {
        s.player_mut(0).coins_per_victory_token = 2;
    });
    assert_eq!(state.player(0).victory_tokens, [0, 1, 0]);
    assert_eq!(state.player(0).coins, 10 - 2 + 2);
}

#[test]
fn telesilla_clears_her_defeats_and_costs_the_others_their_least_token() {
    let state = recruited(Age::III, "Telesilla", |s| {
        s.player_mut(0).defeat_tokens = 3;
        s.player_mut(0).victory_tokens = [1, 0, 0];
        s.player_mut(1).victory_tokens = [0, 2, 0];
        s.player_mut(1).defeat_tokens = 1;
    });
    assert_eq!(state.player(0).defeat_tokens, 0);
    assert_eq!(state.player(0).victory_tokens, [1, 0, 0], "hers stay");
    assert_eq!(state.player(1).victory_tokens, [0, 1, 0]);
    assert_eq!(state.player(1).defeat_tokens, 1, "only her own defeats go");
    assert_eq!(state.player(2).victory_tokens, [0, 0, 0], "nothing to lose");
}

#[test]
fn tomyris_hands_her_defeats_to_the_winners() {
    let mut state = recruited(Age::I, "Tomyris", |_| {});
    state.player_mut(1).military_strength = 5;
    state.player_mut(2).military_strength = 5;
    engine::military::resolve_conflict(&mut state, Age::I);
    assert_eq!(state.player(0).defeat_tokens, 0);
    for winner in [1, 2] {
        assert_eq!(state.player(winner).defeat_tokens, 1);
        assert_eq!(state.player(winner).victory_tokens, [1, 0, 0]);
    }
}

#[test]
fn berenice_adds_a_coin_to_the_first_bank_coins_of_a_turn() {
    let mut state = recruited(Age::I, "Berenice", |_| {});
    let p = state.player_mut(0);
    p.bank_bonus_used = false;
    let before = p.coins;
    p.gain_from_bank(0);
    assert_eq!(p.coins, before, "no coins, no bonus");
    p.gain_from_bank(3);
    assert_eq!(p.coins, before + 4);
    p.gain_from_bank(3);
    assert_eq!(p.coins, before + 7, "once per turn");
}

#[test]
fn end_game_leaders_score_by_their_condition() {
    // (leader, what makes it score, its points, what spoils it)
    type Setup = fn(&mut GameState);
    let cases: [(&str, Setup, i16, Setup); 8] = [
        ("Cynisca", |_| {}, 6, |s| s.player_mut(0).defeat_tokens = 1),
        (
            "Agrippina",
            |_| {},
            7,
            |s| {
                let zenobia = named(s, "Zenobia");
                s.player_mut(0).recruited_leaders.push(zenobia);
            },
        ),
        (
            "Gorgo",
            |s| s.player_mut(0).victory_tokens = [3, 2, 4],
            1 + 3 + 10,
            |s| s.player_mut(0).victory_tokens = [1, 1, 1],
        ),
        (
            "Makeda",
            |s| s.player_mut(0).coins = 20,
            5,
            |s| s.player_mut(2).coins = 20,
        ),
        (
            "Cornelia",
            |s| build(s, 0, CardColor::Yellow, 2),
            5,
            |s| build(s, 1, CardColor::Yellow, 2),
        ),
        (
            "Eurypyle",
            |s| build(s, 0, CardColor::Red, 1),
            5,
            |s| build(s, 2, CardColor::Red, 1),
        ),
        (
            "Phryne",
            |s| build(s, 0, CardColor::Blue, 3),
            5,
            |s| build(s, 1, CardColor::Blue, 3),
        ),
        (
            "Theano",
            |s| build(s, 0, CardColor::Green, 2),
            5,
            |s| build(s, 2, CardColor::Green, 3),
        ),
    ];
    for (name, earn, points, spoil) in cases {
        let mut state = recruited(Age::I, name, |_| {});
        earn(&mut state);
        assert_eq!(score_breakdown(&state, 0).leader, points, "{name}");
        spoil(&mut state);
        assert_eq!(score_breakdown(&state, 0).leader, 0, "{name} spoiled");
    }
}

#[test]
fn science_leaders_score_their_share_of_the_best_assignment() {
    let score = |name: &str, counts: [u8; 3], wildcards: u8| {
        let mut state = recruited(Age::I, name, |_| {});
        state.player_mut(0).science.counts = counts;
        state.player_mut(0).science.wildcards = wildcards;
        let breakdown = score_breakdown(&state, 0);
        (breakdown.science, breakdown.leader)
    };
    // 2,1,0 scores 5; swapping one for the missing symbol makes a set, 10.
    assert_eq!(score("Aganice", [2, 1, 0], 0), (5, 5));
    // 3,1,1 scores 18; a fourth of the first makes it 25.
    assert_eq!(score("Enheduanna", [3, 1, 1], 0), (18, 7));
    assert_eq!(score("Enheduanna", [0, 0, 0], 0), (0, 0));
}

/// On BGA the bank counts as a seller too (Bilkis); the card names neighbours.
#[test]
fn hatshepsut_pays_back_once_per_seller() {
    use engine::actions::{Action, PlayerAction, legal_actions};
    let mut paid_back = std::collections::BTreeSet::new();
    for seed in 0..40 {
        let mut state = game(3, seed, true);
        while state.phase.is_leader_phase() {
            let joint = passive(&state);
            advance_leader_recruitment(&mut state, &joint).expect("leaders");
        }
        let p = state.player_mut(0);
        p.coins = 12;
        p.trade_refund = true;
        p.bank_purchase = true;
        for action in legal_actions(&state, 0) {
            let Action::BuildCard { card, payment, .. } = &action else {
                continue;
            };
            let effects = &state.card_def(*card).effects;
            if effects
                .iter()
                .any(|e| matches!(e, engine::effects::Effect::Coins(_)))
            {
                continue;
            }
            let sellers = [
                payment.coins_left > 0,
                payment.coins_right > 0,
                payment.bank > 0,
            ];
            let sellers = sellers.into_iter().filter(|&sold| sold).count() as u16;
            let mut after = state.clone();
            let others = (1..3).map(|player| PlayerAction {
                player,
                action: legal_actions(&state, player)
                    .into_iter()
                    .find(|a| matches!(a, Action::Discard { .. }))
                    .expect("a card can be sold"),
            });
            let mut joint = vec![PlayerAction {
                player: 0,
                action: action.clone(),
            }];
            joint.extend(others);
            engine::rules::advance(&mut after, &joint).expect("build");
            assert_eq!(after.player(0).coins, 12 - payment.coins + sellers);
            paid_back.insert(sellers);
        }
    }
    assert!(
        paid_back.contains(&0) && paid_back.contains(&1),
        "{paid_back:?}"
    );
}
