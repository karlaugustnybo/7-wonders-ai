//! Schema v3 against real card content: seat order, padding, and that every
//! legal action of whole games encodes to finite features with a valid id.

use content::BaseContent;
use engine::actions::{Action, PlayerAction, legal_actions};
use engine::rules::{advance, setup};
use engine::schema_v3::*;
use engine::state::{GameConfig, GamePhase, GameState};
use engine::types::Seed;

fn new_game(players: u8, seed: u64) -> GameState {
    let content = BaseContent::build();
    setup(
        GameConfig::standard(players),
        content.cards,
        content.wonders,
        Seed(seed),
    )
    .expect("setup")
}

#[test]
fn seat_order_covers_each_seat_once() {
    for n in 3..=7 {
        let state = new_game(n, 1);
        let (order, count) = seat_order_v3(&state, 0);
        assert_eq!(count, n as usize);
        assert_eq!(order[0], 0);
        assert_eq!(order[1], state.left(0));
        assert_eq!(order[2], state.right(0));
        let mut seen = order[..count].to_vec();
        seen.sort();
        seen.dedup();
        assert_eq!(seen.len(), count);
    }
}

#[test]
fn observation_marks_present_seats_only() {
    let state = new_game(3, 2);
    let obs = observation_tensor_v3(&state, 0);
    assert_eq!(obs.len(), OBSERVATION_SIZE_V3);
    let present = |slot: usize| obs[GLOBAL_FEATURES_V3 + slot * SEAT_FEATURES_V3];
    assert_eq!(present(2), 1.0);
    assert_eq!(present(3), 0.0);
    let absent = &obs[GLOBAL_FEATURES_V3 + 3 * SEAT_FEATURES_V3
        ..GLOBAL_FEATURES_V3 + SEATS_V3 * SEAT_FEATURES_V3];
    assert!(absent.iter().all(|&x| x == 0.0));
}

#[test]
fn whole_games_encode_every_legal_action() {
    for (players, seed) in [(3, 5), (7, 6)] {
        let mut state = new_game(players, seed);
        let vocab = card_vocab_size_v3(&state);
        let mut steps = 0;
        while !matches!(state.phase, GamePhase::GameOver) {
            steps += 1;
            assert!(steps < 200, "game did not finish");
            let mut joint = Vec::new();
            for p in 0..players {
                let obs = observation_tensor_v3(&state, p);
                assert!(obs.iter().all(|x| x.is_finite()));
                let actions = legal_actions(&state, p);
                let (features, ids) = action_tensors_v3(&state, p, &actions);
                let (rows, _) = features.as_chunks::<ACTION_FEATURES_V3>();
                for (row, (action, &id)) in rows.iter().zip(actions.iter().zip(&ids)) {
                    assert!(row.iter().all(|x| x.is_finite()));
                    assert!(id >= 1 && (id as usize) < vocab);
                    let kind = match action {
                        Action::BuildCard { .. } => 0,
                        Action::BuildWonder { .. } => 1,
                        Action::Discard { .. } | Action::DiscardForFleet { .. } => 2,
                        Action::BuildBabelTile { .. } => 3,
                        Action::Choose(_) | Action::Leader(_) => {
                            unreachable!("the base game has no picks or leaders")
                        }
                    };
                    assert_eq!(row[..4].iter().sum::<f32>(), 1.0);
                    assert_eq!(row[kind], 1.0);
                }
                // Deterministic pick that varies by step, so builds and Wonders occur.
                if let Some(action) = actions.get(steps % actions.len().max(1)) {
                    joint.push(PlayerAction {
                        player: p,
                        action: action.clone(),
                    });
                }
            }
            advance(&mut state, &joint).expect("advance");
        }
    }
}
