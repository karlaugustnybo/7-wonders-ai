//! `canonical_payments` over whole real games: each play survives exactly
//! once, at its cheapest price, paying the neighbour ahead on points on ties.

use content::BaseContent;
use engine::actions::{Action, PlayerAction, canonical_payments, legal_actions};
use engine::payment::PaymentPlan;
use engine::rules::{advance, setup};
use engine::scoring::final_score;
use engine::state::{GameConfig, GamePhase};
use engine::types::Seed;

/// The action with its payment zeroed, as `canonical_payments` groups them.
fn play(action: &Action) -> (Action, Option<PaymentPlan>) {
    let mut play = action.clone();
    let plan = match &mut play {
        Action::BuildCard { payment, .. } | Action::BuildWonder { payment, .. } => {
            Some(std::mem::replace(payment, PaymentPlan::free()))
        }
        _ => None,
    };
    (play, plan)
}

#[test]
fn keeps_one_cheapest_payment_per_play() {
    let mut ties_checked = 0;
    for players in [3u8, 5, 7] {
        for seed in 0..6u64 {
            let content = BaseContent::build();
            let mut state = setup(
                GameConfig::standard(players),
                content.cards,
                content.wonders,
                Seed(seed),
            )
            .expect("setup");
            let mut steps = 0;
            while !matches!(state.phase, GamePhase::GameOver) {
                steps += 1;
                assert!(steps < 200, "game did not finish");
                let mut joint = Vec::new();
                for p in 0..players {
                    let full = legal_actions(&state, p);
                    let mut kept = full.clone();
                    canonical_payments(&state, p, &mut kept);
                    assert_eq!(full.is_empty(), kept.is_empty());

                    // Every kept action is legal, in the original order.
                    let mut cursor = 0;
                    for action in &kept {
                        let at = full[cursor..].iter().position(|a| a == action);
                        cursor += at.expect("kept action is legal, in order") + 1;
                    }
                    // Each play appears exactly once.
                    let mut plays: Vec<Action> = full.iter().map(|a| play(a).0).collect();
                    plays.sort_by_key(|a| format!("{a:?}"));
                    plays.dedup();
                    assert_eq!(plays.len(), kept.len(), "one action per play");

                    let left = state.left(p);
                    let right = state.right(p);
                    let left_ahead = final_score(&state, left) > final_score(&state, right);
                    for action in &kept {
                        let (key, Some(plan)) = play(action) else {
                            continue;
                        };
                        let others: Vec<PaymentPlan> = full
                            .iter()
                            .filter_map(|a| match play(a) {
                                (k, Some(other)) if k == key => Some(other),
                                _ => None,
                            })
                            .collect();
                        let cheapest = others.iter().map(|o| o.coins).min().unwrap();
                        assert_eq!(plan.coins, cheapest, "kept the cheapest payment");
                        let to_leader = |o: &PaymentPlan| {
                            if left_ahead {
                                o.coins_left
                            } else {
                                o.coins_right
                            }
                        };
                        let tied: Vec<&PaymentPlan> =
                            others.iter().filter(|o| o.coins == cheapest).collect();
                        if tied.iter().any(|o| to_leader(o) != to_leader(&plan)) {
                            ties_checked += 1;
                        }
                        assert!(
                            tied.iter().all(|o| to_leader(o) <= to_leader(&plan)),
                            "on a cost tie, the neighbour ahead gets the most"
                        );
                    }
                    if let Some(action) = kept.get(steps % kept.len().max(1)) {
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
    assert!(
        ties_checked > 0,
        "the games should include split-payment ties"
    );
}
