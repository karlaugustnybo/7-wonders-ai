//! Final scoring (spec section "all scoring").
//!
//! A player's final score sums:
//!
//! - civilian VPs (blue cards, flat wonder VPs, flat VP effects),
//! - military tokens (accumulated across the three conflicts),
//! - treasury: 1 VP per 3 coins,
//! - science: sum of squares of symbol counts plus 7 per complete set
//!   (wildcards assigned optimally),
//! - commercial/guild conditional VPs (`PointsPer` effects, scored against the
//!   final table state).
//!
//! The breakdown is returned alongside the total so it can feed interpretability
//! telemetry (spec section 2.5).

use crate::apply::points_per_value;
use crate::science::SymbolPowers;
use crate::state::GameState;
use crate::types::{LeaderId, PlayerId};

/// Per-category score breakdown for one player.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScoreBreakdown {
    pub civilian: i16,
    pub military: i16,
    pub treasury: i16,
    pub science: i16,
    pub commercial: i16,
    pub guild: i16,
    pub wonder: i16,
    pub leader: i16,
    pub debt: i16,
    pub cities: i16,
    pub naval: i16,
    /// Armada Island cards.
    pub islands: i16,
    pub edifice: i16,
    pub babel: i16,
}

impl ScoreBreakdown {
    pub fn total(&self) -> i16 {
        self.civilian
            + self.military
            + self.treasury
            + self.science
            + self.commercial
            + self.guild
            + self.wonder
            + self.leader
            + self.debt
            + self.cities
            + self.naval
            + self.islands
            + self.edifice
            + self.babel
    }
}

/// Compute the full score breakdown for `player` at game end.
pub fn score_breakdown(state: &GameState, player: PlayerId) -> ScoreBreakdown {
    let p = state.player(player);

    // Civilian: flat VPs from blue cards and flat VP effects (stored in
    // `flat_vp`). This already includes flat wonder VPs (VictoryPoints on
    // wonder stages), so split wonder VPs out for the breakdown by recomputing
    // the wonder-stage flat VPs separately.
    let mut wonder_vp = 0i16;
    let wonder = state.wonder_def(p.wonder);
    for stage in p.wonder_stages.built_stages() {
        for eff in wonder.stage_effects(stage as usize, p.wonder_stages.option(stage)) {
            if let crate::effects::Effect::VictoryPoints(n) = eff {
                wonder_vp += n;
            }
        }
    }
    // Armada: the Blue fleet scores on the civilian line.
    let civilian = p.flat_vp - wonder_vp + p.armada.blue_points();

    let military = p.military_points();
    let treasury = (p.coins / 3) as i16;

    // Science, with Cities masks copying neighbours' symbols.
    let science = science_score(state, player, 0, SymbolPowers::default());

    // End-game card effects (Yellow and Purple cards, Cities and Armada).
    let commercial = p
        .pending_vp_effects
        .iter()
        .map(|eff| points_per_value(state, player, eff))
        .sum();
    let guild = 0i16;

    // Leader end-game VP effects (Phase 17).
    let leader = leader_score(state, player, &p.recruited_leaders);

    // Cities: debt token penalties (Phase 18).
    let debt = -(p.debt_tokens_1 as i16) - 5 * (p.debt_tokens_5 as i16);

    // Armada: naval conflict tokens and the points of Island cards.
    let naval = p.armada.naval_points;
    let islands = p
        .armada
        .islands
        .iter()
        .flat_map(|&id| &state.cards.islands[id as usize].effects)
        .filter(|eff| crate::armada::is_island_points(eff))
        .map(|eff| match eff {
            crate::effects::Effect::VictoryPoints(n) => *n,
            other => points_per_value(state, player, other),
        })
        .sum();

    // Cities card and guild points (Secret Network, victory-token cards,
    // Mourners and Shadow Guilds) are end-game effects counted in
    // commercial above.
    let cities = 0i16;

    // Edifice: scoring rewards, minus the Edifice Debt tokens.
    let rewards: i16 = p
        .edifice
        .scoring
        .iter()
        .map(|eff| match eff {
            crate::effects::Effect::VictoryPoints(n) => *n,
            other => points_per_value(state, player, other),
        })
        .sum();
    let debts: i16 = (0..3)
        .map(|age| i16::from(p.edifice.debts[age]) * crate::edifice::DEBT_POINTS[age])
        .sum();
    let edifice = rewards - debts;

    // Babel: end-game VP for Babel tiles built by the player.
    // 1 tile = 2 VP, 2 tiles = 5 VP, 3+ tiles = 10 VP.
    let babel = match p.babel_tiles_built {
        0 => 0,
        1 => 2,
        2 => 5,
        _ => 10,
    };

    ScoreBreakdown {
        civilian,
        military,
        treasury,
        science,
        commercial,
        guild,
        wonder: wonder_vp,
        leader,
        debt,
        cities,
        naval,
        islands,
        edifice,
        babel,
    }
}

/// Science score of `player` with an extra `bonus` per complete set
/// (Aristotle) and the symbol `powers` of Expert leaders, including the
/// symbols their masks copy and the Armada symbols that copy the one they own
/// most (the best one on a tie).
fn science_score(state: &GameState, player: PlayerId, bonus: i16, powers: SymbolPowers) -> i16 {
    let p = state.player(player);
    let available = if p.mask_symbols == 0 {
        [0; 3]
    } else {
        mask_symbols_available(state, player)
    };
    let copies = p.armada.science_most_owned;
    if copies == 0 {
        return crate::science::science_score_with_masks(
            &p.science,
            available,
            p.mask_symbols,
            bonus,
            powers,
        );
    }
    let most = *p.science.counts.iter().max().expect("three symbols");
    (0..3)
        .filter(|&symbol| p.science.counts[symbol] == most)
        .map(|symbol| {
            let mut science = p.science.clone();
            science.counts[symbol] += copies;
            crate::science::science_score_with_masks(
                &science,
                available,
                p.mask_symbols,
                bonus,
                powers,
            )
        })
        .max()
        .expect("some symbol is owned most")
}

/// Symbols on the Green cards in `player`'s neighbours' cities, per symbol.
/// Each card can be copied once per neighbour.
fn mask_symbols_available(state: &GameState, player: PlayerId) -> [u8; 3] {
    let mut available = [0u8; 3];
    for neighbour in [state.left(player), state.right(player)] {
        for card_id in state.player(neighbour).built_cards.iter() {
            let def = state.card_def(card_id);
            if def.color != crate::types::CardColor::Green {
                continue;
            }
            for eff in &def.effects {
                if let crate::effects::Effect::Science(symbol) = eff {
                    available[symbol.index()] += 1;
                }
            }
        }
    }
    available
}

/// What recruiting `leader` would add to `player`'s score if the game ended
/// now: its end-game effect only, not coins, symbols or flat points.
pub fn leader_points_now(state: &GameState, player: PlayerId, leader: LeaderId) -> i16 {
    let held = &state.player(player).recruited_leaders;
    let mut with: Vec<LeaderId> = held.iter().copied().filter(|&l| l != leader).collect();
    let without = leader_score(state, player, &with);
    with.push(leader);
    leader_score(state, player, &with) - without
}

/// The total VP of `player`'s end-game leader effects, were `recruited` the
/// leaders face up in their city.
fn leader_score(state: &GameState, player: PlayerId, recruited: &[LeaderId]) -> i16 {
    let p = state.player(player);
    let mut total = 0i16;
    let mut set_bonus = 0i16;
    let mut powers = SymbolPowers::default();
    // More than each neighbour, compared separately.
    let leads = |count: &dyn Fn(PlayerId) -> i16| {
        [state.left(player), state.right(player)]
            .into_iter()
            .all(|neighbour| count(player) > count(neighbour))
    };
    for &leader_id in recruited {
        let def = state.leader_def(leader_id);
        match &def.effect {
            crate::leaders::LeaderEffect::VpPerWonderStage(n) => {
                total += n * p.wonder_stages.built() as i16;
            }
            crate::leaders::LeaderEffect::VpBonusPerVictoryToken(n) => {
                total += n * p.victory_token_count() as i16;
            }
            crate::leaders::LeaderEffect::VpBonusPerScienceSet(n) => set_bonus += n,
            crate::leaders::LeaderEffect::ScienceSwap => powers.swaps += 1,
            crate::leaders::LeaderEffect::ScienceMostOwned => powers.most_owned += 1,
            crate::leaders::LeaderEffect::VpWithoutDefeats(n) => {
                total += if p.defeat_tokens == 0 { *n } else { 0 };
            }
            // Entombed leaders lie face down.
            crate::leaders::LeaderEffect::VpIfOnlyLeader(n) => {
                total += if recruited.len() == 1 { *n } else { 0 };
            }
            crate::leaders::LeaderEffect::VpPerTokenPair => {
                let [one, three, five] = p.victory_tokens.map(|held| i16::from(held / 2));
                total += one + 3 * three + 5 * five;
            }
            crate::leaders::LeaderEffect::VpIfRichest(n) => {
                let coins = |seat| state.player(seat).coins as i16;
                total += if leads(&coins) { *n } else { 0 };
            }
            crate::leaders::LeaderEffect::VpIfMostCards { category, points } => {
                let cards = |seat| crate::apply::count_category(state, seat, *category);
                total += if leads(&cards) { *points } else { 0 };
            }
            crate::leaders::LeaderEffect::VpPerCardSet {
                categories,
                multiplier,
            } => {
                let min_count = categories
                    .iter()
                    .map(|&cat| crate::apply::count_category(state, player, cat))
                    .min()
                    .unwrap_or(0);
                total += multiplier * min_count;
            }
            crate::leaders::LeaderEffect::VpPerCard {
                category,
                multiplier,
            } => {
                let count = crate::apply::count_category(state, player, *category);
                total += multiplier * count;
            }
            crate::leaders::LeaderEffect::VpPerThreeCoins(n) => {
                total += n * (p.coins / 3) as i16;
            }
            // FlatVp and immediate effects are already applied to flat_vp
            // during recruitment; don't double-count.
            _ => {}
        }
    }
    // The leaders' share of a joint optimum: wildcards may score more as sets
    // once each set is worth extra, or a symbol can be swapped.
    if set_bonus > 0 || powers != SymbolPowers::default() {
        total += science_score(state, player, set_bonus, powers)
            - science_score(state, player, 0, SymbolPowers::default());
    }
    // Abu Simbel: entombed leaders score double their cost.
    for &leader_id in &p.entombed_leaders {
        total += state.leader_def(leader_id).cost.entomb_points();
    }
    total
}

/// Final total score for `player`.
pub fn final_score(state: &GameState, player: PlayerId) -> i16 {
    score_breakdown(state, player).total()
}

/// Final rewards (total scores) for every player, or `None` if the game is not
/// over. This is the engine API entry point named in spec section 11.
pub fn final_rewards(state: &GameState) -> Option<Vec<f32>> {
    if !matches!(state.phase, crate::state::GamePhase::GameOver) {
        return None;
    }
    Some(
        (0..state.num_players() as u8)
            .map(|p| final_score(state, p) as f32)
            .collect(),
    )
}

/// Compute the placement rank (1 = best) for each player. A points tie goes
/// to the player with more coins; players still tied share the rank
/// (standard competition ranking). Rulebook, "End of the game".
pub fn final_ranks(state: &GameState) -> Vec<u8> {
    let n = state.num_players();
    let keys: Vec<(i16, u16)> = (0..n as u8)
        .map(|p| (final_score(state, p), state.player(p).coins))
        .collect();
    keys.iter()
        .map(|key| 1 + keys.iter().filter(|other| *other > key).count() as u8)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breakdown_totals() {
        let b = ScoreBreakdown {
            civilian: 5,
            military: 3,
            treasury: 2,
            science: 10,
            commercial: 4,
            guild: 0,
            wonder: 6,
            leader: 0,
            debt: 0,
            cities: 0,
            naval: 0,
            islands: 0,
            edifice: 0,
            babel: 0,
        };
        assert_eq!(b.total(), 30);
    }
}
