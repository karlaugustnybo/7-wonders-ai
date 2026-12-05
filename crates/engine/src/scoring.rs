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
use crate::state::GameState;
use crate::types::PlayerId;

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
    for i in 0..p.wonder_stages.built() as usize {
        for eff in &wonder.stage(i).unwrap().effects {
            if let crate::effects::Effect::VictoryPoints(n) = eff {
                wonder_vp += n;
            }
        }
    }
    let civilian = p.flat_vp - wonder_vp;

    let military = p.military_tokens;
    let treasury = (p.coins / 3) as i16;

    // Science: base score plus mask symbols (Cities: copy a science symbol
    // from a neighbor's green card).
    let mut science = crate::science::science_score(&p.science);
    if p.mask_symbols > 0 {
        science += mask_science_bonus(state, player, p.mask_symbols);
    }

    // Pending PointsPer effects (commercial yellow + purple guilds).
    let mut commercial = 0i16;
    let guild = 0i16;
    for eff in &p.pending_vp_effects {
        let v = points_per_value(state, player, eff);
        if matches!(
            eff,
            crate::effects::Effect::PointsPer { .. }
                | crate::effects::Effect::VictoryPointsIfWonderComplete(_)
        ) {
            commercial += v;
        }
    }

    // Leader end-game VP effects (Phase 17).
    let leader = leader_score(state, player);

    // Cities: debt token penalties (Phase 18).
    let debt = -(p.debt_tokens_1 as i16) - 5 * (p.debt_tokens_5 as i16);

    // Armada: naval conflict tokens.
    let naval = p.naval_tokens;

    // Cities: coins-per-black-card VP (Darius leader — already handled via
    // leader_score, but Cities-specific guilds/shadows/mourners use
    // PointsPer effects already counted in commercial).
    let cities = 0i16;

    // Edifice: rewards are applied immediately (to flat_vp, coins, etc.);
    // penalties are applied via debt tokens (counted in `debt`). The edifice
    // breakdown field is reserved for future per-edifice VP tracking.
    let edifice = 0i16;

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
        edifice,
        babel,
    }
}

/// Compute the science bonus from mask symbols (Cities expansion).
/// Each mask copies a science symbol from a neighbor's green card.
/// We greedily pick the most beneficial symbol.
fn mask_science_bonus(state: &GameState, player: PlayerId, masks: u8) -> i16 {
    let left = state.left(player);
    let right = state.right(player);
    // Collect all science symbols available in neighbors' green cards.
    let mut available: Vec<crate::types::ScienceSymbol> = Vec::new();
    for neighbor in [left, right] {
        let np = state.player(neighbor);
        for card_id in np.built_cards.iter() {
            let def = state.card_def(card_id);
            if def.color == crate::types::CardColor::Green {
                for eff in &def.effects {
                    if let crate::effects::Effect::Science(sym) = eff {
                        available.push(*sym);
                    }
                }
            }
        }
    }
    if available.is_empty() {
        return 0;
    }
    // Greedily assign masks to maximize the score increment.
    let p = state.player(player);
    let mut counts = p.science.counts;
    let mut total_bonus = 0i16;
    for _ in 0..masks {
        let mut best_sym = None;
        let mut best_gain = 0i16;
        for &sym in &available {
            let sym_idx = sym.index();
            let before =
                crate::science::raw_score(counts[0] as i32, counts[1] as i32, counts[2] as i32);
            counts[sym_idx] += 1;
            let after =
                crate::science::raw_score(counts[0] as i32, counts[1] as i32, counts[2] as i32);
            counts[sym_idx] -= 1;
            let gain = (after - before) as i16;
            if gain > best_gain {
                best_gain = gain;
                best_sym = Some(sym);
            }
        }
        if let Some(sym) = best_sym {
            counts[sym.index()] += 1;
            total_bonus += best_gain;
        }
    }
    total_bonus
}

/// Compute the total VP from a player's recruited leaders' end-game effects.
fn leader_score(state: &GameState, player: PlayerId) -> i16 {
    let p = state.player(player);
    let mut total = 0i16;
    for &leader_id in &p.recruited_leaders {
        let def = state.leader_def(leader_id);
        match &def.effect {
            crate::leaders::LeaderEffect::VpPerWonderStage(n) => {
                total += n * p.wonder_stages.built() as i16;
            }
            crate::leaders::LeaderEffect::VpBonusPerVictoryToken(n) => {
                total += n * p.victory_token_count as i16;
            }
            crate::leaders::LeaderEffect::VpBonusPerScienceSet(n) => {
                let [a, b, c] = p.science.counts;
                let sets = a.min(b).min(c) as i16;
                total += n * sets;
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

/// Compute the placement rank (1 = best) for each player, with ties getting the
/// same rank (standard competition ranking).
pub fn final_ranks(state: &GameState) -> Vec<u8> {
    let n = state.num_players();
    let scores: Vec<i16> = (0..n as u8).map(|p| final_score(state, p)).collect();
    let mut ranks = vec![0u8; n];
    for i in 0..n {
        let mut rank = 1u8;
        for (j, &s) in scores.iter().enumerate() {
            if i == j {
                continue;
            }
            if s > scores[i] {
                rank += 1;
            }
        }
        ranks[i] = rank;
    }
    ranks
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
            edifice: 0,
            babel: 0,
        };
        assert_eq!(b.total(), 30);
    }
}
