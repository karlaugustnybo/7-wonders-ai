//! Military conflict resolution (spec: military incentives).
//!
//! At the end of each age, every player compares shields with each neighbour.
//! Winning a comparison awards the age's victory token (+1 / +3 / +5); losing
//! awards a defeat token (-1); a tie awards nothing. Tokens accumulate across
//! the three ages and are scored at game end.

use crate::state::GameState;
use crate::types::{Age, Direction};

/// Resolve military conflict at the end of `age`, mutating `state`.
pub fn resolve_conflict(state: &mut GameState, age: Age) {
    let n = state.num_players() as u8;
    let victory = age.victory_token();
    let defeat: i16 = -1;

    // Snapshot strengths so all comparisons use the pre-conflict state.
    let strengths: Vec<i16> = (0..n).map(|i| state.player(i).shields()).collect();

    // Determine which players are diplomatically exempt (have diplomacy tokens).
    let exempt: Vec<bool> = (0..n)
        .map(|i| state.player(i).diplomacy_tokens > 0)
        .collect();

    // Players with diplomacy tokens must use one and skip the conflict.
    for p in 0..n {
        if exempt[p as usize] {
            state.player_mut(p).diplomacy_tokens -= 1;
        }
    }

    // For each player, compare with each neighbor — but skip comparisons
    // involving exempt players.  When a player is exempt, their two neighbors
    // are considered adjacent and face each other.
    for p in 0..n {
        if exempt[p as usize] {
            continue;
        }
        for dir in [Direction::Left, Direction::Right] {
            let mut neighbor = state.neighbor(p, dir);
            // If the immediate neighbor is exempt, find the next non-exempt
            // player in that direction (the neighbor's neighbor).
            while exempt[neighbor as usize] {
                neighbor = state.neighbor(neighbor, dir);
                if neighbor == p {
                    // Wrapped around — no opponent found.
                    break;
                }
            }
            if neighbor == p || exempt[neighbor as usize] {
                // No valid opponent (everyone in this direction is exempt).
                continue;
            }
            let s = strengths[p as usize];
            let ns = strengths[neighbor as usize];
            let delta = if s > ns {
                state.player_mut(p).victory_token_count += 1;
                victory
            } else if s < ns {
                defeat
            } else {
                0
            };
            state.player_mut(p).military_tokens += delta;
        }
    }
}

/// Resolve naval conflict at the end of `age` (Armada expansion).
///
/// Naval combat is global (all players compared), not bilateral like military.
/// Token values by age and rank:
/// - Age I: weakest=-1, strongest=+3, 2nd=+1
/// - Age II: weakest=-2, strongest=+5, 2nd=+3
/// - Age III: weakest=-3, strongest=+7, 2nd=+5, 3rd=+3
pub fn resolve_naval_conflict(state: &mut GameState, age: Age) {
    let n = state.num_players() as u8;
    if n < 3 {
        return;
    }

    // Compute naval strength for each player.
    let strengths: Vec<i16> = (0..n)
        .map(|p| {
            let player = state.player(p);
            // Naval shields from red fleet position (simplified: position value = shields)
            let red_shields = player.fleet_positions[0] as i16;
            // Bonus from cards/islands
            let card_bonus = player.naval_shields_bonus;
            // Yellow fleet last space bonus (2 if at position 6)
            let yellow_bonus = if player.fleet_positions[1] == 6 { 2 } else { 0 };
            // Blue fleet last space bonus (1 if at position 6)
            let blue_bonus = if player.fleet_positions[2] == 6 { 1 } else { 0 };
            red_shields + card_bonus + yellow_bonus + blue_bonus
        })
        .collect();

    // Rank players by naval strength.
    let mut ranked: Vec<(u8, i16)> = (0..n).map(|p| (p, strengths[p as usize])).collect();
    ranked.sort_by_key(|a| std::cmp::Reverse(a.1)); // strongest first

    // Token values by age.
    let (weakest, strongest, second, third) = match age {
        Age::I => (-1i16, 3i16, 1i16, 0i16),
        Age::II => (-2i16, 5i16, 3i16, 0i16),
        Age::III => (-3i16, 7i16, 5i16, 3i16),
    };

    // Distribute tokens based on rank.
    // Weakest: the last-place player(s) get the defeat token.
    // Strongest: first-place gets the victory token.
    // 2nd strongest: gets second token.
    // 3rd strongest (Age III only): gets third token.

    let min_strength = *ranked.last().map(|(_, s)| s).unwrap_or(&0);
    let max_strength = ranked[0].1;

    // Find all players at each rank.
    let strongest_players: Vec<u8> = ranked
        .iter()
        .filter(|(_, s)| *s == max_strength)
        .map(|(p, _)| *p)
        .collect();
    let weakest_players: Vec<u8> = ranked
        .iter()
        .filter(|(_, s)| *s == min_strength)
        .map(|(p, _)| *p)
        .collect();

    // Weakest: all tied weakest get defeat token.
    for &p in &weakest_players {
        state.player_mut(p).naval_tokens += weakest;
    }

    // Strongest: if tie for strongest, all get second-place reward instead.
    if strongest_players.len() > 1 {
        for &p in &strongest_players {
            state.player_mut(p).naval_tokens += second;
        }
    } else if !strongest_players.is_empty() {
        state.player_mut(strongest_players[0]).naval_tokens += strongest;

        // 2nd strongest: players with strength < max, find the next rank.
        let second_strength = ranked
            .iter()
            .filter(|(_, s)| *s < max_strength)
            .map(|(_, s)| *s)
            .max()
            .unwrap_or(i16::MIN);

        if second_strength > i16::MIN {
            let second_players: Vec<u8> = ranked
                .iter()
                .filter(|(_, s)| *s == second_strength)
                .map(|(p, _)| *p)
                .collect();

            if second_players.len() == 1 {
                state.player_mut(second_players[0]).naval_tokens += second;

                // 3rd strongest (Age III only).
                if age == Age::III {
                    let third_strength = ranked
                        .iter()
                        .filter(|(_, s)| *s < second_strength)
                        .map(|(_, s)| *s)
                        .max()
                        .unwrap_or(i16::MIN);

                    if third_strength > i16::MIN {
                        let third_players: Vec<u8> = ranked
                            .iter()
                            .filter(|(_, s)| *s == third_strength)
                            .map(|(p, _)| *p)
                            .collect();
                        if third_players.len() == 1 {
                            state.player_mut(third_players[0]).naval_tokens += third;
                        }
                    }
                }
            } else {
                // Tie for 2nd: in Age III, they get 3 only if exactly one strongest.
                if age == Age::III && strongest_players.len() == 1 {
                    for &p in &second_players {
                        state.player_mut(p).naval_tokens += third;
                    }
                }
            }
        }
    }

    // Resolve boarding conflicts (extra military conflicts with 2-seats-away players).
    for p in 0..n {
        let targets = std::mem::take(&mut state.player_mut(p).boarding_targets);
        for target in targets {
            let s = state.player(p).shields();
            let ts = state.player(target).shields();
            let victory = age.victory_token();
            let defeat: i16 = -1;
            let delta = if s > ts {
                victory
            } else if s < ts {
                defeat
            } else {
                0
            };
            state.player_mut(p).military_tokens += delta;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_values() {
        assert_eq!(Age::I.victory_token(), 1);
        assert_eq!(Age::II.victory_token(), 3);
        assert_eq!(Age::III.victory_token(), 5);
    }
}
