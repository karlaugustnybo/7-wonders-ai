//! Military conflict resolution (spec: military incentives).
//!
//! At the end of each age, every player compares shields with each neighbour.
//! Winning a comparison awards the age's victory token (+1 / +3 / +5); losing
//! awards a defeat token (-1); a tie awards nothing. Tokens accumulate across
//! the three ages and are scored at game end.

use crate::state::GameState;
use crate::types::{Age, Direction, PlayerId};

/// Pairs of seats that fought this Age, bit `a * 8 + b` for each order.
/// Two seats resolve at most one Military Conflict per Age (Armada FAQ), so
/// a Boarding between seats that already fought adds nothing.
pub type Fought = u64;

/// The bits of `fought` for the pair `a`, `b`.
pub fn pair(a: PlayerId, b: PlayerId) -> Fought {
    (1 << (a * 8 + b)) | (1 << (b * 8 + a))
}

/// Resolve military conflict at the end of `age`, mutating `state`.
/// Returns the pairs that fought.
pub fn resolve_conflict(state: &mut GameState, age: Age) -> Fought {
    let n = state.num_players() as u8;
    assert!(n <= 8, "a Fought mask holds 8 seats");
    let mut fought = 0;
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

    // Two participants face each other once, not on both sides (Cities
    // rulebook, "Diplomacy").
    let participants = exempt.iter().filter(|&&e| !e).count();
    let directions: &[Direction] = if participants == 2 {
        &[Direction::Left]
    } else {
        &[Direction::Left, Direction::Right]
    };

    // For each player, compare with each neighbor — but skip comparisons
    // involving exempt players.  When a player is exempt, their two neighbors
    // are considered adjacent and face each other.
    for p in 0..n {
        if exempt[p as usize] {
            continue;
        }
        for &dir in directions {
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
            fought |= pair(p, neighbor);
            let s = strengths[p as usize];
            let ns = strengths[neighbor as usize];
            if s > ns {
                gain_victory_token(state, p, age);
            } else if s < ns {
                gain_defeat_token(state, p, neighbor);
            }
        }
    }
    fought
}

/// `player` takes a military victory token of `age`. Nero pays 2 coins for
/// each one.
pub fn gain_victory_token(state: &mut GameState, player: PlayerId, age: Age) {
    let p = state.player_mut(player);
    p.victory_tokens[age.index()] += 1;
    p.gain_from_bank(p.coins_per_victory_token);
}

/// `player` lost a conflict against `winner` and takes a military defeat
/// token, or Tomyris hands it to the winner.
pub fn gain_defeat_token(state: &mut GameState, player: PlayerId, winner: PlayerId) {
    let taker = if state.player(player).deflects_defeats {
        winner
    } else {
        player
    };
    let p = state.player_mut(taker);
    p.defeat_tokens = p.defeat_tokens.saturating_add(1);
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
