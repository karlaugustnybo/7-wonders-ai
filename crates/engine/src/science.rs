//! Science scoring (spec: science valuation).
//!
//! Base-game science score is the sum of squares of the three symbol counts
//! **plus** 7 points for each complete set of all three different symbols.
//! Wildcards (Scientists Guild, Babylon) are assigned optimally — brute force
//! over the small wildcard budget is exact and cheap.

use crate::state::ScienceState;

/// Optimal science score for a state with `wildcards` wildcards.
pub fn science_score(state: &ScienceState) -> i16 {
    science_score_with_set_bonus(state, SET_BONUS)
}

/// Points per complete set of the three symbols.
const SET_BONUS: i32 = 7;

/// Science score when `masks` Cities masks may each copy one symbol from
/// `available`, the symbols on the neighbours' Green cards (each card copied
/// at most once), plus an extra `bonus` per set (Aristotle, else 0). Masks,
/// wildcards and the bonus are chosen jointly; masks are at most a handful,
/// so brute force is exact and cheap.
pub fn science_score_with_masks(
    state: &ScienceState,
    available: [u8; 3],
    masks: u8,
    bonus: i16,
) -> i16 {
    let set_bonus = SET_BONUS + bonus as i32;
    let mut best = science_score_with_set_bonus(state, set_bonus);
    if masks == 0 {
        return best;
    }
    for x in 0..=available[0].min(masks) {
        for y in 0..=available[1].min(masks - x) {
            let z = available[2].min(masks - x - y);
            let mut copied = state.clone();
            copied.counts[0] += x;
            copied.counts[1] += y;
            copied.counts[2] += z;
            best = best.max(science_score_with_set_bonus(&copied, set_bonus));
        }
    }
    best
}

fn science_score_with_set_bonus(state: &ScienceState, set_bonus: i32) -> i16 {
    let raw_score = |a: i32, b: i32, c: i32| a * a + b * b + c * c + set_bonus * a.min(b).min(c);
    let [a, b, c] = state.counts;
    let w = state.wildcards as i32;
    if w == 0 {
        return raw_score(a as i32, b as i32, c as i32) as i16;
    }
    // Brute force over distributing `w` wildcards among the 3 symbols.
    let mut best = i32::MIN;
    let wa = w;
    for x in 0..=wa {
        for y in 0..=(wa - x) {
            let z = wa - x - y;
            let na = a as i32 + x;
            let nb = b as i32 + y;
            let nc = c as i32 + z;
            let score = raw_score(na, nb, nc);
            if score > best {
                best = score;
            }
        }
    }
    best as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(a: u8, b: u8, c: u8, w: u8) -> ScienceState {
        ScienceState {
            counts: [a, b, c],
            wildcards: w,
        }
    }

    #[test]
    fn squares_plus_set_bonus() {
        // No symbols: 0.
        assert_eq!(science_score(&st(0, 0, 0, 0)), 0);
        // One symbol: 1² = 1, no set.
        assert_eq!(science_score(&st(1, 0, 0, 0)), 1);
        // Two of one symbol: 2² = 4, no set.
        assert_eq!(science_score(&st(2, 0, 0, 0)), 4);
        // One of each: 1² + 1² + 1² + 7·1 = 10.
        assert_eq!(science_score(&st(1, 1, 1, 0)), 3 + 7);
        // Three of each: 3²·3 + 7·3 = 27 + 21 = 48.
        assert_eq!(science_score(&st(3, 3, 3, 0)), 27 + 21);
    }

    #[test]
    fn wildcard_assigns_optimally() {
        // 2,2,2 + 1 wildcard → 3,2,2 = 9+4+4 + 7·2 = 29.
        assert_eq!(science_score(&st(2, 2, 2, 1)), 9 + 4 + 4 + 7 * 2);
        // 3,1,0 + 1 wildcard → adding to 3 gives 4²+1 = 17 (no set),
        //   adding to 1 gives 3²+2² = 13 (no set),
        //   adding to 0 gives 3²+1²+1² = 11 + 7·1 = 18 (one set!) — optimal.
        assert_eq!(science_score(&st(3, 1, 0, 1)), 3 * 3 + 1 + 1 + 7);
    }
}
