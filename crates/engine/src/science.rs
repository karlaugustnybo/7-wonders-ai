//! Science scoring (spec: science valuation).
//!
//! Base-game science score is the sum of squares of the three symbol counts.
//! Wildcards (Scientists Guild, Babylon) are assigned optimally — because the
//! square increment is convex, brute force over the small wildcard budget is
//! exact and cheap.

use crate::state::ScienceState;

/// Optimal science score for a state with `wildcards` wildcards.
pub fn science_score(state: &ScienceState) -> i16 {
    let [a, b, c] = state.counts;
    let w = state.wildcards as i32;
    if w == 0 {
        return (a as i32 * a as i32 + b as i32 * b as i32 + c as i32 * c as i32) as i16;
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
            let score = na * na + nb * nb + nc * nc;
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
    fn squares_only() {
        assert_eq!(science_score(&st(0, 0, 0, 0)), 0);
        assert_eq!(science_score(&st(1, 0, 0, 0)), 1);
        assert_eq!(science_score(&st(2, 0, 0, 0)), 4);
        assert_eq!(science_score(&st(1, 1, 1, 0)), 3);
        assert_eq!(science_score(&st(3, 3, 3, 0)), 27);
    }

    #[test]
    fn wildcard_assigns_to_largest() {
        // 2,2,2 + 1 wildcard -> add to any (all equal) -> 3*3 + 2*2 + 2*2 = 21
        assert_eq!(science_score(&st(2, 2, 2, 1)), 9 + 4 + 4);
        // 3,1,0 + 1 wildcard -> add to 3 -> 16 + 1 + 0 = 17
        assert_eq!(science_score(&st(3, 1, 0, 1)), 17);
    }
}
