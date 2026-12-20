//! Deterministic, reproducible pseudo-random number generator.
//!
//! Every game must be reproducible from `(config, seed, policies)` alone
//! (spec section 2.2). We use a fast, well-mixed splitmix-based generator and
//! store its full state inside `GameState` so a game can be checkpointed and
//! resumed without any external RNG source.

/// A small, fast, deterministic PRNG (xoshiro256**-style mixed via splitmix64
/// seeding). All methods are pure functions of `self.state`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RngState {
    s: [u64; 4],
}

impl RngState {
    /// Seed from a single `u64`, using splitmix64 to fill the four words.
    pub fn from_seed(seed: u64) -> RngState {
        let mut z = seed;
        let mut state = [0u64; 4];
        for slot in &mut state {
            z = z.wrapping_add(0x9E3779B97F4A7C15);
            let mut t = z;
            t = (t ^ (t >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            t = (t ^ (t >> 27)).wrapping_mul(0x94D049BB133111EB);
            t = t ^ (t >> 31);
            *slot = t;
        }
        RngState { s: state }
    }

    /// Generate the next 64-bit value.
    /// The generator's four state words, for engines that must continue
    /// the same stream (the GPU engine's exports).
    pub fn words(&self) -> [u64; 4] {
        self.s
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1]
            .wrapping_mul(5)
            .rotate_left(7)
            .wrapping_mul(0x9E3779B97F4A7C15);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform `usize` in `0..n` (n must be > 0). Lemire's unbiased
    /// rejection method, using the full 64-bit output (NOT a reduced-width x,
    /// which would make `x*n < 2^64` and force the high word to 0).
    pub fn range(&mut self, n: usize) -> usize {
        debug_assert!(n > 0, "RngState::range called with n == 0");
        if n == 1 {
            return 0;
        }
        let mut x = self.next_u64();
        let mut m = (x as u128) * (n as u128);
        let mut l = m as u64;
        if l < n as u64 {
            // The low 64 bits of m are < n only when the high word would be
            // biased; reject and resample.
            let threshold = (0u64.wrapping_sub(n as u64)) % (n as u64);
            while l < threshold {
                x = self.next_u64();
                m = (x as u128) * (n as u128);
                l = m as u64;
            }
        }
        (m >> 64) as usize
    }

    /// Shuffle a slice in place with the Fisher–Yates algorithm.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        let len = slice.len();
        if len < 2 {
            return;
        }
        for i in (1..len).rev() {
            let j = self.range(i + 1);
            slice.swap(i, j);
        }
    }

    /// Pick one element uniformly from a non-empty slice.
    pub fn pick<T: Copy>(&mut self, slice: &[T]) -> T {
        slice[self.range(slice.len())]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn different_seeds_give_different_streams() {
        let a = RngState::from_seed(1).next_u64();
        let b = RngState::from_seed(2).next_u64();
        assert_ne!(a, b);
    }

    #[test]
    fn range_covers_the_interval() {
        // A working `range(n)` must return values across `0..n`, not always 0.
        let mut rng = RngState::from_seed(0xC0FFEE);
        let mut seen = vec![false; 7];
        for _ in 0..4000 {
            seen[rng.range(7)] = true;
        }
        assert!(
            seen.iter().all(|s| *s),
            "range(7) never produced some value: {:?}",
            seen
        );
    }

    #[test]
    fn range_returns_nonzero() {
        // Regression: a previous broken implementation always returned 0.
        let mut rng = RngState::from_seed(42);
        let mut any_nonzero = false;
        for _ in 0..100 {
            if rng.range(13) != 0 {
                any_nonzero = true;
                break;
            }
        }
        assert!(any_nonzero, "range(13) only ever returned 0");
    }

    #[test]
    fn shuffle_changes_order() {
        let mut rng = RngState::from_seed(7);
        let v: Vec<u32> = (0..20).collect();
        let before = v.clone();
        let mut w = v;
        rng.shuffle(&mut w);
        assert_ne!(w, before);
        let mut b = before;
        b.sort();
        let mut a = w;
        a.sort();
        assert_eq!(a, b);
    }
}
