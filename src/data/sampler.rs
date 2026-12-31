//! L7' — deterministic samplers: the index order of one epoch.
//!
//! A sampler is a pure function of `(len, epoch)` and its seed: the same three values
//! always give the same order, on any machine and in any process. There is no global
//! RNG state and no dependence on the wall clock.
//!
//! The RNG is splitmix64 (Steele, Lea & Flood 2014): a 64-bit counter, fixed constants,
//! no floating point, so the stream is identical everywhere. `below(n)` uses rejection
//! sampling so the result is exactly uniform over `0..n` (no modulo bias).
//!
//! See `docs/DATA_CONTRACT.md` §3.

use crate::core::{Error, Result};

/// The splitmix64 generator. Deterministic, seedable, no global state.
#[derive(Clone, Debug)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// A generator seeded with `seed`.
    pub fn new(seed: u64) -> SplitMix64 {
        SplitMix64 { state: seed }
    }

    /// The next 64-bit value of the stream.
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// A uniform value in `0..n` (rejection sampling, so exactly uniform).
    /// `n == 0` returns 0; callers that must reject a zero bound validate it themselves.
    pub fn below(&mut self, n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        let n = n as u64;
        let zone = u64::MAX - (u64::MAX % n);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % n) as usize;
            }
        }
    }
}

/// The seed of one epoch: a pure function of the sampler seed and the epoch number, so
/// epoch `k` never depends on how many epochs ran before it.
pub fn epoch_seed(seed: u64, epoch: usize) -> u64 {
    let mut rng = SplitMix64::new(seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    rng.next_u64()
}

/// The index order of one epoch.
///
/// `order(len, epoch)` must return a permutation of `0..len`; `seed()` and `name()` are
/// recorded in the provenance record so a run can be reproduced.
pub trait Sampler {
    /// The permutation of `0..len` used for `epoch`.
    fn order(&self, len: usize, epoch: usize) -> Result<Vec<usize>>;
    /// The seed this sampler was built with (0 for the sequential sampler).
    fn seed(&self) -> u64;
    /// The stable lowercase sampler name used in the provenance record.
    fn name(&self) -> &'static str;
}

/// `0, 1, 2, ...` — the identity order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sequential;

impl Sequential {
    /// A sequential sampler.
    pub fn new() -> Sequential {
        Sequential
    }
}

impl Sampler for Sequential {
    fn order(&self, len: usize, _epoch: usize) -> Result<Vec<usize>> {
        Ok((0..len).collect())
    }
    fn seed(&self) -> u64 {
        0
    }
    fn name(&self) -> &'static str {
        "sequential"
    }
}

/// A seeded shuffle: a fresh permutation of `0..len` for every epoch, a pure function of
/// `(seed, epoch)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shuffled {
    seed: u64,
}

impl Shuffled {
    /// A shuffled sampler with an explicit seed.
    pub fn new(seed: u64) -> Shuffled {
        Shuffled { seed }
    }
}

impl Sampler for Shuffled {
    fn order(&self, len: usize, epoch: usize) -> Result<Vec<usize>> {
        let mut order: Vec<usize> = (0..len).collect();
        let mut rng = SplitMix64::new(epoch_seed(self.seed, epoch));
        // Fisher-Yates: for i from len-1 down to 1, swap i with a uniform j in 0..=i.
        let mut i = len;
        while i > 1 {
            i -= 1;
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        Ok(order)
    }
    fn seed(&self) -> u64 {
        self.seed
    }
    fn name(&self) -> &'static str {
        "shuffled"
    }
}

/// Check that `order` is a permutation of `0..len` (used by the loader before it trusts
/// a sampler, so a bad custom sampler is an error instead of a duplicated batch row).
pub fn validate_order(order: &[usize], len: usize) -> Result<()> {
    if order.len() != len {
        return Err(Error::State(format!(
            "sampler returned {} indices for a dataset of {len} items",
            order.len()
        )));
    }
    let mut seen = vec![false; len];
    for &i in order {
        if i >= len {
            return Err(Error::State(format!(
                "sampler index {i} is outside 0..{len}"
            )));
        }
        if seen[i] {
            return Err(Error::State(format!(
                "sampler index {i} appears more than once"
            )));
        }
        seen[i] = true;
    }
    Ok(())
}
