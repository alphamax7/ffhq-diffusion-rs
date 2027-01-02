//! R2 — a fast non-cryptographic hasher for the exact-search maps.
//!
//! The breadth-first oracles of the R2 domains keep hundreds of thousands of small states
//! in `HashMap`s keyed by the state itself (`StateD`, `Seq`, blocks-world `State`, …).
//! The standard `SipHash` is a cryptographic hash and is a measurable part of every
//! expansion; FNV-1a is much cheaper on these short keys. It changes only the *order* in
//! which the maps iterate — the values and therefore every result, digest and split stay
//! exactly the same (no R2 oracle iterates a map to produce an output; the ones that do
//! iterate sort first).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

/// FNV-1a, 64-bit.
pub struct Fnv1a(u64);

impl Default for Fnv1a {
    fn default() -> Self {
        Fnv1a(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for Fnv1a {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for b in bytes {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.0 = h;
    }
}

/// A `HashMap` with the FNV-1a hasher.
pub type FnvMap<K, V> = HashMap<K, V, BuildHasherDefault<Fnv1a>>;
/// A `HashSet` with the FNV-1a hasher.
pub type FnvSet<K> = HashSet<K, BuildHasherDefault<Fnv1a>>;

#[cfg(test)]
mod tests {
    use super::*;
    use std::hash::{Hash, Hasher as _};

    #[test]
    fn fnv_is_deterministic_and_spread() {
        let mut a = Fnv1a::default();
        "hello".hash(&mut a);
        let mut b = Fnv1a::default();
        "hello".hash(&mut b);
        assert_eq!(a.finish(), b.finish());
        let mut c = Fnv1a::default();
        "hellp".hash(&mut c);
        assert_ne!(a.finish(), c.finish());
        let mut m: FnvMap<u32, u32> = FnvMap::default();
        for i in 0..1000u32 {
            m.insert(i, i * 2);
        }
        assert_eq!(m.len(), 1000);
        assert_eq!(m.get(&999), Some(&1998));
    }
}
