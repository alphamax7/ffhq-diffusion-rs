//! R2-09 — the manifests of the three transfer domains.
//!
//! Two of the three domains reuse their R2 manifests unchanged:
//!
//! * `Algo` — `alg_gen::generate_manifest()` (R2-08, generator version 1, 2000 instances,
//!   splits `train` / `val` / `test` / four holdouts);
//! * `Proof` — `proof_gen::generate_manifest()` (R2-04, generator version 1, 860
//!   instances, splits `train` / `val` / five holdouts / `invalid`).
//!
//! The R2-03 algebra manifest (`expr_d_gen::generate_manifest`) needs several minutes of
//! oracle search on one core, so R2-09 draws a **smaller algebra manifest from the same
//! generator primitive** (`expr_d_gen::random_instance`) with the same acceptance
//! filters as the R2-03 `train` split (size <= 9 nodes, not already solved, an oracle
//! optimum of 3..5 steps, a non-empty optimal first-action set) and **its own seed**,
//! disjoint from the R2-03 seed `SEED_D`. It is a separate manifest: its fingerprints are
//! checked for disjointness between its own splits, and it does not reuse any R2-03
//! instance.

use std::collections::BTreeSet;

use crate::data::sampler::SplitMix64;

use super::alg::Instance as AlgInstance;
use super::alg_gen;
use super::expr_d::{is_solved, optimal_actions, oracle};
use super::expr_d_gen::{fingerprint, random_instance, InstanceD};
use super::proof_gen::{self, InstanceP};

/// Seed of the R2-09 algebra draw (never equal to the R2-03 seed `SEED_D`).
pub const SEED_ALGEBRA: u64 = 0x5239_3039_3031;
/// Target size of the R2-09 algebra training split.
pub const ALGEBRA_TRAIN: usize = 240;
/// Target size of the R2-09 algebra test split.
pub const ALGEBRA_TEST: usize = 120;
/// Attempt cap of one algebra split.
pub const ALGEBRA_ATTEMPTS: usize = 400_000;

/// The R2-09 algebra manifest: a training split and a held-out test split.
pub struct AlgebraManifest {
    /// Training instances.
    pub train: Vec<InstanceD>,
    /// Held-out test instances.
    pub test: Vec<InstanceD>,
}

/// The harder subset of an algebra split: instances whose shortest derivation is at least
/// four steps (the training instances span 3..5 steps, so this is the upper end).
pub fn algebra_hard_subset(list: &[InstanceD]) -> Vec<InstanceD> {
    list.iter()
        .filter(|i| i.optimal_len >= 4)
        .cloned()
        .collect()
}

fn algebra_split(
    name: &'static str,
    n: usize,
    seed: u64,
    depth: usize,
    max_nodes: usize,
    min_depth: usize,
    used: &mut BTreeSet<String>,
) -> Vec<InstanceD> {
    let mut out: Vec<InstanceD> = Vec::new();
    let mut rng = SplitMix64::new(seed);
    let mut attempts = 0usize;
    while out.len() < n && attempts < ALGEBRA_ATTEMPTS {
        attempts += 1;
        let s = match random_instance(&mut rng, depth, 0) {
            Some(x) => x,
            None => continue,
        };
        if s.size() > max_nodes || s.depth() < min_depth || is_solved(&s) {
            continue;
        }
        let fp = fingerprint(&s);
        if used.contains(&fp) {
            continue;
        }
        let o = match oracle(&s) {
            Some(o) => o,
            None => continue,
        };
        if o.opt < 3 || o.opt > 5 {
            continue;
        }
        let first = optimal_actions(&o, &s);
        if first.is_empty() {
            continue;
        }
        used.insert(fp.clone());
        out.push(InstanceD {
            id: format!("exprd9/{}/{:04}", name, out.len()),
            split: name.to_string(),
            state: s,
            optimal_len: o.opt,
            optimal_first: first,
            fp,
        });
    }
    out
}

/// Build the R2-09 algebra manifest.
pub fn algebra_manifest() -> AlgebraManifest {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let train = algebra_split(
        "train",
        ALGEBRA_TRAIN,
        SEED_ALGEBRA ^ 0x11,
        3,
        9,
        0,
        &mut used,
    );
    let test = algebra_split(
        "test",
        ALGEBRA_TEST,
        SEED_ALGEBRA ^ 0x22,
        3,
        9,
        0,
        &mut used,
    );
    AlgebraManifest { train, test }
}

/// The R2-08 algorithmic manifest (unchanged from R2-08).
pub fn algo_manifest() -> Vec<AlgInstance> {
    alg_gen::generate_manifest()
}

/// The R2-04 proof manifest (unchanged from R2-04).
pub fn proof_manifest() -> Vec<InstanceP> {
    proof_gen::generate_manifest()
}

/// Select the instances of one split.
pub fn algo_split<'a>(m: &'a [AlgInstance], split: &str) -> Vec<&'a AlgInstance> {
    m.iter().filter(|i| i.split == split).collect()
}

/// Select the instances of one split.
pub fn proof_split<'a>(m: &'a [InstanceP], split: &str) -> Vec<&'a InstanceP> {
    m.iter().filter(|i| i.split == split).collect()
}

/// The fingerprints of the algebra instances of a split.
pub fn algebra_keys(list: &[InstanceD]) -> BTreeSet<String> {
    list.iter().map(|i| i.fp.clone()).collect()
}

/// FNV-1a digest of the algebra instances of a split.
pub fn algebra_digest(list: &[InstanceD]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for i in list {
        for b in i.to_text().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{:016x}", h)
}
