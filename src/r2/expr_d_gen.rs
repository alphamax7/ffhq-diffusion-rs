//! R2-03 — deterministic equation instances, splits and the BFS oracle labels.
//!
//! Splits (generator version [`GENERATOR_VERSION_D`], seed [`SEED_D`]):
//!
//! | split | construction |
//! | --- | --- |
//! | `train` | ≤ 9 nodes, depth ≤ 3, optimal length 3–5, variable id 0 |
//! | `val` | the train distribution, its own seed |
//! | `composition_holdout` | at least one operator composition that never occurs in train |
//! | `depth_holdout` | tree depth ≥ 4 (train: ≤ 3) |
//! | `rename_holdout` | variable id 5 and randomly commuted operands (the same distribution otherwise) |
//! | `length_holdout` | optimal length ≥ 6 (train: ≤ 5) |
//! | `state_pair` | pairs with the same operator skeleton, different constants, different optimal first-action kinds |
//!
//! The *unseen composition* set is
//! `{add∘div, sub∘div, mul∘mul, mul∘div, div∘mul, div∘div}`: a product or quotient whose
//! operand is itself a product or quotient, or an additive node whose child is a
//! quotient. No training instance contains one of those pairs.
//!
//! A fingerprint is the canonical text `lhs = rhs [vN]`; fingerprints are deduplicated
//! globally across splits, so no exact instance appears in two splits.

use std::collections::BTreeSet;

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;

use super::expr_d::{
    diff, is_solved, optimal_actions, op_kind, oracle, ActD, ExprD, StateD,
};

/// Version of the R2-03 generator.
pub const GENERATOR_VERSION_D: u32 = 4;
/// Seed of the R2-03 instance draw.
pub const SEED_D: u64 = 0x5233_3033_3031;

/// Split names in a fixed order.
pub const SPLITS_D: [&str; 7] = [
    "train",
    "val",
    "composition_holdout",
    "depth_holdout",
    "rename_holdout",
    "length_holdout",
    "state_pair",
];
/// Split sizes (state_pair is generated in pairs, so its count is even).
pub const SIZES_D: [usize; 7] = [1000, 250, 250, 150, 250, 150, 300];

/// The operator pairs that never occur in training.
pub const HOLDOUT_PAIRS: [(u8, u8); 6] = [(0, 3), (1, 3), (2, 2), (2, 3), (3, 2), (3, 3)];

/// One derivation instance.
#[derive(Clone)]
pub struct InstanceD {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// The initial equation.
    pub state: StateD,
    /// The shortest derivation length (oracle).
    pub optimal_len: usize,
    /// The set of optimal first actions (oracle).
    pub optimal_first: Vec<ActD>,
    /// Fingerprint.
    pub fp: String,
}

impl InstanceD {
    /// The canonical text of the instance.
    pub fn to_text(&self) -> String {
        format!("{}|opt={}", self.state.to_text(), self.optimal_len)
    }
}

/// The fingerprint of a state.
pub fn fingerprint(s: &StateD) -> String {
    format!("{} = {} [v{}]", s.lhs.to_text(), s.rhs.to_text(), s.var)
}

fn zero_rat() -> crate::reasoning::rational::Rational {
    crate::reasoning::rational::Rational::from_int(0)
}

/// A random small integer constant, never zero.
fn small_nonzero(rng: &mut SplitMix64) -> i64 {
    let pool: [i64; 10] = [-5, -4, -3, -2, -1, 1, 2, 3, 4, 5];
    pool[rng.below(pool.len())]
}

/// A random linear expression of bounded depth.
pub fn random_expr(rng: &mut SplitMix64, var: u32, depth: usize) -> ExprD {
    use crate::reasoning::rational::Rational;
    if depth == 0 {
        if rng.below(100) < 55 {
            return ExprD::Var(var);
        }
        return ExprD::Const(Rational::from_int(small_nonzero(rng)));
    }
    match rng.below(6) {
        0 => ExprD::Add(
            Box::new(random_expr(rng, var, depth - 1)),
            Box::new(random_expr(rng, var, depth - 1)),
        ),
        1 => ExprD::Sub(
            Box::new(random_expr(rng, var, depth - 1)),
            Box::new(random_expr(rng, var, depth - 1)),
        ),
        2 => {
            let k = small_nonzero(rng);
            let inner = random_expr(rng, var, depth - 1);
            if let ExprD::Const(c) = &inner {
                if let Ok(v) = c.mul(Rational::from_int(k)) {
                    return ExprD::Const(v);
                }
            }
            ExprD::Mul(
                Box::new(ExprD::Const(Rational::from_int(k))),
                Box::new(inner),
            )
        }
        3 => {
            let k = small_nonzero(rng);
            let inner = random_expr(rng, var, depth - 1);
            if let ExprD::Const(c) = &inner {
                if let Ok(v) = c.div(Rational::from_int(k)) {
                    return ExprD::Const(v);
                }
            }
            ExprD::Div(Box::new(inner), Box::new(ExprD::Const(Rational::from_int(k))))
        }
        _ => random_expr(rng, var, 0),
    }
}

/// A random equation with a unique solution in `var` and no other variable.
pub fn random_instance(rng: &mut SplitMix64, depth: usize, var: u32) -> Option<StateD> {
    let lhs = random_expr(rng, var, depth);
    let rhs = random_expr(rng, var, depth);
    if lhs == rhs {
        return None;
    }
    let s = StateD { lhs, rhs, var };
    let d = diff(&s).ok()?;
    if d.0.len() != 1 {
        return None;
    }
    if d.0[0].0 != var || d.0[0].1 == zero_rat() {
        return None;
    }
    Some(s)
}

/// True when a tree contains one of the compositions that never occur in training.
pub fn has_holdout_pair(e: &ExprD) -> bool {
    e.op_pairs()
        .iter()
        .any(|p| HOLDOUT_PAIRS.iter().any(|h| h == p))
}

/// True when either side of the state contains a held-out composition.
pub fn state_has_holdout_pair(s: &StateD) -> bool {
    has_holdout_pair(&s.lhs) || has_holdout_pair(&s.rhs)
}

/// Swap the children of random `Add`/`Mul` nodes (a sound, meaning-preserving change).
pub fn commute_random(rng: &mut SplitMix64, e: &ExprD) -> ExprD {
    match e {
        ExprD::Add(a, b) => {
            let (x, y) = (commute_random(rng, a), commute_random(rng, b));
            if rng.below(2) == 1 {
                ExprD::Add(Box::new(y), Box::new(x))
            } else {
                ExprD::Add(Box::new(x), Box::new(y))
            }
        }
        ExprD::Sub(a, b) => ExprD::Sub(
            Box::new(commute_random(rng, a)),
            Box::new(commute_random(rng, b)),
        ),
        ExprD::Mul(a, b) => {
            let (x, y) = (commute_random(rng, a), commute_random(rng, b));
            if rng.below(2) == 1 {
                ExprD::Mul(Box::new(y), Box::new(x))
            } else {
                ExprD::Mul(Box::new(x), Box::new(y))
            }
        }
        ExprD::Div(a, b) => ExprD::Div(
            Box::new(commute_random(rng, a)),
            Box::new(commute_random(rng, b)),
        ),
        _ => e.clone(),
    }
}

/// Replace every constant by a fresh random constant of the same "zero or not" class.
pub fn perturb_consts(rng: &mut SplitMix64, e: &ExprD) -> ExprD {
    use crate::reasoning::rational::Rational;
    match e {
        ExprD::Const(c) => {
            if *c == zero_rat() {
                ExprD::Const(Rational::from_int(0))
            } else {
                ExprD::Const(Rational::from_int(small_nonzero(rng)))
            }
        }
        ExprD::Var(v) => ExprD::Var(*v),
        ExprD::Add(a, b) => ExprD::Add(
            Box::new(perturb_consts(rng, a)),
            Box::new(perturb_consts(rng, b)),
        ),
        ExprD::Sub(a, b) => ExprD::Sub(
            Box::new(perturb_consts(rng, a)),
            Box::new(perturb_consts(rng, b)),
        ),
        ExprD::Mul(a, b) => ExprD::Mul(
            Box::new(perturb_consts(rng, a)),
            Box::new(perturb_consts(rng, b)),
        ),
        ExprD::Div(a, b) => ExprD::Div(
            Box::new(perturb_consts(rng, a)),
            Box::new(perturb_consts(rng, b)),
        ),
    }
}

/// The operator skeleton of a state (constants and variables replaced by placeholders).
pub fn skeleton_of(s: &StateD) -> String {
    format!("{} = {}", s.lhs.skeleton(), s.rhs.skeleton())
}

/// The sorted kinds of a set of actions.
pub fn kinds_of(acts: &[ActD]) -> Vec<usize> {
    let mut k: Vec<usize> = acts.iter().map(|a| a.kind()).collect();
    k.sort();
    k.dedup();
    k
}

/// The exact oracle part of the acceptance test: a **pure** function of the state (the
/// oracle, the optimal first actions and the fingerprint). The `used` de-duplication is
/// done afterwards, in the original order, so the manifest is the same whether the
/// probes are evaluated one at a time or in parallel.
fn probe_state(s: &StateD, min_opt: usize, max_opt: usize) -> Option<(usize, Vec<ActD>, String)> {
    let fp = fingerprint(s);
    let o = oracle(s)?;
    if o.opt < min_opt || o.opt > max_opt {
        return None;
    }
    let first = optimal_actions(&o, s);
    if first.is_empty() {
        return None;
    }
    Some((o.opt, first, fp))
}

/// Filter settings of one split.
pub struct SplitSpec {
    /// Split name.
    pub name: &'static str,
    /// Target size.
    pub n: usize,
    /// Generator depth.
    pub depth: usize,
    /// Minimum tree depth.
    pub min_depth: usize,
    /// Variable id used by this split.
    pub var: u32,
    /// Maximum number of nodes of both sides.
    pub max_nodes: usize,
    /// Minimum optimal length.
    pub min_opt: usize,
    /// Maximum optimal length.
    pub max_opt: usize,
    /// Require a held-out composition.
    pub need_pair: bool,
    /// Forbid a held-out composition.
    pub forbid_pair: bool,
    /// Apply random commutations to the operands.
    pub commuted: bool,
    /// Attempt cap.
    pub attempts: usize,
}

fn build_split(spec: &SplitSpec, seed: u64, used: &mut BTreeSet<String>) -> Vec<InstanceD> {
    super::par::progress_set_stage(spec.name);
    let mut out: Vec<InstanceD> = Vec::new();
    let mut rng = SplitMix64::new(seed);
    let mut attempts = 0usize;
    let batch = super::par::worker_threads(64) * 2;
    while out.len() < spec.n && attempts < spec.attempts {
        // Draw a batch of candidates that pass the cheap filters. The rng draws are the
        // same and in the same order as the sequential loop, so the candidate list is
        // identical; only the oracle evaluation is spread over the threads.
        let mut pending: Vec<StateD> = Vec::new();
        while pending.len() < batch && attempts < spec.attempts {
            attempts += 1;
            let s0 = match random_instance(&mut rng, spec.depth, spec.var) {
                Some(x) => x,
                None => continue,
            };
            if s0.size() > spec.max_nodes || s0.depth() < spec.min_depth {
                continue;
            }
            if spec.need_pair && !state_has_holdout_pair(&s0) {
                continue;
            }
            if spec.forbid_pair && state_has_holdout_pair(&s0) {
                continue;
            }
            let s = if spec.commuted {
                StateD {
                    lhs: commute_random(&mut rng, &s0.lhs),
                    rhs: commute_random(&mut rng, &s0.rhs),
                    var: s0.var,
                }
            } else {
                s0
            };
            if is_solved(&s) {
                continue;
            }
            // a fingerprint already used by an earlier split is rejected before the
            // oracle, exactly as the sequential loop did
            if used.contains(&fingerprint(&s)) {
                continue;
            }
            pending.push(s);
        }
        if pending.is_empty() {
            break;
        }
        // the oracle is a pure function of the state: evaluate the batch on several
        // threads, then accept in the original order (so the manifest is unchanged)
        let probes = super::par::par_map(&pending, |s| {
            probe_state(s, spec.min_opt, spec.max_opt)
        });
        for (s, probe) in pending.into_iter().zip(probes.into_iter()) {
            if out.len() >= spec.n {
                break;
            }
            let (len, first, fp) = match probe {
                Some(x) => x,
                None => continue,
            };
            if used.contains(&fp) {
                continue;
            }
            used.insert(fp.clone());
            out.push(InstanceD {
                id: format!("exprd/{}/{:04}", spec.name, out.len()),
                split: spec.name.to_string(),
                state: s,
                optimal_len: len,
                optimal_first: first,
                fp,
            });
            super::par::progress_add(1);
        }
    }
    out
}

fn train_spec(name: &'static str, n: usize) -> SplitSpec {
    SplitSpec {
        name,
        n,
        depth: 3,
        min_depth: 0,
        var: 0,
        max_nodes: 9,
        min_opt: 3,
        max_opt: 5,
        need_pair: false,
        forbid_pair: true,
        commuted: false,
        attempts: 400_000,
    }
}

/// Build the R2-03 manifest.
pub fn generate_manifest() -> Result<Vec<InstanceD>> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<InstanceD> = Vec::new();

    out.extend(build_split(&train_spec("train", SIZES_D[0]), SEED_D ^ 0x11, &mut used));
    out.extend(build_split(&train_spec("val", SIZES_D[1]), SEED_D ^ 0x22, &mut used));

    // compositional: at least one operator composition that never occurs in train
    let comp = SplitSpec {
        name: "composition_holdout",
        n: SIZES_D[2],
        depth: 3,
        min_depth: 0,
        var: 0,
        max_nodes: 11,
        min_opt: 3,
        max_opt: 6,
        need_pair: true,
        forbid_pair: false,
        commuted: false,
        attempts: 400_000,
    };
    out.extend(build_split(&comp, SEED_D ^ 0x33, &mut used));

    // depth: tree depth at least 4
    let deep = SplitSpec {
        name: "depth_holdout",
        n: SIZES_D[3],
        depth: 4,
        min_depth: 4,
        var: 0,
        max_nodes: 13,
        min_opt: 3,
        max_opt: 8,
        need_pair: false,
        forbid_pair: false,
        commuted: false,
        attempts: 60_000,
    };
    out.extend(build_split(&deep, SEED_D ^ 0x44, &mut used));

    // renaming and operand permutation
    let ren = SplitSpec {
        name: "rename_holdout",
        n: SIZES_D[4],
        depth: 3,
        min_depth: 0,
        var: 5,
        max_nodes: 9,
        min_opt: 3,
        max_opt: 5,
        need_pair: false,
        forbid_pair: true,
        commuted: true,
        attempts: 400_000,
    };
    out.extend(build_split(&ren, SEED_D ^ 0x55, &mut used));

    // longer derivation chains
    let long = SplitSpec {
        name: "length_holdout",
        n: SIZES_D[5],
        depth: 3,
        min_depth: 0,
        var: 0,
        max_nodes: 11,
        min_opt: 6,
        max_opt: 10,
        need_pair: false,
        forbid_pair: false,
        commuted: false,
        attempts: 60_000,
    };
    out.extend(build_split(&long, SEED_D ^ 0x66, &mut used));

    // state pairs: same skeleton, different constants, different optimal first kinds
    {
        let mut rng = SplitMix64::new(SEED_D ^ 0x77);
        let mut pairs: Vec<InstanceD> = Vec::new();
        let mut attempts = 0usize;
        while pairs.len() < SIZES_D[6] && attempts < 60_000 {
            attempts += 1;
            let a = match random_instance(&mut rng, 3, 0) {
                Some(x) => x,
                None => continue,
            };
            if a.size() > 9 || is_solved(&a) {
                continue;
            }
            let b = StateD {
                lhs: perturb_consts(&mut rng, &a.lhs),
                rhs: perturb_consts(&mut rng, &a.rhs),
                var: a.var,
            };
            if b == a || is_solved(&b) || skeleton_of(&a) != skeleton_of(&b) {
                continue;
            }
            let fa = fingerprint(&a);
            let fb = fingerprint(&b);
            if used.contains(&fa) || used.contains(&fb) || fa == fb {
                continue;
            }
            let oa = match oracle(&a) {
                Some(x) => x,
                None => continue,
            };
            let ob = match oracle(&b) {
                Some(x) => x,
                None => continue,
            };
            if oa.opt < 2 || ob.opt < 2 || oa.opt > 7 || ob.opt > 7 {
                continue;
            }
            let ka = kinds_of(&optimal_actions(&oa, &a));
            let kb = kinds_of(&optimal_actions(&ob, &b));
            if ka == kb || ka.is_empty() || kb.is_empty() {
                continue;
            }
            used.insert(fa.clone());
            used.insert(fb.clone());
            let idx = pairs.len() / 2;
            pairs.push(InstanceD {
                id: format!("exprd/state_pair/{idx:04}a"),
                split: "state_pair".to_string(),
                state: a.clone(),
                optimal_len: oa.opt,
                optimal_first: optimal_actions(&oa, &a),
                fp: fa,
            });
            pairs.push(InstanceD {
                id: format!("exprd/state_pair/{idx:04}b"),
                split: "state_pair".to_string(),
                state: b.clone(),
                optimal_len: ob.opt,
                optimal_first: optimal_actions(&ob, &b),
                fp: fb,
            });
        }
        out.extend(pairs);
    }

    if out.is_empty() {
        return Err(Error::State("r2 expr-d generator: empty manifest".into()));
    }
    Ok(out)
}

/// SHA-256 digest of a split.
pub fn split_digest(list: &[InstanceD]) -> String {
    let mut text = String::new();
    for i in list {
        text.push_str(&format!("{}|{}\n", i.id, i.to_text()));
    }
    crate::k2::sha256::sha256_hex(text.as_bytes())
}

/// Counts of the splits.
pub fn split_counts(m: &[InstanceD]) -> Vec<(String, usize)> {
    SPLITS_D
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// Mean optimal derivation length of a split.
pub fn mean_optimal_d(m: &[InstanceD], split: &str) -> f64 {
    let xs: Vec<usize> = m
        .iter()
        .filter(|i| i.split == split)
        .map(|i| i.optimal_len)
        .collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<usize>() as f64 / xs.len() as f64
    }
}

/// True when the two states share their operator skeleton.
pub fn same_skeleton(a: &StateD, b: &StateD) -> bool {
    skeleton_of(a) == skeleton_of(b)
}

/// Unused helper kept for the split audit: the operator kind of a node.
pub fn node_op(e: &ExprD) -> Option<u8> {
    op_kind(e)
}
