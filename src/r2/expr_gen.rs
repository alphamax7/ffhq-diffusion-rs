//! R2-01 — deterministic expression datasets, structural splits and leakage audit.
//!
//! Every generator is a pure function of (generator version, seed, configuration, split
//! id); the RNG is the crate's `SplitMix64`. Splits are structural, never random rows:
//!
//! | split | construction |
//! | --- | --- |
//! | `train` / `val` | depth 1–3, all five operators, integer and small fractional constants, no template shape, no held-out operator pair |
//! | `structural_holdout` | fixed tree templates only (right/left combs, balanced pair, nested negation), a shape that never occurs in train |
//! | `compositional_holdout` | trees containing a held-out operator composition (`sub` next to `div`), while both operators occur separately in train |
//! | `depth_holdout` | depth 5–6 (train is depth ≤ 3) |
//! | `adversarial` | depth 3–4 with distractors: nested negation, zero-valued and identity subexpressions, negative constants |
//!
//! A **canonical fingerprint** is the commutative-normal form of the expression
//! (`+` and `*` operands sorted), so two presentations that differ only by operand order
//! are the same example; fingerprints are deduplicated globally across all splits. A
//! **structural fingerprint** is the tree shape with operator labels and no constants.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;
use crate::k2::sha256::sha256_hex;
use crate::reasoning::rational::Rational;

use super::expr::{reference_trace, state_from_expr, Action, Expr, State};

/// Version of the expression generator (bump on any change to a draw order or a rule).
pub const GENERATOR_VERSION: u32 = 1;
/// The frozen seed of the R2-01 manifest.
pub const SEED: u64 = 0x5232_3031_3031;

/// Split names in a fixed order.
pub const SPLITS: [&str; 6] = [
    "train",
    "val",
    "structural_holdout",
    "compositional_holdout",
    "depth_holdout",
    "adversarial",
];
/// Split sizes.
pub const SIZES: [usize; 6] = [10_000, 1_000, 1_000, 1_000, 1_000, 1_000];
/// Action budget of a rollout (the reference trace of the deepest tree is far shorter).
pub const BUDGET: usize = 32;

/// One expression task: the public state and the hidden answer and reference trace.
#[derive(Clone)]
pub struct ExprExample {
    /// Stable id (`expr/<split>/<n>`).
    pub id: String,
    /// Split name.
    pub split: String,
    /// The public state — the only model-visible part.
    pub state: State,
    /// The exact answer (hidden).
    pub answer: Rational,
    /// The reference trace (hidden).
    pub trace: Vec<Action>,
    /// Commutative-canonical, id-free fingerprint.
    pub canonical_fp: String,
    /// Structural fingerprint (shape and operators, no constants).
    pub structural_fp: String,
    /// Tree depth.
    pub depth: usize,
    /// Number of operator nodes (= the length of a complete trace, including `Stop`).
    pub operators: usize,
}

impl ExprExample {
    /// The model-visible text: the state only, never the answer or the trace.
    pub fn visible_text(&self) -> String {
        self.state.to_text()
    }
}

/// The whole manifest.
pub struct Manifest {
    /// Examples of all splits, in split order.
    pub examples: Vec<ExprExample>,
}

// ---- constants and operators ---------------------------------------------------------

const OPS: [u8; 5] = [0, 1, 2, 3, 4]; // 0 neg, 1 add, 2 sub, 3 mul, 4 div

fn op_name(t: u8) -> &'static str {
    match t {
        0 => "neg",
        1 => "add",
        2 => "sub",
        3 => "mul",
        _ => "div",
    }
}

fn build_op(t: u8, a: Expr, b: Expr) -> Expr {
    match t {
        0 => Expr::Neg(Box::new(a)),
        1 => Expr::Add(Box::new(a), Box::new(b)),
        2 => Expr::Sub(Box::new(a), Box::new(b)),
        3 => Expr::Mul(Box::new(a), Box::new(b)),
        _ => Expr::Div(Box::new(a), Box::new(b)),
    }
}

/// A constant: numerator in −4..4, denominator 1, 2 or 3.
fn draw_const(rng: &mut SplitMix64) -> Expr {
    let num = rng.below(9) as i64 - 4; // -4 ..= 4
    let den = match rng.below(5) {
        0 | 1 => 2i64,
        2 => 3,
        _ => 1,
    };
    let r = Rational::new(num, den).unwrap_or_else(|_| Rational::from_int(num));
    Expr::Const(r)
}

fn rand_expr(rng: &mut SplitMix64, depth: usize, ops: &[u8]) -> Expr {
    if depth == 0 {
        return draw_const(rng);
    }
    let t = ops[rng.below(ops.len())];
    if t == 0 {
        let a = rand_expr(rng, depth - 1, ops);
        Expr::Neg(Box::new(a))
    } else {
        let a = rand_expr(rng, depth - 1, ops);
        let b = rand_expr(rng, depth - 1, ops);
        build_op(t, a, b)
    }
}

// ---- structural templates (the structural holdout) -----------------------------------

/// How many templates the structural holdout draws from.
const TEMPLATES: usize = 6;

fn tpl_bin(rng: &mut SplitMix64, ops: &[u8], a: Expr, b: Expr) -> Expr {
    let t = ops[rng.below(ops.len())];
    if t == 0 {
        build_op(1, a, b)
    } else {
        build_op(t, a, b)
    }
}

fn template(rng: &mut SplitMix64, which: usize, ops: &[u8]) -> Expr {
    match which % TEMPLATES {
        // right comb: op(c, op(c, c))
        0 => {
            let c1 = draw_const(rng);
            let c2 = draw_const(rng);
            let inner = tpl_bin(rng, ops, c1, c2);
            let c3 = draw_const(rng);
            tpl_bin(rng, ops, c3, inner)
        }
        // left comb: op(op(c, c), c)
        1 => {
            let c1 = draw_const(rng);
            let c2 = draw_const(rng);
            let inner = tpl_bin(rng, ops, c1, c2);
            let c3 = draw_const(rng);
            tpl_bin(rng, ops, inner, c3)
        }
        // balanced pair: op(op(c, c), op(c, c))
        2 => {
            let a1 = draw_const(rng);
            let a2 = draw_const(rng);
            let l = tpl_bin(rng, ops, a1, a2);
            let b1 = draw_const(rng);
            let b2 = draw_const(rng);
            let r = tpl_bin(rng, ops, b1, b2);
            tpl_bin(rng, ops, l, r)
        }
        // nested negation: neg(neg(op(c, c)))
        3 => {
            let c1 = draw_const(rng);
            let c2 = draw_const(rng);
            let inner = tpl_bin(rng, ops, c1, c2);
            Expr::Neg(Box::new(Expr::Neg(Box::new(inner))))
        }
        // right comb of depth 3: op(c, op(c, op(c, c)))
        4 => {
            let a1 = draw_const(rng);
            let a2 = draw_const(rng);
            let a = tpl_bin(rng, ops, a1, a2);
            let b1 = draw_const(rng);
            let b = tpl_bin(rng, ops, b1, a);
            let c1 = draw_const(rng);
            tpl_bin(rng, ops, c1, b)
        }
        // left comb of depth 3: op(op(op(c, c), c), c)
        _ => {
            let a1 = draw_const(rng);
            let a2 = draw_const(rng);
            let a = tpl_bin(rng, ops, a1, a2);
            let b1 = draw_const(rng);
            let b = tpl_bin(rng, ops, a, b1);
            let c1 = draw_const(rng);
            tpl_bin(rng, ops, b, c1)
        }
    }
}

// ---- split predicates ----------------------------------------------------------------

/// The held-out operator compositions: `sub` directly above `div`, or `div` directly
/// above `sub`. Both operators occur separately in train, never adjacent.
fn has_heldout_pair(e: &Expr) -> bool {
    let pairs = e.op_pairs();
    pairs.contains(&(2, 4)) || pairs.contains(&(4, 2))
}

/// An adversarial distractor: a zero-valued or identity subexpression, or a nested
/// negation.
fn has_distractor(e: &Expr) -> bool {
    match e {
        Expr::Const(_) => false,
        Expr::Neg(a) => {
            matches!(**a, Expr::Neg(_)) || has_distractor(a)
        }
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
            let zeroish = |x: &Expr| matches!(x, Expr::Const(c) if *c == Rational::from_int(0));
            let one = |x: &Expr| matches!(x, Expr::Const(c) if *c == Rational::from_int(1));
            zeroish(a) || zeroish(b) || one(a) || one(b) || has_distractor(a) || has_distractor(b)
        }
    }
}

/// The value must stay inside the declared safe bounds (it is exact either way; this
/// keeps every intermediate far from the i64 limits).
fn value_in_bounds(e: &Expr) -> Option<Rational> {
    let v = e.eval().ok()?;
    let lim = 1_000_000i64;
    if v.num().abs() <= lim && v.den() <= lim {
        Some(v)
    } else {
        None
    }
}

// ---- generation ----------------------------------------------------------------------

fn make_example(
    split: &str,
    n: usize,
    e: &Expr,
    rng: &mut SplitMix64,
) -> Result<Option<ExprExample>> {
    let answer = match value_in_bounds(e) {
        Some(v) => v,
        None => return Ok(None),
    };
    // opaque handles: a random permutation of 0..size
    let size = e.size();
    let mut ids: Vec<u32> = (0..size as u32).collect();
    for i in (1..size).rev() {
        let j = rng.below(i + 1);
        ids.swap(i, j);
    }
    let state = state_from_expr(e, &ids)?;
    let trace = match reference_trace(&state, BUDGET) {
        Some(t) => t,
        None => return Ok(None),
    };
    Ok(Some(ExprExample {
        id: format!("expr/{split}/{n:05}"),
        split: split.to_string(),
        state,
        answer,
        trace,
        canonical_fp: e.canonical_text(),
        structural_fp: e.structural_fp(),
        depth: e.depth(),
        operators: e.operators(),
    }))
}

/// Generate one split. `forbidden_shapes` are structural fingerprints that must not
/// occur (the structural holdout templates); `used` is the global canonical set.
pub fn generate_split(
    split: &str,
    count: usize,
    used: &mut BTreeSet<String>,
    forbidden_shapes: &BTreeSet<String>,
    rng: &mut SplitMix64,
) -> Result<Vec<ExprExample>> {
    let mut out: Vec<ExprExample> = Vec::with_capacity(count);
    let cap = count * 4000 + 20_000;
    let mut attempts = 0usize;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State(format!(
                "r2 expr generator: {split} filled {}/{count} within {cap} attempts",
                out.len()
            )));
        }
        let ops = OPS.to_vec();
        let e = match split {
            "train" | "val" => {
                let depth = 1 + rng.below(3); // 1..=3
                rand_expr(rng, depth, &ops)
            }
            "structural_holdout" => {
                let which = rng.below(TEMPLATES);
                template(rng, which, &ops)
            }
            "compositional_holdout" => {
                let depth = 2 + rng.below(2); // 2..=3
                rand_expr(rng, depth, &ops)
            }
            "depth_holdout" => {
                let depth = 5 + rng.below(2); // 5..=6
                rand_expr(rng, depth, &ops)
            }
            "adversarial" => {
                let depth = 3 + rng.below(2); // 3..=4
                rand_expr(rng, depth, &ops)
            }
            other => return Err(Error::State(format!("r2 expr generator: unknown split {other}"))),
        };
        // the split predicate
        match split {
            "train" | "val" => {
                if forbidden_shapes.contains(&e.structural_fp()) || has_heldout_pair(&e) {
                    continue;
                }
            }
            // the structural holdout is drawn from the templates only; its shapes are
            // then excluded from train and val
            "structural_holdout" => {}
            "compositional_holdout" => {
                if !has_heldout_pair(&e) {
                    continue;
                }
            }
            "adversarial" => {
                if !has_distractor(&e) {
                    continue;
                }
            }
            _ => {}
        }
        if let Some(ex) = make_example(split, out.len(), &e, rng)? {
            if used.contains(&ex.canonical_fp) {
                continue;
            }
            used.insert(ex.canonical_fp.clone());
            out.push(ex);
        }
    }
    Ok(out)
}

/// Generate a fresh split for the R2-01B audit: random expressions of depth
/// `min_depth..=max_depth` that satisfy `pred`, drawn from the caller's RNG seed and
/// deduplicated by canonical fingerprint against `used`. Same sampler and draw order as
/// the frozen manifest; a different seed gives an independently generated dataset.
pub fn generate_fresh(
    split: &str,
    count: usize,
    min_depth: usize,
    max_depth: usize,
    used: &mut BTreeSet<String>,
    rng: &mut SplitMix64,
    pred: &dyn Fn(&Expr) -> bool,
) -> Result<Vec<ExprExample>> {
    let mut out: Vec<ExprExample> = Vec::with_capacity(count);
    let cap = count * 4000 + 20_000;
    let mut attempts = 0usize;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State(format!(
                "r2 expr generator: fresh {split} filled {}/{count} within {cap} attempts",
                out.len()
            )));
        }
        let depth = min_depth + rng.below(max_depth - min_depth + 1);
        let ops = OPS.to_vec();
        let e = rand_expr(rng, depth, &ops);
        if !pred(&e) {
            continue;
        }
        if let Some(ex) = make_example(split, out.len(), &e, rng)? {
            if used.contains(&ex.canonical_fp) {
                continue;
            }
            used.insert(ex.canonical_fp.clone());
            out.push(ex);
        }
    }
    Ok(out)
}

/// Generate the whole frozen manifest. The structural holdout is generated first so its
/// shapes can be excluded from train and val.
pub fn generate_manifest() -> Result<Manifest> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut examples: Vec<ExprExample> = Vec::new();

    // 1. structural holdout first: its templates are the forbidden shapes for train/val
    let mut rng = SplitMix64::new(SEED ^ 0x1000);
    let structural = generate_split(
        "structural_holdout",
        SIZES[2],
        &mut used,
        &BTreeSet::new(),
        &mut rng,
    )?;
    let shapes: BTreeSet<String> = structural.iter().map(|e| e.structural_fp.clone()).collect();

    // 2. train and val exclude those shapes and the held-out operator pairs
    let mut rng = SplitMix64::new(SEED ^ 0x2000);
    let train = generate_split("train", SIZES[0], &mut used, &shapes, &mut rng)?;
    let mut rng = SplitMix64::new(SEED ^ 0x3000);
    let val = generate_split("val", SIZES[1], &mut used, &shapes, &mut rng)?;
    let mut rng = SplitMix64::new(SEED ^ 0x4000);
    let comp = generate_split("compositional_holdout", SIZES[3], &mut used, &shapes, &mut rng)?;
    let mut rng = SplitMix64::new(SEED ^ 0x5000);
    let depth = generate_split("depth_holdout", SIZES[4], &mut used, &shapes, &mut rng)?;
    let mut rng = SplitMix64::new(SEED ^ 0x6000);
    let adv = generate_split("adversarial", SIZES[5], &mut used, &shapes, &mut rng)?;

    examples.extend(train);
    examples.extend(val);
    examples.extend(structural);
    examples.extend(comp);
    examples.extend(depth);
    examples.extend(adv);
    Ok(Manifest { examples })
}

/// The SHA-256 of a split's canonical text (ids, states, answers, traces).
pub fn split_digest(examples: &[ExprExample]) -> String {
    let mut text = String::new();
    for e in examples {
        text.push_str(&format!(
            "{}|{}|answer={}|trace={:?}\n",
            e.id,
            e.state.to_text(),
            e.answer.to_text(),
            e.trace
        ));
    }
    sha256_hex(text.as_bytes())
}

/// The leakage and disjointness audit of the manifest.
#[derive(Clone, Debug, Default)]
pub struct Leakage {
    /// Duplicate example ids.
    pub duplicate_ids: usize,
    /// Canonical fingerprints that occur in more than one split.
    pub canonical_cross_split: usize,
    /// Canonical fingerprints repeated inside one split.
    pub canonical_duplicates: usize,
    /// Structural fingerprints shared by train and the structural holdout.
    pub structural_holdout_overlap: usize,
    /// Train examples containing a held-out operator composition.
    pub compositional_overlap: usize,
    /// Train examples at or above the depth-holdout depth.
    pub depth_overlap: usize,
    /// Examples whose visible text shows the answer (`=answer`).
    pub visible_answer_leaks: usize,
    /// Examples whose visible text contains a reference-trace id as `@id`.
    pub visible_trace_leaks: usize,
}

/// Run the leakage checks over the manifest.
pub fn leakage_audit(m: &Manifest) -> Leakage {
    let mut l = Leakage::default();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut fp_splits: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut fp_count: BTreeMap<String, usize> = BTreeMap::new();
    let mut train_shapes: BTreeSet<String> = BTreeSet::new();
    let mut holdout_shapes: BTreeSet<String> = BTreeSet::new();
    let mut min_depth_holdout = usize::MAX;
    for e in &m.examples {
        if e.split == "depth_holdout" && e.depth < min_depth_holdout {
            min_depth_holdout = e.depth;
        }
    }
    for e in &m.examples {
        if !ids.insert(e.id.clone()) {
            l.duplicate_ids += 1;
        }
        fp_splits.entry(e.canonical_fp.clone()).or_default().insert(e.split.clone());
        *fp_count.entry(e.canonical_fp.clone()).or_insert(0) += 1;
        if e.split == "train" {
            train_shapes.insert(e.structural_fp.clone());
            if let Ok(ex) = e.state.to_expr() {
                if has_heldout_pair(&ex) {
                    l.compositional_overlap += 1;
                }
            }
            if e.depth >= min_depth_holdout {
                l.depth_overlap += 1;
            }
        }
        if e.split == "structural_holdout" {
            holdout_shapes.insert(e.structural_fp.clone());
        }
        let vis = e.visible_text();
        if vis.contains(&format!("={}", e.answer.to_text())) {
            l.visible_answer_leaks += 1;
        }
        for a in &e.trace {
            if let Action::ReduceNode { id } = a {
                if vis.contains(&format!("={id} ")) {
                    l.visible_trace_leaks += 1;
                }
            }
        }
    }
    for (_, splits) in fp_splits.iter() {
        if splits.len() > 1 {
            l.canonical_cross_split += 1;
        }
    }
    for (_, n) in fp_count.iter() {
        if *n > 1 {
            l.canonical_duplicates += *n - 1;
        }
    }
    for s in train_shapes.iter() {
        if holdout_shapes.contains(s) {
            l.structural_holdout_overlap += 1;
        }
    }
    l
}

/// Counts of the manifest splits.
pub fn split_counts(m: &Manifest) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| (s.to_string(), m.examples.iter().filter(|e| e.split == *s).count()))
        .collect()
}

/// A histogram `(key, count)` of the depths of one split.
pub fn depth_histogram(m: &Manifest, split: &str) -> Vec<(usize, usize)> {
    let mut h: BTreeMap<usize, usize> = BTreeMap::new();
    for e in m.examples.iter().filter(|e| e.split == split) {
        *h.entry(e.depth).or_insert(0) += 1;
    }
    h.into_iter().collect()
}

/// A histogram `(operator name, count)` over the operator nodes of one split.
pub fn operator_histogram(m: &Manifest, split: &str) -> Vec<(String, usize)> {
    let mut h: BTreeMap<&'static str, usize> = BTreeMap::new();
    for e in m.examples.iter().filter(|e| e.split == split) {
        if let Ok(ex) = e.state.to_expr() {
            for t in 0u8..5 {
                let n = count_op(&ex, t);
                if n > 0 {
                    *h.entry(op_name(t)).or_insert(0) += n;
                }
            }
        }
    }
    h.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
}

fn count_op(e: &Expr, t: u8) -> usize {
    match e {
        Expr::Const(_) => 0,
        Expr::Neg(a) => (if t == 0 { 1 } else { 0 }) + count_op(a, t),
        Expr::Add(a, b) => (if t == 1 { 1 } else { 0 }) + count_op(a, t) + count_op(b, t),
        Expr::Sub(a, b) => (if t == 2 { 1 } else { 0 }) + count_op(a, t) + count_op(b, t),
        Expr::Mul(a, b) => (if t == 3 { 1 } else { 0 }) + count_op(a, t) + count_op(b, t),
        Expr::Div(a, b) => (if t == 4 { 1 } else { 0 }) + count_op(a, t) + count_op(b, t),
    }
}

/// The number of distinct structural fingerprints in a split.
pub fn distinct_shapes(m: &Manifest, split: &str) -> usize {
    let s: BTreeSet<&String> = m
        .examples
        .iter()
        .filter(|e| e.split == split)
        .map(|e| &e.structural_fp)
        .collect();
    s.len()
}
