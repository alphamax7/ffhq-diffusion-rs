//! R2-00 — deterministic datasets, structural splits, fingerprints and leakage audit.
//!
//! Every generator is a pure function of (generator version, seed, configuration, split
//! id): the same constants always give the same manifests on any machine. The RNG is the
//! crate's `SplitMix64`.
//!
//! Splits are structural, not random rows:
//!
//! | split | math | entailment |
//! | --- | --- | --- |
//! | `train` | 1–2 var + 1–2 const per side, integer coefficients | atoms ≤ 3, depth ≤ 2, 1–2 premises |
//! | `structural_holdout` | variables only on the left, constants only on the right | queries over `iff`/`not` only |
//! | `compositional_holdout` | rational coefficients (denominator 2 or 3) | queries built from `or` + `implies` only |
//! | `depth_holdout` | 3 var + 3 const per side | query depth 3 |
//! | `adversarial` | train structure + 2 extra constant terms per side | train queries + 1–2 irrelevant premises |
//!
//! A **semantic fingerprint** is the exact canonical content: for math the reduced pair
//! `(A, B)` of `A x = B`; for entailment the renaming-invariant query plus the sorted
//! renaming-invariant premise texts. No semantic fingerprint may appear in two splits
//! (or twice in one). A **structural fingerprint** describes the shape and is reported,
//! not forbidden, except that `structural_holdout` shapes must be absent from `train`.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;
use crate::k2::sha256::sha256_hex;
use crate::reasoning::rational::Rational;

use super::logic::{entails, reference_proof, Formula, ProofAction, ProofState};
use super::math::{apply, reference_trace, Action, Kind, State, Term};

/// Version of the generator (bump on any change to a draw order or a rule).
pub const GENERATOR_VERSION: u32 = 1;
/// The frozen seed of the smoke manifest.
pub const SEED: u64 = 0x5232_3030_3031;

/// Split names, in a fixed order.
pub const MATH_SPLITS: [&str; 5] = [
    "train",
    "structural_holdout",
    "compositional_holdout",
    "depth_holdout",
    "adversarial",
];
/// Split names of the entailment tasks.
pub const ENTAIL_SPLITS: [&str; 5] = ["train", "val", "structural_holdout", "depth_holdout", "adversarial"];

/// Split sizes of the smoke manifest.
pub const MATH_SIZES: [usize; 5] = [300, 100, 100, 100, 100];
/// Entailment split sizes.
pub const ENTAIL_SIZES: [usize; 5] = [300, 100, 100, 100, 100];
/// Proof-task size (train only).
pub const PROOF_SIZE: usize = 100;

/// One math task: the public state and the hidden reference trace and root.
#[derive(Clone)]
pub struct MathExample {
    /// Stable id (`math/<split>/<n>`).
    pub id: String,
    /// Split name.
    pub split: String,
    /// The public state — the only model-visible part.
    pub state: State,
    /// The solved root (hidden).
    pub root: Rational,
    /// The canonical reference trace (hidden).
    pub trace: Vec<Action>,
    /// Semantic fingerprint (id-free, canonical).
    pub semantic_fp: String,
    /// Structural fingerprint.
    pub structural_fp: String,
    /// Difficulty: the number of terms.
    pub difficulty: usize,
}

impl MathExample {
    /// The model-visible text: the state only, never the root or the trace.
    pub fn visible_text(&self) -> String {
        self.state.to_text()
    }
}

/// One entailment task.
#[derive(Clone)]
pub struct EntailExample {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Public premises.
    pub premises: Vec<Formula>,
    /// Public query.
    pub query: Formula,
    /// The hidden label (truth-table entailment).
    pub label: bool,
    /// For a negative example: a valuation that satisfies every premise and falsifies
    /// the query (a counterexample witness). `None` for an entailed example.
    pub witness: Option<BTreeMap<u32, bool>>,
    /// Semantic fingerprint.
    pub semantic_fp: String,
    /// Structural fingerprint.
    pub structural_fp: String,
    /// Difficulty: query depth.
    pub difficulty: usize,
}

/// One proof task.
#[derive(Clone)]
pub struct ProofExample {
    /// Stable id.
    pub id: String,
    /// The public proof state.
    pub state: ProofState,
    /// The hidden reference proof.
    pub trace: Vec<ProofAction>,
    /// Difficulty: the reference proof length.
    pub difficulty: usize,
}

/// The full smoke manifest.
pub struct Manifest {
    /// Math tasks, all splits.
    pub math: Vec<MathExample>,
    /// Entailment tasks, all splits.
    pub entail: Vec<EntailExample>,
    /// Proof tasks.
    pub proof: Vec<ProofExample>,
}

// ---- math generation -----------------------------------------------------------------

fn draw_coeff(rng: &mut SplitMix64, hi: i64) -> i64 {
    let span = 2 * hi; // -hi .. -1, 1 .. hi
    let i = rng.below(span as usize) as i64;
    if i < hi {
        -(i + 1)
    } else {
        i - hi + 1
    }
}

fn build_state(
    rng: &mut SplitMix64,
    lv: usize,
    lc: usize,
    rv: usize,
    rc: usize,
    hi: i64,
    rational: bool,
) -> Result<State> {
    let mut terms: Vec<(u8, u8, Rational)> = Vec::new(); // (side 0/1, kind 0 var/1 const, coeff)
    for (side, nv, nc) in [(0u8, lv, lc), (1u8, rv, rc)] {
        for _ in 0..nv {
            let c = if rational {
                let d = if rng.below(2) == 0 { 2 } else { 3 };
                Rational::new(draw_coeff(rng, hi), d)?
            } else {
                Rational::from_int(draw_coeff(rng, hi))
            };
            terms.push((side, 0, c));
        }
        for _ in 0..nc {
            let c = if rational {
                let d = if rng.below(2) == 0 { 2 } else { 3 };
                Rational::new(draw_coeff(rng, hi), d)?
            } else {
                Rational::from_int(draw_coeff(rng, hi))
            };
            terms.push((side, 1, c));
        }
    }
    // opaque ids: a random permutation of 0..n
    let n = terms.len();
    let mut ids: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        ids.swap(i, j);
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    for (at, (side, kind, c)) in terms.into_iter().enumerate() {
        let t = Term {
            id: ids[at],
            kind: if kind == 0 { Kind::Var } else { Kind::Const },
            coeff: c,
        };
        if side == 0 {
            left.push(t);
        } else {
            right.push(t);
        }
    }
    left.sort_unstable_by_key(|t| t.id);
    right.sort_unstable_by_key(|t| t.id);
    Ok(State { left, right })
}

/// The canonical semantic fingerprint of a math state: the reduced `(A, B)` of `A x = B`.
pub fn math_semantic_fp(state: &State) -> Result<String> {
    let (a, b) = state.linear_form()?;
    Ok(format!("A={}/{}|B={}/{}", a.num(), a.den(), b.num(), b.den()))
}

fn math_structural_fp(state: &State) -> String {
    let lv = state.left.iter().filter(|t| t.kind == Kind::Var).count();
    let lc = state.left.iter().filter(|t| t.kind == Kind::Const).count();
    let rv = state.right.iter().filter(|t| t.kind == Kind::Var).count();
    let rc = state.right.iter().filter(|t| t.kind == Kind::Const).count();
    format!("lv{lv}lc{lc}rv{rv}rc{rc}")
}

fn math_config(split: &str) -> (usize, usize, usize, usize, i64, bool) {
    // (lv_max, lc_max, rv_max, rc_max, coeff hi, rational coefficients)
    match split {
        "train" => (2, 2, 2, 2, 6, false),
        "structural_holdout" => (2, 1, 0, 2, 6, false),
        "compositional_holdout" => (2, 2, 2, 2, 6, true),
        "depth_holdout" => (3, 3, 3, 3, 6, false),
        _ => (2, 2, 2, 2, 6, false), // adversarial: train structure + extra constants
    }
}

/// Generate one math split deterministically.
pub fn generate_math_split(
    split: &str,
    count: usize,
    used: &mut BTreeSet<String>,
    rng: &mut SplitMix64,
) -> Result<Vec<MathExample>> {
    let (lv_max, lc_max, rv_max, rc_max, hi, rational) = math_config(split);
    let mut out = Vec::with_capacity(count);
    let mut attempts = 0usize;
    let cap = count * 400 + 1000;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State(format!(
                "r2 generator: {split} could not be filled ({}/{count}) within {cap} attempts",
                out.len()
            )));
        }
        let (lv, lc, rv, rc) = if split == "adversarial" {
            (
                1 + rng.below(2),
                2 + rng.below(2),
                1 + rng.below(2),
                2 + rng.below(2),
            )
        } else if split == "structural_holdout" {
            (1 + rng.below(2), 1, 0, 1 + rng.below(2))
        } else if split == "depth_holdout" {
            (3, 3, 3, 3)
        } else {
            (
                1 + rng.below(lv_max),
                1 + rng.below(lc_max),
                1 + rng.below(rv_max),
                1 + rng.below(rc_max),
            )
        };
        let state = build_state(rng, lv, lc, rv, rc, hi, rational)?;
        let (a, _b) = state.linear_form()?;
        if a == Rational::from_int(0) {
            continue; // degenerate: not a unique-solution equation
        }
        let fp = math_semantic_fp(&state)?;
        if used.contains(&fp) {
            continue;
        }
        let trace = match reference_trace(&state, 32) {
            Some(t) => t,
            None => continue,
        };
        let root = match state.classify()? {
            super::math::Terminal::Unique(r) => r,
            _ => continue,
        };
        used.insert(fp.clone());
        let structural_fp = math_structural_fp(&state);
        out.push(MathExample {
            id: format!("math/{split}/{:04}", out.len()),
            split: split.to_string(),
            difficulty: state.len(),
            state,
            root,
            trace,
            semantic_fp: fp,
            structural_fp,
        });
    }
    Ok(out)
}

// ---- entailment generation -----------------------------------------------------------

fn rand_atom(rng: &mut SplitMix64, atoms: usize) -> Formula {
    Formula::Atom(rng.below(atoms) as u32)
}

fn rand_formula(rng: &mut SplitMix64, depth: usize, atoms: usize, iff_only: bool) -> Formula {
    if depth == 0 || rng.below(3) == 0 {
        return rand_atom(rng, atoms);
    }
    let kind = if iff_only { rng.below(2) + 3 } else { rng.below(5) };
    match kind {
        0 => Formula::Not(Box::new(rand_formula(rng, depth - 1, atoms, iff_only))),
        1 => Formula::And(
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
        ),
        2 => Formula::Or(
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
        ),
        3 => Formula::Implies(
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
        ),
        _ => Formula::Iff(
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
            Box::new(rand_formula(rng, depth - 1, atoms, iff_only)),
        ),
    }
}

fn entail_semantic_fp(premises: &[Formula], query: &Formula) -> String {
    let mut ps: Vec<String> = premises.iter().map(|p| p.rename_fingerprint()).collect();
    ps.sort();
    format!("P[{}]Q[{}]", ps.join(";"), query.rename_fingerprint())
}

fn entail_structural_fp(premises: &[Formula], query: &Formula) -> String {
    format!("p{}d{}", premises.len(), query.depth())
}

/// Build one candidate entailment task that is meant to have the label `want`.
///
/// The families are explicit reasoning patterns, positive and negative:
///
/// * positives: modus ponens, conjunction introduction/elimination, disjunction
///   syllogism, modus tollens, implication chain, biconditional, weakening,
///   contraposition and exportation (the last two only in `structural_holdout`);
/// * negatives: the near misses of the same families (negated conclusion, missing
///   premise, wrong projection, denying the antecedent, chain without its base,
///   biconditional without its premise, the converse) — each is a counterexample task.
///
/// The returned pair is only a candidate: the caller recomputes the truth-table label
/// and rejects it when it does not match `want` (this also removes vacuous cases where
/// the premises are unsatisfiable).
fn gen_entail_pair(rng: &mut SplitMix64, split: &str, want: bool) -> (Vec<Formula>, Formula) {
    let atoms = 3usize;
    let d = if split == "depth_holdout" { 2 } else { 1 };
    let a = rand_formula(rng, d, atoms, false);
    let b = rand_formula(rng, d, atoms, false);
    let c = rand_formula(rng, d, atoms, false);
    let e = if split == "depth_holdout" {
        // the depth holdout asks about a deeper formula
        rand_formula(rng, 3, atoms, false)
    } else {
        rand_formula(rng, d, atoms, false)
    };
    let imp = |x: &Formula, y: &Formula| Formula::Implies(Box::new(x.clone()), Box::new(y.clone()));
    let neg = |x: &Formula| Formula::Not(Box::new(x.clone()));
    let and = |x: &Formula, y: &Formula| Formula::And(Box::new(x.clone()), Box::new(y.clone()));
    let or = |x: &Formula, y: &Formula| Formula::Or(Box::new(x.clone()), Box::new(y.clone()));
    let iff = |x: &Formula, y: &Formula| Formula::Iff(Box::new(x.clone()), Box::new(y.clone()));

    let pair = match split {
        "structural_holdout" => {
            // families whose query shape never appears in train: contraposition and
            // exportation (and their converses)
            match (want, rng.below(2)) {
                (true, 0) => (vec![imp(&a, &b)], imp(&neg(&b), &neg(&a))),
                (true, _) => (vec![imp(&and(&a, &b), &c)], imp(&a, &imp(&b, &c))),
                (false, 0) => (vec![imp(&a, &b)], imp(&neg(&a), &neg(&b))),
                (false, _) => (vec![imp(&a, &imp(&b, &c))], imp(&and(&a, &b), &c)),
            }
        }
        "depth_holdout" => {
            // a four-link chain: the base and three implications
            if want {
                (vec![imp(&a, &b), imp(&b, &c), imp(&c, &e), a.clone()], e.clone())
            } else {
                (vec![imp(&a, &b), imp(&b, &c), imp(&c, &e)], e.clone())
            }
        }
        _ => {
            let core = match (want, rng.below(8)) {
                (true, 0) => (vec![imp(&a, &b), a.clone()], b.clone()),
                (true, 1) => (vec![a.clone(), b.clone()], and(&a, &b)),
                (true, 2) => (vec![and(&a, &b)], a.clone()),
                (true, 3) => (vec![or(&a, &b), neg(&a)], b.clone()),
                (true, 4) => (vec![imp(&a, &b), neg(&b)], neg(&a)),
                (true, 5) => (vec![imp(&a, &b), imp(&b, &c), a.clone()], c.clone()),
                (true, 6) => (vec![iff(&a, &b), a.clone()], b.clone()),
                (true, _) => (vec![a.clone()], or(&a, &b)),
                (false, 0) => (vec![imp(&a, &b), a.clone()], neg(&b)),
                (false, 1) => (vec![a.clone()], and(&a, &b)),
                (false, 2) => (vec![and(&a, &b)], c.clone()),
                (false, 3) => (vec![or(&a, &b)], b.clone()),
                (false, 4) => (vec![imp(&a, &b), neg(&a)], neg(&b)),
                (false, 5) => (vec![imp(&a, &b), imp(&b, &c)], c.clone()),
                (false, 6) => (vec![iff(&a, &b)], a.clone()),
                (false, _) => (vec![imp(&a, &b)], imp(&b, &a)),
            };
            if split == "adversarial" {
                let mut ps = core.0;
                // one or two irrelevant premises over fresh atoms (3..5) the task never uses
                let extra = 1 + rng.below(2);
                for _ in 0..extra {
                    let d1 = Formula::Atom(3 + rng.below(3) as u32);
                    let d2 = Formula::Atom(3 + rng.below(3) as u32);
                    let noise = match rng.below(3) {
                        0 => d1,
                        1 => imp(&d1, &d2),
                        _ => or(&d1, &neg(&d2)),
                    };
                    ps.push(noise);
                }
                (ps, core.1)
            } else {
                core
            }
        }
    };
    pair
}

/// Deterministic Fisher-Yates shuffle.
fn shuffle<T>(rng: &mut SplitMix64, xs: &mut [T]) {
    for i in (1..xs.len()).rev() {
        let j = rng.below(i + 1);
        xs.swap(i, j);
    }
}

/// Generate one entailment split deterministically.
///
/// Every split is exactly balanced: the desired label alternates, the truth table decides
/// the actual label (a mismatch is rejected), and the finished list is shuffled so the
/// label is not correlated with the example index. A negative example carries a
/// counterexample witness: a valuation that satisfies every premise and falsifies the
/// query.
pub fn generate_entail_split(
    split: &str,
    count: usize,
    used: &mut BTreeSet<String>,
    rng: &mut SplitMix64,
) -> Result<Vec<EntailExample>> {
    let mut out: Vec<EntailExample> = Vec::with_capacity(count);
    let mut attempts = 0usize;
    let cap = count * 2000 + 2000;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State(format!(
                "r2 generator: entail {split} could not be filled ({}/{count}) within {cap} attempts",
                out.len()
            )));
        }
        // the desired label alternates over the *accepted* examples, so the split is
        // exactly balanced regardless of how many attempts were rejected
        let want = out.len() % 2 == 0;
        let (premises, query) = gen_entail_pair(rng, split, want);
        let label = entails(&premises, &query);
        if label != want {
            continue;
        }
        let fp = entail_semantic_fp(&premises, &query);
        if used.contains(&fp) {
            continue;
        }
        used.insert(fp.clone());
        let witness = if label {
            None
        } else {
            match super::logic::counterexample(&premises, &query) {
                Some(w) => Some(w),
                None => continue,
            }
        };
        let structural_fp = entail_structural_fp(&premises, &query);
        let difficulty = query.depth();
        out.push(EntailExample {
            id: String::new(),
            split: split.to_string(),
            premises,
            query,
            label,
            witness,
            semantic_fp: fp,
            structural_fp,
            difficulty,
        });
    }
    shuffle(rng, &mut out);
    for (i, e) in out.iter_mut().enumerate() {
        e.id = format!("entail/{split}/{i:04}");
    }
    Ok(out)
}

// ---- proof tasks ---------------------------------------------------------------------

/// Generate the proof-task set deterministically.
pub fn generate_proof_tasks(count: usize, rng: &mut SplitMix64) -> Result<Vec<ProofExample>> {
    let mut out = Vec::with_capacity(count);
    let mut attempts = 0usize;
    let cap = count * 200 + 500;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State("r2 generator: proof tasks could not be filled".into()));
        }
        let a = rand_formula(rng, 1, 3, false);
        let b = rand_formula(rng, 1, 3, false);
        let c = rand_formula(rng, 1, 3, false);
        let (premises, goal) = match rng.below(4) {
            0 => (vec![a.clone(), b.clone()], Formula::And(Box::new(a), Box::new(b))),
            1 => (vec![Formula::And(Box::new(a.clone()), Box::new(b))], a),
            2 => (
                vec![Formula::Implies(Box::new(a.clone()), Box::new(b.clone())), a],
                b,
            ),
            _ => (
                vec![
                    a.clone(),
                    b.clone(),
                    Formula::Implies(Box::new(Formula::And(Box::new(a), Box::new(b))), Box::new(c.clone())),
                ],
                c,
            ),
        };
        let state = ProofState::new(premises, goal);
        let trace = match reference_proof(&state, 6) {
            Some(t) => t,
            None => continue,
        };
        out.push(ProofExample {
            id: format!("proof/train/{:04}", out.len()),
            state,
            difficulty: trace.len(),
            trace,
        });
    }
    Ok(out)
}

// ---- the smoke manifest and its hashes ------------------------------------------------

/// Generate the whole smoke manifest from the frozen seed.
pub fn generate_manifest() -> Result<Manifest> {
    let mut used_math: BTreeSet<String> = BTreeSet::new();
    let mut math = Vec::new();
    for (i, split) in MATH_SPLITS.iter().enumerate() {
        let mut rng = SplitMix64::new(SEED ^ (0x1000 + i as u64));
        math.extend(generate_math_split(split, MATH_SIZES[i], &mut used_math, &mut rng)?);
    }
    let mut used_entail: BTreeSet<String> = BTreeSet::new();
    let mut entail = Vec::new();
    for (i, split) in ENTAIL_SPLITS.iter().enumerate() {
        let mut rng = SplitMix64::new(SEED ^ (0x2000 + i as u64));
        entail.extend(generate_entail_split(split, ENTAIL_SIZES[i], &mut used_entail, &mut rng)?);
    }
    let mut rng = SplitMix64::new(SEED ^ 0x3000);
    let proof = generate_proof_tasks(PROOF_SIZE, &mut rng)?;
    Ok(Manifest { math, entail, proof })
}

/// The SHA-256 of a math split's canonical text (ids, states, roots, traces).
pub fn math_split_digest(examples: &[MathExample]) -> String {
    let mut text = String::new();
    for e in examples {
        text.push_str(&format!(
            "{}|{}|root={}|trace={:?}\n",
            e.id,
            e.state.to_text(),
            e.root.to_text(),
            e.trace
        ));
    }
    sha256_hex(text.as_bytes())
}

/// The SHA-256 of an entailment split's canonical text.
pub fn entail_split_digest(examples: &[EntailExample]) -> String {
    let mut text = String::new();
    for e in examples {
        let ps: Vec<String> = e.premises.iter().map(|p| p.to_text()).collect();
        text.push_str(&format!(
            "{}|{}|q={}|label={}\n",
            e.id,
            ps.join(";"),
            e.query.to_text(),
            e.label
        ));
    }
    sha256_hex(text.as_bytes())
}

/// The leakage audit of the manifest.
#[derive(Clone, Debug, Default)]
pub struct Leakage {
    /// Duplicate example ids.
    pub duplicate_ids: usize,
    /// Semantic fingerprints that appear in more than one split.
    pub semantic_cross_split: usize,
    /// Semantic fingerprints repeated inside one split.
    pub semantic_duplicates: usize,
    /// Structural fingerprints shared between `train` and `structural_holdout`.
    pub structural_holdout_overlap: usize,
    /// Examples whose visible text contains the hidden root.
    pub visible_root_leaks: usize,
    /// Examples whose visible text contains a reference-trace action id.
    pub visible_trace_leaks: usize,
}

/// Run the leakage checks over the manifest.
pub fn leakage_audit(m: &Manifest) -> Leakage {
    let mut l = Leakage::default();
    let mut ids: BTreeSet<String> = BTreeSet::new();
    let mut fp_splits: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut fp_count: BTreeMap<String, usize> = BTreeMap::new();
    for e in &m.math {
        if !ids.insert(e.id.clone()) {
            l.duplicate_ids += 1;
        }
        fp_splits
            .entry(e.semantic_fp.clone())
            .or_default()
            .insert(e.split.clone());
        *fp_count.entry(e.semantic_fp.clone()).or_insert(0) += 1;
        // token-based check: a bare digit substring of an id or a coefficient is not
        // evidence of a leak, an `=root` token would be
        if e.visible_text().contains(&format!("={}", e.root.to_text())) {
            l.visible_root_leaks += 1;
        }
    }
    for e in &m.entail {
        if !ids.insert(e.id.clone()) {
            l.duplicate_ids += 1;
        }
        fp_splits
            .entry(e.semantic_fp.clone())
            .or_default()
            .insert(e.split.clone());
        *fp_count.entry(e.semantic_fp.clone()).or_insert(0) += 1;
    }
    for (_, splits) in fp_splits.iter() {
        if splits.len() > 1 {
            l.semantic_cross_split += 1;
        }
    }
    for (_, c) in fp_count.iter() {
        if *c > 1 {
            l.semantic_duplicates += c - 1;
        }
    }
    // structural holdout shapes must not occur in train
    let train_shapes: BTreeSet<String> = m
        .math
        .iter()
        .filter(|e| e.split == "train")
        .map(|e| e.structural_fp.clone())
        .collect();
    for e in &m.math {
        if e.split == "structural_holdout" && train_shapes.contains(&e.structural_fp) {
            l.structural_holdout_overlap += 1;
        }
    }
    // the visible text of a math example must not carry a trace id sequence
    for e in &m.math {
        let mut t = String::new();
        for a in &e.trace {
            t.push_str(&format!("{a:?}"));
        }
        if !t.is_empty() && e.visible_text().contains(&t) {
            l.visible_trace_leaks += 1;
        }
    }
    l
}

/// The number of examples per split for the report.
pub fn split_counts(m: &Manifest) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for s in MATH_SPLITS {
        out.push((format!("math/{s}"), m.math.iter().filter(|e| e.split == s).count()));
    }
    for s in ENTAIL_SPLITS {
        out.push((format!("entail/{s}"), m.entail.iter().filter(|e| e.split == s).count()));
    }
    out.push(("proof/train".to_string(), m.proof.len()));
    out
}

/// The label balance of the entailment splits: `(split, entailed, not_entailed)`.
pub fn entail_balance(m: &Manifest) -> Vec<(String, usize, usize)> {
    let mut out = Vec::new();
    for s in ENTAIL_SPLITS {
        let yes = m.entail.iter().filter(|e| e.split == s && e.label).count();
        let no = m.entail.iter().filter(|e| e.split == s && !e.label).count();
        out.push((s.to_string(), yes, no));
    }
    out
}

/// Re-apply the reference trace of a math example (helper for tests).
pub fn replay(example: &MathExample) -> Result<State> {
    let mut cur = example.state.clone();
    for a in &example.trace {
        cur = apply(&cur, a)?;
    }
    Ok(cur)
}
