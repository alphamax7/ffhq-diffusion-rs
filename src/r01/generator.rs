//! R01 minimal pilot — deterministic generator, frozen splits and manifests.
//!
//! The generator is a pure function of the frozen seed: the same constants always give
//! the same 5,000 / 500 / 500 equations on any machine. The RNG is the crate's
//! `SplitMix64` (fixed constants, no floating point, no global state).
//!
//! Rules (R01_MINIMAL_PILOT.md, "Data"):
//!
//! * train / validation: 1–2 variable terms and 1–2 constant terms on **each** side;
//! * test: exactly 3 variable terms and 3 constant terms on each side;
//! * coefficients: nonzero integers drawn uniformly from `[-5,-1] ∪ [1,5]`;
//! * an equation whose net variable coefficient is zero is rejected;
//! * the exact equation aggregate `(left var sum, right var sum, left const sum,
//!   right const sum)` is unique across **all three** splits — a collision is rejected
//!   and the split generator fails if the accepted sets still overlap;
//! * every rejection is counted by reason and reported.
//!
//! A test equation has four deterministic presentations: the term order is shuffled and
//! the opaque ids are reassigned, so the four are variants of one equation, not four
//! independent equations.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;
use crate::k2::sha256::sha256_hex;
use crate::reasoning::rational::Rational;

use super::equation::{Kind, Side, State, Term};

/// The frozen generator seed.
pub const GENERATOR_SEED: u64 = 20_270_101;
/// Train equations.
pub const TRAIN_SIZE: usize = 5000;
/// Validation equations.
pub const VAL_SIZE: usize = 500;
/// Test equations.
pub const TEST_SIZE: usize = 500;
/// Deterministic test presentations per test equation.
pub const PRESENTATIONS: usize = 4;

/// The aggregate identity of a generated equation.
pub type Aggregate = (i64, i64, i64, i64);

/// One generated split, with the raw and post-rejection distribution audit.
#[derive(Clone, Debug)]
pub struct SplitData {
    /// The equations in generation order.
    pub equations: Vec<State>,
    /// Candidate equations drawn (accepted + rejected).
    pub attempts: usize,
    /// Rejected because the net variable coefficient was zero.
    pub rejected_net_zero: usize,
    /// Rejected because the aggregate was already used by an earlier equation.
    pub rejected_aggregate: usize,
    /// SHA-256 of the canonical text of the split.
    pub digest: String,
    /// Coefficient histogram of every proposal, in the order `-5,-4,-3,-2,-1,1,2,3,4,5`.
    pub coeff_raw: [u64; 10],
    /// Coefficient histogram of the accepted equations, same order.
    pub coeff_kept: [u64; 10],
    /// Net variable coefficient `A = sum(left var) - sum(right var)` of every proposal.
    pub net_raw: BTreeMap<i64, u64>,
    /// Net variable coefficient of the accepted equations.
    pub net_kept: BTreeMap<i64, u64>,
    /// Distinct aggregate tuples among the proposals.
    pub aggregates_raw: usize,
    /// Distinct aggregate tuples among the accepted equations.
    pub aggregates_kept: usize,
}

impl SplitData {
    /// The rejection rate (`attempts / accepted`), the number of draws per kept equation.
    pub fn rejection_rate(&self) -> f64 {
        if self.equations.is_empty() {
            0.0
        } else {
            self.attempts as f64 / self.equations.len() as f64
        }
    }
}

fn draw_coeff(rng: &mut SplitMix64) -> i64 {
    let i = rng.below(10) as i64;
    if i < 5 {
        -(i + 1)
    } else {
        i - 4
    }
}

/// In-place Fisher–Yates shuffle (descending index, `below(i + 1)`).
fn shuffle<T>(rng: &mut SplitMix64, xs: &mut [T]) {
    if xs.len() < 2 {
        return;
    }
    for i in (1..xs.len()).rev() {
        let j = rng.below(i + 1);
        xs.swap(i, j);
    }
}

fn count_in(rng: &mut SplitMix64, lo: usize, hi: usize) -> usize {
    if hi <= lo {
        return lo;
    }
    lo + rng.below(hi - lo + 1)
}

/// Generate one split, rejecting net-zero equations and aggregates already in `used`.
///
/// `used` is shared across the three splits, which is what makes the split identities
/// disjoint.
pub fn generate_split(
    rng: &mut SplitMix64,
    count: usize,
    var_lo: usize,
    var_hi: usize,
    const_lo: usize,
    const_hi: usize,
    used: &mut BTreeSet<Aggregate>,
) -> Result<SplitData> {
    let mut equations: Vec<State> = Vec::with_capacity(count);
    let mut attempts = 0usize;
    let mut rejected_net_zero = 0usize;
    let mut rejected_aggregate = 0usize;
    let mut guard = 0usize;
    let mut coeff_raw = [0u64; 10];
    let mut coeff_kept = [0u64; 10];
    let mut net_raw: BTreeMap<i64, u64> = BTreeMap::new();
    let mut net_kept: BTreeMap<i64, u64> = BTreeMap::new();
    let mut agg_raw: BTreeSet<Aggregate> = BTreeSet::new();
    let mut agg_kept: BTreeSet<Aggregate> = BTreeSet::new();
    while equations.len() < count {
        guard += 1;
        if guard > count * 200 + 1000 {
            return Err(Error::State(format!(
                "r01 generator: gave up after {attempts} attempts with {} of {count} equations",
                equations.len()
            )));
        }
        attempts += 1;
        let nvl = count_in(rng, var_lo, var_hi);
        let nvr = count_in(rng, var_lo, var_hi);
        let ncl = count_in(rng, const_lo, const_hi);
        let ncr = count_in(rng, const_lo, const_hi);

        let mut lv = Vec::with_capacity(nvl);
        for _ in 0..nvl {
            lv.push(draw_coeff(rng));
        }
        let mut lc = Vec::with_capacity(ncl);
        for _ in 0..ncl {
            lc.push(draw_coeff(rng));
        }
        let mut rv = Vec::with_capacity(nvr);
        for _ in 0..nvr {
            rv.push(draw_coeff(rng));
        }
        let mut rc = Vec::with_capacity(ncr);
        for _ in 0..ncr {
            rc.push(draw_coeff(rng));
        }

        let lvs: i64 = lv.iter().sum();
        let rvs: i64 = rv.iter().sum();
        let lcs: i64 = lc.iter().sum();
        let rcs: i64 = rc.iter().sum();
        let aggregate: Aggregate = (lvs, rvs, lcs, rcs);
        let net = lvs - rvs;

        // raw distribution (every proposal, before any rejection)
        for c in lv.iter().chain(lc.iter()).chain(rv.iter()).chain(rc.iter()) {
            coeff_raw[coeff_index(*c)] += 1;
        }
        *net_raw.entry(net).or_insert(0) += 1;
        agg_raw.insert(aggregate);

        if net == 0 {
            rejected_net_zero += 1;
            continue;
        }
        if used.contains(&aggregate) {
            rejected_aggregate += 1;
            continue;
        }
        used.insert(aggregate);

        // post-rejection distribution (the accepted equation)
        for c in lv.iter().chain(lc.iter()).chain(rv.iter()).chain(rc.iter()) {
            coeff_kept[coeff_index(*c)] += 1;
        }
        *net_kept.entry(net).or_insert(0) += 1;
        agg_kept.insert(aggregate);

        let n = lv.len() + lc.len() + rv.len() + rc.len();
        let mut ids: Vec<u32> = (0..n as u32).collect();
        shuffle(rng, &mut ids);
        let mut at = 0usize;
        let mut left = Vec::with_capacity(lv.len() + lc.len());
        for c in &lv {
            left.push(Term { id: ids[at], kind: Kind::Var, coeff: Rational::from_int(*c) });
            at += 1;
        }
        for c in &lc {
            left.push(Term { id: ids[at], kind: Kind::Const, coeff: Rational::from_int(*c) });
            at += 1;
        }
        let mut right = Vec::with_capacity(rv.len() + rc.len());
        for c in &rv {
            right.push(Term { id: ids[at], kind: Kind::Var, coeff: Rational::from_int(*c) });
            at += 1;
        }
        for c in &rc {
            right.push(Term { id: ids[at], kind: Kind::Const, coeff: Rational::from_int(*c) });
            at += 1;
        }
        equations.push(State { left, right });
    }
    let digest = split_digest(&equations);
    Ok(SplitData {
        equations,
        attempts,
        rejected_net_zero,
        rejected_aggregate,
        digest,
        coeff_raw,
        coeff_kept,
        net_raw,
        net_kept,
        aggregates_raw: agg_raw.len(),
        aggregates_kept: agg_kept.len(),
    })
}

/// The histogram slot of a coefficient in `-5..-1, 1..5`.
fn coeff_index(c: i64) -> usize {
    if c < 0 {
        (c + 5) as usize
    } else {
        (c + 4) as usize
    }
}

/// The canonical text of one state: terms sorted by id, `{id}{v|c}{coeff}`, sides
/// separated by `|`.
pub fn state_text(state: &State) -> String {
    let mut parts: Vec<String> = Vec::new();
    for (tag, list) in [("L", &state.left), ("R", &state.right)] {
        let mut terms: Vec<&Term> = list.iter().collect();
        terms.sort_by_key(|t| t.id);
        let body: Vec<String> = terms
            .iter()
            .map(|t| {
                let k = if t.kind == Kind::Var { "v" } else { "c" };
                format!("{}{}{}", t.id, k, t.coeff.to_text())
            })
            .collect();
        parts.push(format!("{tag}[{}]", body.join(",")));
    }
    parts.join("|")
}

/// SHA-256 of the canonical text of a split (one line per equation, in order).
pub fn split_digest(equations: &[State]) -> String {
    let text: String = equations
        .iter()
        .map(state_text)
        .collect::<Vec<String>>()
        .join("\n");
    sha256_hex(text.as_bytes())
}

/// One deterministic presentation of `state`: the term order of each side is shuffled
/// and the opaque ids are reassigned from a shuffled pool of `0..n`.
pub fn present(rng: &mut SplitMix64, state: &State) -> State {
    let mut left: Vec<Term> = state.left.clone();
    let mut right: Vec<Term> = state.right.clone();
    shuffle(rng, &mut left);
    shuffle(rng, &mut right);
    let n = left.len() + right.len();
    let mut ids: Vec<u32> = (0..n as u32).collect();
    shuffle(rng, &mut ids);
    for (k, t) in left.iter_mut().enumerate() {
        t.id = ids[k];
    }
    for (k, t) in right.iter_mut().enumerate() {
        t.id = ids[left.len() + k];
    }
    State { left, right }
}

/// The three frozen splits plus the presentation seed.
pub struct Dataset {
    /// Train split.
    pub train: SplitData,
    /// Validation split.
    pub val: SplitData,
    /// Test split (one presentation per equation; [`Dataset::test_presentations`] gives
    /// the four variants).
    pub test: SplitData,
    /// The seed the test presentations were drawn with.
    pub presentation_seed: u64,
}

/// The frozen seed of the test presentations.
pub const PRESENTATION_SEED: u64 = 0x5052_4553_0001;

/// Generate the three frozen splits from the frozen seeds and check disjointness.
pub fn generate_dataset() -> Result<Dataset> {
    let mut used: BTreeSet<Aggregate> = BTreeSet::new();
    let mut rng_train = SplitMix64::new(GENERATOR_SEED ^ 1);
    let train = generate_split(&mut rng_train, TRAIN_SIZE, 1, 2, 1, 2, &mut used)?;
    let mut rng_val = SplitMix64::new(GENERATOR_SEED ^ 2);
    let val = generate_split(&mut rng_val, VAL_SIZE, 1, 2, 1, 2, &mut used)?;
    let mut rng_test = SplitMix64::new(GENERATOR_SEED ^ 3);
    let test = generate_split(&mut rng_test, TEST_SIZE, 3, 3, 3, 3, &mut used)?;

    // The generator must fail if the split identities overlap: the shared `used` set
    // makes an overlap impossible, so this is a check on the invariant itself.
    check_disjoint(&train, &val, &test)?;

    Ok(Dataset { train, val, test, presentation_seed: PRESENTATION_SEED })
}

fn aggregate_set(equations: &[State]) -> Result<BTreeSet<Aggregate>> {
    let mut out = BTreeSet::new();
    for e in equations {
        let a = e
            .aggregate()
            .ok_or_else(|| Error::State("r01: generated equation with a non-integer coeff".into()))?;
        out.insert(a);
    }
    Ok(out)
}

/// Fail when any aggregate appears in two splits.
pub fn check_disjoint(train: &SplitData, val: &SplitData, test: &SplitData) -> Result<()> {
    let a = aggregate_set(&train.equations)?;
    let b = aggregate_set(&val.equations)?;
    let c = aggregate_set(&test.equations)?;
    for (name, x, y) in [("train/val", &a, &b), ("train/test", &a, &c), ("val/test", &b, &c)] {
        let overlap: Vec<&Aggregate> = x.intersection(y).collect();
        if !overlap.is_empty() {
            return Err(Error::State(format!(
                "r01: split identities overlap between {name}: {} shared aggregates (first {:?})",
                overlap.len(),
                overlap[0]
            )));
        }
    }
    Ok(())
}

impl Dataset {
    /// The four deterministic presentations of test equation `i`.
    pub fn test_presentations(&self, i: usize) -> Result<Vec<State>> {
        let eq = self
            .test
            .equations
            .get(i)
            .ok_or_else(|| Error::Shape(format!("r01: test equation {i} does not exist")))?;
        let mut rng = SplitMix64::new(self.presentation_seed ^ (i as u64 + 1));
        let mut out = Vec::with_capacity(PRESENTATIONS);
        for _ in 0..PRESENTATIONS {
            out.push(present(&mut rng, eq));
        }
        Ok(out)
    }
}

/// The kind of a term as a short tag (`v` / `c`) — used by the manifests.
pub fn kind_tag(kind: Kind) -> &'static str {
    match kind {
        Kind::Var => "v",
        Kind::Const => "c",
    }
}

/// The side tag (`L` / `R`) — used by the manifests.
pub fn side_tag(side: Side) -> &'static str {
    match side {
        Side::Left => "L",
        Side::Right => "R",
    }
}
