//! R01 minimal pilot — the model-visible encoding of a state and its candidates.
//!
//! The policy never sees an id, a root, an aggregate sum, an oracle output or a future
//! action. What it sees is:
//!
//! * the terms, as features: `[present, is_var, coeff/5 (clipped to ±5), is_left]`;
//! * the candidate actions, as features: a four-way type one-hot
//!   (`combine`, `move`, `scale`, `stop`) followed by the term features of the one or two
//!   arguments (`combine` has two, `move`/`scale` one, `stop` none — zero-padded).
//!
//! Two state views are built:
//!
//! * **ordered slots** (`state_slots`): 12 slots — left terms in slots 0..5, right terms
//!   in slots 6..11, in list order, 4 features each (48 floats). The order is visible,
//!   which is what the order-sensitive MLP consumes;
//! * **set rows** (`state_set`): one row of 3 features per term (`is_var, coeff/5,
//!   is_left`), no positional information at all, which is what the permutation-aware
//!   set encoder pools.

use crate::reasoning::rational::Rational;

use super::equation::{candidates, Action, Kind, Side, State};

/// Slots of the ordered view (6 left + 6 right).
pub const SLOTS: usize = 12;
/// Slots per side in the ordered view.
pub const SLOTS_PER_SIDE: usize = 6;
/// Features per slot in the ordered view.
pub const D_T: usize = 4;
/// Features per term in the set view.
pub const SET_D: usize = 3;
/// Features per candidate action.
pub const D_C: usize = 12;

/// The coefficient feature: `coeff / 5`, clipped to `[-5, 5]`.
pub fn coeff_feature(c: Rational) -> f32 {
    let v = c.num() as f32 / c.den() as f32 / 5.0;
    if v > 5.0 {
        5.0
    } else if v < -5.0 {
        -5.0
    } else {
        v
    }
}

/// The four features of a term: `[present, is_var, coeff/5, is_left]`.
pub fn term_features(kind: Kind, coeff: Rational, side: Side) -> [f32; 4] {
    [
        1.0,
        if kind == Kind::Var { 1.0 } else { 0.0 },
        coeff_feature(coeff),
        if side == Side::Left { 1.0 } else { 0.0 },
    ]
}

/// The ordered view: `SLOTS * D_T` floats. Left terms fill slots 0..5 in list order,
/// right terms fill slots 6..11 in list order; an unused slot is all zeros.
pub fn state_slots(state: &State) -> Vec<f32> {
    let mut out = vec![0f32; SLOTS * D_T];
    for (k, t) in state.left.iter().take(SLOTS_PER_SIDE).enumerate() {
        let f = term_features(t.kind, t.coeff, Side::Left);
        out[k * D_T..k * D_T + D_T].copy_from_slice(&f);
    }
    for (k, t) in state.right.iter().take(SLOTS_PER_SIDE).enumerate() {
        let at = SLOTS_PER_SIDE + k;
        let f = term_features(t.kind, t.coeff, Side::Right);
        out[at * D_T..at * D_T + D_T].copy_from_slice(&f);
    }
    out
}

/// The set view: `rows * SET_D` floats, one row per term, left terms first.
///
/// Returns `(features, rows)`. There is no positional information in the rows, so any
/// permutation of the terms produces the same multiset of rows.
pub fn state_set(state: &State) -> (Vec<f32>, usize) {
    let n = state.len();
    let mut out = Vec::with_capacity(n * SET_D);
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        for t in list {
            out.push(if t.kind == Kind::Var { 1.0 } else { 0.0 });
            out.push(coeff_feature(t.coeff));
            out.push(if side == Side::Left { 1.0 } else { 0.0 });
        }
    }
    (out, n)
}

/// The candidate actions of `state` and their feature rows (`n * D_C` floats), in the
/// fixed order of [`crate::r01::equation::candidates`].
pub fn candidate_features(state: &State) -> (Vec<Action>, Vec<f32>) {
    let acts = candidates(state);
    let mut rows = Vec::with_capacity(acts.len() * D_C);
    for a in &acts {
        let mut row = [0f32; D_C];
        match *a {
            Action::Combine { side, a: ia, b: ib } => {
                row[0] = 1.0;
                if let (Some((_, ta)), Some((_, tb))) = (state.find(ia), state.find(ib)) {
                    let fa = term_features(ta.kind, ta.coeff, side);
                    let fb = term_features(tb.kind, tb.coeff, side);
                    // CombinePair is commutative: the two feature blocks are ordered by
                    // their semantic content, never by the opaque id, so swapping the two
                    // ids cannot swap the slots (R01_REPORT_AUDIT §4).
                    let (first, second) = if feature_le(&fa, &fb) { (fa, fb) } else { (fb, fa) };
                    row[4..8].copy_from_slice(&first);
                    row[8..12].copy_from_slice(&second);
                }
            }
            Action::Move { id } => {
                row[1] = 1.0;
                if let Some((side, t)) = state.find(id) {
                    row[4..8].copy_from_slice(&term_features(t.kind, t.coeff, side));
                }
            }
            Action::Scale { id } => {
                row[2] = 1.0;
                if let Some((side, t)) = state.find(id) {
                    row[4..8].copy_from_slice(&term_features(t.kind, t.coeff, side));
                }
            }
            Action::Stop => {
                row[3] = 1.0;
            }
        }
        rows.extend_from_slice(&row);
    }
    (acts, rows)
}

/// The four side/kind groups of a state, in the order (left-var, left-const,
/// right-var, right-const): for each group a mask row of `n` floats (1.0 where the term
/// belongs to the group, 0.0 otherwise) and the number of terms in it.
///
/// The row order matches [`state_set`] (left terms first, then right terms), so the
/// mask row multiplies the same term rows.
pub fn group_masks(state: &State) -> ([Vec<f32>; 4], [usize; 4]) {
    let n = state.len();
    let mut masks = [vec![0f32; n], vec![0f32; n], vec![0f32; n], vec![0f32; n]];
    let mut counts = [0usize; 4];
    let mut at = 0usize;
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        for t in list {
            let g = match (side, t.kind) {
                (Side::Left, Kind::Var) => 0,
                (Side::Left, Kind::Const) => 1,
                (Side::Right, Kind::Var) => 2,
                (Side::Right, Kind::Const) => 3,
            };
            if at < n {
                masks[g][at] = 1.0;
            }
            counts[g] += 1;
            at += 1;
        }
    }
    (masks, counts)
}

/// Lexicographic comparison of two term-feature vectors (all values finite).
fn feature_le(a: &[f32; 4], b: &[f32; 4]) -> bool {
    for k in 0..4 {
        if a[k] < b[k] {
            return true;
        }
        if a[k] > b[k] {
            return false;
        }
    }
    true
}
