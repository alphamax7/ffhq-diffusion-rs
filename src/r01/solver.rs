//! R01 minimal pilot — reference solver, handwritten policy, independent verifier.
//!
//! Three different things live here and they are deliberately separate:
//!
//! * [`reference_trace`] is the deterministic reference solver: it uses only the public
//!   primitive actions and gives the correctness / trace-length upper bound;
//! * [`handwritten_policy`] is the handwritten balancing heuristic: a fixed priority
//!   over the legal actions, no lookahead;
//! * [`verify_trace`] and [`check_substitution`] are the **independent** verifier: it
//!   replays a trace with its own transition code (it never calls
//!   [`crate::r01::equation::apply`]) and substitutes the solved root into the original
//!   equation.

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

use super::equation::{Action, Kind, Side, State, Term, BUDGET};

/// Exact comparison of two rationals by value.
fn rat_lt(a: Rational, b: Rational) -> bool {
    (a.num() as i128) * (b.den() as i128) < (b.num() as i128) * (a.den() as i128)
}

/// The same-kind pair on `list` the reference solver picks: the pair with the smallest
/// coefficients (by value), ties broken by id.
///
/// The tie-break is by the *visible* coefficient values, never by the opaque id alone:
/// an id-based choice would be unlearnable (the policy never sees ids), and equal
/// coefficients make the two choices semantically equivalent anyway.
fn first_same_kind_pair(list: &[Term]) -> Option<(u32, u32)> {
    let mut best: Option<(Rational, Rational, u32, u32)> = None;
    for i in 0..list.len() {
        for j in (i + 1)..list.len() {
            if list[i].kind != list[j].kind {
                continue;
            }
            let (mut ca, mut cb) = (list[i].coeff, list[j].coeff);
            if rat_lt(cb, ca) {
                std::mem::swap(&mut ca, &mut cb);
            }
            let (mut a, mut b) = (list[i].id, list[j].id);
            if a > b {
                std::mem::swap(&mut a, &mut b);
            }
            let better = match best {
                None => true,
                Some((ba, bb, bia, bib)) => {
                    if rat_lt(ca, ba) {
                        true
                    } else if rat_lt(ba, ca) {
                        false
                    } else if rat_lt(cb, bb) {
                        true
                    } else if rat_lt(bb, cb) {
                        false
                    } else {
                        (a, b) < (bia, bib)
                    }
                }
            };
            if better {
                best = Some((ca, cb, a, b));
            }
        }
    }
    best.map(|(_, _, a, b)| (a, b))
}

/// The next action of the deterministic reference solver, or `None` when stuck.
///
/// The order is fixed: stop at the goal; combine same-kind pairs (left first, then the
/// lexicographically smallest id pair); move constants from the left and variables from
/// the right (smallest id first); combine what is left; scale; stop.
pub fn reference_next(state: &State) -> Option<Action> {
    if state.is_goal() {
        return Some(Action::Stop);
    }
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        if let Some((a, b)) = first_same_kind_pair(list) {
            return Some(Action::Combine { side, a, b });
        }
    }
    // the amended reference strategy: move the right variable aggregate to the left
    // first, then the left constant aggregate to the right
    let right_var = state
        .right
        .iter()
        .filter(|t| t.kind == Kind::Var)
        .map(|t| t.id)
        .min();
    if let Some(id) = right_var {
        return Some(Action::Move { id });
    }
    let left_const = state
        .left
        .iter()
        .filter(|t| t.kind == Kind::Const)
        .map(|t| t.id)
        .min();
    if let Some(id) = left_const {
        return Some(Action::Move { id });
    }
    if state.left.len() > 1 {
        let mut ids: Vec<u32> = state.left.iter().map(|t| t.id).collect();
        ids.sort_unstable();
        return Some(Action::Combine { side: Side::Left, a: ids[0], b: ids[1] });
    }
    if state.right.len() > 1 {
        let mut ids: Vec<u32> = state.right.iter().map(|t| t.id).collect();
        ids.sort_unstable();
        return Some(Action::Combine { side: Side::Right, a: ids[0], b: ids[1] });
    }
    if state.left.len() == 1 && state.left[0].coeff != Rational::from_int(1) {
        return Some(Action::Scale { id: state.left[0].id });
    }
    None
}

/// The full reference trace: the actions that take `state` to the canonical goal.
///
/// `None` when the solver gets stuck or does not reach the goal within [`BUDGET`].
pub fn reference_trace(state: &State) -> Option<Vec<Action>> {
    let mut cur = state.clone();
    let mut trace = Vec::new();
    for _ in 0..BUDGET {
        let action = reference_next(&cur)?;
        trace.push(action);
        if action == Action::Stop {
            return if cur.is_goal() { Some(trace) } else { None };
        }
        cur = super::equation::apply(&cur, &action).ok()?;
    }
    None
}

/// The handwritten balancing policy: one legal action per state, no lookahead.
///
/// Same priority order as the reference solver but it never looks ahead: stop at the
/// goal, combine any same-kind pair, move a left constant, move a right variable, scale,
/// stop.
pub fn handwritten_policy(state: &State) -> Option<Action> {
    reference_next(state)
}

/// The outcome of one rollout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rollout {
    /// True when the trace ended in `Stop` at the canonical goal, every action legal,
    /// within the budget.
    pub success: bool,
    /// Actions emitted (including the final `Stop`).
    pub steps: usize,
    /// 1 when the rollout emitted an illegal action, else 0.
    pub invalid: usize,
    /// 1 when the rollout emitted `Stop` at a non-goal state, else 0.
    pub premature_stop: usize,
    /// 1 when the budget ran out, else 0.
    pub budget_out: usize,
    /// Category of the illegal action when `invalid == 1`: 0 none, 1 combine, 2 move,
    /// 3 scale, 4 stop.
    pub invalid_kind: u8,
}

/// The category tag of an action: 1 combine, 2 move, 3 scale, 4 stop.
pub fn action_tag(a: &Action) -> u8 {
    match a {
        Action::Combine { .. } => 1,
        Action::Move { .. } => 2,
        Action::Scale { .. } => 3,
        Action::Stop => 4,
    }
}

/// Roll a policy out from `state` under the action budget.
pub fn rollout<F: FnMut(&State, usize) -> Option<Action>>(
    policy: &mut F,
    state: &State,
) -> Rollout {
    let mut cur = state.clone();
    let mut steps = 0usize;
    for _ in 0..BUDGET {
        let action = match policy(&cur, BUDGET - steps) {
            Some(a) => a,
            None => {
                return Rollout {
                    success: false,
                    steps,
                    invalid: 1,
                    premature_stop: 0,
                    budget_out: 0,
                    invalid_kind: 0,
                }
            }
        };
        steps += 1;
        if !super::equation::is_legal(&cur, &action) {
            let premature = if action == Action::Stop { 1 } else { 0 };
            return Rollout {
                success: false,
                steps,
                invalid: 1,
                premature_stop: premature,
                budget_out: 0,
                invalid_kind: action_tag(&action),
            };
        }
        if action == Action::Stop {
            return Rollout {
                success: cur.is_goal(),
                steps,
                invalid: 0,
                premature_stop: 0,
                budget_out: 0,
                invalid_kind: 0,
            };
        }
        match super::equation::apply(&cur, &action) {
            Ok(next) => cur = next,
            Err(_) => {
                return Rollout {
                    success: false,
                    steps,
                    invalid: 1,
                    premature_stop: 0,
                    budget_out: 0,
                    invalid_kind: action_tag(&action),
                }
            }
        }
    }
    Rollout { success: false, steps, invalid: 0, premature_stop: 0, budget_out: 1, invalid_kind: 0 }
}

// ---- the independent verifier --------------------------------------------------------

/// A term as the verifier sees it: `(id, kind 0=var/1=const, coefficient)`.
pub type VTerm = (u32, u8, Rational);

fn v_kind(t: &Term) -> u8 {
    if t.kind == Kind::Var {
        0
    } else {
        1
    }
}

fn v_find(list: &[VTerm], id: u32) -> Option<usize> {
    list.iter().position(|t| t.0 == id)
}

fn v_is_goal(left: &[VTerm], right: &[VTerm]) -> bool {
    if left.len() != 1 {
        return false;
    }
    let t = left[0];
    if t.1 != 0 || t.2 != Rational::from_int(1) {
        return false;
    }
    match right.len() {
        0 => true,
        1 => right[0].1 == 1,
        _ => false,
    }
}

/// Independent replay of `trace` from `start`.
///
/// This function has its own transition code and never calls
/// [`crate::r01::equation::apply`] or [`crate::r01::equation::is_legal`]. It returns the
/// final `(left, right)` on success, or a reason string on the first violation.
pub fn verify_replay(start: &State, trace: &[Action]) -> Result<(Vec<VTerm>, Vec<VTerm>)> {
    let mut left: Vec<VTerm> = start.left.iter().map(|t| (t.id, v_kind(t), t.coeff)).collect();
    let mut right: Vec<VTerm> = start.right.iter().map(|t| (t.id, v_kind(t), t.coeff)).collect();
    let mut stopped = false;
    for (i, action) in trace.iter().enumerate() {
        if stopped {
            return Err(Error::State(format!("verify: action after Stop at step {i}")));
        }
        match *action {
            Action::Stop => {
                if !v_is_goal(&left, &right) {
                    return Err(Error::State(format!("verify: premature Stop at step {i}")));
                }
                stopped = true;
            }
            Action::Combine { side, a, b } => {
                if a == b {
                    return Err(Error::State(format!("verify: combine of one id at step {i}")));
                }
                // the fresh id the combined term will take: one more than the largest id
                // the state held before the action (computed before the mutable borrow)
                let mut m = 0u32;
                let mut any = false;
                for t in left.iter().chain(right.iter()) {
                    if !any || t.0 > m {
                        m = t.0;
                        any = true;
                    }
                }
                let fresh = if any { m + 1 } else { 0 };
                let list = if side == Side::Left { &mut left } else { &mut right };
                let ia = match v_find(list, a) {
                    Some(k) => k,
                    None => return Err(Error::State(format!("verify: unknown id {a} at step {i}"))),
                };
                let ib = match v_find(list, b) {
                    Some(k) => k,
                    None => return Err(Error::State(format!("verify: unknown id {b} at step {i}"))),
                };
                if list[ia].1 != list[ib].1 {
                    return Err(Error::State(format!("verify: mismatched kinds at step {i}")));
                }
                let kind = list[ia].1;
                let sum = list[ia].2.add(list[ib].2)?;
                let (lo, hi) = (list[ia].0.min(list[ib].0), list[ia].0.max(list[ib].0));
                let mut rest: Vec<VTerm> =
                    list.iter().copied().filter(|t| t.0 != lo && t.0 != hi).collect();
                if sum != Rational::from_int(0) {
                    rest.push((fresh, kind, sum));
                }
                rest.sort_unstable_by_key(|t| t.0);
                *list = rest;
            }
            Action::Move { id } => {
                let il = v_find(&left, id);
                let ir = v_find(&right, id);
                match (il, ir) {
                    (Some(k), None) => {
                        let t = left.remove(k);
                        let neg = Rational::from_int(0).sub(t.2)?;
                        right.push((t.0, t.1, neg));
                        right.sort_unstable_by_key(|x| x.0);
                    }
                    (None, Some(k)) => {
                        let t = right.remove(k);
                        let neg = Rational::from_int(0).sub(t.2)?;
                        left.push((t.0, t.1, neg));
                        left.sort_unstable_by_key(|x| x.0);
                    }
                    _ => {
                        return Err(Error::State(format!(
                            "verify: move of id {id} that is absent or on both sides at step {i}"
                        )))
                    }
                }
            }
            Action::Scale { id } => {
                if left.len() != 1 || left[0].0 != id || left[0].1 != 0 {
                    return Err(Error::State(format!(
                        "verify: scale of id {id} when it is not the sole left variable at step {i}"
                    )));
                }
                let c = left[0].2;
                if c == Rational::from_int(0) {
                    return Err(Error::State(format!("verify: scale by zero at step {i}")));
                }
                for t in left.iter_mut() {
                    t.2 = t.2.div(c)?;
                }
                for t in right.iter_mut() {
                    t.2 = t.2.div(c)?;
                }
            }
        }
    }
    if !stopped {
        return Err(Error::State("verify: the trace does not end with Stop".into()));
    }
    Ok((left, right))
}

/// The solved root of a final state: the right-hand constant (`0` when the right side
/// is empty).
pub fn solved_root(left: &[VTerm], right: &[VTerm]) -> Result<Rational> {
    if !v_is_goal(left, right) {
        return Err(Error::State("verify: the final state is not the canonical goal".into()));
    }
    Ok(if right.is_empty() { Rational::from_int(0) } else { right[0].2 })
}

/// Substitute `root` into the **original** equation and check both sides are equal.
pub fn check_substitution(start: &State, root: Rational) -> Result<()> {
    let mut lv = Rational::from_int(0);
    let mut lc = Rational::from_int(0);
    let mut rv = Rational::from_int(0);
    let mut rc = Rational::from_int(0);
    for t in &start.left {
        match t.kind {
            Kind::Var => lv = lv.add(t.coeff)?,
            Kind::Const => lc = lc.add(t.coeff)?,
        }
    }
    for t in &start.right {
        match t.kind {
            Kind::Var => rv = rv.add(t.coeff)?,
            Kind::Const => rc = rc.add(t.coeff)?,
        }
    }
    let lhs = lv.mul(root)?.add(lc)?;
    let rhs = rv.mul(root)?.add(rc)?;
    if lhs != rhs {
        return Err(Error::State(format!(
            "verify: substitution of x = {} fails ({} != {})",
            root.to_text(),
            lhs.to_text(),
            rhs.to_text()
        )));
    }
    Ok(())
}

/// The complete independent check of one trace: replay, goal, substitution, budget.
pub fn verify_trace(start: &State, trace: &[Action]) -> Result<()> {
    if trace.len() > BUDGET {
        return Err(Error::State(format!(
            "verify: trace has {} actions, the budget is {BUDGET}",
            trace.len()
        )));
    }
    if trace.last() != Some(&Action::Stop) {
        return Err(Error::State("verify: the trace does not end with Stop".into()));
    }
    let (left, right) = verify_replay(start, trace)?;
    let root = solved_root(&left, &right)?;
    check_substitution(start, root)
}
