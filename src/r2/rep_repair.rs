//! R2-06 — the exact repair reference.
//!
//! Given a problem, a possibly corrupted trace and the earliest invalid step, the
//! reference keeps the valid prefix and **searches for a valid continuation** by exact
//! integer Gaussian elimination over the available equations, translating every
//! elimination into the rule set (`Subst`, `Solve`, `Assume`, `CloseRaa`). It never uses
//! a learned model and never sees the generator's fault metadata; a repair is returned
//! only when the independent checker (`rep_check`) accepts the complete trace.
//!
//! Unrepairable states are reported as `None`: that happens when the goal claim is not
//! entailed by the premises and the available steps (the "justified inability to repair"
//! case).

use super::rep::{
    compute, single_var_goal, visibility, Claim, LinEq, Problem, RuleKind, Step, N_VARS,
};
use super::rep_check;

/// Eliminate variables from the row set, emitting `Subst` steps. Rows are
/// `(equation, step index)` pairs; every emitted step cites the step indices.
fn eliminate(steps: &mut Vec<Step>, rows: &mut Vec<(LinEq, usize)>) -> bool {
    for pivot in 0..N_VARS {
        let p = rows
            .iter()
            .enumerate()
            .filter(|(_, (e, _))| e.coef[pivot] != 0)
            .min_by_key(|(_, (e, _))| e.nz())
            .map(|(i, _)| i);
        let p = match p {
            Some(p) => p,
            None => continue,
        };
        for r in 0..rows.len() {
            if r == p || rows[r].0.coef[pivot] == 0 {
                continue;
            }
            let (pv, rv) = (rows[p].1, rows[r].1);
            let prem = [Claim::Eq(rows[r].0), Claim::Eq(rows[p].0)];
            let res = match compute(RuleKind::Subst, &prem, &[pivot as i32], &[]) {
                Ok(Claim::Eq(e)) => e,
                _ => return false,
            };
            let idx = steps.len();
            steps.push(Step::new(
                Claim::Eq(res),
                RuleKind::Subst,
                vec![rv, pv],
                vec![pivot as i32],
            ));
            rows[r] = (res, idx);
        }
    }
    true
}

/// Emit `Solve` for `v = val` if some row has exactly that single variable.
fn solve_row(steps: &mut Vec<Step>, rows: &[(LinEq, usize)], v: usize, val: i32) -> bool {
    for (e, idx) in rows.iter() {
        if e.nz() == 1 && e.coef[v] != 0 {
            if e.rhs % e.coef[v] != 0 || e.rhs / e.coef[v] != val {
                return false;
            }
            let mut coef = [0i32; N_VARS];
            coef[v] = 1;
            steps.push(Step::new(
                Claim::Eq(LinEq::new(coef, val)),
                RuleKind::Solve,
                vec![*idx],
                vec![v as i32],
            ));
            return true;
        }
    }
    false
}

/// The exact repair: prefix `trace[..loc]` plus a valid continuation to the goal claim,
/// accepted by the independent checker. `None` when no repair exists.
pub fn repair(problem: &Problem, trace: &[Step], loc: usize) -> Option<Vec<Step>> {
    let cut = loc.min(trace.len());
    let prefix: Vec<Step> = trace[..cut].to_vec();
    let alive = visibility(&prefix);
    let mut stack: Vec<Claim> = Vec::new();
    for st in prefix.iter() {
        match st.kind {
            RuleKind::Assume => stack.push(st.claim),
            RuleKind::CloseRaa => {
                stack.pop();
            }
            _ => {}
        }
    }
    let mut steps = prefix.clone();
    let mut rows: Vec<(LinEq, usize)> = Vec::new();
    for (i, st) in prefix.iter().enumerate() {
        if alive[i] {
            if let Claim::Eq(e) = st.claim {
                rows.push((e, i));
            }
        }
    }
    for (pi, p) in problem.premises.iter().enumerate() {
        let idx = steps.len();
        steps.push(Step::new(Claim::Eq(*p), RuleKind::Given, vec![pi], vec![]));
        rows.push((*p, idx));
    }
    match problem.goal {
        Claim::Eq(_) => {
            if !stack.is_empty() {
                return None;
            }
            let (v, val) = single_var_goal(&problem.goal)?;
            if !eliminate(&mut steps, &mut rows) {
                return None;
            }
            if !solve_row(&mut steps, &rows, v, val) {
                return None;
            }
        }
        Claim::Neq(h) => {
            match stack.len() {
                0 => {
                    let idx = steps.len();
                    steps.push(Step::new(Claim::Eq(h), RuleKind::Assume, vec![], vec![]));
                    rows.push((h, idx));
                }
                1 if stack[0] == Claim::Eq(h) => {}
                _ => return None,
            }
            if !eliminate(&mut steps, &mut rows) {
                return None;
            }
            if !rows.iter().any(|(e, _)| e.is_contradiction()) {
                return None;
            }
            steps.push(Step::new(Claim::Neq(h), RuleKind::CloseRaa, vec![], vec![]));
        }
    }
    if steps.last().map(|s| s.claim) != Some(problem.goal) {
        return None;
    }
    match rep_check::check(problem, &steps) {
        v if v.valid => Some(steps),
        _ => None,
    }
}

/// True when the reference can repair the trace at the checker's earliest invalid step.
pub fn repairable(problem: &Problem, trace: &[Step]) -> bool {
    let v = rep_check::check(problem, trace);
    if v.valid {
        return true;
    }
    repair(problem, trace, v.step).is_some()
}
