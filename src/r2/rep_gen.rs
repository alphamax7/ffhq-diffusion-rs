//! R2-06 — the fault generator: problems, valid derivations, controlled fault
//! injection, hard negatives and the structural splits.
//!
//! A **problem** is a consistent, fully determined system of three linear equations in
//! `x`, `y`, `z` (triangular up to a permutation of the variables and of the premises)
//! together with a goal claim. A **valid trace** derives the goal claim with the rule
//! set of `rep.rs`. Faults are then injected at chosen steps; each injected trace is
//! accepted only when the independent checker (`rep_check`) reports exactly the intended
//! earliest invalid step and category.
//!
//! The fault classes and the categories they produce:
//!
//! | class | injection | category |
//! | --- | --- | --- |
//! | `invalid_operation` | scale by zero, solve a non-solvable equation, substitute a variable the equation lacks | `invalid_operation` |
//! | `sign_error` | flip the signs of the stated claim | `sign_error` |
//! | `arithmetic_error` | perturb a coefficient or the constant | `arithmetic_error` |
//! | `illegal_inference` | cite a step not yet derived, or cite the wrong premise | `illegal_inference` |
//! | `dropped_premise` | cite one premise fewer than the rule needs | `dropped_premise` |
//! | `wrong_substitution` | substitute from a different equation | `wrong_substitution` |
//! | `scope_violation` | cite a step after its block closed, or discharge the wrong claim | `scope_violation` |

use crate::data::sampler::SplitMix64;

use super::rep::{
    compute, single_var_goal, visibility, Claim, LinEq, Problem, RuleKind, Step, N_VARS,
};
use super::rep_check::{self, Verdict};
use super::rep_repair;

/// The splits, in report order.
pub const SPLITS: [&str; 9] = [
    "train",
    "val",
    "test",
    "fault_combo_holdout",
    "length_holdout",
    "structure_holdout",
    "position_holdout",
    "clean_hard",
    "unrecoverable",
];

/// Fault classes that do not change the length of a trace.
pub const CLASSES_PLAIN: [&str; 6] = [
    "invalid_operation",
    "sign_error",
    "arithmetic_error",
    "illegal_inference",
    "dropped_premise",
    "wrong_substitution",
];

/// All fault classes.
pub const CLASSES_ALL: [&str; 7] = [
    "invalid_operation",
    "sign_error",
    "arithmetic_error",
    "illegal_inference",
    "dropped_premise",
    "wrong_substitution",
    "scope_violation",
];

/// One injected fault.
#[derive(Clone, Debug)]
pub struct Fault {
    /// Step index of the fault.
    pub step: usize,
    /// Fault class.
    pub class: &'static str,
    /// Category the independent checker reports.
    pub cat: super::rep::Cat,
}

/// One generated instance: the problem, the (possibly corrupted) trace and the labels.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Split name.
    pub split: String,
    /// `plain` or `raa`.
    pub family: &'static str,
    /// The problem.
    pub problem: Problem,
    /// The trace handed to a system (possibly corrupted).
    pub trace: Vec<Step>,
    /// Ground truth: the trace is valid.
    pub valid: bool,
    /// Injected faults (empty for a clean trace).
    pub faults: Vec<Fault>,
    /// Earliest invalid step (None when valid).
    pub earliest: Option<usize>,
    /// Category at the earliest invalid step.
    pub cat: Option<super::rep::Cat>,
    /// The repair reference finds a checker-accepted repair.
    pub repairable: bool,
    /// Number of steps.
    pub n_steps: usize,
    /// 1, 2 or 3: how many variables the derivation solves for.
    pub goal_level: usize,
    /// Valid trace with unusual (but valid) steps.
    pub hard: bool,
    /// Canonical text of problem and trace.
    pub fingerprint: String,
}

fn rand_range(rng: &mut SplitMix64, lo: i32, hi: i32) -> i32 {
    lo + rng.below((hi - lo + 1) as usize) as i32
}

fn nonzero_coef(rng: &mut SplitMix64) -> i32 {
    let x = rand_range(rng, -3, 3);
    if x == 0 {
        1
    } else {
        x
    }
}

/// The hidden structure of a problem.
#[derive(Clone, Debug)]
pub struct Core {
    /// The premises, in their (shuffled) order.
    pub premises: Vec<LinEq>,
    /// Premise index of the row that introduces each variable.
    pub row: [usize; N_VARS],
    /// The solving order: `order[0]` is solved first.
    pub order: [usize; N_VARS],
    /// The unique solution.
    pub val: [i32; N_VARS],
}

fn make_core(rng: &mut SplitMix64) -> Core {
    let mut order = [0usize, 1, 2];
    for i in (1..3).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    let mut val = [0i32; N_VARS];
    for v in 0..N_VARS {
        val[v] = rand_range(rng, -3, 3);
    }
    let (a, b, c) = (order[0], order[1], order[2]);
    let ca = 1 + rng.below(3) as i32;
    let cb = 1 + rng.below(3) as i32;
    let cc = 1 + rng.below(3) as i32;
    let ca1 = nonzero_coef(rng);
    let cb1 = nonzero_coef(rng);
    let ca2 = nonzero_coef(rng);
    let mut row_a = LinEq::zero();
    row_a.coef[a] = ca;
    row_a.rhs = ca * val[a];
    let mut row_b = LinEq::zero();
    row_b.coef[b] = cb;
    row_b.coef[a] = ca1;
    row_b.rhs = cb * val[b] + ca1 * val[a];
    let mut row_c = LinEq::zero();
    row_c.coef[c] = cc;
    row_c.coef[b] = cb1;
    row_c.coef[a] = ca2;
    row_c.rhs = cc * val[c] + cb1 * val[b] + ca2 * val[a];
    let mut pos = [0usize, 1, 2];
    for i in (1..3).rev() {
        let j = rng.below(i + 1);
        pos.swap(i, j);
    }
    let mut premises = vec![LinEq::zero(); 3];
    premises[pos[0]] = row_a;
    premises[pos[1]] = row_b;
    premises[pos[2]] = row_c;
    let mut row = [0usize; N_VARS];
    row[a] = pos[0];
    row[b] = pos[1];
    row[c] = pos[2];
    Core {
        premises,
        row,
        order,
        val,
    }
}

fn push_given(steps: &mut Vec<Step>, core: &Core, var: usize) -> usize {
    let idx = steps.len();
    let pi = core.row[var];
    steps.push(Step::new(
        Claim::Eq(core.premises[pi]),
        RuleKind::Given,
        vec![pi],
        vec![],
    ));
    idx
}

fn push_rule(
    steps: &mut Vec<Step>,
    kind: RuleKind,
    prem: Vec<usize>,
    args: Vec<i32>,
    premises: &[LinEq],
) -> usize {
    let claims: Vec<Claim> = prem.iter().map(|&j| steps[j].claim).collect();
    let c = compute(kind, &claims, &args, premises).expect("canonical derivation is applicable");
    let idx = steps.len();
    steps.push(Step::new(c, kind, prem, args));
    idx
}

/// The canonical derivation: solve `order[0]`, substitute it, solve `order[1]`, and so on.
fn base_trace(core: &Core, level: usize) -> Vec<Step> {
    let a = core.order[0];
    let b = core.order[1];
    let c = core.order[2];
    let mut steps: Vec<Step> = Vec::new();
    let s0 = push_given(&mut steps, core, a);
    let s1 = push_rule(&mut steps, RuleKind::Solve, vec![s0], vec![a as i32], &core.premises);
    if level >= 2 {
        let s2 = push_given(&mut steps, core, b);
        let s3 = push_rule(
            &mut steps,
            RuleKind::Subst,
            vec![s2, s1],
            vec![a as i32],
            &core.premises,
        );
        let s4 = push_rule(&mut steps, RuleKind::Solve, vec![s3], vec![b as i32], &core.premises);
        if level >= 3 {
            let s5 = push_given(&mut steps, core, c);
            let s6 = push_rule(
                &mut steps,
                RuleKind::Subst,
                vec![s5, s1],
                vec![a as i32],
                &core.premises,
            );
            let s7 = push_rule(
                &mut steps,
                RuleKind::Subst,
                vec![s6, s4],
                vec![b as i32],
                &core.premises,
            );
            let _ = push_rule(&mut steps, RuleKind::Solve, vec![s7], vec![c as i32], &core.premises);
        }
    }
    steps
}

/// Insert `extra` at position `at`, shifting the premise indices of the later steps.
fn insert_at(trace: &[Step], at: usize, extra: &[Step]) -> Vec<Step> {
    let mut out: Vec<Step> = Vec::new();
    for (i, st) in trace.iter().enumerate() {
        if i == at {
            for e in extra {
                out.push(e.clone());
            }
        }
        let mut s = st.clone();
        if s.kind != RuleKind::Given {
            for p in s.prem.iter_mut() {
                if *p >= at {
                    *p += extra.len();
                }
            }
        }
        out.push(s);
    }
    if at >= trace.len() {
        for e in extra {
            out.push(e.clone());
        }
    }
    out
}

/// A random valid step citing only steps before `at` (the "hard negative" and
/// "ambiguous but valid" augmentation).
fn extra_valid_step(
    trace: &[Step],
    core: &Core,
    at: usize,
    rng: &mut SplitMix64,
) -> Option<Step> {
    if at == 0 {
        return None;
    }
    let pick = |rng: &mut SplitMix64, n: usize| rng.below(n);
    let kind = rng.below(7);
    let eqs: Vec<usize> = (0..at)
        .filter(|&j| matches!(trace[j].claim, Claim::Eq(_)))
        .collect();
    match kind {
        0 => {
            let pi = pick(rng, core.premises.len());
            Some(Step::new(
                Claim::Eq(core.premises[pi]),
                RuleKind::Given,
                vec![pi],
                vec![],
            ))
        }
        1 => {
            let s = pick(rng, at);
            let c = compute(RuleKind::Neg, &[trace[s].claim], &[], &[]).ok()?;
            Some(Step::new(c, RuleKind::Neg, vec![s], vec![]))
        }
        2 => {
            if eqs.is_empty() {
                return None;
            }
            let s = eqs[pick(rng, eqs.len())];
            let f = if rng.below(2) == 0 { -1 } else { 2 };
            let c = compute(RuleKind::Scale, &[trace[s].claim], &[f], &[]).ok()?;
            Some(Step::new(c, RuleKind::Scale, vec![s], vec![f]))
        }
        3 | 4 => {
            if eqs.len() < 2 {
                return None;
            }
            let i = eqs[pick(rng, eqs.len())];
            let mut j = eqs[pick(rng, eqs.len())];
            if i == j {
                j = eqs[(eqs.iter().position(|&x| x == j).unwrap() + 1) % eqs.len()];
            }
            let k = if kind == 3 { RuleKind::AddEq } else { RuleKind::SubEq };
            let c = compute(k, &[trace[i].claim, trace[j].claim], &[], &[]).ok()?;
            Some(Step::new(c, k, vec![i, j], vec![]))
        }
        5 => {
            if eqs.len() < 2 {
                return None;
            }
            let p = eqs[pick(rng, eqs.len())];
            let q = eqs[pick(rng, eqs.len())];
            if p == q {
                return None;
            }
            let v = pick(rng, N_VARS);
            let c = compute(
                RuleKind::Subst,
                &[trace[p].claim, trace[q].claim],
                &[v as i32],
                &[],
            )
            .ok()?;
            Some(Step::new(c, RuleKind::Subst, vec![p, q], vec![v as i32]))
        }
        _ => {
            // solve any single-variable equation that is available
            if eqs.is_empty() {
                return None;
            }
            let s = eqs[pick(rng, eqs.len())];
            let v = pick(rng, N_VARS);
            let c = compute(RuleKind::Solve, &[trace[s].claim], &[v as i32], &[]).ok()?;
            Some(Step::new(c, RuleKind::Solve, vec![s], vec![v as i32]))
        }
    }
}

/// Append `k` valid but unusual steps before the last step of the trace.
fn augment(trace: &[Step], core: &Core, k: usize, rng: &mut SplitMix64) -> Vec<Step> {
    let mut cur = trace.to_vec();
    let mut added = 0usize;
    let mut tries = 0usize;
    while added < k && tries < 200 {
        tries += 1;
        if cur.len() < 2 {
            break;
        }
        let at = 1 + rng.below(cur.len() - 1);
        if let Some(s) = extra_valid_step(&cur, core, at, rng) {
            cur = insert_at(&cur, at, &[s]);
            added += 1;
        }
    }
    cur
}

/// Wrap a valid derivation in a proof-by-contradiction block whose goal is the negation
/// of the false hypothesis `goal_var = value + 1`.
fn wrap_raa(trace: &[Step], problem: &Problem) -> Option<(Vec<Step>, Problem)> {
    let (v, val) = single_var_goal(&problem.goal)?;
    let mut coef = [0i32; N_VARS];
    coef[v] = 1;
    let hyp = LinEq::new(coef, val + 1);
    let mut steps = trace.to_vec();
    let goal_step = steps.len() - 1;
    let a = steps.len();
    steps.push(Step::new(Claim::Eq(hyp), RuleKind::Assume, vec![], vec![]));
    let contra = compute(
        RuleKind::SubEq,
        &[steps[goal_step].claim, steps[a].claim],
        &[],
        &[],
    )
    .ok()?;
    steps.push(Step::new(contra, RuleKind::SubEq, vec![goal_step, a], vec![]));
    steps.push(Step::new(Claim::Neq(hyp), RuleKind::CloseRaa, vec![], vec![]));
    let mut p2 = problem.clone();
    p2.goal = Claim::Neq(hyp);
    Some((steps, p2))
}

fn cat_of(class: &str) -> super::rep::Cat {
    use super::rep::Cat::*;
    match class {
        "invalid_operation" => InvalidOperation,
        "sign_error" => SignError,
        "arithmetic_error" => ArithmeticError,
        "illegal_inference" => IllegalInference,
        "dropped_premise" => DroppedPremise,
        "wrong_substitution" => WrongSubstitution,
        "scope_violation" => ScopeViolation,
        _ => unreachable!("unknown fault class"),
    }
}

/// All single-step mutations of the given class at the given site, each with the step
/// index the mutation is expected to break.
fn mutations(
    trace: &[Step],
    problem: &Problem,
    site: usize,
    class: &str,
) -> Vec<(Vec<Step>, usize)> {
    use super::rep::Cat;
    let mut out: Vec<(Vec<Step>, usize)> = Vec::new();
    if site >= trace.len() {
        return out;
    }
    let st = &trace[site];
    let alive = visibility(trace);
    let mut push = |t: Vec<Step>, at: usize| out.push((t, at));
    match class {
        "invalid_operation" => match st.kind {
            RuleKind::Scale => {
                let mut t = trace.to_vec();
                t[site].args[0] = 0;
                push(t, site);
            }
            RuleKind::Solve => {
                let v = st.args[0];
                for j in 0..site {
                    if !alive[j] {
                        continue;
                    }
                    if compute(RuleKind::Solve, &[trace[j].claim], &[v], &[]).is_err() {
                        let mut t = trace.to_vec();
                        t[site].prem[0] = j;
                        push(t, site);
                    }
                }
            }
            RuleKind::Subst => {
                let q = trace[st.prem[1]].claim;
                if let Claim::Eq(qe) = q {
                    for v2 in 0..N_VARS {
                        if v2 as i32 != st.args[0] && qe.coef[v2] == 0 {
                            let mut t = trace.to_vec();
                            t[site].args[0] = v2 as i32;
                            push(t, site);
                        }
                    }
                }
            }
            _ => {}
        },
        "sign_error" => {
            for alt in super::rep::sign_variants(&st.claim) {
                let mut t = trace.to_vec();
                t[site].claim = alt;
                push(t, site);
            }
        }
        "arithmetic_error" => {
            let e = st.claim.lin();
            let mk = |x: LinEq| -> Claim {
                match st.claim {
                    Claim::Eq(_) => Claim::Eq(x),
                    Claim::Neq(_) => Claim::Neq(x),
                }
            };
            let mut alts: Vec<LinEq> = Vec::new();
            for d in [1i32, -1, 2, -2] {
                alts.push(LinEq {
                    coef: e.coef,
                    rhs: e.rhs + d,
                });
                alts.push(e.scale(2));
                alts.push(e.scale(-1));
            }
            for k in 0..N_VARS {
                for d in [1i32, -1, 2] {
                    let mut c = e.coef;
                    c[k] += d;
                    alts.push(LinEq { coef: c, rhs: e.rhs });
                }
            }
            for a in alts {
                let cl = mk(a);
                if cl != st.claim {
                    let mut t = trace.to_vec();
                    t[site].claim = cl;
                    push(t, site);
                }
            }
        }
        "illegal_inference" => {
            if st.kind == RuleKind::Given {
                for j in 0..problem.premises.len() {
                    if j != st.prem[0] && problem.premises[j] != problem.premises[st.prem[0]] {
                        let mut t = trace.to_vec();
                        t[site].prem[0] = j;
                        push(t, site);
                    }
                }
            } else if st.kind.arity() >= 1 {
                let mut t = trace.to_vec();
                t[site].prem[0] = site + 1;
                push(t, site);
            }
        }
        "dropped_premise" => {
            if st.kind.arity() >= 1 {
                let mut t = trace.to_vec();
                t[site].prem.pop();
                push(t, site);
            }
        }
        "wrong_substitution" => {
            if st.kind == RuleKind::Subst {
                let v = st.args[0];
                for j in 0..site {
                    if j == st.prem[1] || j == st.prem[0] || !alive[j] {
                        continue;
                    }
                    let alt = vec![trace[st.prem[0]].claim, trace[j].claim];
                    if let Ok(c) = compute(RuleKind::Subst, &alt, &[v], &[]) {
                        if c != st.claim {
                            // the step still cites the same premises but states the
                            // claim that substituting from a different equation gives
                            let mut t = trace.to_vec();
                            t[site].claim = c;
                            push(t, site);
                        }
                    }
                }
            }
        }
        "scope_violation" => {
            if st.kind == RuleKind::CloseRaa {
                // discharge the hypothesis itself instead of its negation
                let mut t = trace.to_vec();
                t[site].claim = st.claim.negate();
                push(t, site);
            } else if st.kind == RuleKind::Assume {
                // append a step after the block that cites the closed assumption
                let mut t = trace.to_vec();
                let idx = t.len();
                if let Ok(c) = compute(RuleKind::Neg, &[t[site].claim], &[], &[]) {
                    t.push(Step::new(c, RuleKind::Neg, vec![site], vec![]));
                    push(t, idx);
                }
            }
        }
        _ => {}
    }
    let _ = Cat::InvalidOperation;
    out
}

/// Try to inject one fault of `class` at one of the allowed sites. Returns the mutated
/// trace and the fault, accepted only when the independent checker reports exactly the
/// intended earliest step and category.
fn inject(
    trace: &[Step],
    problem: &Problem,
    class: &'static str,
    sites: &[usize],
    rng: &mut SplitMix64,
) -> Option<(Vec<Step>, Fault)> {
    let want = cat_of(class);
    let mut order: Vec<usize> = sites.to_vec();
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    for site in order {
        let mut cands = mutations(trace, problem, site, class);
        for i in (1..cands.len()).rev() {
            let j = rng.below(i + 1);
            cands.swap(i, j);
        }
        for (t, at) in cands {
            let v = rep_check::check(problem, &t);
            if !v.valid && v.step == at && v.cat == Some(want) {
                return Some((
                    t,
                    Fault {
                        step: at,
                        class,
                        cat: want,
                    },
                ));
            }
        }
    }
    None
}

fn fingerprint(problem: &Problem, trace: &[Step]) -> String {
    format!("{}\n{}", problem.to_text(), super::rep::trace_text(trace))
}

/// Build one instance from a core, a level and an augmentation count.
fn build_instance(
    split: &str,
    family: &'static str,
    core: &Core,
    level: usize,
    aug: usize,
    rng: &mut SplitMix64,
) -> (Problem, Vec<Step>, bool) {
    let base = base_trace(core, level);
    let goal = base.last().unwrap().claim;
    let problem = Problem {
        premises: core.premises.clone(),
        goal,
    };
    let mut trace = if aug > 0 {
        augment(&base, core, aug, rng)
    } else {
        base
    };
    let mut hard = aug > 0;
    if family == "raa" {
        if let Some((t, p)) = wrap_raa(&trace, &problem) {
            trace = t;
            let p2 = p;
            return (p2, trace, hard);
        }
    }
    let _ = &mut hard;
    (problem, trace, hard)
}

fn finish(
    split: &str,
    family: &'static str,
    problem: Problem,
    trace: Vec<Step>,
    faults: Vec<Fault>,
    level: usize,
    hard: bool,
) -> Instance {
    let verdict = rep_check::check(&problem, &trace);
    let (valid, earliest, cat) = if verdict.valid {
        (true, None, None)
    } else {
        (false, Some(verdict.step), verdict.cat)
    };
    let repairable = if valid {
        true
    } else {
        rep_repair::repair(&problem, &trace, verdict.step).is_some()
    };
    Instance {
        split: split.to_string(),
        family,
        fingerprint: fingerprint(&problem, &trace),
        n_steps: trace.len(),
        problem,
        trace,
        valid,
        faults,
        earliest,
        cat,
        repairable,
        goal_level: level,
        hard,
    }
}

fn sites_all(len: usize) -> Vec<usize> {
    (1..len.saturating_sub(1)).collect()
}

fn make_split(split: &str, n: usize, rng: &mut SplitMix64) -> Vec<Instance> {
    let mut out: Vec<Instance> = Vec::new();
    let mut attempts = 0usize;
    while out.len() < n && attempts < n * 40 {
        attempts += 1;
        match split {
            "train" | "val" | "test" => {
                let level = if rng.below(2) == 0 { 2 } else { 3 };
                let core = make_core(rng);
                let clean = rng.below(100) < 20;
                let aug = if rng.below(100) < 15 { 1 + rng.below(2) } else { 0 };
                let (problem, trace, hard) = build_instance(split, "plain", &core, level, aug, rng);
                if clean {
                    if rep_check::check(&problem, &trace).valid {
                        out.push(finish(split, "plain", problem, trace, vec![], level, hard));
                    }
                    continue;
                }
                let class = CLASSES_PLAIN[rng.below(CLASSES_PLAIN.len())];
                let sites = sites_all(trace.len());
                if sites.is_empty() {
                    continue;
                }
                if let Some((t, f)) = inject(&trace, &problem, class, &sites, rng) {
                    out.push(finish(split, "plain", problem, t, vec![f], level, hard));
                }
            }
            "fault_combo_holdout" => {
                let level = if rng.below(2) == 0 { 2 } else { 3 };
                let core = make_core(rng);
                let (problem, trace, _) = build_instance(split, "plain", &core, level, 0, rng);
                let k = if rng.below(2) == 0 { 2 } else { 3 };
                let mut sites = sites_all(trace.len());
                if sites.len() < k {
                    continue;
                }
                // draw k distinct sites in increasing order
                for i in (1..sites.len()).rev() {
                    let j = rng.below(i + 1);
                    sites.swap(i, j);
                }
                sites.truncate(k);
                sites.sort_unstable();
                // inject the latest site first: the earliest invalid step is then always
                // the fault being injected, so every injection is verifiable on its own
                sites.reverse();
                let mut cur = trace.clone();
                let mut faults: Vec<Fault> = Vec::new();
                let mut ok = true;
                for &s in sites.iter() {
                    let class = CLASSES_PLAIN[rng.below(CLASSES_PLAIN.len())];
                    match inject(&cur, &problem, class, &[s], rng) {
                        Some((t, f)) => {
                            cur = t;
                            faults.push(f);
                        }
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    continue;
                }
                faults.sort_by_key(|f| f.step);
                let v: Verdict = rep_check::check(&problem, &cur);
                if v.valid || Some(v.step) != Some(faults[0].step) || v.cat != Some(faults[0].cat) {
                    continue;
                }
                out.push(finish(split, "plain", problem, cur, faults, level, false));
            }
            "length_holdout" => {
                let short = rng.below(2) == 0;
                let core = make_core(rng);
                let (level, aug) = if short {
                    (1, 0)
                } else {
                    (3, 5 + rng.below(5))
                };
                let (problem, trace, hard) = build_instance(split, "plain", &core, level, aug, rng);
                let class = CLASSES_PLAIN[rng.below(CLASSES_PLAIN.len())];
                let sites = sites_all(trace.len());
                if sites.is_empty() {
                    continue;
                }
                if let Some((t, f)) = inject(&trace, &problem, class, &sites, rng) {
                    out.push(finish(split, "plain", problem, t, vec![f], level, hard));
                }
            }
            "structure_holdout" => {
                let level = if rng.below(2) == 0 { 2 } else { 3 };
                let core = make_core(rng);
                let (problem, trace, hard) = build_instance(split, "raa", &core, level, 0, rng);
                let clean = rng.below(100) < 20;
                if clean {
                    if rep_check::check(&problem, &trace).valid {
                        out.push(finish(split, "raa", problem, trace, vec![], level, hard));
                    }
                    continue;
                }
                let class = CLASSES_ALL[rng.below(CLASSES_ALL.len())];
                let mut sites = sites_all(trace.len());
                if class == "scope_violation" {
                    // only the block steps (assume / close) and the appended step
                    sites = (0..trace.len())
                        .filter(|&i| matches!(trace[i].kind, RuleKind::Assume | RuleKind::CloseRaa))
                        .collect();
                }
                if sites.is_empty() {
                    continue;
                }
                if let Some((t, f)) = inject(&trace, &problem, class, &sites, rng) {
                    out.push(finish(split, "raa", problem, t, vec![f], level, hard));
                }
            }
            "position_holdout" => {
                let level = if rng.below(2) == 0 { 2 } else { 3 };
                let core = make_core(rng);
                let (problem, trace, _) = build_instance(split, "plain", &core, level, 0, rng);
                let classes = [
                    "sign_error",
                    "arithmetic_error",
                    "illegal_inference",
                    "dropped_premise",
                    "invalid_operation",
                ];
                let class = classes[rng.below(classes.len())];
                let site = if rng.below(2) == 0 { 0 } else { trace.len() - 1 };
                if let Some((t, f)) = inject(&trace, &problem, class, &[site], rng) {
                    out.push(finish(split, "plain", problem, t, vec![f], level, false));
                }
            }
            "clean_hard" => {
                let level = if rng.below(2) == 0 { 2 } else { 3 };
                let family = if rng.below(2) == 0 { "plain" } else { "raa" };
                let core = make_core(rng);
                let (problem, trace, hard) = build_instance(split, family, &core, level, 2, rng);
                if rep_check::check(&problem, &trace).valid {
                    out.push(finish(split, family, problem, trace, vec![], level, hard));
                }
            }
            "unrecoverable" => {
                let level = 3;
                let core = make_core(rng);
                let (problem, trace, _) = build_instance(split, "plain", &core, level, 0, rng);
                // a false goal: the last step claims a value the premises contradict
                let (v, val) = match single_var_goal(&problem.goal) {
                    Some(x) => x,
                    None => continue,
                };
                let mut coef = [0i32; N_VARS];
                coef[v] = 1;
                let bad = LinEq::new(coef, val + 2);
                let mut t = trace.clone();
                let last = t.len() - 1;
                t[last].claim = Claim::Eq(bad);
                let mut p2 = problem.clone();
                p2.goal = Claim::Eq(bad);
                let v2 = rep_check::check(&p2, &t);
                if v2.valid || v2.step != last {
                    continue;
                }
                let inst = finish(
                    split,
                    "plain",
                    p2,
                    t,
                    vec![Fault {
                        step: last,
                        class: "false_goal",
                        cat: v2.cat.unwrap(),
                    }],
                    level,
                    false,
                );
                if inst.repairable {
                    continue;
                }
                out.push(inst);
            }
            _ => break,
        }
    }
    out
}

/// Generate the whole manifest deterministically.
pub fn generate_manifest() -> Vec<Instance> {
    let mut out: Vec<Instance> = Vec::new();
    let plan: [(&str, usize, u64); 9] = [
        ("train", 1200, 0x5236_0001),
        ("val", 300, 0x5236_0002),
        ("test", 300, 0x5236_0003),
        ("fault_combo_holdout", 250, 0x5236_0004),
        ("length_holdout", 250, 0x5236_0005),
        ("structure_holdout", 250, 0x5236_0006),
        ("position_holdout", 250, 0x5236_0007),
        ("clean_hard", 300, 0x5236_0008),
        ("unrecoverable", 200, 0x5236_0009),
    ];
    for (name, n, seed) in plan {
        let mut rng = SplitMix64::new(seed);
        out.extend(make_split(name, n, &mut rng));
    }
    out
}

/// Counts per split.
pub fn split_counts(m: &[Instance]) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// A digest of the canonical texts of a split.
pub fn split_digest(m: &[Instance], split: &str) -> String {
    let texts: Vec<String> = m
        .iter()
        .filter(|i| i.split == split)
        .map(|i| i.fingerprint.clone())
        .collect();
    super::rep::digest(&texts)
}

/// Counts of fault classes in a split.
pub fn class_counts(m: &[Instance], split: &str) -> Vec<(String, usize)> {
    let mut names: Vec<String> = CLASSES_ALL.iter().map(|s| s.to_string()).collect();
    names.push("false_goal".to_string());
    names
        .iter()
        .map(|c| {
            (
                c.clone(),
                m.iter()
                    .filter(|i| i.split == split && i.faults.iter().any(|f| f.class == c.as_str()))
                    .count(),
            )
        })
        .collect()
}

/// Mean trace length of a split.
pub fn mean_len(m: &[Instance], split: &str) -> f64 {
    let xs: Vec<f64> = m
        .iter()
        .filter(|i| i.split == split)
        .map(|i| i.n_steps as f64)
        .collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}
