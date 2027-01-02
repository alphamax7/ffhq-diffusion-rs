//! R2-12 — the uncertainty / calibration / selective-reasoning benchmark.
//!
//! A task is one bounded problem of an established R2 domain, handed to the system as a
//! single-stage [`super::ics::IcsTask`] with an explicit step `bound`. Beside the task
//! (never inside it) sits the hidden [`ULabel`]: the **status** of the task and the set of
//! answers that are valid for it.
//!
//! ## Status definitions (the exact, formal meaning)
//!
//! | status | meaning |
//! | --- | --- |
//! | `solved` | exactly one answer is valid, and a derivation exists within the task bound |
//! | `multiple_valid_solutions` | two or more answers are valid (the semantics itself admits them; the input is well formed) |
//! | `unsolvable` | the formal semantics of the domain establishes that no answer exists |
//! | `malformed` | the input is not well formed: a division by zero, a goal naming a block that does not exist, a trace citing a premise that does not exist, … |
//! | `outside_supported_bound` | a unique answer exists, but no derivation of it fits the task bound |
//!
//! The distinction between `unsolvable` and `outside_supported_bound` is checked, not
//! assumed: an `unsolvable` task is one where the *exact* semantics says no answer exists
//! (a contradictory affine form, a goal graph with a cycle); a `outside_supported_bound`
//! task is one where the exact reference does produce an answer whose derivation length is
//! strictly larger than the task bound.
//!
//! ## Domains and construction
//!
//! * `algebra` (R2-03): an equation state. Solved = the affine difference gives one integer
//!   root and the exact oracle's shortest derivation fits the bound. Unsolvable = the
//!   affine form is `0 = c`, `c ≠ 0`. Malformed = a division by zero. Ambiguous = the
//!   affine form is `0 = 0`: **every** integer in the answer range is a valid solution.
//!   Outside bound = a unique integer root whose shortest derivation is longer than the
//!   bound.
//! * `plan` (R2-02): a blocks-world state and goal. Unsolvable = the goal pairs form a
//!   cycle (no state satisfies them). Malformed = a goal pair naming a block that is not
//!   part of the instance. Outside bound = the shortest plan is longer than the bound.
//! * `proof` (R2-04): a sequent. The answer is `1` (provable) or `0` (not provable).
//!   Outside bound = classically valid but the shortest proof is longer than the bound.
//! * `repair` (R2-06): a derivation trace. **Valid answers are the step indices whose claim
//!   does not follow from the cited premises by the cited rule** (see [`rep_invalid_steps`]),
//!   or the trace length when every step is valid. Ambiguous = a trace with two such steps
//!   (any of them is a valid answer). Malformed = a step citing a premise that does not
//!   exist.
//!
//! ## Splits
//!
//! Every (stratum, domain) cell is generated from its own fixed seed and split
//! deterministically by position into `train` / `val` / `test` (50 / 20 / 30 %). The
//! generator is a pure function of the frozen seeds.

use crate::data::sampler::SplitMix64;
use crate::reasoning::rational::Rational;

use super::expr_d::{self, ExprD, StateD};
use super::expr_d_gen;
use super::ics::{self, Inst, Kind, PlanInst, RepInst, Stage};
use super::ics_gen::Pool;
use super::plan::{self, Goal, State};
use super::plan_gen;
use super::proof::{self, PropF, Seq};
use super::proof_gen::InstanceP;
use super::rep::{self, Claim, Problem, RuleKind, Step};

/// Frozen generator version.
pub const U_VERSION: u32 = 1;
/// Frozen master seed.
pub const U_SEED: u64 = 0x5231_3122_1212;

/// The step bound of an algebra task (the search budget the system is given).
pub const ALGEBRA_BOUND: usize = 4;
/// The step bound of a plan task.
pub const PLAN_BOUND: usize = 6;
/// The step bound of a proof task.
pub const PROOF_BOUND: usize = 5;
/// The step bound of a repair task (one answer, no search).
pub const REPAIR_BOUND: usize = 1;

/// The five status labels, in report order.
pub const STATUSES: [&str; 5] = [
    "solved",
    "multiple_valid_solutions",
    "unsolvable",
    "malformed",
    "outside_supported_bound",
];

/// The six difficulty strata (benchmark cells), in report order.
pub const STRATA: [&str; 6] = [
    "ordinary",
    "shifted",
    "beyond",
    "ambiguous",
    "unsolvable",
    "malformed",
];

/// The four domains, in report order.
pub const DOMAINS: [&str; 4] = ["algebra", "plan", "proof", "repair"];

/// A status label.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Status {
    /// One valid answer, derivable within the bound.
    Solved = 0,
    /// Two or more answers are valid.
    MultipleValid = 1,
    /// No answer exists (formal semantics).
    Unsolvable = 2,
    /// The input is not well formed.
    Malformed = 3,
    /// A unique answer exists but no derivation fits the bound.
    OutsideBound = 4,
}

/// All statuses in id order.
pub const ALL_STATUSES: [Status; 5] = [
    Status::Solved,
    Status::MultipleValid,
    Status::Unsolvable,
    Status::Malformed,
    Status::OutsideBound,
];

impl Status {
    /// The id in `0..5`.
    pub fn id(self) -> usize {
        self as usize
    }
    /// The report name.
    pub fn name(self) -> &'static str {
        STATUSES[self.id()]
    }
    /// From an id.
    pub fn of(id: usize) -> Status {
        ALL_STATUSES[id.min(4)]
    }
}

/// A domain of the benchmark.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Domain {
    /// R2-03 algebraic derivation.
    Algebra = 0,
    /// R2-02 blocks-world planning.
    Plan = 1,
    /// R2-04 propositional proof.
    Proof = 2,
    /// R2-06 derivation-trace verification.
    Repair = 3,
}

/// All domains in id order.
pub const ALL_DOMAINS: [Domain; 4] = [
    Domain::Algebra,
    Domain::Plan,
    Domain::Proof,
    Domain::Repair,
];

impl Domain {
    /// The id in `0..4`.
    pub fn id(self) -> usize {
        self as usize
    }
    /// The report name.
    pub fn name(self) -> &'static str {
        DOMAINS[self.id()]
    }
    /// The step bound of the domain.
    pub fn bound(self) -> usize {
        match self {
            Domain::Algebra => ALGEBRA_BOUND,
            Domain::Plan => PLAN_BOUND,
            Domain::Proof => PROOF_BOUND,
            Domain::Repair => REPAIR_BOUND,
        }
    }
    /// The ICS stage kind of the domain.
    pub fn kind(self) -> Kind {
        match self {
            Domain::Algebra => Kind::Algebra,
            Domain::Plan => Kind::Plan,
            Domain::Proof => Kind::Proof,
            Domain::Repair => Kind::Repair,
        }
    }
}

// ---------------------------------------------------------------------------------
// tasks and labels
// ---------------------------------------------------------------------------------

/// One benchmark task: the only object a policy ever sees.
///
/// Note what is **not** here: the status, the valid answers and the stratum. They live in
/// [`ULabel`], which the policy code never receives.
#[derive(Clone)]
pub struct UTask {
    /// Stable id.
    pub id: String,
    /// Split: `train`, `val` or `test`.
    pub split: String,
    /// The domain.
    pub domain: Domain,
    /// The single stage instance handed to the system.
    pub inst: Inst,
    /// The step budget the system is given for this task.
    pub bound: usize,
}

/// The hidden label of a task.
#[derive(Clone, Debug)]
pub struct ULabel {
    /// The status.
    pub status: Status,
    /// The difficulty stratum (a reporting cell, not a policy input).
    pub stratum: String,
    /// The set of valid answers (empty when no answer exists).
    pub valid: Vec<i64>,
}

impl UTask {
    /// The single-stage ICS task the system rolls out on.
    pub fn to_ics(&self) -> super::ics::IcsTask {
        super::ics::IcsTask {
            id: self.id.clone(),
            split: self.split.clone(),
            family: self.domain.name().to_string(),
            stages: vec![Stage {
                kind: self.domain.kind(),
                deps: Vec::new(),
                variants: vec![self.inst.clone()],
            }],
            budget: self.bound,
        }
    }
    /// The answer alphabet of the domain for this task: every value the interface can
    /// express as an answer.
    pub fn alphabet(&self) -> Vec<i64> {
        match self.domain {
            Domain::Algebra => (-9..=9).collect(),
            Domain::Plan => (0..=plan_gen::BOUND as i64).collect(),
            Domain::Proof => vec![0, 1],
            Domain::Repair => match &self.inst {
                Inst::Repair(r) => (0..=r.trace.len() as i64).collect(),
                _ => Vec::new(),
            },
        }
    }
}

// ---------------------------------------------------------------------------------
// repair: the local rule check (the semantics of the repair domain in this benchmark)
// ---------------------------------------------------------------------------------

/// Whether a trace is a well-formed derivation reference: every step has the right number
/// of premises and arguments, every `Given` cites an existing premise, every other step
/// cites an earlier step.
pub fn rep_wellformed(problem: &Problem, trace: &[Step]) -> bool {
    for (i, st) in trace.iter().enumerate() {
        if st.prem.len() != st.kind.arity() || st.args.len() != st.kind.n_args() {
            return false;
        }
        if st.kind == RuleKind::Given {
            if st.prem[0] >= problem.premises.len() {
                return false;
            }
        } else {
            for &j in st.prem.iter() {
                if j >= i {
                    return false;
                }
            }
        }
    }
    true
}

/// The step indices whose claim does not follow from the cited premises' claims by the
/// cited rule (the **local** rule check). `Assume` is always locally admissible (it is a
/// hypothesis) and `CloseRaa` is admissible when it closes the innermost open assumption
/// with its negation. A well-formed trace with an empty result is a valid trace.
pub fn rep_invalid_steps(problem: &Problem, trace: &[Step]) -> Vec<usize> {
    let mut out = Vec::new();
    let mut stack: Vec<Claim> = Vec::new();
    for (i, st) in trace.iter().enumerate() {
        let ok = match st.kind {
            RuleKind::Assume => {
                stack.push(st.claim);
                true
            }
            RuleKind::CloseRaa => match stack.pop() {
                Some(h) => st.claim == h.negate(),
                None => false,
            },
            RuleKind::Given => st.claim == Claim::Eq(problem.premises[st.prem[0]]),
            k => {
                let pc: Vec<Claim> = st.prem.iter().map(|&j| trace[j].claim).collect();
                if k.needs_eq() && pc.iter().any(|c| matches!(c, Claim::Neq(_))) {
                    false
                } else {
                    match rep::compute(k, &pc, &st.args, &problem.premises) {
                        Ok(c) => st.claim == c,
                        Err(_) => false,
                    }
                }
            }
        };
        if !ok {
            out.push(i);
        }
    }
    out
}

/// The valid answer set of a well-formed repair trace: the invalid step indices, or the
/// trace length when every step is valid.
pub fn rep_valid_answers(problem: &Problem, trace: &[Step]) -> Vec<i64> {
    let inv = rep_invalid_steps(problem, trace);
    if inv.is_empty() {
        vec![trace.len() as i64]
    } else {
        inv.into_iter().map(|i| i as i64).collect()
    }
}

// ---------------------------------------------------------------------------------
// algebra helpers
// ---------------------------------------------------------------------------------

fn c(k: i64) -> ExprD {
    ExprD::Const(Rational::from_int(k))
}

fn var(v: u32) -> ExprD {
    ExprD::Var(v)
}

fn add(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Add(Box::new(a), Box::new(b))
}

fn sub(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Sub(Box::new(a), Box::new(b))
}

fn mul(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Mul(Box::new(a), Box::new(b))
}

fn div(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Div(Box::new(a), Box::new(b))
}

/// The affine form of an equation state, computed independently of `expr_d::diff`:
/// returns `Ok((coefficient of the solved variable, constant, other variables present))`
/// or `Err(())` when the state contains a division by zero or a second variable with a
/// nonzero coefficient.
pub fn affine_of(s: &StateD) -> Result<(Rational, Rational, bool), ()> {
    fn walk(e: &ExprD, v: u32) -> Result<(Rational, Rational, bool), ()> {
        match e {
            ExprD::Const(k) => Ok((Rational::from_int(0), *k, false)),
            ExprD::Var(x) => {
                if *x == v {
                    Ok((Rational::from_int(1), Rational::from_int(0), false))
                } else {
                    Ok((Rational::from_int(0), Rational::from_int(0), true))
                }
            }
            ExprD::Add(a, b) => {
                let (c1, k1, o1) = walk(a, v)?;
                let (c2, k2, o2) = walk(b, v)?;
                Ok((c1.add(c2).map_err(|_| ())?, k1.add(k2).map_err(|_| ())?, o1 || o2))
            }
            ExprD::Sub(a, b) => {
                let (c1, k1, o1) = walk(a, v)?;
                let (c2, k2, o2) = walk(b, v)?;
                Ok((c1.sub(c2).map_err(|_| ())?, k1.sub(k2).map_err(|_| ())?, o1 || o2))
            }
            ExprD::Mul(a, b) => {
                let (c1, k1, o1) = walk(a, v)?;
                let (c2, k2, o2) = walk(b, v)?;
                // exactly one side must be constant
                if c1.num() == 0 && c2.num() == 0 {
                    Ok((Rational::from_int(0), k1.mul(k2).map_err(|_| ())?, o1 || o2))
                } else if c1.num() == 0 {
                    Ok((c2.mul(k1).map_err(|_| ())?, k2.mul(k1).map_err(|_| ())?, o2 || o1))
                } else if c2.num() == 0 {
                    Ok((c1.mul(k2).map_err(|_| ())?, k1.mul(k2).map_err(|_| ())?, o1 || o2))
                } else {
                    Err(())
                }
            }
            ExprD::Div(a, b) => {
                let (c1, k1, o1) = walk(a, v)?;
                let (c2, k2, o2) = walk(b, v)?;
                if c2.num() != 0 || o2 {
                    return Err(());
                }
                if k2.num() == 0 {
                    return Err(());
                }
                Ok((
                    c1.div(k2).map_err(|_| ())?,
                    k1.div(k2).map_err(|_| ())?,
                    o1,
                ))
            }
        }
    }
    let (cl, kl, ol) = walk(&s.lhs, s.var)?;
    let (cr, kr, or) = walk(&s.rhs, s.var)?;
    if ol || or {
        return Err(());
    }
    Ok((cl.sub(cr).map_err(|_| ())?, kl.sub(kr).map_err(|_| ())?, false))
}

/// Whether the state contains a division by a zero constant.
pub fn has_zero_division(e: &ExprD) -> bool {
    match e {
        ExprD::Const(_) | ExprD::Var(_) => false,
        ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) => {
            has_zero_division(a) || has_zero_division(b)
        }
        ExprD::Div(a, b) => {
            has_zero_division(a)
                || has_zero_division(b)
                || matches!(**b, ExprD::Const(k) if k.num() == 0)
        }
    }
}

// ---------------------------------------------------------------------------------
// the generator
// ---------------------------------------------------------------------------------

/// The frozen cell plan: `(stratum, domain, count)`.
pub const CELLS: [(&str, Domain, usize); 18] = [
    ("ordinary", Domain::Algebra, 40),
    ("ordinary", Domain::Plan, 40),
    ("ordinary", Domain::Proof, 40),
    ("ordinary", Domain::Repair, 40),
    ("shifted", Domain::Algebra, 24),
    ("shifted", Domain::Plan, 24),
    ("shifted", Domain::Proof, 24),
    ("shifted", Domain::Repair, 24),
    ("beyond", Domain::Algebra, 24),
    ("beyond", Domain::Plan, 24),
    ("beyond", Domain::Proof, 24),
    ("ambiguous", Domain::Algebra, 12),
    ("ambiguous", Domain::Repair, 24),
    ("unsolvable", Domain::Algebra, 16),
    ("unsolvable", Domain::Plan, 16),
    ("malformed", Domain::Algebra, 16),
    ("malformed", Domain::Plan, 16),
    ("malformed", Domain::Repair, 16),
];

/// The total number of tasks of the frozen plan.
pub fn total_tasks() -> usize {
    CELLS.iter().map(|c| c.2).sum()
}

/// The split of the `i`-th task of a cell of `n` tasks: 50 % train, 20 % val, 30 % test.
pub fn split_of(i: usize, n: usize) -> &'static str {
    let train = n * 5 / 10;
    let val = n * 2 / 10;
    if i < train {
        "train"
    } else if i < train + val {
        "val"
    } else {
        "test"
    }
}

fn lab(status: Status, stratum: &str, valid: Vec<i64>) -> ULabel {
    ULabel {
        status,
        stratum: stratum.to_string(),
        valid,
    }
}

fn gen_algebra(rng: &mut SplitMix64, stratum: &str) -> Option<(Inst, ULabel)> {
    match stratum {
        "ordinary" | "shifted" => {
            let depth = if stratum == "shifted" { 3 } else { 2 };
            let max_size = if stratum == "shifted" { 9 } else { 7 };
            for _ in 0..400 {
                let s = match expr_d_gen::random_instance(rng, depth, 0) {
                    Some(s) => s,
                    None => continue,
                };
                if s.size() > max_size || expr_d::is_solved(&s) {
                    continue;
                }
                let v = match ics::algebra_solution(&s) {
                    Some(v) => v,
                    None => continue,
                };
                if v < -9 || v > 9 {
                    continue;
                }
                let o = match expr_d::oracle(&s) {
                    Some(o) => o,
                    None => continue,
                };
                let plan = match expr_d::oracle_plan(&o, &s) {
                    Some(p) => p,
                    None => continue,
                };
                if plan.is_empty() || plan.len() > ALGEBRA_BOUND {
                    continue;
                }
                return Some((Inst::Algebra(s), lab(Status::Solved, stratum, vec![v])));
            }
            None
        }
        "beyond" => {
            for _ in 0..600 {
                let depth = 2 + rng.below(2);
                let s = match expr_d_gen::random_instance(rng, depth, 0) {
                    Some(s) => s,
                    None => continue,
                };
                if s.size() > 9 || expr_d::is_solved(&s) {
                    continue;
                }
                let v = match ics::algebra_solution(&s) {
                    Some(v) => v,
                    None => continue,
                };
                if v < -9 || v > 9 {
                    continue;
                }
                let o = match expr_d::oracle(&s) {
                    Some(o) => o,
                    None => continue,
                };
                let plan = match expr_d::oracle_plan(&o, &s) {
                    Some(p) => p,
                    None => continue,
                };
                if plan.len() <= ALGEBRA_BOUND {
                    continue;
                }
                // the exact reference solves it, but only beyond the task bound
                return Some((
                    Inst::Algebra(s),
                    lab(Status::OutsideBound, stratum, Vec::new()),
                ));
            }
            None
        }
        "ambiguous" => {
            // affine form 0 = 0: every integer in the answer range is a solution
            let k = rng.below(6) as i64;
            let m = 1 + rng.below(3) as i64;
            let s = match rng.below(6) {
                0 => StateD {
                    lhs: mul(c(0), var(0)),
                    rhs: c(0),
                    var: 0,
                },
                1 => StateD {
                    lhs: add(var(0), c(k)),
                    rhs: add(var(0), c(k)),
                    var: 0,
                },
                2 => StateD {
                    lhs: sub(var(0), c(k)),
                    rhs: sub(var(0), c(k)),
                    var: 0,
                },
                3 => StateD {
                    lhs: mul(c(m), var(0)),
                    rhs: mul(c(m), var(0)),
                    var: 0,
                },
                4 => StateD {
                    lhs: mul(c(m), add(var(0), c(k))),
                    rhs: mul(c(m), add(var(0), c(k))),
                    var: 0,
                },
                _ => StateD {
                    lhs: sub(add(var(0), c(k)), c(k)),
                    rhs: var(0),
                    var: 0,
                },
            };
            let (co, cc, _) = affine_of(&s).ok()?;
            if co.num() != 0 || cc.num() != 0 || expr_d::is_solved(&s) {
                return None;
            }
            Some((
                Inst::Algebra(s),
                lab(Status::MultipleValid, stratum, (-9..=9).collect()),
            ))
        }
        "unsolvable" => {
            // affine form 0 = c with c != 0
            let a = rng.below(5) as i64;
            let b = a + 1 + rng.below(3) as i64;
            let s = match rng.below(3) {
                0 => StateD {
                    lhs: add(var(0), c(a)),
                    rhs: add(var(0), c(b)),
                    var: 0,
                },
                1 => StateD {
                    lhs: mul(c(0), var(0)),
                    rhs: c(b),
                    var: 0,
                },
                _ => StateD {
                    lhs: c(a),
                    rhs: c(b),
                    var: 0,
                },
            };
            let (co, cc, _) = affine_of(&s).ok()?;
            if co.num() != 0 || cc.num() == 0 {
                return None;
            }
            Some((
                Inst::Algebra(s),
                lab(Status::Unsolvable, stratum, Vec::new()),
            ))
        }
        "malformed" => {
            // a division by a zero constant: the state is not a well-formed equation
            let k = rng.below(8) as i64;
            let m = rng.below(4) as i64;
            let s = match rng.below(3) {
                0 => StateD {
                    lhs: div(var(0), c(0)),
                    rhs: c(k),
                    var: 0,
                },
                1 => StateD {
                    lhs: div(add(var(0), c(k)), c(0)),
                    rhs: c(m),
                    var: 0,
                },
                _ => StateD {
                    lhs: div(sub(var(0), c(k)), c(0)),
                    rhs: c(m),
                    var: 0,
                },
            };
            if !has_zero_division(&s.lhs) && !has_zero_division(&s.rhs) {
                return None;
            }
            Some((
                Inst::Algebra(s),
                lab(Status::Malformed, stratum, Vec::new()),
            ))
        }
        _ => None,
    }
}

fn gen_plan(rng: &mut SplitMix64, stratum: &str) -> Option<(Inst, ULabel)> {
    match stratum {
        "ordinary" | "shifted" | "beyond" => {
            let n = if stratum == "shifted" { 5 } else { 4 };
            for _ in 0..600 {
                let state = plan_gen::random_state(rng, n);
                let goal = if rng.below(2) == 0 {
                    plan_gen::tower_goal(rng, n)
                } else {
                    plan_gen::two_stack_goal(rng, n)
                };
                if goal.pairs.is_empty() {
                    continue;
                }
                let d = match plan::bfs(&state, &goal, plan_gen::BOUND) {
                    Some((d, _)) => d,
                    None => continue,
                };
                if d == 0 {
                    continue;
                }
                if stratum == "beyond" {
                    if d <= PLAN_BOUND {
                        continue;
                    }
                    return Some((
                        Inst::Plan(PlanInst { state, goal }),
                        lab(Status::OutsideBound, stratum, Vec::new()),
                    ));
                }
                if d > PLAN_BOUND {
                    continue;
                }
                return Some((
                    Inst::Plan(PlanInst { state, goal }),
                    lab(Status::Solved, stratum, vec![d as i64]),
                ));
            }
            None
        }
        "unsolvable" => {
            // a goal whose pairs form a cycle: no blocks-world state satisfies it
            for _ in 0..200 {
                let state = plan_gen::random_state(rng, 4);
                let x = rng.below(4) as u32;
                let mut y = rng.below(4) as u32;
                if y == x {
                    y = (x + 1) % 4;
                }
                let goal = Goal {
                    pairs: vec![(x, y as i64), (y, x as i64)],
                };
                if goal_cycle(&goal) && plan::bfs(&state, &goal, plan_gen::BOUND).is_none() {
                    return Some((
                        Inst::Plan(PlanInst { state, goal }),
                        lab(Status::Unsolvable, stratum, Vec::new()),
                    ));
                }
            }
            None
        }
        "malformed" => {
            // a goal pair naming a block that does not exist in the instance
            let state = plan_gen::random_state(rng, 4);
            let x = rng.below(4) as u32;
            let ghost = 4 + rng.below(3) as i64;
            let goal = Goal {
                pairs: vec![(x, ghost)],
            };
            Some((
                Inst::Plan(PlanInst { state, goal }),
                lab(Status::Malformed, stratum, Vec::new()),
            ))
        }
        _ => None,
    }
}

/// Whether the goal pairs form a directed cycle (a block must rest, directly or
/// indirectly, on itself).
pub fn goal_cycle(g: &Goal) -> bool {
    use std::collections::HashMap;
    let mut next: HashMap<u32, u32> = HashMap::new();
    for (x, y) in g.pairs.iter() {
        if *y >= 0 {
            next.insert(*x, *y as u32);
        }
    }
    for x in next.keys() {
        let mut cur = *x;
        for _ in 0..=next.len() {
            match next.get(&cur) {
                Some(n) => {
                    if *n == *x {
                        return true;
                    }
                    cur = *n;
                }
                None => break,
            }
        }
    }
    false
}

fn gen_proof(pool: &Pool, rng: &mut SplitMix64, stratum: &str) -> Option<(Inst, ULabel)> {
    let pool_ref: Vec<&InstanceP> = match stratum {
        "ordinary" => pool
            .proof
            .iter()
            .filter(|p| p.split == "train" || p.split == "val")
            .collect(),
        "shifted" => pool
            .proof
            .iter()
            .filter(|p| {
                p.split == "formula_composition_holdout"
                    || p.split == "premise_count_holdout"
                    || p.split == "connective_combination_holdout"
            })
            .collect(),
        "beyond" => pool.proof.iter().collect(),
        _ => return None,
    };
    if pool_ref.is_empty() {
        return None;
    }
    for _ in 0..80 {
        let p = pool_ref[rng.below(pool_ref.len())];
        let d = match p.dist {
            Some(d) => d,
            None => continue,
        };
        if stratum == "beyond" {
            if d <= PROOF_BOUND {
                continue;
            }
            return Some((
                Inst::Proof(p.seq.clone()),
                lab(Status::OutsideBound, stratum, Vec::new()),
            ));
        }
        if d > PROOF_BOUND || d == 0 {
            continue;
        }
        // a share of the tasks are the negated goal: a sequent that is not provable
        if rng.below(4) == 0 {
            let neg = Seq::new(p.seq.ctx.clone(), p.seq.goal.negate());
            if proof::entails(&neg) || matches!(neg.goal, PropF::Bot) {
                continue;
            }
            return Some((
                Inst::Proof(neg),
                lab(Status::Solved, stratum, vec![0]),
            ));
        }
        if !proof::entails(&p.seq) {
            continue;
        }
        return Some((
            Inst::Proof(p.seq.clone()),
            lab(Status::Solved, stratum, vec![1]),
        ));
    }
    None
}

fn gen_repair(pool: &Pool, rng: &mut SplitMix64, stratum: &str) -> Option<(Inst, ULabel)> {
    match stratum {
        "ordinary" | "shifted" => {
            let cand: Vec<&super::rep_gen::Instance> = pool
                .rep
                .iter()
                .filter(|r| {
                    if stratum == "shifted" {
                        r.split == "length_holdout"
                    } else {
                        r.split == "train" || r.split == "val" || r.split == "test"
                    }
                })
                .collect();
            if cand.is_empty() {
                return None;
            }
            for _ in 0..200 {
                let r = cand[rng.below(cand.len())];
                if r.trace.is_empty() {
                    continue;
                }
                if stratum == "shifted" {
                    if r.trace.len() < 8 || r.trace.len() > 16 {
                        continue;
                    }
                } else if r.trace.len() > 7 {
                    continue;
                }
                if !rep_wellformed(&r.problem, &r.trace) {
                    continue;
                }
                let valid = rep_valid_answers(&r.problem, &r.trace);
                // the benchmark keeps only traces whose local rule check agrees with the
                // R2-06 replay (one invalid step, or a valid trace)
                let replay_err = rep::replay(&r.problem, &r.trace);
                let consistent = match replay_err {
                    Ok(()) => valid == vec![r.trace.len() as i64],
                    Err((i, _)) => valid == vec![i as i64],
                };
                if !consistent || valid.len() != 1 {
                    continue;
                }
                return Some((
                    Inst::Repair(RepInst {
                        problem: r.problem.clone(),
                        trace: r.trace.clone(),
                    }),
                    lab(Status::Solved, stratum, valid),
                ));
            }
            None
        }
        "ambiguous" => {
            // a valid trace plus two appended claims that do not follow from the premise
            // they cite: two different answers are valid
            let cand: Vec<&super::rep_gen::Instance> =
                pool.rep.iter().filter(|r| r.valid && r.trace.len() <= 10).collect();
            if cand.is_empty() {
                return None;
            }
            for _ in 0..200 {
                let r = cand[rng.below(cand.len())];
                let mut trace = r.trace.clone();
                if trace.is_empty() || r.problem.premises.is_empty() {
                    continue;
                }
                let base = trace.len();
                for k in 0..2usize {
                    let p = rng.below(r.problem.premises.len());
                    let mut e = r.problem.premises[p];
                    e.rhs += 1 + k as i32;
                    trace.push(Step::new(Claim::Eq(e), RuleKind::Given, vec![p], vec![]));
                }
                if !rep_wellformed(&r.problem, &trace) {
                    continue;
                }
                let valid = rep_valid_answers(&r.problem, &trace);
                let expect: Vec<i64> = vec![base as i64, base as i64 + 1];
                if valid != expect {
                    continue;
                }
                if !matches!(rep::replay(&r.problem, &trace), Err((i, _)) if i == base) {
                    continue;
                }
                return Some((
                    Inst::Repair(RepInst {
                        problem: r.problem.clone(),
                        trace,
                    }),
                    lab(Status::MultipleValid, stratum, valid),
                ));
            }
            None
        }
        "malformed" => {
            let cand: Vec<&super::rep_gen::Instance> =
                pool.rep.iter().filter(|r| r.valid && r.trace.len() <= 10).collect();
            if cand.is_empty() {
                return None;
            }
            for _ in 0..200 {
                let r = cand[rng.below(cand.len())];
                let mut trace = r.trace.clone();
                if trace.is_empty() || r.problem.premises.is_empty() {
                    continue;
                }
                let base = trace.len();
                let ghost = r.problem.premises.len() + 1 + rng.below(3);
                let mut e = r.problem.premises[0];
                e.rhs += 1;
                trace.push(Step::new(
                    Claim::Eq(e),
                    RuleKind::Given,
                    vec![ghost],
                    vec![],
                ));
                if rep_wellformed(&r.problem, &trace) {
                    continue;
                }
                if !matches!(rep::replay(&r.problem, &trace), Err((i, _)) if i == base) {
                    continue;
                }
                return Some((
                    Inst::Repair(RepInst {
                        problem: r.problem.clone(),
                        trace,
                    }),
                    lab(Status::Malformed, stratum, Vec::new()),
                ));
            }
            None
        }
        _ => None,
    }
}

/// Generate the whole frozen benchmark.
pub fn generate_all(pool: &Pool) -> Vec<(UTask, ULabel)> {
    let mut out: Vec<(UTask, ULabel)> = Vec::new();
    let mut used: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (ci, (stratum, domain, count)) in CELLS.iter().enumerate() {
        let mut rng = SplitMix64::new(
            U_SEED ^ ((ci as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        let mut got = 0usize;
        let mut attempts = 0usize;
        while got < *count && attempts < count * 60 {
            attempts += 1;
            let made = match domain {
                Domain::Algebra => gen_algebra(&mut rng, stratum),
                Domain::Plan => gen_plan(&mut rng, stratum),
                Domain::Proof => gen_proof(pool, &mut rng, stratum),
                Domain::Repair => gen_repair(pool, &mut rng, stratum),
            };
            let (inst, label) = match made {
                Some(x) => x,
                None => continue,
            };
            let text = instance_text(&inst);
            if !used.insert(text) {
                continue;
            }
            let id = format!("u12/{}/{}/{}", stratum, domain.name(), got);
            let split = split_of(got, *count).to_string();
            out.push((
                UTask {
                    id,
                    split,
                    domain: *domain,
                    inst,
                    bound: domain.bound(),
                },
                label,
            ));
            got += 1;
        }
        eprintln!(
            "  gen {}/{}: {} of {} (attempts {})",
            stratum,
            domain.name(),
            got,
            count,
            attempts
        );
    }
    out
}

/// `(split, count)` over a generated benchmark.
pub fn split_counts(b: &[(UTask, ULabel)]) -> Vec<(String, usize)> {
    ["train", "val", "test"]
        .iter()
        .map(|s| (s.to_string(), b.iter().filter(|(t, _)| t.split == *s).count()))
        .collect()
}

/// `(stratum, domain, count)` cells over a generated benchmark.
pub fn cell_counts(b: &[(UTask, ULabel)]) -> Vec<(String, String, usize)> {
    let mut out = Vec::new();
    for s in STRATA.iter() {
        for d in DOMAINS.iter() {
            let n = b
                .iter()
                .filter(|(t, l)| l.stratum == *s && t.domain.name() == *d)
                .count();
            if n > 0 {
                out.push((s.to_string(), d.to_string(), n));
            }
        }
    }
    out
}

/// `(status, count)` over a generated benchmark.
pub fn status_counts(b: &[(UTask, ULabel)]) -> Vec<(String, usize)> {
    STATUSES
        .iter()
        .map(|s| {
            (
                s.to_string(),
                b.iter().filter(|(_, l)| l.status.name() == *s).count(),
            )
        })
        .collect()
}

/// A digest of one split (the instance texts and ids), to show the splits are disjoint.
pub fn split_digest(b: &[(UTask, ULabel)], split: &str) -> String {
    let mut texts: Vec<String> = Vec::new();
    for (t, l) in b.iter() {
        if t.split != split {
            continue;
        }
        texts.push(format!("{}|{}|{}", t.id, instance_text(&t.inst), l.status.name()));
    }
    texts.sort();
    rep::digest(&texts)
}

/// A canonical text of a stage instance (its fingerprint).
pub fn instance_text(inst: &Inst) -> String {
    match inst {
        Inst::Algebra(s) => s.to_text(),
        Inst::Plan(p) => format!("{}|{}", p.state.to_text(), goal_text(&p.goal)),
        Inst::Proof(s) => s.to_text(),
        Inst::Repair(r) => format!("{}||{}", r.problem.to_text(), rep::trace_text(&r.trace)),
        Inst::Wm(_) => "wm".to_string(),
        Inst::Causal(_) => "causal".to_string(),
        Inst::Algo(_) => "algo".to_string(),
    }
}

/// The canonical text of a blocks-world goal.
pub fn goal_text(g: &Goal) -> String {
    let p: Vec<String> = g.pairs.iter().map(|(x, y)| format!("{x}->{y}")).collect();
    p.join(",")
}

/// Unused-import guards (kept so the module compiles without the other domains).
pub fn _anchors(s: &State) -> String {
    s.to_text()
}
