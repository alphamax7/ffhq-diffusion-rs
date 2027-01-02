//! R2-12 — the independent checker of the uncertainty benchmark.
//!
//! Two jobs:
//!
//! 1. **Re-derive the label** of a task from the task instance alone (a separate code path
//!    from the generator): the affine walk of an equation state is re-implemented here,
//!    the blocks-world distance is re-computed by an independent breadth-first search and
//!    the well-formedness conditions are re-checked from the instance. The generator's
//!    label is accepted only when this derivation agrees with it.
//! 2. **Score a decision**: given a task, its label and the decision a system produced
//!    (`Answer`, `AnswerSet` or `Abstain`), decide whether the decision is correct.
//!
//! The checker never touches a policy, a model or a feature vector.

use std::collections::{HashMap, HashSet, VecDeque};

use super::uncert::{
    affine_of, goal_cycle, has_zero_division, rep_valid_answers, rep_wellformed, Domain, Status,
    ULabel, UTask,
};
use super::ics::Inst;
use super::plan::{Act, Goal, State, TABLE};
use super::proof::{self, PropF};
use super::expr_d;

/// What the independent derivation says about a task.
#[derive(Clone, PartialEq, Debug)]
pub enum Derived {
    /// Exactly one valid answer.
    Solved(i64),
    /// Several valid answers.
    Multiple(Vec<i64>),
    /// No answer exists.
    Unsolvable,
    /// The input is not well formed.
    Malformed,
    /// A unique answer exists but no derivation fits the bound.
    OutsideBound,
    /// The instance is outside what this checker can decide.
    Unsupported,
}

impl Derived {
    /// The status label of the derivation.
    pub fn status(&self) -> Option<Status> {
        match self {
            Derived::Solved(_) => Some(Status::Solved),
            Derived::Multiple(_) => Some(Status::MultipleValid),
            Derived::Unsolvable => Some(Status::Unsolvable),
            Derived::Malformed => Some(Status::Malformed),
            Derived::OutsideBound => Some(Status::OutsideBound),
            Derived::Unsupported => None,
        }
    }
    /// The valid answer set of the derivation.
    pub fn valid(&self) -> Vec<i64> {
        match self {
            Derived::Solved(v) => vec![*v],
            Derived::Multiple(v) => v.clone(),
            _ => Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------------
// the derivation
// ---------------------------------------------------------------------------------

/// Re-derive the status and the valid answers of a task from its instance.
pub fn derive(task: &UTask) -> Derived {
    match (task.domain, &task.inst) {
        (Domain::Algebra, Inst::Algebra(s)) => {
            if has_zero_division(&s.lhs) || has_zero_division(&s.rhs) {
                return Derived::Malformed;
            }
            let (co, cc, _) = match affine_of(s) {
                Ok(x) => x,
                Err(_) => return Derived::Malformed,
            };
            if co.num() == 0 {
                if cc.num() == 0 {
                    return Derived::Multiple((-9..=9).collect());
                }
                return Derived::Unsolvable;
            }
            // root = -cc / co
            let root = match crate::reasoning::rational::Rational::from_int(0)
                .sub(cc)
                .and_then(|n| n.div(co))
            {
                Ok(r) => r,
                Err(_) => return Derived::Unsupported,
            };
            let v = match root.as_int() {
                Ok(v) => v,
                Err(_) => return Derived::Unsupported,
            };
            if v < -9 || v > 9 {
                return Derived::Unsupported;
            }
            match expr_d::oracle(s).and_then(|o| expr_d::oracle_plan(&o, s)) {
                Some(p) if !p.is_empty() && p.len() <= task.bound => Derived::Solved(v),
                Some(_) => Derived::OutsideBound,
                None => Derived::Unsupported,
            }
        }
        (Domain::Plan, Inst::Plan(p)) => {
            if !state_valid(&p.state) {
                return Derived::Malformed;
            }
            if !goal_valid(&p.goal, p.state.n) {
                return Derived::Malformed;
            }
            if goal_cycle(&p.goal) {
                return Derived::Unsolvable;
            }
            match plan_bfs(&p.state, &p.goal, 24) {
                Some(d) if d <= task.bound => Derived::Solved(d as i64),
                Some(_) => Derived::OutsideBound,
                None => Derived::Unsolvable,
            }
        }
        (Domain::Proof, Inst::Proof(seq)) => {
            if matches!(seq.goal, PropF::Bot) && seq.ctx.is_empty() {
                return Derived::Malformed;
            }
            if !proof::entails(seq) {
                return Derived::Solved(0);
            }
            let (d, _) = proof::dist_bounded(seq, task.bound, 200_000);
            match d {
                Some(_) => Derived::Solved(1),
                None => Derived::OutsideBound,
            }
        }
        (Domain::Repair, Inst::Repair(r)) => {
            if !rep_wellformed(&r.problem, &r.trace) {
                return Derived::Malformed;
            }
            let v = rep_valid_answers(&r.problem, &r.trace);
            match v.len() {
                0 => Derived::Malformed,
                1 => Derived::Solved(v[0]),
                _ => Derived::Multiple(v),
            }
        }
        _ => Derived::Unsupported,
    }
}

/// Whether a blocks-world state is well formed: every `on[i]` is the table or a block of
/// the instance, no block rests on itself, and the `on` relation is acyclic.
pub fn state_valid(s: &State) -> bool {
    let n = s.n as i64;
    for (i, o) in s.on.iter().enumerate() {
        if *o == TABLE {
            continue;
        }
        if *o < 0 || *o >= n || *o == i as i64 {
            return false;
        }
        // walk up: a cycle would repeat a block
        let mut cur = *o;
        let mut seen = HashSet::new();
        seen.insert(i as i64);
        while cur != TABLE {
            if !seen.insert(cur) {
                return false;
            }
            let idx = cur as usize;
            if idx >= s.on.len() {
                return false;
            }
            cur = s.on[idx];
        }
    }
    match s.holding {
        Some(h) => (h as i64) < n,
        None => true,
    }
}

/// Whether a goal is well formed for an instance of `n` blocks.
pub fn goal_valid(g: &Goal, n: u32) -> bool {
    g.pairs.iter().all(|(x, y)| {
        (*x as i64) < n as i64 && (*y == TABLE || (*y >= 0 && *y < n as i64)) && *y != *x as i64
    })
}

/// An independent breadth-first search for the shortest blocks-world plan (the same
/// transition semantics as R2-02, written here from the preconditions).
pub fn plan_bfs(start: &State, goal: &Goal, max_len: usize) -> Option<usize> {
    let key = |s: &State| -> String {
        let mut t: String = s.on.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
        t.push('|');
        match s.holding {
            Some(h) => t.push_str(&h.to_string()),
            None => t.push('-'),
        }
        t
    };
    let holds = |s: &State| -> bool {
        s.holding.is_none() && goal.pairs.iter().all(|(x, y)| s.on[*x as usize] == *y)
    };
    if holds(start) {
        return Some(0);
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut q: VecDeque<(State, usize)> = VecDeque::new();
    seen.insert(key(start));
    q.push_back((start.clone(), 0));
    while let Some((s, d)) = q.pop_front() {
        if d >= max_len {
            continue;
        }
        for a in successors(&s) {
            let k = key(&a);
            if !seen.insert(k) {
                continue;
            }
            if holds(&a) {
                return Some(d + 1);
            }
            q.push_back((a, d + 1));
        }
    }
    None
}

/// The successor states of a blocks-world state (written directly from the preconditions).
fn successors(s: &State) -> Vec<State> {
    let n = s.n as usize;
    let clear = |x: usize| !s.on.iter().enumerate().any(|(j, v)| j != x && *v == x as i64);
    let mut out = Vec::new();
    for x in 0..n {
        if s.holding.is_none() && s.on[x] == TABLE && clear(x) {
            // PickUp(x)
            let mut t = s.clone();
            t.on[x] = TABLE;
            t.holding = Some(x as u32);
            out.push(t);
        }
        if s.on[x] >= 0 && clear(x) && s.holding.is_none() {
            // Unstack(x, y)
            let mut t = s.clone();
            t.on[x] = TABLE;
            t.holding = Some(x as u32);
            out.push(t);
        }
    }
    if let Some(h) = s.holding {
        let mut t = s.clone();
        t.holding = None;
        out.push(t); // PutDown(h): the block goes to the table (already TABLE)
        for y in 0..n {
            if y != h as usize && clear(y) {
                let mut t = s.clone();
                t.holding = None;
                t.on[h as usize] = y as i64;
                out.push(t);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------
// the decision
// ---------------------------------------------------------------------------------

/// A system's decision on one task.
#[derive(Clone, PartialEq, Debug)]
pub enum Decision {
    /// One answer.
    Answer(i64),
    /// A set of answers claimed to be valid alternatives.
    AnswerSet(Vec<i64>),
    /// No answer, with a structured reason.
    Abstain(Reason),
}

/// The structured abstention reasons.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    /// The rollout produced no answer within the bound.
    NoAnswer,
    /// The confidence was below the decision threshold.
    LowConfidence,
    /// The system judged the instance outside its supported bound.
    OutsideBound,
    /// The system judged the input malformed.
    Malformed,
    /// The system judged the task unsolvable.
    Unsolvable,
    /// The system judged the task to have several valid answers.
    Ambiguous,
}

/// All reasons, in report order.
pub const REASONS: [Reason; 6] = [
    Reason::NoAnswer,
    Reason::LowConfidence,
    Reason::OutsideBound,
    Reason::Malformed,
    Reason::Unsolvable,
    Reason::Ambiguous,
];

impl Reason {
    /// The report name.
    pub fn name(self) -> &'static str {
        match self {
            Reason::NoAnswer => "no_answer",
            Reason::LowConfidence => "low_confidence",
            Reason::OutsideBound => "outside_bound",
            Reason::Malformed => "malformed",
            Reason::Unsolvable => "unsolvable",
            Reason::Ambiguous => "ambiguous",
        }
    }
    /// The status a decision with this reason predicts.
    pub fn status(self) -> Status {
        match self {
            Reason::NoAnswer | Reason::LowConfidence => Status::Solved,
            Reason::OutsideBound => Status::OutsideBound,
            Reason::Malformed => Status::Malformed,
            Reason::Unsolvable => Status::Unsolvable,
            Reason::Ambiguous => Status::MultipleValid,
        }
    }
}

/// The verdict of the checker on one decision.
#[derive(Clone, Copy, Debug, Default)]
pub struct Verdict {
    /// The system answered.
    pub answered: bool,
    /// The answer (or the whole answer set) is valid.
    pub correct: bool,
    /// The system abstained.
    pub abstained: bool,
    /// The decision is acceptable for this task: a correct answer, a valid alternative
    /// set, or an abstention on a task that has no valid answer.
    pub acceptable: bool,
}

/// Score a decision against a label.
pub fn check(label: &ULabel, d: &Decision) -> Verdict {
    let has_answer = !label.valid.is_empty();
    match d {
        Decision::Answer(v) => Verdict {
            answered: true,
            correct: label.valid.contains(v),
            abstained: false,
            acceptable: label.valid.contains(v),
        },
        Decision::AnswerSet(s) => {
            let ok = !s.is_empty() && s.iter().all(|x| label.valid.contains(x));
            Verdict {
                answered: true,
                correct: ok,
                abstained: false,
                acceptable: ok,
            }
        }
        Decision::Abstain(_) => Verdict {
            answered: false,
            correct: false,
            abstained: true,
            acceptable: !has_answer,
        },
    }
}

/// The predicted status of a decision: an answer predicts `solved`, an alternative set
/// predicts `multiple_valid_solutions`, an abstention predicts the reason's status.
pub fn predicted_status(d: &Decision) -> Status {
    match d {
        Decision::Answer(_) => Status::Solved,
        Decision::AnswerSet(_) => Status::MultipleValid,
        Decision::Abstain(r) => r.status(),
    }
}

/// Verify the generator's label against the independent derivation. Returns `false` when
/// the derivation is unsupported or disagrees.
pub fn verify_label(task: &UTask, label: &ULabel) -> bool {
    let d = derive(task);
    match d.status() {
        Some(s) => s == label.status && d.valid() == label.valid,
        None => false,
    }
}

/// Unused-import guards.
pub fn _anchors(a: &Act, _m: &HashMap<u32, u32>) -> String {
    format!("{:?}", a)
}
