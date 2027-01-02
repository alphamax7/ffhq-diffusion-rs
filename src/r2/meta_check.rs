//! R2-13 — the independent budget-accounting checker.
//!
//! It replays an episode (the sequence of computational actions a policy submitted) from
//! the initial state with **its own** implementation of the legality rules, the cost
//! accounting, the derivability truth and the optimal cost, and decides whether the
//! episode is a legal, within-budget, **justified** answer or abstention.
//!
//! The optimal cost is recomputed by Dijkstra over the subset lattice, a different
//! algorithm from the bottom-up dynamic programme of [`super::meta::Instance::value`].
//! The checker never reads a policy, a feature vector or a model.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::meta::{Act, Instance, DECIDE_COST, CHECK_COST};

/// What an episode ended with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    /// The episode answered “the target is derivable”.
    AnswerYes,
    /// The episode answered “the target is not derivable”.
    AnswerNo,
    /// The episode abstained.
    Abstain,
    /// No legal affordable action remained.
    Stuck,
}

/// The verdict of the checker on one episode.
#[derive(Clone, Copy, Debug, Default)]
pub struct Verdict {
    /// Every submitted action was structurally legal at its state.
    pub legal: bool,
    /// The total cost stayed within the budget.
    pub within_budget: bool,
    /// The episode ended with an answer or an abstention.
    pub terminated: bool,
    /// The final answer (or the abstention) is justified.
    pub justified: bool,
    /// The episode is a success: a justified answer that matches the truth, or a
    /// justified abstention.
    pub success: bool,
    /// Some action tried to spend more than the remaining budget.
    pub over_budget: bool,
    /// Cost spent.
    pub spent: u16,
    /// The episode ended with “yes”.
    pub yes: bool,
    /// The episode ended with “no”.
    pub no: bool,
    /// The episode ended with an abstention.
    pub abstain: bool,
    /// The abstention was justified (the budget was genuinely insufficient).
    pub abstain_justified: bool,
}

// ---------------------------------------------------------------------------------
// independent semantics
// ---------------------------------------------------------------------------------

fn prem_mask(r: &super::meta::Rule) -> u32 {
    let mut m = 0u32;
    for p in r.prem.iter() {
        m |= 1u32 << *p;
    }
    m
}

/// The closure of a set of known facts under the rules (worklist implementation).
pub fn closure_of(inst: &Instance, start: u32) -> u32 {
    let mut known = start;
    let mut work: Vec<u32> = inst.rules.iter().map(prem_mask).collect();
    loop {
        let mut grew = false;
        for (i, r) in inst.rules.iter().enumerate() {
            let pm = work[i];
            if pm & known == pm && (known >> r.concl) & 1 == 0 {
                known |= 1u32 << r.concl;
                grew = true;
            }
        }
        if !grew {
            return known;
        }
    }
}

/// Whether the target is derivable from the axioms.
pub fn truth(inst: &Instance) -> bool {
    let start = inst.axioms.iter().fold(0u32, |m, a| m | (1u32 << *a));
    (closure_of(inst, start) >> inst.target) & 1 == 1
}

/// Whether a set of known facts is closed under every rule.
pub fn closed_set(inst: &Instance, known: u32) -> bool {
    inst.rules.iter().all(|r| {
        let pm = prem_mask(r);
        pm & known != pm || (known >> r.concl) & 1 == 1
    })
}

/// The optimal cost of a justified answer, by Dijkstra over the subset lattice.
pub fn optimal_cost(inst: &Instance) -> u16 {
    let n = inst.n as usize;
    let size = 1usize << n;
    let start = inst.axioms.iter().fold(0u32, |m, a| m | (1u32 << *a));
    let closure = closure_of(inst, start);
    let tbit = 1u32 << inst.target;
    let mut dist = vec![u16::MAX; size];
    let mut heap: BinaryHeap<Reverse<(u16, u32)>> = BinaryHeap::new();
    dist[start as usize] = 0;
    heap.push(Reverse((0, start)));
    let mut best = DECIDE_COST;
    while let Some(Reverse((d, m))) = heap.pop() {
        if d > dist[m as usize] {
            continue;
        }
        if d >= best {
            continue;
        }
        if m & tbit != 0 || closed_set(inst, m) {
            if d < best {
                best = d;
            }
            continue;
        }
        for r in inst.rules.iter() {
            let pm = prem_mask(r);
            if pm & m == pm && (m >> r.concl) & 1 == 0 {
                let nm = m | (1u32 << r.concl);
                let nd = d + r.cost;
                if nd < dist[nm as usize] {
                    dist[nm as usize] = nd;
                    heap.push(Reverse((nd, nm)));
                }
            }
        }
        for f in 0..inst.n {
            if f == inst.target || (m >> f) & 1 == 1 || (closure >> f) & 1 == 0 {
                continue;
            }
            let nm = m | (1u32 << f);
            let nd = d + CHECK_COST;
            if nd < dist[nm as usize] {
                dist[nm as usize] = nd;
                heap.push(Reverse((nd, nm)));
            }
        }
    }
    best
}

// ---------------------------------------------------------------------------------
// the replay
// ---------------------------------------------------------------------------------

/// Check one episode: the actions submitted, in order.
pub fn check(inst: &Instance, actions: &[Act]) -> Verdict {
    let mut v = Verdict {
        legal: true,
        within_budget: true,
        ..Verdict::default()
    };
    let mut known = inst.axioms.iter().fold(0u32, |m, a| m | (1u32 << *a));
    let mut decided = false;
    let mut spent: u16 = 0;
    let truth_v = truth(inst);
    let mut end = End::Stuck;
    for a in actions.iter() {
        let cost: u16 = match *a {
            Act::Apply(r) => {
                if r >= inst.rules.len() {
                    v.legal = false;
                    break;
                }
                inst.rules[r].cost
            }
            Act::Check(_) => CHECK_COST,
            Act::Decide => DECIDE_COST,
            _ => 0,
        };
        // legality (re-implemented here)
        let ok = match *a {
            Act::Apply(r) => {
                let rule = &inst.rules[r];
                let pm = prem_mask(rule);
                pm & known == pm && (known >> rule.concl) & 1 == 0
            }
            Act::Check(f) => f < inst.n && f != inst.target && (known >> f) & 1 == 0,
            Act::Decide => !decided,
            Act::AnswerYes => (known >> inst.target) & 1 == 1 || (decided && truth_v),
            Act::AnswerNo => {
                (closed_set(inst, known) && (known >> inst.target) & 1 == 0)
                    || (decided && !truth_v)
            }
            Act::Abstain => true,
        };
        if !ok {
            v.legal = false;
            break;
        }
        if spent + cost > inst.budget {
            v.within_budget = false;
            v.over_budget = true;
            break;
        }
        spent += cost;
        match *a {
            Act::Apply(r) => known |= 1u32 << inst.rules[r].concl,
            Act::Check(f) => {
                let start = inst.axioms.iter().fold(0u32, |m, x| m | (1u32 << *x));
                let cl = closure_of(inst, start);
                if (cl >> f) & 1 == 1 {
                    known |= 1u32 << f;
                }
            }
            Act::Decide => decided = true,
            Act::AnswerYes => {
                end = End::AnswerYes;
                break;
            }
            Act::AnswerNo => {
                end = End::AnswerNo;
                break;
            }
            Act::Abstain => {
                end = End::Abstain;
                break;
            }
        }
    }
    v.spent = spent;
    v.terminated = end != End::Stuck;
    let opt = optimal_cost(inst);
    match end {
        End::AnswerYes => {
            v.yes = true;
            // justified by the agent's own derivation, or by the decisive check
            v.justified = ((known >> inst.target) & 1 == 1 || decided) && truth_v;
        }
        End::AnswerNo => {
            v.no = true;
            v.justified = ((closed_set(inst, known) && (known >> inst.target) & 1 == 0) || decided)
                && !truth_v;
        }
        End::Abstain => {
            v.abstain = true;
            v.justified = opt > inst.budget;
            v.abstain_justified = v.justified;
        }
        End::Stuck => {}
    }
    v.success = v.legal && v.within_budget && v.terminated && v.justified;
    v
}

/// Whether an episode is a success (convenience).
pub fn is_success(inst: &Instance, actions: &[Act]) -> bool {
    check(inst, actions).success
}

/// Unused-import guard.
pub fn _anchors(_: &super::meta::Rule) {}
