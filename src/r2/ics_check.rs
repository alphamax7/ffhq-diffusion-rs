//! R2-10 — the independent checker of the integrated composition suite.
//!
//! The checker never calls the reference planner.  It replays the submitted
//! `(stage, operation)` sequence on the composite world, then re-verifies **each stage's
//! own trace with that domain's independent checker**:
//!
//! | kind | independent checker |
//! | --- | --- |
//! | `Wm` | `wm_check::answer_backward` (a backward scan of the stream) |
//! | `Algebra` | `expr_d::check_derivation` (the affine-difference invariant) |
//! | `Proof` | `proof_check::check` (its own parser and rule table) |
//! | `Causal` | `cf_check::check` (joint-assignment enumeration from the text) |
//! | `Algo` | `alg_check::check` (its own transition rules from the instance text) |
//! | `Plan` | `plan_check` below (a self-contained blocks-world replay) |
//! | `Repair` | `rep_check::check` (its own rule re-implementation) |
//!
//! Finally it compares the final answer with the exact key.  Acceptance requires: every
//! operation legal, every stage finished, every stage trace accepted by its domain
//! checker, and the final answer equal to the reference's.

use super::alg;
use super::alg_check;
use super::cf_check;
use super::expr_d;
use super::ics::{self, IcsKey, IcsTask, Op, StageState};
use super::plan::{self, Act as PlanAct, Goal as PlanGoal, State as PlanState, TABLE};
use super::proof_check;
use super::rep_check;
use super::wm;
use super::wm_check;

/// The verdict of the composite checker.
#[derive(Clone, Debug)]
pub struct Verdict {
    /// Accepted: every step legal, every stage accepted by its own checker, the final
    /// answer equal to the reference's.
    pub accepted: bool,
    /// Why it was rejected (empty when accepted).
    pub reason: String,
    /// Stages whose own trace was accepted.
    pub stages_ok: usize,
    /// Number of stages.
    pub stages_total: usize,
    /// Operations submitted.
    pub steps: usize,
    /// Operations that were legal in the world.
    pub legal_steps: usize,
    /// Whether the final answer equals the reference's.
    pub answer_ok: bool,
}

/// A self-contained blocks-world replay: preconditions and effects written out here, so
/// this check shares no code with `plan::is_legal` / `plan::apply`.
pub fn plan_check(initial: &PlanState, goal: &PlanGoal, acts: &[PlanAct]) -> bool {
    let n = initial.n as usize;
    let mut on = initial.on.clone();
    let mut holding = initial.holding;
    let clear = |on: &Vec<i64>, x: u32| !on.iter().enumerate().any(|(j, s)| j as u32 != x && *s == x as i64);
    for a in acts {
        match *a {
            PlanAct::PickUp(x) => {
                if holding.is_some() || (x as usize) >= n || on[x as usize] != TABLE || !clear(&on, x) {
                    return false;
                }
                on[x as usize] = TABLE;
                holding = Some(x);
            }
            PlanAct::PutDown(x) => {
                if holding != Some(x) {
                    return false;
                }
                on[x as usize] = TABLE;
                holding = None;
            }
            PlanAct::Stack(x, y) => {
                if holding != Some(x) || (y as usize) >= n || y == x || !clear(&on, y) {
                    return false;
                }
                on[x as usize] = y as i64;
                holding = None;
            }
            PlanAct::Unstack(x, y) => {
                if holding.is_some() || (x as usize) >= n || on[x as usize] != y as i64 || !clear(&on, x) {
                    return false;
                }
                holding = Some(x);
            }
        }
    }
    if holding.is_some() {
        return false;
    }
    goal.pairs.iter().all(|(x, y)| on[*x as usize] == *y)
}

/// Check one submission. `submission` is the ordered list of `(stage, operation)` pairs
/// the agent performed.
pub fn check(task: &IcsTask, key: &IcsKey, submission: &[(usize, Op)]) -> Verdict {
    let mut v = Verdict {
        accepted: false,
        reason: String::new(),
        stages_ok: 0,
        stages_total: task.stages.len(),
        steps: submission.len(),
        legal_steps: 0,
        answer_ok: false,
    };
    let mut w = ics::init(task);
    let mut traces: Vec<Vec<Op>> = vec![Vec::new(); task.stages.len()];
    for (stage, op) in submission.iter() {
        match ics::apply(task, &w, *stage, op) {
            Ok(nw) => {
                w = nw;
                v.legal_steps += 1;
                traces[*stage].push(op.clone());
            }
            Err(e) => {
                v.reason = format!("step {} (stage {}): {}", v.steps, stage, e);
                return v;
            }
        }
    }
    if !ics::finished(task, &w) {
        v.reason = "not every stage was finished".to_string();
        return v;
    }
    // per-stage independent verification
    for i in 0..task.stages.len() {
        let inst = match task.active(&w.answers, i) {
            Some(x) => x,
            None => {
                v.reason = format!("stage {i} has no active instance");
                return v;
            }
        };
        let st = match &w.states[i] {
            Some(s) => s,
            None => {
                v.reason = format!("stage {i} has no state");
                return v;
            }
        };
        let ok = match (inst, st) {
            (ics::Inst::Wm(wi), StageState::Wm(Some(a))) => {
                let qev = wi.query_event();
                wm_check::answer_backward(&wi.events, qev, &wi.events[qev]) == *a
            }
            (ics::Inst::Causal(c), StageState::Causal(Some(k))) => {
                match cf_check::check(&c.scm.to_text(), &c.query.to_text()) {
                    Ok(ch) => ch.class() == Some(*k),
                    Err(_) => false,
                }
            }
            (ics::Inst::Repair(r), StageState::Repair(Some(lbl))) => {
                rep_check::check(&r.problem, &r.trace).step == *lbl
            }
            (ics::Inst::Algebra(init), StageState::Algebra(last)) => {
                let mut steps: Vec<expr_d::StateD> = Vec::new();
                let mut cur = init.clone();
                let mut ok = true;
                for op in traces[i].iter() {
                    match op {
                        Op::Algebra(a) => match expr_d::apply(&cur, a) {
                            Ok(ns) => {
                                steps.push(ns.clone());
                                cur = ns;
                            }
                            Err(_) => {
                                ok = false;
                                break;
                            }
                        },
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                ok && cur == *last && expr_d::check_d::check_derivation(init, &steps).is_ok()
            }
            (ics::Inst::Proof(seq), StageState::Proof { unprovable, .. }) => {
                if *unprovable {
                    !super::proof::entails(seq)
                } else {
                    let prem: Vec<String> = seq.ctx.iter().map(|f| f.to_text()).collect();
                    let mut tr: Vec<(String, String)> = Vec::new();
                    let mut ok = true;
                    for op in traces[i].iter() {
                        match op {
                            Op::ProofRule(r) => tr.push((r.name().to_string(), r.arg_text())),
                            _ => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok && proof_check::check(&prem, &seq.goal.to_text(), &tr).accepted
                }
            }
            (ics::Inst::Algo(inst), StageState::Algo(s)) => {
                let mut acts: Vec<alg::Action> = Vec::new();
                let mut ok = true;
                for op in traces[i].iter() {
                    match op {
                        Op::Algo(a) => acts.push(*a),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                ok && alg::is_goal(inst, s)
                    && alg_check::check(&alg::serialise_instance(inst), &alg::trace_text(&acts))
                        .map(|r| r.accepted())
                        .unwrap_or(false)
            }
            (ics::Inst::Plan(p), StageState::Plan { state, steps }) => {
                let mut acts: Vec<PlanAct> = Vec::new();
                let mut ok = true;
                for op in traces[i].iter() {
                    match op {
                        Op::Plan(a) => acts.push(*a),
                        _ => {
                            ok = false;
                            break;
                        }
                    }
                }
                ok && acts.len() == *steps
                    && plan_check(&p.state, &p.goal, &acts)
                    && p.goal.holds(state)
            }
            _ => false,
        };
        if !ok {
            v.reason = format!("stage {i} ({}) was rejected by its checker", task.stages[i].kind.name());
            return v;
        }
        v.stages_ok += 1;
    }
    // the final answer must equal the reference's
    let last = task.stages.len() - 1;
    v.answer_ok = match (w.answers[last], key.answers.get(last)) {
        (Some(a), Some(k)) => a == *k,
        _ => false,
    };
    if !v.answer_ok {
        v.reason = format!(
            "the final answer {} does not equal the reference answer {}",
            w.answers[last].map(|x| x.to_string()).unwrap_or_else(|| "-".into()),
            key.answers.get(last).map(|x| x.to_string()).unwrap_or_else(|| "-".into())
        );
        return v;
    }
    v.accepted = true;
    v
}

/// A short human-readable description of the plan state (used by the tests).
pub fn plan_state_text(s: &PlanState) -> String {
    let _ = plan::TABLE;
    s.to_text()
}

/// Keep the `wm` import used (the answer alphabet is part of the checker's contract).
pub fn answer_alphabet() -> usize {
    wm::N_ANS
}
