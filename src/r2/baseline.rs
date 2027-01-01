//! R2-00 — baselines and the fixed smoke evaluation.
//!
//! Three baselines per domain, all evaluated on the same frozen manifest with explicit
//! denominators:
//!
//! * **reference** — the deterministic reference solver / truth table (an oracle control,
//!   not a learned result);
//! * **rule-based** — an independently written deterministic policy;
//! * **random legal** — a uniformly random legal action (seeded).
//!
//! A math rollout is scored by the **independent checker**: the trace the policy emits
//! must verify and its root must equal the example's root. A proof rollout is scored by
//! the independent proof checker. No metric trusts the production executor alone.

use crate::data::sampler::SplitMix64;

use super::generator::{EntailExample, MathExample, ProofExample};
use super::logic::{
    self, check as lcheck, ProofAction, ProofState,
};
use super::math::{self, check as mcheck, Action, State};

/// The outcome of one rollout.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// True when the rollout ended in an accepted terminal state within the budget.
    pub success: bool,
    /// Actions emitted (including the terminal one).
    pub steps: usize,
    /// 1 when the rollout emitted an illegal action.
    pub invalid: usize,
    /// 1 when the budget ran out.
    pub budget_out: usize,
}

/// Metrics of one math baseline on one split.
#[derive(Clone, Debug, Default)]
pub struct MathMetrics {
    /// Equations evaluated.
    pub equations: usize,
    /// Equations solved (checker-verified trace with the right root).
    pub solved: usize,
    /// Actions emitted.
    pub actions: usize,
    /// Illegal actions emitted.
    pub invalid: usize,
    /// Rollouts that ran out of the budget.
    pub budget_out: usize,
    /// Steps summed over all rollouts.
    pub steps_total: usize,
}

impl MathMetrics {
    /// Percentage solved.
    pub fn solved_pct(&self) -> f64 {
        if self.equations == 0 {
            0.0
        } else {
            100.0 * self.solved as f64 / self.equations as f64
        }
    }
    /// Mean steps per rollout.
    pub fn mean_steps(&self) -> f64 {
        if self.equations == 0 {
            0.0
        } else {
            self.steps_total as f64 / self.equations as f64
        }
    }
}

/// Metrics of one entailment baseline on one split.
#[derive(Clone, Debug, Default)]
pub struct EntailMetrics {
    /// Tasks evaluated.
    pub tasks: usize,
    /// Correct labels.
    pub correct: usize,
    /// Tasks whose ground-truth label is "entailed".
    pub entailed: usize,
}

impl EntailMetrics {
    /// Accuracy.
    pub fn accuracy(&self) -> f64 {
        if self.tasks == 0 {
            0.0
        } else {
            self.correct as f64 / self.tasks as f64
        }
    }
}

/// Metrics of one proof baseline on the proof tasks.
#[derive(Clone, Debug, Default)]
pub struct ProofMetrics {
    /// Tasks evaluated.
    pub tasks: usize,
    /// Proofs accepted by the independent proof checker.
    pub proved: usize,
    /// Actions emitted.
    pub actions: usize,
    /// Illegal actions emitted.
    pub invalid: usize,
    /// Rollouts that ran out of the budget.
    pub budget_out: usize,
    /// Steps summed over all rollouts.
    pub steps_total: usize,
}

impl ProofMetrics {
    /// Percentage proved.
    pub fn proved_pct(&self) -> f64 {
        if self.tasks == 0 {
            0.0
        } else {
            100.0 * self.proved as f64 / self.tasks as f64
        }
    }
}

/// Roll a math policy out from `example`, scoring it with the independent checker.
pub fn math_rollout<F: FnMut(&State, usize) -> Option<Action>>(
    policy: &mut F,
    example: &MathExample,
    budget: usize,
) -> Outcome {
    let mut cur = example.state.clone();
    let mut trace: Vec<Action> = Vec::new();
    for step in 0..budget {
        let a = match policy(&cur, budget - step) {
            Some(a) => a,
            None => {
                return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 }
            }
        };
        trace.push(a);
        if !math::is_legal(&cur, &a) {
            return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 };
        }
        if a == Action::Stop {
            break;
        }
        match math::apply(&cur, &a) {
            Ok(n) => cur = n,
            Err(_) => {
                return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 }
            }
        }
    }
    if trace.last() != Some(&Action::Stop) {
        return Outcome { success: false, steps: trace.len(), invalid: 0, budget_out: 1 };
    }
    // the independent checker decides: the trace must verify and the root must match
    match mcheck::verify_trace(&example.state, &trace) {
        Ok(root) => Outcome {
            success: root == example.root && mcheck::substitute(&example.state, root),
            steps: trace.len(),
            invalid: 0,
            budget_out: 0,
        },
        Err(_) => Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 },
    }
}

/// Evaluate a math policy over `examples`.
pub fn eval_math<F: FnMut(&State, usize) -> Option<Action>>(
    examples: &[MathExample],
    mut policy: F,
    budget: usize,
) -> MathMetrics {
    let mut m = MathMetrics { equations: examples.len(), ..MathMetrics::default() };
    for e in examples {
        let o = math_rollout(&mut policy, e, budget);
        m.actions += o.steps;
        m.steps_total += o.steps;
        m.invalid += o.invalid;
        m.budget_out += o.budget_out;
        if o.success {
            m.solved += 1;
        }
    }
    m
}

/// The reference math policy: the deterministic reference solver (oracle control).
pub fn reference_math(state: &State, _remaining: usize) -> Option<Action> {
    math::reference_next(state)
}

/// The independent rule-based math policy.
pub fn rule_based_math(state: &State, _remaining: usize) -> Option<Action> {
    math::rule_based_next(state)
}

/// A random legal-action policy (seeded).
pub struct RandomLegal {
    rng: SplitMix64,
}

impl RandomLegal {
    /// A random legal policy with its own seed.
    pub fn new(seed: u64) -> RandomLegal {
        RandomLegal { rng: SplitMix64::new(seed) }
    }

    /// A uniformly random legal math action.
    pub fn math_next(&mut self, state: &State) -> Option<Action> {
        let legal: Vec<Action> = math::candidates(state)
            .into_iter()
            .filter(|a| math::is_legal(state, a))
            .collect();
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }

    /// A uniformly random legal proof action.
    pub fn proof_next(&mut self, state: &ProofState) -> Option<ProofAction> {
        let legal: Vec<ProofAction> = logic::proof_candidates(state)
            .into_iter()
            .filter(|a| logic::is_legal(state, a))
            .collect();
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }

    /// A fair coin.
    pub fn coin(&mut self) -> bool {
        self.rng.below(2) == 1
    }
}

/// Evaluate the reference entailment label (the truth table) — the oracle control.
pub fn eval_entail_reference(examples: &[EntailExample]) -> EntailMetrics {
    let mut m = EntailMetrics { tasks: examples.len(), ..EntailMetrics::default() };
    for e in examples {
        let pred = logic::entails(&e.premises, &e.query);
        if pred == e.label {
            m.correct += 1;
        }
        if e.label {
            m.entailed += 1;
        }
    }
    m
}

/// Evaluate a random-answer entailment baseline.
pub fn eval_entail_random(examples: &[EntailExample], seed: u64) -> EntailMetrics {
    let mut rng = SplitMix64::new(seed);
    let mut m = EntailMetrics { tasks: examples.len(), ..EntailMetrics::default() };
    for e in examples {
        let pred = rng.below(2) == 1;
        if pred == e.label {
            m.correct += 1;
        }
        if e.label {
            m.entailed += 1;
        }
    }
    m
}

/// Roll a proof policy out from a proof example, scoring it with the independent checker.
pub fn proof_rollout<F: FnMut(&ProofState) -> Option<ProofAction>>(
    policy: &mut F,
    example: &ProofExample,
    budget: usize,
) -> Outcome {
    let mut cur = example.state.clone();
    let mut trace: Vec<ProofAction> = Vec::new();
    for _ in 0..budget {
        let a = match policy(&cur) {
            Some(a) => a,
            None => {
                return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 }
            }
        };
        trace.push(a);
        if !logic::is_legal(&cur, &a) {
            return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 };
        }
        match logic::apply(&cur, &a) {
            Ok(n) => cur = n,
            Err(_) => {
                return Outcome { success: false, steps: trace.len(), invalid: 1, budget_out: 0 }
            }
        }
        if a == ProofAction::Finish {
            let ok = lcheck::verify_proof(&example.state, &trace).is_ok();
            return Outcome { success: ok, steps: trace.len(), invalid: 0, budget_out: 0 };
        }
    }
    Outcome { success: false, steps: trace.len(), invalid: 0, budget_out: 1 }
}

/// Evaluate a proof policy over the proof tasks.
pub fn eval_proof<F: FnMut(&ProofState) -> Option<ProofAction>>(
    examples: &[ProofExample],
    mut policy: F,
    budget: usize,
) -> ProofMetrics {
    let mut m = ProofMetrics { tasks: examples.len(), ..ProofMetrics::default() };
    for e in examples {
        let o = proof_rollout(&mut policy, e, budget);
        m.actions += o.steps;
        m.steps_total += o.steps;
        m.invalid += o.invalid;
        m.budget_out += o.budget_out;
        if o.success {
            m.proved += 1;
        }
    }
    m
}

/// The reference proof policy (the forward-chaining constructor).
pub fn reference_proof_next(state: &ProofState) -> Option<ProofAction> {
    // one step of the reference constructor: the first action of its trace
    let trace = logic::reference_proof(state, 6)?;
    trace.first().copied()
}

/// The independent rule-based proof policy.
pub fn rule_based_proof_next(state: &ProofState) -> Option<ProofAction> {
    logic::rule_based_proof_next(state)
}
