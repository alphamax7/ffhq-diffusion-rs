//! R01 minimal pilot — the experiment driver: teacher-forced pairs, training, evaluation.
//!
//! Everything here is CPU-only and deterministic: the dataset comes from
//! [`crate::r01::generator`], the supervision from the reference solver, the policies
//! from [`crate::r01::policy`]. No test tuning: the frozen test set is used once per
//! seed and never to choose anything.
//!
//! Teacher forcing (amended specification §6): the target of a state on the **canonical
//! reference trace** is the reference action plus every legal candidate whose successor
//! is *isomorphic* to the reference successor (same multiset of side/kind/coefficient,
//! ignoring opaque ids) — the "equivalent pointer choices for interchangeable terms".
//! Locally legal actions that lead somewhere else are **not** targets.

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;

use super::equation::{apply, candidates, is_legal, signature, Action, State, BUDGET};
use super::generator::{Dataset, PRESENTATIONS};
use super::policy::{make_optimizer, EncoderKind, Policy};
use super::solver::{reference_trace, rollout, Rollout};

/// One teacher-forced example: a state, the remaining budget and its target mask.
#[derive(Clone)]
pub struct TrainPair {
    /// The state.
    pub state: State,
    /// Actions still available before the state (`24 - step` along the reference trace).
    pub remaining: usize,
    /// 1.0 for the reference action and for every legal candidate whose successor is
    /// isomorphic to the reference successor, else 0.0.
    pub acceptable: Vec<f32>,
}

/// The number of reference actions from `state` (including the final `Stop`), if the
/// reference solver finishes within the budget.
pub fn solver_len(state: &State) -> Option<usize> {
    reference_trace(state).map(|t| t.len())
}

/// The teacher-forced target set of `state` for the canonical action `reference`:
/// the reference action and every legal candidate whose successor state is isomorphic
/// to `apply(state, reference)` (same side/kind/coefficient multiset, ids ignored).
pub fn acceptable_mask(state: &State, reference: &Action) -> Result<Vec<f32>> {
    let acts = candidates(state);
    let mut mask = vec![0f32; acts.len()];
    if !is_legal(state, reference) {
        return Ok(mask);
    }
    let target = signature(&apply(state, reference)?);
    for (i, a) in acts.iter().enumerate() {
        if !is_legal(state, a) {
            continue;
        }
        let next = apply(state, a)?;
        if signature(&next) == target {
            mask[i] = 1.0;
        }
    }
    Ok(mask)
}

/// All teacher-forced pairs of the canonical reference traces of `equations`.
pub fn teacher_pairs(equations: &[State]) -> Result<Vec<TrainPair>> {
    let mut out = Vec::new();
    for eq in equations {
        let trace = match reference_trace(eq) {
            Some(t) => t,
            None => continue,
        };
        let mut cur = eq.clone();
        for (step, action) in trace.iter().enumerate() {
            let acceptable = acceptable_mask(&cur, action)?;
            out.push(TrainPair {
                state: cur.clone(),
                remaining: BUDGET.saturating_sub(step),
                acceptable,
            });
            if *action == Action::Stop {
                break;
            }
            cur = apply(&cur, action)?;
        }
    }
    Ok(out)
}

/// The evaluation metrics of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct Eval {
    /// Equations evaluated.
    pub equations: usize,
    /// Presentations evaluated (`equations` × 4 on test, `equations` on train/val).
    pub presentations: usize,
    /// Equations solved on **all four** presentations (the primary metric on test).
    pub solved_equations: usize,
    /// Presentations solved.
    pub solved_presentations: usize,
    /// Rollouts that emitted an illegal action.
    pub invalid_presentations: usize,
    /// Rollouts that emitted `Stop` at a non-goal state.
    pub premature_stops: usize,
    /// Rollouts that ran out of the 24-action budget.
    pub budget_outs: usize,
    /// Actions emitted over all rollouts.
    pub actions_emitted: usize,
    /// Actions that were illegal.
    pub invalid_actions: usize,
    /// Illegal actions by category: 0 none, 1 combine, 2 move, 3 scale, 4 stop.
    pub invalid_by_kind: [usize; 5],
    /// Steps summed over all rollouts.
    pub steps_total: usize,
    /// Equations whose four presentations produced the same action-type sequence.
    pub permutation_consistent: usize,
}

impl Eval {
    /// Percentage of equations solved on all four presentations.
    pub fn solved_pct(&self) -> f64 {
        if self.equations == 0 {
            0.0
        } else {
            100.0 * self.solved_equations as f64 / self.equations as f64
        }
    }

    /// Fraction of emitted actions that were illegal.
    pub fn invalid_action_rate(&self) -> f64 {
        if self.actions_emitted == 0 {
            0.0
        } else {
            self.invalid_actions as f64 / self.actions_emitted as f64
        }
    }

    /// Fraction of rollouts that stopped early at a non-goal state.
    pub fn premature_stop_rate(&self) -> f64 {
        if self.presentations == 0 {
            0.0
        } else {
            self.premature_stops as f64 / self.presentations as f64
        }
    }

    /// Mean actions per rollout.
    pub fn mean_steps(&self) -> f64 {
        if self.presentations == 0 {
            0.0
        } else {
            self.steps_total as f64 / self.presentations as f64
        }
    }

    /// Fraction of equations whose four presentations agree on the action-type sequence.
    pub fn permutation_consistency(&self) -> f64 {
        if self.equations == 0 {
            0.0
        } else {
            self.permutation_consistent as f64 / self.equations as f64
        }
    }
}

/// The action type as a small tag, for the permutation-consistency comparison.
fn action_type(a: &Action) -> u8 {
    match a {
        Action::Combine { .. } => 0,
        Action::Move { .. } => 1,
        Action::Scale { .. } => 2,
        Action::Stop => 3,
    }
}

/// The action-type sequence of a rollout under a policy closure.
fn type_trace<F: FnMut(&State, usize) -> Option<Action>>(
    policy: &mut F,
    state: &State,
) -> Vec<u8> {
    let mut cur = state.clone();
    let mut out = Vec::new();
    for step in 0..BUDGET {
        let a = match policy(&cur, BUDGET - step) {
            Some(a) => a,
            None => break,
        };
        out.push(action_type(&a));
        if !is_legal(&cur, &a) || a == Action::Stop {
            break;
        }
        match apply(&cur, &a) {
            Ok(n) => cur = n,
            Err(_) => break,
        }
    }
    out
}

fn record(ev: &mut Eval, r: &Rollout) {
    ev.presentations += 1;
    ev.steps_total += r.steps;
    ev.actions_emitted += r.steps;
    if r.success {
        ev.solved_presentations += 1;
    }
    if r.invalid > 0 {
        ev.invalid_presentations += 1;
        ev.invalid_actions += 1;
        let k = r.invalid_kind as usize;
        if k < 5 {
            ev.invalid_by_kind[k] += 1;
        }
    }
    if r.premature_stop > 0 {
        ev.premature_stops += 1;
    }
    if r.budget_out > 0 {
        ev.budget_outs += 1;
    }
}

/// Evaluate a policy closure on the four presentations of every test equation.
pub fn eval_test<F: FnMut(&State, usize) -> Option<Action>>(
    dataset: &Dataset,
    mut policy: F,
) -> Result<Eval> {
    let mut ev = Eval { equations: dataset.test.equations.len(), ..Eval::default() };
    for i in 0..dataset.test.equations.len() {
        let presentations = dataset.test_presentations(i)?;
        let mut all_ok = true;
        let mut types: Vec<Vec<u8>> = Vec::with_capacity(PRESENTATIONS);
        for p in &presentations {
            let r = rollout(&mut policy, p);
            record(&mut ev, &r);
            all_ok = all_ok && r.success;
            types.push(type_trace(&mut policy, p));
        }
        if all_ok {
            ev.solved_equations += 1;
        }
        if types.windows(2).all(|w| w[0] == w[1]) {
            ev.permutation_consistent += 1;
        }
    }
    Ok(ev)
}

/// Evaluate a policy closure on one presentation of every equation of a split.
pub fn eval_split<F: FnMut(&State, usize) -> Option<Action>>(
    equations: &[State],
    mut policy: F,
) -> Eval {
    let mut ev = Eval { equations: equations.len(), ..Eval::default() };
    for e in equations {
        let r = rollout(&mut policy, e);
        record(&mut ev, &r);
        if r.success {
            ev.solved_equations += 1;
        }
    }
    ev
}

/// Teacher-forced accuracy with its counts: the number of teacher states evaluated and
/// the number whose argmax action is an acceptable target.
#[derive(Clone, Copy, Debug, Default)]
pub struct TfEval {
    /// Teacher states evaluated.
    pub n: usize,
    /// States whose argmax candidate is in the acceptable target set.
    pub correct: usize,
}

impl TfEval {
    /// `correct / n` (`0.0` when `n == 0`).
    pub fn accuracy(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.correct as f64 / self.n as f64
        }
    }
}

/// Teacher-forced accuracy of a policy on a set of pairs: the fraction of states whose
/// argmax action is an acceptable target.
pub fn tf_accuracy(policy: &Policy, pairs: &[TrainPair]) -> Result<TfEval> {
    let mut ev = TfEval { n: pairs.len(), correct: 0 };
    for p in pairs {
        let acts = candidates(&p.state);
        let a = policy.greedy(&p.state, p.remaining)?;
        if let Some(i) = acts.iter().position(|c| *c == a) {
            if p.acceptable.get(i).copied().unwrap_or(0.0) > 0.0 {
                ev.correct += 1;
            }
        }
    }
    Ok(ev)
}

/// Train one policy on `pairs` for `steps` single-example AdamW updates sampled with
/// the seed's own RNG. Returns the policy and the mean loss of the last 1000 steps.
pub fn train_policy(
    kind: EncoderKind,
    seed: u64,
    pairs: &[TrainPair],
    steps: usize,
    lr: f32,
) -> Result<(Policy, f32)> {
    if pairs.is_empty() {
        return Err(Error::State("r01: no teacher-forced pairs to train on".into()));
    }
    let policy = Policy::new(kind, seed)?;
    let params = policy.params();
    let mut opt = make_optimizer(lr)?;
    let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut tail = 0f64;
    let mut tail_n = 0usize;
    for step in 0..steps {
        let i = rng.below(pairs.len());
        let p = &pairs[i];
        let loss = policy.train_step(&mut opt, &params, &p.state, p.remaining, &p.acceptable)?;
        if step + 1000 >= steps {
            tail += loss as f64;
            tail_n += 1;
        }
    }
    Ok((policy, if tail_n == 0 { 0.0 } else { (tail / tail_n as f64) as f32 }))
}

/// The reference-solver baseline: the deterministic solver as a policy.
pub fn reference_policy(state: &State, _remaining: usize) -> Option<Action> {
    super::solver::reference_next(state)
}

/// The handwritten balancing policy.
pub fn handwritten_policy(state: &State, _remaining: usize) -> Option<Action> {
    super::solver::handwritten_policy(state)
}

/// The random legal-action policy: uniform over the legal actions of the state.
pub struct RandomLegal {
    rng: SplitMix64,
}

impl RandomLegal {
    /// A random legal policy with its own seed.
    pub fn new(seed: u64) -> RandomLegal {
        RandomLegal { rng: SplitMix64::new(seed) }
    }

    /// The next action: uniformly drawn from the legal actions.
    pub fn next(&mut self, state: &State, _remaining: usize) -> Option<Action> {
        let legal: Vec<Action> = candidates(state)
            .into_iter()
            .filter(|a| is_legal(state, a))
            .collect();
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }
}
