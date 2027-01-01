//! R2-01B — the learned candidate scorer for the non-saturated task and the set-valued
//! objective.
//!
//! The scorer is the R2-01 tree encoder plus one learned bias per action kind
//! (`reduce` / `swap`): `score(node, kind) = v·tanh(W_s [h; ctx] + b_s) + bias[kind]`.
//! `Stop` has no node; it is the only legal candidate at a constant root.
//!
//! Training uses the **set-valued** target of R2-01B: `T(s)` is the set of legal actions
//! that strictly decrease the progress measure, and the loss is
//! `L(s) = -log sum_{a in T(s)} p(a | s)`. Swaps are legal candidates that are not in
//! `T(s)`, so the loss is strictly positive until the model separates the two kinds.
//! All gradients are hand-written and checked against finite differences in
//! `tests/r2_01b.rs`.

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::expr::State;
use super::expr_b::{
    apply_b, candidates_b, is_legal_b, target_set, ActionB,
};
use super::expr_gen::ExprExample;
use super::expr_learn::{backward_dscores, encode, head_activation, node_score, Encoded, Grads, Model};

/// A model over the extended action schema: the R2-01 encoder plus two action-kind biases.
#[derive(Clone, Debug)]
pub struct ModelB {
    /// The tree encoder and node head.
    pub base: Model,
    /// Bias added to every `ReduceNode` score.
    pub bias_reduce: f64,
    /// Bias added to every `SwapCommutativeChildren` score.
    pub bias_swap: f64,
}

impl ModelB {
    /// Deterministic initialisation.
    pub fn init(d: usize, seed: u64) -> ModelB {
        ModelB { base: Model::init(d, seed), bias_reduce: 0.0, bias_swap: 0.0 }
    }

    /// Number of parameters.
    pub fn parameters(&self) -> usize {
        self.base.parameters() + 2
    }

    /// Model size in bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }
}

fn index_of(state: &State, id: u32) -> Option<usize> {
    state.nodes.iter().position(|n| n.id == id)
}

/// The score of one legal action of the extended schema.
pub fn action_score(m: &ModelB, enc: &Encoded, state: &State, a: &ActionB) -> f64 {
    match *a {
        ActionB::Stop => 0.0,
        ActionB::ReduceNode { id } => match index_of(state, id) {
            Some(i) => node_score(&m.base, enc, i) + m.bias_reduce,
            None => f64::NEG_INFINITY,
        },
        ActionB::SwapCommutativeChildren { id } => match index_of(state, id) {
            Some(i) => node_score(&m.base, enc, i) + m.bias_swap,
            None => f64::NEG_INFINITY,
        },
    }
}

/// Every legal candidate of the extended schema, in the fixed candidate order.
pub fn legal_candidates_b(state: &State) -> Vec<ActionB> {
    candidates_b(state).into_iter().filter(|a| is_legal_b(state, a)).collect()
}

/// The model's action: the highest-scoring legal candidate (ties keep the first in the
/// fixed candidate order).
pub fn best_action_b(m: &ModelB, state: &State) -> Option<ActionB> {
    let legal = legal_candidates_b(state);
    if legal.is_empty() {
        return None;
    }
    if legal.len() == 1 {
        return Some(legal[0]);
    }
    let enc = encode(&m.base, state);
    let mut best: Option<(f64, ActionB)> = None;
    for a in legal.iter() {
        let s = action_score(m, &enc, state, a);
        let better = match best {
            None => true,
            Some((bs, _)) => s > bs,
        };
        if better {
            best = Some((s, *a));
        }
    }
    best.map(|(_, a)| a)
}

/// The scores of every legal candidate, in candidate order.
pub fn candidate_scores(m: &ModelB, enc: &Encoded, state: &State) -> Vec<(ActionB, f64)> {
    legal_candidates_b(state)
        .into_iter()
        .map(|a| (a, action_score(m, enc, state, &a)))
        .collect()
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let mut mx = f64::NEG_INFINITY;
    for s in scores.iter() {
        if *s > mx {
            mx = *s;
        }
    }
    let mut p: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
    let z: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= z;
    }
    p
}

/// The set-valued loss of one state: `-log sum_{a in T(s)} p(a)`, its gradient w.r.t. the
/// candidate scores, and the total target probability mass.
pub fn setvalued_loss(m: &ModelB, state: &State) -> Result<(f64, Vec<f64>, f64)> {
    let enc = encode(&m.base, state);
    let legal = legal_candidates_b(state);
    if legal.is_empty() {
        return Ok((0.0, Vec::new(), 1.0));
    }
    let target = target_set(state);
    let scores: Vec<f64> = legal.iter().map(|a| action_score(m, &enc, state, a)).collect();
    let p = softmax(&scores);
    let mut mass = 0.0;
    for (j, a) in legal.iter().enumerate() {
        if target.iter().any(|t| t == a) {
            mass += p[j];
        }
    }
    let loss = -mass.max(1e-12).ln();
    // dL/ds_j = p_j - 1{j in T} p_j / mass
    let mut dscore = vec![0.0; legal.len()];
    for j in 0..legal.len() {
        let in_t = target.iter().any(|t| t == &legal[j]);
        dscore[j] = p[j] - if in_t { p[j] / mass.max(1e-12) } else { 0.0 };
    }
    Ok((loss, dscore, mass))
}

/// One gradient step on a single state (used by the finite-difference test).
pub fn step_loss_b(m: &ModelB, state: &State) -> Result<(f64, Grads, f64, f64)> {
    let enc = encode(&m.base, state);
    let legal = legal_candidates_b(state);
    let target = target_set(state);
    let scores: Vec<f64> = legal.iter().map(|a| action_score(m, &enc, state, a)).collect();
    let p = softmax(&scores);
    let mut mass = 0.0;
    for (j, a) in legal.iter().enumerate() {
        if target.iter().any(|t| t == a) {
            mass += p[j];
        }
    }
    let loss = -mass.max(1e-12).ln();
    let mut dscore = vec![0.0; legal.len()];
    for j in 0..legal.len() {
        let in_t = target.iter().any(|t| t == &legal[j]);
        dscore[j] = p[j] - if in_t { p[j] / mass.max(1e-12) } else { 0.0 };
    }
    let mut g = m.base.zero_grads();
    let mut gb_reduce = 0.0;
    let mut gb_swap = 0.0;
    let mut nodes: Vec<usize> = Vec::new();
    let mut acts: Vec<Vec<f64>> = Vec::new();
    let mut ds: Vec<f64> = Vec::new();
    for (j, a) in legal.iter().enumerate() {
        match *a {
            ActionB::Stop => {}
            ActionB::ReduceNode { id } | ActionB::SwapCommutativeChildren { id } => {
                if let Some(i) = index_of(state, id) {
                    nodes.push(i);
                    acts.push(head_activation(&m.base, &enc, i));
                    ds.push(dscore[j]);
                    if matches!(a, ActionB::ReduceNode { .. }) {
                        gb_reduce += dscore[j];
                    } else {
                        gb_swap += dscore[j];
                    }
                }
            }
        }
    }
    if !nodes.is_empty() {
        backward_dscores(&m.base, state, &enc, &nodes, &acts, &ds, &mut g);
    }
    Ok((loss, g, gb_reduce, gb_swap))
}

/// What a training run did.
#[derive(Clone, Debug, Default)]
pub struct TrainStatsB {
    /// Training examples.
    pub examples: usize,
    /// Training states used.
    pub states: usize,
    /// Epochs.
    pub epochs: usize,
    /// Mean set-valued loss before training (measured with the initial weights).
    pub initial_loss: f64,
    /// Mean set-valued loss after the last epoch.
    pub final_loss: f64,
    /// Parameters.
    pub parameters: usize,
}

/// Train on the set-valued target.
pub fn train_b(
    tasks: &[ExprExample],
    epochs: usize,
    lr: f64,
    seed: u64,
    d: usize,
) -> Result<(ModelB, TrainStatsB)> {
    // the training states: every non-terminal state along the reference progress trace
    let mut samples: Vec<State> = Vec::new();
    for e in tasks {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if let ActionB::Stop = to_action_b(a) {
                break;
            }
            if !cur.is_const_root() {
                samples.push(cur.clone());
            }
            let next = apply_b(&cur, &to_action_b(a))?;
            cur = next;
        }
    }
    let mut model = ModelB::init(d, seed);
    let mut stats = TrainStatsB {
        examples: tasks.len(),
        states: samples.len(),
        epochs,
        parameters: model.parameters(),
        ..TrainStatsB::default()
    };
    let (l0, _, _) = mean_setvalued(&model, &samples)?;
    stats.initial_loss = l0;
    stats.final_loss = l0;
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0B01_B01B);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut loss_sum = 0.0;
        let mut n = 0usize;
        for &s in order.iter() {
            let (loss, g, gb_r, gb_s) = step_loss_b(&model, &samples[s])?;
            model.base.sgd(&g, lr);
            model.bias_reduce -= lr * gb_r;
            model.bias_swap -= lr * gb_s;
            loss_sum += loss;
            n += 1;
        }
        stats.final_loss = if n == 0 { 0.0 } else { loss_sum / n as f64 };
    }
    Ok((model, stats))
}

fn to_action_b(a: &super::expr::Action) -> ActionB {
    match *a {
        super::expr::Action::ReduceNode { id } => ActionB::ReduceNode { id },
        super::expr::Action::Stop => ActionB::Stop,
    }
}

fn mean_setvalued(m: &ModelB, samples: &[State]) -> Result<(f64, f64, usize)> {
    let mut loss_sum = 0.0;
    let mut mass_sum = 0.0;
    let mut n = 0usize;
    for s in samples {
        let (l, _, mass) = setvalued_loss(m, s)?;
        loss_sum += l;
        mass_sum += mass;
        n += 1;
    }
    if n == 0 {
        return Ok((0.0, 0.0, 0));
    }
    Ok((loss_sum / n as f64, mass_sum / n as f64, n))
}

/// Mean set-valued loss and mean target probability mass of a model over the reference
/// states of `tasks`.
pub fn eval_setvalued(m: &ModelB, tasks: &[ExprExample]) -> Result<(f64, f64, usize)> {
    let mut samples: Vec<State> = Vec::new();
    for e in tasks {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if let super::expr::Action::Stop = a {
                break;
            }
            if !cur.is_const_root() {
                samples.push(cur.clone());
            }
            cur = apply_b(&cur, &to_action_b(a))?;
        }
    }
    mean_setvalued(m, &samples)
}

/// A rollout outcome of the extended task.
#[derive(Clone, Copy, Debug, Default)]
pub struct OutcomeB {
    /// True when the independent checker accepted the trace and the answer is exact.
    pub success: bool,
    /// Actions emitted (including `Stop`).
    pub steps: usize,
    /// 1 when the policy produced an illegal or missing action.
    pub invalid: usize,
    /// 1 when the budget ran out.
    pub budget_out: usize,
    /// 1 when the trace reached Stop but the checker rejected it.
    pub rejected: usize,
    /// Non-progressing actions (swaps) taken.
    pub nonprogress: usize,
    /// Decisions where the chosen action was in the target set.
    pub target_hits: usize,
    /// Decisions made (every emitted action except `Stop`).
    pub decisions: usize,
}

/// Roll a policy out from an example under its budget, scored by the independent checker.
pub fn rollout_b<F: FnMut(&State) -> Option<ActionB>>(
    policy: &mut F,
    example: &ExprExample,
    budget: usize,
) -> OutcomeB {
    use super::expr_b::check_b;
    let mut cur = example.state.clone();
    let mut steps: Vec<check_b::Step> = Vec::new();
    let mut o = OutcomeB::default();
    for _ in 0..budget {
        let a = match policy(&cur) {
            Some(a) => a,
            None => {
                o.invalid = 1;
                o.steps = steps.len();
                return o;
            }
        };
        if !is_legal_b(&cur, &a) {
            o.invalid = 1;
            o.steps = steps.len();
            return o;
        }
        let target = target_set(&cur);
        if !matches!(a, ActionB::Stop) {
            o.decisions += 1;
            if target.iter().any(|t| *t == a) {
                o.target_hits += 1;
            } else {
                o.nonprogress += 1;
            }
        }
        let next = match apply_b(&cur, &a) {
            Ok(n) => n,
            Err(_) => {
                o.invalid = 1;
                o.steps = steps.len();
                return o;
            }
        };
        steps.push(check_b::Step { action: a, successor: next.clone() });
        cur = next;
        if a == ActionB::Stop {
            o.steps = steps.len();
            return match check_b::verify_trace(&example.state, &steps, budget) {
                Ok(v) => {
                    o.success = v == example.answer;
                    if !o.success {
                        o.rejected = 1;
                    }
                    o
                }
                Err(_) => {
                    o.rejected = 1;
                    o
                }
            };
        }
    }
    o.steps = steps.len();
    o.budget_out = 1;
    o
}

/// Metrics of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct MetricsB {
    /// Tasks evaluated.
    pub examples: usize,
    /// Complete goal successes (verified trace with the exact answer).
    pub solved: usize,
    /// Actions emitted.
    pub actions: usize,
    /// Illegal or missing actions.
    pub invalid: usize,
    /// Budget exhaustions.
    pub budget_out: usize,
    /// Traces rejected by the independent checker.
    pub rejected: usize,
    /// Non-progressing actions (swaps).
    pub nonprogress: usize,
    /// Decisions where the chosen action was in the target set.
    pub target_hits: usize,
    /// Decisions made.
    pub decisions: usize,
    /// Sum of steps.
    pub steps_total: usize,
}

impl MetricsB {
    /// Percentage solved.
    pub fn solved_pct(&self) -> f64 {
        if self.examples == 0 {
            0.0
        } else {
            100.0 * self.solved as f64 / self.examples as f64
        }
    }
    /// Target-set action accuracy.
    pub fn target_accuracy(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            self.target_hits as f64 / self.decisions as f64
        }
    }
    /// Fraction of decisions that were non-progressing.
    pub fn nonprogress_fraction(&self) -> f64 {
        if self.decisions == 0 {
            0.0
        } else {
            self.nonprogress as f64 / self.decisions as f64
        }
    }
    /// Mean steps per rollout.
    pub fn mean_steps(&self) -> f64 {
        if self.examples == 0 {
            0.0
        } else {
            self.steps_total as f64 / self.examples as f64
        }
    }
    /// Valid-transition rate: fraction of emitted actions that were legal and applied.
    pub fn valid_rate(&self) -> f64 {
        if self.actions == 0 {
            0.0
        } else {
            1.0 - (self.invalid as f64) / (self.actions as f64 + self.invalid as f64)
        }
    }
}

/// Evaluate a policy on a set of tasks with per-example budgets.
pub fn evaluate_b<F: FnMut(&State) -> Option<ActionB>>(
    tasks: &[ExprExample],
    budgets: &[usize],
    mut policy: F,
) -> MetricsB {
    let mut m = MetricsB { examples: tasks.len(), ..MetricsB::default() };
    for (i, e) in tasks.iter().enumerate() {
        let o = rollout_b(&mut policy, e, budgets[i]);
        m.actions += o.steps;
        m.steps_total += o.steps;
        m.invalid += o.invalid;
        m.budget_out += o.budget_out;
        m.rejected += o.rejected;
        m.nonprogress += o.nonprogress;
        m.target_hits += o.target_hits;
        m.decisions += o.decisions;
        if o.success {
            m.solved += 1;
        }
    }
    m
}

/// A seeded random legal policy over the extended action set.
pub struct RandomLegalB {
    rng: SplitMix64,
}

impl RandomLegalB {
    /// A random legal policy with its own seed.
    pub fn new(seed: u64) -> RandomLegalB {
        RandomLegalB { rng: SplitMix64::new(seed) }
    }

    /// A uniformly random legal candidate (reductions and swaps).
    pub fn next(&mut self, state: &State) -> Option<ActionB> {
        let legal = legal_candidates_b(state);
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }
}

/// The reference policy of the extended task (progress actions only).
pub fn reference_policy_b(state: &State) -> Option<ActionB> {
    super::expr_b::reference_b(state)
}

/// The independent heuristic policy of the extended task (progress actions only).
pub fn heuristic_policy_b(state: &State) -> Option<ActionB> {
    super::expr_b::heuristic_b(state)
}
