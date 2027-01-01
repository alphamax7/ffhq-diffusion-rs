//! R2-01C — the learned candidate scorer for the constrained task and its set-valued
//! objective.
//!
//! The scorer is the R2-01 tree encoder plus one learned bias per action kind:
//!
//! `score(node, kind) = v·tanh(W_s [h; ctx] + b_s) + bias[kind]`.
//!
//! The **price is not a model input**: the policy sees the tree and the legal candidates
//! only, so the price of an action has to be inferred from the node it reduces (its
//! operator kind and the remaining size of the tree). That is what makes the encoder
//! necessary and the bias-only ablation weak.
//!
//! Training uses the set-valued target of R2-01C: `T(s)` is the set of legal actions
//! whose price plus the optimal cost of the successor fits in the budget left, and the
//! loss is `L(s) = -log sum_{a in T(s)} p(a | s)`.

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::expr::State;
use super::expr_b::ActionB;
use super::expr_c::{apply_c, candidates_c, cost_of, is_legal_c, target_actions, StateC};
use super::expr_learn::{backward_dscores, encode, head_activation, node_score, Encoded, Grads};
use super::expr_learn_b::{legal_candidates_b, ModelB};
use super::expr_gen_c::TaskC;

/// A model over the constrained task: the tree encoder plus the action-kind biases.
#[derive(Clone, Debug)]
pub struct ModelC {
    /// The R2-01 tree encoder plus the two action-kind biases.
    pub b: ModelB,
}

impl ModelC {
    /// Deterministic initialisation.
    pub fn init(d: usize, seed: u64) -> ModelC {
        ModelC { b: ModelB::init(d, seed) }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.b.parameters()
    }
    /// Model bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }
}

fn index_of(state: &State, id: u32) -> Option<usize> {
    state.nodes.iter().position(|n| n.id == id)
}

/// The score of one legal action of the constrained task.
pub fn score_c(m: &ModelC, enc: &Encoded, s: &StateC, a: &ActionB) -> f64 {
    match *a {
        ActionB::Stop => return 0.0,
        ActionB::ReduceNode { id } => match index_of(&s.tree, id) {
            Some(i) => node_score(&m.b.base, enc, i) + m.b.bias_reduce,
            None => return f64::NEG_INFINITY,
        },
        ActionB::SwapCommutativeChildren { id } => match index_of(&s.tree, id) {
            Some(i) => node_score(&m.b.base, enc, i) + m.b.bias_swap,
            None => return f64::NEG_INFINITY,
        },
    }
}

/// The legal candidates of a constrained state.
pub fn legal_candidates_c(s: &StateC) -> Vec<ActionB> {
    candidates_c(s).into_iter().filter(|a| is_legal_c(s, a)).collect()
}

/// The model's action: the highest-scoring legal candidate (ties keep the first).
pub fn best_action_c(m: &ModelC, s: &StateC) -> Option<ActionB> {
    let legal = legal_candidates_c(s);
    if legal.is_empty() {
        return None;
    }
    if legal.len() == 1 {
        return Some(legal[0]);
    }
    let enc = encode(&m.b.base, &s.tree);
    let mut best: Option<(f64, ActionB)> = None;
    for a in legal.iter() {
        let sc = score_c(m, &enc, s, a);
        let better = match best {
            None => true,
            Some((bs, _)) => sc > bs,
        };
        if better {
            best = Some((sc, *a));
        }
    }
    best.map(|(_, a)| a)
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

/// The set-valued loss of one state and the gradient of its scores.
pub fn setvalued_loss_c(m: &ModelC, s: &StateC) -> Result<(f64, Vec<f64>, Vec<ActionB>, f64)> {
    let legal = legal_candidates_c(s);
    if legal.is_empty() {
        return Ok((0.0, Vec::new(), Vec::new(), 1.0));
    }
    let enc = encode(&m.b.base, &s.tree);
    let scores: Vec<f64> = legal.iter().map(|a| score_c(m, &enc, s, a)).collect();
    let p = softmax(&scores);
    let target = target_actions(s);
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
    Ok((loss, dscore, legal, mass))
}

/// One gradient step on a single state: returns (loss, base grads, bias grads, w_cost grad).
pub fn step_loss_c(m: &ModelC, s: &StateC) -> Result<(f64, Grads, f64, f64)> {
    let (loss, dscore, legal, _mass) = setvalued_loss_c(m, s)?;
    let enc = encode(&m.b.base, &s.tree);
    let mut g = m.b.base.zero_grads();
    let mut gb_reduce = 0.0;
    let mut gb_swap = 0.0;
    let mut nodes: Vec<usize> = Vec::new();
    let mut acts: Vec<Vec<f64>> = Vec::new();
    let mut ds: Vec<f64> = Vec::new();
    for (j, a) in legal.iter().enumerate() {
        match *a {
            ActionB::Stop => {}
            ActionB::ReduceNode { id } | ActionB::SwapCommutativeChildren { id } => {
                if let Some(i) = index_of(&s.tree, id) {
                    nodes.push(i);
                    acts.push(head_activation(&m.b.base, &enc, i));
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
        backward_dscores(&m.b.base, &s.tree, &enc, &nodes, &acts, &ds, &mut g);
    }
    Ok((loss, g, gb_reduce, gb_swap))
}

/// Training statistics.
#[derive(Clone, Debug, Default)]
pub struct TrainStatsC {
    /// Training examples.
    pub examples: usize,
    /// Training states.
    pub states: usize,
    /// Epochs.
    pub epochs: usize,
    /// Mean set-valued loss before training.
    pub initial_loss: f64,
    /// Mean set-valued loss after the last epoch.
    pub final_loss: f64,
    /// Parameters.
    pub parameters: usize,
}

fn trace_states(tasks: &[TaskC]) -> Result<Vec<StateC>> {
    // the training states follow the reference planner (exact cost) within the budget
    let mut out = Vec::new();
    for t in tasks {
        let mut cur = StateC { tree: t.example.state.clone(), left: t.budget };
        for _ in 0..(4 * t.example.operators + 16) {
            if cur.tree.is_const_root() {
                break;
            }
            out.push(cur.clone());
            match super::expr_c::reference_c(&cur) {
                Some(a) => cur = apply_c(&cur, &a)?,
                None => break,
            }
        }
    }
    Ok(out)
}

fn mean_loss(m: &ModelC, states: &[StateC]) -> Result<f64> {
    let mut sum = 0.0;
    let mut n = 0usize;
    for s in states {
        let (l, _, _, _) = setvalued_loss_c(m, s)?;
        sum += l;
        n += 1;
    }
    Ok(if n == 0 { 0.0 } else { sum / n as f64 })
}

/// Train on the set-valued target (only the bias-only ablation is handled elsewhere).
pub fn train_c(
    tasks: &[TaskC],
    epochs: usize,
    lr: f64,
    seed: u64,
    d: usize,
    train_encoder: bool,
) -> Result<(ModelC, TrainStatsC)> {
    let samples = trace_states(tasks)?;
    let mut model = ModelC::init(d, seed);
    let mut stats = TrainStatsC {
        examples: tasks.len(),
        states: samples.len(),
        epochs,
        parameters: model.parameters(),
        ..TrainStatsC::default()
    };
    stats.initial_loss = mean_loss(&model, &samples)?;
    stats.final_loss = stats.initial_loss;
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0C01_C01C);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut sum = 0.0;
        let mut n = 0usize;
        for &s in order.iter() {
            let (loss, g, gb_r, gb_s) = step_loss_c(&model, &samples[s])?;
            if train_encoder {
                model.b.base.sgd(&g, lr);
            }
            model.b.bias_reduce -= lr * gb_r;
            model.b.bias_swap -= lr * gb_s;
            sum += loss;
            n += 1;
        }
        stats.final_loss = if n == 0 { 0.0 } else { sum / n as f64 };
    }
    Ok((model, stats))
}

/// A rollout outcome.
#[derive(Clone, Copy, Debug, Default)]
pub struct OutcomeC {
    /// Goal reached: `Stop` at a constant root, checker accepted, exact answer.
    pub success: bool,
    /// Actions emitted.
    pub steps: usize,
    /// 1 when an illegal action was emitted or no action was available.
    pub invalid: usize,
    /// 1 when the budget ran out before the goal.
    pub budget_out: usize,
    /// 1 when the checker rejected the trace.
    pub rejected: usize,
    /// Non-progressing (swap) actions taken.
    pub swaps: usize,
    /// Decisions where the chosen action was in the target set.
    pub target_hits: usize,
    /// Decisions made (every emitted non-Stop action).
    pub decisions: usize,
    /// Total price paid.
    pub spent: i64,
}

/// Roll a policy out on one task and verify it with the independent checker.
pub fn rollout_c<F: FnMut(&StateC) -> Option<ActionB>>(policy: &mut F, t: &TaskC) -> OutcomeC {
    use super::expr_c::check_c;
    let mut cur = StateC { tree: t.example.state.clone(), left: t.budget };
    let mut steps: Vec<check_c::Step> = Vec::new();
    let mut o = OutcomeC::default();
    let limit = 4 * (t.optimal.max(1) as usize) + 64;
    for _ in 0..limit {
        if legal_candidates_c(&cur).is_empty() {
            // nothing is affordable any more: the budget is exhausted
            o.steps = steps.len();
            o.budget_out = 1;
            return o;
        }
        let a = match policy(&cur) {
            Some(a) => a,
            None => {
                o.invalid = 1;
                o.steps = steps.len();
                return o;
            }
        };
        if !is_legal_c(&cur, &a) {
            o.invalid = 1;
            o.steps = steps.len();
            return o;
        }
        let target = target_actions(&cur);
        if !matches!(a, ActionB::Stop) {
            o.decisions += 1;
            if target.iter().any(|x| *x == a) {
                o.target_hits += 1;
            }
            if matches!(a, ActionB::SwapCommutativeChildren { .. }) {
                o.swaps += 1;
            }
        }
        let price = cost_of(&cur.tree, &a);
        let next = match apply_c(&cur, &a) {
            Ok(n) => n,
            Err(_) => {
                o.invalid = 1;
                o.steps = steps.len();
                return o;
            }
        };
        o.spent += price;
        steps.push(check_c::Step { action: a, successor: next.tree.clone(), left_after: next.left });
        cur = next;
        if a == ActionB::Stop {
            o.steps = steps.len();
            return match check_c::verify_trace(&t.example.state, t.budget, &steps) {
                Ok(v) => {
                    o.success = v == t.example.answer;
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
pub struct MetricsC {
    /// Tasks.
    pub tasks: usize,
    /// Goal reached (verified).
    pub success: usize,
    /// Actions emitted.
    pub actions: usize,
    /// Illegal / missing actions.
    pub invalid: usize,
    /// Budget exhausted.
    pub budget_out: usize,
    /// Checker rejections.
    pub rejected: usize,
    /// Non-progressing actions.
    pub swaps: usize,
    /// Target-set hits.
    pub target_hits: usize,
    /// Decisions.
    pub decisions: usize,
    /// Total steps.
    pub steps_total: usize,
    /// Total price spent.
    pub spent: i64,
}

impl MetricsC {
    /// Success percentage.
    pub fn success_pct(&self) -> f64 {
        if self.tasks == 0 { 0.0 } else { 100.0 * self.success as f64 / self.tasks as f64 }
    }
    /// Target-set action accuracy.
    pub fn target_accuracy(&self) -> f64 {
        if self.decisions == 0 { 0.0 } else { self.target_hits as f64 / self.decisions as f64 }
    }
    /// Mean steps.
    pub fn mean_steps(&self) -> f64 {
        if self.tasks == 0 { 0.0 } else { self.steps_total as f64 / self.tasks as f64 }
    }
}

/// Evaluate a policy on a set of tasks.
pub fn evaluate_c<F: FnMut(&StateC) -> Option<ActionB>>(tasks: &[TaskC], mut policy: F) -> MetricsC {
    let mut m = MetricsC { tasks: tasks.len(), ..MetricsC::default() };
    for t in tasks {
        let o = rollout_c(&mut policy, t);
        m.actions += o.steps;
        m.steps_total += o.steps;
        m.invalid += o.invalid;
        m.budget_out += o.budget_out;
        m.rejected += o.rejected;
        m.swaps += o.swaps;
        m.target_hits += o.target_hits;
        m.decisions += o.decisions;
        m.spent += o.spent;
        if o.success {
            m.success += 1;
        }
    }
    m
}

/// A seeded random legal policy.
pub struct RandomLegalC {
    rng: SplitMix64,
}

impl RandomLegalC {
    /// A random legal policy.
    pub fn new(seed: u64) -> RandomLegalC {
        RandomLegalC { rng: SplitMix64::new(seed) }
    }
    /// A uniformly random legal candidate.
    pub fn next(&mut self, s: &StateC) -> Option<ActionB> {
        let legal = legal_candidates_c(s);
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }
}

/// The reference planner (exact cost).
pub fn reference_policy_c(s: &StateC) -> Option<ActionB> {
    super::expr_c::reference_c(s)
}
/// The greedy heuristic.
pub fn heuristic_policy_c(s: &StateC) -> Option<ActionB> {
    super::expr_c::heuristic_c(s)
}
/// The first-legal-action baseline.
pub fn first_legal_policy_c(s: &StateC) -> Option<ActionB> {
    super::expr_c::first_legal_c(s)
}
/// The constant reduce-preference baseline.
pub fn prefer_reduce_policy_c(s: &StateC) -> Option<ActionB> {
    super::expr_c::prefer_reduce_c(s)
}

/// A bias-only policy: the learned kind biases only, the encoder ignored.
pub fn bias_only_c(m: &ModelC, s: &StateC) -> Option<ActionB> {
    let legal = legal_candidates_c(s);
    if legal.is_empty() {
        return None;
    }
    let mut best: Option<(f64, ActionB)> = None;
    for a in legal.iter() {
        let sc = match *a {
            ActionB::Stop => 0.0,
            ActionB::ReduceNode { .. } => m.b.bias_reduce,
            ActionB::SwapCommutativeChildren { .. } => m.b.bias_swap,
        };
        let better = match best {
            None => true,
            Some((bs, _)) => sc > bs,
        };
        if better {
            best = Some((sc, *a));
        }
    }
    best.map(|(_, a)| a)
}

/// Keep the shared helper visible for callers that only have a tree.
pub fn legal_for_tree(state: &State) -> usize {
    legal_candidates_b(state).len()
}
