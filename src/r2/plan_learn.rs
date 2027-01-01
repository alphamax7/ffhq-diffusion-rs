//! R2-02 — the learned planning policy: a small MLP over permutation-invariant features
//! of (state, goal, candidate action), trained on the BFS optimal first-action sets.
//!
//! No block index is a feature: every feature is a property of the action and of its
//! relation to the goal, so the policy is invariant to renaming the blocks and to the
//! candidate order. The policy never sees BFS distances or plan labels.

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::plan::{apply, candidates, Act, Goal, State, TABLE};
use super::plan_gen::Instance;

/// Number of input features.
pub const F: usize = 18;
/// Hidden width.
pub const H: usize = 16;

/// The feature vector of a candidate action (all features are permutation-invariant).
pub fn features(s: &State, g: &Goal, a: &Act) -> [f64; F] {
    let mut f = [0.0; F];
    f[a.kind() as usize] = 1.0;
    let n = s.n as f64;
    let total = g.pairs.len().max(1) as f64;
    let sat_before = g.satisfied(s);
    let next = apply(s, a);
    let sat_after = match &next {
        Some(nx) => g.satisfied(nx),
        None => sat_before,
    };
    f[4] = sat_after as f64 - sat_before as f64;
    f[5] = sat_before as f64 / total;
    let misplaced = (0..s.n).filter(|i| !goal_ok(s, g, *i)).count() as f64;
    f[6] = misplaced / n;
    f[15] = total / n;
    f[13] = if s.holding.is_some() { 1.0 } else { 0.0 };
    let moved = moved_block(a);
    if let Some(x) = moved {
        let goal_sup = goal_support(g, x);
        f[7] = if goal_sup == Some(s.on[x as usize]) { 1.0 } else { 0.0 };
        let after = next.as_ref().map(|nx| nx.on[x as usize]);
        f[8] = if goal_sup.is_some() && after == goal_sup { 1.0 } else { 0.0 };
        f[11] = if goal_sup.is_some() && goal_sup != Some(s.on[x as usize]) { 1.0 } else { 0.0 };
        f[12] = if s.on[x as usize] == TABLE { 1.0 } else { 0.0 };
        f[14] = if g.pairs.iter().any(|(z, y)| *y == x as i64 && *z != x) { 1.0 } else { 0.0 };
    }
    match *a {
        Act::Stack(x, y) => {
            f[9] = if goal_support(g, x) == Some(y as i64) { 1.0 } else { 0.0 };
            f[10] = if needs_move(s, g, y) { 1.0 } else { 0.0 };
            f[16] = 1.0;
            f[17] = if needs_move(s, g, y) { 1.0 } else { 0.0 };
        }
        Act::PutDown(x) => {
            f[9] = if goal_support(g, x) == Some(TABLE) { 1.0 } else { 0.0 };
            f[10] = 0.0;
        }
        Act::Unstack(_x, y) => {
            f[10] = if needs_move(s, g, y) { 1.0 } else { 0.0 };
            f[16] = 1.0;
            f[17] = if needs_move(s, g, y) { 1.0 } else { 0.0 };
        }
        Act::PickUp(_) => {}
    }
    f
}

fn moved_block(a: &Act) -> Option<u32> {
    match *a {
        Act::PickUp(x) | Act::PutDown(x) | Act::Stack(x, _) | Act::Unstack(x, _) => Some(x),
    }
}

fn goal_support(g: &Goal, x: u32) -> Option<i64> {
    g.pairs.iter().find(|(b, _)| *b == x).map(|(_, y)| *y)
}

fn goal_ok(s: &State, g: &Goal, x: u32) -> bool {
    match goal_support(g, x) {
        Some(y) => s.on[x as usize] == y,
        None => true,
    }
}

fn needs_move(s: &State, g: &Goal, x: u32) -> bool {
    match goal_support(g, x) {
        Some(y) => s.on[x as usize] != y,
        None => false,
    }
}

/// The small MLP: `F -> H (tanh) -> 1`.
#[derive(Clone, Debug)]
pub struct Model {
    /// First layer `H x F`.
    pub w1: Vec<f64>,
    /// First-layer bias `H`.
    pub b1: Vec<f64>,
    /// Second layer `H`.
    pub w2: Vec<f64>,
    /// Output bias.
    pub b2: f64,
}

impl Model {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Model {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, scale: f64| -> Vec<f64> {
            (0..n).map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale).collect()
        };
        Model {
            w1: fill(H * F, 0.3),
            b1: vec![0.0; H],
            w2: fill(H, 0.3),
            b2: 0.0,
        }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }
    /// Model bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }
    /// The score of one feature vector, with its hidden activation.
    pub fn score(&self, f: &[f64; F]) -> (f64, Vec<f64>) {
        let mut h = vec![0.0; H];
        for r in 0..H {
            let mut z = self.b1[r];
            for c in 0..F {
                z += self.w1[r * F + c] * f[c];
            }
            h[r] = z.tanh();
        }
        let mut s = self.b2;
        for r in 0..H {
            s += self.w2[r] * h[r];
        }
        (s, h)
    }
}

/// The legal candidates of a state.
pub fn legal(s: &State) -> Vec<Act> {
    candidates(s).into_iter().filter(|a| super::plan::is_legal(s, a)).collect()
}

/// The model's action: the highest-scoring legal candidate (ties keep the first).
pub fn best_action(m: &Model, s: &State, g: &Goal) -> Option<Act> {
    let legal = legal(s);
    if legal.is_empty() {
        return None;
    }
    let mut best: Option<(f64, Act)> = None;
    for a in legal.iter() {
        let (sc, _) = m.score(&features(s, g, a));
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

/// Set-valued loss of one state (target = the optimal first-action set) and its gradient.
pub fn step_loss(m: &Model, s: &State, g: &Goal, target: &[Act]) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let legal = legal(s);
    let feats: Vec<[f64; F]> = legal.iter().map(|a| features(s, g, a)).collect();
    let mut scores = Vec::new();
    let mut hs = Vec::new();
    for f in feats.iter() {
        let (sc, h) = m.score(f);
        scores.push(sc);
        hs.push(h);
    }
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
    let mut gw1 = vec![0.0; H * F];
    let mut gb1 = vec![0.0; H];
    let mut gw2 = vec![0.0; H];
    let mut gb2 = 0.0;
    for j in 0..legal.len() {
        let ds = dscore[j];
        if ds == 0.0 {
            continue;
        }
        gb2 += ds;
        for r in 0..H {
            gw2[r] += ds * hs[j][r];
            let dz = ds * m.w2[r] * (1.0 - hs[j][r] * hs[j][r]);
            gb1[r] += dz;
            for c in 0..F {
                gw1[r * F + c] += dz * feats[j][c];
            }
        }
    }
    (loss, gw1, gb1, gw2, gb2)
}

/// One SGD step on the model.
pub fn sgd(m: &mut Model, gw1: &[f64], gb1: &[f64], gw2: &[f64], gb2: f64, lr: f64) {
    for i in 0..m.w1.len() {
        m.w1[i] -= lr * gw1[i];
    }
    for i in 0..m.b1.len() {
        m.b1[i] -= lr * gb1[i];
    }
    for i in 0..m.w2.len() {
        m.w2[i] -= lr * gw2[i];
    }
    m.b2 -= lr * gb2;
}

/// Training statistics.
#[derive(Clone, Debug, Default)]
pub struct TrainStats {
    /// Instances used.
    pub instances: usize,
    /// Training states.
    pub states: usize,
    /// Epochs.
    pub epochs: usize,
    /// Mean loss before training.
    pub initial_loss: f64,
    /// Mean loss after the last epoch.
    pub final_loss: f64,
    /// Parameters.
    pub parameters: usize,
}

/// Collect the training states of an instance: the initial state and every state along a
/// shortest plan, each with its BFS optimal first-action set.
pub fn states_of(inst: &Instance, out: &mut Vec<(State, Goal, Vec<Act>)>) {
    let mut cur = inst.state.clone();
    let plan = match super::plan::bfs_plan(&inst.state, &inst.goal, 12) {
        Some(p) => p,
        None => return,
    };
    for a in plan.iter() {
        if let Some((_, first)) = super::plan::bfs(&cur, &inst.goal, 12) {
            out.push((cur.clone(), inst.goal.clone(), first));
        }
        match apply(&cur, a) {
            Some(n) => cur = n,
            None => break,
        }
    }
}

fn mean_loss(m: &Model, samples: &[(State, Goal, Vec<Act>)]) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (s, g, t) in samples {
        let (l, _, _, _, _) = step_loss(m, s, g, t);
        sum += l;
        n += 1;
    }
    if n == 0 { 0.0 } else { sum / n as f64 }
}

/// Train on the optimal first-action sets.
pub fn train(instances: &[Instance], epochs: usize, lr: f64, seed: u64) -> Result<(Model, TrainStats)> {
    let mut samples: Vec<(State, Goal, Vec<Act>)> = Vec::new();
    for i in instances {
        states_of(i, &mut samples);
    }
    let mut model = Model::init(seed);
    let mut stats = TrainStats {
        instances: instances.len(),
        states: samples.len(),
        epochs,
        parameters: model.parameters(),
        ..TrainStats::default()
    };
    stats.initial_loss = mean_loss(&model, &samples);
    stats.final_loss = stats.initial_loss;
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0D02_D02D);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut sum = 0.0;
        let mut n = 0usize;
        for &k in order.iter() {
            let (s, g, t) = &samples[k];
            let (loss, gw1, gb1, gw2, gb2) = step_loss(&model, s, g, t);
            sgd(&mut model, &gw1, &gb1, &gw2, gb2, lr);
            sum += loss;
            n += 1;
        }
        stats.final_loss = if n == 0 { 0.0 } else { sum as f64 / n as f64 };
    }
    Ok((model, stats))
}

/// A rollout outcome.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// The goal was reached within the bound.
    pub success: bool,
    /// Steps taken.
    pub steps: usize,
    /// 1 when the policy returned no action (a dead end).
    pub stuck: usize,
    /// 1 when the bound was exceeded.
    pub bound_out: usize,
    /// 1 when the first action was in the optimal set.
    pub first_optimal: usize,
}

/// Roll a policy out from an instance without any search.
pub fn rollout<F: FnMut(&State, &Goal) -> Option<Act>>(policy: &mut F, inst: &Instance, bound: usize) -> Outcome {
    let mut cur = inst.state.clone();
    let mut o = Outcome::default();
    for step in 0..bound {
        if inst.goal.holds(&cur) {
            o.success = true;
            o.steps = step;
            return o;
        }
        let a = match policy(&cur, &inst.goal) {
            Some(a) => a,
            None => {
                o.stuck = 1;
                o.steps = step;
                return o;
            }
        };
        if step == 0 && inst.optimal_first.iter().any(|x| *x == a) {
            o.first_optimal = 1;
        }
        match apply(&cur, &a) {
            Some(n) => cur = n,
            None => {
                o.stuck = 1;
                o.steps = step;
                return o;
            }
        }
    }
    if inst.goal.holds(&cur) {
        o.success = true;
        o.steps = bound;
        return o;
    }
    o.bound_out = 1;
    o.steps = bound;
    o
}

/// Metrics of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Instances.
    pub instances: usize,
    /// Complete-rollout successes.
    pub success: usize,
    /// First action in the optimal set.
    pub first_optimal: usize,
    /// Steps summed over all rollouts.
    pub steps_total: usize,
    /// Steps summed over successful rollouts.
    pub success_steps: usize,
    /// Dead ends.
    pub stuck: usize,
    /// Bound exhausted.
    pub bound_out: usize,
}

impl Metrics {
    /// Success percentage.
    pub fn success_pct(&self) -> f64 {
        if self.instances == 0 { 0.0 } else { 100.0 * self.success as f64 / self.instances as f64 }
    }
    /// First-action accuracy percentage.
    pub fn first_pct(&self) -> f64 {
        if self.instances == 0 { 0.0 } else { 100.0 * self.first_optimal as f64 / self.instances as f64 }
    }
    /// Mean steps of a successful rollout.
    pub fn mean_success_steps(&self) -> f64 {
        if self.success == 0 { 0.0 } else { self.success_steps as f64 / self.success as f64 }
    }
}

/// Evaluate a policy on a set of instances.
pub fn evaluate<F: FnMut(&State, &Goal) -> Option<Act>>(instances: &[Instance], mut policy: F, bound: usize) -> Metrics {
    let mut m = Metrics { instances: instances.len(), ..Metrics::default() };
    for inst in instances {
        let o = rollout(&mut policy, inst, bound);
        m.steps_total += o.steps;
        m.stuck += o.stuck;
        m.bound_out += o.bound_out;
        m.first_optimal += o.first_optimal;
        if o.success {
            m.success += 1;
            m.success_steps += o.steps;
        }
    }
    m
}

/// A seeded random legal policy.
pub struct RandomLegal {
    rng: SplitMix64,
}

impl RandomLegal {
    /// A random legal policy.
    pub fn new(seed: u64) -> RandomLegal {
        RandomLegal { rng: SplitMix64::new(seed) }
    }
    /// A uniformly random legal action.
    pub fn next(&mut self, s: &State, _g: &Goal) -> Option<Act> {
        let legal = legal(s);
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }
}

/// A fixed action-kind preference: PickUp, then Unstack, then Stack, then PutDown (first
/// in candidate order within a kind).
pub fn kind_preference(s: &State, _g: &Goal) -> Option<Act> {
    let legal = legal(s);
    let order = [0u8, 3, 2, 1];
    for k in order {
        if let Some(a) = legal.iter().find(|a| a.kind() == k) {
            return Some(*a);
        }
    }
    None
}

/// A greedy goal-distance heuristic: pick the action that maximises the number of
/// satisfied goal pairs after it (ties: first candidate). No search.
pub fn greedy(s: &State, g: &Goal) -> Option<Act> {
    let legal = legal(s);
    let mut best: Option<(usize, Act)> = None;
    for a in legal.iter() {
        let after = match apply(s, a) {
            Some(n) => g.satisfied(&n),
            None => continue,
        };
        let better = match best {
            None => true,
            Some((bs, _)) => after > bs,
        };
        if better {
            best = Some((after, *a));
        }
    }
    best.map(|(_, a)| a)
}
