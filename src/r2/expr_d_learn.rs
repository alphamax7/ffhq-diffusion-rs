//! R2-03 — the learned derivation policy: a small MLP over structural features of
//! (equation state, candidate transformation), trained on the set of optimal first
//! transformations produced by the BFS oracle.
//!
//! The features never mention the variable id, a node id, the oracle distance, the
//! optimal plan or the target value: they are counts and flags of the state and of the
//! candidate action only, so the policy is invariant to renaming the variable and to the
//! order of the candidates. The policy never sees an oracle label at inference.

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::expr_d::{
    affine, apply, candidates, check_d, expandable, is_solved, optimal_actions, oracle, proxy,
    terms, ActD, ExprD, StateD,
};
use super::expr_d_gen::InstanceD;

/// Number of input features.
pub const F: usize = 30;
/// Hidden width.
pub const H: usize = 24;

fn lhs_var_coef(s: &StateD) -> Option<crate::reasoning::rational::Rational> {
    match affine(&s.lhs) {
        Ok((m, _)) => m.iter().find(|(v, _)| *v == s.var).map(|(_, c)| *c),
        Err(_) => None,
    }
}

fn vterms(ts: &[(i8, ExprD)], var: u32) -> usize {
    ts.iter().filter(|(_, x)| x.contains_var(var)).count()
}

/// The feature vector of a candidate transformation.
pub fn features(s: &StateD, a: &ActD) -> [f64; F] {
    let mut f = [0.0; F];
    f[a.kind()] = 1.0;
    let next = match apply(s, a) {
        Ok(n) => n,
        Err(_) => s.clone(),
    };
    f[10] = match a.side() {
        0 => 0.0,
        1 => 1.0,
        _ => 0.5,
    };
    f[11] = if is_solved(&next) { 1.0 } else { 0.0 };
    f[12] = (next.size() as f64 - s.size() as f64) / 10.0;
    f[13] = if s.rhs.contains_var(s.var) { 1.0 } else { 0.0 };
    f[14] = if next.rhs.contains_var(s.var) { 1.0 } else { 0.0 };
    let tl = terms(&s.lhs);
    let tr = terms(&s.rhs);
    let ntl = terms(&next.lhs);
    let ntr = terms(&next.rhs);
    f[15] = tl.len() as f64 / 8.0;
    f[16] = tr.len() as f64 / 8.0;
    f[17] = ntl.len() as f64 / 8.0;
    f[18] = ntr.len() as f64 / 8.0;
    f[19] = vterms(&tl, s.var) as f64 / 4.0;
    f[20] = vterms(&ntl, s.var) as f64 / 4.0;
    f[21] = tl.iter()
        .filter(|(_, x)| matches!(x, ExprD::Const(_)))
        .count() as f64
        / 4.0;
    f[22] = match &s.lhs {
        ExprD::Var(v) if *v == s.var => 1.0,
        _ => 0.0,
    };
    f[23] = match &next.lhs {
        ExprD::Var(v) if *v == s.var => 1.0,
        _ => 0.0,
    };
    f[24] = match lhs_var_coef(&next) {
        Some(c) => {
            if c == crate::reasoning::rational::Rational::from_int(1) {
                1.0
            } else {
                0.0
            }
        }
        None => 0.0,
    };
    f[25] = (proxy(&next) - proxy(s)) / 10.0;
    f[26] = a.path().len() as f64 / 5.0;
    let node = match a.side() {
        0 => super::expr_d::node_at(&s.lhs, a.path()),
        1 => super::expr_d::node_at(&s.rhs, a.path()),
        _ => None,
    };
    f[27] = match node {
        Some(n) => {
            if n.contains_var(s.var) {
                1.0
            } else {
                0.0
            }
        }
        None => 0.0,
    };
    f[28] = (expandable(&s.lhs) + expandable(&s.rhs)) as f64 / 4.0;
    f[29] = (expandable(&next.lhs) + expandable(&next.rhs)) as f64 / 4.0;
    f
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
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale)
                .collect()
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
pub fn legal(s: &StateD) -> Vec<ActD> {
    candidates(s)
}

/// The model's action: the highest-scoring legal candidate (ties keep the first).
pub fn best_action(m: &Model, s: &StateD) -> Option<ActD> {
    let legal = candidates(s);
    if legal.is_empty() {
        return None;
    }
    let mut best: Option<(f64, ActD)> = None;
    for a in legal.iter() {
        let (sc, _) = m.score(&features(s, a));
        let better = match best {
            None => true,
            Some((bs, _)) => sc > bs,
        };
        if better {
            best = Some((sc, a.clone()));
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
pub fn step_loss(
    m: &Model,
    s: &StateD,
    target: &[ActD],
) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let legal = candidates(s);
    let feats: Vec<[f64; F]> = legal.iter().map(|a| features(s, a)).collect();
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

/// Collect the training states of an instance: the initial state and every state along one
/// shortest derivation, each with its set of optimal next actions.
pub fn states_of(inst: &InstanceD, out: &mut Vec<(StateD, Vec<ActD>)>) {
    let o = match oracle(&inst.state) {
        Some(x) => x,
        None => return,
    };
    let mut cur = inst.state.clone();
    loop {
        if is_solved(&cur) {
            break;
        }
        let acts = optimal_actions(&o, &cur);
        if acts.is_empty() {
            break;
        }
        out.push((cur.clone(), acts.clone()));
        cur = match apply(&cur, &acts[0]) {
            Ok(n) => n,
            Err(_) => break,
        };
    }
}

fn mean_loss(m: &Model, samples: &[(StateD, Vec<ActD>)]) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (s, t) in samples {
        let (l, _, _, _, _) = step_loss(m, s, t);
        sum += l;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        sum / n as f64
    }
}

/// Train on the optimal next-action sets.
pub fn train(
    instances: &[InstanceD],
    epochs: usize,
    lr: f64,
    seed: u64,
) -> Result<(Model, TrainStats)> {
    let mut samples: Vec<(StateD, Vec<ActD>)> = Vec::new();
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
    let mut rng = SplitMix64::new(seed ^ 0x0D03_D03D);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut sum = 0.0;
        let mut n = 0usize;
        for &k in order.iter() {
            let (s, t) = &samples[k];
            let (loss, gw1, gb1, gw2, gb2) = step_loss(&model, s, t);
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
    /// The solved form was reached within the bound.
    pub success: bool,
    /// Steps taken.
    pub steps: usize,
    /// 1 when the policy returned no action (a dead end).
    pub stuck: usize,
    /// 1 when the bound was exceeded.
    pub bound_out: usize,
    /// 1 when the first action was in the optimal set.
    pub first_optimal: usize,
    /// 1 when an action was rejected by the executor (should never happen).
    pub illegal: usize,
}

/// Roll a policy out from an instance without any search. Returns the outcome and the
/// list of visited states (the initial state and one state per step).
pub fn rollout_trace<F: FnMut(&StateD) -> Option<ActD>>(
    policy: &mut F,
    inst: &InstanceD,
    bound: usize,
) -> (Outcome, Vec<StateD>) {
    let mut cur = inst.state.clone();
    let mut o = Outcome::default();
    let mut trace = vec![cur.clone()];
    for step in 0..bound {
        if is_solved(&cur) {
            o.success = true;
            o.steps = step;
            return (o, trace);
        }
        let a = match policy(&cur) {
            Some(a) => a,
            None => {
                o.stuck = 1;
                o.steps = step;
                return (o, trace);
            }
        };
        if step == 0 && inst.optimal_first.iter().any(|x| *x == a) {
            o.first_optimal = 1;
        }
        match apply(&cur, &a) {
            Ok(n) => {
                cur = n;
                trace.push(cur.clone());
            }
            Err(_) => {
                o.illegal = 1;
                o.stuck = 1;
                o.steps = step;
                return (o, trace);
            }
        }
    }
    if is_solved(&cur) {
        o.success = true;
        o.steps = bound;
    } else {
        o.bound_out = 1;
        o.steps = bound;
    }
    (o, trace)
}

/// Roll a policy out and discard the trace.
pub fn rollout<F: FnMut(&StateD) -> Option<ActD>>(
    policy: &mut F,
    inst: &InstanceD,
    bound: usize,
) -> Outcome {
    rollout_trace(policy, inst, bound).0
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
    /// Successful rollouts whose whole derivation the independent checker accepted.
    pub verified: usize,
    /// Successful rollouts the independent checker rejected (should be 0).
    pub check_failed: usize,
    /// Actions the executor rejected (should be 0).
    pub illegal: usize,
}

impl Metrics {
    /// Success percentage.
    pub fn success_pct(&self) -> f64 {
        if self.instances == 0 {
            0.0
        } else {
            100.0 * self.success as f64 / self.instances as f64
        }
    }
    /// First-action accuracy percentage.
    pub fn first_pct(&self) -> f64 {
        if self.instances == 0 {
            0.0
        } else {
            100.0 * self.first_optimal as f64 / self.instances as f64
        }
    }
    /// Mean steps of a successful rollout.
    pub fn mean_success_steps(&self) -> f64 {
        if self.success == 0 {
            0.0
        } else {
            self.success_steps as f64 / self.success as f64
        }
    }
}

/// Evaluate a policy on a set of instances, checking every successful derivation with the
/// independent checker.
pub fn evaluate<F: FnMut(&StateD) -> Option<ActD>>(
    instances: &[InstanceD],
    mut policy: F,
    bound: usize,
) -> Metrics {
    let mut m = Metrics {
        instances: instances.len(),
        ..Metrics::default()
    };
    for inst in instances {
        let (o, trace) = rollout_trace(&mut policy, inst, bound);
        m.steps_total += o.steps;
        m.stuck += o.stuck;
        m.bound_out += o.bound_out;
        m.illegal += o.illegal;
        m.first_optimal += o.first_optimal;
        if o.success {
            m.success += 1;
            m.success_steps += o.steps;
            let steps: Vec<StateD> = trace.iter().skip(1).cloned().collect();
            match check_d::check_derivation(&inst.state, &steps) {
                Ok(_) => m.verified += 1,
                Err(_) => m.check_failed += 1,
            }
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
        RandomLegal {
            rng: SplitMix64::new(seed),
        }
    }
    /// A uniformly random legal action.
    pub fn next(&mut self, s: &StateD) -> Option<ActD> {
        let legal = candidates(s);
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())].clone())
    }
}

/// A fixed transformation preference: fold constants, simplify, fold a chain, collect
/// like terms, expand, move a term, scale, factor, commute, swap sides.
pub fn kind_preference(s: &StateD) -> Option<ActD> {
    let cands = candidates(s);
    let order = [0usize, 1, 5, 6, 2, 7, 8, 3, 4, 9];
    for k in order {
        if let Some(a) = cands.iter().find(|a| a.kind() == k) {
            return Some(a.clone());
        }
    }
    None
}

/// A greedy, non-search heuristic: pick the candidate that minimises the structural
/// "distance from solved" proxy of the successor (ties: the first candidate).
pub fn greedy(s: &StateD) -> Option<ActD> {
    let mut best: Option<(f64, ActD)> = None;
    for a in candidates(s) {
        if let Ok(n) = apply(s, &a) {
            let v = proxy(&n);
            let better = match best {
                None => true,
                Some((bv, _)) => v < bv,
            };
            if better {
                best = Some((v, a));
            }
        }
    }
    best.map(|(_, a)| a)
}
