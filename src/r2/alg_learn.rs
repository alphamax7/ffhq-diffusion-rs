//! R2-08 — the learned system: one shared compact policy over the typed state/action
//! representation of all four tasks, plus the baselines.
//!
//! ## What the model sees
//!
//! For every candidate operation in the task's typed vocabulary it sees one feature
//! vector — a pure function of `(instance, state, operation)`:
//!
//! * the **task identity** as a one-hot vector (explicit, never inferred),
//! * whether the operation is `stop` and how much of the step budget is used,
//! * for the graph tasks: the role of the candidate node (target, next waypoint, start,
//!   current, already on the path), whether the edge exists, degrees, the unvisited
//!   out-degree, the waypoint phase, the graph size,
//! * for the sequence task: the rule and position, whether the rule matches, the length
//!   change, the resulting length, the number of matching positions, the distance-like
//!   mismatch to the target string, the `via` phase,
//! * for the colouring task: the variable and colour, the domain size, the degree, how
//!   many unassigned neighbours still allow the colour, the fraction assigned.
//!
//! No feature is an answer, a distance computed by the reference, a split name, a
//! generator label or an oracle trace. The encoder's only inputs are the instance, the
//! state and the operation.
//!
//! ## The model
//!
//! A one-hidden-layer tanh MLP `D_IN -> D_H -> 1` scores every candidate; a softmax over
//! the candidate set is the policy. It is **shared across tasks** — the task identity is
//! a feature, not a separate head. Training is imitation of the reference's
//! **set-valued** acceptable-operation target (the loss is the negative log of the total
//! probability mass on the acceptable set, so any acceptable operation is equally good).

use crate::data::sampler::SplitMix64;

use super::alg::{
    apply, csp_neighbours, in_neighbours, initial_state, is_goal, is_legal, size_of, vocabulary,
    Action, Instance, Oracle, Payload, State, Task, INF, MAX_SEQ_LEN,
};

/// Width of the candidate feature vector.
pub const D_IN: usize = 45;
/// Hidden width of the policy network.
pub const D_H: usize = 32;

// ---------------------------------------------------------------------------------
// encoding
// ---------------------------------------------------------------------------------

fn mismatch(a: &[u8], b: &[u8]) -> usize {
    let m = a.len().min(b.len());
    let mut d = a.len().abs_diff(b.len());
    for i in 0..m {
        if a[i] != b[i] {
            d += 1;
        }
    }
    d
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    let m = a.len().min(b.len());
    let mut k = 0;
    while k < m && a[k] == b[k] {
        k += 1;
    }
    k
}

/// The candidate vocabulary of a state together with the feature vector of every
/// candidate.
pub fn encode_state(inst: &Instance, st: &State, step: usize) -> (Vec<Action>, Vec<Vec<f64>>) {
    let vocab = vocabulary(inst, st);
    let frac = step as f64 / inst.budget.max(1) as f64;
    let mut rows = Vec::with_capacity(vocab.len());
    for a in &vocab {
        rows.push(features(inst, st, frac, *a));
    }
    (vocab, rows)
}

/// The feature vector of one candidate operation.
pub fn features(inst: &Instance, st: &State, frac: f64, a: Action) -> Vec<f64> {
    let mut f = vec![0.0f64; D_IN];
    f[inst.task.id()] = 1.0;
    f[4] = if a == Action::Stop { 1.0 } else { 0.0 };
    f[5] = frac;

    match (&inst.payload, st) {
        (Payload::Graph(g), State::Graph(s)) => {
            let cur = *s.path.last().unwrap_or(&g.start);
            let indeg = in_neighbours(g).iter().map(|r| r.len()).collect::<Vec<_>>();
            let outdeg: Vec<usize> = g.adj.iter().map(|r| r.len()).collect();
            let n = g.n as f64;
            let k = g.waypoints.len();
            if let Action::Goto(v) = a {
                let visited: Vec<bool> = {
                    let mut vis = vec![false; g.n];
                    for &x in &s.path {
                        vis[x] = true;
                    }
                    vis
                };
                f[7] = if v == g.target { 1.0 } else { 0.0 };
                f[8] = if s.phase < k && g.waypoints[s.phase] == v {
                    1.0
                } else {
                    0.0
                };
                f[9] = if g.waypoints.contains(&v) { 1.0 } else { 0.0 };
                f[10] = if v == cur { 1.0 } else { 0.0 };
                f[11] = if g.adj[cur].contains(&v) { 1.0 } else { 0.0 };
                f[12] = if visited[v] { 1.0 } else { 0.0 };
                f[13] = outdeg[v] as f64 / n;
                f[14] = indeg[v] as f64 / n;
                f[15] = v as f64 / n;
                f[16] = g.adj[v].iter().filter(|&&u| !visited[u]).count() as f64 / n;
                f[17] = s.phase as f64 / (k + 1) as f64;
                f[18] = cur as f64 / n;
                f[19] = if v == g.start { 1.0 } else { 0.0 };
                f[20] = if outdeg[v] == 0 { 1.0 } else { 0.0 };
                f[21] = if indeg[v] == 0 { 1.0 } else { 0.0 };
                f[22] = (v as f64 - cur as f64).abs() / n;
                f[23] = n / 16.0;
                f[24] = s.path.len() as f64 / inst.budget.max(1) as f64;
            }
        }
        (Payload::Seq(q), State::Seq(s)) => {
            let len = s.s.len();
            let r = q.rules.len();
            if let Action::Rewrite(ri, i) = a {
                f[25] = ri as f64 / r.max(1) as f64;
                f[26] = i as f64 / len.max(1) as f64;
                f[27] = if is_legal(inst, st, a) { 1.0 } else { 0.0 };
                let (l, rhs) = &q.rules[ri];
                f[28] = (rhs.len() as f64 - l.len() as f64) / 2.0;
                f[29] = (len - l.len() + rhs.len()) as f64 / MAX_SEQ_LEN as f64;
                f[30] = if i == 0 { 1.0 } else { 0.0 };
                let matches = super::alg::seq_rewrites_pub(q, &s.s)
                    .iter()
                    .filter(|(rr, _, _)| *rr == ri)
                    .count();
                f[31] = matches as f64 / len.max(1) as f64;
                f[32] = len as f64 / MAX_SEQ_LEN as f64;
                f[33] = mismatch(&s.s, &q.target) as f64 / MAX_SEQ_LEN as f64;
                f[34] = s.phase as f64;
                if let Ok(State::Seq(ns)) = apply(inst, st, a) {
                    f[35] = if ns.s == q.target { 1.0 } else { 0.0 };
                    f[36] = common_prefix(&ns.s, &q.target) as f64 / MAX_SEQ_LEN as f64;
                }
            }
        }
        (Payload::Csp(c), State::Csp(s)) => {
            let nb = csp_neighbours(c);
            let assigned = s.assign.iter().filter(|x| **x >= 0).count();
            if let Action::Assign(x, col) = a {
                f[37] = x as f64 / c.n.max(1) as f64;
                f[38] = s.domains[x].count_ones() as f64 / c.k.max(1) as f64;
                f[39] = col as f64 / c.k.max(1) as f64;
                f[40] = if s.assign[x] < 0 { 1.0 } else { 0.0 };
                f[41] = if (s.domains[x] >> col) & 1 == 1 { 1.0 } else { 0.0 };
                f[42] = nb[x].len() as f64 / c.n.max(1) as f64;
                f[43] = nb[x]
                    .iter()
                    .filter(|&&y| s.assign[y] < 0 && (s.domains[y] >> col) & 1 == 1)
                    .count() as f64
                    / c.n.max(1) as f64;
                f[44] = assigned as f64 / c.n.max(1) as f64;
            }
        }
        _ => {}
    }
    f
}

// ---------------------------------------------------------------------------------
// the policy network
// ---------------------------------------------------------------------------------

/// A one-hidden-layer tanh MLP scoring one candidate operation.
#[derive(Clone, Debug)]
pub struct Mlp {
    /// `D_H x D_IN` first-layer weights.
    pub w1: Vec<f64>,
    /// First-layer bias.
    pub b1: Vec<f64>,
    /// `D_H` read-out weights.
    pub w2: Vec<f64>,
    /// Read-out bias.
    pub b2: f64,
    /// Momentum buffers (optimiser state, not parameters).
    vw1: Vec<f64>,
    vb1: Vec<f64>,
    vw2: Vec<f64>,
    vb2: f64,
}

impl Mlp {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Mlp {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_IN as f64).sqrt();
        let mut u = |n: usize, s: f64, rng: &mut SplitMix64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        let w1 = u(D_H * D_IN, s1, &mut rng);
        let b1 = vec![0.0; D_H];
        let w2 = u(D_H, s1, &mut rng);
        Mlp {
            vw1: vec![0.0; D_H * D_IN],
            vb1: vec![0.0; D_H],
            vw2: vec![0.0; D_H],
            vb2: 0.0,
            w1,
            b1,
            w2,
            b2: 0.0,
        }
    }

    /// Number of trainable parameters.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    /// Hidden activations and the scalar score of one candidate.
    pub fn forward_one(&self, f: &[f64]) -> (Vec<f64>, f64) {
        let mut h = vec![0.0f64; D_H];
        for r in 0..D_H {
            let mut z = self.b1[r];
            let row = r * D_IN;
            for c in 0..D_IN {
                z += self.w1[row + c] * f[c];
            }
            h[r] = z.tanh();
        }
        let mut out = self.b2;
        for r in 0..D_H {
            out += self.w2[r] * h[r];
        }
        (h, out)
    }

    /// The scores of a whole candidate set.
    pub fn scores(&self, feats: &[Vec<f64>]) -> Vec<f64> {
        feats.iter().map(|f| self.forward_one(f).1).collect()
    }

    /// The policy: argmax over the candidate set.
    pub fn argmax(&self, feats: &[Vec<f64>]) -> usize {
        let z = self.scores(feats);
        let mut best = 0usize;
        for i in 1..z.len() {
            if z[i] > z[best] {
                best = i;
            }
        }
        best
    }

    /// The set-valued cross-entropy loss of one sample (no update).
    pub fn loss(&self, s: &Sample) -> f64 {
        let z = self.scores(&s.feats);
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let mass: f64 = s
            .target
            .iter()
            .map(|&j| ex[j] / zsum)
            .sum::<f64>();
        -((mass / s.target.len().max(1) as f64).max(1e-12)).ln()
    }

    /// One momentum-SGD step on one sample; returns the loss.
    ///
    /// `s.target` is the **set** of acceptable candidates. With
    /// `p = softmax(z)` over the whole candidate set and `q = softmax(z)` restricted to
    /// the target set, the loss is `-log(sum_{a in S} p_a / |S|)` and its gradient is
    /// `p_j - [j in S] q_j`.
    pub fn update(&mut self, s: &Sample, lr: f64, momentum: f64) -> f64 {
        let k = s.feats.len();
        let mut hs: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut z = Vec::with_capacity(k);
        for f in &s.feats {
            let (h, o) = self.forward_one(f);
            hs.push(h);
            z.push(o);
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let p: Vec<f64> = ex.iter().map(|v| v / zsum).collect();
        let in_set: Vec<bool> = (0..k).map(|j| s.target.contains(&j)).collect();
        let ssum: f64 = (0..k).filter(|&j| in_set[j]).map(|j| ex[j]).sum();
        if ssum <= 0.0 || s.target.is_empty() {
            return 0.0;
        }
        let mass: f64 = (0..k).filter(|&j| in_set[j]).map(|j| p[j]).sum();
        let loss = -((mass / s.target.len() as f64).max(1e-12)).ln();
        let mut dz = vec![0.0f64; k];
        for j in 0..k {
            dz[j] = p[j] - if in_set[j] { ex[j] / ssum } else { 0.0 };
        }

        let mut gw1 = vec![0.0f64; D_H * D_IN];
        let mut gb1 = vec![0.0f64; D_H];
        let mut gw2 = vec![0.0f64; D_H];
        let mut gb2 = 0.0f64;
        for j in 0..k {
            if dz[j] == 0.0 {
                continue;
            }
            gb2 += dz[j];
            for r in 0..D_H {
                gw2[r] += dz[j] * hs[j][r];
                let dh = dz[j] * self.w2[r] * (1.0 - hs[j][r] * hs[j][r]);
                gb1[r] += dh;
                let row = r * D_IN;
                for c in 0..D_IN {
                    gw1[row + c] += dh * s.feats[j][c];
                }
            }
        }
        for i in 0..self.w1.len() {
            self.vw1[i] = momentum * self.vw1[i] + gw1[i];
            self.w1[i] -= lr * self.vw1[i];
        }
        for r in 0..D_H {
            self.vb1[r] = momentum * self.vb1[r] + gb1[r];
            self.b1[r] -= lr * self.vb1[r];
            self.vw2[r] = momentum * self.vw2[r] + gw2[r];
            self.w2[r] -= lr * self.vw2[r];
        }
        self.vb2 = momentum * self.vb2 + gb2;
        self.b2 -= lr * self.vb2;
        loss
    }
}

/// One training sample: the candidate features of a state and the acceptable indices.
#[derive(Clone, Debug)]
pub struct Sample {
    /// One feature vector per candidate operation.
    pub feats: Vec<Vec<f64>>,
    /// Indices of the acceptable operations.
    pub target: Vec<usize>,
}

// ---------------------------------------------------------------------------------
// training data
// ---------------------------------------------------------------------------------

fn sample_at(orc: &Oracle, st: &State, step: usize) -> Option<Sample> {
    let inst = &orc.inst;
    let acc = orc.acceptable(st);
    if acc.is_empty() {
        return None;
    }
    let (vocab, feats) = encode_state(inst, st, step);
    let mut target = Vec::new();
    for a in &acc {
        if let Some(i) = vocab.iter().position(|x| x == a) {
            target.push(i);
        }
    }
    if target.is_empty() {
        return None;
    }
    Some(Sample { feats, target })
}

/// Follow the reference from `st`, collecting a sample at every state.
fn collect_from(orc: &Oracle, mut st: State, mut step: usize, out: &mut Vec<Sample>) {
    for _ in 0..orc.inst.budget + 2 {
        let sm = match sample_at(orc, &st, step) {
            Some(s) => s,
            None => return,
        };
        let acc = orc.acceptable(&st);
        let is_stop = acc.iter().any(|a| *a == Action::Stop);
        out.push(sm);
        if is_stop {
            return;
        }
        // deterministic reference step: the acceptable action with the closest successor
        let mut best = acc[0];
        let mut bd = u32::MAX;
        for &a in &acc {
            if let Ok(ns) = apply(&orc.inst, &st, a) {
                let d = orc.dist(&ns);
                if d < bd {
                    bd = d;
                    best = a;
                }
            }
        }
        match apply(&orc.inst, &st, best) {
            Ok(ns) => {
                st = ns;
                step += 1;
            }
            Err(_) => return,
        }
    }
}

/// Build the imitation data: the reference rollout of every training instance, plus
/// `prefixes` rollouts that start with one random solvable operation (a small
/// off-path augmentation so the policy sees states it can actually reach).
pub fn collect_samples(insts: &[Instance], seed: u64, prefixes: usize) -> Vec<Sample> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::new();
    for inst in insts {
        let orc = Oracle::build(inst);
        let st0 = initial_state(inst);
        collect_from(&orc, st0.clone(), 0, &mut out);
        for _ in 0..prefixes {
            let vocab = vocabulary(inst, &st0);
            let legal: Vec<Action> = vocab
                .iter()
                .copied()
                .filter(|a| *a != Action::Stop && is_legal(inst, &st0, *a))
                .collect();
            if legal.is_empty() {
                break;
            }
            let a = legal[rng.below(legal.len())];
            let ns = match apply(inst, &st0, a) {
                Ok(ns) => ns,
                Err(_) => continue,
            };
            if orc.dist(&ns) == INF {
                continue;
            }
            collect_from(&orc, ns, 1, &mut out);
        }
    }
    out
}

/// Train the shared policy by imitation.
pub fn train(samples: &[Sample], epochs: usize, lr: f64, seed: u64) -> (Mlp, Vec<f64>) {
    let mut m = Mlp::init(seed);
    let mut rng = SplitMix64::new(seed ^ 0x51_7cc1_b727_220a);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut history = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &i in &order {
            total += m.update(&samples[i], lr, 0.9);
        }
        history.push(total / samples.len().max(1) as f64);
    }
    (m, history)
}

// ---------------------------------------------------------------------------------
// rollouts
// ---------------------------------------------------------------------------------

/// The outcome of one rollout.
#[derive(Clone, Copy, Debug, Default)]
pub struct Rollout {
    /// Operations attempted, including the illegal one when there is one.
    pub steps: usize,
    /// Legal operations.
    pub valid: usize,
    /// Illegal operations (0 or 1).
    pub invalid: usize,
    /// Whether the rollout ended with `stop`.
    pub stopped: bool,
    /// Whether the state at the end of the rollout satisfies the goal.
    pub final_correct: bool,
    /// Every operation legal, the rollout stopped, and it stopped in a goal state.
    pub success: bool,
}

/// Run one rollout under the policy `choose`.
pub fn rollout(
    inst: &Instance,
    choose: &mut dyn FnMut(&Instance, &State, usize) -> Action,
) -> Rollout {
    let mut st = initial_state(inst);
    let mut r = Rollout::default();
    for step in 0..inst.budget {
        let a = choose(inst, &st, step);
        r.steps += 1;
        if !is_legal(inst, &st, a) {
            r.invalid += 1;
            break;
        }
        r.valid += 1;
        if a == Action::Stop {
            r.stopped = true;
            break;
        }
        st = match apply(inst, &st, a) {
            Ok(ns) => ns,
            Err(_) => break,
        };
    }
    r.final_correct = is_goal(inst, &st);
    r.success = r.stopped && r.final_correct && r.invalid == 0;
    r
}

/// The learned policy: argmax over the candidate vocabulary.
pub fn learned_action(m: &Mlp, inst: &Instance, st: &State, step: usize) -> Action {
    let (vocab, feats) = encode_state(inst, st, step);
    vocab[m.argmax(&feats)]
}

/// Uniform over the legal operations (including `stop`).
pub fn random_legal_action(inst: &Instance, st: &State, rng: &mut SplitMix64) -> Action {
    let vocab = vocabulary(inst, st);
    let legal: Vec<Action> = vocab
        .iter()
        .copied()
        .filter(|a| is_legal(inst, st, *a))
        .collect();
    legal[rng.below(legal.len())]
}

/// Uniform over the whole typed vocabulary, legal or not — a baseline for the operation
/// validity measurement.
pub fn random_vocab_action(inst: &Instance, st: &State, rng: &mut SplitMix64) -> Action {
    let vocab = vocabulary(inst, st);
    vocab[rng.below(vocab.len())]
}

/// The task-specific greedy heuristic.
///
/// * graph — if the goal holds, stop; otherwise go to an unvisited neighbour with the
///   smallest out-degree (ties by node index), else the smallest-index legal neighbour;
/// * sequence — apply the legal rewrite whose result shares the longest prefix with the
///   target (ties by rule then position);
/// * colouring — the naive greedy: the smallest-index unassigned variable, the smallest
///   colour in its domain, with no lookahead (so it can empty a neighbour's domain).
pub fn greedy_action(inst: &Instance, st: &State) -> Action {
    if is_goal(inst, st) {
        return Action::Stop;
    }
    match (&inst.payload, st) {
        (Payload::Graph(g), State::Graph(s)) => {
            let cur = match s.path.last() {
                Some(&c) => c,
                None => return Action::Stop,
            };
            let mut visited = vec![false; g.n];
            for &x in &s.path {
                visited[x] = true;
            }
            let mut cands: Vec<usize> = g.adj[cur].clone();
            if cands.is_empty() {
                return Action::Stop;
            }
            let unvis: Vec<usize> = cands.iter().copied().filter(|v| !visited[*v]).collect();
            let pool = if unvis.is_empty() { cands.clone() } else { unvis };
            cands.sort_unstable();
            let best = *pool
                .iter()
                .min_by_key(|v| (g.adj[**v].len(), **v))
                .unwrap_or(&cands[0]);
            Action::Goto(best)
        }
        (Payload::Seq(q), State::Seq(s)) => {
            let mut best: Option<(isize, isize, usize, usize)> = None;
            for (r, i, ns) in super::alg::seq_rewrites_pub(q, &s.s) {
                let cp = common_prefix(&ns, &q.target) as isize;
                let dl = -((ns.len() as isize) - (q.target.len() as isize)).abs();
                let better = match best {
                    None => true,
                    Some((bc, bd, br, bi)) => {
                        (cp, dl) > (bc, bd) || ((cp, dl) == (bc, bd) && (r, i) < (br, bi))
                    }
                };
                if better {
                    best = Some((cp, dl, r, i));
                }
            }
            match best {
                Some((_, _, r, i)) => Action::Rewrite(r, i),
                None => Action::Stop,
            }
        }
        (Payload::Csp(c), State::Csp(s)) => {
            // the naive greedy: the smallest-index unassigned variable, the smallest
            // colour still in its domain, with **no lookahead** — it does not check
            // whether the assignment empties a neighbour's domain
            for x in 0..c.n {
                if s.assign[x] >= 0 {
                    continue;
                }
                for col in 0..c.k {
                    if (s.domains[x] >> col) & 1 == 1 {
                        return Action::Assign(x, col);
                    }
                }
            }
            Action::Stop
        }
        _ => Action::Stop,
    }
}

// ---------------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------------

/// Aggregate measurements over a list of rollouts.
#[derive(Clone, Copy, Debug, Default)]
pub struct Score {
    /// Number of instances.
    pub n: usize,
    /// Instances where the complete rollout succeeded.
    pub success: usize,
    /// Instances whose final state satisfies the goal.
    pub final_correct: usize,
    /// Operations attempted.
    pub steps: usize,
    /// Legal operations.
    pub valid: usize,
}

impl Score {
    /// Complete-rollout success rate.
    pub fn success_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.success as f64 / self.n as f64
        }
    }
    /// Final-state correctness rate.
    pub fn final_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.final_correct as f64 / self.n as f64
        }
    }
    /// Operation validity: legal operations over attempted operations.
    pub fn validity(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.valid as f64 / self.steps as f64
        }
    }
    /// Mean operations per rollout.
    pub fn mean_steps(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.steps as f64 / self.n as f64
        }
    }
    /// Fold one rollout in.
    pub fn add(&mut self, r: &Rollout) {
        self.n += 1;
        self.success += r.success as usize;
        self.final_correct += r.final_correct as usize;
        self.steps += r.steps;
        self.valid += r.valid;
    }
}

/// Wilson score interval for a binomial proportion.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let p = k as f64 / n as f64;
    let z = 1.96;
    let z2 = z * z;
    let denom = 1.0 + z2 / n as f64;
    let centre = (p + z2 / (2.0 * n as f64)) / denom;
    let half = z * ((p * (1.0 - p) / n as f64 + z2 / (4.0 * n as f64 * n as f64)).sqrt()) / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// The input-size key used by the scaling curves.
pub fn size_key(inst: &Instance) -> usize {
    size_of(inst)
}

/// The task of an instance (small helper for the driver).
pub fn task_of(inst: &Instance) -> Task {
    inst.task
}
