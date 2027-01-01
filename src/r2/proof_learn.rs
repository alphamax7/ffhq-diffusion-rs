//! R2-04 — the learned proof-step policy: a small MLP over structural features of
//! (goal sequent, candidate rule), trained with a set-valued objective on the set of
//! optimal rules.
//!
//! No feature names an atom, a context position or a candidate position, so the policy is
//! invariant to the atom renaming, the premise order and the candidate order. It never
//! sees the oracle's distance, a proof template or a split label.

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::proof::{
    apply_rule, dist, legal, optimal_rules, rollout, subgoal_count, PropF, Rule, Rollout, Seq,
};
use super::proof_gen::InstanceP;

/// Number of input features.
pub const F: usize = 39;
/// Hidden width.
pub const H: usize = 24;

fn top_kind(f: &PropF) -> usize {
    match f {
        PropF::Atom(_) => 0,
        PropF::Bot => 1,
        PropF::Not(_) => 2,
        PropF::And(_, _) => 3,
        PropF::Or(_, _) => 4,
        PropF::Implies(_, _) => 5,
    }
}

fn shares_atom(a: &PropF, b: &PropF) -> bool {
    let mut sa = std::collections::BTreeSet::new();
    let mut sb = std::collections::BTreeSet::new();
    a.atoms(&mut sa);
    b.atoms(&mut sb);
    sa.iter().any(|x| sb.contains(x))
}

/// The feature vector of a candidate rule for a goal sequent. All features are structural
/// and invariant to the atom names, the premise order and the candidate order.
pub fn features(seq: &Seq, r: &Rule, n_legal: usize) -> [f64; F] {
    let mut f = [0.0; F];
    f[r.kind()] = 1.0;
    f[14 + top_kind(&seq.goal)] = 1.0;
    f[20] = seq.goal.size() as f64 / 6.0;
    f[21] = seq.goal.depth() as f64 / 4.0;
    f[22] = seq.ctx.len() as f64 / 6.0;
    f[23] = seq.atoms() as f64 / 4.0;
    let subs = subgoal_count(seq, r);
    f[24] = subs as f64 / 2.0;
    f[25] = if subs == 0 { 1.0 } else { 0.0 };
    f[26] = if seq.ctx.contains(&seq.goal) { 1.0 } else { 0.0 };
    let matched: Option<&PropF> = match r {
        Rule::AndEL(x) | Rule::AndER(x) | Rule::ImpliesE(x) | Rule::OrE(x) | Rule::NotE(x)
        | Rule::Dne(x) | Rule::Lem(x) => Some(x),
        _ => None,
    };
    if let Some(m) = matched {
        f[27] = m.size() as f64 / 6.0;
        f[28] = m.depth() as f64 / 4.0;
        f[29] = if top_kind(m) == top_kind(&seq.goal) { 1.0 } else { 0.0 };
        f[30] = if *m == seq.goal.negate() { 1.0 } else { 0.0 };
        f[31] = if m.subformulas().iter().any(|x| *x == seq.goal) { 1.0 } else { 0.0 };
        if matches!(r, Rule::Lem(_)) {
            f[34] = m.size() as f64 / 6.0;
            f[35] = if *m == seq.goal { 1.0 } else { 0.0 };
        }
    }
    f[32] = if seq
        .ctx
        .iter()
        .any(|c| top_kind(c) == top_kind(&seq.goal))
    {
        1.0
    } else {
        0.0
    };
    let shared = seq
        .ctx
        .iter()
        .filter(|c| shares_atom(c, &seq.goal))
        .count() as f64;
    f[33] = shared / 4.0;
    // one-step lookahead: does the rule lead to a subgoal that is already an assumption?
    // (a purely structural property of the rule and the sequent, available to any
    // heuristic without search)
    if let Ok(subs) = apply_rule(seq, r) {
        if let Some(s0) = subs.first() {
            f[36] = if s0.ctx.contains(&s0.goal) { 1.0 } else { 0.0 };
        }
        if let Some(s1) = subs.get(1) {
            f[37] = if s1.ctx.contains(&s1.goal) { 1.0 } else { 0.0 };
        }
        let close = subs.iter().filter(|x| x.ctx.contains(&x.goal)).count() as f64;
        f[38] = close / 2.0;
    }
    let _ = n_legal;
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

/// The legal candidates of a goal sequent.
pub fn candidates(seq: &Seq) -> Vec<Rule> {
    legal(seq)
}

/// The model's rule: the highest-scoring legal candidate (ties keep the first).
pub fn best_rule(m: &Model, seq: &Seq) -> Option<Rule> {
    let cands = candidates(seq);
    if cands.is_empty() {
        return None;
    }
    let n = cands.len();
    let mut best: Option<(f64, Rule)> = None;
    for r in cands.iter() {
        let (sc, _) = m.score(&features(seq, r, n));
        let better = match best {
            None => true,
            Some((bs, _)) => sc > bs,
        };
        if better {
            best = Some((sc, r.clone()));
        }
    }
    best.map(|(_, r)| r)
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

/// Set-valued loss of one sequent (target = the optimal rule set) and its gradient.
pub fn step_loss(
    m: &Model,
    seq: &Seq,
    target: &[Rule],
) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, f64) {
    let cands = candidates(seq);
    let n = cands.len();
    let feats: Vec<[f64; F]> = cands.iter().map(|r| features(seq, r, n)).collect();
    let mut scores = Vec::new();
    let mut hs = Vec::new();
    for f in feats.iter() {
        let (sc, h) = m.score(f);
        scores.push(sc);
        hs.push(h);
    }
    let p = softmax(&scores);
    let mut mass = 0.0;
    for (j, r) in cands.iter().enumerate() {
        if target.iter().any(|t| t == r) {
            mass += p[j];
        }
    }
    let loss = -mass.max(1e-12).ln();
    let mut dscore = vec![0.0; n];
    for j in 0..n {
        let in_t = target.iter().any(|t| t == &cands[j]);
        dscore[j] = p[j] - if in_t { p[j] / mass.max(1e-12) } else { 0.0 };
    }
    let mut gw1 = vec![0.0; H * F];
    let mut gb1 = vec![0.0; H];
    let mut gw2 = vec![0.0; H];
    let mut gb2 = 0.0;
    for j in 0..n {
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
    /// Training sequents.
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

/// The training sequents of an instance: the root and every sequent along one shortest
/// proof, each with the set of optimal rules.
pub fn states_of(inst: &InstanceP, out: &mut Vec<(Seq, Vec<Rule>)>) {
    let cost = match inst.dist {
        Some(c) => c,
        None => return,
    };
    let mut frontier: Vec<(Seq, usize)> = vec![(inst.seq.clone(), cost)];
    while let Some((cur, rem)) = frontier.first().cloned() {
        frontier.remove(0);
        if rem == 0 {
            continue;
        }
        let opt = optimal_rules(&cur, rem);
        if opt.is_empty() {
            break;
        }
        out.push((cur.clone(), opt.clone()));
        let r = opt[0].clone();
        let subs = match apply_rule(&cur, &r) {
            Ok(v) => v,
            Err(_) => break,
        };
        let mut next: Vec<(Seq, usize)> = Vec::new();
        for s in subs.into_iter() {
            match dist(&s) {
                Some(c) => next.push((s, c)),
                None => break,
            }
        }
        for s in next.into_iter().rev() {
            frontier.insert(0, s);
        }
    }
}

fn mean_loss(m: &Model, samples: &[(Seq, Vec<Rule>)]) -> f64 {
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

/// Train on the optimal-rule sets.
pub fn train(
    instances: &[InstanceP],
    epochs: usize,
    lr: f64,
    seed: u64,
) -> Result<(Model, TrainStats)> {
    let mut samples: Vec<(Seq, Vec<Rule>)> = Vec::new();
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
    let mut rng = SplitMix64::new(seed ^ 0x0D04_D04D);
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

/// Metrics of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Instances.
    pub instances: usize,
    /// Instances whose proof was completed within the step bound.
    pub completed: usize,
    /// Completed traces accepted by the independent checker.
    pub checker_accepted: usize,
    /// Total steps taken.
    pub steps_total: usize,
    /// Steps accepted by the checker over completed traces.
    pub steps_checked: usize,
    /// Steps rejected by the checker (invalid steps).
    pub invalid_steps: usize,
    /// Steps summed over completed proofs.
    pub completed_steps: usize,
    /// Sum of the shortest proof lengths of the instances that have one.
    pub optimal_total: usize,
    /// Sum of the shortest proof lengths of the *completed* instances.
    pub optimal_completed: usize,
    /// Instances that have a shortest proof.
    pub provable: usize,
    /// Rollouts that ran out of legal rules.
    pub stuck: usize,
    /// Rollouts that hit the step bound.
    pub bound_out: usize,
    /// Completed proofs whose length equals the shortest length.
    pub shortest: usize,
    /// Instances of the invalid split that were correctly not completed.
    pub correctly_not_proved: usize,
    /// Instances whose goal is not entailed.
    pub invalid_instances: usize,
}

impl Metrics {
    /// Completion percentage.
    pub fn completed_pct(&self) -> f64 {
        if self.instances == 0 {
            0.0
        } else {
            100.0 * self.completed as f64 / self.instances as f64
        }
    }
    /// Checker-accepted percentage over the completed traces.
    pub fn checker_pct(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            100.0 * self.checker_accepted as f64 / self.completed as f64
        }
    }
    /// Invalid-step rate over the checked steps.
    pub fn invalid_step_pct(&self) -> f64 {
        if self.steps_checked == 0 {
            0.0
        } else {
            100.0 * self.invalid_steps as f64 / self.steps_checked as f64
        }
    }
    /// Mean proof length of the completed proofs.
    pub fn mean_proof_len(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            self.completed_steps as f64 / self.completed as f64
        }
    }
    /// Mean shortest proof length over the provable instances.
    pub fn mean_optimal(&self) -> f64 {
        if self.provable == 0 {
            0.0
        } else {
            self.optimal_total as f64 / self.provable as f64
        }
    }
    /// Mean gap to the shortest proof over the completed proofs (0 = shortest).
    pub fn mean_gap(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            (self.completed_steps as f64 - self.optimal_completed as f64) / self.completed as f64
        }
    }
    /// Percentage of completed proofs that are shortest.
    pub fn shortest_pct(&self) -> f64 {
        if self.completed == 0 {
            0.0
        } else {
            100.0 * self.shortest as f64 / self.completed as f64
        }
    }
}

/// Evaluate a policy on a list of instances, with the independent checker on every
/// completed trace.
pub fn evaluate<F2: FnMut(&Seq) -> Option<Rule>>(
    instances: &[InstanceP],
    mut policy: F2,
    bound: usize,
) -> Metrics {
    let mut m = Metrics {
        instances: instances.len(),
        ..Metrics::default()
    };
    for inst in instances {
        if let Some(d) = inst.dist {
            m.provable += 1;
            m.optimal_total += d;
        } else {
            m.invalid_instances += 1;
        }
        let r: Rollout = rollout(&mut policy, &inst.seq, bound);
        m.steps_total += r.steps;
        m.stuck += r.stuck;
        m.bound_out += r.bound_out;
        if r.completed {
            m.completed += 1;
            m.completed_steps += r.steps;
            if let Some(d) = inst.dist {
                m.optimal_completed += d;
                if r.steps == d {
                    m.shortest += 1;
                }
            }
            // independent check of the trace
            let premises: Vec<String> = inst.premises.iter().map(|f| f.to_text()).collect();
            let goal = inst.goal.to_text();
            let trace: Vec<(String, String)> = r
                .trace
                .iter()
                .map(|x| (x.name().to_string(), x.arg_text()))
                .collect();
            let v = super::proof_check::check(&premises, &goal, &trace);
            m.steps_checked += r.steps;
            if v.accepted {
                m.checker_accepted += 1;
            } else {
                m.invalid_steps += r.steps - v.accepted_steps;
                if m.invalid_steps == 0 {
                    m.invalid_steps = 1;
                }
            }
        } else if inst.status == super::proof::Status::Invalid {
            m.correctly_not_proved += 1;
        }
    }
    m
}

// ------------------------------------------------------------- baselines ----

/// A seeded random legal rule.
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
    /// A uniformly random legal rule.
    pub fn next(&mut self, seq: &Seq) -> Option<Rule> {
        let c = candidates(seq);
        if c.is_empty() {
            return None;
        }
        Some(c[self.rng.below(c.len())].clone())
    }
}

/// The fixed rule-kind preference order.
pub const PREFERENCE: [usize; 14] = [0, 2, 3, 4, 10, 12, 1, 5, 6, 7, 8, 9, 11, 13];

/// A fixed rule-kind preference: pick the legal rule of the most preferred kind.
pub fn fixed_preference(seq: &Seq) -> Option<Rule> {
    let c = candidates(seq);
    for k in PREFERENCE.iter() {
        if let Some(r) = c.iter().find(|r| r.kind() == *k) {
            return Some(r.clone());
        }
    }
    None
}

/// A local goal-matching heuristic (no search): score each legal rule by what it does to
/// the immediate goal — closing is best, a single small subgoal is next, a rule whose
/// matched formula is already in the context and shares structure with the goal is
/// preferred, and a rule that only multiplies goals is penalised.
pub fn goal_matching(seq: &Seq) -> Option<Rule> {
    let c = candidates(seq);
    if c.is_empty() {
        return None;
    }
    let mut best: Option<(f64, Rule)> = None;
    for r in c.iter() {
        let subs = match apply_rule(seq, r) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let mut score = 0.0;
        if subs.is_empty() {
            score += 10.0;
        }
        score -= 2.0 * (subs.len() as f64 - 1.0);
        for s in subs.iter() {
            score -= 0.2 * s.goal.size() as f64;
            score -= 0.5 * s.ctx.len() as f64;
        }
        let matched: Option<&PropF> = match r {
            Rule::AndEL(x) | Rule::AndER(x) | Rule::ImpliesE(x) | Rule::OrE(x) | Rule::NotE(x)
            | Rule::Dne(x) | Rule::Lem(x) => Some(x),
            _ => None,
        };
        if let Some(m) = matched {
            if shares_atom(m, &seq.goal) {
                score += 0.5;
            }
            score -= 0.1 * m.size() as f64;
        }
        if seq.ctx.contains(&seq.goal) && *r == Rule::Ax {
            score += 5.0;
        }
        let better = match best {
            None => true,
            Some((bs, _)) => score > bs,
        };
        if better {
            best = Some((score, r.clone()));
        }
    }
    best.map(|(_, r)| r)
}

/// The bounded proof-search reference: at each sequent, the oracle's own optimal rule
/// (shortest proof), with no learning. Reported as the reference, not a learned baseline.
pub fn oracle_policy(seq: &Seq) -> Option<Rule> {
    let d = dist(seq)?;
    optimal_rules(seq, d).into_iter().next()
}
