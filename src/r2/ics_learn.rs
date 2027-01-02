//! R2-10 — the integrated model and the baselines of the composition suite.
//!
//! ## The model
//!
//! One hidden-layer tanh MLP over the common candidate encoding of [`super::ics`]
//! (`D_IN = 70 -> D_H = 48 -> 1`, one shared read-out for every stage kind). The softmax
//! over the whole candidate set of all ready stages is the policy, so the same scorer
//! both *selects* which sub-problem to advance and *chooses* the operation inside it.
//! The parameter count is reported by [`Net::parameters`].
//!
//! ## The training target
//!
//! The set-valued oracle target: at a state of the reference trajectory, the acceptable
//! candidates are exactly the domain-acceptable operations of the **lowest-index ready
//! stage**. This is the R2-09 set-valued cross-entropy objective applied to the composite
//! candidate set. Only `train`-split tasks are used to build samples.
//!
//! ## The systems
//!
//! | system | what it is |
//! | --- | --- |
//! | `exact` | the exact reference solver (ceiling) |
//! | `heuristic` | a hand-written per-kind rule (the simple non-neural baseline) |
//! | `random` | a uniform choice over the candidate set of the first ready stage |
//! | `r209_hybrid` | the R2-09 shared network for `algo`/`proof`/`algebra` stages, the heuristic elsewhere |
//! | `ics_net` | the integrated model above, trained by imitation |

use crate::data::sampler::SplitMix64;

use super::alg::{self, Action};
use super::cf_learn;
use super::expr_d;
use super::ics::{self, Cand, IcsKey, IcsTask, Kind, Op, World, D_H, D_IN};
use super::ics_check;
use super::plan;
use super::wm::{self, Ev};
use super::transfer;

/// Width of the hidden layer.
pub const HIDDEN: usize = D_H;

/// One training sample: the candidate set of a state and the acceptable indices.
#[derive(Clone, Debug)]
pub struct Sample {
    /// One feature vector per candidate.
    pub feats: Vec<Vec<f64>>,
    /// Acceptable candidate indices.
    pub target: Vec<usize>,
}

/// A one-hidden-layer tanh MLP with a single shared read-out.
#[derive(Clone, Debug)]
pub struct Net {
    /// `HIDDEN x D_IN` first-layer weights.
    pub w1: Vec<f64>,
    /// Hidden bias.
    pub b1: Vec<f64>,
    /// `HIDDEN` read-out weights.
    pub w2: Vec<f64>,
    /// Read-out bias.
    pub b2: f64,
    vw1: Vec<f64>,
    vb1: Vec<f64>,
    vw2: Vec<f64>,
    vb2: f64,
}

impl Net {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Net {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_IN as f64).sqrt();
        let s2 = 1.0 / (HIDDEN as f64).sqrt();
        let mut u = |n: usize, s: f64, rng: &mut SplitMix64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        let w1 = u(HIDDEN * D_IN, s1, &mut rng);
        let w2 = u(HIDDEN, s2, &mut rng);
        Net {
            vw1: vec![0.0; HIDDEN * D_IN],
            vb1: vec![0.0; HIDDEN],
            vw2: vec![0.0; HIDDEN],
            vb2: 0.0,
            w1,
            b1: vec![0.0; HIDDEN],
            w2,
            b2: 0.0,
        }
    }

    /// Number of trainable parameters.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    /// Hidden activations and the score of one candidate.
    pub fn forward(&self, f: &[f64]) -> (Vec<f64>, f64) {
        let mut h = vec![0.0f64; HIDDEN];
        let out = self.forward_into(f, &mut h);
        (h, out)
    }

    /// The score of one candidate, writing the hidden activations into `h`. Same
    /// arithmetic and order of operations as [`Net::forward`].
    fn forward_into(&self, f: &[f64], h: &mut [f64]) -> f64 {
        for r in 0..HIDDEN {
            let mut z = self.b1[r];
            let row = r * D_IN;
            for c in 0..D_IN {
                z += self.w1[row + c] * f[c];
            }
            h[r] = z.tanh();
        }
        let mut out = self.b2;
        for r in 0..HIDDEN {
            out += self.w2[r] * h[r];
        }
        out
    }

    /// The score of one candidate without allocating the hidden vector.
    pub fn forward_score(&self, f: &[f64]) -> f64 {
        let mut h = [0.0f64; HIDDEN];
        self.forward_into(f, &mut h)
    }

    /// The scores of a candidate set.
    pub fn scores(&self, feats: &[Vec<f64>]) -> Vec<f64> {
        let mut h = [0.0f64; HIDDEN];
        feats.iter().map(|f| self.forward_into(f, &mut h)).collect()
    }

    /// The policy: argmax over the candidate set (ties keep the first).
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

    /// The set-valued cross-entropy loss of one sample.
    pub fn loss(&self, s: &Sample) -> f64 {
        let z = self.scores(&s.feats);
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let mass: f64 = s.target.iter().map(|&j| ex[j] / zsum).sum();
        -((mass / s.target.len().max(1) as f64).max(1e-12)).ln()
    }

    /// One momentum-SGD step on one sample; returns the loss.
    pub fn update(&mut self, s: &Sample, lr: f64, momentum: f64) -> f64 {
        let mut scr = Scratch::new();
        self.update_with(s, lr, momentum, &mut scr)
    }

    /// The same update as [`Net::update`], reusing the caller's scratch buffers. Same
    /// arithmetic, same order of operations.
    pub fn update_with(&mut self, s: &Sample, lr: f64, momentum: f64, scr: &mut Scratch) -> f64 {
        let k = s.feats.len();
        if k == 0 || s.target.is_empty() {
            return 0.0;
        }
        scr.hs.clear();
        scr.hs.resize(k * HIDDEN, 0.0);
        scr.z.clear();
        scr.z.resize(k, 0.0);
        for (j, f) in s.feats.iter().enumerate() {
            let h = &mut scr.hs[j * HIDDEN..(j + 1) * HIDDEN];
            let mut o = 0.0;
            for r in 0..HIDDEN {
                let mut z = self.b1[r];
                let row = r * D_IN;
                for c in 0..D_IN {
                    z += self.w1[row + c] * f[c];
                }
                h[r] = z.tanh();
            }
            let mut out = self.b2;
            for r in 0..HIDDEN {
                out += self.w2[r] * h[r];
            }
            o += out;
            scr.z[j] = o;
        }
        let mx = scr.z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        scr.ex.clear();
        scr.ex.extend(scr.z.iter().map(|v| (v - mx).exp()));
        let zsum: f64 = scr.ex.iter().sum();
        scr.p.clear();
        scr.p.extend(scr.ex.iter().map(|v| v / zsum));
        scr.in_set.clear();
        scr.in_set.extend((0..k).map(|j| s.target.contains(&j)));
        let ssum: f64 = (0..k).filter(|&j| scr.in_set[j]).map(|j| scr.ex[j]).sum();
        if ssum <= 0.0 {
            return 0.0;
        }
        let mass: f64 = (0..k).filter(|&j| scr.in_set[j]).map(|j| scr.p[j]).sum();
        let loss = -((mass / s.target.len() as f64).max(1e-12)).ln();
        scr.dz.clear();
        scr.dz.resize(k, 0.0);
        for j in 0..k {
            scr.dz[j] = scr.p[j] - if scr.in_set[j] { scr.ex[j] / ssum } else { 0.0 };
        }
        scr.gw1.clear();
        scr.gw1.resize(HIDDEN * D_IN, 0.0);
        scr.gb1.clear();
        scr.gb1.resize(HIDDEN, 0.0);
        scr.gw2.clear();
        scr.gw2.resize(HIDDEN, 0.0);
        let mut gb2 = 0.0f64;
        for j in 0..k {
            if scr.dz[j] == 0.0 {
                continue;
            }
            gb2 += scr.dz[j];
            for r in 0..HIDDEN {
                let hj = scr.hs[j * HIDDEN + r];
                scr.gw2[r] += scr.dz[j] * hj;
                let dh = scr.dz[j] * self.w2[r] * (1.0 - hj * hj);
                scr.gb1[r] += dh;
                let row = r * D_IN;
                for c in 0..D_IN {
                    scr.gw1[row + c] += dh * s.feats[j][c];
                }
            }
        }
        for i in 0..self.w1.len() {
            self.vw1[i] = momentum * self.vw1[i] + scr.gw1[i];
            self.w1[i] -= lr * self.vw1[i];
        }
        for r in 0..HIDDEN {
            self.vb1[r] = momentum * self.vb1[r] + scr.gb1[r];
            self.b1[r] -= lr * self.vb1[r];
            self.vw2[r] = momentum * self.vw2[r] + scr.gw2[r];
            self.w2[r] -= lr * self.vw2[r];
        }
        self.vb2 = momentum * self.vb2 + gb2;
        self.b2 -= lr * self.vb2;
        loss
    }
}

/// Reusable buffers for [`Net::update_with`].
pub struct Scratch {
    hs: Vec<f64>,
    z: Vec<f64>,
    ex: Vec<f64>,
    p: Vec<f64>,
    dz: Vec<f64>,
    in_set: Vec<bool>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw2: Vec<f64>,
}

impl Scratch {
    /// Empty scratch buffers.
    pub fn new() -> Scratch {
        Scratch {
            hs: Vec::new(),
            z: Vec::new(),
            ex: Vec::new(),
            p: Vec::new(),
            dz: Vec::new(),
            in_set: Vec::new(),
            gw1: Vec::new(),
            gb1: Vec::new(),
            gw2: Vec::new(),
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch::new()
    }
}

/// Train a network on samples; returns the mean loss per epoch.
pub fn train(net: &mut Net, samples: &[Sample], epochs: usize, lr: f64, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0x51_7cc1_b727_220a);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut hist = Vec::with_capacity(epochs);
    let mut scr = Scratch::new();
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &i in &order {
            total += net.update_with(&samples[i], lr, 0.9, &mut scr);
        }
        hist.push(total / samples.len().max(1) as f64);
    }
    hist
}

// ---------------------------------------------------------------------------------
// rollouts and metrics
// ---------------------------------------------------------------------------------

/// A rollout: the submitted `(stage, operation)` sequence and the final world.
pub fn rollout<F: FnMut(&IcsTask, &World, &[Cand], usize) -> usize>(
    task: &IcsTask,
    mut policy: F,
) -> (Vec<(usize, Op)>, World) {
    let mut w = ics::init(task);
    let mut sub: Vec<(usize, Op)> = Vec::new();
    for step in 0..task.budget {
        if ics::finished(task, &w) {
            break;
        }
        let cands = ics::candidates(task, &w, step, task.budget);
        if cands.is_empty() {
            break;
        }
        let pick = policy(task, &w, &cands, step);
        let pick = pick.min(cands.len() - 1);
        let c = &cands[pick];
        match ics::apply(task, &w, c.stage, &c.op) {
            Ok(nw) => {
                w = nw;
                sub.push((c.stage, c.op.clone()));
            }
            Err(_) => break,
        }
    }
    (sub, w)
}

/// Aggregate metrics over a set of tasks.
#[derive(Clone, Copy, Debug, Default)]
pub struct Metrics {
    /// Tasks evaluated.
    pub n: usize,
    /// Complete-task success: the independent checker accepted the whole submission.
    pub success: usize,
    /// Tasks whose every stage was finished.
    pub finished: usize,
    /// Tasks whose final answer equalled the reference's.
    pub answer_ok: usize,
    /// Stages accepted by their own checker.
    pub stages_ok: usize,
    /// Stages in total.
    pub stages_total: usize,
    /// Operations submitted.
    pub steps: usize,
    /// Operations that were legal.
    pub legal_steps: usize,
}

impl Metrics {
    /// Complete-task success rate.
    pub fn success_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.success as f64 / self.n as f64
        }
    }
    /// Fraction of submitted operations that were legal.
    pub fn validity(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.legal_steps as f64 / self.steps as f64
        }
    }
    /// Fraction of stages accepted by their own checker.
    pub fn stage_rate(&self) -> f64 {
        if self.stages_total == 0 {
            0.0
        } else {
            self.stages_ok as f64 / self.stages_total as f64
        }
    }
}

/// Evaluate one policy on a suite.
pub fn evaluate<F: FnMut(&IcsTask, &World, &[Cand], usize) -> usize>(
    suite: &[(IcsTask, IcsKey)],
    mut policy: F,
) -> Metrics {
    let mut m = Metrics::default();
    for (task, key) in suite.iter() {
        m.n += 1;
        m.stages_total += task.stages.len();
        let (sub, _) = rollout(task, &mut policy);
        let v = ics_check::check(task, key, &sub);
        m.steps += v.steps;
        m.legal_steps += v.legal_steps;
        m.stages_ok += v.stages_ok;
        if v.stages_ok == v.stages_total {
            m.finished += 1;
        }
        if v.answer_ok {
            m.answer_ok += 1;
        }
        if v.accepted {
            m.success += 1;
        }
    }
    m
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

// ---------------------------------------------------------------------------------
// imitation samples
// ---------------------------------------------------------------------------------

fn sample_at(task: &IcsTask, w: &World, step: usize) -> Option<Sample> {
    let cands = ics::candidates(task, w, step, task.budget);
    if cands.is_empty() {
        return None;
    }
    let i = ics::first_ready(task, w)?;
    let acc = ics::acceptable_ops(task, w, i);
    if acc.is_empty() {
        return None;
    }
    let target: Vec<usize> = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.stage == i && acc.contains(&c.op))
        .map(|(j, _)| j)
        .collect();
    if target.is_empty() {
        return None;
    }
    Some(Sample {
        feats: cands.into_iter().map(|c| c.feat).collect(),
        target,
    })
}

/// Imitation samples from one training task: the reference trajectory plus `prefixes`
/// random-prefix trajectories.
pub fn samples_from(task: &IcsTask, rng: &mut SplitMix64, prefixes: usize, out: &mut Vec<Sample>) {
    // the reference trajectory
    let mut w = ics::init(task);
    for step in 0..task.budget {
        if ics::finished(task, &w) {
            break;
        }
        if let Some(s) = sample_at(task, &w, step) {
            out.push(s);
        }
        let i = match ics::first_ready(task, &w) {
            Some(i) => i,
            None => break,
        };
        let op = match ics::reference_op(task, &w, i) {
            Some(o) => o,
            None => break,
        };
        match ics::apply(task, &w, i, &op) {
            Ok(nw) => w = nw,
            Err(_) => break,
        }
    }
    // random prefixes, then the reference
    for _ in 0..prefixes {
        let mut w = ics::init(task);
        let skip = rng.below(2);
        for step in 0..task.budget {
            if ics::finished(task, &w) {
                break;
            }
            if step >= skip {
                if let Some(s) = sample_at(task, &w, step) {
                    out.push(s);
                }
            }
            let i = match ics::first_ready(task, &w) {
                Some(i) => i,
                None => break,
            };
            let op = if step < skip {
                let cands = ics::candidates(task, &w, step, task.budget);
                let same: Vec<&Cand> = cands.iter().filter(|c| c.stage == i && c.info.legal).collect();
                if same.is_empty() {
                    break;
                }
                same[rng.below(same.len())].op.clone()
            } else {
                match ics::reference_op(task, &w, i) {
                    Some(o) => o,
                    None => break,
                }
            };
            match ics::apply(task, &w, i, &op) {
                Ok(nw) => w = nw,
                Err(_) => break,
            }
        }
    }
}

/// Build the training samples of a suite.
pub fn samples_of(suite: &[(IcsTask, IcsKey)], prefixes: usize, seed: u64) -> Vec<Sample> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::new();
    for (t, _) in suite.iter() {
        samples_from(t, &mut rng, prefixes, &mut out);
    }
    out
}

// ---------------------------------------------------------------------------------
// the systems
// ---------------------------------------------------------------------------------

/// The exact reference system: the domain reference on the lowest-index ready stage.
pub fn exact_policy(task: &IcsTask, w: &World, cands: &[Cand], _step: usize) -> usize {
    let i = match ics::first_ready(task, w) {
        Some(i) => i,
        None => return 0,
    };
    if let Some(op) = ics::reference_op(task, w, i) {
        if let Some(j) = cands.iter().position(|c| c.stage == i && c.op == op) {
            return j;
        }
    }
    cands
        .iter()
        .position(|c| c.stage == i)
        .unwrap_or(0)
}

/// The hand-written per-kind heuristic (the simple non-neural baseline).
pub fn heuristic_policy(task: &IcsTask, w: &World, cands: &[Cand], _step: usize) -> usize {
    let i = match ics::first_ready(task, w) {
        Some(i) => i,
        None => return 0,
    };
    let idx: Vec<usize> = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.stage == i)
        .map(|(j, _)| j)
        .collect();
    if idx.is_empty() {
        return 0;
    }
    let inst = task.active(&w.answers, i);
    let want: Option<Op> = match (task.stages[i].kind, inst) {
        (Kind::Wm, Some(ics::Inst::Wm(wi))) => Some(Op::Wm(wm_last_observation(wi))),
        (Kind::Causal, Some(ics::Inst::Causal(c))) => {
            Some(Op::Causal(cf_learn::local_heuristic(&c.scm, &c.query).0))
        }
        (Kind::Repair, Some(ics::Inst::Repair(r))) => Some(Op::Repair(r.trace.len())),
        _ => None,
    };
    if let Some(op) = want {
        if let Some(j) = idx.iter().copied().find(|&j| cands[j].op == op) {
            return j;
        }
    }
    // greedy: prefer a candidate that closes the stage, then a legal non-no-op
    if let Some(j) = idx
        .iter()
        .copied()
        .find(|&j| cands[j].info.legal && cands[j].info.closes)
    {
        return j;
    }
    if let Some(j) = idx
        .iter()
        .copied()
        .find(|&j| cands[j].info.legal && !cands[j].info.no_op && !cands[j].info.stop)
    {
        return j;
    }
    if let Some(j) = idx.iter().copied().find(|&j| cands[j].info.legal) {
        return j;
    }
    idx[0]
}

/// The R2-05 "last observation" rule for a working-memory query: the most recent write
/// that touches the queried attribute or relation decides the answer.
pub fn wm_last_observation(wi: &ics::WmInst) -> usize {
    let qev = wi.query_event();
    let q = &wi.events[qev];
    match q {
        Ev::QueryAttr { ent, attr } => {
            for e in wi.events[..qev].iter().rev() {
                match e {
                    Ev::SetAttr {
                        ent: e2,
                        attr: a2,
                        val,
                        ..
                    } if e2 == ent && a2 == attr => return *val,
                    Ev::DelAttr {
                        ent: e2,
                        attr: a2,
                        ..
                    } if e2 == ent && a2 == attr => return wm::ANS_NONE,
                    _ => {}
                }
            }
            wm::ANS_NONE
        }
        Ev::QueryRel { rel, a, b } => {
            for e in wi.events[..qev].iter().rev() {
                match e {
                    Ev::AddRel {
                        rel: r2,
                        a: a2,
                        b: b2,
                        ..
                    } if r2 == rel && a2 == a && b2 == b => return wm::ANS_YES,
                    Ev::DelRel {
                        rel: r2,
                        a: a2,
                        b: b2,
                        ..
                    } if r2 == rel && a2 == a && b2 == b => return wm::ANS_NO,
                    _ => {}
                }
            }
            wm::ANS_NO
        }
        _ => wm::ANS_NONE,
    }
}

/// A uniform random choice over the candidates of the first ready stage.
pub fn random_policy(task: &IcsTask, w: &World, cands: &[Cand], step: usize) -> usize {
    let i = match ics::first_ready(task, w) {
        Some(i) => i,
        None => return 0,
    };
    let idx: Vec<usize> = cands
        .iter()
        .enumerate()
        .filter(|(_, c)| c.stage == i)
        .map(|(j, _)| j)
        .collect();
    if idx.is_empty() {
        return 0;
    }
    let mut rng = SplitMix64::new(
        0x9E37_79B9_7F4A_7C15u64
            ^ (step as u64).wrapping_mul(0x1000_0000_1b3)
            ^ (i as u64),
    );
    idx[rng.below(idx.len())]
}

/// The integrated model's policy.
pub fn net_policy(net: &Net) -> impl FnMut(&IcsTask, &World, &[Cand], usize) -> usize + '_ {
    move |_task, _w, cands, _step| {
        if cands.is_empty() {
            0
        } else {
            let feats: Vec<Vec<f64>> = cands.iter().map(|c| c.feat.clone()).collect();
            net.argmax(&feats)
        }
    }
}

/// The R2-09 shared network applied to the three domains it covers, the heuristic
/// elsewhere (the "R2-09 model family" system of this milestone).
pub fn r209_policy(
    net: &transfer::Net,
    task: &IcsTask,
    w: &World,
    cands: &[Cand],
    step: usize,
) -> usize {
    let i = match ics::first_ready(task, w) {
        Some(i) => i,
        None => return 0,
    };
    let inst = match task.active(&w.answers, i) {
        Some(x) => x,
        None => return heuristic_policy(task, w, cands, step),
    };
    let st = match &w.states[i] {
        Some(s) => s,
        None => return heuristic_policy(task, w, cands, step),
    };
    let picked: Option<Op> = match (inst, st) {
        (ics::Inst::Algo(a), ics::StageState::Algo(s)) => {
            let (vocab, rows) = transfer::encode_algo(a, s, step);
            if vocab.is_empty() {
                None
            } else {
                Some(Op::Algo(vocab[net.argmax(transfer::Domain::Algo, &rows)]))
            }
        }
        (ics::Inst::Proof(seq), ics::StageState::Proof { frontier, .. }) => {
            let cur = frontier.first().unwrap_or(seq);
            let (rules, rows) = transfer::encode_proof(cur, step, transfer::PROOF_BOUND);
            if rules.is_empty() {
                None
            } else {
                Some(Op::ProofRule(
                    rules[net.argmax(transfer::Domain::Proof, &rows)].clone(),
                ))
            }
        }
        (_, ics::StageState::Algebra(s)) => {
            let (acts, rows) = transfer::encode_algebra(s, step);
            if acts.is_empty() {
                None
            } else {
                Some(Op::Algebra(
                    acts[net.argmax(transfer::Domain::Algebra, &rows)].clone(),
                ))
            }
        }
        _ => None,
    };
    match picked {
        Some(op) => cands
            .iter()
            .position(|c| c.stage == i && c.op == op)
            .unwrap_or_else(|| heuristic_policy(task, w, cands, step)),
        None => heuristic_policy(task, w, cands, step),
    }
}

/// Train the R2-09 shared network on the R2-09 training recipe (see the report for the
/// one substitution: the algebra manifest is replaced by its own per-instance sampler).
pub fn train_r209(pool: &super::ics_gen::Pool, epochs: usize, lr: f64, seed: u64) -> transfer::Net {
    let algo_train: Vec<super::alg::Instance> = pool
        .alg
        .iter()
        .filter(|i| i.split == "train")
        .cloned()
        .collect();
    let proof_train: Vec<super::proof_gen::InstanceP> = pool
        .proof
        .iter()
        .filter(|i| i.split == "train")
        .cloned()
        .collect();
    let mut rng = SplitMix64::new(0x5239_0000 ^ seed);
    let mut alg_insts: Vec<super::expr_d_gen::InstanceD> = Vec::new();
    for k in 0..400 {
        if alg_insts.len() >= 80 {
            break;
        }
        let depth = 2 + rng.below(2);
        if let Some(st) = super::expr_d_gen::random_instance(&mut rng, depth, 0) {
            if st.size() > 7 {
                continue;
            }
            let o = expr_d::oracle(&st);
            let plan = o.as_ref().and_then(|o| expr_d::oracle_plan(o, &st));
            if let Some(p) = plan {
                if p.is_empty() || p.len() > ics::ALGEBRA_BOUND {
                    continue;
                }
                alg_insts.push(super::expr_d_gen::InstanceD {
                    id: format!("r209alg/{k}"),
                    split: "train".to_string(),
                    state: st,
                    optimal_len: p.len(),
                    optimal_first: p.into_iter().take(1).collect(),
                    fp: String::new(),
                });
            }
        }
    }
    let mut samples: Vec<transfer::Sample> = Vec::new();
    samples.extend(transfer::algo_samples(&algo_train, 2, seed));
    samples.extend(transfer::proof_samples(&proof_train, 1200));
    samples.extend(transfer::algebra_samples(&alg_insts, 1500));
    transfer::train(&samples, epochs, lr, seed, true).0
}

/// Keep the plan import used: the plan heuristic reads `plan::Goal::satisfied` through the
/// candidate block.
pub fn plan_satisfied(goal: &plan::Goal, s: &plan::State) -> usize {
    goal.satisfied(s)
}

/// Keep the `alg` import used.
pub fn action_is_stop(a: Action) -> bool {
    a == Action::Stop
}
