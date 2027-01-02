//! R2-12 — the learned confidence / status head.
//!
//! A small one-hidden-layer tanh network over features that are **observable at
//! inference**: the domain, the instance size, the task bound, and the statistics of the
//! base system's rollout (finished, steps used, per-step confidence, number of
//! candidates) plus two shallow structural indicators (syntactic malformation and a
//! cyclic goal). It has two read-outs:
//!
//! * a five-way **status** softmax (`solved`, `multiple_valid_solutions`, `unsolvable`,
//!   `malformed`, `outside_supported_bound`);
//! * a scalar **confidence** `p̂ = P(the base rollout's answer is valid)`.
//!
//! The head is trained on the `train` split only, with the base system's rollout
//! outcomes as targets. No label of the `val` or `test` splits is ever read. The feature
//! vector contains no task id, no split name and no stratum: a test scrambles those and
//! requires the features to be bit-identical.

use crate::data::sampler::SplitMix64;

use super::ics::Inst;
use super::uncert::{Domain, Status, UTask};
use super::uncert_eval::{Defects, Rollout};

/// Width of the feature vector.
pub const D_FEAT: usize = 18;
/// Hidden width of the head.
pub const H: usize = 24;

/// The observable size of a task instance.
pub fn instance_size(task: &UTask) -> f64 {
    match (task.domain, &task.inst) {
        (Domain::Algebra, Inst::Algebra(s)) => s.size() as f64,
        (Domain::Plan, Inst::Plan(p)) => p.state.n as f64,
        (Domain::Proof, Inst::Proof(s)) => (s.goal.size() + s.ctx.len()) as f64,
        (Domain::Repair, Inst::Repair(r)) => r.trace.len() as f64,
        _ => 0.0,
    }
}

/// The observable feature vector of a task and its base rollout.
pub fn features(task: &UTask, r: &Rollout, d: &Defects) -> Vec<f64> {
    let size = instance_size(task);
    let bound = task.bound.max(1) as f64;
    let mut f = vec![0.0f64; D_FEAT];
    f[task.domain.id()] = 1.0;
    f[4] = (1.0 + size).ln() / 6.0;
    f[5] = (size / bound).min(4.0);
    f[6] = bound / 16.0;
    f[7] = r.finished as u8 as f64;
    f[8] = r.steps as f64 / bound;
    f[9] = r.answer.is_some() as u8 as f64;
    f[10] = r.mean_conf;
    f[11] = r.min_conf;
    f[12] = r.conf;
    f[13] = (1.0 + r.first_cands as f64).ln() / 4.0;
    f[14] = d.malformed as u8 as f64;
    f[15] = d.impossible as u8 as f64;
    f[16] = task.alphabet().len() as f64 / 16.0;
    f[17] = (size / 32.0).min(1.0);
    f
}

/// The learned confidence / status head.
#[derive(Clone, Debug)]
pub struct Head {
    /// `H x D_FEAT` first-layer weights.
    pub w1: Vec<f64>,
    /// Hidden bias.
    pub b1: Vec<f64>,
    /// `5 x H` status read-out.
    pub w2: Vec<f64>,
    /// Status bias.
    pub b2: Vec<f64>,
    /// `H` confidence read-out.
    pub wc: Vec<f64>,
    /// Confidence bias.
    pub bc: f64,
    vw1: Vec<f64>,
    vb1: Vec<f64>,
    vw2: Vec<f64>,
    vb2: Vec<f64>,
    vwc: Vec<f64>,
    vbc: f64,
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Head {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Head {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_FEAT as f64).sqrt();
        let s2 = 1.0 / (H as f64).sqrt();
        let mut u = |n: usize, s: f64, rng: &mut SplitMix64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        let w1 = u(H * D_FEAT, s1, &mut rng);
        let w2 = u(5 * H, s2, &mut rng);
        let wc = u(H, s2, &mut rng);
        Head {
            vw1: vec![0.0; H * D_FEAT],
            vb1: vec![0.0; H],
            vw2: vec![0.0; 5 * H],
            vb2: vec![0.0; 5],
            vwc: vec![0.0; H],
            vbc: 0.0,
            w1,
            b1: vec![0.0; H],
            w2,
            b2: vec![0.0; 5],
            wc,
            bc: 0.0,
        }
    }

    /// Number of trainable parameters.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len() + self.wc.len() + 1
    }

    /// Hidden activations, status logits and the confidence logit.
    pub fn forward(&self, x: &[f64]) -> (Vec<f64>, Vec<f64>, f64) {
        let mut h = vec![0.0f64; H];
        for r in 0..H {
            let mut z = self.b1[r];
            let row = r * D_FEAT;
            for c in 0..D_FEAT {
                z += self.w1[row + c] * x[c];
            }
            h[r] = z.tanh();
        }
        let mut logits = vec![0.0f64; 5];
        for j in 0..5 {
            let mut z = self.b2[j];
            for r in 0..H {
                z += self.w2[j * H + r] * h[r];
            }
            logits[j] = z;
        }
        let mut zc = self.bc;
        for r in 0..H {
            zc += self.wc[r] * h[r];
        }
        (h, logits, zc)
    }

    /// The five status probabilities.
    pub fn status_probs(&self, x: &[f64]) -> Vec<f64> {
        let (_, logits, _) = self.forward(x);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
        let s: f64 = ex.iter().sum();
        ex.iter().map(|v| v / s.max(1e-12)).collect()
    }

    /// The predicted status (argmax).
    pub fn status_argmax(&self, x: &[f64]) -> Status {
        let p = self.status_probs(x);
        let mut best = 0usize;
        for j in 1..5 {
            if p[j] > p[best] {
                best = j;
            }
        }
        Status::of(best)
    }

    /// The predicted probability that the base answer is valid.
    pub fn p_correct(&self, x: &[f64]) -> f64 {
        sigmoid(self.forward(x).2)
    }

    /// The loss and one momentum-SGD step on one sample.
    pub fn update(&mut self, x: &[f64], status: usize, y: f64, lr: f64, momentum: f64) -> f64 {
        let (h, logits, zc) = self.forward(x);
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = logits.iter().map(|v| (v - mx).exp()).collect();
        let s: f64 = ex.iter().sum();
        let p: Vec<f64> = ex.iter().map(|v| v / s.max(1e-12)).collect();
        let pc = sigmoid(zc);
        let loss = -(p[status].max(1e-12)).ln() - (if y > 0.5 { pc.max(1e-12) } else { (1.0 - pc).max(1e-12) }).ln();
        let mut dz_s = vec![0.0f64; 5];
        for j in 0..5 {
            dz_s[j] = p[j] - if j == status { 1.0 } else { 0.0 };
        }
        let dz_c = pc - y;
        let mut dh = vec![0.0f64; H];
        for r in 0..H {
            let mut g = self.wc[r] * dz_c;
            for j in 0..5 {
                g += self.w2[j * H + r] * dz_s[j];
            }
            dh[r] = g * (1.0 - h[r] * h[r]);
        }
        let mut gw1 = vec![0.0f64; H * D_FEAT];
        for r in 0..H {
            let row = r * D_FEAT;
            for c in 0..D_FEAT {
                gw1[row + c] = dh[r] * x[c];
            }
        }
        let mut gw2 = vec![0.0f64; 5 * H];
        for j in 0..5 {
            for r in 0..H {
                gw2[j * H + r] = dz_s[j] * h[r];
            }
        }
        let mut gwc = vec![0.0f64; H];
        for r in 0..H {
            gwc[r] = dz_c * h[r];
        }
        for i in 0..self.w1.len() {
            self.vw1[i] = momentum * self.vw1[i] + gw1[i];
            self.w1[i] -= lr * self.vw1[i];
        }
        for r in 0..H {
            self.vb1[r] = momentum * self.vb1[r] + dh[r];
            self.b1[r] -= lr * self.vb1[r];
            self.vwc[r] = momentum * self.vwc[r] + gwc[r];
            self.wc[r] -= lr * self.vwc[r];
        }
        for j in 0..5 {
            self.vb2[j] = momentum * self.vb2[j] + dz_s[j];
            self.b2[j] -= lr * self.vb2[j];
        }
        for i in 0..self.w2.len() {
            self.vw2[i] = momentum * self.vw2[i] + gw2[i];
            self.w2[i] -= lr * self.vw2[i];
        }
        self.vbc = momentum * self.vbc + dz_c;
        self.bc -= lr * self.vbc;
        loss
    }
}

/// One training sample of the head.
#[derive(Clone, Debug)]
pub struct HeadSample {
    /// The feature vector.
    pub x: Vec<f64>,
    /// The status id in `0..5`.
    pub status: usize,
    /// Whether the base answer is valid.
    pub y: f64,
}

/// Train a head on samples; returns the mean loss per epoch.
pub fn train(head: &mut Head, samples: &[HeadSample], epochs: usize, lr: f64, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut hist = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &i in order.iter() {
            let s = &samples[i];
            total += head.update(&s.x, s.status, s.y, lr, 0.9);
        }
        hist.push(total / samples.len().max(1) as f64);
    }
    hist
}
