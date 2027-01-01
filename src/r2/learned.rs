//! R2-00 — a small learned typed-action scorer (spec §7 item 4).
//!
//! A linear softmax scorer over a fixed, hand-defined, **id-free** feature vector of
//! `(public state, candidate action)`. It is trained by behaviour cloning on the
//! reference traces of the `math/train` split: the reference action is the training
//! *label* only. Teacher actions never enter the features, the candidate enumeration or
//! the scoring, and no hidden root, trace position or split label is a feature.
//!
//! The model has [`FEATURES`] weights (22 `f64` = 176 bytes), zero dependencies and a
//! fully deterministic training loop (no PRNG, examples in manifest order, zero init).
//!
//! Feature layout (every entry is 0.0 or 1.0):
//!
//! | index | meaning |
//! | --- | --- |
//! | 0 | action is `CombineLikeTerms` |
//! | 1 | action is `MoveTerm` |
//! | 2 | action is `ScaleBothSides` |
//! | 3 | action is `Stop` |
//! | 4 | combine on the left side |
//! | 5 | combine two variable terms |
//! | 6 | combine two constant terms |
//! | 7 | the combined pair sums to zero (the term disappears) |
//! | 8 | the combined pair sums to `1` or `-1` |
//! | 9 | move a variable term |
//! | 10 | move a constant term |
//! | 11 | move from the left side |
//! | 12 | move from the right side |
//! | 13 | move a variable from the right to the left |
//! | 14 | move a constant from the left to the right |
//! | 15 | the moved term is the only term on its side |
//! | 16 | the moved term has a positive coefficient |
//! | 17 | the moved term has a negative coefficient |
//! | 18 | scale a negative coefficient |
//! | 19 | scale an integer coefficient |
//! | 20 | scale a coefficient with absolute value greater than 1 |
//! | 21 | `Stop` in the canonical solved form |
//!
//! No feature depends on an opaque term id, on the term order inside a side, or on
//! anything outside the public state and the candidate action itself.

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

use super::generator::MathExample;
use super::math::{self, Action, Kind, Side, State};

/// Number of features (and of learned parameters).
pub const FEATURES: usize = 22;
/// Epochs of the smoke training run.
pub const EPOCHS: usize = 30;
/// Learning rate of the smoke training run.
pub const LR: f64 = 0.05;

/// The id-free feature vector of one candidate action in one public state.
pub fn features(state: &State, action: &Action) -> [f64; FEATURES] {
    let mut f = [0.0f64; FEATURES];
    match *action {
        Action::CombineLikeTerms { side, a, b } => {
            f[0] = 1.0;
            if side == Side::Left {
                f[4] = 1.0;
            }
            let list = if side == Side::Left { &state.left } else { &state.right };
            let ta = list.iter().find(|t| t.id == a);
            let tb = list.iter().find(|t| t.id == b);
            if let (Some(x), Some(y)) = (ta, tb) {
                if x.kind == Kind::Var {
                    f[5] = 1.0;
                } else {
                    f[6] = 1.0;
                }
                if let Ok(s) = x.coeff.add(y.coeff) {
                    if s == Rational::from_int(0) {
                        f[7] = 1.0;
                    }
                    if s == Rational::from_int(1) || s == Rational::from_int(-1) {
                        f[8] = 1.0;
                    }
                }
            }
        }
        Action::MoveTerm { id } => {
            f[1] = 1.0;
            if let Some((side, t)) = state.find(id) {
                if t.kind == Kind::Var {
                    f[9] = 1.0;
                } else {
                    f[10] = 1.0;
                }
                match side {
                    Side::Left => {
                        f[11] = 1.0;
                        if t.kind == Kind::Const {
                            f[14] = 1.0;
                        }
                    }
                    Side::Right => {
                        f[12] = 1.0;
                        if t.kind == Kind::Var {
                            f[13] = 1.0;
                        }
                    }
                }
                let on_side = if side == Side::Left { state.left.len() } else { state.right.len() };
                if on_side == 1 {
                    f[15] = 1.0;
                }
                if t.coeff.num() > 0 {
                    f[16] = 1.0;
                } else if t.coeff.num() < 0 {
                    f[17] = 1.0;
                }
            }
        }
        Action::ScaleBothSides { id } => {
            f[2] = 1.0;
            if let Some(t) = state.left.iter().find(|t| t.id == id) {
                if t.coeff.num() < 0 {
                    f[18] = 1.0;
                }
                if t.coeff.is_integer() {
                    f[19] = 1.0;
                }
                if t.coeff.num().abs() > t.coeff.den() {
                    f[20] = 1.0;
                }
            }
        }
        Action::Stop => {
            f[3] = 1.0;
            if state.is_goal() {
                f[21] = 1.0;
            }
        }
    }
    f
}

/// A linear scorer over the feature vector: `score = w · features`.
#[derive(Clone, Debug)]
pub struct LinearScorer {
    /// The learned weights (one per feature).
    pub w: Vec<f64>,
}

impl LinearScorer {
    /// The zero-initialised model.
    pub fn zeros() -> LinearScorer {
        LinearScorer { w: vec![0.0; FEATURES] }
    }

    /// The score of one candidate action.
    pub fn score(&self, state: &State, action: &Action) -> f64 {
        let f = features(state, action);
        let mut s = 0.0;
        for i in 0..FEATURES {
            s += self.w[i] * f[i];
        }
        s
    }

    /// The highest-scoring legal candidate (ties keep the first in the fixed candidate
    /// order, which depends only on the public state).
    pub fn best(&self, state: &State) -> Option<Action> {
        let mut best: Option<(f64, Action)> = None;
        for a in math::candidates(state) {
            if !math::is_legal(state, &a) {
                continue;
            }
            let s = self.score(state, &a);
            let better = match best {
                None => true,
                Some((bs, _)) => s > bs,
            };
            if better {
                best = Some((s, a));
            }
        }
        best.map(|(_, a)| a)
    }

    /// Size of the model in bytes.
    pub fn bytes(&self) -> usize {
        self.w.len() * std::mem::size_of::<f64>()
    }
}

/// What a training run did (for the report).
#[derive(Clone, Debug, Default)]
pub struct TrainStats {
    /// Training examples used.
    pub examples: usize,
    /// States visited along the reference traces (one softmax per state).
    pub states: usize,
    /// Candidate actions scored (sum over states).
    pub candidates: usize,
    /// Epochs run.
    pub epochs: usize,
    /// Mean cross-entropy over the samples before training.
    pub initial_loss: f64,
    /// Mean cross-entropy over the samples after the last epoch.
    pub final_loss: f64,
    /// Number of parameters.
    pub parameters: usize,
}

fn sample_set(examples: &[MathExample]) -> Result<Vec<(State, Action)>> {
    let mut samples: Vec<(State, Action)> = Vec::new();
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            samples.push((cur.clone(), *a));
            if *a == Action::Stop {
                break;
            }
            cur = math::apply(&cur, a)?;
        }
    }
    Ok(samples)
}

/// The legal candidates of `state` and their feature vectors.
fn candidate_features(state: &State) -> (Vec<Action>, Vec<[f64; FEATURES]>) {
    let mut cands: Vec<Action> = Vec::new();
    let mut feats: Vec<[f64; FEATURES]> = Vec::new();
    for a in math::candidates(state) {
        if !math::is_legal(state, &a) {
            continue;
        }
        cands.push(a);
        feats.push(features(state, &a));
    }
    (cands, feats)
}

/// Mean cross-entropy of `model` over the samples, and the number of candidate
/// evaluations (sum of the legal-candidate counts over the states).
fn mean_loss(model: &LinearScorer, samples: &[(State, Action)]) -> Result<(f64, usize)> {
    let mut loss_sum = 0.0;
    let mut n = 0usize;
    let mut cand_sum = 0usize;
    for (state, target) in samples.iter() {
        let (cands, feats) = candidate_features(state);
        let ti = match cands.iter().position(|c| c == target) {
            Some(i) => i,
            None => {
                return Err(Error::State(format!(
                    "r2 learned: the reference action {target:?} is not a legal candidate of {}",
                    state.to_text()
                )))
            }
        };
        let k = cands.len();
        let mut scores = vec![0.0f64; k];
        for j in 0..k {
            let mut s = 0.0;
            for i in 0..FEATURES {
                s += model.w[i] * feats[j][i];
            }
            scores[j] = s;
        }
        let mut mx = f64::NEG_INFINITY;
        for s in scores.iter() {
            if *s > mx {
                mx = *s;
            }
        }
        let mut z = 0.0;
        for s in scores.iter() {
            z += (s - mx).exp();
        }
        let p_ti = (scores[ti] - mx).exp() / z;
        loss_sum += -p_ti.max(1e-12).ln();
        n += 1;
        cand_sum += k;
    }
    let loss = if n == 0 { 0.0 } else { loss_sum / n as f64 };
    Ok((loss, cand_sum))
}

/// Train the scorer by behaviour cloning on the reference traces of `examples`.
///
/// Deterministic: the samples come in manifest order, the weights start at zero, and the
/// loop is a fixed number of epochs of online softmax cross-entropy SGD.
pub fn train_math(examples: &[MathExample], epochs: usize, lr: f64) -> Result<(LinearScorer, TrainStats)> {
    let samples = sample_set(examples)?;
    let mut model = LinearScorer::zeros();
    let mut stats = TrainStats {
        examples: examples.len(),
        states: samples.len(),
        candidates: 0,
        epochs,
        initial_loss: 0.0,
        final_loss: 0.0,
        parameters: FEATURES,
    };
    let (initial_loss, cand_total) = mean_loss(&model, &samples)?;
    stats.initial_loss = initial_loss;
    stats.candidates = cand_total;
    for _ in 0..epochs {
        let mut loss_sum = 0.0;
        let mut n = 0usize;
        for (state, target) in samples.iter() {
            let (cands, feats) = candidate_features(state);
            let ti = match cands.iter().position(|c| c == target) {
                Some(i) => i,
                None => {
                    return Err(Error::State(format!(
                        "r2 learned: the reference action {target:?} is not a legal candidate of {}",
                        state.to_text()
                    )))
                }
            };
            let k = cands.len();
            let mut scores = vec![0.0f64; k];
            for j in 0..k {
                let mut s = 0.0;
                for i in 0..FEATURES {
                    s += model.w[i] * feats[j][i];
                }
                scores[j] = s;
            }
            let mut mx = f64::NEG_INFINITY;
            for s in scores.iter() {
                if *s > mx {
                    mx = *s;
                }
            }
            let mut p = vec![0.0f64; k];
            let mut z = 0.0;
            for j in 0..k {
                p[j] = (scores[j] - mx).exp();
                z += p[j];
            }
            for j in 0..k {
                p[j] /= z;
            }
            loss_sum += -p[ti].max(1e-12).ln();
            n += 1;
            for j in 0..k {
                let g = p[j] - if j == ti { 1.0 } else { 0.0 };
                if g == 0.0 {
                    continue;
                }
                for i in 0..FEATURES {
                    if feats[j][i] != 0.0 {
                        model.w[i] -= lr * g * feats[j][i];
                    }
                }
            }
        }
        stats.final_loss = if n == 0 { 0.0 } else { loss_sum / n as f64 };
    }
    if epochs == 0 {
        stats.final_loss = stats.initial_loss;
    }
    Ok((model, stats))
}
