//! R01 minimal pilot — the two small learned policies.
//!
//! Both policies score the **same typed candidate-action interface**: for every state
//! the candidate actions are enumerated mechanically from the current ids and the public
//! action schema (`features::candidate_features`), each gets a feature row (action type
//! plus the features of its one or two referenced terms), and a small scorer gives one
//! logit per candidate:
//!
//! `logit(c) = silu(C·Wc + b_c + p) · w_o + b_o`, where
//! `p = state_projection + ctx·W_x + b_s`.
//!
//! They differ only in the **state encoder**:
//!
//! * [`EncoderKind::Ordered`] — a small order-sensitive MLP over the 12 ordered slots
//!   (48 features), so a permutation of the terms is a different input;
//! * [`EncoderKind::Set`] — a permutation-aware set encoder: the same per-term MLP is
//!   applied to every term row, the rows are pooled **separately by side and kind**
//!   (left-var, left-const, right-var, right-const, mean over the group), and each pool
//!   is projected by its own matrix. Any permutation of the terms gives exactly the
//!   same four pools, so the score is equivariant to term permutation and id
//!   reassignment.
//!
//! What the policy sees (amended specification §6): the term state (side, kind,
//! coefficient), the goal type (a constant: the canonical isolated equation) and the
//! remaining action budget. It never sees ids, roots, aggregate sums, oracle values,
//! trace position or future actions.
//!
//! The tape is the framework's explicit `autograd::Graph`; the parameters are
//! `nn::Parameter`s updated by `optim::AdamW`. The loss is `1 - p(acceptable)` where
//! `acceptable` is the teacher-forced target set (the canonical reference action and
//! its isomorphic pointer equivalents). The tape has no `log` op, so the negative
//! log-likelihood is replaced by its monotone surrogate `1 - p`.

use crate::autograd::{Graph, Var};
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::data::sampler::SplitMix64;
use crate::nn::Parameter;
use crate::optim::{AdamW, AdamWConfig, Gradients};
use crate::tensor::Tensor;

use super::equation::{Action, State, BUDGET};
use super::features::{
    candidate_features, group_masks, state_set, state_slots, D_C, D_T, SET_D, SLOTS,
};

/// Hidden width of the encoder.
pub const H_ENC: usize = 32;
/// Width of the state embedding.
pub const S_DIM: usize = 16;
/// Hidden width of the scorer.
pub const H_SC: usize = 32;
/// Number of context features (remaining budget, goal-type flag).
pub const CTX_D: usize = 2;

/// Which state encoder a policy uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EncoderKind {
    /// Order-sensitive MLP over the 12 ordered slots.
    Ordered,
    /// Permutation-aware set encoder (shared per-term MLP + per-group mean pools).
    Set,
}

impl EncoderKind {
    /// The name written into the results.
    pub fn name(self) -> &'static str {
        match self {
            EncoderKind::Ordered => "ordered_mlp",
            EncoderKind::Set => "set_encoder",
        }
    }
}

/// A small learned policy over the candidate actions of a state.
pub struct Policy {
    kind: EncoderKind,
    w_e1: Parameter,
    b_e1: Parameter,
    w_e2: Parameter,
    b_e2: Parameter,
    w_s: Vec<Parameter>,
    w_x: Parameter,
    b_s: Parameter,
    w_c: Parameter,
    b_c: Parameter,
    w_o: Parameter,
    b_o: Parameter,
}

fn init_tensor(shape: Vec<usize>, rng: &mut SplitMix64, scale: f32) -> Result<Tensor<'static>> {
    let n: usize = shape.iter().product();
    let mut data = Vec::with_capacity(n);
    for _ in 0..n {
        let u = (rng.next_u64() >> 11) as f32 / (1u64 << 53) as f32; // [0, 1)
        data.push((u * 2.0 - 1.0) * scale);
    }
    Tensor::from_vec(Shape::new(shape), data)
}

fn zeros_tensor(shape: Vec<usize>) -> Result<Tensor<'static>> {
    let n: usize = shape.iter().product();
    Tensor::from_vec(Shape::new(shape), vec![0f32; n])
}

/// The context features of a state: the remaining action budget (scaled to `[0, 1]`)
/// and the goal type flag (always 1.0: the canonical isolated equation).
pub fn context_features(remaining: usize) -> [f32; CTX_D] {
    [remaining as f32 / BUDGET as f32, 1.0]
}

impl Policy {
    /// Build a policy with deterministic uniform initialisation in `[-0.1, 0.1]`.
    pub fn new(kind: EncoderKind, seed: u64) -> Result<Policy> {
        let mut rng = SplitMix64::new(seed);
        let d_in = match kind {
            EncoderKind::Ordered => SLOTS * D_T,
            EncoderKind::Set => SET_D,
        };
        let scale = 0.1f32;
        let w_e1 = Parameter::new(init_tensor(vec![d_in, H_ENC], &mut rng, scale)?)?;
        let b_e1 = Parameter::new(zeros_tensor(vec![H_ENC])?)?;
        let w_e2 = Parameter::new(init_tensor(vec![H_ENC, S_DIM], &mut rng, scale)?)?;
        let b_e2 = Parameter::new(zeros_tensor(vec![S_DIM])?)?;
        let n_s = match kind {
            EncoderKind::Ordered => 1,
            EncoderKind::Set => 4,
        };
        let mut w_s = Vec::with_capacity(n_s);
        for _ in 0..n_s {
            w_s.push(Parameter::new(init_tensor(vec![S_DIM, H_SC], &mut rng, scale)?)?);
        }
        let w_x = Parameter::new(init_tensor(vec![CTX_D, H_SC], &mut rng, scale)?)?;
        let b_s = Parameter::new(zeros_tensor(vec![H_SC])?)?;
        let w_c = Parameter::new(init_tensor(vec![D_C, H_SC], &mut rng, scale)?)?;
        let b_c = Parameter::new(zeros_tensor(vec![H_SC])?)?;
        let w_o = Parameter::new(init_tensor(vec![H_SC, 1], &mut rng, scale)?)?;
        let b_o = Parameter::new(zeros_tensor(vec![1])?)?;
        Ok(Policy { kind, w_e1, b_e1, w_e2, b_e2, w_s, w_x, b_s, w_c, b_c, w_o, b_o })
    }

    /// Which encoder this policy uses.
    pub fn kind(&self) -> EncoderKind {
        self.kind
    }

    /// The trainable parameters in a fixed order.
    pub fn params(&self) -> Vec<(String, Parameter)> {
        let mut out = vec![
            ("e1.w".to_string(), self.w_e1.clone()),
            ("e1.b".to_string(), self.b_e1.clone()),
            ("e2.w".to_string(), self.w_e2.clone()),
            ("e2.b".to_string(), self.b_e2.clone()),
        ];
        for (k, p) in self.w_s.iter().enumerate() {
            out.push((format!("s{k}.w"), p.clone()));
        }
        out.push(("x.w".to_string(), self.w_x.clone()));
        out.push(("s.b".to_string(), self.b_s.clone()));
        out.push(("c.w".to_string(), self.w_c.clone()));
        out.push(("c.b".to_string(), self.b_c.clone()));
        out.push(("o.w".to_string(), self.w_o.clone()));
        out.push(("o.b".to_string(), self.b_o.clone()));
        out
    }

    /// The number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        let mut n = 0usize;
        for (_, p) in self.params() {
            n += p.numel()?;
        }
        Ok(n)
    }

    /// The state pools: one `[1, S_DIM]` vector for the ordered encoder, four (one per
    /// side/kind group) for the set encoder.
    fn state_pools(&self, g: &mut Graph, state: &State) -> Result<Vec<Var>> {
        let w1 = self.w_e1.as_graph_leaf(g)?;
        let b1 = self.b_e1.as_graph_leaf(g)?;
        let w2 = self.w_e2.as_graph_leaf(g)?;
        let b2 = self.b_e2.as_graph_leaf(g)?;
        match self.kind {
            EncoderKind::Ordered => {
                let x = Tensor::from_vec(Shape::new(vec![1, SLOTS * D_T]), state_slots(state))?;
                let xv = g.leaf(x, false);
                let h = g.matmul(&xv, &w1)?;
                let h = g.add_bias(&h, &b1)?;
                let h = g.silu(&h)?;
                let s = g.matmul(&h, &w2)?;
                let s = g.add_bias(&s, &b2)?;
                Ok(vec![s])
            }
            EncoderKind::Set => {
                let (feats, rows) = state_set(state);
                if rows == 0 {
                    return Err(Error::State("r01 policy: a state with no terms".into()));
                }
                let x = Tensor::from_vec(Shape::new(vec![rows, SET_D]), feats)?;
                let xv = g.leaf(x, false);
                let h = g.matmul(&xv, &w1)?;
                let h = g.add_bias(&h, &b1)?;
                let h = g.silu(&h)?;
                let e = g.matmul(&h, &w2)?;
                let e = g.add_bias(&e, &b2)?; // [rows, S_DIM]
                let (masks, counts) = group_masks(state);
                let mut pools: Vec<Var> = Vec::with_capacity(4);
                for k in 0..4 {
                    let m = Tensor::from_vec(Shape::new(vec![1, rows]), masks[k].clone())?;
                    let mv = g.leaf(m, false);
                    let sum = g.matmul(&mv, &e)?; // [1, S_DIM], zero when the group is empty
                    let pooled = if counts[k] == 0 {
                        sum
                    } else {
                        g.mul_scalar(&sum, 1.0 / counts[k] as f32)?
                    };
                    pools.push(pooled);
                }
                Ok(pools)
            }
        }
    }

    /// The pooled state contribution to the scorer: `[1, H_SC]`.
    fn state_proj(&self, g: &mut Graph, state: &State) -> Result<Var> {
        let pools = self.state_pools(g, state)?;
        let mut acc: Option<Var> = None;
        for (k, pool) in pools.iter().enumerate() {
            let w = match self.w_s.get(k) {
                Some(w) => w.as_graph_leaf(g)?,
                None => return Err(Error::State("r01 policy: missing state projection".into())),
            };
            let p = g.matmul(pool, &w)?;
            acc = Some(match acc.take() {
                None => p,
                Some(a) => g.add(&a, &p)?,
            });
        }
        acc.ok_or_else(|| Error::State("r01 policy: empty state projection".into()))
    }

    /// One score per candidate action of `state`: the logits `[n, 1]` and the candidate
    /// list they belong to.
    pub fn logits(
        &self,
        g: &mut Graph,
        state: &State,
        remaining: usize,
    ) -> Result<(Var, Vec<Action>)> {
        let s = self.state_proj(g, state)?; // [1, H_SC]
        let (acts, rows) = candidate_features(state);
        let n = acts.len();
        if n == 0 {
            return Err(Error::State("r01 policy: a state with no candidates".into()));
        }
        let c = Tensor::from_vec(Shape::new(vec![n, D_C]), rows)?;
        let cv = g.leaf(c, false);
        let cx = Tensor::from_vec(Shape::new(vec![1, CTX_D]), context_features(remaining).to_vec())?;
        let cxv = g.leaf(cx, false);
        let wx = self.w_x.as_graph_leaf(g)?;
        let bs = self.b_s.as_graph_leaf(g)?;
        let wc = self.w_c.as_graph_leaf(g)?;
        let bc = self.b_c.as_graph_leaf(g)?;
        let wo = self.w_o.as_graph_leaf(g)?;
        let bo = self.b_o.as_graph_leaf(g)?;

        let px = g.matmul(&cxv, &wx)?; // [1, H_SC]
        let p = g.add(&s, &px)?;
        let p = g.add_bias(&p, &bs)?; // [1, H_SC]
        let u = g.matmul(&cv, &wc)?;
        let u = g.add_bias(&u, &bc)?; // [n, H_SC]
        let ones = Tensor::from_vec(Shape::new(vec![n, 1]), vec![1f32; n])?;
        let ov = g.leaf(ones, false);
        let p_rep = g.matmul(&ov, &p)?; // [n, H_SC]
        let z = g.add(&u, &p_rep)?;
        let z = g.silu(&z)?;
        let lg = g.matmul(&z, &wo)?; // [n, 1]
        let lg = g.add_bias(&lg, &bo)?;
        Ok((lg, acts))
    }

    /// One teacher-forced training step on `(state, remaining, acceptable mask)`.
    ///
    /// Returns the loss value `1 - p(acceptable)`.
    pub fn train_step(
        &self,
        opt: &mut AdamW,
        params: &[(String, Parameter)],
        state: &State,
        remaining: usize,
        acceptable: &[f32],
    ) -> Result<f32> {
        let mut g = Graph::new();
        let (lg, acts) = self.logits(&mut g, state, remaining)?;
        let n = acts.len();
        if acceptable.len() != n {
            return Err(Error::Shape(format!(
                "r01 policy: {n} candidates but {} mask entries",
                acceptable.len()
            )));
        }
        let row = g.reshape(&lg, Shape::new(vec![1, n]))?;
        let probs = g.softmax(&row)?;
        let m = g.leaf(Tensor::from_vec(Shape::new(vec![1, n]), acceptable.to_vec())?, false);
        let picked = g.mul(&probs, &m)?;
        let total = g.sum(&picked)?;
        let loss = g.mul_scalar(&total, -1.0)?;
        let neg = loss.host_data()?[0];
        g.backward(&loss)?;
        let grads = Gradients::from_graph(&g, params)?;
        opt.step(params, &grads)?;
        Ok(1.0 + neg)
    }

    /// Greedy action: the argmax over **all** candidates (illegal ones included, so an
    /// invalid choice stays visible in the rollout metrics).
    pub fn greedy(&self, state: &State, remaining: usize) -> Result<Action> {
        let mut g = Graph::new();
        let (lg, acts) = self.logits(&mut g, state, remaining)?;
        let vals = lg.host_data()?.to_vec();
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, v) in vals.iter().enumerate() {
            if *v > best_v {
                best_v = *v;
                best = i;
            }
        }
        acts.get(best)
            .copied()
            .ok_or_else(|| Error::State("r01 policy: empty candidate list".into()))
    }
}

/// A fresh AdamW optimiser for the pilot's learning rate.
pub fn make_optimizer(lr: f32) -> Result<AdamW> {
    let cfg = AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) };
    AdamW::new(cfg)
}
