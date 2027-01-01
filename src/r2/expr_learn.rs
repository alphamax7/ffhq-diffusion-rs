//! R2-01 — the learned candidate scorer: a compact tree encoder plus a scoring head.
//!
//! The model scores a **legal candidate node** of the current public expression state:
//!
//! 1. a bottom-up child-sum encoder embeds every node from its children
//!    (`Const` from six value features, `Neg` from its child, each binary operator from
//!    the concatenation of its two child embeddings);
//! 2. a top-down context pass embeds every node from its parent's context and its
//!    sibling's embedding, so a node's representation sees the whole tree, not only its
//!    own subtree;
//! 3. the scoring head maps `[h_node; ctx_node]` through a tanh layer and a linear read-out.
//!
//! Training is behaviour cloning of the reference reduction order (the reference action
//! is the training *label* only; no answer, no trace position and no split label is an
//! input), with a softmax over the enumerated legal candidates. All gradients are written
//! by hand and checked against finite differences in `tests/r2_01.rs`.
//!
//! Nothing here reads the hidden answer or the reference trace: the model sees the public
//! state and the candidate node, nothing else.

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;
use crate::reasoning::rational::Rational;

use super::expr::{
    self, candidates, check, is_legal, Action, NodeKind, State,
};
use super::expr_gen::ExprExample;

/// Hidden width of the encoder.
pub const D: usize = 12;
/// Number of constant features.
pub const CONST_FEATS: usize = 6;

fn tanh(x: f64) -> f64 {
    x.tanh()
}

/// `y = W x + b` for a row-major `rows x cols` matrix.
fn matvec(w: &[f64], rows: usize, cols: usize, x: &[f64], b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0; rows];
    for r in 0..rows {
        let mut s = b[r];
        for c in 0..cols {
            s += w[r * cols + c] * x[c];
        }
        y[r] = s;
    }
    y
}

/// The six value features of a constant.
fn const_features(c: Rational) -> [f64; CONST_FEATS] {
    let num = c.num() as f64;
    let den = c.den() as f64;
    let mag = num.abs();
    [
        1.0,
        num.signum(),
        mag / (mag + den),
        den / (mag + den),
        if c.num() == 0 { 1.0 } else { 0.0 },
        if c.den() == 1 { 1.0 } else { 0.0 },
    ]
}

fn op_index(k: &NodeKind) -> Option<usize> {
    match k {
        NodeKind::Const(_) => None,
        NodeKind::Neg => Some(0),
        NodeKind::Add => Some(1),
        NodeKind::Sub => Some(2),
        NodeKind::Mul => Some(3),
        NodeKind::Div => Some(4),
    }
}

/// The parameter set.
#[derive(Clone, Debug)]
pub struct Model {
    /// Width.
    pub d: usize,
    /// Constant encoder: `d x CONST_FEATS`.
    pub wc: Vec<f64>,
    /// Constant bias: `d`.
    pub bc: Vec<f64>,
    /// Unary operator encoder: `d x d`.
    pub wneg: Vec<f64>,
    /// Unary bias: `d`.
    pub bneg: Vec<f64>,
    /// Binary operator encoders (add, sub, mul, div): each `d x 2d`.
    pub wop: Vec<f64>,
    /// Binary biases: `4 x d`.
    pub bop: Vec<f64>,
    /// Top-down unary context: `d x d`.
    pub wtdneg: Vec<f64>,
    /// Top-down unary bias: `d`.
    pub btdneg: Vec<f64>,
    /// Top-down binary context (add, sub, mul, div): each `d x 2d`.
    pub wtdop: Vec<f64>,
    /// Top-down binary biases: `4 x d`.
    pub btdop: Vec<f64>,
    /// Scoring head: `d x 2d`.
    pub ws: Vec<f64>,
    /// Scoring head bias: `d`.
    pub bs: Vec<f64>,
    /// Scoring read-out: `d`.
    pub v: Vec<f64>,
}

/// The gradient buffer, same shapes as [`Model`].
#[derive(Clone, Debug, Default)]
pub struct Grads {
    /// `wc` gradient.
    pub wc: Vec<f64>,
    /// `bc` gradient.
    pub bc: Vec<f64>,
    /// `wneg` gradient.
    pub wneg: Vec<f64>,
    /// `bneg` gradient.
    pub bneg: Vec<f64>,
    /// `wop` gradient.
    pub wop: Vec<f64>,
    /// `bop` gradient.
    pub bop: Vec<f64>,
    /// `wtdneg` gradient.
    pub wtdneg: Vec<f64>,
    /// `btdneg` gradient.
    pub btdneg: Vec<f64>,
    /// `wtdop` gradient.
    pub wtdop: Vec<f64>,
    /// `btdop` gradient.
    pub btdop: Vec<f64>,
    /// `ws` gradient.
    pub ws: Vec<f64>,
    /// `bs` gradient.
    pub bs: Vec<f64>,
    /// `v` gradient.
    pub v: Vec<f64>,
}

impl Model {
    /// A deterministically initialised model (weights in ±0.3 scaled by fan-in).
    pub fn init(d: usize, seed: u64) -> Model {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, scale: f64| -> Vec<f64> {
            (0..n).map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale).collect()
        };
        Model {
            d,
            wc: fill(d * CONST_FEATS, 0.3),
            bc: vec![0.0; d],
            wneg: fill(d * d, 0.2),
            bneg: vec![0.0; d],
            wop: fill(4 * d * 2 * d, 0.2),
            bop: vec![0.0; 4 * d],
            wtdneg: fill(d * d, 0.2),
            btdneg: vec![0.0; d],
            wtdop: fill(4 * d * 2 * d, 0.2),
            btdop: vec![0.0; 4 * d],
            ws: fill(d * 2 * d, 0.2),
            bs: vec![0.0; d],
            v: fill(d, 0.2),
        }
    }

    /// Number of parameters.
    pub fn parameters(&self) -> usize {
        self.wc.len()
            + self.bc.len()
            + self.wneg.len()
            + self.bneg.len()
            + self.wop.len()
            + self.bop.len()
            + self.wtdneg.len()
            + self.btdneg.len()
            + self.wtdop.len()
            + self.btdop.len()
            + self.ws.len()
            + self.bs.len()
            + self.v.len()
    }

    /// Model size in bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }

    /// A zeroed gradient buffer with the model's shapes.
    pub fn zero_grads(&self) -> Grads {
        Grads {
            wc: vec![0.0; self.wc.len()],
            bc: vec![0.0; self.bc.len()],
            wneg: vec![0.0; self.wneg.len()],
            bneg: vec![0.0; self.bneg.len()],
            wop: vec![0.0; self.wop.len()],
            bop: vec![0.0; self.bop.len()],
            wtdneg: vec![0.0; self.wtdneg.len()],
            btdneg: vec![0.0; self.btdneg.len()],
            wtdop: vec![0.0; self.wtdop.len()],
            btdop: vec![0.0; self.btdop.len()],
            ws: vec![0.0; self.ws.len()],
            bs: vec![0.0; self.bs.len()],
            v: vec![0.0; self.v.len()],
        }
    }

    /// One SGD step.
    pub fn sgd(&mut self, g: &Grads, lr: f64) {
        let step = |p: &mut [f64], q: &[f64]| {
            for i in 0..p.len() {
                p[i] -= lr * q[i];
            }
        };
        step(&mut self.wc, &g.wc);
        step(&mut self.bc, &g.bc);
        step(&mut self.wneg, &g.wneg);
        step(&mut self.bneg, &g.bneg);
        step(&mut self.wop, &g.wop);
        step(&mut self.bop, &g.bop);
        step(&mut self.wtdneg, &g.wtdneg);
        step(&mut self.btdneg, &g.btdneg);
        step(&mut self.wtdop, &g.wtdop);
        step(&mut self.btdop, &g.btdop);
        step(&mut self.ws, &g.ws);
        step(&mut self.bs, &g.bs);
        step(&mut self.v, &g.v);
    }
}

/// The forward pass over one state: node embeddings and contexts, in node order.
pub struct Encoded {
    /// `h[i]` for node index `i` (post-order position of the node).
    pub h: Vec<Vec<f64>>,
    /// `ctx[i]`.
    pub ctx: Vec<Vec<f64>>,
    /// Post-order node indices (children before parents).
    pub post: Vec<usize>,
    /// Pre-order node indices (parents before children).
    pub pre: Vec<usize>,
    /// Parent index of each node.
    pub parent: Vec<Option<usize>>,
    /// Child indices of each node (0, 1 or 2).
    pub kids: Vec<Vec<usize>>,
    /// Node ids in node order.
    pub ids: Vec<u32>,
}

fn index_of(state: &State) -> Vec<(u32, usize)> {
    state.nodes.iter().enumerate().map(|(i, n)| (n.id, i)).collect()
}

fn find(idx: &[(u32, usize)], id: u32) -> usize {
    idx.iter().find(|(i, _)| *i == id).map(|(_, k)| *k).unwrap_or(0)
}

/// Build the tree index (parents, children, traversal orders) of a state.
pub fn structure(state: &State) -> (Vec<usize>, Vec<usize>, Vec<Option<usize>>, Vec<Vec<usize>>) {
    let idx = index_of(state);
    let n = state.nodes.len();
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut parent: Vec<Option<usize>> = vec![None; n];
    for (i, node) in state.nodes.iter().enumerate() {
        for a in &node.args {
            let k = find(&idx, *a);
            kids[i].push(k);
            parent[k] = Some(i);
        }
    }
    let root = find(&idx, state.root);
    let mut post: Vec<usize> = Vec::with_capacity(n);
    let mut pre: Vec<usize> = Vec::with_capacity(n);
    // iterative pre-order
    let mut stack = vec![root];
    while let Some(i) = stack.pop() {
        pre.push(i);
        for k in kids[i].iter().rev() {
            stack.push(*k);
        }
    }
    // post-order = reverse pre-order when children are pushed in reverse; do it explicitly
    fn go(i: usize, kids: &[Vec<usize>], post: &mut Vec<usize>) {
        for k in kids[i].iter() {
            go(*k, kids, post);
        }
        post.push(i);
    }
    go(root, &kids, &mut post);
    (post, pre, parent, kids)
}

/// The forward pass: embeddings for every node and every context.
pub fn encode(model: &Model, state: &State) -> Encoded {
    let (post, pre, parent, kids) = structure(state);
    let n = state.nodes.len();
    let d = model.d;
    let mut h = vec![vec![0.0; d]; n];
    for &i in post.iter() {
        let node = &state.nodes[i];
        let z = match &node.kind {
            NodeKind::Const(c) => {
                let f = const_features(*c);
                matvec(&model.wc, d, CONST_FEATS, &f, &model.bc)
            }
            NodeKind::Neg => matvec(&model.wneg, d, d, &h[kids[i][0]], &model.bneg),
            other => {
                let o = op_index(other).unwrap_or(1) - 1;
                let mut x = Vec::with_capacity(2 * d);
                x.extend_from_slice(&h[kids[i][0]]);
                x.extend_from_slice(&h[kids[i][1]]);
                let off = o * d * 2 * d;
                matvec(&model.wop[off..off + d * 2 * d], d, 2 * d, &x, &model.bop[o * d..o * d + d])
            }
        };
        for r in 0..d {
            h[i][r] = tanh(z[r]);
        }
    }
    let mut ctx = vec![vec![0.0; d]; n];
    for &i in pre.iter() {
        if kids[i].is_empty() {
            continue;
        }
        match &state.nodes[i].kind {
            NodeKind::Neg => {
                let c = kids[i][0];
                let z = matvec(&model.wtdneg, d, d, &ctx[i], &model.btdneg);
                for r in 0..d {
                    ctx[c][r] = tanh(z[r]);
                }
            }
            other => {
                let o = op_index(other).unwrap_or(1) - 1;
                let (l, r) = (kids[i][0], kids[i][1]);
                let off = o * d * 2 * d;
                let mut xl = Vec::with_capacity(2 * d);
                xl.extend_from_slice(&ctx[i]);
                xl.extend_from_slice(&h[r]);
                let zl = matvec(
                    &model.wtdop[off..off + d * 2 * d],
                    d,
                    2 * d,
                    &xl,
                    &model.btdop[o * d..o * d + d],
                );
                let mut xr = Vec::with_capacity(2 * d);
                xr.extend_from_slice(&ctx[i]);
                xr.extend_from_slice(&h[l]);
                let zr = matvec(
                    &model.wtdop[off..off + d * 2 * d],
                    d,
                    2 * d,
                    &xr,
                    &model.btdop[o * d..o * d + d],
                );
                for k in 0..d {
                    ctx[l][k] = tanh(zl[k]);
                    ctx[r][k] = tanh(zr[k]);
                }
            }
        }
    }
    Encoded { h, ctx, post, pre, parent, kids, ids: state.nodes.iter().map(|n| n.id).collect() }
}

/// The score of one candidate node index, and the hidden activation of the head.
fn head(model: &Model, enc: &Encoded, i: usize) -> (f64, Vec<f64>) {
    let d = model.d;
    let mut x = Vec::with_capacity(2 * d);
    x.extend_from_slice(&enc.h[i]);
    x.extend_from_slice(&enc.ctx[i]);
    let z = matvec(&model.ws, d, 2 * d, &x, &model.bs);
    let mut a = vec![0.0; d];
    let mut s = 0.0;
    for r in 0..d {
        a[r] = tanh(z[r]);
        s += model.v[r] * a[r];
    }
    (s, a)
}

/// The legal candidate node indices of a state (in the candidate order).
pub fn legal_candidate_indices(state: &State) -> Vec<usize> {
    let idx = index_of(state);
    let mut out = Vec::new();
    for a in candidates(state) {
        if let Action::ReduceNode { id } = a {
            if is_legal(state, &a) {
                out.push(find(&idx, id));
            }
        }
    }
    out
}

/// The scores of every legal candidate node of a state, in candidate order.
pub fn scores(model: &Model, state: &State, enc: &Encoded) -> Vec<(usize, f64)> {
    legal_candidate_indices(state)
        .into_iter()
        .map(|i| {
            let (s, _) = head(model, enc, i);
            (i, s)
        })
        .collect()
}

/// The model's action: the highest-scoring legal candidate (ties keep the first in the
/// fixed candidate order).
pub fn best_action(model: &Model, state: &State) -> Option<Action> {
    if state.is_const_root() {
        return Some(Action::Stop);
    }
    let enc = encode(model, state);
    let mut best: Option<(f64, u32)> = None;
    for (i, s) in scores(model, state, &enc) {
        let id = enc.ids[i];
        let better = match best {
            None => true,
            Some((bs, _)) => s > bs,
        };
        if better {
            best = Some((s, id));
        }
    }
    best.map(|(_, id)| Action::ReduceNode { id })
}

/// The score of one candidate node index (public view of the scoring head).
pub fn node_score(model: &Model, enc: &Encoded, i: usize) -> f64 {
    head(model, enc, i).0
}

/// The hidden activation of the scoring head for node index `i`.
pub fn head_activation(model: &Model, enc: &Encoded, i: usize) -> Vec<f64> {
    head(model, enc, i).1
}

/// Backpropagate a gradient `dscore[j]` on the score of candidate node `cands[j]` (whose
/// head activation is `acts[j]`). Shared by R2-01's softmax loss and by the R2-01B
/// set-valued loss.
pub fn backward_dscores(
    model: &Model,
    state: &State,
    enc: &Encoded,
    cands: &[usize],
    acts: &[Vec<f64>],
    dscore: &[f64],
    g: &mut Grads,
) {
    let d = model.d;
    let n = state.nodes.len();
    let mut dh: Vec<Vec<f64>> = vec![vec![0.0; d]; n];
    let mut dctx: Vec<Vec<f64>> = vec![vec![0.0; d]; n];

    // head gradients
    for (j, &i) in cands.iter().enumerate() {
        let ds = dscore[j];
        if ds == 0.0 {
            continue;
        }
        let a = &acts[j];
        for r in 0..d {
            g.v[r] += ds * a[r];
        }
        let mut x = Vec::with_capacity(2 * d);
        x.extend_from_slice(&enc.h[i]);
        x.extend_from_slice(&enc.ctx[i]);
        for r in 0..d {
            let dz = ds * model.v[r] * (1.0 - a[r] * a[r]);
            for c in 0..2 * d {
                g.ws[r * 2 * d + c] += dz * x[c];
            }
            g.bs[r] += dz;
            for c in 0..d {
                dh[i][c] += model.ws[r * 2 * d + c] * dz;
                dctx[i][c] += model.ws[r * 2 * d + d + c] * dz;
            }
        }
    }

    // top-down context backward: a context depends on its parent's context, so the
    // gradient flows child -> parent: reverse pre-order (children before parents)
    for &i in enc.pre.iter().rev() {
        let kids = &enc.kids[i];
        if kids.is_empty() {
            continue;
        }
        match &state.nodes[i].kind {
            NodeKind::Neg => {
                let c = kids[0];
                let mut dz = vec![0.0; d];
                for r in 0..d {
                    dz[r] = dctx[c][r] * (1.0 - enc.ctx[c][r] * enc.ctx[c][r]);
                }
                for r in 0..d {
                    for k in 0..d {
                        g.wtdneg[r * d + k] += dz[r] * enc.ctx[i][k];
                        dctx[i][k] += model.wtdneg[r * d + k] * dz[r];
                    }
                    g.btdneg[r] += dz[r];
                }
            }
            other => {
                let o = op_index(other).unwrap_or(1) - 1;
                let off = o * d * 2 * d;
                let (l, r) = (kids[0], kids[1]);
                for (child, sib) in [(l, r), (r, l)] {
                    let mut dz = vec![0.0; d];
                    for q in 0..d {
                        dz[q] = dctx[child][q] * (1.0 - enc.ctx[child][q] * enc.ctx[child][q]);
                    }
                    let mut x = Vec::with_capacity(2 * d);
                    x.extend_from_slice(&enc.ctx[i]);
                    x.extend_from_slice(&enc.h[sib]);
                    for q in 0..d {
                        for k in 0..2 * d {
                            g.wtdop[off + q * 2 * d + k] += dz[q] * x[k];
                        }
                        g.btdop[o * d + q] += dz[q];
                        for k in 0..d {
                            dctx[i][k] += model.wtdop[off + q * 2 * d + k] * dz[q];
                            dh[sib][k] += model.wtdop[off + q * 2 * d + d + k] * dz[q];
                        }
                    }
                }
            }
        }
    }

    // bottom-up encoder backward (pre-order: parent before children)
    for &i in enc.pre.iter() {
        let mut dz = vec![0.0; d];
        for r in 0..d {
            dz[r] = dh[i][r] * (1.0 - enc.h[i][r] * enc.h[i][r]);
        }
        match &state.nodes[i].kind {
            NodeKind::Const(c) => {
                let f = const_features(*c);
                for r in 0..d {
                    for k in 0..CONST_FEATS {
                        g.wc[r * CONST_FEATS + k] += dz[r] * f[k];
                    }
                    g.bc[r] += dz[r];
                }
            }
            NodeKind::Neg => {
                let c = enc.kids[i][0];
                for r in 0..d {
                    for k in 0..d {
                        g.wneg[r * d + k] += dz[r] * enc.h[c][k];
                        dh[c][k] += model.wneg[r * d + k] * dz[r];
                    }
                    g.bneg[r] += dz[r];
                }
            }
            other => {
                let o = op_index(other).unwrap_or(1) - 1;
                let off = o * d * 2 * d;
                let (l, r) = (enc.kids[i][0], enc.kids[i][1]);
                for q in 0..d {
                    for k in 0..d {
                        g.wop[off + q * 2 * d + k] += dz[q] * enc.h[l][k];
                        dh[l][k] += model.wop[off + q * 2 * d + k] * dz[q];
                        g.wop[off + q * 2 * d + d + k] += dz[q] * enc.h[r][k];
                        dh[r][k] += model.wop[off + q * 2 * d + d + k] * dz[q];
                    }
                    g.bop[o * d + q] += dz[q];
                }
            }
        }
    }
}

/// One softmax step over the legal candidates of `state`; returns the loss and fills the
/// gradients. `target` is the node index of the reference action.
fn backward_step(
    model: &Model,
    state: &State,
    enc: &Encoded,
    target: usize,
    g: &mut Grads,
) -> Result<f64> {
    let cands = legal_candidate_indices(state);
    if cands.is_empty() {
        return Ok(0.0);
    }
    let mut sc = Vec::with_capacity(cands.len());
    let mut acts = Vec::with_capacity(cands.len());
    for &i in cands.iter() {
        let (s, a) = head(model, enc, i);
        sc.push(s);
        acts.push(a);
    }
    let mut mx = f64::NEG_INFINITY;
    for s in sc.iter() {
        if *s > mx {
            mx = *s;
        }
    }
    let mut p: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
    let z: f64 = p.iter().sum();
    for v in p.iter_mut() {
        *v /= z;
    }
    let ti = match cands.iter().position(|i| *i == target) {
        Some(t) => t,
        None => return Err(Error::State("r2 learn: the target node is not a legal candidate".into())),
    };
    let loss = -p[ti].max(1e-12).ln();
    let mut dscore = p.clone();
    dscore[ti] -= 1.0;
    backward_dscores(model, state, enc, &cands, &acts, &dscore, g);
    Ok(loss)
}

/// One gradient step on a single state (used by the finite-difference test).
pub fn step_loss(model: &Model, state: &State, target: usize) -> Result<(f64, Grads)> {
    let enc = encode(model, state);
    let mut g = model.zero_grads();
    let loss = backward_step(model, state, &enc, target, &mut g)?;
    Ok((loss, g))
}

/// What a training run did.
#[derive(Clone, Debug, Default)]
pub struct TrainStats {
    /// Training examples.
    pub examples: usize,
    /// States used (the reduction states of the reference traces).
    pub states: usize,
    /// Epochs run.
    pub epochs: usize,
    /// Mean loss after the first epoch.
    pub initial_loss: f64,
    /// Mean loss after the last epoch.
    pub final_loss: f64,
    /// Parameters.
    pub parameters: usize,
}

/// Train by behaviour cloning of the reference reduction order.
pub fn train(
    examples: &[ExprExample],
    epochs: usize,
    lr: f64,
    seed: u64,
    d: usize,
) -> Result<(Model, TrainStats)> {
    // the training states: (state, target node index) along the reference traces
    let mut samples: Vec<(State, usize)> = Vec::new();
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if let Action::ReduceNode { id } = a {
                let idx = cur.nodes.iter().position(|n| n.id == *id).ok_or_else(|| {
                    Error::State("r2 learn: the reference action names an unknown node".into())
                })?;
                samples.push((cur.clone(), idx));
                cur = expr::apply(&cur, a)?;
            }
        }
    }
    let mut model = Model::init(d, seed);
    let mut stats = TrainStats {
        examples: examples.len(),
        states: samples.len(),
        epochs,
        parameters: model.parameters(),
        ..TrainStats::default()
    };
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0xA5A5_5A5A);
    for epoch in 0..epochs {
        // deterministic shuffle
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut loss_sum = 0.0;
        let mut n = 0usize;
        for &s in order.iter() {
            let (state, target) = &samples[s];
            let enc = encode(&model, state);
            let mut g = model.zero_grads();
            let loss = backward_step(&model, state, &enc, *target, &mut g)?;
            model.sgd(&g, lr);
            loss_sum += loss;
            n += 1;
        }
        let loss = if n == 0 { 0.0 } else { loss_sum / n as f64 };
        if epoch == 0 {
            stats.initial_loss = loss;
        }
        stats.final_loss = loss;
    }
    Ok((model, stats))
}

/// A rollout outcome.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outcome {
    /// True when the independent checker accepted the trace and the answer is exact.
    pub success: bool,
    /// Actions emitted (including `Stop`).
    pub steps: usize,
    /// 1 when the policy produced an illegal or missing action.
    pub invalid: usize,
    /// 1 when the budget ran out.
    pub budget_out: usize,
    /// 1 when the trace reached Stop but the independent checker rejected it.
    pub rejected: usize,
}

/// Roll a policy out from an example, scoring it with the independent checker.
pub fn rollout<F: FnMut(&State) -> Option<Action>>(
    policy: &mut F,
    example: &ExprExample,
    budget: usize,
) -> Outcome {
    let mut cur = example.state.clone();
    let mut steps: Vec<check::Step> = Vec::new();
    for _ in 0..budget {
        let a = match policy(&cur) {
            Some(a) => a,
            None => {
                return Outcome { success: false, steps: steps.len(), invalid: 1, ..Outcome::default() }
            }
        };
        if !is_legal(&cur, &a) {
            return Outcome { success: false, steps: steps.len(), invalid: 1, ..Outcome::default() };
        }
        let next = match expr::apply(&cur, &a) {
            Ok(n) => n,
            Err(_) => {
                return Outcome { success: false, steps: steps.len(), invalid: 1, ..Outcome::default() }
            }
        };
        steps.push(check::Step { action: a, successor: next.clone() });
        cur = next;
        if a == Action::Stop {
            return match check::verify_trace(&example.state, &steps, budget) {
                Ok(v) => Outcome {
                    success: v == example.answer,
                    steps: steps.len(),
                    rejected: if v == example.answer { 0 } else { 1 },
                    ..Outcome::default()
                },
                Err(_) => Outcome {
                    success: false,
                    steps: steps.len(),
                    rejected: 1,
                    ..Outcome::default()
                },
            };
        }
    }
    Outcome { success: false, steps: steps.len(), budget_out: 1, ..Outcome::default() }
}

/// Metrics of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Examples evaluated.
    pub examples: usize,
    /// Complete traces accepted by the independent checker with the exact answer.
    pub solved: usize,
    /// Actions emitted.
    pub actions: usize,
    /// Illegal or missing actions.
    pub invalid: usize,
    /// Budget exhaustions.
    pub budget_out: usize,
    /// Traces rejected by the independent checker.
    pub rejected: usize,
    /// Sum of steps over all rollouts.
    pub steps_total: usize,
}

impl Metrics {
    /// Percentage solved.
    pub fn solved_pct(&self) -> f64 {
        if self.examples == 0 {
            0.0
        } else {
            100.0 * self.solved as f64 / self.examples as f64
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
}

/// Evaluate a policy on a split.
pub fn evaluate<F: FnMut(&State) -> Option<Action>>(
    examples: &[ExprExample],
    mut policy: F,
    budget: usize,
) -> Metrics {
    let mut m = Metrics { examples: examples.len(), ..Metrics::default() };
    for e in examples {
        let o = rollout(&mut policy, e, budget);
        m.actions += o.steps;
        m.steps_total += o.steps;
        m.invalid += o.invalid;
        m.budget_out += o.budget_out;
        m.rejected += o.rejected;
        if o.success {
            m.solved += 1;
        }
    }
    m
}

/// The reference policy (deterministic valid order).
pub fn reference_policy(state: &State) -> Option<Action> {
    expr::reference_next(state)
}

/// The independent heuristic policy.
pub fn heuristic_policy(state: &State) -> Option<Action> {
    expr::heuristic_next(state)
}

/// A seeded random legal policy.
pub struct RandomLegal {
    rng: SplitMix64,
}

impl RandomLegal {
    /// A random legal policy with its own seed.
    pub fn new(seed: u64) -> RandomLegal {
        RandomLegal { rng: SplitMix64::new(seed) }
    }

    /// A uniformly random legal candidate.
    pub fn next(&mut self, state: &State) -> Option<Action> {
        let legal: Vec<Action> = candidates(state).into_iter().filter(|a| is_legal(state, a)).collect();
        if legal.is_empty() {
            return None;
        }
        Some(legal[self.rng.below(legal.len())])
    }
}

/// Teacher-forced candidate accuracy of a model on a set of examples: the fraction of
/// reference reduction states where the model's argmax is the reference action.
pub fn teacher_forced_accuracy(model: &Model, examples: &[ExprExample]) -> (usize, usize) {
    let mut hit = 0usize;
    let mut total = 0usize;
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if let Action::ReduceNode { id } = a {
                total += 1;
                let enc = encode(model, &cur);
                let mut best: Option<(f64, u32)> = None;
                for (i, s) in scores(model, &cur, &enc) {
                    let idv = enc.ids[i];
                    let better = match best {
                        None => true,
                        Some((bs, _)) => s > bs,
                    };
                    if better {
                        best = Some((s, idv));
                    }
                }
                if let Some((_, got)) = best {
                    if got == *id {
                        hit += 1;
                    }
                }
                if let Ok(n) = expr::apply(&cur, a) {
                    cur = n;
                } else {
                    break;
                }
            }
        }
    }
    (hit, total)
}
