//! The K2 models — CLN-0, the looped Transformer and the deep Transformer — on the
//! framework.
//!
//! This is family 5 of F12 ("K2 models (CLN-0, looped and deep)"). `src/k2/model.rs`
//! holds the same three models as flat host maths with a hand-written analytic backward;
//! this module expresses them with the F04 `Module`/`Parameter` state, the F06 layers
//! (`Linear`, `LayerNorm`) and the F03 autograd tape, so `nn::named_parameters`,
//! `optim::AdamW`, `checkpoint::Checkpoint` and `functional::bce_with_logits` work on
//! them without a per-model adapter.
//!
//! **The legacy models stay in place and unchanged** as the reference: `tests/models_k2.rs`
//! compares this module against `k2::model` on identical weights. Nothing here reads,
//! writes or reinterprets a Cycle 010 artifact (`k2/*.json`, `k2/PROTOCOL.md`,
//! `k2/CYCLE010_MANIFEST.sha256`), and no claim is made that any K2 model was evaluated
//! for general reasoning — the Cycle 010 result is unchanged by this module.
//!
//! ## The three models
//!
//! | model | structure |
//! | --- | --- |
//! | [`Cln0`] | shared graph encoder → `K` latent slots → `cycles` × (cross-attention on `H`, self-attention, MLP) → mean over the `K` slots → linear logit |
//! | [`Looped`] | shared graph encoder → `cycles` × one shared Transformer block over all `L` slots → mean over the active slots → linear logit |
//! | [`Deep`] | shared graph encoder → `layers` independent Transformer blocks → mean over the active slots → linear logit |
//!
//! All three share the permutation-equivariant graph encoder ([`GraphEncoder`]):
//!
//! ```text
//!   u_i       = silu(b_f + W_f F_i)                       F_i: the 3 node flags
//!   agg_i^r   = Σ_{j: A[i,j] = 1} h_j^r                   the adjacency as a relation
//!   h_i^{r+1} = silu(b_h^r + h^r W_s^r + agg^r W_n^r)
//!   H         = h^{hops}
//! ```
//!
//! and one attention block ([`K2Attention`]) — a pre-norm scaled dot-product attention
//! `LN(x_q) W_q` against `x_kv W_k`, `x_kv W_v`, optionally with a key mask, followed by
//! the output projection `W_o`. `K2Attention` is *not* the F06 `MultiHeadAttention`: that
//! layer is causal and rotary-positional, while the K2 blocks are non-causal and take a
//! key mask (CLN-0's cross-attention attends only to the active slots). The maths is the
//! same scaled dot-product attention, assembled from the framework's `matmul`, `permute`,
//! `bmm`, `softmax` and `mask` graph operations.
//!
//! ## Shape contract
//!
//! A forward takes one [`K2GraphInput`] — the graph of one sample:
//!
//! * `flags`: `[slots, 3]`, the per-slot (source, target, active) flags;
//! * `adj`: `[slots, slots]`, `adj[i, j] = 1` for the directed edge slot `i → slot j`;
//! * `mask`: `[slots]`, `1` for an active slot and `0` for padding (at least one active
//!   slot, as the K2 data interface guarantees).
//!
//! and returns the reachability logit as a `[1, 1]` `Var`. A shape the model cannot
//! accept is an [`Error::Shape`] naming the model, never a panic.
//!
//! ## State
//!
//! The parameters are the child modules and parameters registered by the F04 traversal,
//! and **their traversal order is the legacy `to_flat` order** of the matching
//! `k2::model` type, so [`Cln0::flat_parameters`] / [`Cln0::set_flat_parameters`] move
//! weights between the two implementations without a permutation:
//!
//! ```text
//! enc.flag.weight [3, d]      enc.flag.bias [d]
//! enc.self_proj_0.weight [d, d]  …  enc.self_proj_{hops-1}.weight
//! enc.nbr_proj_0.weight  [d, d]  …  enc.nbr_proj_{hops-1}.weight
//! enc.hop_bias_0 [d] … enc.hop_bias_{hops-1} [d]
//! lat [k, d]                                     (CLN-0 only)
//! ca.ln.weight [d]  ca.ln.bias [d]  ca.wq.weight … ca.wo.weight   (CLN-0)
//! sa.…                                            (CLN-0)
//! mlp.ln.weight [d]  mlp.ln.bias [d]  mlp.w1.weight [d, d_ff]  mlp.w1.bias [d_ff]
//! mlp.w2.weight [d_ff, d]  mlp.w2.bias [d]
//! block_0.attn.…  block_0.mlp.…  block_1.…        (Deep, one group per layer)
//! head.weight [d, 1]  head.bias [1]
//! ```
//!
//! (`Looped` registers `attn` and `mlp` directly instead of `block_0`.)
//!
//! Initialisation is the framework's own: every `Linear` is seeded from `cfg.seed` plus
//! its position in the build, every `LayerNorm` starts at weight 1 / bias 0. It is
//! deterministic and it is **not** the legacy `k2::model::init` draw; to reproduce a
//! legacy model, copy its weights with `set_flat_parameters(&legacy.to_flat())`.
//!
//! ## Numerics
//!
//! Everything is host (CPU) f32, in the order the legacy code accumulates: the same
//! `matmul` row-major order, the same max-subtracted softmax, the same `LayerNorm` with
//! `eps = 1e-5`, the same head layout (heads are contiguous blocks of `d / heads`). Two
//! places differ from the legacy code in the last ulp and only there:
//!
//! * the mean pools multiply by `1/K` (or `1/n_active`) where the legacy code divides by
//!   `K` — `x * (1/K)` and `x / K` agree bit for bit when `K` is a power of two;
//! * the encoder's flag term adds the bias after the three flag products instead of
//!   before them.
//!
//! The key mask uses the legacy constant `-1e30` (not `-inf`) so a fully masked row
//! reproduces the legacy uniform softmax rather than producing a `NaN`.
//!
//! Everything here is host code — no device path, no `unsafe`, no global state, no
//! environment read, no panicking call.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::{named_parameters, Parameter};
use crate::tensor::Tensor;

/// Node flags per slot: source, target, active — `k2::data::FLAGS`.
pub const FLAGS: usize = 3;

/// The `LayerNorm` epsilon of `k2::model` (`EPS`).
const LN_EPS: f32 = 1e-5;

/// The additive key-mask constant of `k2::model` (`attn_fwd`'s `-1e30`).
const MASK_BLOCK: f32 = -1e30;

// =====================================================================================
// The graph input
// =====================================================================================

/// One sample's graph, as the K2 models consume it: the per-slot flags, the directed
/// adjacency and the active mask.
///
/// The three buffers are the flat row-major contents of `k2::data::GraphInput`, with the
/// mask as `0.0` / `1.0` floats instead of bytes so that it can be used as a matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct K2GraphInput {
    /// Number of slots `L` (the row count of every buffer).
    pub slots: usize,
    /// `[L, FLAGS]` per-slot (source, target, active) flags.
    pub flags: Vec<f32>,
    /// `[L, L]` adjacency: `adj[i * L + j] = 1` for the edge `i → j`.
    pub adj: Vec<f32>,
    /// `[L]` active mask: `1.0` for an active slot, `0.0` for padding.
    pub mask: Vec<f32>,
}

impl K2GraphInput {
    /// Build a validated input from its three flat buffers.
    ///
    /// A length that does not match `slots`, a zero `slots` or a mask entry that is not
    /// `0.0` or `1.0` is an [`Error::Shape`].
    pub fn new(
        slots: usize,
        flags: Vec<f32>,
        adj: Vec<f32>,
        mask: Vec<f32>,
    ) -> Result<K2GraphInput> {
        if slots == 0 {
            return Err(Error::Shape(
                "K2GraphInput: slots must be >= 1".to_string(),
            ));
        }
        if flags.len() != slots * FLAGS {
            return Err(Error::Shape(format!(
                "K2GraphInput: flags must hold slots*{FLAGS} = {} values, got {}",
                slots * FLAGS,
                flags.len()
            )));
        }
        if adj.len() != slots * slots {
            return Err(Error::Shape(format!(
                "K2GraphInput: adj must hold slots*slots = {} values, got {}",
                slots * slots,
                adj.len()
            )));
        }
        if mask.len() != slots {
            return Err(Error::Shape(format!(
                "K2GraphInput: mask must hold slots = {slots} values, got {}",
                mask.len()
            )));
        }
        for (i, m) in mask.iter().enumerate() {
            if *m != 0.0 && *m != 1.0 {
                return Err(Error::Shape(format!(
                    "K2GraphInput: mask[{i}] must be 0.0 or 1.0, got {m}"
                )));
            }
        }
        if !mask.iter().any(|m| *m != 0.0) {
            return Err(Error::Shape(
                "K2GraphInput: the mask has no active slot".to_string(),
            ));
        }
        Ok(K2GraphInput { slots, flags, adj, mask })
    }

    /// The number of active slots (`mask[i] != 0`).
    pub fn n_active(&self) -> usize {
        self.mask.iter().filter(|m| **m != 0.0).count()
    }

    /// The additive key mask the attention blocks apply: `0.0` for an active slot and
    /// `-1e30` for a padded one.
    pub fn key_mask(&self) -> Vec<f32> {
        self.mask
            .iter()
            .map(|m| if *m == 0.0 { MASK_BLOCK } else { 0.0 })
            .collect()
    }

    /// The `[L, FLAGS]` flags tensor.
    fn flags_tensor(&self) -> Result<Tensor<'static>> {
        Tensor::from_vec(Shape::new(vec![self.slots, FLAGS]), self.flags.clone())
    }

    /// The `[L, L]` adjacency tensor.
    fn adj_tensor(&self) -> Result<Tensor<'static>> {
        Tensor::from_vec(
            Shape::new(vec![self.slots, self.slots]),
            self.adj.clone(),
        )
    }

    /// Check that this input fits a model with `slots` slots, naming the model.
    fn check_for(&self, slots: usize, model: &str) -> Result<()> {
        if self.slots != slots {
            return Err(Error::Shape(format!(
                "{model}: expected an input with {slots} slots, got {}",
                self.slots
            )));
        }
        Ok(())
    }
}

// =====================================================================================
// The shared permutation-equivariant graph encoder
// =====================================================================================

/// Shapes of a [`GraphEncoder`]: the slots, the width and the message-passing rounds.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct EncoderConfig {
    /// Slots `L` per sample.
    pub slots: usize,
    /// Model width `d`.
    pub d: usize,
    /// Message-passing rounds (`k2::model`'s `enc_hops`, clamped to >= 1 there).
    pub hops: usize,
}

impl EncoderConfig {
    /// A config with all three fields explicit.
    pub fn new(slots: usize, d: usize, hops: usize) -> EncoderConfig {
        EncoderConfig { slots, d, hops }
    }

    /// Reject a zero dimension.
    pub fn validate(&self) -> Result<()> {
        if self.slots == 0 || self.d == 0 || self.hops == 0 {
            return Err(Error::Shape(format!(
                "EncoderConfig: every dimension must be >= 1, got slots={} d={} hops={}",
                self.slots, self.d, self.hops
            )));
        }
        Ok(())
    }
}

/// The shared graph encoder: `hops` rounds of `silu(b_h + h W_s + agg W_n)` where
/// `agg = A h` is the out-neighbour sum.
///
/// The adjacency enters only as the pairwise relation `A`, never as per-coordinate
/// weights, so the encoder is permutation-equivariant — exactly the invariant the legacy
/// `enc_forward` implements.
pub struct GraphEncoder {
    cfg: EncoderConfig,
    flag: Linear,
    self_proj: Vec<Linear>,
    nbr_proj: Vec<Linear>,
    hop_bias: Vec<Parameter>,
    mode: ModeCell,
}

impl GraphEncoder {
    /// Build the encoder; `seed` is the first of the `2 * hops + 1` `Linear` seeds.
    pub fn new(cfg: EncoderConfig, seed: u64) -> Result<GraphEncoder> {
        cfg.validate()?;
        let mut next = seed;
        let mut take = || {
            let s = next;
            next = next.wrapping_add(1);
            s
        };
        let flag = Linear::new(
            LinearConfig { in_features: FLAGS, out_features: cfg.d, bias: true },
            take(),
        )?;
        let mut self_proj = Vec::with_capacity(cfg.hops);
        let mut nbr_proj = Vec::with_capacity(cfg.hops);
        for _ in 0..cfg.hops {
            self_proj.push(Linear::new(
                LinearConfig { in_features: cfg.d, out_features: cfg.d, bias: false },
                take(),
            )?);
            nbr_proj.push(Linear::new(
                LinearConfig { in_features: cfg.d, out_features: cfg.d, bias: false },
                take(),
            )?);
        }
        let mut hop_bias = Vec::with_capacity(cfg.hops);
        for _ in 0..cfg.hops {
            hop_bias.push(Parameter::new(Tensor::from_vec(
                Shape::new(vec![cfg.d]),
                vec![0.0; cfg.d],
            )?)?);
        }
        Ok(GraphEncoder { cfg, flag, self_proj, nbr_proj, hop_bias, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> EncoderConfig {
        self.cfg
    }

    /// `H = encode(flags, adj)`, shape `[L, d]`.
    ///
    /// `flags` is `[L, FLAGS]` and `adj` is `[L, L]`; both are graph values (a leaf of
    /// the recording graph for the sample being encoded).
    pub fn forward_var(
        &self,
        ctx: &mut ForwardCtx<'_>,
        flags: &Var,
        adj: &Var,
    ) -> Result<Var> {
        let want = vec![self.cfg.slots, FLAGS];
        if flags.shape().dims() != want.as_slice() {
            return Err(Error::Shape(format!(
                "GraphEncoder: flags must be [{}, {FLAGS}], got {}",
                self.cfg.slots,
                flags.shape()
            )));
        }
        let adj_want = vec![self.cfg.slots, self.cfg.slots];
        if adj.shape().dims() != adj_want.as_slice() {
            return Err(Error::Shape(format!(
                "GraphEncoder: adj must be [{0}, {0}], got {1}",
                self.cfg.slots,
                adj.shape()
            )));
        }
        // u = silu(b_f + F W_f)
        let zf = self.flag.forward_var(ctx, flags)?;
        let mut h = ctx.graph().silu(&zf)?;
        for r in 0..self.cfg.hops {
            // agg_i = sum_j A[i,j] h_j  (A as the relation, not as weights)
            let agg = ctx.graph().matmul(adj, &h)?;
            let us = self.self_proj[r].forward_var(ctx, &h)?;
            let an = self.nbr_proj[r].forward_var(ctx, &agg)?;
            let z = ctx.graph().add(&us, &an)?;
            let bh = self.hop_bias[r].as_graph_leaf(ctx.graph())?;
            let z = ctx.graph().add_bias(&z, &bh)?;
            h = ctx.graph().silu(&z)?;
        }
        Ok(h)
    }
}

impl std::fmt::Debug for GraphEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GraphEncoder")
            .field("slots", &self.cfg.slots)
            .field("d", &self.cfg.d)
            .field("hops", &self.cfg.hops)
            .finish()
    }
}

impl Module for GraphEncoder {
    fn module_type(&self) -> &'static str {
        "GraphEncoder"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        // Registration order is the legacy `to_flat` order: W_f, b_f, every W_s, every
        // W_n, every b_h.
        reg.submodule("flag", &self.flag)?;
        for (r, l) in self.self_proj.iter().enumerate() {
            reg.submodule(&format!("self_proj_{r}"), l)?;
        }
        for (r, l) in self.nbr_proj.iter().enumerate() {
            reg.submodule(&format!("nbr_proj_{r}"), l)?;
        }
        for (r, b) in self.hop_bias.iter().enumerate() {
            reg.parameter(&format!("hop_bias_{r}"), b)?;
        }
        Ok(())
    }
}

// =====================================================================================
// Attention and the feed-forward block
// =====================================================================================

/// Pre-norm scaled dot-product attention with an optional key mask, as the K2 models use
/// it: `LN(x_q)` is the query input, `x_kv` the key/value input, and the output is
/// projected by `W_o`.
///
/// State order is the legacy one: `ln.weight`, `ln.bias`, `wq.weight`, `wk.weight`,
/// `wv.weight`, `wo.weight`.
pub struct K2Attention {
    d: usize,
    heads: usize,
    ln: LayerNorm,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    mode: ModeCell,
}

impl K2Attention {
    /// Build the block; `seed` is the first of four `Linear` seeds.
    pub fn new(d: usize, heads: usize, seed: u64) -> Result<K2Attention> {
        if d == 0 || heads == 0 || d % heads != 0 {
            return Err(Error::Shape(format!(
                "K2Attention: d must be a positive multiple of heads, got d={d} heads={heads}"
            )));
        }
        let cfg = LinearConfig { in_features: d, out_features: d, bias: false };
        Ok(K2Attention {
            d,
            heads,
            ln: LayerNorm::new(LayerNormConfig { dim: d, eps: LN_EPS })?,
            wq: Linear::new(cfg, seed)?,
            wk: Linear::new(cfg, seed.wrapping_add(1))?,
            wv: Linear::new(cfg, seed.wrapping_add(2))?,
            wo: Linear::new(cfg, seed.wrapping_add(3))?,
            mode: ModeCell::new(),
        })
    }

    /// `xq` is `[nq, d]`, `kv` is `[nk, d]`; the result is `[nq, d]`.
    ///
    /// `key_mask`, when given, holds `nk` additive entries (`0.0` to keep, [`MASK_BLOCK`]
    /// to block) — the masked positions get probability exactly `0`.
    pub fn forward_var(
        &self,
        ctx: &mut ForwardCtx<'_>,
        xq: &Var,
        kv: &Var,
        key_mask: Option<&[f32]>,
    ) -> Result<Var> {
        let (nq, nk) = match (xq.shape().dims(), kv.shape().dims()) {
            ([nq, a], [nk, b]) if *a == self.d && *b == self.d => (*nq, *nk),
            _ => {
                return Err(Error::Shape(format!(
                    "K2Attention: expected rank-2 inputs with {} columns, got {} and {}",
                    self.d,
                    xq.shape(),
                    kv.shape()
                )))
            }
        };
        if nq == 0 || nk == 0 {
            return Err(Error::Shape(format!(
                "K2Attention: empty query or key axis ({} and {})",
                xq.shape(),
                kv.shape()
            )));
        }
        if let Some(m) = key_mask {
            if m.len() != nk {
                return Err(Error::Shape(format!(
                    "K2Attention: a key mask of {} entries for {nk} keys",
                    m.len()
                )));
            }
        }
        let hd = self.d / self.heads;
        let scale = 1.0 / (hd as f32).sqrt();

        let qn = self.ln.forward_var(ctx, xq)?;
        let q = self.wq.forward_var(ctx, &qn)?;
        let k = self.wk.forward_var(ctx, kv)?;
        let v = self.wv.forward_var(ctx, kv)?;

        // [n, d] -> [n, heads, hd] -> [heads, n, hd]: the head blocks are contiguous,
        // exactly as the legacy `off = hi * hd` indexing.
        let q3 = ctx.graph().reshape(&q, Shape::new(vec![nq, self.heads, hd]))?;
        let qh = ctx.graph().permute(&q3, &[1, 0, 2])?;
        let k3 = ctx.graph().reshape(&k, Shape::new(vec![nk, self.heads, hd]))?;
        let kh = ctx.graph().permute(&k3, &[1, 0, 2])?;
        let v3 = ctx.graph().reshape(&v, Shape::new(vec![nk, self.heads, hd]))?;
        let vh = ctx.graph().permute(&v3, &[1, 0, 2])?;

        let kt = ctx.graph().permute(&kh, &[0, 2, 1])?;
        let scores = ctx.graph().bmm(&qh, &kt)?;
        let scores = ctx.graph().mul_scalar(&scores, scale)?;
        let scores = match key_mask {
            Some(m) => {
                let t = Tensor::from_vec(Shape::new(vec![nk]), m.to_vec())?;
                ctx.graph().mask(&scores, &t)?
            }
            None => scores,
        };
        let p = ctx.graph().softmax(&scores)?;
        let o = ctx.graph().bmm(&p, &vh)?;
        let o = ctx.graph().permute(&o, &[1, 0, 2])?;
        let o = ctx.graph().reshape(&o, Shape::new(vec![nq, self.d]))?;
        self.wo.forward_var(ctx, &o)
    }
}

impl std::fmt::Debug for K2Attention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "K2Attention(d={}, heads={})", self.d, self.heads)
    }
}

impl Module for K2Attention {
    fn module_type(&self) -> &'static str {
        "K2Attention"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("ln", &self.ln)?;
        reg.submodule("wq", &self.wq)?;
        reg.submodule("wk", &self.wk)?;
        reg.submodule("wv", &self.wv)?;
        reg.submodule("wo", &self.wo)
    }
}

/// The feed-forward half of a K2 block: `LN` → `Linear(d, d_ff)` → `silu` →
/// `Linear(d_ff, d)`.
///
/// State order is the legacy one: `ln.weight`, `ln.bias`, `w1.weight`, `w1.bias`,
/// `w2.weight`, `w2.bias`.
pub struct K2Mlp {
    d: usize,
    d_ff: usize,
    ln: LayerNorm,
    w1: Linear,
    w2: Linear,
    mode: ModeCell,
}

impl K2Mlp {
    /// Build the block; `seed` is the first of two `Linear` seeds.
    pub fn new(d: usize, d_ff: usize, seed: u64) -> Result<K2Mlp> {
        if d == 0 || d_ff == 0 {
            return Err(Error::Shape(format!(
                "K2Mlp: every dimension must be >= 1, got d={d} d_ff={d_ff}"
            )));
        }
        Ok(K2Mlp {
            d,
            d_ff,
            ln: LayerNorm::new(LayerNormConfig { dim: d, eps: LN_EPS })?,
            w1: Linear::new(LinearConfig::new(d, d_ff), seed)?,
            w2: Linear::new(LinearConfig::new(d_ff, d), seed.wrapping_add(1))?,
            mode: ModeCell::new(),
        })
    }

    /// `mlp(x)`, shape `[n, d]` in and out.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        if x.shape().dims().last() != Some(&self.d) || x.shape().rank() != 2 {
            return Err(Error::Shape(format!(
                "K2Mlp: expected a rank-2 input [rows, {}], got {}",
                self.d,
                x.shape()
            )));
        }
        let n = self.ln.forward_var(ctx, x)?;
        let h1 = self.w1.forward_var(ctx, &n)?;
        let h2 = ctx.graph().silu(&h1)?;
        self.w2.forward_var(ctx, &h2)
    }
}

impl std::fmt::Debug for K2Mlp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "K2Mlp(d={}, d_ff={})", self.d, self.d_ff)
    }
}

impl Module for K2Mlp {
    fn module_type(&self) -> &'static str {
        "K2Mlp"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("ln", &self.ln)?;
        reg.submodule("w1", &self.w1)?;
        reg.submodule("w2", &self.w2)
    }
}

// =====================================================================================
// Shared helpers
// =====================================================================================

/// `pooled = (1/n) · row_mask @ h`, i.e. the mean of the rows of `h` whose mask entry is
/// non-zero, as a `[1, d]` value.
fn masked_mean_pool(
    ctx: &mut ForwardCtx<'_>,
    h: &Var,
    row_mask: &[f32],
    n_active: usize,
) -> Result<Var> {
    let slots = match h.shape().dims() {
        [s, _] => *s,
        _ => {
            return Err(Error::Shape(format!(
                "masked_mean_pool: expected a rank-2 input, got {}",
                h.shape()
            )))
        }
    };
    let row = Tensor::from_vec(Shape::new(vec![1, slots]), row_mask.to_vec())?;
    let r = ctx.graph().leaf(row, false);
    let sum = ctx.graph().matmul(&r, h)?;
    let n = if n_active == 0 { 1 } else { n_active };
    ctx.graph().mul_scalar(&sum, 1.0 / n as f32)
}

/// The `1.0` row mask over the active slots.
fn active_row_mask(mask: &[f32]) -> Vec<f32> {
    mask.iter().map(|m| if *m == 0.0 { 0.0 } else { 1.0 }).collect()
}

/// The flat parameter vector in traversal order — the legacy `to_flat` order.
fn flat_of(module: &dyn Module) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    for (_, p) in named_parameters(module)? {
        out.extend_from_slice(&p.data()?);
    }
    Ok(out)
}

/// Overwrite every parameter from one flat slice in traversal order.
fn set_flat_of(module: &dyn Module, flat: &[f32], what: &str) -> Result<()> {
    let named = named_parameters(module)?;
    let mut need = 0usize;
    for (_, p) in &named {
        need += p.numel()?;
    }
    if flat.len() != need {
        return Err(Error::Shape(format!(
            "{what}: {} values, the model has {need}",
            flat.len()
        )));
    }
    let mut at = 0usize;
    for (_, p) in &named {
        let k = p.numel()?;
        p.copy_from_slice(&flat[at..at + k])?;
        at += k;
    }
    Ok(())
}

/// The number of trainable scalars under `module`.
fn n_params_of(module: &dyn Module) -> Result<usize> {
    let mut n = 0usize;
    for (_, p) in named_parameters(module)? {
        n = n
            .checked_add(p.numel()?)
            .ok_or_else(|| Error::Shape("parameter count overflow".to_string()))?;
    }
    Ok(n)
}

// =====================================================================================
// CLN-0
// =====================================================================================

/// Shapes of a [`Cln0`]: the slots, the width, the latent slots, the heads, the cycles,
/// the feed-forward width, the encoder hops and the init seed.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct Cln0Config {
    /// Slots `L` per sample.
    pub slots: usize,
    /// Model width `d`.
    pub d: usize,
    /// Latent slots `K`.
    pub k: usize,
    /// Attention heads.
    pub heads: usize,
    /// Recurrent cycles `T`.
    pub cycles: usize,
    /// Feed-forward width `d_ff`.
    pub d_ff: usize,
    /// Message-passing rounds of the graph encoder.
    pub enc_hops: usize,
    /// Initialisation seed.
    pub seed: u64,
}

impl Cln0Config {
    /// A config with all eight fields explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: usize,
        d: usize,
        k: usize,
        heads: usize,
        cycles: usize,
        d_ff: usize,
        enc_hops: usize,
        seed: u64,
    ) -> Cln0Config {
        Cln0Config { slots, d, k, heads, cycles, d_ff, enc_hops, seed }
    }

    /// The small pilot configuration of `k2::model::Cln0Config::small`, with a seed.
    pub fn small(seed: u64) -> Cln0Config {
        Cln0Config::new(32, 64, 8, 4, 8, 256, 4, seed)
    }

    /// Reject a zero dimension or a width that is not a multiple of the head count.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("slots", self.slots),
            ("d", self.d),
            ("k", self.k),
            ("heads", self.heads),
            ("cycles", self.cycles),
            ("d_ff", self.d_ff),
            ("enc_hops", self.enc_hops),
        ] {
            if v == 0 {
                return Err(Error::Shape(format!(
                    "Cln0Config: {name} must be >= 1"
                )));
            }
        }
        if self.d % self.heads != 0 {
            return Err(Error::Shape(format!(
                "Cln0Config: d={} is not a multiple of heads={}",
                self.d, self.heads
            )));
        }
        Ok(())
    }
}

/// CLN-0 (the Cognitive Loop Network, version 0) on framework layers.
///
/// ```text
///   H       = enc(flags, adj)                          [L, d]
///   S_0     = E_S + CrossAttn(LN(E_S), H, H)           [K, d]
///   A_t     = CrossAttn(LN(S_t), H, H)
///   U_t     = S_t + A_t
///   V_t     = U_t + SelfAttn(LN(U_t), U_t, U_t)
///   S_{t+1} = V_t + MLP(LN(V_t))
///   logit   = mean_K(S_T) · w_dec + b_dec
/// ```
pub struct Cln0 {
    cfg: Cln0Config,
    enc: GraphEncoder,
    lat: Parameter,
    ca: K2Attention,
    sa: K2Attention,
    mlp: K2Mlp,
    head: Linear,
    mode: ModeCell,
}

impl Cln0 {
    /// Build the model from `cfg` with deterministic (framework) initialisation.
    pub fn new(cfg: Cln0Config) -> Result<Cln0> {
        cfg.validate()?;
        let mut seed = cfg.seed;
        let mut take = || {
            let s = seed;
            seed = seed.wrapping_add(16);
            s
        };
        let enc = GraphEncoder::new(
            EncoderConfig::new(cfg.slots, cfg.d, cfg.enc_hops),
            take(),
        )?;
        let lat = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.k, cfg.d]),
            vec![0.0; cfg.k * cfg.d],
        )?)?;
        let ca = K2Attention::new(cfg.d, cfg.heads, take())?;
        let sa = K2Attention::new(cfg.d, cfg.heads, take())?;
        let mlp = K2Mlp::new(cfg.d, cfg.d_ff, take())?;
        let head = Linear::new(LinearConfig::new(cfg.d, 1), take())?;
        Ok(Cln0 { cfg, enc, lat, ca, sa, mlp, head, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> Cln0Config {
        self.cfg
    }

    /// The shared graph encoder.
    pub fn encoder(&self) -> &GraphEncoder {
        &self.enc
    }

    /// The trainable parameters in traversal order.
    pub fn parameters(&self) -> Result<Vec<(String, Parameter)>> {
        named_parameters(self)
    }

    /// The number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        n_params_of(self)
    }

    /// All parameters concatenated in traversal order — the legacy `Cln0::to_flat` order.
    pub fn flat_parameters(&self) -> Result<Vec<f32>> {
        flat_of(self)
    }

    /// Overwrite every parameter from one flat slice in the legacy `to_flat` order.
    pub fn set_flat_parameters(&self, flat: &[f32]) -> Result<()> {
        set_flat_of(self, flat, "Cln0::set_flat_parameters")
    }

    /// The reachability logit of one sample, shape `[1, 1]`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, input: &K2GraphInput) -> Result<Var> {
        input.check_for(self.cfg.slots, "Cln0")?;
        let mask = input.key_mask();
        let flags = ctx.graph().leaf(input.flags_tensor()?, false);
        let adj = ctx.graph().leaf(input.adj_tensor()?, false);
        let h = self.enc.forward_var(ctx, &flags, &adj)?;

        // S_0 = E_S + CrossAttn(LN(E_S), H, H)
        let lat = self.lat.as_graph_leaf(ctx.graph())?;
        let s0 = self.ca.forward_var(ctx, &lat, &h, Some(&mask))?;
        let mut s = ctx.graph().add(&lat, &s0)?;

        for _ in 0..self.cfg.cycles {
            let a = self.ca.forward_var(ctx, &s, &h, Some(&mask))?;
            let u = ctx.graph().add(&s, &a)?;
            let sa = self.sa.forward_var(ctx, &u, &u, None)?;
            let v = ctx.graph().add(&u, &sa)?;
            let mo = self.mlp.forward_var(ctx, &v)?;
            s = ctx.graph().add(&v, &mo)?;
        }

        // pooled = mean over the K latent slots
        let ones = vec![1.0; self.cfg.k];
        let pooled = masked_mean_pool(ctx, &s, &ones, self.cfg.k)?;
        self.head.forward_var(ctx, &pooled)
    }
}

impl std::fmt::Debug for Cln0 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Cln0")
            .field("slots", &self.cfg.slots)
            .field("d", &self.cfg.d)
            .field("k", &self.cfg.k)
            .field("heads", &self.cfg.heads)
            .field("cycles", &self.cfg.cycles)
            .field("d_ff", &self.cfg.d_ff)
            .field("enc_hops", &self.cfg.enc_hops)
            .finish()
    }
}

impl Module for Cln0 {
    fn module_type(&self) -> &'static str {
        "Cln0"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("enc", &self.enc)?;
        reg.parameter("lat", &self.lat)?;
        reg.submodule("ca", &self.ca)?;
        reg.submodule("sa", &self.sa)?;
        reg.submodule("mlp", &self.mlp)?;
        reg.submodule("head", &self.head)
    }
}

// =====================================================================================
// The looped and the deep Transformer
// =====================================================================================

/// One ordinary Transformer block: self-attention over the slots, then the MLP, both
/// pre-norm and both with a residual connection.
pub struct K2Block {
    attn: K2Attention,
    mlp: K2Mlp,
    mode: ModeCell,
}

impl K2Block {
    /// Build the block; `seed` is the first of six `Linear` seeds.
    pub fn new(d: usize, heads: usize, d_ff: usize, seed: u64) -> Result<K2Block> {
        Ok(K2Block {
            attn: K2Attention::new(d, heads, seed)?,
            mlp: K2Mlp::new(d, d_ff, seed.wrapping_add(4))?,
            mode: ModeCell::new(),
        })
    }

    /// `h + attn(h, h, mask)`, then `+ mlp(...)`: shape `[L, d]` in and out.
    pub fn forward_var(
        &self,
        ctx: &mut ForwardCtx<'_>,
        h: &Var,
        key_mask: &[f32],
    ) -> Result<Var> {
        let a = self.attn.forward_var(ctx, h, h, Some(key_mask))?;
        let h_mid = ctx.graph().add(h, &a)?;
        let mo = self.mlp.forward_var(ctx, &h_mid)?;
        ctx.graph().add(&h_mid, &mo)
    }
}

impl std::fmt::Debug for K2Block {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("K2Block").field("attn", &self.attn).field("mlp", &self.mlp).finish()
    }
}

impl Module for K2Block {
    fn module_type(&self) -> &'static str {
        "K2Block"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("attn", &self.attn)?;
        reg.submodule("mlp", &self.mlp)
    }
}

/// Shapes of a [`Looped`]: one block applied `cycles` times to all slots.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct LoopedConfig {
    /// Slots `L` per sample.
    pub slots: usize,
    /// Model width `d`.
    pub d: usize,
    /// Attention heads.
    pub heads: usize,
    /// Number of times the shared block is applied.
    pub cycles: usize,
    /// Feed-forward width `d_ff`.
    pub d_ff: usize,
    /// Message-passing rounds of the graph encoder.
    pub enc_hops: usize,
    /// Initialisation seed.
    pub seed: u64,
}

impl LoopedConfig {
    /// A config with all seven fields explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: usize,
        d: usize,
        heads: usize,
        cycles: usize,
        d_ff: usize,
        enc_hops: usize,
        seed: u64,
    ) -> LoopedConfig {
        LoopedConfig { slots, d, heads, cycles, d_ff, enc_hops, seed }
    }

    /// The small pilot configuration of `k2::model::LoopedConfig::small`, with a seed.
    pub fn small(seed: u64) -> LoopedConfig {
        LoopedConfig::new(32, 64, 4, 8, 256, 4, seed)
    }

    /// Reject a zero dimension or a width that is not a multiple of the head count.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("slots", self.slots),
            ("d", self.d),
            ("heads", self.heads),
            ("cycles", self.cycles),
            ("d_ff", self.d_ff),
            ("enc_hops", self.enc_hops),
        ] {
            if v == 0 {
                return Err(Error::Shape(format!("LoopedConfig: {name} must be >= 1")));
            }
        }
        if self.d % self.heads != 0 {
            return Err(Error::Shape(format!(
                "LoopedConfig: d={} is not a multiple of heads={}",
                self.d, self.heads
            )));
        }
        Ok(())
    }
}

/// The looped Transformer baseline: one shared block applied `cycles` times to the full
/// slot sequence, the mean over the active slots, then a linear logit.
pub struct Looped {
    cfg: LoopedConfig,
    enc: GraphEncoder,
    attn: K2Attention,
    mlp: K2Mlp,
    head: Linear,
    mode: ModeCell,
}

impl Looped {
    /// Build the model from `cfg` with deterministic (framework) initialisation.
    pub fn new(cfg: LoopedConfig) -> Result<Looped> {
        cfg.validate()?;
        let mut seed = cfg.seed;
        let mut take = || {
            let s = seed;
            seed = seed.wrapping_add(16);
            s
        };
        let enc = GraphEncoder::new(
            EncoderConfig::new(cfg.slots, cfg.d, cfg.enc_hops),
            take(),
        )?;
        let attn = K2Attention::new(cfg.d, cfg.heads, take())?;
        let mlp = K2Mlp::new(cfg.d, cfg.d_ff, take())?;
        let head = Linear::new(LinearConfig::new(cfg.d, 1), take())?;
        Ok(Looped { cfg, enc, attn, mlp, head, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> LoopedConfig {
        self.cfg
    }

    /// The shared graph encoder.
    pub fn encoder(&self) -> &GraphEncoder {
        &self.enc
    }

    /// The trainable parameters in traversal order.
    pub fn parameters(&self) -> Result<Vec<(String, Parameter)>> {
        named_parameters(self)
    }

    /// The number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        n_params_of(self)
    }

    /// All parameters in traversal order — the legacy `Looped::to_flat` order.
    pub fn flat_parameters(&self) -> Result<Vec<f32>> {
        flat_of(self)
    }

    /// Overwrite every parameter from one flat slice in the legacy `to_flat` order.
    pub fn set_flat_parameters(&self, flat: &[f32]) -> Result<()> {
        set_flat_of(self, flat, "Looped::set_flat_parameters")
    }

    /// The reachability logit of one sample, shape `[1, 1]`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, input: &K2GraphInput) -> Result<Var> {
        input.check_for(self.cfg.slots, "Looped")?;
        let mask = input.key_mask();
        let flags = ctx.graph().leaf(input.flags_tensor()?, false);
        let adj = ctx.graph().leaf(input.adj_tensor()?, false);
        let mut h = self.enc.forward_var(ctx, &flags, &adj)?;
        for _ in 0..self.cfg.cycles {
            let a = self.attn.forward_var(ctx, &h, &h, Some(&mask))?;
            let h_mid = ctx.graph().add(&h, &a)?;
            let mo = self.mlp.forward_var(ctx, &h_mid)?;
            h = ctx.graph().add(&h_mid, &mo)?;
        }
        let row = active_row_mask(&input.mask);
        let pooled = masked_mean_pool(ctx, &h, &row, input.n_active())?;
        self.head.forward_var(ctx, &pooled)
    }
}

impl std::fmt::Debug for Looped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Looped")
            .field("slots", &self.cfg.slots)
            .field("d", &self.cfg.d)
            .field("heads", &self.cfg.heads)
            .field("cycles", &self.cfg.cycles)
            .field("d_ff", &self.cfg.d_ff)
            .field("enc_hops", &self.cfg.enc_hops)
            .finish()
    }
}

impl Module for Looped {
    fn module_type(&self) -> &'static str {
        "Looped"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("enc", &self.enc)?;
        reg.submodule("attn", &self.attn)?;
        reg.submodule("mlp", &self.mlp)?;
        reg.submodule("head", &self.head)
    }
}

/// Shapes of a [`Deep`]: `layers` independent blocks, no weight sharing.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct DeepConfig {
    /// Slots `L` per sample.
    pub slots: usize,
    /// Model width `d`.
    pub d: usize,
    /// Attention heads.
    pub heads: usize,
    /// Number of independent blocks.
    pub layers: usize,
    /// Feed-forward width `d_ff`.
    pub d_ff: usize,
    /// Message-passing rounds of the graph encoder.
    pub enc_hops: usize,
    /// Initialisation seed.
    pub seed: u64,
}

impl DeepConfig {
    /// A config with all seven fields explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        slots: usize,
        d: usize,
        heads: usize,
        layers: usize,
        d_ff: usize,
        enc_hops: usize,
        seed: u64,
    ) -> DeepConfig {
        DeepConfig { slots, d, heads, layers, d_ff, enc_hops, seed }
    }

    /// The small pilot configuration of `k2::model::DeepConfig::small`, with a seed.
    pub fn small(seed: u64) -> DeepConfig {
        DeepConfig::new(32, 64, 4, 4, 256, 4, seed)
    }

    /// Reject a zero dimension or a width that is not a multiple of the head count.
    pub fn validate(&self) -> Result<()> {
        for (name, v) in [
            ("slots", self.slots),
            ("d", self.d),
            ("heads", self.heads),
            ("layers", self.layers),
            ("d_ff", self.d_ff),
            ("enc_hops", self.enc_hops),
        ] {
            if v == 0 {
                return Err(Error::Shape(format!("DeepConfig: {name} must be >= 1")));
            }
        }
        if self.d % self.heads != 0 {
            return Err(Error::Shape(format!(
                "DeepConfig: d={} is not a multiple of heads={}",
                self.d, self.heads
            )));
        }
        Ok(())
    }
}

/// The deep Transformer baseline: a non-recurrent stack of `layers` independent blocks,
/// the mean over the active slots, then a linear logit.
pub struct Deep {
    cfg: DeepConfig,
    enc: GraphEncoder,
    blocks: Vec<K2Block>,
    head: Linear,
    mode: ModeCell,
}

impl Deep {
    /// Build the model from `cfg` with deterministic (framework) initialisation.
    pub fn new(cfg: DeepConfig) -> Result<Deep> {
        cfg.validate()?;
        let mut seed = cfg.seed;
        let mut take = || {
            let s = seed;
            seed = seed.wrapping_add(16);
            s
        };
        let enc = GraphEncoder::new(
            EncoderConfig::new(cfg.slots, cfg.d, cfg.enc_hops),
            take(),
        )?;
        let mut blocks = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            blocks.push(K2Block::new(cfg.d, cfg.heads, cfg.d_ff, take())?);
        }
        let head = Linear::new(LinearConfig::new(cfg.d, 1), take())?;
        Ok(Deep { cfg, enc, blocks, head, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> DeepConfig {
        self.cfg
    }

    /// The shared graph encoder.
    pub fn encoder(&self) -> &GraphEncoder {
        &self.enc
    }

    /// The `layers` blocks, in stack order.
    pub fn blocks(&self) -> &[K2Block] {
        &self.blocks
    }

    /// The trainable parameters in traversal order.
    pub fn parameters(&self) -> Result<Vec<(String, Parameter)>> {
        named_parameters(self)
    }

    /// The number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        n_params_of(self)
    }

    /// All parameters in traversal order — the legacy `Deep::to_flat` order.
    pub fn flat_parameters(&self) -> Result<Vec<f32>> {
        flat_of(self)
    }

    /// Overwrite every parameter from one flat slice in the legacy `to_flat` order.
    pub fn set_flat_parameters(&self, flat: &[f32]) -> Result<()> {
        set_flat_of(self, flat, "Deep::set_flat_parameters")
    }

    /// The reachability logit of one sample, shape `[1, 1]`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, input: &K2GraphInput) -> Result<Var> {
        input.check_for(self.cfg.slots, "Deep")?;
        let mask = input.key_mask();
        let flags = ctx.graph().leaf(input.flags_tensor()?, false);
        let adj = ctx.graph().leaf(input.adj_tensor()?, false);
        let mut h = self.enc.forward_var(ctx, &flags, &adj)?;
        for block in &self.blocks {
            h = block.forward_var(ctx, &h, &mask)?;
        }
        let row = active_row_mask(&input.mask);
        let pooled = masked_mean_pool(ctx, &h, &row, input.n_active())?;
        self.head.forward_var(ctx, &pooled)
    }
}

impl std::fmt::Debug for Deep {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Deep")
            .field("slots", &self.cfg.slots)
            .field("d", &self.cfg.d)
            .field("heads", &self.cfg.heads)
            .field("layers", &self.cfg.layers)
            .field("d_ff", &self.cfg.d_ff)
            .field("enc_hops", &self.cfg.enc_hops)
            .finish()
    }
}

impl Module for Deep {
    fn module_type(&self) -> &'static str {
        "Deep"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("enc", &self.enc)?;
        for (i, b) in self.blocks.iter().enumerate() {
            reg.submodule(&format!("block_{i}"), b)?;
        }
        reg.submodule("head", &self.head)
    }
}
