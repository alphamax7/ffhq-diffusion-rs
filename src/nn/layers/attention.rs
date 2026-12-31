//! `MultiHeadAttention` — causal multi-head self-attention with RoPE.
//!
//! ## Shapes
//!
//! * input `x`: `[T, d_model]`;
//! * `wq`, `wk`, `wv`, `wo`: `[d_model, d_model]` projections (no bias), the `[in, out]`
//!   layout the legacy `llm_model` weights use;
//! * head width `hd = d_model / n_heads` (the configuration rejects a non-divisible
//!   pair and an odd `hd`, because RoPE rotates pairs);
//! * output: `[T, d_model]`.
//!
//! ## The computation, as recorded nodes
//!
//! ```text
//! q = x @ Wq                     k = x @ Wk                  v = x @ Wv
//! q, k: reshape [T·H, hd] → rope → reshape [T, H, hd] → permute [H, T, hd]
//! v:    reshape [T, H, hd] → permute [H, T, hd]
//! scores = bmm(q, permute(k, [0, 2, 1])) · (1/sqrt(hd))          [H, T, T]
//! p      = softmax(mask(scores))                                 [H, T, T]
//! o      = bmm(p, v) → permute [1, 0, 2] → reshape [T, d] → @ Wo  [T, d]
//! ```
//!
//! Every step is an autograd node of F03/F06, so one `backward` from the output gives
//! the gradient of `x` and of all four projections.
//!
//! ## The causal mask is a buffer
//!
//! The `[max_seq, max_seq]` additive causal mask (`0` allowed, `-inf` blocked) is a
//! `Buffer` of the module: non-trainable state that travels with it, reported by
//! [`crate::nn::named_buffers`] and never by the optimizer's parameter list. A forward
//! pass over `T ≤ max_seq` positions uses its leading `[T, T]` block, broadcast over the
//! head axis by the `mask` node.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::{Layer, Linear, LinearConfig, Rope, RopeConfig};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::param::Buffer;
use crate::tensor::Tensor;

/// Configuration of a [`MultiHeadAttention`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionConfig {
    /// Model width (must be > 0 and divisible by `n_heads`).
    pub d_model: usize,
    /// Number of heads (must be > 0).
    pub n_heads: usize,
    /// Longest sequence the causal mask buffer covers (must be > 0).
    pub max_seq: usize,
}

impl AttentionConfig {
    /// A configuration.
    pub fn new(d_model: usize, n_heads: usize, max_seq: usize) -> AttentionConfig {
        AttentionConfig { d_model, n_heads, max_seq }
    }

    /// The head width.
    pub fn head_dim(&self) -> usize {
        if self.n_heads == 0 {
            0
        } else {
            self.d_model / self.n_heads
        }
    }

    /// Reject a zero width, a zero head count, a non-divisible pair, an odd head width
    /// (RoPE rotates pairs of channels) and a zero sequence length.
    pub fn validate(&self) -> Result<()> {
        if self.d_model == 0 {
            return Err(Error::Shape(
                "AttentionConfig: d_model must be > 0".to_string(),
            ));
        }
        if self.n_heads == 0 {
            return Err(Error::Shape(
                "AttentionConfig: n_heads must be > 0".to_string(),
            ));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(Error::Shape(format!(
                "AttentionConfig: d_model {} is not divisible by n_heads {}",
                self.d_model, self.n_heads
            )));
        }
        if self.head_dim() % 2 != 0 {
            return Err(Error::Shape(format!(
                "AttentionConfig: the head width {} must be even (RoPE rotates pairs)",
                self.head_dim()
            )));
        }
        if self.max_seq == 0 {
            return Err(Error::Shape(
                "AttentionConfig: max_seq must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Causal multi-head self-attention with rotary positions.
pub struct MultiHeadAttention {
    cfg: AttentionConfig,
    wq: Linear,
    wk: Linear,
    wv: Linear,
    wo: Linear,
    rope: Rope,
    mask: Buffer,
    mode: ModeCell,
}

impl MultiHeadAttention {
    /// Build the four projections, the RoPE tables and the causal mask buffer.
    ///
    /// The projections are bias-free `Linear` layers with deterministic initialisation
    /// derived from `seed` (each projection uses a distinct offset so the four matrices
    /// differ).
    pub fn new(cfg: AttentionConfig, seed: u64) -> Result<MultiHeadAttention> {
        cfg.validate()?;
        let lin = LinearConfig { in_features: cfg.d_model, out_features: cfg.d_model, bias: false };
        let wq = Linear::new(lin, seed)?;
        let wk = Linear::new(lin, seed.wrapping_add(0x9E37_79B9_7F4A_7C15))?;
        let wv = Linear::new(lin, seed.wrapping_add(0x3C6E_F372_FE94_F82B))?;
        let wo = Linear::new(lin, seed.wrapping_add(0xC2B2_AE3D_27D4_EB4F))?;
        let rope = Rope::new(RopeConfig::new(cfg.max_seq, cfg.head_dim()))?;
        let mask = Buffer::new(causal_mask_tensor(cfg.max_seq)?)?;
        Ok(MultiHeadAttention {
            cfg,
            wq,
            wk,
            wv,
            wo,
            rope,
            mask,
            mode: ModeCell::new(),
        })
    }

    /// The configuration.
    pub fn config(&self) -> AttentionConfig {
        self.cfg
    }

    /// The query projection.
    pub fn wq(&self) -> &Linear {
        &self.wq
    }

    /// The key projection.
    pub fn wk(&self) -> &Linear {
        &self.wk
    }

    /// The value projection.
    pub fn wv(&self) -> &Linear {
        &self.wv
    }

    /// The output projection.
    pub fn wo(&self) -> &Linear {
        &self.wo
    }

    /// The rotary position module.
    pub fn rope(&self) -> &Rope {
        &self.rope
    }

    /// The additive causal mask buffer (`[max_seq, max_seq]`).
    pub fn mask(&self) -> &Buffer {
        &self.mask
    }

    /// Number of trainable scalars (the four projections; the mask is a buffer).
    pub fn n_params(&self) -> Result<usize> {
        Ok(self.wq.n_params()? + self.wk.n_params()? + self.wv.n_params()? + self.wo.n_params()?)
    }

    /// The `[t, t]` leading block of the stored causal mask.
    fn mask_for(&self, t: usize) -> Result<Tensor<'static>> {
        if t > self.cfg.max_seq {
            return Err(Error::Shape(format!(
                "MultiHeadAttention: {t} positions exceed the {}-position mask buffer",
                self.cfg.max_seq
            )));
        }
        let src = self.mask.data()?;
        let mut out = vec![0f32; t * t];
        for i in 0..t {
            out[i * t..(i + 1) * t]
                .copy_from_slice(&src[i * self.cfg.max_seq..i * self.cfg.max_seq + t]);
        }
        Tensor::from_vec(Shape::new(vec![t, t]), out)
    }

    /// Run causal self-attention on `x: [T, d_model]`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let dims = x.shape().dims().to_vec();
        let t = match dims.as_slice() {
            [t, d] if *d == self.cfg.d_model => *t,
            _ => {
                return Err(Error::Shape(format!(
                    "MultiHeadAttention: expected a rank-2 input [T, {}], got {}",
                    self.cfg.d_model,
                    x.shape()
                )))
            }
        };
        if t == 0 {
            return Err(Error::Shape(
                "MultiHeadAttention: the input has no positions".to_string(),
            ));
        }
        let h = self.cfg.n_heads;
        let hd = self.cfg.head_dim();
        let d = self.cfg.d_model;

        let q = self.wq.forward_var(ctx, x)?;
        let k = self.wk.forward_var(ctx, x)?;
        let v = self.wv.forward_var(ctx, x)?;

        // RoPE on q and k: rows are `position * heads + head`, the legacy layout.
        let q3 = ctx.graph().reshape(&q, Shape::new(vec![t * h, hd]))?;
        let q3 = self.rope.apply(ctx, &q3, h)?;
        let q4 = ctx.graph().reshape(&q3, Shape::new(vec![t, h, hd]))?;
        let qh = ctx.graph().permute(&q4, &[1, 0, 2])?;

        let k3 = ctx.graph().reshape(&k, Shape::new(vec![t * h, hd]))?;
        let k3 = self.rope.apply(ctx, &k3, h)?;
        let k4 = ctx.graph().reshape(&k3, Shape::new(vec![t, h, hd]))?;
        let kh = ctx.graph().permute(&k4, &[1, 0, 2])?;
        let kh_t = ctx.graph().permute(&kh, &[0, 2, 1])?;

        let v4 = ctx.graph().reshape(&v, Shape::new(vec![t, h, hd]))?;
        let vh = ctx.graph().permute(&v4, &[1, 0, 2])?;

        let scores = ctx.graph().bmm(&qh, &kh_t)?;
        let scale = 1.0 / (hd as f32).sqrt();
        let scaled = ctx.graph().mul_scalar(&scores, scale)?;
        let mask = self.mask_for(t)?;
        let masked = ctx.graph().mask(&scaled, &mask)?;
        let p = ctx.graph().softmax(&masked)?;
        let o = ctx.graph().bmm(&p, &vh)?;

        let o2 = ctx.graph().permute(&o, &[1, 0, 2])?;
        let o3 = ctx.graph().reshape(&o2, Shape::new(vec![t, d]))?;
        self.wo.forward_var(ctx, &o3)
    }
}

/// The additive causal mask for `seq` positions: `0.0` where `j <= i`, `-inf` above.
fn causal_mask_tensor(seq: usize) -> Result<Tensor<'static>> {
    let mut out = vec![f32::NEG_INFINITY; seq * seq];
    for i in 0..seq {
        for j in 0..=i {
            out[i * seq + j] = 0.0;
        }
    }
    Tensor::from_vec(Shape::new(vec![seq, seq]), out)
}

impl std::fmt::Debug for MultiHeadAttention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "MultiHeadAttention(d_model={}, n_heads={}, max_seq={})",
            self.cfg.d_model, self.cfg.n_heads, self.cfg.max_seq
        )
    }
}

impl Module for MultiHeadAttention {
    fn module_type(&self) -> &'static str {
        "MultiHeadAttention"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("wq", self.wq.as_module())?;
        reg.submodule("wk", self.wk.as_module())?;
        reg.submodule("wv", self.wv.as_module())?;
        reg.submodule("wo", self.wo.as_module())?;
        reg.submodule("rope", &self.rope)?;
        reg.buffer("causal_mask", &self.mask)
    }
}

impl Layer for MultiHeadAttention {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        MultiHeadAttention::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
