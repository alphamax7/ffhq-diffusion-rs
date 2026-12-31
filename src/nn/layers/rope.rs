//! `Rope` — rotary position embedding with explicit cos/sin tables.
//!
//! Layout (the same one the legacy `llm::rope_tables` / `rope_fwd` pair uses): for row
//! `r` and pair index `i < head_dim/2` with `c = cos[r, i]`, `s = sin[r, i]`,
//!
//! ```text
//! y[r, i]            = x[r, i]        · c − x[r, i + half] · s
//! y[r, i + half]     = x[r, i]        · s + x[r, i + half] · c
//! ```
//!
//! The tables are `Buffer`s of shape `[max_seq, head_dim/2]` built once at construction:
//! they are non-trainable state that travels with the module, never a per-call
//! recomputation.
//!
//! ## Cache ownership
//!
//! The graph node keeps only what the backward pass needs: `cos` and `sin` for the rows
//! that were actually used, plus the node's own shape. A row table for `[rows, half]` is
//! materialised per forward call from the stored `[max_seq, half]` buffer (rows of the
//! same position are repeated once per head, exactly as the legacy forward does), so the
//! allocation is proportional to the activation and is bounded by `max_seq * heads * half`
//! floats. The F11 device path will index the stored table directly instead.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::param::Buffer;
use crate::tensor::Tensor;

/// Configuration of a [`Rope`] module.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeConfig {
    /// The largest number of positions the tables cover (must be > 0).
    pub max_seq: usize,
    /// The head width the tables are built for (must be > 0 and even).
    pub head_dim: usize,
    /// The RoPE frequency base (must be finite and > 1).
    pub base: f32,
}

impl RopeConfig {
    /// A configuration with the usual `base = 10000.0`.
    pub fn new(max_seq: usize, head_dim: usize) -> RopeConfig {
        RopeConfig { max_seq, head_dim, base: 10000.0 }
    }

    /// Reject a zero or odd head width, a zero sequence length, or a bad base.
    pub fn validate(&self) -> Result<()> {
        if self.max_seq == 0 {
            return Err(Error::Shape("RopeConfig: max_seq must be > 0".to_string()));
        }
        if self.head_dim == 0 {
            return Err(Error::Shape("RopeConfig: head_dim must be > 0".to_string()));
        }
        if self.head_dim % 2 != 0 {
            return Err(Error::Shape(format!(
                "RopeConfig: head_dim must be even (the rotation pairs entries), got {}",
                self.head_dim
            )));
        }
        if !(self.base.is_finite() && self.base > 1.0) {
            return Err(Error::Shape(format!(
                "RopeConfig: base must be finite and > 1, got {}",
                self.base
            )));
        }
        Ok(())
    }
}

/// The rotary position embedding module.
pub struct Rope {
    cfg: RopeConfig,
    cos: Buffer,
    sin: Buffer,
    mode: ModeCell,
}

impl Rope {
    /// Build the tables for positions `0..max_seq`.
    pub fn new(cfg: RopeConfig) -> Result<Rope> {
        cfg.validate()?;
        let half = cfg.head_dim / 2;
        let mut cos = vec![0f32; cfg.max_seq * half];
        let mut sin = vec![0f32; cfg.max_seq * half];
        for p in 0..cfg.max_seq {
            for i in 0..half {
                let freq = cfg.base.powf(-(2.0 * i as f32) / cfg.head_dim as f32);
                let ang = p as f32 * freq;
                cos[p * half + i] = ang.cos();
                sin[p * half + i] = ang.sin();
            }
        }
        let shape = Shape::new(vec![cfg.max_seq, half]);
        let cos = Buffer::new(Tensor::from_vec(shape.clone(), cos)?)?;
        let sin = Buffer::new(Tensor::from_vec(shape, sin)?)?;
        Ok(Rope { cfg, cos, sin, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> RopeConfig {
        self.cfg
    }

    /// The cosine table (`[max_seq, head_dim/2]`).
    pub fn cos(&self) -> &Buffer {
        &self.cos
    }

    /// The sine table (`[max_seq, head_dim/2]`).
    pub fn sin(&self) -> &Buffer {
        &self.sin
    }

    /// Rotate `x`, which is laid out `[rows, head_dim]` with `rows = positions · heads`
    /// and row `r` belonging to position `r / n_heads`.
    ///
    /// Errors: a non-rank-2 input, a width that is not `head_dim`, a row count that is
    /// not a multiple of `n_heads`, or a position count above `max_seq`.
    pub fn apply(&self, ctx: &mut ForwardCtx<'_>, x: &Var, n_heads: usize) -> Result<Var> {
        if n_heads == 0 {
            return Err(Error::Shape("Rope: n_heads must be > 0".to_string()));
        }
        let dims = x.shape().dims().to_vec();
        let (rows, d) = match dims.as_slice() {
            [r, c] => (*r, *c),
            _ => {
                return Err(Error::Shape(format!(
                    "Rope: expected a rank-2 input [positions*heads, head_dim], got {}",
                    x.shape()
                )))
            }
        };
        if d != self.cfg.head_dim {
            return Err(Error::Shape(format!(
                "Rope: the input width must be {}, got {d}",
                self.cfg.head_dim
            )));
        }
        if rows % n_heads != 0 {
            return Err(Error::Shape(format!(
                "Rope: {rows} rows is not a multiple of {n_heads} heads"
            )));
        }
        let positions = rows / n_heads;
        if positions > self.cfg.max_seq {
            return Err(Error::Shape(format!(
                "Rope: {positions} positions exceed the {}-position table",
                self.cfg.max_seq
            )));
        }
        let half = self.cfg.head_dim / 2;
        let cos_src = self.cos.data()?;
        let sin_src = self.sin.data()?;
        let mut cos = vec![0f32; rows * half];
        let mut sin = vec![0f32; rows * half];
        for r in 0..rows {
            let p = r / n_heads;
            cos[r * half..(r + 1) * half].copy_from_slice(&cos_src[p * half..(p + 1) * half]);
            sin[r * half..(r + 1) * half].copy_from_slice(&sin_src[p * half..(p + 1) * half]);
        }
        let shape = Shape::new(vec![rows, half]);
        let cos_t = Tensor::from_vec(shape.clone(), cos)?;
        let sin_t = Tensor::from_vec(shape, sin)?;
        ctx.graph().rope(x, &cos_t, &sin_t)
    }
}

impl std::fmt::Debug for Rope {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Rope(max_seq={}, head_dim={}, base={})",
            self.cfg.max_seq, self.cfg.head_dim, self.cfg.base
        )
    }
}

impl Module for Rope {
    fn module_type(&self) -> &'static str {
        "Rope"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.buffer("cos", &self.cos)?;
        reg.buffer("sin", &self.sin)
    }
}
