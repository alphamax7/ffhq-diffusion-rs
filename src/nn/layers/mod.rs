//! L6.1 — the reusable layer set (F06).
//!
//! | file | contents |
//! | --- | --- |
//! | `linear.rs` | `LinearConfig`, `Linear` (optionally biased, optionally tied) |
//! | `embedding.rs` | `EmbeddingConfig`, `Embedding` (row gather, tieable weight) |
//! | `norm.rs` | `RmsNormConfig`, `RmsNorm`, `LayerNormConfig`, `LayerNorm` |
//! | `activation.rs` | `Silu` (parameterless) and `SwiGlu` (gate + up projections) |
//! | `rope.rs` | `RopeConfig`, `Rope` (rotary position tables as `Buffer`s) |
//! | `attention.rs` | `AttentionConfig`, `MultiHeadAttention` (causal, with RoPE) |
//! | `residual.rs` | `Residual<M>` — `x + M(x)` |
//! | `container.rs` | `Sequential` — an ordered container of boxed layers |
//!
//! ## What a layer is
//!
//! A layer is a [`Module`] that also implements [`Layer`]: a `Module` for its state
//! (parameters, buffers, children — registered exactly once with a stable local name)
//! and a `forward` that reads its parameters as graph leaves and records ordinary
//! autograd nodes. Nothing here keeps a hidden cache, a global, or a `static`: the
//! `Graph` is the only place an intermediate lives, and the graph releases it on
//! backward (F03).
//!
//! ## Why a second trait
//!
//! [`crate::nn::Forward`] carries associated types, so it is not object safe and cannot
//! be stored in a `Vec`. [`Layer`] fixes the input and output to `&Var`/`Var` — the one
//! signature every layer in this set has — which makes `dyn Layer` possible and lets
//! [`Sequential`] hold a heterogeneous list. A blanket impl gives every `Layer` the
//! `Forward` impl with `Input = Var`, `Output = Var`, so the F04 trait still applies.
//! (Trait upcasting from `dyn Layer` to `dyn Module` is not available on this
//! toolchain, so [`Layer::as_module`] does that coercion explicitly.)
//!
//! ## Contracts
//!
//! The full contract — shapes, error cases, parameter naming, weight tying, cache
//! ownership, and the parity evidence — is `docs/LAYERS_CONTRACT.md`.
//!
//! ## What this layer is not
//!
//! * no convolution, no group norm, no dropout, no pooling: the task's layer set is the
//!   one above, and a layer that nothing uses yet would be an untested claim;
//! * no device path: every parameter is a host tensor (F04), and the F05 functional
//!   layer's device dispatch is not reachable from `nn` (the L6 source rule allows
//!   `core`, `tensor`, `autograd` and `nn` only). Device-resident layers arrive with the
//!   backend split of F11 and the model migration of F12;
//! * no production model is switched to these layers: `unet`, `llm`, `llm_model`,
//!   `jepa` and `k2` keep their own plumbing until F12.

pub mod activation;
pub mod attention;
pub mod container;
pub mod embedding;
pub mod linear;
pub mod norm;
pub mod residual;
pub mod rope;

pub use activation::{Silu, SwiGlu};
pub use attention::{AttentionConfig, MultiHeadAttention};
pub use container::Sequential;
pub use embedding::{Embedding, EmbeddingConfig};
pub use linear::{Linear, LinearConfig};
pub use norm::{LayerNorm, LayerNormConfig, RmsNorm, RmsNormConfig};
pub use residual::Residual;
pub use rope::{Rope, RopeConfig};

use crate::autograd::Var;
use crate::core::error::Result;
use crate::nn::module::{Forward, ForwardCtx, Module};

/// A module that maps one tensor to one tensor.
///
/// Every layer of this set has the same input and output type (`&Var` → `Var`), so the
/// trait is object safe and a container can hold boxed layers of different kinds. The
/// input is passed by reference because a residual connection needs the input again
/// after the sub-layer has run, and a `Var` is deliberately not `Clone` (F03).
pub trait Layer: Module {
    /// Run the layer on `x`, recording into `ctx.graph()`.
    ///
    /// A shape or rank the layer cannot accept is an [`crate::core::error::Error::Shape`]
    /// — never a panic.
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var>;

    /// This layer as a `dyn Module`, for registering it as a child of a container.
    ///
    /// Trait upcasting (`&dyn Layer` → `&dyn Module`) is not stable on this toolchain, so
    /// each implementation returns `self` explicitly.
    fn as_module(&self) -> &dyn Module;
}

/// Every [`Layer`] is also a [`crate::nn::Forward`] with `Input = Var`, `Output = Var`.
impl<T: Layer + ?Sized> Forward for T {
    type Input = Var;
    type Output = Var;

    fn forward(&self, ctx: &mut ForwardCtx<'_>, input: Self::Input) -> Result<Self::Output> {
        self.forward_var(ctx, &input)
    }
}

/// A small deterministic 64-bit linear congruential generator for parameter init.
///
/// Deliberately not a `rand` dependency: the crate has none by design, and a fixed
/// sequence is what a reproducible test needs. It is only ever used at construction
/// time — no layer draws from it during a forward pass.
pub(crate) struct InitRng {
    state: u64,
}

impl InitRng {
    /// A generator seeded by `seed` (the same seed always gives the same sequence).
    pub(crate) fn new(seed: u64) -> InitRng {
        InitRng { state: seed.wrapping_mul(2) | 1 }
    }

    /// The next value in `[-1, 1)`.
    pub(crate) fn next_f32(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.state >> 33) as u32; // 31 random bits
        (bits as f32 / 2147483648.0) * 2.0 - 1.0
    }

    /// `n` values in `[-scale, scale)`.
    pub(crate) fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next_f32() * scale).collect()
    }
}
