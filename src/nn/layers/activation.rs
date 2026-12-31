//! `Silu` and `SwiGlu` — the two activations of this layer set.
//!
//! * [`Silu`] is parameterless: `y = x · sigmoid(x)` on any shape (it records the F03
//!   `silu` node).
//! * [`SwiGlu`] is the gated form the LLM uses: `y = silu(x @ W_gate) * (x @ W_up)`,
//!   with two [`Linear`] children of the same `[in, hidden]` shape. It is a module with
//!   two registered parameters (`gate.weight`, `up.weight`), no bias, and one `mul`
//!   node on the tape after the two `silu`/`matmul` chains.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::nn::layers::{Layer, Linear, LinearConfig};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};

/// The SiLU activation module (no state).
pub struct Silu {
    mode: ModeCell,
}

impl Silu {
    /// A SiLU module.
    pub fn new() -> Silu {
        Silu { mode: ModeCell::new() }
    }

    /// `y = x · sigmoid(x)`, elementwise, any shape.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        ctx.graph().silu(x)
    }
}

impl std::fmt::Debug for Silu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Silu")
    }
}

impl Default for Silu {
    fn default() -> Silu {
        Silu::new()
    }
}

impl Module for Silu {
    fn module_type(&self) -> &'static str {
        "Silu"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }
}

impl Layer for Silu {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        Silu::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}

/// `y = silu(x @ W_gate) * (x @ W_up)`.
pub struct SwiGlu {
    gate: Linear,
    up: Linear,
    mode: ModeCell,
}

impl SwiGlu {
    /// Build the gated activation: two bias-free [`Linear`] children with independent
    /// deterministic initialisation (`seed` for the gate, `seed` for the up projection is
    /// derived by offsetting, so the two matrices differ).
    pub fn new(in_features: usize, hidden: usize, seed: u64) -> Result<SwiGlu> {
        let cfg = LinearConfig { in_features, out_features: hidden, bias: false };
        let gate = Linear::new(cfg, seed)?;
        let up = Linear::new(cfg, seed.wrapping_add(0x9E37_79B9_7F4A_7C15))?;
        Ok(SwiGlu { gate, up, mode: ModeCell::new() })
    }

    /// The gate projection.
    pub fn gate(&self) -> &Linear {
        &self.gate
    }

    /// The up projection.
    pub fn up(&self) -> &Linear {
        &self.up
    }

    /// Number of trainable scalars (gate plus up).
    pub fn n_params(&self) -> Result<usize> {
        Ok(self.gate.n_params()? + self.up.n_params()?)
    }

    /// `silu(gate(x)) * up(x)`. `x` must be a rank-2 tensor with the configured width.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        if x.shape().rank() != 2 {
            return Err(Error::Shape(format!(
                "SwiGlu: expected a rank-2 input, got {}",
                x.shape()
            )));
        }
        let g = self.gate.forward_var(ctx, x)?;
        let g = ctx.graph().silu(&g)?;
        let u = self.up.forward_var(ctx, x)?;
        ctx.graph().mul(&g, &u)
    }
}

impl std::fmt::Debug for SwiGlu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "SwiGlu(gate={:?}, up={:?})", self.gate, self.up)
    }
}

impl Module for SwiGlu {
    fn module_type(&self) -> &'static str {
        "SwiGlu"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("gate", self.gate.as_module())?;
        reg.submodule("up", self.up.as_module())
    }
}

impl Layer for SwiGlu {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        SwiGlu::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
