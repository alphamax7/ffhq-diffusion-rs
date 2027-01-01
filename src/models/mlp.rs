//! The tiny MLP example: `y = silu(x W1 + b1) W2 + b2` built from framework layers.
//!
//! This is family 1 of F12 ("Tiny MLP example"). It is the smallest model that
//! exercises the whole framework — `Module`/`Parameter` state, the F06 layers, the F03
//! autograd tape, the F07 optimizer and the F10 checkpoint — and it is small enough
//! that an independent legacy implementation exists to compare against on identical
//! weights: [`crate::jepa::predictor::JepaPredictor`] is the same two-layer
//! `silu(x W1 + b1) W2 + b2` MLP written as flat host maths before the framework
//! existed. `tests/models_mlp.rs` is the parity evidence (forward, loss, gradients,
//! optimizer updates, checkpoint round-trip); the runnable example is
//! `examples/tiny_mlp.rs`.
//!
//! ## Shape contract
//!
//! * input `x`: rank 2, `[rows, in_dim]`, host tensor;
//! * hidden: `[rows, hidden_dim]`, `silu` applied elementwise;
//! * output `y`: rank 2, `[rows, out_dim]`.
//!
//! A rank or column count the model cannot accept is an [`crate::core::error::Error::Shape`],
//! never a panic.
//!
//! ## State
//!
//! The parameters are the two `Linear` layers, named by the F04 traversal:
//!
//! ```text
//! net.0.weight  [in_dim, hidden_dim]
//! net.0.bias    [hidden_dim]
//! net.2.weight  [hidden_dim, out_dim]
//! net.2.bias    [out_dim]
//! ```
//!
//! (`net.1` is the parameterless `Silu`.) That order is the *flat* parameter order of
//! [`TinyMlp::flat_parameters`] / [`TinyMlp::set_flat_parameters`], and it happens to
//! be the `w1, b1, w2, b2` order of the legacy `JepaPredictor::to_flat`, which is what
//! makes a weight-for-weight comparison a single call.
//!
//! Initialisation is deterministic: `Linear` seeds its weight uniformly in
//! `[-1/sqrt(fan_in), 1/sqrt(fan_in))` and zeroes the bias, layer 1 from `cfg.seed` and
//! layer 2 from `cfg.seed + 1`. The same config always gives the same model.
//!
//! Everything here is host (CPU) code — no device path, no `unsafe`, no global state,
//! no environment read, no panicking call.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::{named_parameters, Parameter};

/// The configuration of a [`TinyMlp`]: the dimensions and the init seed.
///
/// A config is an ordinary value, not learned state: it never appears in
/// `named_state`, and a checkpoint stores it in its `config` section (see
/// `examples/tiny_mlp.rs`).
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct MlpConfig {
    /// Input width (`x` has `in_dim` columns).
    pub in_dim: usize,
    /// Hidden width.
    pub hidden_dim: usize,
    /// Output width.
    pub out_dim: usize,
    /// Initialisation seed (layer 1 uses it, layer 2 uses `seed + 1`).
    pub seed: u64,
}

impl MlpConfig {
    /// A config with all four fields explicit.
    pub fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, seed: u64) -> MlpConfig {
        MlpConfig { in_dim, hidden_dim, out_dim, seed }
    }

    /// Reject a zero width: it would build an empty parameter and a meaningless model.
    pub fn validate(&self) -> Result<()> {
        if self.in_dim == 0 || self.hidden_dim == 0 || self.out_dim == 0 {
            return Err(Error::Shape(format!(
                "MlpConfig: every dimension must be >= 1, got in={} hidden={} out={}",
                self.in_dim, self.hidden_dim, self.out_dim
            )));
        }
        Ok(())
    }
}

/// A two-layer `silu(x W1 + b1) W2 + b2` MLP on framework layers.
///
/// The child modules are one `Sequential` named `net` holding `Linear`, `Silu`,
/// `Linear`; `Module::register` declares exactly that one child, so every traversal
/// (`nn::named_parameters`, `nn::named_state`, `nn::set_mode`) walks the model without
/// any per-model code.
pub struct TinyMlp {
    cfg: MlpConfig,
    net: Sequential,
    mode: ModeCell,
}

impl TinyMlp {
    /// Build the model from `cfg` with deterministic initialisation.
    pub fn new(cfg: MlpConfig) -> Result<TinyMlp> {
        cfg.validate()?;
        let first = Linear::new(LinearConfig::new(cfg.in_dim, cfg.hidden_dim), cfg.seed)?;
        let second = Linear::new(
            LinearConfig::new(cfg.hidden_dim, cfg.out_dim),
            cfg.seed.wrapping_add(1),
        )?;
        let net = Sequential::new()
            .push(Box::new(first))
            .push(Box::new(Silu::new()))
            .push(Box::new(second));
        Ok(TinyMlp { cfg, net, mode: ModeCell::new() })
    }

    /// The configuration this model was built from.
    pub fn config(&self) -> MlpConfig {
        self.cfg
    }

    /// The `Sequential` holding the layers (the model's single child module).
    pub fn net(&self) -> &Sequential {
        &self.net
    }

    /// The trainable parameters in the stable traversal order.
    pub fn parameters(&self) -> Result<Vec<(String, Parameter)>> {
        named_parameters(self)
    }

    /// The number of trainable scalars (`in*hidden + hidden + hidden*out + out`).
    pub fn n_params(&self) -> Result<usize> {
        let mut n = 0usize;
        for (_, p) in named_parameters(self)? {
            n = n
                .checked_add(p.numel()?)
                .ok_or_else(|| Error::Shape("TinyMlp: parameter count overflow".to_string()))?;
        }
        Ok(n)
    }

    /// All parameters concatenated in traversal order
    /// (`net.0.weight`, `net.0.bias`, `net.2.weight`, `net.2.bias`).
    pub fn flat_parameters(&self) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        for (_, p) in named_parameters(self)? {
            out.extend_from_slice(&p.data()?);
        }
        Ok(out)
    }

    /// Overwrite every parameter from one flat slice in the same order.
    ///
    /// A slice of the wrong length is an [`Error::Shape`] and writes nothing.
    pub fn set_flat_parameters(&self, flat: &[f32]) -> Result<()> {
        let named = named_parameters(self)?;
        let mut need = 0usize;
        for (_, p) in &named {
            need += p.numel()?;
        }
        if flat.len() != need {
            return Err(Error::Shape(format!(
                "TinyMlp::set_flat_parameters: {} values, the model has {need}",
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

    /// `y = silu(x W1 + b1) W2 + b2`, recording into `ctx.graph()`.
    ///
    /// `x` must be rank 2 with `in_dim` columns.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let dims = x.shape().dims().to_vec();
        match dims.as_slice() {
            [_, cols] if *cols == self.cfg.in_dim => self.net.forward_var(ctx, x),
            _ => Err(Error::Shape(format!(
                "TinyMlp: expected a rank-2 input [rows, {}], got {:?}",
                self.cfg.in_dim, dims
            ))),
        }
    }
}

impl std::fmt::Debug for TinyMlp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyMlp")
            .field("in_dim", &self.cfg.in_dim)
            .field("hidden_dim", &self.cfg.hidden_dim)
            .field("out_dim", &self.cfg.out_dim)
            .field("layers", &self.net.len())
            .finish()
    }
}

impl Module for TinyMlp {
    fn module_type(&self) -> &'static str {
        "TinyMlp"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("net", &self.net)
    }
}

impl Layer for TinyMlp {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        TinyMlp::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
