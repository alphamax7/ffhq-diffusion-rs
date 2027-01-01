//! The JEPA predictor: `silu(x W1 + b1) W2 + b2` built from framework layers.
//!
//! This is family 3 of F12 ("JEPA predictor/loss"). It moves the legacy host
//! predictor `crate::jepa::predictor::JepaPredictor` onto the F06 layers (`Linear`,
//! `Silu`, `Sequential`) and the F04 `Module`/`Parameter` state, so the ordinary
//! framework path — `nn::named_parameters`, `optim::AdamW`, `checkpoint::Checkpoint` —
//! works on it without a per-model adapter.
//!
//! The legacy predictor stays in place and unchanged as the reference the parity tests
//! compare against (`tests/models_jepa.rs`). The loss half of the family lives in the
//! functional layer: `crate::functional::cosine_loss` / `cosine_loss_grad`, which
//! reproduce `crate::jepa::loss::cosine_loss` / `cosine_loss_grad` bit for bit.
//!
//! ## Shape contract
//!
//! * input `x`: rank 2, `[rows, d]`, host tensor;
//! * hidden: `[rows, hidden]`, `silu` applied elementwise;
//! * output `y`: rank 2, `[rows, d]` (`in_dim == out_dim == d`, the JEPA predictor
//!   maps a hidden state back into the same embedding space).
//!
//! A wrong rank or column count is an [`crate::core::error::Error::Shape`] naming the
//! model, never a panic.
//!
//! ## State
//!
//! The parameters are the two `Linear` layers, named by the F04 traversal:
//!
//! ```text
//! net.0.weight  [d, hidden]
//! net.0.bias    [hidden]
//! net.2.weight  [hidden, d]
//! net.2.bias    [d]
//! ```
//!
//! (`net.1` is the parameterless `Silu`.) That order is the flat parameter order of
//! [`JepaPredictor::flat_parameters`] / [`JepaPredictor::set_flat_parameters`], and it
//! is the `w1, b1, w2, b2` order of the legacy `JepaPredictor::to_flat`, so a
//! weight-for-weight comparison is a single call.
//!
//! Everything here is host (CPU) code — no device path, no `unsafe`, no global state,
//! no environment read, no panicking call.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::{named_parameters, Parameter};

/// The configuration of a [`JepaPredictor`]: the embedding width, the hidden width and
/// the init seed.
///
/// A config is an ordinary value, not learned state: it never appears in
/// `named_state`.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub struct JepaPredictorConfig {
    /// Embedding width `d` (the predictor's input and output width).
    pub d: usize,
    /// Hidden width.
    pub hidden: usize,
    /// Initialisation seed (layer 1 uses it, layer 2 uses `seed + 1`).
    pub seed: u64,
}

impl JepaPredictorConfig {
    /// A config with all three fields explicit.
    pub fn new(d: usize, hidden: usize, seed: u64) -> JepaPredictorConfig {
        JepaPredictorConfig { d, hidden, seed }
    }

    /// Reject a zero width: it would build an empty parameter and a meaningless model.
    pub fn validate(&self) -> Result<()> {
        if self.d == 0 || self.hidden == 0 {
            return Err(Error::Shape(format!(
                "JepaPredictorConfig: every dimension must be >= 1, got d={} hidden={}",
                self.d, self.hidden
            )));
        }
        Ok(())
    }
}

/// The JEPA predictor `silu(x W1 + b1) W2 + b2` on framework layers.
///
/// The child module is one `Sequential` named `net` holding `Linear`, `Silu`,
/// `Linear`; `Module::register` declares exactly that one child, so every traversal
/// walks the model without any per-model code.
pub struct JepaPredictor {
    cfg: JepaPredictorConfig,
    net: Sequential,
    mode: ModeCell,
}

impl JepaPredictor {
    /// Build the model from `cfg` with deterministic initialisation.
    pub fn new(cfg: JepaPredictorConfig) -> Result<JepaPredictor> {
        cfg.validate()?;
        let first = Linear::new(LinearConfig::new(cfg.d, cfg.hidden), cfg.seed)?;
        let second = Linear::new(
            LinearConfig::new(cfg.hidden, cfg.d),
            cfg.seed.wrapping_add(1),
        )?;
        let net = Sequential::new()
            .push(Box::new(first))
            .push(Box::new(Silu::new()))
            .push(Box::new(second));
        Ok(JepaPredictor { cfg, net, mode: ModeCell::new() })
    }

    /// The configuration this model was built from.
    pub fn config(&self) -> JepaPredictorConfig {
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

    /// The number of trainable scalars (`d*hidden + hidden + hidden*d + d`).
    pub fn n_params(&self) -> Result<usize> {
        let mut n = 0usize;
        for (_, p) in named_parameters(self)? {
            n = n
                .checked_add(p.numel()?)
                .ok_or_else(|| Error::Shape("JepaPredictor: parameter count overflow".to_string()))?;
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
                "JepaPredictor::set_flat_parameters: {} values, the model has {need}",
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
    /// `x` must be rank 2 with `d` columns.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let dims = x.shape().dims().to_vec();
        match dims.as_slice() {
            [_, cols] if *cols == self.cfg.d => self.net.forward_var(ctx, x),
            _ => Err(Error::Shape(format!(
                "JepaPredictor: expected a rank-2 input [rows, {}], got {:?}",
                self.cfg.d, dims
            ))),
        }
    }
}

impl std::fmt::Debug for JepaPredictor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JepaPredictor")
            .field("d", &self.cfg.d)
            .field("hidden", &self.cfg.hidden)
            .field("layers", &self.net.len())
            .finish()
    }
}

impl Module for JepaPredictor {
    fn module_type(&self) -> &'static str {
        "JepaPredictor"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("net", &self.net)
    }
}

impl Layer for JepaPredictor {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        JepaPredictor::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
