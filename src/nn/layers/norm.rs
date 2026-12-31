//! `RmsNorm` and `LayerNorm` — the two normalisation variants the framework implements.
//!
//! Both normalise over the **last** axis of the input and are affine in that axis:
//!
//! * `RmsNorm`: `y = x · rsqrt(mean(x²) + eps) · w` — one weight, no bias, no mean
//!   subtraction;
//! * `LayerNorm`: `x̂ = (x − μ) · rsqrt(σ² + eps)`, `y = x̂ · w + b` — weight and bias.
//!
//! (`GroupNorm` is not here: it is a convolution-network op that no layer in this set
//! uses; it stays in the F05 functional layer, which is where the diffusion path reads
//! it.)
//!
//! The forward records one `rms_norm` / `layer_norm` node, which saves the input and the
//! affine parameters for the backward pass. The `eps` is a construction-time constant of
//! the layer and is saved with the node, so the backward pass uses exactly the forward
//! pass's value.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::Layer;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::param::Parameter;
use crate::tensor::Tensor;

/// Configuration of an [`RmsNorm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsNormConfig {
    /// Width of the normalised (last) axis (must be > 0).
    pub dim: usize,
    /// The epsilon added to the mean square (must be finite and >= 0).
    pub eps: f32,
}

impl RmsNormConfig {
    /// A configuration with the usual `eps = 1e-5`.
    pub fn new(dim: usize) -> RmsNormConfig {
        RmsNormConfig { dim, eps: 1e-5 }
    }

    /// Reject a zero dimension or a negative / non-finite epsilon.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return Err(Error::Shape("RmsNormConfig: dim must be > 0".to_string()));
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return Err(Error::Shape(format!(
                "RmsNormConfig: eps must be finite and >= 0, got {}",
                self.eps
            )));
        }
        Ok(())
    }
}

/// `y = x · rsqrt(mean(x²) + eps) · w` over the last axis.
pub struct RmsNorm {
    cfg: RmsNormConfig,
    weight: Parameter,
    mode: ModeCell,
}

impl RmsNorm {
    /// Build the layer with a weight of all ones.
    pub fn new(cfg: RmsNormConfig) -> Result<RmsNorm> {
        cfg.validate()?;
        let weight = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.dim]),
            vec![1.0; cfg.dim],
        )?)?;
        Ok(RmsNorm { cfg, weight, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> RmsNormConfig {
        self.cfg
    }

    /// The affine weight (`[dim]`).
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// Number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        self.weight.numel()
    }

    /// Normalise the last axis of `x`. The last axis must be `dim`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let last = match x.shape().dims().last() {
            Some(v) => *v,
            None => {
                return Err(Error::Shape(
                    "RmsNorm: the input must have rank >= 1, got a scalar".to_string(),
                ))
            }
        };
        if last != self.cfg.dim {
            return Err(Error::Shape(format!(
                "RmsNorm: the last axis of {} must be {}, got {last}",
                x.shape(),
                self.cfg.dim
            )));
        }
        let w = self.weight.as_graph_leaf(ctx.graph())?;
        ctx.graph().rms_norm(x, &w, self.cfg.eps)
    }
}

impl std::fmt::Debug for RmsNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RmsNorm(dim={}, eps={})", self.cfg.dim, self.cfg.eps)
    }
}

impl Module for RmsNorm {
    fn module_type(&self) -> &'static str {
        "RmsNorm"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)
    }
}

impl Layer for RmsNorm {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        RmsNorm::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}

/// Configuration of a [`LayerNorm`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerNormConfig {
    /// Width of the normalised (last) axis (must be > 0).
    pub dim: usize,
    /// The epsilon added to the variance (must be finite and >= 0).
    pub eps: f32,
}

impl LayerNormConfig {
    /// A configuration with the usual `eps = 1e-5`.
    pub fn new(dim: usize) -> LayerNormConfig {
        LayerNormConfig { dim, eps: 1e-5 }
    }

    /// Reject a zero dimension or a negative / non-finite epsilon.
    pub fn validate(&self) -> Result<()> {
        if self.dim == 0 {
            return Err(Error::Shape("LayerNormConfig: dim must be > 0".to_string()));
        }
        if !(self.eps.is_finite() && self.eps >= 0.0) {
            return Err(Error::Shape(format!(
                "LayerNormConfig: eps must be finite and >= 0, got {}",
                self.eps
            )));
        }
        Ok(())
    }
}

/// `y = (x − μ) · rsqrt(σ² + eps) · w + b` over the last axis.
pub struct LayerNorm {
    cfg: LayerNormConfig,
    weight: Parameter,
    bias: Parameter,
    mode: ModeCell,
}

impl LayerNorm {
    /// Build the layer with a weight of all ones and a bias of all zeros.
    pub fn new(cfg: LayerNormConfig) -> Result<LayerNorm> {
        cfg.validate()?;
        let weight = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.dim]),
            vec![1.0; cfg.dim],
        )?)?;
        let bias = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.dim]),
            vec![0.0; cfg.dim],
        )?)?;
        Ok(LayerNorm { cfg, weight, bias, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> LayerNormConfig {
        self.cfg
    }

    /// The affine weight (`[dim]`).
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// The affine bias (`[dim]`).
    pub fn bias(&self) -> &Parameter {
        &self.bias
    }

    /// Number of trainable scalars (weight plus bias).
    pub fn n_params(&self) -> Result<usize> {
        Ok(self.weight.numel()? + self.bias.numel()?)
    }

    /// Normalise the last axis of `x`. The last axis must be `dim`.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let last = match x.shape().dims().last() {
            Some(v) => *v,
            None => {
                return Err(Error::Shape(
                    "LayerNorm: the input must have rank >= 1, got a scalar".to_string(),
                ))
            }
        };
        if last != self.cfg.dim {
            return Err(Error::Shape(format!(
                "LayerNorm: the last axis of {} must be {}, got {last}",
                x.shape(),
                self.cfg.dim
            )));
        }
        let w = self.weight.as_graph_leaf(ctx.graph())?;
        let b = self.bias.as_graph_leaf(ctx.graph())?;
        ctx.graph().layer_norm(x, &w, &b, self.cfg.eps)
    }
}

impl std::fmt::Debug for LayerNorm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LayerNorm(dim={}, eps={})", self.cfg.dim, self.cfg.eps)
    }
}

impl Module for LayerNorm {
    fn module_type(&self) -> &'static str {
        "LayerNorm"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)?;
        reg.parameter("bias", &self.bias)
    }
}

impl Layer for LayerNorm {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        LayerNorm::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
