//! `Linear` — `y = x @ W` with an optional bias row.
//!
//! Shape contract:
//!
//! * `W` is `[in_features, out_features]` (the `[in, out]` layout the legacy
//!   `llm_model::lin_fwd` uses, so a legacy weight can be copied in without a
//!   transpose);
//! * `b`, when present, is `[out_features]`;
//! * `x` is `[rows, in_features]`, `y` is `[rows, out_features]`.
//!
//! The forward records `matmul` and (with a bias) `add_bias` on the graph, so the
//! gradient with respect to `x`, `W` and `b` comes from the tape.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::InitRng;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::param::Parameter;
use crate::tensor::Tensor;

/// Configuration of a [`Linear`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearConfig {
    /// Size of the input feature axis (must be > 0).
    pub in_features: usize,
    /// Size of the output feature axis (must be > 0).
    pub out_features: usize,
    /// Whether the layer owns a bias parameter.
    pub bias: bool,
}

impl LinearConfig {
    /// A biased linear layer configuration.
    pub fn new(in_features: usize, out_features: usize) -> LinearConfig {
        LinearConfig { in_features, out_features, bias: true }
    }

    /// Reject a zero dimension: a `[0, n]` weight has no meaning for a layer.
    pub fn validate(&self) -> Result<()> {
        if self.in_features == 0 {
            return Err(Error::Shape(
                "LinearConfig: in_features must be > 0".to_string(),
            ));
        }
        if self.out_features == 0 {
            return Err(Error::Shape(
                "LinearConfig: out_features must be > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// An affine layer `y = x @ W (+ b)`.
pub struct Linear {
    cfg: LinearConfig,
    weight: Parameter,
    bias: Option<Parameter>,
    mode: ModeCell,
}

impl Linear {
    /// Build a layer with deterministic initialisation from `seed`.
    ///
    /// The weight entries are uniform in `[-1/sqrt(in_features), 1/sqrt(in_features))`
    /// and the bias starts at zero. The same seed and configuration always give the
    /// same values.
    pub fn new(cfg: LinearConfig, seed: u64) -> Result<Linear> {
        cfg.validate()?;
        let mut rng = InitRng::new(seed);
        let scale = 1.0 / (cfg.in_features as f32).sqrt();
        let w = rng.vec(cfg.in_features * cfg.out_features, scale);
        let weight = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.in_features, cfg.out_features]),
            w,
        )?)?;
        let bias = if cfg.bias {
            Some(Parameter::new(Tensor::from_vec(
                Shape::new(vec![cfg.out_features]),
                vec![0.0; cfg.out_features],
            )?)?)
        } else {
            None
        };
        Ok(Linear { cfg, weight, bias, mode: ModeCell::new() })
    }

    /// Build a layer that *shares* an existing weight (weight tying).
    ///
    /// The handle is cloned, not copied: the two layers then name one parameter, so
    /// [`crate::nn::named_parameters`] reports it once and an optimizer updates it once.
    /// The weight must be a rank-2 host tensor; its shape defines the configuration.
    pub fn tied(weight: Parameter) -> Result<Linear> {
        let dims = weight.tensor()?.shape().dims().to_vec();
        let cfg = match dims.as_slice() {
            [i, o] => LinearConfig { in_features: *i, out_features: *o, bias: false },
            _ => {
                return Err(Error::Shape(format!(
                    "Linear::tied: the weight must be rank 2 [in, out], got {:?}",
                    dims
                )))
            }
        };
        cfg.validate()?;
        Ok(Linear { cfg, weight, bias: None, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> LinearConfig {
        self.cfg
    }

    /// The weight parameter (`[in_features, out_features]`).
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// The bias parameter, when the layer has one.
    pub fn bias(&self) -> Option<&Parameter> {
        self.bias.as_ref()
    }

    /// Number of trainable scalars in this layer (the weight plus an optional bias).
    pub fn n_params(&self) -> Result<usize> {
        let w = self.weight.numel()?;
        match &self.bias {
            Some(b) => Ok(w + b.numel()?),
            None => Ok(w),
        }
    }

    /// `y = x @ W (+ b)`. `x` must be rank 2 with `in_features` columns.
    pub fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        match x.shape().dims() {
            [_, cols] if *cols == self.cfg.in_features => {}
            _ => {
                return Err(Error::Shape(format!(
                    "Linear: expected a rank-2 input with {} columns, got {}",
                    self.cfg.in_features,
                    x.shape()
                )))
            }
        }
        let w = self.weight.as_graph_leaf(ctx.graph())?;
        let y = ctx.graph().matmul(x, &w)?;
        match &self.bias {
            Some(b) => {
                let bv = b.as_graph_leaf(ctx.graph())?;
                ctx.graph().add_bias(&y, &bv)
            }
            None => Ok(y),
        }
    }
}

impl std::fmt::Debug for Linear {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Linear(in={}, out={}, bias={})",
            self.cfg.in_features, self.cfg.out_features, self.cfg.bias
        )
    }
}

impl Module for Linear {
    fn module_type(&self) -> &'static str {
        "Linear"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)?;
        if let Some(b) = &self.bias {
            reg.parameter("bias", b)?;
        }
        Ok(())
    }
}

impl crate::nn::layers::Layer for Linear {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        Linear::forward_var(self, ctx, x)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
