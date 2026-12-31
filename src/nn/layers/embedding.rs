//! `Embedding` — a lookup table of `[vocab, dim]` rows.
//!
//! Shape contract: `tokens` is a slice of row indices (`< vocab`), the output is
//! `[tokens.len(), dim]`. An out-of-range index is an
//! [`crate::core::error::Error::Shape`], never a panic and never a silent clamp.
//!
//! The input is a list of integers, not a differentiable tensor, so `Embedding` is a
//! [`Module`] but **not** a [`crate::nn::layers::Layer`]: there is no `&Var` to hand it.
//! Its weight is an ordinary `Parameter`, so the gradient of the gathered rows
//! accumulates into it through the `gather` node's scatter-add VJP.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::InitRng;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::param::Parameter;
use crate::tensor::Tensor;

/// Configuration of an [`Embedding`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbeddingConfig {
    /// Number of rows (must be > 0).
    pub vocab: usize,
    /// Row width (must be > 0).
    pub dim: usize,
}

impl EmbeddingConfig {
    /// A table configuration.
    pub fn new(vocab: usize, dim: usize) -> EmbeddingConfig {
        EmbeddingConfig { vocab, dim }
    }

    /// Reject a zero dimension.
    pub fn validate(&self) -> Result<()> {
        if self.vocab == 0 {
            return Err(Error::Shape("EmbeddingConfig: vocab must be > 0".to_string()));
        }
        if self.dim == 0 {
            return Err(Error::Shape("EmbeddingConfig: dim must be > 0".to_string()));
        }
        Ok(())
    }
}

/// A `[vocab, dim]` lookup table.
pub struct Embedding {
    cfg: EmbeddingConfig,
    weight: Parameter,
    mode: ModeCell,
}

impl Embedding {
    /// Build a table with deterministic initialisation from `seed`
    /// (uniform in `[-0.02, 0.02)`).
    pub fn new(cfg: EmbeddingConfig, seed: u64) -> Result<Embedding> {
        cfg.validate()?;
        let mut rng = InitRng::new(seed);
        let data = rng.vec(cfg.vocab * cfg.dim, 0.02);
        let weight =
            Parameter::new(Tensor::from_vec(Shape::new(vec![cfg.vocab, cfg.dim]), data)?)?;
        Ok(Embedding { cfg, weight, mode: ModeCell::new() })
    }

    /// The configuration.
    pub fn config(&self) -> EmbeddingConfig {
        self.cfg
    }

    /// The table parameter (`[vocab, dim]`).
    pub fn weight(&self) -> &Parameter {
        &self.weight
    }

    /// Number of trainable scalars in the table.
    pub fn n_params(&self) -> Result<usize> {
        self.weight.numel()
    }

    /// Gather the rows named by `tokens`: the result is `[tokens.len(), dim]`.
    pub fn forward_tokens(&self, ctx: &mut ForwardCtx<'_>, tokens: &[usize]) -> Result<Var> {
        if tokens.is_empty() {
            return Err(Error::Shape(
                "Embedding: the token list is empty; a forward pass needs at least one row"
                    .to_string(),
            ));
        }
        for &t in tokens {
            if t >= self.cfg.vocab {
                return Err(Error::Shape(format!(
                    "Embedding: token {t} is out of range for a vocabulary of {}",
                    self.cfg.vocab
                )));
            }
        }
        let w = self.weight.as_graph_leaf(ctx.graph())?;
        ctx.graph().gather(&w, tokens)
    }
}

impl std::fmt::Debug for Embedding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Embedding(vocab={}, dim={})", self.cfg.vocab, self.cfg.dim)
    }
}

impl Module for Embedding {
    fn module_type(&self) -> &'static str {
        "Embedding"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)
    }
}
