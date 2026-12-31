//! `Residual` — `y = x + M(x)`.
//!
//! A wrapper, not a layer of its own arithmetic: it registers its inner layer as the
//! child `inner` and adds the input to the inner layer's output with one `add` node.
//!
//! Because a `Var` is not `Clone`, the input is passed to the inner layer by reference
//! and then reused for the addition — that is why [`Layer::forward_var`] takes `&Var`.

use crate::autograd::Var;
use crate::core::error::Result;
use crate::nn::layers::Layer;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};

/// `y = x + M(x)` for an inner [`Layer`].
pub struct Residual<M: Layer> {
    inner: M,
    mode: ModeCell,
}

impl<M: Layer> Residual<M> {
    /// Wrap `inner` in a residual connection.
    pub fn new(inner: M) -> Residual<M> {
        Residual { inner, mode: ModeCell::new() }
    }

    /// The wrapped layer.
    pub fn inner(&self) -> &M {
        &self.inner
    }
}

impl<M: Layer> std::fmt::Debug for Residual<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Residual({})", self.inner.module_type())
    }
}

impl<M: Layer> Module for Residual<M> {
    fn module_type(&self) -> &'static str {
        "Residual"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("inner", self.inner.as_module())
    }
}

impl<M: Layer> Layer for Residual<M> {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let y = self.inner.forward_var(ctx, x)?;
        ctx.graph().add(x, &y)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
