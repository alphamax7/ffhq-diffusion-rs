//! `Sequential` — an ordered container of boxed layers.
//!
//! Children are registered as `"0"`, `"1"`, … (the index as a name), so the state paths
//! are `0.weight`, `1.weight`, … in the order the layers were pushed. That is the
//! deterministic depth-first order [`crate::nn::named_parameters`] reports and an
//! optimizer or checkpoint walks.
//!
//! The layers are `Box<dyn Layer>`, so a `Sequential` can hold layers of different kinds
//! as long as they all map `&Var` → `Var`. Trait upcasting is not stable on this
//! toolchain, so registration calls [`Layer::as_module`] on each child.

use crate::autograd::Var;
use crate::core::error::Result;
use crate::nn::layers::Layer;
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};

/// An ordered chain of layers: `x → L0 → L1 → …`.
pub struct Sequential {
    layers: Vec<Box<dyn Layer>>,
    mode: ModeCell,
}

impl Sequential {
    /// An empty chain. A forward pass through an empty chain returns the input
    /// unchanged (the identity), which is the same convention PyTorch uses.
    pub fn new() -> Sequential {
        Sequential { layers: Vec::new(), mode: ModeCell::new() }
    }

    /// Append a layer and return `self` for chaining.
    pub fn push(mut self, layer: Box<dyn Layer>) -> Sequential {
        self.layers.push(layer);
        self
    }

    /// The number of layers.
    pub fn len(&self) -> usize {
        self.layers.len()
    }

    /// True when the chain is empty.
    pub fn is_empty(&self) -> bool {
        self.layers.is_empty()
    }

    /// The layer at `index`, when it exists.
    pub fn get(&self, index: usize) -> Option<&dyn Layer> {
        self.layers.get(index).map(|l| l.as_ref())
    }
}

impl std::fmt::Debug for Sequential {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sequential({} layers)", self.layers.len())
    }
}

impl Default for Sequential {
    fn default() -> Sequential {
        Sequential::new()
    }
}

impl Module for Sequential {
    fn module_type(&self) -> &'static str {
        "Sequential"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        for (i, layer) in self.layers.iter().enumerate() {
            reg.submodule(&i.to_string(), layer.as_module())?;
        }
        Ok(())
    }
}

impl Layer for Sequential {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        if self.layers.is_empty() {
            // Identity: a fresh node over the same values, so the caller still gets a
            // value it owns (a `Var` cannot be cloned).
            return ctx.graph().detach(x);
        }
        let mut y = self.layers[0].forward_var(ctx, x)?;
        for layer in &self.layers[1..] {
            y = layer.forward_var(ctx, &y)?;
        }
        Ok(y)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}
