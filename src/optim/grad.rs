//! Named gradients: the buffer an optimizer reads and the caller accumulates into.
//!
//! A [`Gradients`] is a *host* map from a stable parameter name to one gradient vector.
//! It is deliberately a plain value — no global, no registry, no thread-local — so two
//! training runs can never see each other's gradients.
//!
//! ## Where a gradient comes from
//!
//! [`Gradients::from_graph`] reads the gradient of every leaf a [`Parameter`] produced.
//! A parameter's [`Parameter::as_graph_leaf`] tags its leaf with [`Parameter::id`] (F07),
//! so the collection needs no cooperation from the layer that called it: a `Linear`, an
//! `Embedding` or a hand-assembled computation all work unchanged. A parameter used
//! twice in one forward pass produces two leaves; their gradients are **summed**, which
//! is the ordinary "one weight, several uses" accumulation rule.
//!
//! ## Accumulation and zeroing
//!
//! [`Gradients::add`] accumulates: adding the same name twice adds the values
//! elementwise (after a shape check). That is how micro-batching works —
//!
//! ```text
//! grads.clear();                       // zero_grad for the whole batch
//! for micro in batch.chunks(4) {
//!     let g = Gradients::from_graph(&graph, &named)?;
//!     grads.accumulate(&g)?;           // sum the micro-batch gradients
//! }
//! optim.step(&named, &grads)?;
//! ```
//!
//! [`Gradients::zero`] keeps the keys and zeroes the values, [`Gradients::clear`] drops
//! the entries entirely. An optimizer's `zero_grad` is `Gradients::zero`.

use crate::autograd::{Graph, Op};
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::Parameter;

/// One named gradient: the optimizer's state key, the shape it must have and the values.
#[derive(Clone, Debug, PartialEq)]
pub struct GradEntry {
    /// The parameter name (`named_parameters` order, e.g. `0.weight`).
    pub name: String,
    /// The shape the gradient has (it must equal the parameter's shape).
    pub shape: Shape,
    /// The host elements, in row-major order.
    pub data: Vec<f32>,
}

impl GradEntry {
    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.data.len()
    }
}

/// The gradients of one step, keyed by parameter name and sorted by that name.
///
/// Sorted, so iteration is deterministic no matter in which order the entries were
/// added (an optimizer that walks it produces the same arithmetic every run).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gradients {
    entries: Vec<GradEntry>,
}

impl Gradients {
    /// An empty gradient buffer.
    pub fn new() -> Gradients {
        Gradients { entries: Vec::new() }
    }

    /// The gradient of every parameter that received one, read out of `graph`.
    ///
    /// For each `(name, parameter)` of `params` (the list
    /// [`crate::nn::named_parameters`] returns), every leaf of `graph` tagged with
    /// [`Parameter::id`] is found and its gradient is summed. A parameter with no leaf
    /// in the graph, a frozen parameter, and a leaf that no gradient reached are simply
    /// absent from the result — the optimizer's missing-gradient policy decides what
    /// that means (see [`crate::optim::MissingGradPolicy`]).
    ///
    /// An [`Error::Shape`] when two leaves of one parameter disagree on their shape.
    pub fn from_graph(graph: &Graph, params: &[(String, Parameter)]) -> Result<Gradients> {
        let mut out = Gradients::new();
        for (name, param) in params {
            let id = param.id();
            let mut shape: Option<Shape> = None;
            let mut acc: Vec<f32> = Vec::new();
            for node_id in 0..graph.len() {
                let node = match graph.node(node_id) {
                    Some(n) => n,
                    None => continue,
                };
                if node.op() != Op::Leaf || node.tag() != Some(id) {
                    continue;
                }
                let grad = match graph.grad_at(node_id) {
                    Some(g) => g,
                    None => continue,
                };
                let data = grad.host_data()?;
                let s = grad.shape().clone();
                match &shape {
                    None => {
                        shape = Some(s);
                        acc = data.to_vec();
                    }
                    Some(prev) if *prev == s => {
                        for (a, b) in acc.iter_mut().zip(data.iter()) {
                            *a += *b;
                        }
                    }
                    Some(prev) => {
                        return Err(Error::Shape(format!(
                            "Gradients::from_graph: parameter `{name}` produced leaves of \
                             shape {prev} and {s}"
                        )))
                    }
                }
            }
            if let Some(s) = shape {
                out.add(name, s, &acc)?;
            }
        }
        Ok(out)
    }

    /// Add `data` for `name`, accumulating when the name is already present.
    ///
    /// The first call for a name creates the entry; every later call adds elementwise
    /// after checking that the shape matches (an [`Error::Shape`] otherwise). The entry
    /// count of `data` must equal `shape.numel()`.
    pub fn add(&mut self, name: &str, shape: Shape, data: &[f32]) -> Result<()> {
        let numel = shape.numel()?;
        if data.len() != numel {
            return Err(Error::Shape(format!(
                "Gradients::add: `{name}` has shape {shape} ({numel} elements) but {} values were given",
                data.len()
            )));
        }
        match self.entries.iter_mut().find(|e| e.name == name) {
            Some(entry) => {
                if entry.shape != shape {
                    return Err(Error::Shape(format!(
                        "Gradients::add: `{name}` was recorded with shape {} and now with {shape}",
                        entry.shape
                    )));
                }
                for (a, b) in entry.data.iter_mut().zip(data.iter()) {
                    *a += *b;
                }
            }
            None => {
                let pos = self
                    .entries
                    .iter()
                    .position(|e| e.name.as_str() > name)
                    .unwrap_or(self.entries.len());
                self.entries.insert(
                    pos,
                    GradEntry { name: name.to_string(), shape, data: data.to_vec() },
                );
            }
        }
        Ok(())
    }

    /// Add every entry of `other` into `self` (elementwise, shape-checked).
    pub fn accumulate(&mut self, other: &Gradients) -> Result<()> {
        for entry in other.iter() {
            self.add(&entry.name, entry.shape.clone(), &entry.data)?;
        }
        Ok(())
    }

    /// Zero every value, keeping the keys and their shapes.
    ///
    /// This is `zero_grad`: the next accumulation starts from zero for every parameter
    /// that already had a gradient.
    pub fn zero(&mut self) {
        for entry in self.entries.iter_mut() {
            for v in entry.data.iter_mut() {
                *v = 0.0;
            }
        }
    }

    /// Drop every entry (the buffer forgets which parameters had a gradient).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Drop the entry of `name`; returns whether it was there.
    pub fn remove(&mut self, name: &str) -> bool {
        match self.entries.iter().position(|e| e.name == name) {
            Some(i) => {
                self.entries.remove(i);
                true
            }
            None => false,
        }
    }

    /// The gradient of `name`, when present.
    pub fn get(&self, name: &str) -> Option<&[f32]> {
        self.entries.iter().find(|e| e.name == name).map(|e| e.data.as_slice())
    }

    /// The whole entry of `name`, when present.
    pub fn get_entry(&self, name: &str) -> Option<&GradEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Whether `name` has a gradient.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// The number of parameters with a gradient.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no parameter has a gradient.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The parameter names, in sorted order.
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name.as_str()).collect()
    }

    /// The total number of gradient values.
    pub fn numel(&self) -> usize {
        self.entries.iter().map(|e| e.data.len()).sum()
    }

    /// Every entry, sorted by name.
    pub fn iter(&self) -> std::slice::Iter<'_, GradEntry> {
        self.entries.iter()
    }

    /// Every entry, mutable (used by clipping to scale in place).
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, GradEntry> {
        self.entries.iter_mut()
    }

    /// The names whose gradient holds a non-finite value (`NaN` or an infinity).
    ///
    /// The optimizer's [`crate::optim::NonFinitePolicy`] decides what to do about them;
    /// this is the detection, in sorted name order.
    pub fn non_finite(&self) -> Vec<String> {
        self.entries
            .iter()
            .filter(|e| e.data.iter().any(|v| !v.is_finite()))
            .map(|e| e.name.clone())
            .collect()
    }

    /// True when every value of every entry is finite (an empty buffer is finite).
    pub fn all_finite(&self) -> bool {
        self.entries.iter().all(|e| e.data.iter().all(|v| v.is_finite()))
    }
}
