//! The state dict: named tensors with shape and dtype metadata.
//!
//! A [`StateDict`] is an *ordered* list of [`TensorEntry`] keyed by a stable name
//! (`layers.0.weight`, `optimizer.m.layers.0.weight`). Order is insertion order, which
//! for [`StateDict::from_module`] is exactly the depth-first traversal order of
//! [`crate::nn::named_state`], so the same module always yields the same file bytes.
//!
//! Every entry carries its **name**, **dtype** and **shape**; the shape is checked
//! against the element count on construction, so a dict can never hold a tensor whose
//! metadata disagrees with its data.
//!
//! Nothing here knows about files: the envelope lives in [`super::format`].

use crate::core::{DType, Error, Result, Shape};
use crate::nn::{named_state, Module};

/// The longest state name this format accepts, in bytes.
pub const MAX_NAME_LEN: usize = 1024;

/// Check a state name: non-empty, not absurdly long, no control characters.
pub fn validate_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::State("a state name must not be empty".to_string()));
    }
    if name.len() > MAX_NAME_LEN {
        return Err(Error::State(format!(
            "state name `{}…` is {} bytes; the limit is {MAX_NAME_LEN}",
            name.chars().take(32).collect::<String>(),
            name.len()
        )));
    }
    if name.chars().any(|c| c.is_control()) {
        return Err(Error::State(format!(
            "state name `{}` contains a control character",
            name.escape_debug()
        )));
    }
    Ok(())
}

/// One named tensor: its name, its dtype, its shape and its host elements.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorEntry {
    /// The stable key (`layers.0.weight`).
    pub name: String,
    /// The element type — `F32` is the only dtype this build has.
    pub dtype: DType,
    /// The shape the elements are laid out in (row-major, contiguous).
    pub shape: Shape,
    /// The host elements, in row-major order.
    pub data: Vec<f32>,
}

impl TensorEntry {
    /// Build an entry, checking the name and that `shape` and `data` agree.
    pub fn new(name: &str, shape: Shape, data: Vec<f32>) -> Result<TensorEntry> {
        validate_name(name)?;
        let n = shape.numel()?;
        if n != data.len() {
            return Err(Error::Shape(format!(
                "tensor `{name}`: shape {shape} needs {n} elements, {} given",
                data.len()
            )));
        }
        Ok(TensorEntry { name: name.to_string(), dtype: DType::F32, shape, data })
    }

    /// The number of elements (checked against the shape).
    pub fn numel(&self) -> Result<usize> {
        let n = self.shape.numel()?;
        if n != self.data.len() {
            return Err(Error::Shape(format!(
                "tensor `{}`: shape {} needs {n} elements, {} stored",
                self.name,
                self.shape,
                self.data.len()
            )));
        }
        Ok(n)
    }

    /// Check the entry's invariants (name, dtype, shape against data).
    pub fn validate(&self) -> Result<()> {
        validate_name(&self.name)?;
        if self.dtype != DType::F32 {
            return Err(Error::Dtype(format!(
                "tensor `{}`: dtype `{}` is not supported by this build",
                self.name, self.dtype
            )));
        }
        self.numel().map(|_| ())
    }
}

/// An ordered collection of named tensors.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StateDict {
    entries: Vec<TensorEntry>,
}

impl StateDict {
    /// An empty state dict.
    pub fn new() -> StateDict {
        StateDict { entries: Vec::new() }
    }

    /// Insert a tensor under `name`. A duplicate name, a bad name, or a shape that does
    /// not match the data is an error and leaves the dict unchanged.
    pub fn insert(&mut self, name: &str, shape: Shape, data: Vec<f32>) -> Result<()> {
        self.insert_entry(TensorEntry::new(name, shape, data)?)
    }

    /// Insert a prepared entry (validated first).
    pub fn insert_entry(&mut self, entry: TensorEntry) -> Result<()> {
        entry.validate()?;
        if self.contains(&entry.name) {
            return Err(Error::State(format!(
                "state `{}` is already in the dict",
                entry.name
            )));
        }
        self.entries.push(entry);
        Ok(())
    }

    /// Append every entry of `other`; a name already present is an error and nothing is
    /// appended.
    pub fn extend(&mut self, other: &StateDict) -> Result<()> {
        for e in other.entries() {
            if self.contains(&e.name) {
                return Err(Error::State(format!(
                    "state `{}` is already in the dict",
                    e.name
                )));
            }
        }
        for e in other.entries() {
            self.entries.push(e.clone());
        }
        Ok(())
    }

    /// The entry named `name`, if any.
    pub fn get(&self, name: &str) -> Option<&TensorEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// The entry named `name`, mutably, if any.
    pub fn get_mut(&mut self, name: &str) -> Option<&mut TensorEntry> {
        self.entries.iter_mut().find(|e| e.name == name)
    }

    /// Remove and return the entry named `name`.
    pub fn remove(&mut self, name: &str) -> Option<TensorEntry> {
        let i = self.entries.iter().position(|e| e.name == name)?;
        Some(self.entries.remove(i))
    }

    /// Is `name` in the dict?
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// How many tensors the dict holds.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when the dict holds no tensors.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The names, in insertion order.
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name.as_str()).collect()
    }

    /// Every entry, in insertion order.
    pub fn entries(&self) -> &[TensorEntry] {
        &self.entries
    }

    /// Take the entries.
    pub fn into_entries(self) -> Vec<TensorEntry> {
        self.entries
    }

    /// Total number of elements over all tensors (checked).
    pub fn total_elements(&self) -> Result<usize> {
        let mut total = 0usize;
        for e in &self.entries {
            total = total
                .checked_add(e.numel()?)
                .ok_or_else(|| Error::Shape("state dict element count overflow".to_string()))?;
        }
        Ok(total)
    }

    /// Check every entry and reject duplicate names.
    pub fn validate(&self) -> Result<()> {
        for (i, e) in self.entries.iter().enumerate() {
            e.validate()?;
            if self.entries[..i].iter().any(|p| p.name == e.name) {
                return Err(Error::State(format!(
                    "state `{}` appears more than once in the dict",
                    e.name
                )));
            }
        }
        Ok(())
    }

    /// Snapshot a module tree: every parameter and buffer under its stable name.
    ///
    /// The order is [`crate::nn::named_state`]'s depth-first order, and a tied parameter
    /// appears once per name (both entries carry the same values).
    pub fn from_module(root: &dyn Module) -> Result<StateDict> {
        let mut dict = StateDict::new();
        for (name, item) in named_state(root)? {
            dict.insert(&name, item.shape()?, item.data()?)?;
        }
        Ok(dict)
    }
}
