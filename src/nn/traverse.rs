//! Recursive named traversal over a module tree.
//!
//! Every function here is driven by [`Module::register`] and nothing else: the order is
//! depth-first, pre-order, in registration order, so the same tree always yields the
//! same names in the same order (optimizer and checkpoint determinism).
//!
//! | function | what it yields |
//! | --- | --- |
//! | [`named_state`] | every parameter and buffer, one entry per **name** (tied weights appear once per name) |
//! | [`named_parameters`] | each parameter once, under its first name — the optimizer list |
//! | [`named_buffers`] | each buffer once, under its first name |
//! | [`named_modules`] | the root (`""`) and every submodule, pre-order |
//! | [`tied_parameters`] | parameters registered under more than one name |
//!
//! See `docs/MODULE_CONTRACT.md` §4–§5.

use crate::core::{Error, Result, Shape};
use crate::nn::module::{Entry, Mode, Module, Registrar};
use crate::nn::param::{Buffer, Parameter};

/// One entry of a module's state, as reported by [`named_state`].
pub enum StateItem {
    /// Trainable state.
    Parameter(Parameter),
    /// Non-trainable state.
    Buffer(Buffer),
}

impl StateItem {
    /// `"parameter"` or `"buffer"`.
    pub fn kind(&self) -> &'static str {
        match self {
            StateItem::Parameter(_) => "parameter",
            StateItem::Buffer(_) => "buffer",
        }
    }

    /// True for a parameter, false for a buffer.
    pub fn is_parameter(&self) -> bool {
        matches!(self, StateItem::Parameter(_))
    }

    /// The tensor's shape.
    pub fn shape(&self) -> Result<Shape> {
        match self {
            StateItem::Parameter(p) => p.shape(),
            StateItem::Buffer(b) => b.shape(),
        }
    }

    /// A copy of the tensor's host elements.
    pub fn data(&self) -> Result<Vec<f32>> {
        match self {
            StateItem::Parameter(p) => p.data(),
            StateItem::Buffer(b) => b.data(),
        }
    }

    /// The parameter handle, when this is a parameter.
    pub fn parameter(&self) -> Option<&Parameter> {
        match self {
            StateItem::Parameter(p) => Some(p),
            StateItem::Buffer(_) => None,
        }
    }

    /// The buffer handle, when this is a buffer.
    pub fn buffer(&self) -> Option<&Buffer> {
        match self {
            StateItem::Buffer(b) => Some(b),
            StateItem::Parameter(_) => None,
        }
    }

    /// A stable identity for the underlying tensor (equal for tied handles).
    pub fn id(&self) -> usize {
        match self {
            StateItem::Parameter(p) => p.id(),
            StateItem::Buffer(b) => b.id(),
        }
    }

    fn write(&self, data: &[f32], path: &str) -> Result<()> {
        let n = self.shape()?.numel()?;
        if n != data.len() {
            return Err(Error::Shape(format!(
                "state `{path}`: {} elements expected, {} given",
                n,
                data.len()
            )));
        }
        match self {
            StateItem::Parameter(p) => p.copy_from_slice(data),
            StateItem::Buffer(b) => b.copy_from_slice(data),
        }
    }
}

impl std::fmt::Debug for StateItem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            StateItem::Parameter(p) => write!(f, "{p:?}"),
            StateItem::Buffer(b) => write!(f, "{b:?}"),
        }
    }
}

/// Join a path prefix and a local name: `("layers.0", "weight") -> "layers.0.weight"`.
fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

fn collect_state(module: &dyn Module, prefix: &str, out: &mut Vec<(String, StateItem)>) -> Result<()> {
    let mut reg = Registrar::new();
    module.register(&mut reg)?;
    for entry in reg.into_entries() {
        match entry {
            Entry::Submodule(name, child) => {
                collect_state(child, &join(prefix, &name), out)?;
            }
            Entry::Parameter(name, p) => out.push((join(prefix, &name), StateItem::Parameter(p))),
            Entry::Buffer(name, b) => out.push((join(prefix, &name), StateItem::Buffer(b))),
        }
    }
    Ok(())
}

fn collect_modules<'a>(
    module: &'a dyn Module,
    prefix: &str,
    out: &mut Vec<(String, &'a dyn Module)>,
) -> Result<()> {
    out.push((prefix.to_string(), module));
    let mut reg = Registrar::new();
    module.register(&mut reg)?;
    for entry in reg.into_entries() {
        if let Entry::Submodule(name, child) = entry {
            collect_modules(child, &join(prefix, &name), out)?;
        }
    }
    Ok(())
}

/// Every parameter and buffer of the tree, one entry per name, in traversal order.
///
/// A tied parameter appears once per name it is registered under (its handles are equal);
/// [`named_parameters`] is the deduplicated view an optimizer uses.
pub fn named_state(root: &dyn Module) -> Result<Vec<(String, StateItem)>> {
    let mut out = Vec::new();
    collect_state(root, "", &mut out)?;
    Ok(out)
}

fn dedup(items: Vec<(String, StateItem)>) -> Vec<(String, StateItem)> {
    let mut seen: Vec<usize> = Vec::new();
    let mut out = Vec::new();
    for (name, item) in items {
        let id = item.id();
        if seen.contains(&id) {
            continue;
        }
        seen.push(id);
        out.push((name, item));
    }
    out
}

/// Each parameter of the tree exactly once, under its first name in traversal order.
///
/// This is the list an optimizer should use: a tied parameter appears once and is
/// therefore updated once.
pub fn named_parameters(root: &dyn Module) -> Result<Vec<(String, Parameter)>> {
    let mut out = Vec::new();
    for (name, item) in dedup(named_state(root)?) {
        if let StateItem::Parameter(p) = item {
            out.push((name, p));
        }
    }
    Ok(out)
}

/// Each buffer of the tree exactly once, under its first name in traversal order.
pub fn named_buffers(root: &dyn Module) -> Result<Vec<(String, Buffer)>> {
    let mut out = Vec::new();
    for (name, item) in dedup(named_state(root)?) {
        if let StateItem::Buffer(b) = item {
            out.push((name, b));
        }
    }
    Ok(out)
}

/// The root module (under `""`) and every submodule, depth-first pre-order.
pub fn named_modules<'a>(root: &'a dyn Module) -> Result<Vec<(String, &'a dyn Module)>> {
    let mut out = Vec::new();
    collect_modules(root, "", &mut out)?;
    Ok(out)
}

/// Parameters registered under more than one name, as `(first name, all names)`.
///
/// Tied weights are legitimate; this is how the framework reports them, so a test or a
/// review can tell intended sharing from an accidental double registration.
pub fn tied_parameters(root: &dyn Module) -> Result<Vec<(String, Vec<String>)>> {
    let state = named_state(root)?;
    let mut order: Vec<usize> = Vec::new();
    let mut names: Vec<Vec<String>> = Vec::new();
    for (name, item) in state {
        if !item.is_parameter() {
            continue;
        }
        let id = item.id();
        match order.iter().position(|&i| i == id) {
            Some(k) => names[k].push(name),
            None => {
                order.push(id);
                names.push(vec![name]);
            }
        }
    }
    let mut out = Vec::new();
    for mut group in names {
        if group.len() > 1 {
            let first = group[0].clone();
            group.remove(0);
            out.push((first, group));
        }
    }
    Ok(out)
}

/// Walk the whole tree, calling every module's [`Module::register`], so bad or duplicate
/// names anywhere in the tree are reported.
///
/// Tied parameters are allowed here; [`validate_unique_parameters`] rejects them.
pub fn validate(root: &dyn Module) -> Result<()> {
    named_state(root).map(|_| ())
}

/// Like [`validate`], but also rejects any parameter registered under two names — for a
/// model that must not tie weights, where a second name is an accidental registration.
pub fn validate_unique_parameters(root: &dyn Module) -> Result<()> {
    validate(root)?;
    let tied = tied_parameters(root)?;
    if tied.is_empty() {
        return Ok(());
    }
    let mut msg = String::from("parameters registered under more than one name:");
    for (first, aliases) in tied {
        msg.push_str(&format!(" {first} <-> {}", aliases.join(", ")));
    }
    Err(Error::State(msg))
}

/// Set `mode` on the root and on every submodule.
///
/// Each module's own [`Module::set_mode`] stores its mode and does not recurse; this
/// function is the recursion.
pub fn set_mode(root: &dyn Module, mode: Mode) -> Result<()> {
    root.set_mode(mode)?;
    let mut reg = Registrar::new();
    root.register(&mut reg)?;
    for entry in reg.into_entries() {
        if let Entry::Submodule(_, child) = entry {
            set_mode(child, mode)?;
        }
    }
    Ok(())
}

/// Write host data back into the tree by full name — the inverse of [`named_state`].
///
/// Entries not mentioned are left unchanged. The whole request is validated before
/// anything is written, so a rejected load (unknown name, a name given twice, or a
/// length that does not match the tensor) leaves every tensor untouched. This is the
/// shape a checkpoint loader will use in F10; no file format is defined here.
pub fn load_state(root: &dyn Module, entries: &[(String, Vec<f32>)]) -> Result<()> {
    let state = named_state(root)?;
    let mut plan: Vec<(&StateItem, &str, &[f32])> = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for (name, data) in entries {
        if seen.iter().any(|s| *s == name.as_str()) {
            return Err(Error::State(format!("state `{name}` given more than once")));
        }
        seen.push(name.as_str());
        let (_, item) = state
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| Error::State(format!("unknown state name `{name}`")))?;
        let n = item.shape()?.numel()?;
        if n != data.len() {
            return Err(Error::Shape(format!(
                "state `{name}`: {n} elements expected, {} given",
                data.len()
            )));
        }
        plan.push((item, name.as_str(), data.as_slice()));
    }
    for (item, name, data) in plan {
        item.write(data, name)?;
    }
    Ok(())
}
