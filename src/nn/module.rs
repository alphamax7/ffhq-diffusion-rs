//! The `Module` trait, the registration callback and the execution mode.
//!
//! Rust has no field reflection, so a module **declares** its state and its children in
//! [`Module::register`] — an explicit, ordered list. Everything else in the framework
//! (named traversal, mode propagation, state iteration) is driven by that one method.
//! There is no registry, no `static`, no thread-local and no `Any` downcasting anywhere.
//!
//! ```ignore
//! struct Linear { weight: Parameter, mode: ModeCell }
//!
//! impl Module for Linear {
//!     fn module_type(&self) -> &'static str { "Linear" }
//!     fn mode_cell(&self) -> &ModeCell { &self.mode }
//!     fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
//!         reg.parameter("weight", &self.weight)
//!     }
//! }
//! ```
//!
//! The contract (names, ordering, ownership, mutation, mode semantics) is written down
//! in `docs/MODULE_CONTRACT.md`.

use std::cell::Cell;

use crate::autograd::Graph;
use crate::core::{Error, Result};
use crate::nn::param::{Buffer, Parameter};

/// Train or eval. The default for a fresh module is [`Mode::Train`].
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Mode {
    /// Training: parameters receive gradients, modules that behave differently in
    /// training (dropout, batch statistics) use their training behaviour.
    Train,
    /// Evaluation: no gradient is requested for parameters, mode-aware modules use their
    /// deterministic evaluation behaviour.
    Eval,
}

impl Mode {
    /// True for [`Mode::Train`].
    pub fn is_train(self) -> bool {
        matches!(self, Mode::Train)
    }

    /// True for [`Mode::Eval`].
    pub fn is_eval(self) -> bool {
        !self.is_train()
    }

    /// `"train"` or `"eval"`, for logs and diagnostics.
    pub fn name(self) -> &'static str {
        match self {
            Mode::Train => "train",
            Mode::Eval => "eval",
        }
    }
}

/// The mode a single module stores.
///
/// A module embeds one `ModeCell` and returns it from [`Module::mode_cell`]; the trait's
/// default `set_mode`/`mode` methods read and write it. `Cell` is used because mode
/// changes must work through `&self`: a module tree is walked with shared references,
/// and no traversal has to hold `&mut` borrows of every ancestor.
pub struct ModeCell {
    mode: Cell<Mode>,
}

impl ModeCell {
    /// A cell holding [`Mode::Train`].
    pub fn new() -> ModeCell {
        ModeCell { mode: Cell::new(Mode::Train) }
    }

    /// The stored mode.
    pub fn get(&self) -> Mode {
        self.mode.get()
    }

    /// Store a mode.
    pub fn set(&self, mode: Mode) {
        self.mode.set(mode);
    }
}

impl Default for ModeCell {
    fn default() -> ModeCell {
        ModeCell::new()
    }
}

/// A composable model component: something that owns parameters, buffers and submodules
/// and can be walked without reflection.
///
/// The trait is object safe on purpose (`&dyn Module` is what traversal and mode
/// propagation use). `forward` is a separate trait, [`Forward`], because an
/// input/output type pair (associated types) would make `dyn Module` impossible; see
/// `docs/MODULE_CONTRACT.md` §6.
pub trait Module {
    /// The concrete module type name, used in diagnostics (`"Linear"`, `"TinyMlp"`).
    fn module_type(&self) -> &'static str;

    /// The cell holding this module's own mode. Required: a module must say where its
    /// mode lives, so the default `set_mode`/`mode` below cannot silently do nothing.
    fn mode_cell(&self) -> &ModeCell;

    /// Declare this module's own parameters, buffers and submodules, in order.
    ///
    /// Names are *local* (no dots, non-empty); the framework prefixes them with the path
    /// of the enclosing submodules. Registering a name twice in one module is an
    /// [`Error::State`]. The default is an empty module: no state, no children.
    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        let _ = reg;
        Ok(())
    }

    /// Set this module's own mode. The framework's [`crate::nn::set_mode`] walks the
    /// tree and calls this on every module, so an implementation must **not** recurse
    /// into its own children.
    fn set_mode(&self, mode: Mode) -> Result<()> {
        self.mode_cell().set(mode);
        Ok(())
    }

    /// This module's own mode.
    fn mode(&self) -> Mode {
        self.mode_cell().get()
    }

    /// True when this module's own mode is [`Mode::Train`].
    fn is_training(&self) -> bool {
        self.mode().is_train()
    }
}

/// One registration recorded by [`Registrar`].
pub(crate) enum Entry<'a> {
    Submodule(String, &'a dyn Module),
    Parameter(String, Parameter),
    Buffer(String, Buffer),
}

impl<'a> Entry<'a> {
    fn name(&self) -> &str {
        match self {
            Entry::Submodule(n, _) | Entry::Parameter(n, _) | Entry::Buffer(n, _) => n,
        }
    }
}

/// Reject names that cannot form a stable hierarchical path.
fn check_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::State("empty state name in module registration".to_string()));
    }
    if name.contains('.') {
        return Err(Error::State(format!(
            "state name `{name}` contains `.`; names are local, the framework adds the path"
        )));
    }
    if name.chars().any(|c| c.is_whitespace()) {
        return Err(Error::State(format!("state name `{name}` contains whitespace")));
    }
    Ok(())
}

/// The callback a module fills in from [`Module::register`].
///
/// Entries keep their registration order, which is the order every traversal reports.
/// A name may be used once per module, across all three kinds.
pub struct Registrar<'a> {
    entries: Vec<Entry<'a>>,
}

impl<'a> Registrar<'a> {
    /// An empty registrar.
    pub fn new() -> Registrar<'a> {
        Registrar { entries: Vec::new() }
    }

    /// Register a child module under `name`.
    pub fn submodule(&mut self, name: &str, module: &'a dyn Module) -> Result<()> {
        check_name(name)?;
        self.reject_duplicate(name)?;
        self.entries.push(Entry::Submodule(name.to_string(), module));
        Ok(())
    }

    /// Register a trainable tensor under `name`.
    pub fn parameter(&mut self, name: &str, param: &Parameter) -> Result<()> {
        check_name(name)?;
        self.reject_duplicate(name)?;
        self.entries.push(Entry::Parameter(name.to_string(), param.clone()));
        Ok(())
    }

    /// Register non-trainable state under `name`.
    pub fn buffer(&mut self, name: &str, buffer: &Buffer) -> Result<()> {
        check_name(name)?;
        self.reject_duplicate(name)?;
        self.entries.push(Entry::Buffer(name.to_string(), buffer.clone()));
        Ok(())
    }

    /// How many entries have been registered.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when nothing has been registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The names registered so far, in order.
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name()).collect()
    }

    pub(crate) fn into_entries(self) -> Vec<Entry<'a>> {
        self.entries
    }

    fn reject_duplicate(&self, name: &str) -> Result<()> {
        if self.entries.iter().any(|e| e.name() == name) {
            return Err(Error::State(format!(
                "duplicate state name `{name}` in one module's registration"
            )));
        }
        Ok(())
    }
}

impl<'a> Default for Registrar<'a> {
    fn default() -> Registrar<'a> {
        Registrar::new()
    }
}

/// What a module's `forward` is given: the graph the pass records into.
///
/// A struct (rather than a bare `&mut Graph` argument) so later tasks can add context
/// (device, kernel plan) without changing every `forward` signature.
pub struct ForwardCtx<'g> {
    graph: &'g mut Graph,
}

impl<'g> ForwardCtx<'g> {
    /// A context recording into `graph`.
    pub fn new(graph: &'g mut Graph) -> ForwardCtx<'g> {
        ForwardCtx { graph }
    }

    /// The recording graph.
    pub fn graph(&mut self) -> &mut Graph {
        self.graph
    }
}

/// A module that computes something.
///
/// `Input`/`Output` are the module's own types (a `Var`, a pair of `Var`s, …), so a
/// container can compose modules with matching types without any downcasting.
pub trait Forward {
    /// The input type of [`Forward::forward`].
    type Input;
    /// The output type of [`Forward::forward`].
    type Output;

    /// Run the module. Mode-dependent behaviour reads [`Module::is_training`] (or its
    /// own `ModeCell`) — the mode is *not* passed as an argument.
    fn forward(&self, ctx: &mut ForwardCtx<'_>, input: Self::Input) -> Result<Self::Output>;
}
