//! L6 — modules, parameters and named state.
//!
//! F04 adds the composition layer on top of [`crate::tensor`] (F02) and
//! [`crate::autograd`] (F03):
//!
//! | file | contents |
//! | --- | --- |
//! | `param.rs` | `Parameter` (trainable) and `Buffer` (non-trainable), both shareable handles |
//! | `module.rs` | `Module` trait, `Registrar`, `Mode`/`ModeCell`, `Forward`, `ForwardCtx` |
//! | `traverse.rs` | `named_state`, `named_parameters`, `named_buffers`, `named_modules`, `set_mode`, `tied_parameters`, `validate`, `load_state` |
//!
//! What this layer is:
//!
//! * an explicit, ordered declaration of a module's own state and children
//!   ([`Module::register`]) — no reflection, no registry, no globals;
//! * stable hierarchical names (`layers.0.attn.q_proj.weight`) and a deterministic
//!   depth-first order for optimizers and checkpoints;
//! * tied weights that keep their identity and are reported once by
//!   [`named_parameters`], so an optimizer updates them once;
//! * an explicit train/eval mode that is set by walking the tree ([`set_mode`]).
//!
//! What it is not (see `docs/MODULE_CONTRACT.md` §8):
//!
//! * no layers yet — `Linear`, convolution, attention and the rest are F06;
//! * no optimizer and no gradient write-back — `Parameter::as_graph_leaf` hands the
//!   graph a snapshot of the parameter, and F07 applies gradients;
//! * no checkpoint format — [`load_state`] works on in-memory `(name, data)` pairs; the
//!   versioned file format is F10;
//! * no existing model is migrated: `unet`, `llm`, `llm_model`, `jepa` and `k2` keep
//!   their own parameter plumbing.

pub mod module;
pub mod param;
pub mod traverse;

pub use module::{Forward, ForwardCtx, Mode, ModeCell, Module, Registrar};
pub use param::{Buffer, Parameter};
pub use traverse::{
    load_state, named_buffers, named_modules, named_parameters, named_state, set_mode,
    tied_parameters, validate, validate_unique_parameters, StateItem,
};
