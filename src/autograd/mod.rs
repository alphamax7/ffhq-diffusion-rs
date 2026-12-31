//! L5 — explicit reverse-mode automatic differentiation.
//!
//! F03 adds a deliberately small autograd engine on top of [`crate::tensor`]:
//!
//! | file | contents |
//! | --- | --- |
//! | `graph.rs` | `Op`, `Node`, `Saved`, `Var`, `Graph` — the tape and the recording API |
//! | `ops.rs` | pure host forward/VJP maths (no graph, no driver) |
//! | `engine.rs` | topological backward, gradient accumulation, memory release |
//!
//! The contract — gradient formulas, edge cases, lifetime, memory policy, and the
//! things this task deliberately does **not** do — is written down in
//! `docs/AUTOGRAD_CONTRACT.md`.
//!
//! Scope of F03 (see `research/framework/tasks/F03_AUTOGRAD_ENGINE.md`):
//!
//! * the supported operations are `add`, `mul`, `matmul` (rank 2), `sum`, `mean`
//!   (full reduction to a rank-0 scalar), `reshape` (contiguous view semantics),
//!   `relu` and `silu`;
//! * **no broadcasting**, no `dim` argument, no transpose/permute, no convolution;
//! * **no higher-order gradients**, no sparse gradients, no custom autograd functions;
//! * host (CPU) tensors only — a device tensor cannot be held by a `Var` in F03
//!   (`Var` holds a `Tensor<'static>`), and device-resident autograd arrives with the
//!   `functional` ops of F05 and the backend split of F11;
//! * **no production model is migrated**: `unet`, `llm`, `llm_model`, `jepa` and `k2`
//!   keep their hand-written backward paths untouched.

pub mod engine;
pub mod graph;
pub mod ops;

pub use graph::{Graph, Node, NodeId, Op, Saved, Var};
