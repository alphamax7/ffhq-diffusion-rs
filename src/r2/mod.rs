//! R2-00 — the first vertical slice of the R2 programme: exact-rational linear
//! equations and propositional logic with typed schemas, deterministic datasets,
//! independent verification, invariance tests and reproducible baselines.
//!
//! Research specification: `reasoning/R2_00_SPECIFICATION.md` (ai_research).
//! Implementation task: `reasoning/R2_00_SARVAM_IMPLEMENTATION_TASK.md`.
//!
//! | module | what |
//! | --- | --- |
//! | `math.rs` | linear-equation state and actions, executor, reference solver, independent rule-based policy, separately implemented checker |
//! | `logic.rs` | formula AST, truth-table semantics, entailment, proof calculus, proof executor, reference proof constructor, independent proof checker |
//! | `generator.rs` | deterministic math / entailment / proof generators, structural splits, fingerprints, leakage audit |
//! | `baseline.rs` | the fixed smoke evaluation: reference, rule-based and random-legal baselines |
//! | `learned.rs` | the small learned typed-action scorer (linear softmax over id-free candidate features) |
//!
//! The driver is the binary `r2_00`; the tests are `tests/r2_00.rs`. The module is
//! isolated: it does not touch the diffusion, LLM, K2 or R01 code.

pub mod baseline;
pub mod generator;
pub mod learned;
pub mod logic;
pub mod math;
