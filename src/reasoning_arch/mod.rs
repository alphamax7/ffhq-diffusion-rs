//! F14 — the general mathematical and logical reasoning architecture.
//!
//! The layer turns the F13 verified data ([`crate::reasoning`]) into a small,
//! **modular** model that trains end to end on the framework (F02–F10) and reports
//! domain-specific metrics. It is deliberately a hypothesis-testing instrument, not a
//! claim about reasoning:
//!
//! | file | contents |
//! | --- | --- |
//! | `config.rs` | `ArchConfig`, `Preset`, the component switches, the checkpoint config pairs, `ResourceEstimate` and the closed-form estimator |
//! | `encoding.rs` | canonical text → byte tokens, the structured answer alphabet, exact answer normalisation |
//! | `model.rs` | `ReasoningNet`: byte encoder, causal attention block, recurrent refinement cell, working memory with explicit read/write, confidence early exit, shared or per-domain answer head |
//! | `task.rs` | F13 records → examples, the complementary softmax loss, `ReasoningTask` implementing the F09 `Task` trait, exact-match / well-formed / slot-accuracy metrics |
//! | `eval.rs` | `evaluate` — the domain-specific and per-template metrics; `measure_forward_millis` — a measured forward cost |
//! | `ablation.rs` | the ablation variants and the matched-compute comparison |
//!
//! ## What is actually implemented
//!
//! * a **small baseline** ([`ArchConfig::baseline`]): byte encoder, mean pooling, a
//!   shared structured answer head, no attention, no recurrence, no memory;
//! * a **hybrid candidate** ([`ArchConfig::hybrid`]): the same width plus causal
//!   attention, two recurrent refinement steps, a four-slot working memory read and
//!   written inside every step, and one answer head per domain;
//! * the **ablations** ([`ablation::variants`]): baseline, attention, recurrence,
//!   memory, per-domain heads, hybrid, hybrid with early exit — the same code with one
//!   configuration field changed, trained by the same trainer on the same data with the
//!   same seed, with a matched-compute option;
//! * **config presets and a resource estimator** ([`config::Preset`],
//!   [`config::estimate`]) and a **measured** forward time ([`eval::measure_forward_millis`]).
//!
//! ## What is *not* implemented, and is not claimed
//!
//! * **no logic domain data.** The task says "for logic, use validity/consistency tasks
//!   with generated proofs/counterexamples *where available*": F13 provides a generator
//!   and an oracle for arithmetic and linear equations only, so F14 has no logic task
//!   and no logic metric. The logic domain has no head either (`model::HEAD_DOMAINS`).
//!   Fabricating a logic generator or oracle here would have been data invention, not
//!   architecture work.
//! * **no graph-reachability benchmark.** F13 has no graph generator; the task's
//!   "keep graph reachability as a benchmark, not the sole objective" is therefore
//!   recorded as not applicable to this run.
//! * **no chain-of-thought text, no tool use, no search, no learned halting head.** The
//!   only adaptive-compute mechanism is the confidence early exit inside the
//!   refinement loop, and it is measured (accuracy against mean steps), not assumed.
//! * **no claim of general intelligence or of improved reasoning.** The measured
//!   numbers are in `docs/REASONING_ARCH_CONTRACT.md` §7.
//!
//! ## Layering
//!
//! `reasoning_arch` is the application layer of the reasoning programme: it imports
//! `core`, `tensor`, `autograd`, `nn`, `optim`, `train`, `reasoning` and itself. It
//! holds no `unsafe`, no global state, no environment read, no thread, no CUDA symbol
//! and no panicking call; `tests/reasoning_arch.rs::reasoning_arch_source_rules`
//! asserts this.

pub mod ablation;
pub mod config;
pub mod encoding;
pub mod eval;
pub mod model;
pub mod task;

pub use ablation::{run_ablation, run_variant, variants, AblationReport, AblationVariant, VariantResult};
pub use config::{estimate, ArchConfig, Preset, ResourceEstimate};
pub use encoding::{
    answer_text, decode_answer, encode_answer, encode_problem, normalize_answer, EncodedExample,
    EncodedProblem, ANSWER_ALPHABET, ANSWER_CLASSES, PAD_CLASS, PROBLEM_VOCAB,
};
pub use eval::{evaluate, measure_forward_millis, EvalReport, GroupMetrics};
pub use model::{head_index, AnswerHead, AttentionBlock, ModelOutput, ReasoningNet, RecurrentCell, WorkingMemory};
pub use task::{answer_loss, examples_from_records, ReasoningBatch, ReasoningOutput, ReasoningTask};
