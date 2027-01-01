//! F13 — verified mathematics and reasoning data.
//!
//! The layer adds multi-domain training/evaluation data infrastructure on top of the F08
//! data pipeline, without training anything. It has four parts:
//!
//! - [`schema`] — the typed record: stable id, [`schema::Domain`], [`schema::Skill`] tags,
//!   [`schema::Difficulty`], the canonical [`schema::Problem`], the natural-language
//!   surface form, the typed target, an optional derivation trace, the generator identity,
//!   the seed and the verification status. The verification status is private and only
//!   [`schema::ReasoningRecord::verified`] sets it, after the oracle agrees.
//! - [`oracle`] — exact programmatic oracles: integer arithmetic on `+ - *` and exact `/`,
//!   and one-variable linear equations over the rationals. The oracle parses the canonical
//!   text and evaluates it; the generator walks its own tree. Two implementations, and a
//!   disagreement rejects the record.
//! - [`generators`] — two verified generators ([`generators::arithmetic`] and
//!   [`generators::linear_eq`]), deterministic from a seed, deduplicated by canonical form.
//! - [`split`], [`leakage`], [`curriculum`], [`corpus`], [`dataset`] — evaluation
//!   isolation (separate seeds, held-out templates, operators, value ranges and
//!   compositions), the leakage checks, the curriculum stages and quotas, the corpus
//!   builder and the [`dataset::ReasoningDataset`] view over the F08 `Dataset` trait.
//!
//! ## Scope
//!
//! Two of the nine domains have a generator and an oracle (arithmetic and algebra). The
//! other seven are named by [`schema::Domain`] and have **no** data: nothing here
//! fabricates a sequence, logic, number-theory, geometry, CSP, graph or compositional
//! problem, and no oracle is claimed for them. See
//! `docs/REASONING_DATA_CONTRACT.md` §6 for the oracle limits.
//!
//! ## Layering
//!
//! `reasoning` depends on `core`, `data` and itself only. It contains no `unsafe`, no
//! global state, no clock read, no thread, no `unwrap`/`expect`/`panic!` and no CUDA
//! symbol; `tests/reasoning_data.rs::reasoning_layer_source_rules` asserts this.

pub mod corpus;
pub mod curriculum;
pub mod dataset;
pub mod generators;
pub mod leakage;
pub mod oracle;
pub mod rational;
pub mod schema;
pub mod split;

pub use corpus::{generate as generate_corpus, Corpus};
pub use curriculum::{balanced_schedule, check_difficulty_balance, Quota, Stage};
pub use dataset::ReasoningDataset;
pub use generators::{GeneratedBatch, Generator};
pub use leakage::{check_isolation, LeakageReport};
pub use oracle::{answer_of, eval_arith_str, eval_tree, verify_record_parts, verify_trace_parts};
pub use rational::Rational;
pub use schema::{
    ArithExpr, DerivationTrace, Difficulty, Domain, GeneratorId, Op, Problem, ReasoningDraft,
    ReasoningRecord, Skill, Template, TraceStep, VerificationStatus,
};
pub use split::SplitProfile;
