//! k2 — the MicroMind experiment on this crate's backend.
//!
//! From `ai_research` (MICROMIND-EXP-001): a controlled study of recurrent latent-state
//! computation on directed-graph reachability. One sample is a directed graph, a source,
//! a target, and a binary label (is the target reachable from the source).
//!
//! Layout (implementation order from the procedure):
//! - [`graph`]: the BFS oracle and the procedural generator (positives, degree-matched
//!   hard negatives, node permutation) and the frozen split specs
//! - [`data`]: the graph encoding (one token per node, 32 slots) and the dataset file
//! - models (CLN-0, looped Transformer, deep Transformer) — next

pub mod audit;
pub mod cost;
pub mod data;
pub mod graph;
pub mod json;
pub mod manifest;
pub mod model;
pub mod sha256;
