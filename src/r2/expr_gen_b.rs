//! R2-01B — the deterministic manifest of the non-saturated task (generator version 2).
//!
//! The expressions are the R2-01 manifest (same generator version 1 seed and draw order),
//! filtered to the tasks that offer at least one swap opportunity — a tree with at least
//! one `Add` or `Mul` node — and equipped with a per-example action budget
//! `operators + 1 + SLACK` (the reference trace needs exactly `operators + 1` actions, so
//! the slack is the number of non-progressing actions a policy can afford).
//!
//! The generator is versioned (`GENERATOR_VERSION_B = 2`), deterministic and audited with
//! the same leakage checks as R2-01; its digests cover the budget as well.

use crate::core::error::Result;
use crate::k2::sha256::sha256_hex;

use super::expr::NodeKind;
use super::expr_gen::{generate_manifest, ExprExample, Manifest, SPLITS};

/// Version of the R2-01B generator (the R2-01 generator plus the swap filter and budgets).
pub const GENERATOR_VERSION_B: u32 = 2;
/// Seed of the underlying R2-01 expression generator.
pub const SEED_B: u64 = super::expr_gen::SEED;
/// Non-progressing actions a policy can afford per example, chosen on train/validation
/// design data only (see `R2_01B_IMPLEMENTATION_PLAN.md`).
pub const SLACK: usize = 1;

/// One task of the R2-01B manifest: the R2-01 example plus its frozen action budget.
#[derive(Clone)]
pub struct TaskB {
    /// The expression example (state, hidden answer, reference trace, fingerprints).
    pub example: ExprExample,
    /// The frozen action budget of this example.
    pub budget: usize,
}

/// The R2-01B manifest.
pub struct ManifestB {
    /// All tasks, in split order.
    pub tasks: Vec<TaskB>,
    /// Tasks of the R2-01 manifest that were dropped (no swap opportunity).
    pub dropped: usize,
}

/// The budget of an example: the reference length (`operators + 1`) plus the slack.
pub fn budget_for(e: &ExprExample) -> usize {
    e.operators + 1 + SLACK
}

/// True when the tree has at least one `Add` or `Mul` node (a swap opportunity).
fn has_swap_opportunity(e: &ExprExample) -> bool {
    e.state
        .nodes
        .iter()
        .any(|n| matches!(n.kind, NodeKind::Add | NodeKind::Mul))
}

/// Build the R2-01B manifest from the R2-01 generator.
pub fn generate_manifest_b() -> Result<ManifestB> {
    let m = generate_manifest()?;
    let mut tasks = Vec::new();
    let mut dropped = 0usize;
    for e in m.examples.iter() {
        if has_swap_opportunity(e) {
            tasks.push(TaskB { example: e.clone(), budget: budget_for(e) });
        } else {
            dropped += 1;
        }
    }
    Ok(ManifestB { tasks, dropped })
}

/// The SHA-256 of a split's canonical text (ids, states, answers, traces, budgets).
pub fn split_digest_b(tasks: &[TaskB]) -> String {
    let mut text = String::new();
    for t in tasks {
        text.push_str(&format!(
            "{}|{}|answer={}|budget={}|trace={:?}\n",
            t.example.id,
            t.example.state.to_text(),
            t.example.answer.to_text(),
            t.budget,
            t.example.trace
        ));
    }
    sha256_hex(text.as_bytes())
}

/// The examples of a split, for the shared leakage audit.
pub fn examples_of(tasks: &[TaskB], split: &str) -> Vec<ExprExample> {
    tasks
        .iter()
        .filter(|t| t.example.split == split)
        .map(|t| t.example.clone())
        .collect()
}

/// Run the R2-01 leakage audit over the R2-01B manifest.
pub fn leakage_audit_b(m: &ManifestB) -> super::expr_gen::Leakage {
    let examples: Vec<ExprExample> = m.tasks.iter().map(|t| t.example.clone()).collect();
    super::expr_gen::leakage_audit(&Manifest { examples })
}

/// Counts of the R2-01B splits.
pub fn split_counts_b(m: &ManifestB) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| (s.to_string(), m.tasks.iter().filter(|t| t.example.split == *s).count()))
        .collect()
}

/// Mean budget of one split.
pub fn mean_budget(m: &ManifestB, split: &str) -> f64 {
    let xs: Vec<usize> = m
        .tasks
        .iter()
        .filter(|t| t.example.split == split)
        .map(|t| t.budget)
        .collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<usize>() as f64 / xs.len() as f64
    }
}
