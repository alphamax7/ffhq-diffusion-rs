//! R2-01C — the deterministic manifest of the constrained task (generator version 3).
//!
//! Expressions come from the R2-01 sampler with a fresh seed (`expr_gen::generate_fresh`),
//! filtered to at most `MAX_OPS` operator nodes so that the exact optimum is cheap to
//! compute, and equipped with a budget `optimal_cost + slack`.
//!
//! | split | construction | slack |
//! | --- | --- | ---: |
//! | train / val | depth 1–3, no `sub`/`div` adjacency, ops ≤ 8 | 2 |
//! | structural_holdout | shapes that never occur in train | 2 |
//! | compositional_holdout | contains a `sub`/`div` adjacency (never in train) | 2 |
//! | depth_holdout | depth 5–6, ops ≤ 8 | 2 |
//! | budget_holdout | val distribution, tight budget | 0 |
//! | adversarial | depth 3–4 with zero/identity/negation distractors | 2 |

use std::collections::BTreeSet;

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::expr::Expr;
use super::expr_c::optimal_cost;
use super::expr_gen::{self, ExprExample};

/// Version of the R2-01C generator.
pub const GENERATOR_VERSION_C: u32 = 3;
/// Seed of the R2-01C expression draw (not the R2-01/R2-01B seed).
pub const SEED_C: u64 = 0x5232_3031_4331;
/// Largest number of operator nodes in a task (bounds the exact planner's search).
pub const MAX_OPS: usize = 8;
/// Slack of the standard splits.
pub const SLACK: i64 = 2;

/// Split names in a fixed order.
pub const SPLITS_C: [&str; 7] = [
    "train",
    "val",
    "structural_holdout",
    "compositional_holdout",
    "depth_holdout",
    "budget_holdout",
    "adversarial",
];
/// Split sizes.
pub const SIZES_C: [usize; 7] = [2000, 400, 400, 400, 400, 400, 400];

/// One task: the example, its optimal cost and its budget.
#[derive(Clone)]
pub struct TaskC {
    /// The expression example.
    pub example: ExprExample,
    /// The exact minimum total price of a complete reduction.
    pub optimal: i64,
    /// The budget of this task (`optimal + slack`).
    pub budget: i64,
    /// The slack over the optimum.
    pub slack: i64,
}

/// The R2-01C manifest.
pub struct ManifestC {
    /// All tasks, in split order.
    pub tasks: Vec<TaskC>,
}

fn has_heldout_pair(e: &Expr) -> bool {
    let p = e.op_pairs();
    p.contains(&(2, 4)) || p.contains(&(4, 2))
}

fn has_distractor(e: &Expr) -> bool {
    match e {
        Expr::Const(_) => false,
        Expr::Neg(a) => matches!(**a, Expr::Neg(_)) || has_distractor(a),
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
            let z = |x: &Expr| matches!(x, Expr::Const(c) if c.num() == 0);
            let one = |x: &Expr| matches!(x, Expr::Const(c) if c.num() == 1 && c.den() == 1);
            z(a) || z(b) || one(a) || one(b) || has_distractor(a) || has_distractor(b)
        }
    }
}

fn build(
    split: &str,
    count: usize,
    min_depth: usize,
    max_depth: usize,
    seed: u64,
    slack: i64,
    pred: &dyn Fn(&Expr) -> bool,
    forbid: &BTreeSet<String>,
) -> Result<Vec<TaskC>> {
    let mut used = BTreeSet::new();
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<TaskC> = Vec::new();
    let cap = count * 4000 + 20_000;
    let mut attempts = 0usize;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(crate::core::error::Error::State(format!(
                "r2 expr-c generator: {split} filled {}/{count} within {cap} attempts",
                out.len()
            )));
        }
        let ex = expr_gen::generate_fresh(split, 1, min_depth, max_depth, &mut used, &mut rng, &|e: &Expr| {
            e.operators() <= MAX_OPS && e.operators() >= 1 && !forbid.contains(&e.structural_fp()) && pred(e)
        })?;
        if let Some(e) = ex.into_iter().next() {
            let optimal = optimal_cost(&e.state);
            if optimal >= i64::MAX {
                continue;
            }
            out.push(TaskC { example: e, optimal, budget: optimal + slack, slack });
        }
    }
    Ok(out)
}

/// Build the R2-01C manifest.
pub fn generate_manifest_c() -> Result<ManifestC> {
    let none: BTreeSet<String> = BTreeSet::new();
    // train and val: no held-out operator pair
    let train = build("train", SIZES_C[0], 1, 3, SEED_C ^ 0x11, SLACK, &|e| !has_heldout_pair(e), &none)?;
    let shapes: BTreeSet<String> = train.iter().map(|t| t.example.structural_fp.clone()).collect();
    let val = build("val", SIZES_C[1], 1, 3, SEED_C ^ 0x22, SLACK, &|e| !has_heldout_pair(e), &none)?;
    let structural = build("structural_holdout", SIZES_C[2], 2, 4, SEED_C ^ 0x33, SLACK, &|_| true, &shapes)?;
    let compositional = build("compositional_holdout", SIZES_C[3], 2, 3, SEED_C ^ 0x44, SLACK, &has_heldout_pair, &none)?;
    let depth = build("depth_holdout", SIZES_C[4], 5, 6, SEED_C ^ 0x55, SLACK, &|_| true, &none)?;
    let budget = build("budget_holdout", SIZES_C[5], 1, 3, SEED_C ^ 0x66, 0, &|e| !has_heldout_pair(e), &none)?;
    let adversarial = build("adversarial", SIZES_C[6], 3, 4, SEED_C ^ 0x77, SLACK, &has_distractor, &none)?;
    let mut tasks = Vec::new();
    tasks.extend(train);
    tasks.extend(val);
    tasks.extend(structural);
    tasks.extend(compositional);
    tasks.extend(depth);
    tasks.extend(budget);
    tasks.extend(adversarial);
    Ok(ManifestC { tasks })
}

/// SHA-256 digest of a split.
pub fn split_digest_c(tasks: &[TaskC]) -> String {
    let mut text = String::new();
    for t in tasks {
        text.push_str(&format!(
            "{}|{}|answer={}|optimal={}|budget={}|trace={:?}\n",
            t.example.id,
            t.example.state.to_text(),
            t.example.answer.to_text(),
            t.optimal,
            t.budget,
            t.example.trace
        ));
    }
    crate::k2::sha256::sha256_hex(text.as_bytes())
}

/// Counts of the splits.
pub fn split_counts_c(m: &ManifestC) -> Vec<(String, usize)> {
    SPLITS_C
        .iter()
        .map(|s| (s.to_string(), m.tasks.iter().filter(|t| t.example.split == *s).count()))
        .collect()
}

/// Mean optimal cost of a split.
pub fn mean_optimal(m: &ManifestC, split: &str) -> f64 {
    let xs: Vec<i64> = m.tasks.iter().filter(|t| t.example.split == split).map(|t| t.optimal).collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<i64>() as f64 / xs.len() as f64
    }
}
