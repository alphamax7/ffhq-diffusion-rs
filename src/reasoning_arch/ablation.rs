//! F14 — the ablation suite and the matched-compute comparison.
//!
//! The task says architecture choices are hypotheses, not facts: "Do not assume that
//! recurrent loops, larger models, chain-of-thought text, or memory automatically
//! improve reasoning. Test each component with ablations and matched compute."
//!
//! This module defines the variants ([`variants`]) as configurations of the **same**
//! model, runs each through the **same** F09 trainer on the **same** F13 data with the
//! **same** seed, and reports the measured domain metrics together with the parameter
//! count, the estimated multiply-accumulates per example and the measured wall-clock
//! seconds of the run.
//!
//! ## Matched compute
//!
//! Two comparisons are defined:
//!
//! * **matched steps** (`match_compute = false`): every variant sees the same data for
//!   the same number of epochs. The variants differ in parameters and in MACs, which
//!   are both reported.
//! * **matched compute** (`match_compute = true`): the baseline's total training
//!   multiply-accumulates (`epochs · examples · MACs/examples`) is the budget, and
//!   every other variant is trained for `floor(budget / (examples · its MACs))` epochs
//!   (at least 1). A variant that costs 10x per example therefore gets 10x fewer epochs.
//!
//! Neither comparison is a claim about reasoning: a difference in accuracy between two
//! variants is one measurement on one small corpus, and the report says so.

use std::time::Instant;

use crate::core::{Error, Result};
use crate::nn::named_parameters;
use crate::optim::{AdamW, AdamWConfig, ConstantLr, MissingGradPolicy};
use crate::train::{Trainer, TrainerConfig};

use super::config::{estimate_macs, ArchConfig};
use super::encoding::EncodedExample;
use super::eval::{evaluate, EvalReport};
use super::model::ReasoningNet;
use super::task::ReasoningTask;

/// One ablation variant: a name and the configuration it differs in.
#[derive(Clone, Debug, PartialEq)]
pub struct AblationVariant {
    /// The variant's name, used in the report.
    pub name: String,
    /// The configuration the variant trains.
    pub config: ArchConfig,
}

/// The ablation set over one seed: the baseline first, then one variant per added
/// component, then the hybrid candidate, then the hybrid with the early-exit policy.
///
/// Every variant has the width, seed, data, optimiser and training budget of the
/// baseline; only the named component differs.
pub fn variants(seed: u64) -> Vec<AblationVariant> {
    let base = ArchConfig::baseline(seed);
    let mut attention = base.clone();
    attention.use_attention = true;
    let mut recurrence = base.clone();
    recurrence.recurrence_steps = 2;
    let mut memory = base.clone();
    memory.recurrence_steps = 2;
    memory.memory_slots = 4;
    let mut heads = base.clone();
    heads.per_domain_heads = true;
    let hybrid = ArchConfig::hybrid(seed);
    let mut early_exit = hybrid.clone();
    early_exit.halt_threshold = Some(0.9);
    vec![
        AblationVariant { name: "baseline".to_string(), config: base },
        AblationVariant { name: "attention".to_string(), config: attention },
        AblationVariant { name: "recurrence".to_string(), config: recurrence },
        AblationVariant { name: "memory".to_string(), config: memory },
        AblationVariant { name: "per_domain_heads".to_string(), config: heads },
        AblationVariant { name: "hybrid".to_string(), config: hybrid },
        AblationVariant { name: "hybrid_early_exit".to_string(), config: early_exit },
    ]
}

/// The mean token length of `examples`, rounded up, at least 1 — the sequence length
/// the MAC estimate uses.
pub fn mean_seq_len(examples: &[EncodedExample]) -> usize {
    if examples.is_empty() {
        return 1;
    }
    let total: usize = examples.iter().map(|e| e.problem.tokens.len()).sum();
    ((total + examples.len() - 1) / examples.len()).max(1)
}

/// The epochs that fit a variant into `reference_macs` of training compute, at least 1.
pub fn matched_epochs(reference_macs: u64, examples: usize, macs_per_example: u64) -> usize {
    if examples == 0 || macs_per_example == 0 {
        return 1;
    }
    let per_epoch = examples as u64 * macs_per_example;
    let epochs = reference_macs / per_epoch.max(1);
    (epochs as usize).max(1)
}

/// The result of training and evaluating one variant.
#[derive(Clone, Debug, PartialEq)]
pub struct VariantResult {
    /// The variant's name.
    pub name: String,
    /// The configuration the variant trained.
    pub config: ArchConfig,
    /// Trainable scalars.
    pub params: usize,
    /// Estimated multiply-accumulates per example at the corpus's mean sequence length.
    pub macs_per_example: u64,
    /// The epochs the variant was trained for.
    pub epochs: usize,
    /// Measured wall-clock seconds of the training run (this machine).
    pub train_seconds: f64,
    /// Exact-match accuracy on the training split after training (the fit).
    pub train_exact_match: f64,
    /// The evaluation on the held-out split given to the runner.
    pub eval: EvalReport,
}

/// The result of the whole ablation suite.
#[derive(Clone, Debug, PartialEq)]
pub struct AblationReport {
    /// Whether the epochs were matched to the baseline's training compute.
    pub matched_compute: bool,
    /// The sequence length the MAC estimates assume.
    pub seq_len: usize,
    /// One result per variant, in [`variants`] order.
    pub results: Vec<VariantResult>,
}

/// Train one variant and evaluate it.
///
/// The model is built from the config, trained by the F09 [`Trainer`] with `AdamW` and
/// a constant learning rate on the F14 [`ReasoningTask`], then evaluated on the
/// training split and on `validation`.
pub fn run_variant(
    name: &str,
    cfg: &ArchConfig,
    train: &[EncodedExample],
    validation: &[EncodedExample],
    epochs: usize,
    batch_size: usize,
    seed: u64,
    lr: f32,
) -> Result<VariantResult> {
    if epochs == 0 {
        return Err(Error::Shape("run_variant: epochs must be >= 1".to_string()));
    }
    let model = ReasoningNet::new(cfg.clone())?;
    let params = model.n_params()?;
    let seq_len = mean_seq_len(train);
    let macs = estimate_macs(cfg, seq_len);
    let mut task = ReasoningTask::new(model, train.to_vec(), validation.to_vec(), batch_size, seed)?;
    let named = named_parameters(task.net())?;
    // A per-domain head that no example of a batch belongs to receives no gradient in
    // that step; that is expected, not a bug, so the optimizer skips such a parameter
    // instead of refusing the step.
    let mut optim = AdamW::new(AdamWConfig {
        weight_decay: 0.0,
        missing_grad: MissingGradPolicy::Skip,
        ..AdamWConfig::new(lr)
    })?;
    let schedule = ConstantLr::new(lr)?;
    let mut trainer = Trainer::new(TrainerConfig::new(epochs, seed))?;
    let start = Instant::now();
    let report = trainer.run(&mut task, &mut optim, &schedule)?;
    let seconds = start.elapsed().as_secs_f64();
    if named.is_empty() {
        return Err(Error::State("run_variant: the model has no trainable parameter".to_string()));
    }
    let train_eval = evaluate(task.net(), train)?;
    let eval = evaluate(task.net(), validation)?;
    let _ = report;
    Ok(VariantResult {
        name: name.to_string(),
        config: cfg.clone(),
        params,
        macs_per_example: macs,
        epochs,
        train_seconds: seconds,
        train_exact_match: train_eval.exact_match,
        eval,
    })
}

/// Run the whole ablation suite.
///
/// With `match_compute = true` every variant is trained for the number of epochs that
/// fits the baseline's total training multiply-accumulates; otherwise every variant is
/// trained for `epochs` epochs.
pub fn run_ablation(
    train: &[EncodedExample],
    validation: &[EncodedExample],
    seed: u64,
    epochs: usize,
    batch_size: usize,
    match_compute: bool,
    lr: f32,
) -> Result<AblationReport> {
    if train.is_empty() {
        return Err(Error::Shape("run_ablation: the train split is empty".to_string()));
    }
    let seq_len = mean_seq_len(train);
    let variants = variants(seed);
    let reference_macs = {
        let base = &variants[0].config;
        epochs as u64 * train.len() as u64 * estimate_macs(base, seq_len)
    };
    let mut results = Vec::with_capacity(variants.len());
    for v in &variants {
        let epochs_v = if match_compute {
            matched_epochs(reference_macs, train.len(), estimate_macs(&v.config, seq_len))
        } else {
            epochs
        };
        let r = run_variant(
            &v.name,
            &v.config,
            train,
            validation,
            epochs_v,
            batch_size,
            seed,
            lr,
        )?;
        results.push(r);
    }
    Ok(AblationReport { matched_compute: match_compute, seq_len, results })
}
