//! F15 — the model-scaling sweep.
//!
//! The task says: *sweep width, depth, latent iterations, context length and parameter
//! count independently where possible. Include a small baseline and matched-compute
//! comparisons. Record parameter count, activation memory, optimizer memory, peak GPU
//! memory, tokens/examples per second, step time and inference latency.*
//!
//! Each [`Axis`] varies **one** field of the F14 [`ArchConfig`] around one fixed base
//! configuration and leaves every other field, the data, the optimiser, the learning
//! rate and the training budget alone. That is what makes a point on a curve a
//! measurement of one thing.
//!
//! | axis | config field | points |
//! | --- | --- | --- |
//! | width | `d_model` (heads scaled to keep the head width even) | 12, 24, 48, 96 |
//! | depth | `attention_blocks` | 1, 2, 3 |
//! | latent iterations | `recurrence_steps` | 1, 2, 4, 8 |
//! | context length | `max_seq` | longest problem in the data, +8, +24, +48 |
//! | memory slots | `memory_slots` | 0, 4, 8 |
//! | parameter count | — (a *reported* column of every point, not a knob) | — |
//!
//! The base configuration is the F14 candidate `ArchConfig::hybrid(seed)`, so the
//! `width = 24` point, the `depth = 1` point, the `latent iterations = 2` point and the
//! `memory slots = 4` point are all the same model: the base point appears once per
//! axis, which is what lets each axis be read against the same reference.
//!
//! ## Matched compute
//!
//! Every axis is also reported at **matched compute**: the base point's total training
//! multiply-accumulates (`epochs · examples · MACs/examples`) is the budget and each
//! other point gets `floor(budget / (examples · its MACs))` epochs, at least 1 — the same
//! rule F14's ablation used ([`matched_epochs`]). A wider model therefore sees fewer
//! epochs, and the report says so for every point.
//!
//! ## What is measured and what is estimated
//!
//! * **measured** — `train_seconds` (wall clock of the training loop on this machine),
//!   `step_millis`, `examples_per_second`, `inference_millis` (a timed forward pass),
//!   `train_exact`, `test_exact`, `test_slot_accuracy`;
//! * **exact count** — `params` (from the built module's `named_parameters`);
//! * **closed-form estimate** — `macs_per_example`, `activation_bytes_per_example`
//!   (F14's formulas, `docs/REASONING_ARCH_CONTRACT.md` §5);
//! * **exact arithmetic on the count** — `optimizer_bytes` (AdamW's two f32 moments plus
//!   the f32 gradient buffer, `12 · params`);
//! * **not measured** — `peak_gpu_memory`: these models are host-only and the CUDA
//!   backend exposes no memory query. It is `None` with a reason, never a guess.
//!
//! ## Uncertainty
//!
//! Every row is over several seeds (the caller passes them). The reported interval is a
//! 95 % bootstrap over the per-seed accuracies ([`crate::scaling::stats`]), and the
//! comparison against the base point is the **paired** bootstrap over the same seeds.
//! A row whose paired interval contains zero is reported as "not distinguishable from
//! noise" — never as an improvement.

use std::time::Instant;

use crate::core::{Error, Result};
use crate::nn::named_parameters;
use crate::optim::{AdamW, AdamWConfig, ConstantLr, MissingGradPolicy};
use crate::train::{Trainer, TrainerConfig};

use crate::reasoning_arch::ablation::matched_epochs;
use crate::reasoning_arch::config::{estimate, ArchConfig};
use crate::reasoning_arch::encoding::EncodedExample;
use crate::reasoning_arch::eval::{evaluate, measure_forward_millis};
use crate::reasoning_arch::model::ReasoningNet;
use crate::reasoning_arch::task::ReasoningTask;

use super::hardware::{optimizer_state_bytes, parameter_bytes};
use super::stats::{bootstrap_ci, paired_bootstrap, Interval};

/// One sweep axis: the config field it varies.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Axis {
    /// `d_model`.
    Width,
    /// `attention_blocks`.
    Depth,
    /// `recurrence_steps`.
    LatentIterations,
    /// `max_seq`.
    ContextLength,
    /// `memory_slots`.
    MemorySlots,
}

impl Axis {
    /// The axis name used in a report.
    pub fn name(self) -> &'static str {
        match self {
            Axis::Width => "width",
            Axis::Depth => "depth",
            Axis::LatentIterations => "latent_iterations",
            Axis::ContextLength => "context_length",
            Axis::MemorySlots => "memory_slots",
        }
    }

    /// Every axis, in sweep order.
    pub fn all() -> [Axis; 5] {
        [
            Axis::Width,
            Axis::Depth,
            Axis::LatentIterations,
            Axis::ContextLength,
            Axis::MemorySlots,
        ]
    }
}

/// The base configuration every axis varies: the F14 candidate.
pub fn base_config(seed: u64) -> ArchConfig {
    ArchConfig::hybrid(seed)
}

/// The longest encoded problem in `examples`, in tokens — the smallest `max_seq` the
/// encoder can accept for this data.
pub fn longest_problem(examples: &[EncodedExample]) -> usize {
    examples.iter().map(|e| e.problem.tokens.len()).max().unwrap_or(1).max(1)
}

/// The longest problem over two example lists: the smallest `max_seq` that can encode
/// both the training data and the evaluation data.
pub fn needed_seq(train: &[EncodedExample], test: &[EncodedExample]) -> usize {
    longest_problem(train).max(longest_problem(test)).max(1)
}

/// The points of one axis, as `(label, axis value, config)`.
///
/// `needed_seq` is the longest problem in the data; the context-length axis starts
/// there because a smaller `max_seq` cannot encode the data at all.
pub fn axis_points(axis: Axis, seed: u64, needed_seq: usize) -> Vec<(String, usize, ArchConfig)> {
    let base = base_config(seed);
    let mut out: Vec<(String, usize, ArchConfig)> = Vec::new();
    match axis {
        Axis::Width => {
            for (d, heads) in [(12usize, 2usize), (24, 2), (48, 4), (96, 8)] {
                let mut cfg = base.clone();
                cfg.d_model = d;
                cfg.n_heads = heads;
                out.push((format!("width={d}"), d, cfg));
            }
        }
        Axis::Depth => {
            for blocks in [1usize, 2, 3] {
                let mut cfg = base.clone();
                cfg.attention_blocks = blocks;
                out.push((format!("depth={blocks}"), blocks, cfg));
            }
        }
        Axis::LatentIterations => {
            for steps in [1usize, 2, 4, 8] {
                let mut cfg = base.clone();
                cfg.recurrence_steps = steps;
                out.push((format!("latent_iterations={steps}"), steps, cfg));
            }
        }
        Axis::ContextLength => {
            // the axis starts at the longest problem the data contains (a smaller
            // `max_seq` cannot encode it) and keeps the base configuration's own `max_seq`
            // when it is at least that long, so the axis always contains the base point.
            let mut values = vec![needed_seq, base.max_seq, needed_seq + 8, needed_seq + 24];
            values.retain(|v| *v >= needed_seq);
            values.sort_unstable();
            values.dedup();
            for v in values {
                let mut cfg = base.clone();
                cfg.max_seq = v;
                out.push((format!("context_length={v}"), v, cfg));
            }
        }
        Axis::MemorySlots => {
            for slots in [0usize, 4, 8] {
                let mut cfg = base.clone();
                cfg.memory_slots = slots;
                out.push((format!("memory_slots={slots}"), slots, cfg));
            }
        }
    }
    out
}

/// One measured point of a sweep: one configuration, one seed.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepPoint {
    /// The point's label (`width=48`, …).
    pub label: String,
    /// The axis value.
    pub axis_value: usize,
    /// The seed the point was trained with.
    pub seed: u64,
    /// The configuration that was trained.
    pub config: ArchConfig,
    /// Trainable scalars (exact count from the built module).
    pub params: usize,
    /// The parameter values' own memory, in bytes (f32).
    pub parameter_bytes: u64,
    /// The optimizer and gradient memory, in bytes (AdamW moments + gradient buffer).
    pub optimizer_bytes: u64,
    /// The estimated activation bytes of one forward pass at `seq_len`.
    pub activation_bytes_per_example: u64,
    /// The estimated multiply-accumulates of one forward pass at `seq_len`.
    pub macs_per_example: u64,
    /// The sequence length the two estimates assume.
    pub seq_len: usize,
    /// The epochs the point was trained for.
    pub epochs: usize,
    /// Measured wall-clock seconds of the training loop.
    pub train_seconds: f64,
    /// Measured examples per second of training.
    pub examples_per_second: f64,
    /// Measured milliseconds per optimizer step.
    pub step_millis: f64,
    /// Measured milliseconds per forward pass (inference latency).
    pub inference_millis: f64,
    /// Exact-match accuracy on the training split after training.
    pub train_exact: f64,
    /// Exact-match accuracy on the held-out benchmark.
    pub test_exact: f64,
    /// Slot accuracy on the held-out benchmark.
    pub test_slot_accuracy: f64,
}

/// One row of an axis report: a point aggregated over its seeds.
#[derive(Clone, Debug, PartialEq)]
pub struct SweepRow {
    /// The point's label.
    pub label: String,
    /// The axis value.
    pub axis_value: usize,
    /// How many seeds the row is over.
    pub seeds: usize,
    /// Trainable scalars.
    pub params: usize,
    /// Parameter memory, in bytes.
    pub parameter_bytes: u64,
    /// Optimizer and gradient memory, in bytes.
    pub optimizer_bytes: u64,
    /// Estimated activation bytes of one forward pass.
    pub activation_bytes_per_example: u64,
    /// Estimated multiply-accumulates of one forward pass.
    pub macs_per_example: u64,
    /// The epochs each seed was trained for.
    pub epochs: usize,
    /// Mean measured training seconds over the seeds.
    pub train_seconds: f64,
    /// Mean measured examples per second.
    pub examples_per_second: f64,
    /// Mean measured step milliseconds.
    pub step_millis: f64,
    /// Mean measured inference milliseconds.
    pub inference_millis: f64,
    /// Mean training-split exact match with its 95 % bootstrap interval over the seeds.
    pub train_exact: Interval,
    /// Mean benchmark exact match with its 95 % bootstrap interval over the seeds.
    pub test_exact: Interval,
    /// The paired difference of `test_exact` against the base point, with its 95 %
    /// interval. `None` for the base point itself.
    pub vs_base: Option<Interval>,
    /// True when `vs_base` exists and its interval excludes zero.
    pub distinguishable_from_base: bool,
}

/// The sweep of one axis.
#[derive(Clone, Debug, PartialEq)]
pub struct AxisReport {
    /// The axis name.
    pub axis: String,
    /// The label of the base point (the point that equals the base configuration).
    pub base_label: String,
    /// The rows, in axis order.
    pub rows: Vec<SweepRow>,
}

impl AxisReport {
    /// The row of the base point.
    pub fn base_row(&self) -> Option<&SweepRow> {
        self.rows.iter().find(|r| r.label == self.base_label)
    }
}

/// Train one configuration for one seed and hand the task (and so the trained model)
/// back, with the measured wall-clock seconds of the training loop.
///
/// The loop is the F14 ablation's: F09 [`Trainer`], F07 `AdamW` with `weight_decay = 0`
/// and `MissingGradPolicy::Skip` (a per-domain head no example of a batch uses has no
/// gradient), a constant learning rate, and the F14 [`ReasoningTask`].
pub fn train_task(
    cfg: &ArchConfig,
    train: &[EncodedExample],
    test: &[EncodedExample],
    epochs: usize,
    batch_size: usize,
    seed: u64,
    lr: f32,
) -> Result<(ReasoningTask, f64)> {
    if epochs == 0 {
        return Err(Error::Shape("train_task: epochs must be >= 1".to_string()));
    }
    if train.is_empty() || test.is_empty() {
        return Err(Error::Shape(
            "train_task: the train and test splits must both be non-empty".to_string(),
        ));
    }
    let model = ReasoningNet::new(cfg.clone())?;
    let named = named_parameters(&model)?;
    if named.is_empty() {
        return Err(Error::State(
            "train_task: the model has no trainable parameter".to_string(),
        ));
    }
    let mut task = ReasoningTask::new(model, train.to_vec(), test.to_vec(), batch_size, seed)?;
    let mut optim = AdamW::new(AdamWConfig {
        weight_decay: 0.0,
        missing_grad: MissingGradPolicy::Skip,
        ..AdamWConfig::new(lr)
    })?;
    let schedule = ConstantLr::new(lr)?;
    let mut trainer = Trainer::new(TrainerConfig::new(epochs, seed))?;
    let start = Instant::now();
    trainer.run(&mut task, &mut optim, &schedule)?;
    let seconds = start.elapsed().as_secs_f64();
    Ok((task, seconds))
}

/// Train one point (one configuration, one seed) and measure it.
pub fn run_point(
    label: &str,
    axis_value: usize,
    cfg: &ArchConfig,
    train: &[EncodedExample],
    test: &[EncodedExample],
    epochs: usize,
    batch_size: usize,
    seed: u64,
    lr: f32,
) -> Result<SweepPoint> {
    if epochs == 0 {
        return Err(Error::Shape("run_point: epochs must be >= 1".to_string()));
    }
    if train.is_empty() || test.is_empty() {
        return Err(Error::Shape(
            "run_point: the train and test splits must both be non-empty".to_string(),
        ));
    }
    let model = ReasoningNet::new(cfg.clone())?;
    let params = model.n_params()?;
    let seq_len = needed_seq(train, test);
    let est = estimate(cfg, seq_len)?;
    let batches_per_epoch = (train.len() + batch_size - 1) / batch_size;
    let (task, train_seconds) =
        train_task(cfg, train, test, epochs, batch_size, seed, lr)?;

    let train_eval = evaluate(task.net(), train)?;
    let test_eval = evaluate(task.net(), test)?;
    let inference_millis = measure_forward_millis(task.net(), test, 3)?;

    let examples = (epochs * train.len()) as f64;
    let steps = (epochs * batches_per_epoch).max(1) as f64;
    Ok(SweepPoint {
        label: label.to_string(),
        axis_value,
        seed,
        config: cfg.clone(),
        params,
        parameter_bytes: parameter_bytes(params),
        optimizer_bytes: optimizer_state_bytes(params),
        activation_bytes_per_example: est.activation_bytes_per_example,
        macs_per_example: est.macs_per_example,
        seq_len,
        epochs,
        train_seconds,
        examples_per_second: if train_seconds > 0.0 {
            examples / train_seconds
        } else {
            0.0
        },
        step_millis: 1000.0 * train_seconds / steps,
        inference_millis,
        train_exact: train_eval.exact_match,
        test_exact: test_eval.exact_match,
        test_slot_accuracy: test_eval.slot_accuracy,
    })
}

fn mean_of(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// Aggregate the points of one label over its seeds into one row.
pub fn summarise(label: &str, axis_value: usize, points: &[SweepPoint]) -> Result<SweepRow> {
    if points.is_empty() {
        return Err(Error::Shape(format!(
            "summarise: the point `{label}` has no seed"
        )));
    }
    let first = &points[0];
    let test: Vec<f64> = points.iter().map(|p| p.test_exact).collect();
    let train: Vec<f64> = points.iter().map(|p| p.train_exact).collect();
    let seed0 = first.seed;
    Ok(SweepRow {
        label: label.to_string(),
        axis_value,
        seeds: points.len(),
        params: first.params,
        parameter_bytes: first.parameter_bytes,
        optimizer_bytes: first.optimizer_bytes,
        activation_bytes_per_example: first.activation_bytes_per_example,
        macs_per_example: first.macs_per_example,
        epochs: first.epochs,
        train_seconds: mean_of(&points.iter().map(|p| p.train_seconds).collect::<Vec<_>>()),
        examples_per_second: mean_of(
            &points.iter().map(|p| p.examples_per_second).collect::<Vec<_>>(),
        ),
        step_millis: mean_of(&points.iter().map(|p| p.step_millis).collect::<Vec<_>>()),
        inference_millis: mean_of(&points.iter().map(|p| p.inference_millis).collect::<Vec<_>>()),
        train_exact: bootstrap_ci(&train, 0.95, 2000, seed0 ^ 0x51ED_1001)?,
        test_exact: bootstrap_ci(&test, 0.95, 2000, seed0 ^ 0x51ED_1002)?,
        vs_base: None,
        distinguishable_from_base: false,
    })
}

/// Run one axis over `seeds`, at matched steps and (optionally) at matched compute.
///
/// `match_compute = false` trains every point for `epochs` epochs. `true` gives each
/// point the epochs that fit the base point's total training multiply-accumulates.
pub fn run_axis(
    axis: Axis,
    train: &[EncodedExample],
    test: &[EncodedExample],
    epochs: usize,
    batch_size: usize,
    lr: f32,
    seeds: &[u64],
    match_compute: bool,
) -> Result<AxisReport> {
    if seeds.is_empty() {
        return Err(Error::Shape("run_axis: no seed".to_string()));
    }
    let needed = needed_seq(train, test);
    let points = axis_points(axis, seeds[0], needed);
    let base_label = points
        .iter()
        .find(|(_, _, cfg)| *cfg == base_config(seeds[0]))
        .map(|(l, _, _)| l.clone())
        .unwrap_or_else(|| points[0].0.clone());
    let base_cfg = base_config(seeds[0]);
    let base_macs = estimate(&base_cfg, needed)?.macs_per_example;
    let reference = epochs as u64 * train.len() as u64 * base_macs;

    let mut rows: Vec<SweepRow> = Vec::new();
    let mut per_seed: Vec<(String, Vec<f64>)> = Vec::new();
    for (label, value, cfg) in &points {
        let macs = estimate(cfg, needed)?.macs_per_example;
        let epochs_v = if match_compute {
            matched_epochs(reference, train.len(), macs)
        } else {
            epochs
        };
        let mut pts: Vec<SweepPoint> = Vec::new();
        for &seed in seeds {
            let mut c = cfg.clone();
            c.seed = seed;
            c.validate()?;
            pts.push(run_point(label, *value, &c, train, test, epochs_v, batch_size, seed, lr)?);
        }
        let row = summarise(label, *value, &pts)?;
        per_seed.push((label.clone(), pts.iter().map(|p| p.test_exact).collect()));
        rows.push(row);
    }

    // The paired comparison against the base point, over the same seeds in the same
    // order (the seed list is shared by every point of the axis).
    let base_values: Vec<f64> = per_seed
        .iter()
        .find(|(l, _)| *l == base_label)
        .map(|(_, v)| v.clone())
        .unwrap_or_default();
    if base_values.len() == seeds.len() {
        for (i, row) in rows.iter_mut().enumerate() {
            if row.label == base_label {
                continue;
            }
            if let Some((_, values)) = per_seed.get(i) {
                let diff = paired_bootstrap(values, &base_values, 0.95, 2000, 0x9E37_79B9)?;
                row.distinguishable_from_base = diff.excludes_zero();
                row.vs_base = Some(diff);
            }
        }
    }

    Ok(AxisReport {
        axis: axis.name().to_string(),
        base_label,
        rows,
    })
}

/// One row of the dataset-scaling curve: one volume stage, trained and scored on the
/// frozen benchmark.
#[derive(Clone, Debug, PartialEq)]
pub struct VolumeRow {
    /// The stage name (`v1`..`v4`).
    pub stage: String,
    /// Problems per template the stage generated.
    pub per_template: usize,
    /// Training examples the stage gave the model.
    pub train_examples: usize,
    /// The epochs the model was trained for (the same for every stage).
    pub epochs: usize,
    /// How many seeds the row is over.
    pub seeds: usize,
    /// Trainable scalars (the same model at every stage).
    pub params: usize,
    /// Estimated multiply-accumulates per example.
    pub macs_per_example: u64,
    /// Mean measured training seconds.
    pub train_seconds: f64,
    /// Mean training-split exact match with its 95 % interval over the seeds.
    pub train_exact: Interval,
    /// Mean benchmark exact match with its 95 % interval over the seeds.
    pub test_exact: Interval,
    /// The paired difference against the smallest stage, with its 95 % interval.
    pub vs_smallest: Option<Interval>,
    /// True when `vs_smallest` exists and excludes zero.
    pub distinguishable_from_smallest: bool,
}

/// Train one fixed configuration on every volume stage and score it on the frozen
/// benchmark — the dataset-scaling curve.
///
/// `stages` is `(name, per_template, train_examples)` in increasing volume order. Every
/// stage trains the same configuration for the same number of epochs with the same
/// seeds; only the amount of training data changes. The paired comparison is against
/// the first (smallest) stage, over the same seeds.
pub fn run_dataset_curve(
    stages: &[(String, usize, Vec<EncodedExample>)],
    test: &[EncodedExample],
    cfg: &ArchConfig,
    epochs: usize,
    batch_size: usize,
    lr: f32,
    seeds: &[u64],
) -> Result<Vec<VolumeRow>> {
    if stages.is_empty() {
        return Err(Error::Shape("run_dataset_curve: no stage".to_string()));
    }
    if seeds.is_empty() {
        return Err(Error::Shape("run_dataset_curve: no seed".to_string()));
    }
    let mut rows: Vec<VolumeRow> = Vec::new();
    let mut per_seed: Vec<Vec<f64>> = Vec::new();
    for (name, per_template, train) in stages {
        let mut pts: Vec<SweepPoint> = Vec::new();
        for &seed in seeds {
            let mut c = cfg.clone();
            c.seed = seed;
            c.validate()?;
            pts.push(run_point(name, *per_template, &c, train, test, epochs, batch_size, seed, lr)?);
        }
        let row = summarise(name, *per_template, &pts)?;
        let test_values: Vec<f64> = pts.iter().map(|p| p.test_exact).collect();
        let train_values: Vec<f64> = pts.iter().map(|p| p.train_exact).collect();
        per_seed.push(test_values.clone());
        rows.push(VolumeRow {
            stage: name.clone(),
            per_template: *per_template,
            train_examples: train.len(),
            epochs,
            seeds: seeds.len(),
            params: row.params,
            macs_per_example: row.macs_per_example,
            train_seconds: row.train_seconds,
            train_exact: bootstrap_ci(&train_values, 0.95, 2000, seeds[0] ^ 0x51ED_2001)?,
            test_exact: bootstrap_ci(&test_values, 0.95, 2000, seeds[0] ^ 0x51ED_2002)?,
            vs_smallest: None,
            distinguishable_from_smallest: false,
        });
    }
    if let Some(smallest) = per_seed.first().cloned() {
        if smallest.len() == seeds.len() {
            for (i, row) in rows.iter_mut().enumerate().skip(1) {
                if let Some(values) = per_seed.get(i) {
                    let diff = paired_bootstrap(values, &smallest, 0.95, 2000, 0x9E37_79BA)?;
                    row.distinguishable_from_smallest = diff.excludes_zero();
                    row.vs_smallest = Some(diff);
                }
            }
        }
    }
    Ok(rows)
}

/// Train one configuration and evaluate it with the **extended** metrics of
/// [`crate::scaling::metrics`] on the held-out examples.
///
/// This is the same training loop as [`run_point`]; it exists because the extended
/// metrics need the trained model, which [`run_point`] does not hand back.
pub fn train_and_evaluate_extended(
    cfg: &ArchConfig,
    train: &[EncodedExample],
    test: &[EncodedExample],
    meta: &[crate::scaling::metrics::ExampleMeta],
    permuted: &[Option<EncodedExample>],
    epochs: usize,
    batch_size: usize,
    seed: u64,
    lr: f32,
) -> Result<(SweepPoint, crate::scaling::metrics::ExtendedReport)> {
    if epochs == 0 {
        return Err(Error::Shape("train_and_evaluate_extended: epochs must be >= 1".to_string()));
    }
    if train.is_empty() || test.is_empty() {
        return Err(Error::Shape(
            "train_and_evaluate_extended: the splits must both be non-empty".to_string(),
        ));
    }
    let model = ReasoningNet::new(cfg.clone())?;
    let params = model.n_params()?;
    let seq_len = needed_seq(train, test);
    let est = estimate(cfg, seq_len)?;
    let batches_per_epoch = (train.len() + batch_size - 1) / batch_size;
    let (task, train_seconds) = train_task(cfg, train, test, epochs, batch_size, seed, lr)?;
    let train_eval = evaluate(task.net(), train)?;
    let test_eval = evaluate(task.net(), test)?;
    let inference_millis = measure_forward_millis(task.net(), test, 3)?;
    let extended = crate::scaling::metrics::evaluate_extended(task.net(), test, meta, permuted)?;

    let examples = (epochs * train.len()) as f64;
    let steps = (epochs * batches_per_epoch).max(1) as f64;
    let point = SweepPoint {
        label: "extended".to_string(),
        axis_value: 0,
        seed,
        config: cfg.clone(),
        params,
        parameter_bytes: parameter_bytes(params),
        optimizer_bytes: optimizer_state_bytes(params),
        activation_bytes_per_example: est.activation_bytes_per_example,
        macs_per_example: est.macs_per_example,
        seq_len,
        epochs,
        train_seconds,
        examples_per_second: if train_seconds > 0.0 { examples / train_seconds } else { 0.0 },
        step_millis: 1000.0 * train_seconds / steps,
        inference_millis,
        train_exact: train_eval.exact_match,
        test_exact: test_eval.exact_match,
        test_slot_accuracy: test_eval.slot_accuracy,
    };
    Ok((point, extended))
}
