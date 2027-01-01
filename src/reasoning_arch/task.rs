//! F14 — the training task: F13 records → batches → the F09 `Task` trait.
//!
//! The task is the only place the reasoning data meets the model. It converts a
//! [`ReasoningRecord`] into an [`EncodedExample`] (canonical text → byte tokens, oracle
//! answer → answer classes), batches the examples deterministically from
//! `(split, epoch, index)`, and defines the loss and the metrics.
//!
//! ## The loss
//!
//! For each example the model emits `[answer_slots, answer_classes]` logits and the
//! loss is the **probability-MSE loss** over all slots (see [`answer_loss`]):
//! `mean((softmax(logits) − one_hot)²)`. It is not the cross-entropy — the F03 graph
//! exposes no `log`/`exp` node — and the reason for choosing it over the cheaper
//! `1 − p[target]` surrogate is recorded with the measurement in
//! `docs/REASONING_ARCH_CONTRACT.md` §4 and §7.
//!
//! ## The metrics
//!
//! `exact_match` — the decoded argmax answer, normalised exactly
//! ([`super::encoding::normalize_answer`]), equals the normalised target answer;
//! `well_formed` — the decoded argmax slots form a well-formed answer string (pads only
//! at the end, characters in the alphabet); `slot_accuracy` — the fraction of answer
//! slots whose argmax equals the target class.

use crate::autograd::{Graph, Var};
use crate::core::{Error, Result};
use crate::core::shape::Shape;
use crate::data::dataset::Split;
use crate::data::sampler::{epoch_seed, SplitMix64};
use crate::nn::module::{ForwardCtx, Mode};
use crate::nn::Module;
use crate::reasoning::schema::ReasoningRecord;
use crate::tensor::Tensor;
use crate::train::{MetricSample, Task};

use super::config::ArchConfig;
use super::encoding::{
    answer_text, decode_answer, normalize_answer, EncodedExample, PAD_CLASS,
};
use super::model::{ModelOutput, ReasoningNet};

/// Convert F13 records into model examples.
///
/// The answer comes from the oracle ([`answer_text`]), never from a model: a record is
/// oracle-verified in F13, and this recomputes it so a stale target cannot train.
pub fn examples_from_records(
    records: &[ReasoningRecord],
    cfg: &ArchConfig,
) -> Result<Vec<EncodedExample>> {
    cfg.validate()?;
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        let canonical = r.canonical();
        let answer = answer_text(&r.problem)?;
        let ex = EncodedExample::new(
            &canonical,
            r.domain,
            &answer,
            r.template.name(),
            cfg.max_seq,
            cfg.answer_slots,
        )?;
        out.push(ex);
    }
    Ok(out)
}

/// The probability-MSE loss of one example's logits against its target classes.
///
/// With `p = softmax(logits)` and `y` the one-hot target over **all** slots:
///
/// ```text
/// L = (1 / (S · C)) · Σ_s Σ_c (p[s, c] − y[s, c])²
/// ```
///
/// It is `0` exactly when every slot puts all its probability on its target class and
/// is bounded in `[0, 2]`. The pad slots are part of the target ([`PAD_CLASS`] is a
/// class): the decoder only stops at a pad class, so a model that never predicts pad
/// could never produce an exact answer.
///
/// It is **not** the cross-entropy: the F03 graph exposes no `log`/`exp` node, so the
/// log-likelihood form cannot be written on the tape without adding an autograd op,
/// which F14 does not do. Unlike the complementary loss `1 − p[target]` (whose gradient
/// vanishes once a wrong class is confidently predicted), this loss keeps a gradient
/// `2(p − y)` against confident mistakes; it was chosen after that saturation was
/// measured on the probe runs recorded in `docs/REASONING_ARCH_CONTRACT.md` §7.
///
/// `logits` is `[answer_slots, answer_classes]`; `target` has one class per slot.
pub fn answer_loss(graph: &mut Graph, logits: &Var, target: &[usize]) -> Result<Var> {
    let dims = logits.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(Error::Shape(format!(
            "answer_loss: expected rank-2 logits [slots, classes], got {dims:?}"
        )));
    }
    let (slots, classes) = (dims[0], dims[1]);
    if target.len() != slots {
        return Err(Error::Shape(format!(
            "answer_loss: {} target classes for {slots} slots",
            target.len()
        )));
    }
    let mut neg_target = vec![0f32; slots * classes];
    for (s, &t) in target.iter().enumerate() {
        if t >= classes {
            return Err(Error::Shape(format!(
                "answer_loss: target class {t} is outside the {classes} classes"
            )));
        }
        neg_target[s * classes + t] = -1.0;
    }
    let shape = Shape::new(vec![slots, classes]);
    let p = graph.softmax(logits)?;
    let t = graph.leaf(Tensor::from_vec(shape, neg_target)?, false);
    let diff = graph.add(&p, &t)?;
    let sq = graph.mul(&diff, &diff)?;
    let total = graph.sum(&sq)?;
    graph.mul_scalar(&total, 1.0f32 / (slots * classes) as f32)
}

/// The argmax answer classes of a `[slots, classes]` logit tensor.
pub fn argmax_classes(logits: &Var) -> Result<Vec<usize>> {
    let dims = logits.shape().dims().to_vec();
    if dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
        return Err(Error::Shape(format!(
            "argmax_classes: expected rank-2 logits, got {dims:?}"
        )));
    }
    let (slots, classes) = (dims[0], dims[1]);
    let data = logits.host_data()?;
    let mut out = Vec::with_capacity(slots);
    for s in 0..slots {
        let row = &data[s * classes..(s + 1) * classes];
        let mut best = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (c, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best = c;
            }
        }
        out.push(best);
    }
    Ok(out)
}

/// One batch of encoded examples.
#[derive(Clone, Debug)]
pub struct ReasoningBatch {
    /// The examples of the batch, in batch order.
    pub examples: Vec<EncodedExample>,
}

/// The forward output of one batch: one logits tensor per example, plus the steps each
/// example's pass used.
pub struct ReasoningOutput {
    /// `[answer_slots, answer_classes]` logits, one per example.
    pub logits: Vec<Var>,
    /// Refinement steps used, one per example.
    pub steps: Vec<usize>,
}

/// The F09 training task over the F13 reasoning data.
pub struct ReasoningTask {
    model: ReasoningNet,
    train: Vec<EncodedExample>,
    validation: Vec<EncodedExample>,
    batch_size: usize,
    seed: u64,
}

fn permutation(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    order
}

impl ReasoningTask {
    /// Build a task from a model and its train/validation examples.
    pub fn new(
        model: ReasoningNet,
        train: Vec<EncodedExample>,
        validation: Vec<EncodedExample>,
        batch_size: usize,
        seed: u64,
    ) -> Result<ReasoningTask> {
        if batch_size == 0 {
            return Err(Error::Shape("ReasoningTask: batch_size must be >= 1".to_string()));
        }
        if train.is_empty() {
            return Err(Error::Shape("ReasoningTask: the train split is empty".to_string()));
        }
        Ok(ReasoningTask { model, train, validation, batch_size, seed })
    }

    /// The model the task trains.
    pub fn net(&self) -> &ReasoningNet {
        &self.model
    }

    /// The training examples.
    pub fn train_examples(&self) -> &[EncodedExample] {
        &self.train
    }

    /// The validation examples.
    pub fn validation_examples(&self) -> &[EncodedExample] {
        &self.validation
    }

    fn examples(&self, split: Split) -> Result<&[EncodedExample]> {
        match split {
            Split::Train => Ok(&self.train),
            Split::Validation => Ok(&self.validation),
            Split::Test => Err(Error::Other(
                "ReasoningTask: the test split is evaluated by `eval`, not by the trainer"
                    .to_string(),
            )),
        }
    }
}

impl Task for ReasoningTask {
    type Batch = ReasoningBatch;
    type Output = ReasoningOutput;

    fn name(&self) -> &'static str {
        "reasoning-arch"
    }

    fn model(&self) -> &dyn Module {
        &self.model
    }

    fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    fn batches_per_epoch(&self, split: Split) -> usize {
        match self.examples(split) {
            Ok(ex) => (ex.len() + self.batch_size - 1) / self.batch_size,
            Err(_) => 0,
        }
    }

    fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<ReasoningBatch> {
        let examples = self.examples(split)?;
        let order = permutation(examples.len(), epoch_seed(self.seed, epoch));
        let start = index * self.batch_size;
        if start >= examples.len() {
            return Err(Error::Shape(format!(
                "ReasoningTask: batch {index} starts at {start}, the split has {} examples",
                examples.len()
            )));
        }
        let end = (start + self.batch_size).min(examples.len());
        let mut batch = Vec::with_capacity(end - start);
        for &i in &order[start..end] {
            batch.push(examples[i].clone());
        }
        Ok(ReasoningBatch { examples: batch })
    }

    fn forward(
        &self,
        graph: &mut Graph,
        batch: &ReasoningBatch,
        mode: Mode,
    ) -> Result<ReasoningOutput> {
        let _ = mode;
        let mut logits = Vec::with_capacity(batch.examples.len());
        let mut steps = Vec::with_capacity(batch.examples.len());
        for ex in &batch.examples {
            let mut ctx = ForwardCtx::new(graph);
            let ModelOutput { logits: lg, steps_used } =
                self.model.forward_problem(&mut ctx, &ex.problem)?;
            logits.push(lg);
            steps.push(steps_used);
        }
        Ok(ReasoningOutput { logits, steps })
    }

    fn loss(
        &self,
        graph: &mut Graph,
        batch: &ReasoningBatch,
        output: &ReasoningOutput,
    ) -> Result<Var> {
        if output.logits.len() != batch.examples.len() {
            return Err(Error::State(format!(
                "ReasoningTask: {} logits for {} examples",
                output.logits.len(),
                batch.examples.len()
            )));
        }
        let mut sum: Option<Var> = None;
        for (lg, ex) in output.logits.iter().zip(batch.examples.iter()) {
            let l = answer_loss(graph, lg, &ex.target)?;
            sum = Some(match sum {
                Some(s) => graph.add(&s, &l)?,
                None => l,
            });
        }
        let total = sum.ok_or_else(|| {
            Error::Shape("ReasoningTask: the loss of an empty batch is undefined".to_string())
        })?;
        graph.mul_scalar(&total, 1.0f32 / batch.examples.len() as f32)
    }

    fn loss_weight(&self, batch: &ReasoningBatch) -> Result<f64> {
        Ok(batch.examples.len() as f64)
    }

    fn metrics(
        &self,
        batch: &ReasoningBatch,
        output: &ReasoningOutput,
        loss: f32,
    ) -> Result<Vec<MetricSample>> {
        let _ = loss;
        if output.logits.len() != batch.examples.len() {
            return Err(Error::State(format!(
                "ReasoningTask: {} logits for {} examples",
                output.logits.len(),
                batch.examples.len()
            )));
        }
        let n = batch.examples.len() as f64;
        let mut exact = 0usize;
        let mut well_formed = 0usize;
        let mut slots_right = 0usize;
        let mut slots_total = 0usize;
        for (lg, ex) in output.logits.iter().zip(batch.examples.iter()) {
            let classes = argmax_classes(lg)?;
            for (s, &c) in classes.iter().enumerate() {
                if ex.target.get(s) != Some(&PAD_CLASS) {
                    slots_total += 1;
                    if ex.target.get(s) == Some(&c) {
                        slots_right += 1;
                    }
                }
            }
            match decode_answer(&classes) {
                Ok(text) => {
                    well_formed += 1;
                    match normalize_answer(&text) {
                        Ok(norm) if norm == ex.answer => exact += 1,
                        _ => {}
                    }
                }
                Err(_) => {}
            }
        }
        let slot_acc = if slots_total == 0 {
            0.0
        } else {
            slots_right as f64 / slots_total as f64
        };
        Ok(vec![
            MetricSample::mean("exact_match", exact as f64 / n, n)?,
            MetricSample::mean("well_formed", well_formed as f64 / n, n)?,
            MetricSample::mean("slot_accuracy", slot_acc, n)?,
        ])
    }
}
