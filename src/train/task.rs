//! The task-specific half of a training run (F09).
//!
//! The engine owns everything generic — the loop, the mode transitions, the order of
//! forward/loss/backward/clip/step/zero-grad, gradient accumulation, clipping, the
//! counters, validation, metrics aggregation, logging, callbacks, early stopping and
//! the failure policy. A [`Task`] supplies only what only the task can know:
//!
//! | method | what it is |
//! | --- | --- |
//! | [`Task::model`] | the module tree whose parameters are trained and whose mode is switched |
//! | [`Task::batches_per_epoch`] | how many batches one epoch of a split has |
//! | [`Task::batch`] | the batch at `(split, epoch, index)` — *deterministic* in those three values |
//! | [`Task::forward`] | the model forward, recording into the graph the engine hands it |
//! | [`Task::loss`] | the scalar loss of one batch |
//! | [`Task::loss_weight`] | how many samples/tokens the loss was averaged over |
//! | [`Task::metrics`] | the per-batch metrics and their weights |
//!
//! Because [`Task::batch`] is a pure function of `(split, epoch, index)` and the epoch's
//! order comes from the seed the engine passes to [`Task::set_seed`], a resumed run
//! reproduces exactly the batches the interrupted run would have seen. Nothing in the
//! task may read a global seed or a clock for that reason.

use crate::autograd::{Graph, Var};
use crate::core::error::Result;
use crate::data::dataset::Split;
use crate::nn::module::Mode;
use crate::nn::Module;

use super::metrics::MetricSample;

/// One training or validation task.
///
/// `Batch` is whatever the task needs for one step (a `data::Batch`, a tensor pair, an
/// index list) and `Output` is whatever its forward produces — the engine never looks
/// inside either.
pub trait Task {
    /// One prepared batch.
    type Batch;
    /// The model output of one batch.
    type Output;

    /// A short name for logs and reports.
    fn name(&self) -> &'static str;

    /// The module tree the engine trains: it reads the named parameters from it and
    /// switches its mode with [`crate::nn::set_mode`].
    fn model(&self) -> &dyn Module;

    /// The seed of the run, handed over once before the loop starts.
    ///
    /// A task that shuffles derives its epoch order from `(seed, epoch)` — never from a
    /// global — so that a resumed run repeats the same order. The default does nothing.
    fn set_seed(&mut self, seed: u64) {
        let _ = seed;
    }

    /// The number of batches in one epoch of `split`.
    fn batches_per_epoch(&self, split: Split) -> usize;

    /// The batch at `index` of epoch `epoch` of `split`.
    ///
    /// Must be deterministic in `(split, epoch, index)`: the same triple returns the
    /// same data, whatever ran before. That is what makes a resumed run reproducible.
    fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<Self::Batch>;

    /// Run the model forward for `batch`, recording into `graph`.
    ///
    /// `mode` is the mode the engine has set on the model (`Mode::Train` in the training
    /// loop, `Mode::Eval` in validation). The engine calls `set_mode` on
    /// [`Task::model`] before it calls this, so a layer that is mode-aware reads its own
    /// cell; the argument is here for a task that branches itself.
    fn forward(&self, graph: &mut Graph, batch: &Self::Batch, mode: Mode) -> Result<Self::Output>;

    /// The **scalar** loss of `output` on `batch`.
    ///
    /// A tensor with more than one element is a task contract violation and stops the
    /// run with [`crate::train::TrainFailureKind::Task`].
    fn loss(&self, graph: &mut Graph, batch: &Self::Batch, output: &Self::Output) -> Result<Var>;

    /// The number of samples (or tokens) the loss was averaged over.
    ///
    /// This is the weight of the loss in the epoch mean and in the validation mean, so
    /// a batch of 4 samples weighs twice a batch of 2. Must be finite and `>= 0`.
    fn loss_weight(&self, batch: &Self::Batch) -> Result<f64>;

    /// The per-batch metrics, each a mean and the weight it covers.
    ///
    /// The default reports nothing; the engine's own `loss` metric is aggregated
    /// separately from [`Task::loss_weight`].
    fn metrics(
        &self,
        batch: &Self::Batch,
        output: &Self::Output,
        loss: f32,
    ) -> Result<Vec<MetricSample>> {
        let _ = (batch, output, loss);
        Ok(Vec::new())
    }
}
