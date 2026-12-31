//! Callbacks: the hooks a caller can attach to a training run (F09).
//!
//! A [`Callback`] observes the run. The engine calls it in **registration order**, at
//! five points:
//!
//! ```text
//! on_train_begin
//!   on_epoch_begin
//!     on_step_end          (once per optimizer step, after the update and zero_grad)
//!   on_epoch_end           (after validation and the early-stopping decision)
//! on_train_end
//! ```
//!
//! A callback returns a `Result`: an error from a callback stops the run with that
//! error. It never receives `&mut` access to the trainer, so it cannot corrupt the
//! counters or the optimizer state — it records, logs or reports.
//!
//! Logging and the progress bar are not callbacks: they are driven by
//! [`crate::train::TrainerConfig::log_every`] and `progress`, so a run can be made
//! quiet without removing a callback. [`HistoryCallback`] is the one built-in callback
//! — it keeps the epoch records and the step records in memory, which is what a report
//! or a test wants.

use crate::core::error::Result;

use super::engine::{EpochRecord, StepInfo};

/// The start of a run, before any batch.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainBeginInfo {
    /// The task name.
    pub task: &'static str,
    /// The seed the run uses.
    pub seed: u64,
    /// The configured epoch count.
    pub epochs: usize,
    /// The configured step limit.
    pub max_steps: Option<usize>,
    /// The epoch the run starts from (0 for a fresh run).
    pub start_epoch: usize,
    /// The optimizer step the run starts from.
    pub start_step: usize,
    /// The number of named trainable parameters.
    pub parameters: usize,
}

/// The start of one epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct EpochBeginInfo {
    /// The epoch index.
    pub epoch: usize,
    /// How many training batches the epoch has.
    pub batches: usize,
}

/// The end of one epoch, after validation and the early-stopping decision.
#[derive(Clone, Debug, PartialEq)]
pub struct EpochEndInfo<'a> {
    /// The epoch index.
    pub epoch: usize,
    /// The record of the epoch: losses, metrics, validation, timings.
    pub record: &'a EpochRecord,
    /// True when the run stops after this epoch (a step limit or early stopping).
    pub will_stop: bool,
}

/// The end of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainEndInfo {
    /// How many epochs this call ran.
    pub epochs_run: usize,
    /// The total number of completed optimizer steps.
    pub global_steps: usize,
    /// True when early stopping ended the run.
    pub stopped_early: bool,
    /// Why the run ended (`"completed"`, `"max-steps"`, `"early-stopped"`).
    pub stop_reason: &'static str,
}

/// A hook into the training loop.
///
/// Every method has an empty default, so a callback implements only the points it
/// cares about.
pub trait Callback {
    /// Before the first batch of the run.
    fn on_train_begin(&mut self, _info: &TrainBeginInfo) -> Result<()> {
        Ok(())
    }

    /// Before the first batch of an epoch.
    fn on_epoch_begin(&mut self, _info: &EpochBeginInfo) -> Result<()> {
        Ok(())
    }

    /// After one optimizer step (the update, then `zero_grad`).
    fn on_step_end(&mut self, _info: &StepInfo) -> Result<()> {
        Ok(())
    }

    /// After an epoch, its validation pass and the early-stopping decision.
    fn on_epoch_end(&mut self, _info: &EpochEndInfo<'_>) -> Result<()> {
        Ok(())
    }

    /// After the last epoch of the run.
    fn on_train_end(&mut self, _info: &TrainEndInfo) -> Result<()> {
        Ok(())
    }
}

/// The built-in callback that keeps the epoch records and step records in memory.
#[derive(Clone, Debug, Default)]
pub struct HistoryCallback {
    records: Vec<EpochRecord>,
    steps: Vec<StepInfo>,
    train_begin: Option<TrainBeginInfo>,
    train_end: Option<TrainEndInfo>,
}

impl HistoryCallback {
    /// An empty history.
    pub fn new() -> HistoryCallback {
        HistoryCallback::default()
    }

    /// The epoch records, in epoch order.
    pub fn records(&self) -> &[EpochRecord] {
        &self.records
    }

    /// The step records, in step order.
    pub fn steps(&self) -> &[StepInfo] {
        &self.steps
    }

    /// The `on_train_begin` info, when the run started.
    pub fn train_begin(&self) -> Option<&TrainBeginInfo> {
        self.train_begin.as_ref()
    }

    /// The `on_train_end` info, when the run ended.
    pub fn train_end(&self) -> Option<&TrainEndInfo> {
        self.train_end.as_ref()
    }
}

impl Callback for HistoryCallback {
    fn on_train_begin(&mut self, info: &TrainBeginInfo) -> Result<()> {
        self.train_begin = Some(info.clone());
        Ok(())
    }

    fn on_step_end(&mut self, info: &StepInfo) -> Result<()> {
        self.steps.push(info.clone());
        Ok(())
    }

    fn on_epoch_end(&mut self, info: &EpochEndInfo<'_>) -> Result<()> {
        self.records.push(info.record.clone());
        Ok(())
    }

    fn on_train_end(&mut self, info: &TrainEndInfo) -> Result<()> {
        self.train_end = Some(info.clone());
        Ok(())
    }
}
