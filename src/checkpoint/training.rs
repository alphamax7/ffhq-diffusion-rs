//! The scalar side of a training checkpoint: step/epoch, optimizer, RNG and data cursor.
//!
//! Learned tensors live in the state dict; everything else a resumed run needs is a
//! scalar, stored in the checkpoint's metadata section under the keys below. The
//! scheduler is deliberately *not* stored as state: a learning-rate schedule is a pure
//! function of the step index (`src/optim/sched.rs`), so a resumed run recomputes it
//! from its configuration and the step. What is stored is a **descriptor** string
//! naming the schedule and its parameters, so a resume can check it is the same run.
//!
//! | key | meaning |
//! | --- | --- |
//! | `trainer.epoch` | completed epochs |
//! | `trainer.global_step` | completed optimizer steps of the trainer |
//! | `trainer.best_epoch` | epoch of the best monitored validation value (optional) |
//! | `trainer.best_metric` | the monitored metric's name (optional, with `best_epoch`) |
//! | `trainer.best_value` | the best value (optional, with `best_epoch`) |
//! | `trainer.epochs_without_improvement` | validation passes since the last improvement |
//! | `optimizer.step` | completed optimizer steps (drives bias correction) |
//! | `optimizer.lr` | the learning rate in force |
//! | `rng.state` | the sampler / task RNG state |
//! | `data.epoch` | the data loader's epoch |
//! | `data.cursor` | the data loader's cursor inside that epoch |
//! | `run.seed` | the run's seed |
//! | `scheduler.descriptor` | the schedule and its parameters (optional) |
//!
//! This module only knows `core` types and [`Checkpoint`]: the optimizer and the trainer
//! hand their values in and take them back out, so the format layer never has to import
//! the training layer.

use crate::core::{Error, Result};

use super::Checkpoint;

/// Metadata key: completed epochs.
pub const KEY_EPOCH: &str = "trainer.epoch";
/// Metadata key: completed optimizer steps of the trainer.
pub const KEY_GLOBAL_STEP: &str = "trainer.global_step";
/// Metadata key: the epoch of the best monitored validation value.
pub const KEY_BEST_EPOCH: &str = "trainer.best_epoch";
/// Metadata key: the name of the monitored metric.
pub const KEY_BEST_METRIC: &str = "trainer.best_metric";
/// Metadata key: the best monitored value.
pub const KEY_BEST_VALUE: &str = "trainer.best_value";
/// Metadata key: validation passes since the last improvement.
pub const KEY_WITHOUT_IMPROVEMENT: &str = "trainer.epochs_without_improvement";
/// Metadata key: completed optimizer steps.
pub const KEY_OPTIMIZER_STEP: &str = "optimizer.step";
/// Metadata key: the learning rate in force.
pub const KEY_OPTIMIZER_LR: &str = "optimizer.lr";
/// Metadata key: the RNG state.
pub const KEY_RNG_STATE: &str = "rng.state";
/// Metadata key: the data loader's epoch.
pub const KEY_DATA_EPOCH: &str = "data.epoch";
/// Metadata key: the data loader's cursor.
pub const KEY_DATA_CURSOR: &str = "data.cursor";
/// Metadata key: the run's seed.
pub const KEY_SEED: &str = "run.seed";
/// Metadata key: the learning-rate schedule descriptor.
pub const KEY_SCHEDULER: &str = "scheduler.descriptor";

/// The scalars of a resumable training run.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingState {
    /// Completed epochs.
    pub epoch: usize,
    /// Completed optimizer steps, as counted by the trainer.
    pub global_step: usize,
    /// The epoch of the best monitored validation value.
    pub best_epoch: Option<usize>,
    /// The monitored metric's name.
    pub best_metric: Option<String>,
    /// The best monitored value.
    pub best_value: Option<f64>,
    /// Validation passes since the last improvement.
    pub epochs_without_improvement: usize,
    /// Completed optimizer steps, as counted by the optimizer.
    pub optimizer_step: usize,
    /// The learning rate in force.
    pub optimizer_lr: f32,
    /// The RNG state.
    pub rng_state: u64,
    /// The data loader's epoch.
    pub data_epoch: usize,
    /// The data loader's cursor inside that epoch.
    pub data_cursor: usize,
    /// The run's seed.
    pub seed: u64,
    /// The learning-rate schedule descriptor, when one is recorded.
    pub scheduler: Option<String>,
}

impl TrainingState {
    /// The state of a run that has not started.
    pub fn new() -> TrainingState {
        TrainingState {
            epoch: 0,
            global_step: 0,
            best_epoch: None,
            best_metric: None,
            best_value: None,
            epochs_without_improvement: 0,
            optimizer_step: 0,
            optimizer_lr: 0.0,
            rng_state: 0,
            data_epoch: 0,
            data_cursor: 0,
            seed: 0,
            scheduler: None,
        }
    }

    /// Record a learning-rate schedule descriptor: the schedule's name and its
    /// parameters, e.g. `warmup_cosine(lr=0.001,warmup_steps=10,total_steps=100)`.
    pub fn with_scheduler(mut self, name: &str, params: &[(&str, String)]) -> TrainingState {
        self.scheduler = Some(scheduler_descriptor(name, params));
        self
    }

    /// Check the values before they are written: a non-finite learning rate or best
    /// value, or a best record that is only half filled in, is an error.
    pub fn validate(&self) -> Result<()> {
        if !self.optimizer_lr.is_finite() || self.optimizer_lr < 0.0 {
            return Err(Error::State(format!(
                "training state: optimizer.lr must be finite and >= 0, got {}",
                self.optimizer_lr
            )));
        }
        if let Some(v) = self.best_value {
            if !v.is_finite() {
                return Err(Error::State(format!(
                    "training state: trainer.best_value must be finite, got {v}"
                )));
            }
        }
        let have_epoch = self.best_epoch.is_some();
        let have_metric = self.best_metric.is_some();
        let have_value = self.best_value.is_some();
        if (have_epoch || have_metric || have_value)
            && !(have_epoch && have_metric && have_value)
        {
            return Err(Error::State(
                "training state: trainer.best_epoch, trainer.best_metric and \
                 trainer.best_value must be given together or not at all"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Write the scalars into a checkpoint's metadata.
    pub fn write_into(&self, checkpoint: &mut Checkpoint) -> Result<()> {
        self.validate()?;
        checkpoint.set_metadata(KEY_EPOCH, &self.epoch.to_string());
        checkpoint.set_metadata(KEY_GLOBAL_STEP, &self.global_step.to_string());
        checkpoint.set_metadata(KEY_WITHOUT_IMPROVEMENT, &self.epochs_without_improvement.to_string());
        checkpoint.set_metadata(KEY_OPTIMIZER_STEP, &self.optimizer_step.to_string());
        checkpoint.set_metadata(KEY_OPTIMIZER_LR, &self.optimizer_lr.to_string());
        checkpoint.set_metadata(KEY_RNG_STATE, &self.rng_state.to_string());
        checkpoint.set_metadata(KEY_DATA_EPOCH, &self.data_epoch.to_string());
        checkpoint.set_metadata(KEY_DATA_CURSOR, &self.data_cursor.to_string());
        checkpoint.set_metadata(KEY_SEED, &self.seed.to_string());
        match (&self.best_epoch, &self.best_metric, self.best_value) {
            (Some(epoch), Some(metric), Some(value)) => {
                checkpoint.set_metadata(KEY_BEST_EPOCH, &epoch.to_string());
                checkpoint.set_metadata(KEY_BEST_METRIC, metric);
                checkpoint.set_metadata(KEY_BEST_VALUE, &value.to_string());
            }
            _ => {}
        }
        if let Some(s) = &self.scheduler {
            checkpoint.set_metadata(KEY_SCHEDULER, s);
        }
        Ok(())
    }

    /// Read the scalars back out of a checkpoint's metadata.
    ///
    /// Strict: every required key must be present and parse, otherwise the checkpoint
    /// is rejected with the key that is wrong.
    pub fn read_from(checkpoint: &Checkpoint) -> Result<TrainingState> {
        let mut state = TrainingState::new();
        state.epoch = req_usize(checkpoint, KEY_EPOCH)?;
        state.global_step = req_usize(checkpoint, KEY_GLOBAL_STEP)?;
        state.epochs_without_improvement = req_usize(checkpoint, KEY_WITHOUT_IMPROVEMENT)?;
        state.optimizer_step = req_usize(checkpoint, KEY_OPTIMIZER_STEP)?;
        state.optimizer_lr = req_f32(checkpoint, KEY_OPTIMIZER_LR)?;
        state.rng_state = req_u64(checkpoint, KEY_RNG_STATE)?;
        state.data_epoch = req_usize(checkpoint, KEY_DATA_EPOCH)?;
        state.data_cursor = req_usize(checkpoint, KEY_DATA_CURSOR)?;
        state.seed = req_u64(checkpoint, KEY_SEED)?;
        let best_epoch = opt_usize(checkpoint, KEY_BEST_EPOCH)?;
        let best_metric = checkpoint.metadata_value(KEY_BEST_METRIC).map(|s| s.to_string());
        let best_value = opt_f64(checkpoint, KEY_BEST_VALUE)?;
        state.best_epoch = best_epoch;
        state.best_metric = best_metric;
        state.best_value = best_value;
        state.scheduler = checkpoint.metadata_value(KEY_SCHEDULER).map(|s| s.to_string());
        state.validate()?;
        Ok(state)
    }
}

impl Default for TrainingState {
    fn default() -> TrainingState {
        TrainingState::new()
    }
}

/// `name(lr=0.001,warmup_steps=10)` — a stable description of a learning-rate schedule.
pub fn scheduler_descriptor(name: &str, params: &[(&str, String)]) -> String {
    let body: Vec<String> = params
        .iter()
        .map(|(k, v)| format!("{k}={v}"))
        .collect();
    format!("{name}({})", body.join(","))
}

fn req<'a>(checkpoint: &'a Checkpoint, key: &str) -> Result<&'a str> {
    checkpoint.metadata_value(key).ok_or_else(|| {
        Error::Format(format!(
            "checkpoint metadata is missing the required key `{key}`"
        ))
    })
}

fn req_usize(checkpoint: &Checkpoint, key: &str) -> Result<usize> {
    let raw = req(checkpoint, key)?;
    raw.parse::<usize>()
        .map_err(|_| Error::Format(format!("checkpoint metadata `{key}` is not a number: `{raw}`")))
}

fn req_u64(checkpoint: &Checkpoint, key: &str) -> Result<u64> {
    let raw = req(checkpoint, key)?;
    raw.parse::<u64>()
        .map_err(|_| Error::Format(format!("checkpoint metadata `{key}` is not a number: `{raw}`")))
}

fn req_f32(checkpoint: &Checkpoint, key: &str) -> Result<f32> {
    let raw = req(checkpoint, key)?;
    raw.parse::<f32>()
        .map_err(|_| Error::Format(format!("checkpoint metadata `{key}` is not a float: `{raw}`")))
}

fn opt_usize(checkpoint: &Checkpoint, key: &str) -> Result<Option<usize>> {
    match checkpoint.metadata_value(key) {
        None => Ok(None),
        Some(raw) => raw.parse::<usize>().map(Some).map_err(|_| {
            Error::Format(format!("checkpoint metadata `{key}` is not a number: `{raw}`"))
        }),
    }
}

fn opt_f64(checkpoint: &Checkpoint, key: &str) -> Result<Option<f64>> {
    match checkpoint.metadata_value(key) {
        None => Ok(None),
        Some(raw) => raw.parse::<f64>().map(Some).map_err(|_| {
            Error::Format(format!("checkpoint metadata `{key}` is not a float: `{raw}`"))
        }),
    }
}
