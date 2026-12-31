//! The reusable training engine (F09).
//!
//! [`Trainer`] runs one [`Task`] through `optim` and `schedule` and returns a
//! [`TrainReport`]. Everything generic lives here; everything task-specific lives in
//! the [`Task`] implementation (batch preparation, the model forward, the loss and the
//! metrics).
//!
//! ## The order of one optimizer step
//!
//! ```text
//! for each micro-batch of the accumulation window:
//!     batch          task.batch(Split::Train, epoch, index)
//!     forward        task.forward(&mut graph, &batch, Mode::Train)      // graph records
//!     loss           task.loss(&mut graph, &batch, &output)             // scalar, checked finite
//!     backward       graph.backward(&loss)                              // no graph reuse
//!     collect        Gradients::from_graph(&graph, &named)              // checked finite
//!     accumulate     accum.accumulate(&g)
//! then, once per step:
//!     scale          accum *= 1 / micro_batches     (the mean of the micro-batch losses)
//!     clip           optim::clip_grad_norm(&mut accum, max)             // when configured
//!     step           optim.step_scheduled(&named, &accum, schedule)
//!     zero_grad      optim.zero_grad(&mut accum)                        // after the step
//! ```
//!
//! The gradient buffer is one owned [`Gradients`] value on the trainer — there is no
//! global, no thread-local and no static. `zero_grad` runs **after** the update, which
//! is the order this engine documents and tests: the next window starts from a zeroed
//! buffer that still has its keys, so a parameter that received a gradient in the
//! previous step contributes a zero gradient, not a missing one.
//!
//! ## Modes
//!
//! The engine sets [`Mode::Train`] on `task.model()` before each epoch's training loop
//! and [`Mode::Eval`] before the validation pass. The model is left in [`Mode::Eval`]
//! when the run ends (the state a caller wants for inference).
//!
//! ## Validation
//!
//! The validation pass runs `task.forward` and `task.loss` in `Mode::Eval` on a fresh
//! `Graph` per batch and **never calls `backward`**. F03 has no global `no_grad` flag by
//! design (`docs/AUTOGRAD_CONTRACT.md` §1), so "no gradient recording" here means: no
//! backward, no gradient collection, no optimizer interaction — and the engine checks
//! `graph.has_backwarded()` after each validation batch and stops with a task-contract
//! failure if a task ever backwarded it. A validation pass therefore cannot move a
//! parameter, an optimizer moment or a counter.
//!
//! ## Failures
//!
//! A non-finite loss, a non-finite gradient, an out-of-memory allocation or a task
//! contract violation ends the run with a [`TrainError::Failure`] that names the kind,
//! the epoch, the step and the phase. The failing micro-batch is never applied: the
//! counters stay at the last completed step and the caller can inspect
//! [`Trainer::state`] to see exactly where the run stopped. Nothing panics and nothing
//! is swallowed.

use std::time::Instant;

use crate::autograd::Graph;
use crate::core::error::{Error, Result};
use crate::data::dataset::Split;
use crate::nn::module::Mode;
use crate::nn::{named_parameters, set_mode};
use crate::optim::{clip_grad_norm, Gradients, LrSchedule, Optimizer};
use crate::progress::Progress;

use super::callback::{
    Callback, EpochBeginInfo, EpochEndInfo, TrainBeginInfo, TrainEndInfo,
};
use super::config::{EarlyStopConfig, MetricMode, RunMetadata, TrainerConfig};
use super::error::{TrainError, TrainFailureKind, TrainPhase};
use super::metrics::MetricAccumulator;
use super::profiler::PhaseProfiler;
use super::task::Task;

/// Where a resumed run continues from, and what it has to remember to stay resumable.
///
/// `epoch` and `global_step` are the **counters**: `epoch` is the number of completed
/// epochs (so the next epoch index), `global_step` the number of completed optimizer
/// steps. `best` and `epochs_without_improvement` are the early-stopping state, which
/// has to survive a resume or a stopped-and-restarted run would restart its patience.
///
/// The struct is a plain value: [`Trainer::state`] hands out a copy and
/// [`Trainer::restore_state`] takes one. Persisting it to a file is F10's job.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainerState {
    /// Number of completed epochs.
    pub epoch: usize,
    /// Number of completed optimizer steps.
    pub global_step: usize,
    /// The best monitored validation value so far and the epoch it was seen in.
    pub best: Option<BestEpoch>,
    /// Validation passes since the last improvement.
    pub epochs_without_improvement: usize,
}

impl TrainerState {
    /// The state of a run that has not started.
    pub fn new() -> TrainerState {
        TrainerState {
            epoch: 0,
            global_step: 0,
            best: None,
            epochs_without_improvement: 0,
        }
    }
}

impl Default for TrainerState {
    fn default() -> TrainerState {
        TrainerState::new()
    }
}

/// The best value of the monitored metric and where it was seen.
#[derive(Clone, Debug, PartialEq)]
pub struct BestEpoch {
    /// The epoch the best value was observed in.
    pub epoch: usize,
    /// The metric that was monitored.
    pub metric: String,
    /// The best value.
    pub value: f64,
}

/// Why the run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    /// Every configured epoch ran.
    Completed,
    /// The `max_steps` limit was reached.
    MaxSteps,
    /// Early stopping ended the run.
    EarlyStopped,
}

impl StopReason {
    /// The stable name used in reports and callbacks.
    pub fn name(self) -> &'static str {
        match self {
            StopReason::Completed => "completed",
            StopReason::MaxSteps => "max-steps",
            StopReason::EarlyStopped => "early-stopped",
        }
    }
}

/// What one optimizer step did, as reported to callbacks.
#[derive(Clone, Debug, PartialEq)]
pub struct StepInfo {
    /// The epoch index.
    pub epoch: usize,
    /// The number of completed optimizer steps after this one (1-based).
    pub step: usize,
    /// The index of the last micro-batch of the window.
    pub batch: usize,
    /// The loss of the last micro-batch of the window.
    pub loss: f32,
    /// The global norm of the accumulated gradients **before** clipping.
    pub grad_norm: f32,
    /// The learning rate the step used.
    pub lr: f32,
    /// True when the clip scaled the gradients.
    pub clipped: bool,
    /// The number of parameters the optimizer wrote.
    pub updated: usize,
    /// How many micro-batches were accumulated into this step.
    pub micro_batches: usize,
}

/// The validation pass of one epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct ValidationRecord {
    /// The epoch index.
    pub epoch: usize,
    /// How many validation batches ran.
    pub batches: usize,
    /// The total weight (samples/tokens) of the pass.
    pub weight: f64,
    /// The weighted validation loss, `None` when the split was empty.
    pub loss: Option<f64>,
    /// The weighted validation metrics, in first-insertion order.
    pub metrics: Vec<(String, f64)>,
    /// Wall-clock milliseconds of the pass.
    pub duration_ms: f64,
}

impl ValidationRecord {
    /// The value of `name`: `"loss"` is [`Self::loss`], anything else a metric.
    pub fn metric(&self, name: &str) -> Option<f64> {
        if name == "loss" {
            return self.loss;
        }
        self.metrics
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }
}

/// The record of one completed epoch.
#[derive(Clone, Debug, PartialEq)]
pub struct EpochRecord {
    /// The epoch index.
    pub epoch: usize,
    /// How many training batches the epoch had.
    pub batches: usize,
    /// How many optimizer steps the epoch took.
    pub steps: usize,
    /// The sample/token-weighted mean training loss.
    pub loss: Option<f64>,
    /// The sample/token-weighted mean training metrics.
    pub metrics: Vec<(String, f64)>,
    /// The mean global gradient norm (before clipping) over the epoch's steps.
    pub mean_grad_norm: Option<f64>,
    /// The learning rate of the epoch's last step.
    pub last_lr: Option<f32>,
    /// The validation pass of this epoch, when one ran.
    pub validation: Option<ValidationRecord>,
    /// Wall-clock milliseconds of the epoch.
    pub duration_ms: f64,
}

impl EpochRecord {
    /// The value of a metric of this epoch: `"loss"` is [`Self::loss`], a name present
    /// in the validation record is the validation value, anything else a training
    /// metric.
    pub fn metric(&self, name: &str) -> Option<f64> {
        if name == "loss" {
            return self.loss;
        }
        if let Some(v) = &self.validation {
            if let Some(value) = v.metric(name) {
                return Some(value);
            }
        }
        self.metrics
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| *v)
    }
}

/// What a completed run reports.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainReport {
    /// The record of every epoch this call ran, in epoch order.
    pub records: Vec<EpochRecord>,
    /// How many epochs this call ran.
    pub epochs_run: usize,
    /// The total number of completed optimizer steps of the run.
    pub global_steps: usize,
    /// The best monitored validation value of the run.
    pub best: Option<BestEpoch>,
    /// Why the run stopped.
    pub stop_reason: StopReason,
    /// True when early stopping ended the run.
    pub stopped_early: bool,
    /// The counters after the run — what a resume passes to [`Trainer::restore_state`].
    pub state: TrainerState,
    /// The reproducibility metadata of the run.
    pub metadata: RunMetadata,
    /// The per-phase timings, empty unless [`TrainerConfig::profile`] was on.
    pub profile: Vec<super::profiler::PhaseStat>,
}

impl TrainReport {
    /// The record of `epoch`, when this call ran it.
    pub fn record(&self, epoch: usize) -> Option<&EpochRecord> {
        self.records.iter().find(|r| r.epoch == epoch)
    }

    /// The record of the last epoch this call ran.
    pub fn last(&self) -> Option<&EpochRecord> {
        self.records.last()
    }

    /// The final validation record, when the last epoch validated.
    pub fn final_validation(&self) -> Option<&ValidationRecord> {
        self.last().and_then(|r| r.validation.as_ref())
    }
}

/// The reusable trainer.
pub struct Trainer {
    cfg: TrainerConfig,
    state: TrainerState,
    callbacks: Vec<Box<dyn Callback>>,
    profiler: PhaseProfiler,
    accum: Gradients,
}

impl Trainer {
    /// A trainer with the given configuration and no callbacks.
    ///
    /// An invalid configuration is an [`Error::Other`] here, not halfway through an
    /// epoch.
    pub fn new(cfg: TrainerConfig) -> Result<Trainer> {
        cfg.validate()?;
        Ok(Trainer {
            cfg,
            state: TrainerState::new(),
            callbacks: Vec::new(),
            profiler: PhaseProfiler::new(false),
            accum: Gradients::new(),
        })
    }

    /// Attach a callback. Callbacks run in the order they were attached.
    pub fn with_callback(mut self, callback: Box<dyn Callback>) -> Trainer {
        self.callbacks.push(callback);
        self
    }

    /// The configuration.
    pub fn config(&self) -> &TrainerConfig {
        &self.cfg
    }

    /// The current counters (a copy: the trainer keeps its own).
    pub fn state(&self) -> &TrainerState {
        &self.state
    }

    /// Continue from `state`.
    ///
    /// The restored state must be one this configuration can continue from: a state
    /// whose `epoch` is beyond `cfg.epochs` is an [`Error::Other`]. The counters and the
    /// early-stopping state are restored; the parameters and the optimizer moments are
    /// the caller's (they live in the model and the optimizer, not in the trainer).
    pub fn restore_state(&mut self, state: &TrainerState) -> Result<()> {
        if state.epoch > self.cfg.epochs {
            return Err(Error::Other(format!(
                "Trainer::restore_state: the state has completed {} epochs but the \
                 configuration only plans {}",
                state.epoch, self.cfg.epochs
            )));
        }
        if let Some(best) = &state.best {
            if !best.value.is_finite() {
                return Err(Error::Other(format!(
                    "Trainer::restore_state: the best value of `{}` is not finite",
                    best.metric
                )));
            }
        }
        self.state = state.clone();
        Ok(())
    }

    /// Run the training loop to completion.
    ///
    /// See the module documentation for the exact order of one step, the mode
    /// transitions and the failure behaviour.
    pub fn run<T: Task + ?Sized>(
        &mut self,
        task: &mut T,
        optim: &mut dyn Optimizer,
        schedule: &dyn LrSchedule,
    ) -> std::result::Result<TrainReport, TrainError> {
        let cfg = self.cfg.clone();
        task.set_seed(cfg.seed);

        let named = named_parameters(task.model()).map_err(TrainError::from)?;
        let metadata = RunMetadata::new(&cfg, self.state.epoch, self.state.global_step);
        self.profiler = PhaseProfiler::new(cfg.profile);

        let begin = TrainBeginInfo {
            task: task.name(),
            seed: cfg.seed,
            epochs: cfg.epochs,
            max_steps: cfg.max_steps,
            start_epoch: self.state.epoch,
            start_step: self.state.global_step,
            parameters: named.len(),
        };
        self.fire(|cb| cb.on_train_begin(&begin))?;

        let mut records: Vec<EpochRecord> = Vec::new();
        let mut stop_reason = StopReason::Completed;
        let mut stopped_early = false;
        let mut stop = false;

        for epoch in self.state.epoch..cfg.epochs {
            let epoch_start = Instant::now();
            let batches = task.batches_per_epoch(Split::Train);
            if batches == 0 {
                return Err(TrainError::from(Error::Other(format!(
                    "trainer: task `{}` produced 0 training batches in epoch {epoch}",
                    task.name()
                ))));
            }

            let ebi = EpochBeginInfo { epoch, batches };
            self.fire(|cb| cb.on_epoch_begin(&ebi))?;

            set_mode(task.model(), Mode::Train).map_err(TrainError::from)?;

            let mut train_loss = MetricAccumulator::new();
            let mut train_metrics = MetricAccumulator::new();
            let mut grad_norm_sum = 0.0f64;
            let mut grad_norm_n = 0usize;
            let mut last_lr: Option<f32> = None;
            let mut epoch_steps = 0usize;
            let mut micro = 0usize;
            let mut bar = if cfg.progress {
                Some(Progress::new(batches, "train").with_unit("batch"))
            } else {
                None
            };

            for b in 0..batches {
                let step_now = self.state.global_step;

                let batch = self
                    .profiler
                    .measure("batch", || task.batch(Split::Train, epoch, b))
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Batch))?;

                let mut graph = Graph::new();
                let output = self
                    .profiler
                    .measure("forward", || task.forward(&mut graph, &batch, Mode::Train))
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Forward))?;

                let loss_var = self
                    .profiler
                    .measure("loss", || task.loss(&mut graph, &batch, &output))
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Loss))?;

                if loss_var.numel() != 1 {
                    return Err(TrainError::failure_at(
                        TrainFailureKind::Task,
                        epoch,
                        step_now,
                        TrainPhase::Loss,
                        format!(
                            "the loss must be a scalar, got shape {} ({} elements)",
                            loss_var.shape(),
                            loss_var.numel()
                        ),
                    ));
                }
                let loss_value = loss_var.host_data().map_err(TrainError::from)?[0];
                if !loss_value.is_finite() {
                    return Err(TrainError::failure_at(
                        TrainFailureKind::NonFiniteLoss,
                        epoch,
                        step_now,
                        TrainPhase::Loss,
                        format!(
                            "the loss is {loss_value} at epoch {epoch} batch {b}; no backward \
                             pass and no optimizer step were taken for this batch"
                        ),
                    ));
                }

                self.profiler
                    .measure("backward", || graph.backward(&loss_var))
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Backward))?;

                let g = Gradients::from_graph(&graph, &named)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Backward))?;
                if !g.all_finite() {
                    return Err(TrainError::failure_at(
                        TrainFailureKind::NonFiniteGradient,
                        epoch,
                        step_now,
                        TrainPhase::Backward,
                        format!(
                            "non-finite gradient for {:?} at epoch {epoch} batch {b}; the \
                             optimizer step was refused",
                            g.non_finite()
                        ),
                    ));
                }
                self.accum
                    .accumulate(&g)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Backward))?;
                micro += 1;

                let weight = task
                    .loss_weight(&batch)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Loss))?;
                train_loss
                    .add_mean("loss", loss_value as f64, weight)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Loss))?;
                for sample in task
                    .metrics(&batch, &output, loss_value)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Loss))?
                {
                    train_metrics
                        .add_sample(&sample)
                        .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Loss))?;
                }

                let is_last_batch = b + 1 == batches;
                if micro == cfg.grad_accum_steps || is_last_batch {
                    let accumulated = micro;

                    // scale the sum of the micro-batch gradients to the mean
                    let inv = 1.0f32 / accumulated as f32;
                    scale_gradients(&mut self.accum, inv);

                    let clip = match cfg.clip_grad_norm {
                        Some(max) => Some(
                            self.profiler
                                .measure("clip", || clip_grad_norm(&mut self.accum, max))
                                .map_err(|e| {
                                    TrainError::at(e, epoch, step_now, TrainPhase::Clip)
                                })?,
                        ),
                        None => None,
                    };

                    let step_report = self
                        .profiler
                        .measure("step", || {
                            optim.step_scheduled(&named, &self.accum, schedule)
                        })
                        .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Step))?;

                    // zero_grad, after the update
                    optim.zero_grad(&mut self.accum);

                    micro = 0;
                    self.state.global_step += 1;
                    epoch_steps += 1;
                    last_lr = Some(step_report.lr);

                    let reported_norm = match &clip {
                        Some(c) => c.total_norm,
                        None => step_report.grad_norm,
                    };
                    grad_norm_sum += reported_norm as f64;
                    grad_norm_n += 1;

                    let info = StepInfo {
                        epoch,
                        step: self.state.global_step,
                        batch: b,
                        loss: loss_value,
                        grad_norm: reported_norm,
                        lr: step_report.lr,
                        clipped: clip.as_ref().map(|c| c.clipped).unwrap_or(false),
                        updated: step_report.updated,
                        micro_batches: accumulated,
                    };
                    self.fire(|cb| cb.on_step_end(&info))?;

                    if cfg.log_every > 0 && self.state.global_step % cfg.log_every == 0 {
                        println!(
                            "step {} epoch {} loss {:.6} lr {:.6} grad_norm {:.4}",
                            self.state.global_step, epoch, loss_value, step_report.lr, reported_norm
                        );
                    }
                    if let Some(bar) = bar.as_mut() {
                        bar.set_postfix(&format!("loss {loss_value:.4}"));
                    }

                    if let Some(max) = cfg.max_steps {
                        if self.state.global_step >= max {
                            stop_reason = StopReason::MaxSteps;
                            stop = true;
                        }
                    }
                }

                if let Some(bar) = bar.as_mut() {
                    bar.inc(1);
                }
                if stop {
                    break;
                }
            }

            if let Some(bar) = bar.as_mut() {
                bar.finish();
            }

            // ---- validation (never backwarded) ----
            let mut validation: Option<ValidationRecord> = None;
            let validate_due = cfg.validate_every > 0
                && ((epoch + 1) % cfg.validate_every == 0 || epoch + 1 == cfg.epochs || stop);
            if validate_due {
                validation = Some(self.evaluate(task, epoch)?);
            }

            // ---- early stopping / best tracking ----
            let mut early_stop_hit = false;
            if let Some(val) = &validation {
                let (monitor, mode, patience, min_delta) = match &cfg.early_stop {
                    Some(es) => (es.monitor.clone(), es.mode, Some(es.patience), es.min_delta),
                    None => ("loss".to_string(), MetricMode::Min, None, 0.0),
                };
                let value = val.metric(&monitor).ok_or_else(|| {
                    TrainError::from(Error::Other(format!(
                        "trainer: the monitored metric `{monitor}` is not in the validation \
                         record of epoch {epoch}"
                    )))
                })?;
                let rule = EarlyStopConfig {
                    monitor: monitor.clone(),
                    mode,
                    patience: patience.unwrap_or(1),
                    min_delta,
                };
                let improved = match &self.state.best {
                    None => true,
                    Some(best) => rule.is_improvement(best.value, value),
                };
                if improved {
                    self.state.best = Some(BestEpoch { epoch, metric: monitor, value });
                    self.state.epochs_without_improvement = 0;
                } else {
                    self.state.epochs_without_improvement += 1;
                    if let Some(patience) = patience {
                        if self.state.epochs_without_improvement >= patience {
                            early_stop_hit = true;
                        }
                    }
                }
            }
            if early_stop_hit {
                stopped_early = true;
                stop_reason = StopReason::EarlyStopped;
                stop = true;
            }

            let record = EpochRecord {
                epoch,
                batches,
                steps: epoch_steps,
                loss: train_loss.mean("loss"),
                metrics: train_metrics.pairs(),
                mean_grad_norm: if grad_norm_n > 0 {
                    Some(grad_norm_sum / grad_norm_n as f64)
                } else {
                    None
                },
                last_lr,
                validation,
                duration_ms: epoch_start.elapsed().as_secs_f64() * 1000.0,
            };

            self.state.epoch = epoch + 1;

            let end_info = EpochEndInfo { epoch, record: &record, will_stop: stop };
            self.fire(|cb| cb.on_epoch_end(&end_info))?;
            records.push(record);

            if stop {
                break;
            }
        }

        set_mode(task.model(), Mode::Eval).map_err(TrainError::from)?;

        let end = TrainEndInfo {
            epochs_run: records.len(),
            global_steps: self.state.global_step,
            stopped_early,
            stop_reason: stop_reason.name(),
        };
        self.fire(|cb| cb.on_train_end(&end))?;

        Ok(TrainReport {
            epochs_run: records.len(),
            global_steps: self.state.global_step,
            records,
            best: self.state.best.clone(),
            stop_reason,
            stopped_early,
            state: self.state.clone(),
            metadata,
            profile: self.profiler.snapshot(),
        })
    }

    /// Run the validation pass of `epoch` in `Mode::Eval`, without any gradient.
    fn evaluate<T: Task + ?Sized>(
        &mut self,
        task: &mut T,
        epoch: usize,
    ) -> std::result::Result<ValidationRecord, TrainError> {
        let start = Instant::now();
        let step_now = self.state.global_step;
        set_mode(task.model(), Mode::Eval).map_err(TrainError::from)?;

        let batches = task.batches_per_epoch(Split::Validation);
        if batches == 0 {
            return Err(TrainError::from(Error::Other(format!(
                "trainer: task `{}` has validation enabled but produced 0 validation \
                 batches in epoch {epoch}",
                task.name()
            ))));
        }

        let mut loss_acc = MetricAccumulator::new();
        let mut metrics = MetricAccumulator::new();
        let mut weight = 0.0f64;

        for b in 0..batches {
            let batch = self
                .profiler
                .measure("batch", || task.batch(Split::Validation, epoch, b))
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;

            let mut graph = Graph::new();
            let output = self
                .profiler
                .measure("forward", || task.forward(&mut graph, &batch, Mode::Eval))
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;
            // Validation must not record a gradient: the engine never calls backward,
            // and a task that did is a contract violation rather than a silent leak.
            if graph.has_backwarded() {
                return Err(TrainError::failure_at(
                    TrainFailureKind::Task,
                    epoch,
                    step_now,
                    TrainPhase::Validation,
                    format!(
                        "the validation forward backwarded the graph at batch {b}; validation \
                         must run without gradient recording"
                    ),
                ));
            }

            let loss_var = self
                .profiler
                .measure("loss", || task.loss(&mut graph, &batch, &output))
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;

            if graph.has_backwarded() {
                return Err(TrainError::failure_at(
                    TrainFailureKind::Task,
                    epoch,
                    step_now,
                    TrainPhase::Validation,
                    format!(
                        "the validation loss backwarded the graph at batch {b}; validation \
                         must run without gradient recording"
                    ),
                ));
            }

            if loss_var.numel() != 1 {
                return Err(TrainError::failure_at(
                    TrainFailureKind::Task,
                    epoch,
                    step_now,
                    TrainPhase::Validation,
                    format!(
                        "the validation loss must be a scalar, got shape {} ({} elements)",
                        loss_var.shape(),
                        loss_var.numel()
                    ),
                ));
            }
            let value = loss_var.host_data().map_err(TrainError::from)?[0];
            if !value.is_finite() {
                return Err(TrainError::failure_at(
                    TrainFailureKind::NonFiniteLoss,
                    epoch,
                    step_now,
                    TrainPhase::Validation,
                    format!("the validation loss is {value} at epoch {epoch} batch {b}"),
                ));
            }

            let w = task
                .loss_weight(&batch)
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;
            loss_acc
                .add_mean("loss", value as f64, w)
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;
            weight += w;
            for sample in task
                .metrics(&batch, &output, value)
                .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?
            {
                metrics
                    .add_sample(&sample)
                    .map_err(|e| TrainError::at(e, epoch, step_now, TrainPhase::Validation))?;
            }
        }

        Ok(ValidationRecord {
            epoch,
            batches,
            weight,
            loss: loss_acc.mean("loss"),
            metrics: metrics.pairs(),
            duration_ms: start.elapsed().as_secs_f64() * 1000.0,
        })
    }

    fn fire(
        &mut self,
        mut f: impl FnMut(&mut dyn Callback) -> Result<()>,
    ) -> std::result::Result<(), TrainError> {
        for cb in self.callbacks.iter_mut() {
            f(cb.as_mut()).map_err(TrainError::from)?;
        }
        Ok(())
    }
}

/// Multiply every gradient value by `factor` (the `1 / micro_batches` of an accumulation
/// window).
fn scale_gradients(grads: &mut Gradients, factor: f32) {
    if factor == 1.0 {
        return;
    }
    for entry in grads.iter_mut() {
        for v in entry.data.iter_mut() {
            *v *= factor;
        }
    }
}
