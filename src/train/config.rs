//! The trainer configuration and the reproducibility metadata derived from it (F09).
//!
//! There is **no global training configuration**: a [`TrainerConfig`] is an ordinary
//! value handed to one [`crate::train::Trainer`], so two trainers in one process (or two
//! tests in one binary) cannot affect each other. `validate()` rejects a configuration
//! that could not run (a zero gradient-accumulation window, a non-positive clip norm,
//! early stopping without validation) instead of failing halfway through an epoch.
//!
//! [`RunMetadata`] is what a report records about the run so that a result can be
//! reproduced: the seed, the epoch/step counters the run started from, and a stable
//! fingerprint of the configuration (FNV-1a over its fields — deterministic across
//! processes and toolchains, unlike `DefaultHasher`).

use std::fmt;

use crate::core::error::{Error, Result};

/// Whether a monitored metric should go down or up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetricMode {
    /// Lower is better (a loss).
    Min,
    /// Higher is better (an accuracy).
    Max,
}

impl MetricMode {
    /// The stable lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            MetricMode::Min => "min",
            MetricMode::Max => "max",
        }
    }
}

/// Early stopping: stop after `patience` validation passes without an improvement of
/// the monitored metric.
///
/// The monitored value is read from the validation record of the epoch: `"loss"` is the
/// weighted validation loss, any other name is a validation metric of that name. A
/// monitor name the validation pass did not report is an error — a typo must not
/// silently disable early stopping.
#[derive(Clone, Debug, PartialEq)]
pub struct EarlyStopConfig {
    /// The metric to watch (`"loss"`, or a metric the task reports in validation).
    pub monitor: String,
    /// Whether lower or higher is better.
    pub mode: MetricMode,
    /// How many validation passes without an improvement are tolerated (must be >= 1).
    pub patience: usize,
    /// The smallest change that counts as an improvement.
    pub min_delta: f64,
}

impl EarlyStopConfig {
    /// Watch a metric where lower is better.
    pub fn min(monitor: &str, patience: usize, min_delta: f64) -> EarlyStopConfig {
        EarlyStopConfig {
            monitor: monitor.to_string(),
            mode: MetricMode::Min,
            patience,
            min_delta,
        }
    }

    /// Watch a metric where higher is better.
    pub fn max(monitor: &str, patience: usize, min_delta: f64) -> EarlyStopConfig {
        EarlyStopConfig {
            monitor: monitor.to_string(),
            mode: MetricMode::Max,
            patience,
            min_delta,
        }
    }

    /// True when `candidate` is an improvement over `best` by at least `min_delta`.
    pub fn is_improvement(&self, best: f64, candidate: f64) -> bool {
        match self.mode {
            MetricMode::Min => candidate < best - self.min_delta,
            MetricMode::Max => candidate > best + self.min_delta,
        }
    }

    /// Reject an impossible configuration.
    pub fn validate(&self) -> Result<()> {
        if self.monitor.is_empty() {
            return Err(Error::Other(
                "EarlyStopConfig: monitor must name a metric".to_string(),
            ));
        }
        if self.patience == 0 {
            return Err(Error::Other(
                "EarlyStopConfig: patience must be >= 1".to_string(),
            ));
        }
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            return Err(Error::Other(format!(
                "EarlyStopConfig: min_delta must be finite and >= 0, got {}",
                self.min_delta
            )));
        }
        Ok(())
    }
}

/// Everything one training run needs to know about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainerConfig {
    /// The total number of epochs the run should end at (an absolute count: a resumed
    /// run is given the same `epochs`, and its state says where it continues).
    pub epochs: usize,
    /// Stop after this many completed optimizer steps (`None` = no step limit).
    pub max_steps: Option<usize>,
    /// Micro-batches accumulated into one optimizer step (must be >= 1).
    pub grad_accum_steps: usize,
    /// Global-norm clip applied to the accumulated gradients before the update
    /// (`None` = no clipping).
    pub clip_grad_norm: Option<f32>,
    /// The seed the engine hands the task ([`crate::train::Task::set_seed`]) and records
    /// in the run metadata.
    pub seed: u64,
    /// Print a step line every `log_every` optimizer steps (`0` = no step logging).
    pub log_every: usize,
    /// Run the validation pass every `validate_every` epochs (`0` = never).
    pub validate_every: usize,
    /// Early stopping on a validation metric (`None` = run all epochs).
    pub early_stop: Option<EarlyStopConfig>,
    /// Draw a progress bar per epoch (the bar is silent when stderr is not a terminal).
    pub progress: bool,
    /// Time the phases of the loop (see [`crate::train::PhaseProfiler`]).
    pub profile: bool,
}

impl Default for TrainerConfig {
    /// Three epochs, one seed of `0`, no accumulation, no clipping, no logging, no
    /// validation, no early stopping, no progress bar, no profiling.
    fn default() -> TrainerConfig {
        TrainerConfig {
            epochs: 1,
            max_steps: None,
            grad_accum_steps: 1,
            clip_grad_norm: None,
            seed: 0,
            log_every: 0,
            validate_every: 0,
            early_stop: None,
            progress: false,
            profile: false,
        }
    }
}

impl TrainerConfig {
    /// A configuration for `epochs` epochs with `seed` and the defaults for the rest.
    pub fn new(epochs: usize, seed: u64) -> TrainerConfig {
        TrainerConfig { epochs, seed, ..TrainerConfig::default() }
    }

    /// Set the gradient-accumulation window.
    pub fn with_grad_accum(mut self, micro_batches: usize) -> TrainerConfig {
        self.grad_accum_steps = micro_batches;
        self
    }

    /// Set the global-norm clip threshold.
    pub fn with_clip(mut self, max_norm: f32) -> TrainerConfig {
        self.clip_grad_norm = Some(max_norm);
        self
    }

    /// Validate every `n` epochs.
    pub fn with_validate_every(mut self, n: usize) -> TrainerConfig {
        self.validate_every = n;
        self
    }

    /// Print a line every `n` optimizer steps.
    pub fn with_log_every(mut self, n: usize) -> TrainerConfig {
        self.log_every = n;
        self
    }

    /// Stop after `n` optimizer steps.
    pub fn with_max_steps(mut self, n: usize) -> TrainerConfig {
        self.max_steps = Some(n);
        self
    }

    /// Enable early stopping.
    pub fn with_early_stop(mut self, early_stop: EarlyStopConfig) -> TrainerConfig {
        self.early_stop = Some(early_stop);
        self
    }

    /// Turn the per-epoch progress bar on or off.
    pub fn with_progress(mut self, on: bool) -> TrainerConfig {
        self.progress = on;
        self
    }

    /// Turn phase profiling on or off.
    pub fn with_profile(mut self, on: bool) -> TrainerConfig {
        self.profile = on;
        self
    }

    /// Reject a configuration that cannot run.
    pub fn validate(&self) -> Result<()> {
        if self.grad_accum_steps == 0 {
            return Err(Error::Other(
                "TrainerConfig: grad_accum_steps must be >= 1".to_string(),
            ));
        }
        if let Some(max) = self.clip_grad_norm {
            if !max.is_finite() || max <= 0.0 {
                return Err(Error::Other(format!(
                    "TrainerConfig: clip_grad_norm must be finite and > 0, got {max}"
                )));
            }
        }
        if let Some(max) = self.max_steps {
            if max == 0 {
                return Err(Error::Other(
                    "TrainerConfig: max_steps must be >= 1 when set".to_string(),
                ));
            }
        }
        if let Some(es) = &self.early_stop {
            es.validate()?;
            if self.validate_every == 0 {
                return Err(Error::Other(
                    "TrainerConfig: early stopping needs validate_every >= 1 — there is no \
                     validation metric to watch otherwise"
                        .to_string(),
                ));
            }
        }
        Ok(())
    }

    /// A stable 64-bit fingerprint of this configuration (FNV-1a over its fields).
    ///
    /// Equal configurations give equal fingerprints in any process and on any
    /// toolchain; a changed field changes the fingerprint.
    pub fn fingerprint(&self) -> u64 {
        let mut h = Fnv1a::new();
        h.u64(self.epochs as u64);
        match self.max_steps {
            Some(n) => {
                h.u8(1);
                h.u64(n as u64);
            }
            None => h.u8(0),
        }
        h.u64(self.grad_accum_steps as u64);
        match self.clip_grad_norm {
            Some(v) => {
                h.u8(1);
                h.u64(v.to_bits() as u64);
            }
            None => h.u8(0),
        }
        h.u64(self.seed);
        h.u64(self.log_every as u64);
        h.u64(self.validate_every as u64);
        h.u8(u8::from(self.progress));
        h.u8(u8::from(self.profile));
        match &self.early_stop {
            Some(es) => {
                h.u8(1);
                h.bytes(es.monitor.as_bytes());
                h.u8(match es.mode {
                    MetricMode::Min => 0,
                    MetricMode::Max => 1,
                });
                h.u64(es.patience as u64);
                h.u64(es.min_delta.to_bits());
            }
            None => h.u8(0),
        }
        h.finish()
    }
}

/// A small FNV-1a hasher — deterministic, dependency-free.
struct Fnv1a {
    state: u64,
}

impl Fnv1a {
    fn new() -> Fnv1a {
        Fnv1a { state: 0xcbf2_9ce4_8422_2325 }
    }

    fn u8(&mut self, b: u8) {
        self.state ^= b as u64;
        self.state = self.state.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.u8(b);
        }
    }

    fn bytes(&mut self, bs: &[u8]) {
        for b in bs {
            self.u8(*b);
        }
        self.u8(0xff); // separator, so `"ab" + "c"` and `"a" + "bc"` differ
    }

    fn finish(&self) -> u64 {
        self.state
    }
}

/// What a report records so the run can be reproduced.
#[derive(Clone, Debug, PartialEq)]
pub struct RunMetadata {
    /// The seed handed to the task.
    pub seed: u64,
    /// The configured epoch count.
    pub epochs: usize,
    /// The gradient-accumulation window.
    pub grad_accum_steps: usize,
    /// The clip threshold, when clipping was on.
    pub clip_grad_norm: Option<f32>,
    /// The fingerprint of the whole configuration.
    pub config_fingerprint: u64,
    /// The epoch the run started from (0 for a fresh run, `state.epoch` for a resume).
    pub start_epoch: usize,
    /// The optimizer step the run started from.
    pub start_step: usize,
    /// The crate version (`CARGO_PKG_VERSION`) the run was produced by.
    pub version: &'static str,
}

impl RunMetadata {
    /// The metadata of a run of `cfg` starting from `(start_epoch, start_step)`.
    pub fn new(cfg: &TrainerConfig, start_epoch: usize, start_step: usize) -> RunMetadata {
        RunMetadata {
            seed: cfg.seed,
            epochs: cfg.epochs,
            grad_accum_steps: cfg.grad_accum_steps,
            clip_grad_norm: cfg.clip_grad_norm,
            config_fingerprint: cfg.fingerprint(),
            start_epoch,
            start_step,
            version: env!("CARGO_PKG_VERSION"),
        }
    }

    /// The metadata as `key=value` lines, in a fixed order.
    pub fn lines(&self) -> Vec<String> {
        vec![
            format!("version={}", self.version),
            format!("seed={}", self.seed),
            format!("epochs={}", self.epochs),
            format!("grad_accum_steps={}", self.grad_accum_steps),
            match self.clip_grad_norm {
                Some(v) => format!("clip_grad_norm={v}"),
                None => "clip_grad_norm=none".to_string(),
            },
            format!("config_fingerprint={:016x}", self.config_fingerprint),
            format!("start_epoch={}", self.start_epoch),
            format!("start_step={}", self.start_step),
        ]
    }
}

impl fmt::Display for RunMetadata {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.lines().join(" "))
    }
}
