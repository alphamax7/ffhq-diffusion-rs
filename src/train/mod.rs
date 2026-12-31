//! L9 — the reusable training engine (F09).
//!
//! | file | contents |
//! | --- | --- |
//! | `config.rs` | `TrainerConfig`, `EarlyStopConfig`, `MetricMode`, `RunMetadata` |
//! | `task.rs` | the `Task` trait — batch preparation, model forward, loss, metrics |
//! | `engine.rs` | `Trainer`, `TrainerState`, `EpochRecord`, `ValidationRecord`, `StepInfo`, `TrainReport`, `StopReason` |
//! | `metrics.rs` | `MetricSample`, `MetricAccumulator` — weighted (sample/token) aggregation |
//! | `callback.rs` | `Callback`, the five hook info structs, `HistoryCallback` |
//! | `profiler.rs` | `PhaseProfiler`, `PhaseStat` — opt-in per-phase timing |
//! | `error.rs` | `TrainError`, `TrainFailure`, `TrainFailureKind`, `TrainPhase`, out-of-memory detection |
//!
//! ## What the engine owns and what it does not
//!
//! The engine owns the *loop*: the order of forward → loss → backward → clip → step →
//! zero-grad, gradient accumulation, the mode transitions, the epoch/step counters, the
//! validation pass, the weighted metric aggregation, logging, the callbacks, early
//! stopping, and the failure policy. A [`Task`] owns the *task*: which batch is which,
//! what the forward computes, what the loss is and which metrics to report. That split
//! is the point of F09 — a new task is a `Task` impl and nothing else.
//!
//! There is **no global training configuration**: a [`TrainerConfig`] is a value handed
//! to one [`Trainer`], the gradient buffer is owned by that trainer, and the counters
//! live in its [`TrainerState`]. Two runs in one process cannot see each other.
//!
//! ## What this layer is not
//!
//! * **No device path.** Every framework parameter is a host tensor (F04) and every
//!   layer is host-only (F06), so the engine's loop is a host loop; nothing here
//!   synchronizes a device, and no timing claim about a GPU is made. The device trainer
//!   arrives with the backend split of F11 and the model migration of F12.
//! * **No checkpoint file.** [`TrainerState`] is a value with `state()` /
//!   `restore_state()`; the versioned file format is F10. The parameters and the
//!   optimizer moments are the caller's, not the trainer's.
//! * **No migrated legacy trainer.** `src/bin/train.rs`, `src/bin/llmtrain.rs` and
//!   `src/bin/k2.rs` keep their own loops and hyperparameters; F12 is the migration task
//!   and the parity test there is the gate. Nothing in the legacy binaries was changed.
//! * **No distributed training, no LR finder, no mixed precision, no data-parallel.**
//! * **No `no_grad` flag.** F03 has none by design, so validation is "eval mode, no
//!   backward, no gradient collection" — see [`engine`].
//!
//! `train` imports `crate::core`, `crate::tensor`, `crate::autograd`, `crate::nn`,
//! `crate::optim`, `crate::data`, `crate::progress` and itself only (checked by
//! `tests/training_engine.rs::train_source_rules`). It holds no global or thread-local
//! state, reads no environment variable, names no CUDA symbol, and has no raw-pointer
//! code and no panicking call.

pub mod callback;
pub mod config;
pub mod engine;
pub mod error;
pub mod metrics;
pub mod profiler;
pub mod task;

pub use callback::{
    Callback, EpochBeginInfo, EpochEndInfo, HistoryCallback, TrainBeginInfo, TrainEndInfo,
};
pub use config::{EarlyStopConfig, MetricMode, RunMetadata, TrainerConfig};
pub use engine::{
    BestEpoch, EpochRecord, StopReason, StepInfo, TrainReport, Trainer, TrainerState,
    ValidationRecord,
};
pub use error::{
    is_out_of_memory, TrainError, TrainFailure, TrainFailureKind, TrainPhase,
    CUDA_ERROR_OUT_OF_MEMORY,
};
pub use metrics::{MetricAccumulator, MetricEntry, MetricSample};
pub use profiler::{PhaseProfiler, PhaseStat};
pub use task::Task;
