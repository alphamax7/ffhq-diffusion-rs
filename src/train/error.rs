//! Failure classification for a training run (F09).
//!
//! A training loop can fail for reasons that a caller has to tell apart: a `NaN` loss
//! (the run is broken — stop and say where), a non-finite gradient, an out-of-memory
//! allocation, or an ordinary framework error from the task. [`TrainError`] keeps that
//! distinction instead of flattening everything into one string:
//!
//! * [`TrainError::Failure`] carries a [`TrainFailure`] — the *kind*, the *epoch*, the
//!   *step* and the *phase* of the loop that failed, and a message that names the
//!   consequence ("no optimizer step was taken");
//! * [`TrainError::Error`] is a plain [`Error`] that the task or a layer returned and
//!   that the trainer does not interpret.
//!
//! Nothing here panics, and nothing is swallowed: every failure is returned to the
//! caller, the counters in [`crate::train::TrainerState`] are left at their last
//! completed step, and no optimizer update is applied for the failing micro-batch.

use std::fmt;

use crate::core::error::Error;

/// Where in the loop a failure happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainPhase {
    /// Fetching the batch from the task.
    Batch,
    /// The task's model forward.
    Forward,
    /// The task's loss computation, or the finiteness check on it.
    Loss,
    /// `Graph::backward`, gradient collection, accumulation or the gradient finiteness
    /// check.
    Backward,
    /// Global-norm clipping.
    Clip,
    /// The optimizer update (or `zero_grad`).
    Step,
    /// The validation pass.
    Validation,
}

impl TrainPhase {
    /// The stable lowercase name used in messages and reports.
    pub fn name(self) -> &'static str {
        match self {
            TrainPhase::Batch => "batch",
            TrainPhase::Forward => "forward",
            TrainPhase::Loss => "loss",
            TrainPhase::Backward => "backward",
            TrainPhase::Clip => "clip",
            TrainPhase::Step => "step",
            TrainPhase::Validation => "validation",
        }
    }
}

/// The class of a training failure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrainFailureKind {
    /// The loss (or a validation loss) was `NaN` or an infinity.
    NonFiniteLoss,
    /// A gradient held `NaN` or an infinity.
    NonFiniteGradient,
    /// An allocation failed with an out-of-memory error.
    OutOfMemory,
    /// The task violated the [`crate::train::Task`] contract (a non-scalar loss, a
    /// validation pass that backwarded the graph, …).
    Task,
    /// Any other classified failure.
    Other,
}

impl TrainFailureKind {
    /// The stable lowercase name used in messages and reports.
    pub fn name(self) -> &'static str {
        match self {
            TrainFailureKind::NonFiniteLoss => "non-finite-loss",
            TrainFailureKind::NonFiniteGradient => "non-finite-gradient",
            TrainFailureKind::OutOfMemory => "out-of-memory",
            TrainFailureKind::Task => "task",
            TrainFailureKind::Other => "other",
        }
    }
}

/// One training failure, with the position in the loop that produced it.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainFailure {
    /// What kind of failure it is.
    pub kind: TrainFailureKind,
    /// The epoch index the loop was in.
    pub epoch: usize,
    /// The number of completed optimizer steps when the failure happened.
    pub step: usize,
    /// The phase of the loop that failed.
    pub phase: TrainPhase,
    /// What happened, and what the trainer did about it.
    pub message: String,
}

impl fmt::Display for TrainFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "training failed in phase {} at epoch {} step {} ({}): {}",
            self.phase.name(),
            self.epoch,
            self.step,
            self.kind.name(),
            self.message
        )
    }
}

/// The error type of [`crate::train::Trainer::run`].
#[derive(Clone, Debug, PartialEq)]
pub enum TrainError {
    /// A classified training failure (non-finite loss/gradient, out of memory, a task
    /// contract violation).
    Failure(TrainFailure),
    /// A framework error passed through from a task, a layer, the optimizer or a
    /// callback.
    Error(Error),
}

impl TrainError {
    /// Build a classified failure.
    pub fn failure_at(
        kind: TrainFailureKind,
        epoch: usize,
        step: usize,
        phase: TrainPhase,
        message: impl Into<String>,
    ) -> TrainError {
        TrainError::Failure(TrainFailure {
            kind,
            epoch,
            step,
            phase,
            message: message.into(),
        })
    }

    /// Classify a framework error that happened at `(epoch, step, phase)`.
    ///
    /// An out-of-memory error becomes [`TrainFailureKind::OutOfMemory`]; everything
    /// else is passed through unchanged as [`TrainError::Error`].
    pub fn at(err: Error, epoch: usize, step: usize, phase: TrainPhase) -> TrainError {
        if is_out_of_memory(&err) {
            return TrainError::failure_at(
                TrainFailureKind::OutOfMemory,
                epoch,
                step,
                phase,
                format!("{err}; the run stopped without applying this update"),
            );
        }
        TrainError::Error(err)
    }

    /// The short, stable classification of this error.
    pub fn kind(&self) -> &'static str {
        match self {
            TrainError::Failure(inner) => inner.kind.name(),
            TrainError::Error(e) => e.kind(),
        }
    }

    /// The structured failure, when this is one.
    pub fn failure(&self) -> Option<&TrainFailure> {
        match self {
            TrainError::Failure(inner) => Some(inner),
            TrainError::Error(_) => None,
        }
    }

    /// The phase the failure happened in, when this is a classified failure.
    pub fn phase(&self) -> Option<TrainPhase> {
        self.failure().map(|f| f.phase)
    }

    /// The underlying framework error, when this is one.
    pub fn source_error(&self) -> Option<&Error> {
        match self {
            TrainError::Error(e) => Some(e),
            TrainError::Failure(_) => None,
        }
    }
}

impl fmt::Display for TrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TrainError::Failure(inner) => write!(f, "{inner}"),
            TrainError::Error(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TrainError {}

impl From<Error> for TrainError {
    fn from(e: Error) -> TrainError {
        TrainError::Error(e)
    }
}

impl From<TrainError> for Error {
    fn from(e: TrainError) -> Error {
        match e {
            TrainError::Failure(inner) => Error::Other(inner.to_string()),
            TrainError::Error(err) => err,
        }
    }
}

/// The CUDA driver result code for an allocation that did not fit
/// (`CUDA_ERROR_OUT_OF_MEMORY`).
pub const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

/// True when `err` is an out-of-memory failure.
///
/// The framework has no device path yet (every parameter is a host tensor), so today
/// this recognises the driver error the legacy code already produces — the numeric
/// `CUDA_ERROR_OUT_OF_MEMORY` code in [`Error::Backend`], or a message that says "out
/// of memory" — and it will keep recognising it once a task allocates on the device.
pub fn is_out_of_memory(err: &Error) -> bool {
    match err {
        Error::Backend { code, msg } => {
            *code == CUDA_ERROR_OUT_OF_MEMORY || mentions_out_of_memory(msg)
        }
        Error::Device(msg) | Error::Other(msg) => mentions_out_of_memory(msg),
        _ => false,
    }
}

fn mentions_out_of_memory(msg: &str) -> bool {
    let m = msg.to_ascii_lowercase();
    m.contains("out of memory")
        || m.contains("outofmemory")
        || m.contains("out_of_memory")
        || m.contains("cuda_error_out_of_memory")
}
