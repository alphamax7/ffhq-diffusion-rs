//! F15 — runtime capability detection and the safe defaults derived from it.
//!
//! The task says: *detect capabilities at runtime; avoid hardcoding assumptions about
//! GPU VRAM; provide safe batch/sequence defaults and gradient accumulation or
//! checkpointing only when correctly implemented.*
//!
//! Nothing here assumes a device, a VRAM size or a machine. [`detect`] asks the host:
//!
//! * the usable CPU parallelism (`std::thread::available_parallelism`), falling back to
//!   `1` when the platform cannot say;
//! * the host's total memory, read from `/proc/meminfo` on Linux and reported as `None`
//!   where that file does not exist — an unknown amount of memory is `None`, never a
//!   guessed number;
//! * whether a CUDA device is present, by asking the F11 backend for one
//!   ([`crate::gpu::Gpu::new`]); on a host with no driver the answer is the driver's own
//!   message, kept in `cuda_unavailable_reason`;
//! * the **peak GPU memory**, which this layer cannot measure: the CUDA backend exposes
//!   no memory-query binding, and the F14/F15 models are host-only (no parameter ever
//!   lives on the device), so no device allocation exists to measure. It is reported as
//!   `None` with that reason rather than as a fabricated number.
//!
//! [`safe_defaults`] then derives a batch size, a sequence length and a gradient
//! accumulation factor **from the detected memory and the model's own activation
//! estimate**, never from a constant VRAM assumption. Gradient accumulation is used
//! only because F09's trainer implements it (`TrainerConfig::grad_accum_steps`).

use crate::core::{Error, Result};
use crate::reasoning_arch::config::{estimate_activation_bytes, ArchConfig};

/// What the host reports about itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostCapabilities {
    /// Usable CPU parallelism, at least 1.
    pub cpu_threads: usize,
    /// Total host memory in bytes, when the platform exposes it.
    pub total_host_memory_bytes: Option<u64>,
    /// The CUDA device name when a device answered, `None` otherwise.
    pub cuda_device: Option<String>,
    /// Why there is no CUDA device, when there is none.
    pub cuda_unavailable_reason: Option<String>,
    /// Peak GPU memory of a run in bytes — `None`: see [`peak_gpu_memory_reason`].
    pub peak_gpu_memory_bytes: Option<u64>,
    /// Why the peak GPU memory is not reported.
    pub peak_gpu_memory_reason: String,
}

/// The reason this layer reports for the peak GPU memory.
pub const PEAK_GPU_MEMORY_REASON: &str = "not measured: the F14/F15 models are host-only \
     (no parameter or activation is ever allocated on the device) and the CUDA backend \
     exposes no memory-query binding, so there is no device allocation to measure";

/// Read `/proc/meminfo`'s `MemTotal` line, in bytes. `None` when the file is missing or
/// has no parseable `MemTotal` line.
fn host_memory_bytes() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|n| n.parse::<u64>().ok())?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Ask the host what it can do. Never panics and never fails: an unknown capability is
/// reported as `None` or as the reason it is unavailable.
pub fn detect() -> HostCapabilities {
    let cpu_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let total_host_memory_bytes = host_memory_bytes();
    let (cuda_device, cuda_unavailable_reason) = match crate::gpu::Gpu::new() {
        Ok(gpu) => (Some(gpu.name.clone()), None),
        Err(e) => (None, Some(e)),
    };
    HostCapabilities {
        cpu_threads,
        total_host_memory_bytes,
        cuda_device,
        cuda_unavailable_reason,
        peak_gpu_memory_bytes: None,
        peak_gpu_memory_reason: PEAK_GPU_MEMORY_REASON.to_string(),
    }
}

impl HostCapabilities {
    /// A one-line description for a report.
    pub fn to_text(&self) -> String {
        let mem = match self.total_host_memory_bytes {
            Some(b) => format!("{:.1} GiB", b as f64 / (1024.0 * 1024.0 * 1024.0)),
            None => "unknown".to_string(),
        };
        let gpu = match (&self.cuda_device, &self.cuda_unavailable_reason) {
            (Some(name), _) => format!("cuda device `{name}`"),
            (None, Some(why)) => format!("no cuda device ({why})"),
            (None, None) => "no cuda device".to_string(),
        };
        format!(
            "cpu_threads={} host_memory={} {} peak_gpu_memory=not measured",
            self.cpu_threads, mem, gpu
        )
    }
}

/// A batch size, sequence length and accumulation factor that fit the detected host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SafeDefaults {
    /// Examples per micro-batch.
    pub batch_size: usize,
    /// The longest problem, in tokens, the encoder accepts for this configuration.
    pub seq_len: usize,
    /// Micro-batches per optimizer step (F09 `TrainerConfig::grad_accum_steps`).
    pub grad_accum_steps: usize,
    /// The activation budget the batch size was derived from, in bytes.
    pub activation_budget_bytes: u64,
}

/// The fraction of the detected host memory a run may use for one batch's activations.
/// Documented so the choice can be checked: one thirty-second of the host's memory.
pub const ACTIVATION_MEMORY_FRACTION: u64 = 32;

/// The budget used when the platform does not report its memory: 64 MiB.
pub const DEFAULT_ACTIVATION_BUDGET_BYTES: u64 = 64 * 1024 * 1024;

/// The largest batch size this helper will propose.
pub const MAX_BATCH_SIZE: usize = 64;

/// Derive safe defaults for `cfg` from the detected host.
///
/// `batch_size` is the largest batch whose estimated activation bytes
/// ([`estimate_activation_bytes`], the F14 closed form) fit in one thirty-second of the
/// detected host memory — 64 MiB when the host does not report its memory — clamped to
/// `1..=64`. `grad_accum_steps` is 1: the batch already fits the budget, and F09's
/// accumulation is used only where a batch cannot fit.
pub fn safe_defaults(caps: &HostCapabilities, cfg: &ArchConfig) -> Result<SafeDefaults> {
    cfg.validate()?;
    let seq_len = cfg.max_seq;
    let per_example = estimate_activation_bytes(cfg, seq_len).max(1);
    let budget = match caps.total_host_memory_bytes {
        Some(total) => (total / ACTIVATION_MEMORY_FRACTION).max(per_example),
        None => DEFAULT_ACTIVATION_BUDGET_BYTES.max(per_example),
    };
    let fit = (budget / per_example) as usize;
    let batch_size = fit.clamp(1, MAX_BATCH_SIZE);
    if batch_size == 0 {
        return Err(Error::State(
            "safe_defaults: the activation estimate produced a zero batch size".to_string(),
        ));
    }
    Ok(SafeDefaults {
        batch_size,
        seq_len,
        grad_accum_steps: 1,
        activation_budget_bytes: budget,
    })
}

/// The optimizer and gradient memory of one parameter count, in bytes.
///
/// F07's `AdamW` keeps two f32 moments per parameter (`m`, `v`) and the F07 gradient
/// buffer keeps one f32 per parameter, so the state is `3 · params · 4` bytes. The
/// parameter values themselves are `params · 4` bytes and are reported separately.
pub fn optimizer_state_bytes(params: usize) -> u64 {
    (params as u64).saturating_mul(12)
}

/// The memory of the parameter values themselves, in bytes (f32).
pub fn parameter_bytes(params: usize) -> u64 {
    (params as u64).saturating_mul(4)
}
