//! Learning-rate schedules (F07).
//!
//! A schedule is a **pure function of the step index**: `lr_at(step)` depends on nothing
//! else, so a run is reproducible and a resumed run needs no scheduler state — the
//! optimizer's step counter is the only state.
//!
//! Step indices are 0-based and count *completed* optimizer steps: `lr_at(0)` is the
//! rate for the first step. That is the convention the legacy trainers use
//! (`src/bin/llmtrain.rs`: `let lr_at = |step: usize| …` called with the loop's step
//! index), and [`WarmupCosine`] reproduces that closure exactly
//! (`tests/optim_framework.rs::the_warmup_cosine_schedule_reproduces_the_legacy_formula`).

use crate::core::error::{Error, Result};

/// A learning-rate schedule: the rate for the step index `step` (0-based).
pub trait LrSchedule {
    /// The learning rate for the `step`-th optimizer step (0-based).
    fn lr_at(&self, step: usize) -> f32;

    /// A short stable name, used in reports and error messages.
    fn name(&self) -> &'static str;
}

/// Constant learning rate: `lr` for every step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConstantLr {
    lr: f32,
}

impl ConstantLr {
    /// A constant schedule. `lr` must be finite and `>= 0` ([`Error::Other`] otherwise).
    pub fn new(lr: f32) -> Result<ConstantLr> {
        check_lr("ConstantLr", lr)?;
        Ok(ConstantLr { lr })
    }

    /// The rate it returns.
    pub fn lr(&self) -> f32 {
        self.lr
    }
}

impl LrSchedule for ConstantLr {
    fn lr_at(&self, _step: usize) -> f32 {
        self.lr
    }

    fn name(&self) -> &'static str {
        "constant"
    }
}

/// Linear warm-up from `lr / warmup_steps` to `lr`, then constant.
///
/// `lr_at(step) = lr * (step + 1) / warmup_steps` for `step < warmup_steps`, and `lr`
/// afterwards. A `warmup_steps` of 0 (or 1) gives a constant rate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearWarmup {
    lr: f32,
    warmup_steps: usize,
}

impl LinearWarmup {
    /// A linear warm-up over `warmup_steps` steps, then `lr`.
    pub fn new(lr: f32, warmup_steps: usize) -> Result<LinearWarmup> {
        check_lr("LinearWarmup", lr)?;
        Ok(LinearWarmup { lr, warmup_steps })
    }

    /// The peak rate.
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// The number of warm-up steps.
    pub fn warmup_steps(&self) -> usize {
        self.warmup_steps
    }
}

impl LrSchedule for LinearWarmup {
    fn lr_at(&self, step: usize) -> f32 {
        if self.warmup_steps == 0 || step >= self.warmup_steps {
            return self.lr;
        }
        self.lr * (step as f32 + 1.0) / self.warmup_steps as f32
    }

    fn name(&self) -> &'static str {
        "linear_warmup"
    }
}

/// Cosine decay from `lr` to `lr * min_ratio` over `total_steps` steps, no warm-up.
///
/// `prog = min(step / total_steps, 1)`,
/// `lr_at(step) = lr * (min_ratio + (1 - min_ratio) · ½(1 + cos(π · prog)))`.
/// After `total_steps` the rate stays at `lr * min_ratio` (it never goes to exactly 0
/// unless `min_ratio == 0`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CosineDecay {
    lr: f32,
    total_steps: usize,
    min_ratio: f32,
}

impl CosineDecay {
    /// A cosine decay over `total_steps` steps ending at `lr * min_ratio`.
    pub fn new(lr: f32, total_steps: usize, min_ratio: f32) -> Result<CosineDecay> {
        check_lr("CosineDecay", lr)?;
        check_total("CosineDecay", total_steps)?;
        check_ratio("CosineDecay", min_ratio)?;
        Ok(CosineDecay { lr, total_steps, min_ratio })
    }

    /// The peak rate (the rate at step 0).
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// The number of decay steps.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// The floor as a fraction of `lr`.
    pub fn min_ratio(&self) -> f32 {
        self.min_ratio
    }
}

impl LrSchedule for CosineDecay {
    fn lr_at(&self, step: usize) -> f32 {
        let prog = (step as f32 / self.total_steps as f32).min(1.0);
        cosine(self.lr, self.min_ratio, prog)
    }

    fn name(&self) -> &'static str {
        "cosine_decay"
    }
}

/// Linear warm-up followed by cosine decay — the schedule the legacy LLM trainer used.
///
/// ```text
/// warm = max(warmup_steps, 1)
/// step <  warm : lr * (step + 1) / warm
/// step >= warm : total = max(total_steps - warm, 1)
///                prog  = min((step - warm) / total, 1)
///                lr * (min_ratio + (1 - min_ratio) · ½(1 + cos(π · prog)))
/// ```
///
/// `src/bin/llmtrain.rs` computes exactly this with `min_ratio = 0.05`
/// (`a.lr * (0.05 + 0.95 * 0.5 * (1.0 + cos(π · prog)))`), and
/// [`WarmupCosine::legacy`] is that configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarmupCosine {
    lr: f32,
    warmup_steps: usize,
    total_steps: usize,
    min_ratio: f32,
}

impl WarmupCosine {
    /// Warm up over `warmup_steps` steps, then decay to `lr * min_ratio` at
    /// `total_steps` (the whole run length, warm-up included).
    pub fn new(lr: f32, warmup_steps: usize, total_steps: usize, min_ratio: f32) -> Result<WarmupCosine> {
        check_lr("WarmupCosine", lr)?;
        check_total("WarmupCosine", total_steps)?;
        check_ratio("WarmupCosine", min_ratio)?;
        Ok(WarmupCosine { lr, warmup_steps, total_steps, min_ratio })
    }

    /// The legacy LLM-trainer schedule: `min_ratio = 0.05`.
    pub fn legacy(lr: f32, warmup_steps: usize, total_steps: usize) -> Result<WarmupCosine> {
        WarmupCosine::new(lr, warmup_steps, total_steps, 0.05)
    }

    /// The peak rate.
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// The number of warm-up steps.
    pub fn warmup_steps(&self) -> usize {
        self.warmup_steps
    }

    /// The total number of steps the decay spans.
    pub fn total_steps(&self) -> usize {
        self.total_steps
    }

    /// The floor as a fraction of `lr`.
    pub fn min_ratio(&self) -> f32 {
        self.min_ratio
    }
}

impl LrSchedule for WarmupCosine {
    fn lr_at(&self, step: usize) -> f32 {
        let warm = self.warmup_steps.max(1);
        if step < warm {
            return self.lr * (step as f32 + 1.0) / warm as f32;
        }
        let total = self.total_steps.saturating_sub(warm).max(1);
        let prog = ((step - warm) as f32 / total as f32).min(1.0);
        cosine(self.lr, self.min_ratio, prog)
    }

    fn name(&self) -> &'static str {
        "warmup_cosine"
    }
}

/// `lr · (min_ratio + (1 - min_ratio) · ½(1 + cos(π · prog)))`, `prog` clamped to [0, 1].
fn cosine(lr: f32, min_ratio: f32, prog: f32) -> f32 {
    let p = prog.min(1.0).max(0.0);
    lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
}

fn check_lr(what: &str, lr: f32) -> Result<()> {
    if !lr.is_finite() || lr < 0.0 {
        return Err(Error::Other(format!(
            "{what}: lr must be finite and >= 0, got {lr}"
        )));
    }
    Ok(())
}

fn check_total(what: &str, total_steps: usize) -> Result<()> {
    if total_steps == 0 {
        return Err(Error::Other(format!(
            "{what}: total_steps must be > 0 (a schedule with no steps has no rate)"
        )));
    }
    Ok(())
}

fn check_ratio(what: &str, min_ratio: f32) -> Result<()> {
    if !min_ratio.is_finite() || !(0.0..=1.0).contains(&min_ratio) {
        return Err(Error::Other(format!(
            "{what}: min_ratio must be in [0, 1], got {min_ratio}"
        )));
    }
    Ok(())
}
