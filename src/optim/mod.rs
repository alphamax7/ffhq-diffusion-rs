//! L7 — optimizers, gradient clipping, learning-rate schedules and EMA (F07).
//!
//! | file | contents |
//! | --- | --- |
//! | `grad.rs` | `Gradients` / `GradEntry` — named gradients, collection from the graph, accumulation, zeroing |
//! | `adamw.rs` | `AdamWConfig`, `AdamW`, `AdamWSlot`, `AdamWState`, `StepReport`, the two policies |
//! | `clip.rs` | `global_norm`, `clip_grad_norm`, `ClipReport` |
//! | `sched.rs` | `LrSchedule`, `ConstantLr`, `LinearWarmup`, `CosineDecay`, `WarmupCosine` |
//! | `ema.rs` | `Ema`, `EmaSlot` — the exponential moving average of the parameters |
//!
//! The full contract — the update rule, the state keys, the policies, the schedule
//! formulas and the things F07 deliberately does not do — is `docs/OPTIM_CONTRACT.md`.
//!
//! ## The shape of one training step
//!
//! ```text
//! let named = nn::named_parameters(&model)?;          // once: the stable names
//! let mut optim = optim::AdamW::new(AdamWConfig::new(1e-3))?;
//! let sched = optim::WarmupCosine::legacy(1e-3, 10, 100)?;
//! let mut grads = optim::Gradients::new();
//!
//! for _ in 0..100 {
//!     let mut graph = Graph::new();
//!     let loss = forward_and_loss(&model, &mut graph)?;
//!     graph.backward(&loss)?;
//!     optim.zero_grad(&mut grads);                    // zero_grad
//!     grads.accumulate(&Gradients::from_graph(&graph, &named)?)?;
//!     optim.step_scheduled(&named, &grads, &sched)?;   // sets lr, then updates
//! }
//! ```
//!
//! ## What this layer is not
//!
//! * **No device path.** Every `Parameter` is a host tensor (F04), so the update is a
//!   host loop; the device-resident kernels (`kernels::adamw_step_raw`,
//!   `kernels::adamw_ema_multi_raw`) are untouched and still drive the legacy binaries.
//!   A device-resident optimizer arrives with the backend split of F11/F12.
//! * **No legacy migration.** `unet`, `llm`, `llm_model`, `jepa`, `k2` and every binary
//!   keep their inline optimizers and hyperparameters; nothing was switched to this
//!   layer. F12 is the migration task and the parity test there is the gate.
//! * **No SGD, no LR finder, no parameter groups, no weight-decay masking** — AdamW is
//!   the one optimizer the task asks for.
//! * **No training loop, no metrics, no checkpoint format** — F09/F10.
//!
//! `optim` imports `crate::core`, `crate::tensor`, `crate::autograd`, `crate::nn` and
//! itself only (checked by `tests/optim_framework.rs::optim_source_rules`).

pub mod adamw;
pub mod clip;
pub mod ema;
pub mod grad;
pub mod sched;

pub use adamw::{
    AdamW, AdamWConfig, AdamWSlot, AdamWState, MissingGradPolicy, NonFinitePolicy, StepReport,
};
pub use clip::{clip_grad_norm, global_norm, ClipReport};
pub use ema::{Ema, EmaSlot};
pub use grad::{GradEntry, Gradients};
pub use sched::{ConstantLr, CosineDecay, LinearWarmup, LrSchedule, WarmupCosine};

use crate::core::error::Result;
use crate::nn::Parameter;

/// The optimizer interface: an update over named trainable parameters and gradients.
///
/// Every optimizer in this layer takes the list [`crate::nn::named_parameters`] returns
/// (one entry per parameter, tied weights reported once) and a [`Gradients`] buffer
/// keyed by those same names.
pub trait Optimizer {
    /// Apply one update to `params` from `grads` and report what happened.
    fn step(&mut self, params: &[(String, Parameter)], grads: &Gradients) -> Result<StepReport>;

    /// The learning rate the next step will use.
    fn lr(&self) -> f32;

    /// Set the learning rate (must be finite and `>= 0`).
    fn set_lr(&mut self, lr: f32) -> Result<()>;

    /// The number of completed steps.
    fn step_count(&self) -> usize;

    /// Zero the gradient buffer: the "zero_grad" of a training step.
    ///
    /// The default keeps the keys and zeroes the values; an optimizer whose gradients
    /// live somewhere else can override it.
    fn zero_grad(&self, grads: &mut Gradients) {
        grads.zero();
    }

    /// Set the learning rate from `schedule` for the step about to be taken, then step.
    ///
    /// The schedule is indexed by the optimizer's own step counter, so a resumed run
    /// needs no scheduler state.
    fn step_scheduled(
        &mut self,
        params: &[(String, Parameter)],
        grads: &Gradients,
        schedule: &dyn LrSchedule,
    ) -> Result<StepReport> {
        let lr = schedule.lr_at(self.step_count());
        self.set_lr(lr)?;
        self.step(params, grads)
    }
}

impl Optimizer for AdamW {
    fn step(&mut self, params: &[(String, Parameter)], grads: &Gradients) -> Result<StepReport> {
        AdamW::step(self, params, grads)
    }

    fn lr(&self) -> f32 {
        AdamW::lr(self)
    }

    fn set_lr(&mut self, lr: f32) -> Result<()> {
        AdamW::set_lr(self, lr)
    }

    fn step_count(&self) -> usize {
        AdamW::step_count(self)
    }
}
