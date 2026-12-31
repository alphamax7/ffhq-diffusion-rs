//! AdamW with explicit beta / epsilon / weight-decay semantics (F07).
//!
//! ## The update rule (identical to the legacy trainer)
//!
//! For parameter value `p`, gradient `g`, moments `m` (first) and `v` (second), step
//! counter `t` (1-based) and the configuration `(lr, β₁, β₂, ε, λ)`:
//!
//! ```text
//! m ← β₁·m + (1 − β₁)·g
//! v ← β₂·v + (1 − β₂)·g²
//! m̂ = m / (1 − β₁ᵗ)          v̂ = v / (1 − β₂ᵗ)          (bias correction)
//! p ← p − lr · ( m̂ / (√v̂ + ε) + λ·p )
//! ```
//!
//! That is `llm_model::adamw_step` line for line, including the order of the arithmetic
//! (the weight decay is added *inside* the bracket, so the decay is applied to the
//! pre-update `p` and is **decoupled** from the adaptive term — this is AdamW, not L2
//! added to the gradient). `tests/optim_framework.rs::adamw_matches_the_legacy_update_rule`
//! compares the two implementations value by value over several steps.
//!
//! ## State is keyed by name and shape
//!
//! Each parameter gets one [`AdamWSlot`] holding `m` and `v`, looked up by the name
//! `named_parameters` gave it. The slot records the parameter's shape: a slot whose
//! shape no longer matches the parameter is an [`Error::Shape`], never a silent resize.
//! A gradient for a name that is not in the parameter list is an [`Error::Other`].
//!
//! ## Missing and non-finite gradients are policy, not silence
//!
//! * a parameter with `requires_grad == false` is skipped (counted in
//!   [`StepReport::skipped_frozen`]);
//! * a trainable parameter with no gradient is [`MissingGradPolicy::Error`] by default,
//!   or skipped with [`MissingGradPolicy::Skip`];
//! * a non-finite gradient is [`NonFinitePolicy::Error`] by default (the whole step is
//!   refused and nothing is written), [`NonFinitePolicy::SkipStep`] (nothing is written,
//!   the step counter does not advance) or [`NonFinitePolicy::SkipParameter`] (that
//!   parameter is left untouched, the others are updated).
//!
//! ## Device
//!
//! Every `Parameter` is a host tensor (F04), so the update is a host loop. There is no
//! device-resident path in F07 and none is claimed: the framework has no device
//! parameter type until the backend split of F11 and the model migration of F12. The
//! legacy device kernels (`kernels::adamw_step_raw`, `kernels::adamw_ema_multi_raw`) are
//! untouched and still used by the binaries.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::Parameter;
use crate::optim::clip::{clip_grad_norm, global_norm};
use crate::optim::grad::Gradients;

/// What to do when a gradient holds `NaN` or an infinity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonFinitePolicy {
    /// Refuse the whole step with an error; nothing is written, the step counter does
    /// not advance.
    Error,
    /// Skip the whole step silently (reported in [`StepReport`]); nothing is written and
    /// the step counter does not advance, so the next finite step keeps the same bias
    /// correction.
    SkipStep,
    /// Skip only the offending parameters; the others are updated and the step counter
    /// advances.
    SkipParameter,
}

/// What to do when a trainable parameter has no gradient in the [`Gradients`] buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MissingGradPolicy {
    /// Refuse the step with an error (the default: a missing gradient is usually a bug).
    Error,
    /// Skip that parameter (its moments and value stay as they were).
    Skip,
}

/// The hyperparameters of [`AdamW`].
///
/// The defaults are the legacy trainer's: `lr = 1e-3`, `β₁ = 0.9`, `β₂ = 0.999`,
/// `ε = 1e-8`, `λ = 0.01` (the values `src/bin/k2.rs` passes to
/// `llm_model::adamw_step`), no clipping, and the strict policies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdamWConfig {
    /// Step size (must be finite and `>= 0`).
    pub lr: f32,
    /// First-moment decay, `β₁` (must be in `[0, 1)`).
    pub beta1: f32,
    /// Second-moment decay, `β₂` (must be in `[0, 1)`).
    pub beta2: f32,
    /// Denominator offset, `ε` (must be finite and `> 0`).
    pub eps: f32,
    /// Decoupled weight decay, `λ` (must be finite and `>= 0`).
    pub weight_decay: f32,
    /// Optional global-norm clip applied to a **copy** of the gradients before the
    /// update; the caller's [`Gradients`] buffer is never modified by [`AdamW::step`].
    pub grad_clip: Option<f32>,
    /// Policy for a non-finite gradient.
    pub non_finite: NonFinitePolicy,
    /// Policy for a missing gradient.
    pub missing_grad: MissingGradPolicy,
}

impl Default for AdamWConfig {
    fn default() -> AdamWConfig {
        AdamWConfig {
            lr: 1e-3,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 0.01,
            grad_clip: None,
            non_finite: NonFinitePolicy::Error,
            missing_grad: MissingGradPolicy::Error,
        }
    }
}

impl AdamWConfig {
    /// The default configuration with this learning rate.
    pub fn new(lr: f32) -> AdamWConfig {
        AdamWConfig { lr, ..AdamWConfig::default() }
    }

    /// Reject an impossible hyperparameter instead of producing `NaN` weights.
    pub fn validate(&self) -> Result<()> {
        if !self.lr.is_finite() || self.lr < 0.0 {
            return Err(Error::Other(format!("AdamW: lr must be finite and >= 0, got {}", self.lr)));
        }
        if !(0.0..1.0).contains(&self.beta1) {
            return Err(Error::Other(format!("AdamW: beta1 must be in [0, 1), got {}", self.beta1)));
        }
        if !(0.0..1.0).contains(&self.beta2) {
            return Err(Error::Other(format!("AdamW: beta2 must be in [0, 1), got {}", self.beta2)));
        }
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(Error::Other(format!("AdamW: eps must be finite and > 0, got {}", self.eps)));
        }
        if !self.weight_decay.is_finite() || self.weight_decay < 0.0 {
            return Err(Error::Other(format!(
                "AdamW: weight_decay must be finite and >= 0, got {}",
                self.weight_decay
            )));
        }
        if let Some(max) = self.grad_clip {
            if !max.is_finite() || max <= 0.0 {
                return Err(Error::Other(format!(
                    "AdamW: grad_clip must be finite and > 0, got {max}"
                )));
            }
        }
        Ok(())
    }
}

/// The optimizer state of one parameter: its name, its shape and the two moments.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWSlot {
    /// The parameter name the slot belongs to.
    pub name: String,
    /// The shape of the parameter (and of both moments).
    pub shape: Shape,
    /// First moment, one value per parameter element.
    pub m: Vec<f32>,
    /// Second moment, one value per parameter element.
    pub v: Vec<f32>,
}

/// A complete AdamW state — what a checkpoint must store to resume a run.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamWState {
    /// Number of completed steps (drives the bias correction).
    pub step: usize,
    /// The learning rate in force.
    pub lr: f32,
    /// One slot per parameter that has been updated, in first-update order.
    pub slots: Vec<AdamWSlot>,
}

/// What one [`AdamW::step`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Completed steps after the call (`0` when the step was refused or skipped).
    pub step: usize,
    /// The learning rate the step used.
    pub lr: f32,
    /// Number of parameters written.
    pub updated: usize,
    /// Number of parameters skipped because `requires_grad == false`.
    pub skipped_frozen: usize,
    /// Trainable parameters with no gradient (only with [`MissingGradPolicy::Skip`]).
    pub skipped_missing: Vec<String>,
    /// Parameters whose gradient was non-finite and were left untouched.
    pub skipped_non_finite: Vec<String>,
    /// Global L2 norm of the gradients before clipping (`NaN` when non-finite).
    pub grad_norm: f32,
    /// True when the global-norm clip scaled the gradients.
    pub clipped: bool,
    /// False when the whole step was skipped (non-finite gradient with `SkipStep`).
    pub applied: bool,
}

/// The AdamW optimizer.
pub struct AdamW {
    cfg: AdamWConfig,
    lr: f32,
    step: usize,
    slots: Vec<AdamWSlot>,
}

impl AdamW {
    /// Build an optimizer from `cfg` (validated: a bad hyperparameter is an error).
    pub fn new(cfg: AdamWConfig) -> Result<AdamW> {
        cfg.validate()?;
        Ok(AdamW { cfg, lr: cfg.lr, step: 0, slots: Vec::new() })
    }

    /// The configuration (including the configured base learning rate).
    pub fn config(&self) -> &AdamWConfig {
        &self.cfg
    }

    /// The learning rate the next step will use.
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// Set the learning rate (a scheduler calls this; must be finite and `>= 0`).
    pub fn set_lr(&mut self, lr: f32) -> Result<()> {
        if !lr.is_finite() || lr < 0.0 {
            return Err(Error::Other(format!("AdamW: lr must be finite and >= 0, got {lr}")));
        }
        self.lr = lr;
        Ok(())
    }

    /// The number of completed steps.
    pub fn step_count(&self) -> usize {
        self.step
    }

    /// The slot of `name`, when it has been updated at least once.
    pub fn slot(&self, name: &str) -> Option<&AdamWSlot> {
        self.slots.iter().find(|s| s.name == name)
    }

    /// Every slot, in first-update order.
    pub fn slots(&self) -> &[AdamWSlot] {
        &self.slots
    }

    /// The complete state, for a checkpoint.
    pub fn state(&self) -> AdamWState {
        AdamWState { step: self.step, lr: self.lr, slots: self.slots.clone() }
    }

    /// Replace the state from a checkpoint.
    ///
    /// Strict: a state entry whose `m`/`v` length does not match its shape, a duplicate
    /// name, or an entry whose shape disagrees with a slot this optimizer already holds
    /// is an [`Error::State`]; the optimizer is left unchanged in that case (the state
    /// is validated into a scratch list first).
    pub fn load_state(&mut self, state: &AdamWState) -> Result<()> {
        if !state.lr.is_finite() || state.lr < 0.0 {
            return Err(Error::State(format!(
                "AdamW::load_state: lr must be finite and >= 0, got {}",
                state.lr
            )));
        }
        let mut slots: Vec<AdamWSlot> = Vec::with_capacity(state.slots.len());
        for s in state.slots.iter() {
            let numel = s.shape.numel()?;
            if s.m.len() != numel || s.v.len() != numel {
                return Err(Error::State(format!(
                    "AdamW::load_state: slot `{}` has shape {} ({numel} elements) but m has {} and v has {} values",
                    s.name,
                    s.shape,
                    s.m.len(),
                    s.v.len()
                )));
            }
            if slots.iter().any(|e| e.name == s.name) {
                return Err(Error::State(format!(
                    "AdamW::load_state: duplicate slot name `{}`",
                    s.name
                )));
            }
            slots.push(s.clone());
        }
        for existing in self.slots.iter() {
            match slots.iter().find(|s| s.name == existing.name) {
                Some(s) if s.shape == existing.shape => {}
                Some(s) => {
                    return Err(Error::State(format!(
                        "AdamW::load_state: slot `{}` has shape {} but the optimizer state has {}",
                        existing.name, existing.shape, s.shape
                    )))
                }
                None => {
                    return Err(Error::State(format!(
                        "AdamW::load_state: the optimizer has a slot for `{}` that the state does not contain",
                        existing.name
                    )))
                }
            }
        }
        self.slots = slots;
        self.step = state.step;
        self.lr = state.lr;
        Ok(())
    }

    /// Apply one AdamW update to `params` from `grads`.
    ///
    /// `params` is the list [`crate::nn::named_parameters`] returns: each parameter once,
    /// under its stable name, in a deterministic order. `grads` is not modified (the clip
    /// works on a copy), so the caller keeps its gradient buffer for a later inspection.
    pub fn step(&mut self, params: &[(String, Parameter)], grads: &Gradients) -> Result<StepReport> {
        for entry in grads.iter() {
            if !params.iter().any(|(name, _)| *name == entry.name) {
                return Err(Error::Other(format!(
                    "AdamW::step: gradient for unknown parameter `{}`",
                    entry.name
                )));
            }
        }

        // Collect the working gradients of the trainable parameters.
        let mut work = Gradients::new();
        let mut skipped_frozen = 0usize;
        let mut skipped_missing: Vec<String> = Vec::new();
        for (name, param) in params {
            if !param.requires_grad() {
                skipped_frozen += 1;
                continue;
            }
            let shape = param.shape()?;
            match grads.get_entry(name) {
                Some(entry) => {
                    if entry.shape != shape {
                        return Err(Error::Shape(format!(
                            "AdamW::step: `{name}` is {shape} but its gradient is {}",
                            entry.shape
                        )));
                    }
                    work.add(name, shape, &entry.data)?;
                }
                None => match self.cfg.missing_grad {
                    MissingGradPolicy::Error => {
                        return Err(Error::Other(format!(
                            "AdamW::step: no gradient for trainable parameter `{name}`"
                        )))
                    }
                    MissingGradPolicy::Skip => skipped_missing.push(name.clone()),
                },
            }
        }

        // Non-finite gradients: the policy decides before anything is written.
        let bad = work.non_finite();
        let mut skipped_non_finite: Vec<String> = Vec::new();
        if !bad.is_empty() {
            match self.cfg.non_finite {
                NonFinitePolicy::Error => {
                    return Err(Error::Other(format!(
                        "AdamW::step: non-finite gradient for {} (policy: error)",
                        bad.join(", ")
                    )))
                }
                NonFinitePolicy::SkipStep => {
                    return Ok(StepReport {
                        step: self.step,
                        lr: self.lr,
                        updated: 0,
                        skipped_frozen,
                        skipped_missing,
                        skipped_non_finite: bad,
                        grad_norm: f32::NAN,
                        clipped: false,
                        applied: false,
                    })
                }
                NonFinitePolicy::SkipParameter => {
                    for name in bad.iter() {
                        work.remove(name);
                    }
                    skipped_non_finite = bad;
                }
            }
        }

        // Optional global-norm clip, on the working copy only.
        let mut grad_norm = global_norm(&work);
        let mut clipped = false;
        if let Some(max) = self.cfg.grad_clip {
            let report = clip_grad_norm(&mut work, max)?;
            grad_norm = report.total_norm;
            clipped = report.clipped;
        }

        let t = self.step + 1;
        let bc1 = 1.0 - self.cfg.beta1.powi(t as i32);
        let bc2 = 1.0 - self.cfg.beta2.powi(t as i32);
        let (b1, b2, eps, wd, lr) =
            (self.cfg.beta1, self.cfg.beta2, self.cfg.eps, self.cfg.weight_decay, self.lr);

        let mut updated = 0usize;
        for (name, param) in params {
            if !param.requires_grad() {
                continue;
            }
            let g = match work.get(name) {
                Some(g) => g,
                None => continue, // missing (Skip) or skipped non-finite
            };
            let shape = param.shape()?;
            let slot_idx = match self.slots.iter().position(|s| s.name == *name) {
                Some(i) => {
                    if self.slots[i].shape != shape {
                        return Err(Error::State(format!(
                            "AdamW::step: slot `{name}` has shape {} but the parameter is {shape}",
                            self.slots[i].shape
                        )));
                    }
                    i
                }
                None => {
                    self.slots.push(AdamWSlot {
                        name: name.clone(),
                        shape: shape.clone(),
                        m: vec![0.0; g.len()],
                        v: vec![0.0; g.len()],
                    });
                    self.slots.len() - 1
                }
            };

            let mut p = param.data()?;
            if p.len() != g.len() {
                return Err(Error::Shape(format!(
                    "AdamW::step: `{name}` has {} values but its gradient has {}",
                    p.len(),
                    g.len()
                )));
            }
            {
                let slot = &mut self.slots[slot_idx];
                for i in 0..p.len() {
                    let gi = g[i];
                    slot.m[i] = b1 * slot.m[i] + (1.0 - b1) * gi;
                    slot.v[i] = b2 * slot.v[i] + (1.0 - b2) * gi * gi;
                    let mh = slot.m[i] / bc1;
                    let vh = slot.v[i] / bc2;
                    p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
                }
            }
            param.copy_from_slice(&p)?;
            updated += 1;
        }
        // The counter drives the bias correction, so it only advances when the step
        // actually wrote something (a step with every parameter frozen or skipped is
        // not a completed step).
        if updated > 0 {
            self.step = t;
        }

        Ok(StepReport {
            step: self.step,
            lr: self.lr,
            updated,
            skipped_frozen,
            skipped_missing,
            skipped_non_finite,
            grad_norm,
            clipped,
            applied: true,
        })
    }
}
