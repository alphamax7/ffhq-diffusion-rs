//! Global-norm gradient clipping with a numerically safe reduction (F07).
//!
//! `‖g‖₂` over every gradient value of every parameter is the standard clipping norm.
//! Summing `g·g` directly overflows to `inf` for a large gradient (`1e20` squared is
//! `inf` in `f32`) and underflows to zero for a tiny one, so the reduction is done in
//! two passes:
//!
//! 1. `s = max |g|` over every value (exact, no arithmetic that can overflow);
//! 2. `‖g‖ = s · sqrt( Σ (g/s)² )`, with every term in `[0, 1]` and the sum
//!    accumulated in `f64`.
//!
//! That gives the true norm for values from `1e-38` to `3e38` — the whole `f32` range
//! (see `tests/optim_framework.rs::the_global_norm_survives_extreme_scales`).

use crate::core::error::{Error, Result};
use crate::optim::grad::Gradients;

/// What [`clip_grad_norm`] did.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipReport {
    /// The global L2 norm **before** clipping (`NaN` when a gradient is non-finite).
    pub total_norm: f32,
    /// The threshold that was applied.
    pub max_norm: f32,
    /// The factor every gradient was multiplied by (`1.0` when nothing was clipped).
    pub scale: f32,
    /// True when `total_norm > max_norm` and the gradients were scaled.
    pub clipped: bool,
    /// Parameters whose gradient holds a non-finite value. When this is non-empty
    /// **nothing was modified**: a non-finite norm has no meaningful scale factor.
    pub non_finite: Vec<String>,
}

/// The global L2 norm of every gradient value, computed without overflow.
///
/// Returns `f32::NAN` when any value is non-finite (the norm of a non-finite vector is
/// not a number), and `0.0` for an empty or all-zero buffer.
pub fn global_norm(grads: &Gradients) -> f32 {
    if !grads.all_finite() {
        return f32::NAN;
    }
    let mut scale = 0.0f32;
    for entry in grads.iter() {
        for v in entry.data.iter() {
            let a = v.abs();
            if a > scale {
                scale = a;
            }
        }
    }
    if scale == 0.0 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for entry in grads.iter() {
        for v in entry.data.iter() {
            let r = (*v as f64) / (scale as f64);
            sum += r * r;
        }
    }
    ((scale as f64) * sum.sqrt()) as f32
}

/// Scale every gradient down so that the global L2 norm is at most `max_norm` (up to
/// floating-point rounding of the scale factor).
///
/// * `max_norm` must be finite and `> 0` (`Error::Other` otherwise).
/// * When the norm is already `<= max_norm` nothing is changed and `scale == 1.0`.
/// * When any value is non-finite the call is a no-op that **reports** the offending
///   parameter names in [`ClipReport::non_finite`] and sets `total_norm = NaN`,
///   `scale = 1.0`, `clipped = false`. Deciding what a non-finite gradient means is the
///   optimizer's policy ([`crate::optim::NonFinitePolicy`]), not the clipper's.
/// * The gradients are scaled in place; the factor is `max_norm / total_norm`.
pub fn clip_grad_norm(grads: &mut Gradients, max_norm: f32) -> Result<ClipReport> {
    if !max_norm.is_finite() || max_norm <= 0.0 {
        return Err(Error::Other(format!(
            "clip_grad_norm: max_norm must be finite and > 0, got {max_norm}"
        )));
    }
    let non_finite = grads.non_finite();
    if !non_finite.is_empty() {
        return Ok(ClipReport {
            total_norm: f32::NAN,
            max_norm,
            scale: 1.0,
            clipped: false,
            non_finite,
        });
    }
    let total_norm = global_norm(grads);
    if total_norm > max_norm {
        let scale = max_norm / total_norm;
        for entry in grads.iter_mut() {
            for v in entry.data.iter_mut() {
                *v *= scale;
            }
        }
        return Ok(ClipReport {
            total_norm,
            max_norm,
            scale,
            clipped: true,
            non_finite: Vec::new(),
        });
    }
    Ok(ClipReport { total_norm, max_norm, scale: 1.0, clipped: false, non_finite: Vec::new() })
}
