//! Normalisation primitives: RMSNorm, LayerNorm and GroupNorm.
//!
//! Contract:
//!
//! * `rms_norm(x, weight, eps)` — `x` rank ≥ 1; the normalisation runs over the **last**
//!   dim `D`. `y = x · rsqrt(mean(x²) + eps)`, then `y · weight` when a weight is
//!   given. `weight` must be rank 1 with `D` elements. Output shape = `x.shape()`.
//! * `layer_norm(x, weight, bias, eps)` — same layout; the mean and the **biased**
//!   variance over the last dim: `y = (x − μ) · rsqrt(σ² + eps)`, then `· weight + bias`
//!   with optional `[D]` weight and bias.
//! * `group_norm(x, groups, weight, bias, eps)` — `x: [N, C, H, W]`, `C % groups == 0`;
//!   each `(n, group)` normalises its `(C/groups)·H·W` elements with the biased
//!   variance, then applies a per-channel `[C]` weight and bias.
//! * **errors** — a last dim of 0, a rank below the minimum, a weight/bias whose shape
//!   is not `[D]` / `[C]`, `groups == 0`, `C % groups != 0` or a device tensor are
//!   typed errors ([`Error::Shape`] / [`Error::Unsupported`]), never a NaN result or a
//!   silent download.
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major out.
//! * **numerics** — the mean/variance are accumulated in f32 in index order over the
//!   normalised axis (one pass for the mean, a second for the variance — no
//!   catastrophic cancellation from `E[x²] − E[x]²`); `eps` is added before `rsqrt`, as
//!   in the existing `llm::rmsnorm_fwd` kernel (`rsqrt(mean + eps)`), and the scale is
//!   `1/sqrt(...)` in f32. Deterministic.
//! * **gradient** — the standard backward of each op:
//!   RMSNorm `dx = (w·g − x·mean(w·g·x)/D) · rsqrt(mean(x²)+eps)` and
//!   `dw = Σ g·x·rsqrt(...)`; LayerNorm `dx = rsqrt(σ²+eps)·(ĝ − mean(ĝ) − x̂·mean(ĝ·x̂))`
//!   with `ĝ = g·w` and `x̂` the normalised input, `dw = Σ g·x̂`, `db = Σ g`;
//!   GroupNorm is LayerNorm over the group with a per-channel affine. The backward
//!   kernels of the existing models (`kernels::group_norm_bwd`, `llm::rmsnorm_bwd`)
//!   are unchanged; a numeric check of the forward formulas is in `tests/functional.rs`.
//! * **limits** — O(numel) work, one output buffer, no temporary of the input size.

use crate::core::error::{Error, Result};
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// Check an optional affine parameter against the expected length `n`.
fn check_affine<'a>(
    p: Option<&'a Tensor<'_>>,
    n: usize,
    name: &str,
    op: &str,
) -> Result<Option<&'a [f32]>> {
    match p {
        None => Ok(None),
        Some(t) => {
            if t.rank() != 1 || t.shape().as_slice()[0] != n {
                return Err(Error::Shape(format!(
                    "{op}: {name} must have shape [{n}], got {}",
                    t.shape()
                )));
            }
            Ok(Some(host_data(t, op)?))
        }
    }
}

/// RMSNorm over the last dim: `x · rsqrt(mean(x²) + eps)`, optionally scaled by `weight`.
pub fn rms_norm(
    x: &Tensor<'_>,
    weight: Option<&Tensor<'_>>,
    eps: f32,
) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    if dims.is_empty() {
        return Err(Error::Shape("rms_norm: input must have rank >= 1".to_string()));
    }
    let d = dims[dims.len() - 1];
    if d == 0 {
        return Err(Error::Shape(format!(
            "rms_norm: the last dim of {} is 0",
            x.shape()
        )));
    }
    let w = check_affine(weight, d, "weight", "rms_norm")?;
    let src = host_data(x, "rms_norm")?;
    let rows = src.len() / d;
    let mut out = vec![0f32; src.len()];
    for r in 0..rows {
        let row = &src[r * d..r * d + d];
        let mut ss = 0f32;
        for &v in row {
            ss += v * v;
        }
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        for j in 0..d {
            let s = match w {
                Some(ws) => ws[j],
                None => 1.0,
            };
            out[r * d + j] = row[j] * inv * s;
        }
    }
    from_host(x.shape().clone(), out)
}

/// LayerNorm over the last dim: `(x − μ) · rsqrt(σ² + eps)`, then `· weight + bias`.
pub fn layer_norm(
    x: &Tensor<'_>,
    weight: Option<&Tensor<'_>>,
    bias: Option<&Tensor<'_>>,
    eps: f32,
) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    if dims.is_empty() {
        return Err(Error::Shape("layer_norm: input must have rank >= 1".to_string()));
    }
    let d = dims[dims.len() - 1];
    if d == 0 {
        return Err(Error::Shape(format!(
            "layer_norm: the last dim of {} is 0",
            x.shape()
        )));
    }
    let w = check_affine(weight, d, "weight", "layer_norm")?;
    let b = check_affine(bias, d, "bias", "layer_norm")?;
    let src = host_data(x, "layer_norm")?;
    let rows = src.len() / d;
    let mut out = vec![0f32; src.len()];
    for r in 0..rows {
        let row = &src[r * d..r * d + d];
        let mut mean = 0f32;
        for &v in row {
            mean += v;
        }
        mean /= d as f32;
        let mut var = 0f32;
        for &v in row {
            let dv = v - mean;
            var += dv * dv;
        }
        var /= d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..d {
            let mut y = (row[j] - mean) * inv;
            if let Some(ws) = w {
                y *= ws[j];
            }
            if let Some(bs) = b {
                y += bs[j];
            }
            out[r * d + j] = y;
        }
    }
    from_host(x.shape().clone(), out)
}

/// GroupNorm on `[N, C, H, W]`: `groups` groups of `C/groups` channels, per-channel
/// `[C]` weight and bias, biased variance.
pub fn group_norm(
    x: &Tensor<'_>,
    groups: usize,
    weight: Option<&Tensor<'_>>,
    bias: Option<&Tensor<'_>>,
    eps: f32,
) -> Result<Tensor<'static>> {
    if x.rank() != 4 {
        return Err(Error::Shape(format!(
            "group_norm: input must be rank 4 [N, C, H, W], got {}",
            x.shape()
        )));
    }
    let dims = x.shape().as_slice();
    let (n, c, h, wd) = (dims[0], dims[1], dims[2], dims[3]);
    if groups == 0 {
        return Err(Error::Shape("group_norm: groups must be >= 1".to_string()));
    }
    if c % groups != 0 {
        return Err(Error::Shape(format!(
            "group_norm: C = {c} is not divisible by {groups} groups"
        )));
    }
    let cg = c / groups;
    if cg * h * wd == 0 {
        return Err(Error::Shape(format!(
            "group_norm: a group of {} is empty",
            x.shape()
        )));
    }
    let w = check_affine(weight, c, "weight", "group_norm")?;
    let b = check_affine(bias, c, "bias", "group_norm")?;
    let src = host_data(x, "group_norm")?;
    let hw = h * wd;
    let per_group = cg * hw;
    let mut out = vec![0f32; src.len()];
    for ni in 0..n {
        for g in 0..groups {
            let start = (ni * c + g * cg) * hw;
            let slice = &src[start..start + per_group];
            let mut mean = 0f32;
            for &v in slice {
                mean += v;
            }
            mean /= per_group as f32;
            let mut var = 0f32;
            for &v in slice {
                let dv = v - mean;
                var += dv * dv;
            }
            var /= per_group as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for ci in 0..cg {
                let ch = g * cg + ci;
                let scale = match w {
                    Some(ws) => ws[ch],
                    None => 1.0,
                };
                let shift = match b {
                    Some(bs) => bs[ch],
                    None => 0.0,
                };
                let base = start + ci * hw;
                for k in 0..hw {
                    out[base + k] = (src[base + k] - mean) * inv * scale + shift;
                }
            }
        }
    }
    from_host(x.shape().clone(), out)
}
