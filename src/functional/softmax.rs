//! Softmax, log-softmax, log-sum-exp and the softmax VJP.
//!
//! Contract:
//!
//! * **input** — rank ≥ 1; `axis < rank` (an out-of-range axis is [`Error::Shape`]).
//!   The reduction runs over that one axis; every other dim is a batch dim.
//! * **output shape** — `softmax`/`log_softmax`: the input shape. `logsumexp`:
//!   the input shape with `axis` kept as `1` (`keepdim = true`) or dropped
//!   (`keepdim = false`). `softmax_backward`: `g.shape()` (`g` and `y` must match).
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major out.
//! * **numerics** — the max is subtracted before `exp` (so `softmax(1000, 1000)` is
//!   `0.5, 0.5` and never overflows); `log_softmax = x - max - ln(Σ exp(x - max))`
//!   keeps the `x - max` term for accuracy instead of `ln(softmax)`. `exp` is the f32
//!   `exp`; one sequential pass over the axis in increasing index. An axis of size 0
//!   gives [`Error::Shape`] for `softmax`/`log_softmax`/`logsumexp` (there is no
//!   distribution over nothing); a size-1 axis gives `1.0` / `0.0` / the value.
//! * **gradient** — `softmax_backward(g, y, axis)` implements
//!   `dx_i = y_i · (g_i − Σ_j g_j·y_j)` for a softmax output `y`. For a log-softmax
//!   output `y` (with `p = exp(y)` the corresponding probabilities) the VJP is
//!   `dx_i = g_i − p_i · Σ_j g_j`; `tests/functional.rs` checks both against central
//!   finite differences.
//! * **limits** — one temporary of the axis length per slice (not per element); the
//!   output is the input's element count.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// The `(outer, axis_len, inner)` split of a shape around `axis`.
fn split(x: &Tensor<'_>, axis: usize, op: &str) -> Result<(usize, usize, usize)> {
    let dims = x.shape().as_slice();
    if dims.is_empty() {
        return Err(Error::Shape(format!("{op}: a rank-0 tensor has no axis {axis}")));
    }
    if axis >= dims.len() {
        return Err(Error::Shape(format!(
            "{op}: axis {axis} is out of range for shape {}",
            x.shape()
        )));
    }
    let n = dims[axis];
    if n == 0 {
        return Err(Error::Shape(format!(
            "{op}: axis {axis} of {} has length 0",
            x.shape()
        )));
    }
    let outer: usize = dims[..axis].iter().product();
    let inner: usize = dims[axis + 1..].iter().product();
    Ok((outer, n, inner))
}

/// `softmax(x, axis)` — numerically stable, along one axis.
pub fn softmax(x: &Tensor<'_>, axis: usize) -> Result<Tensor<'static>> {
    let (outer, n, inner) = split(x, axis, "softmax")?;
    let src = host_data(x, "softmax")?;
    let mut out = vec![0f32; src.len()];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let mut m = f32::NEG_INFINITY;
            for k in 0..n {
                let v = src[base + k * inner];
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0f32;
            for k in 0..n {
                let e = (src[base + k * inner] - m).exp();
                out[base + k * inner] = e;
                sum += e;
            }
            for k in 0..n {
                out[base + k * inner] /= sum;
            }
        }
    }
    from_host(x.shape().clone(), out)
}

/// `log_softmax(x, axis) = x - max - ln Σ exp(x - max)`.
pub fn log_softmax(x: &Tensor<'_>, axis: usize) -> Result<Tensor<'static>> {
    let (outer, n, inner) = split(x, axis, "log_softmax")?;
    let src = host_data(x, "log_softmax")?;
    let mut out = vec![0f32; src.len()];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let mut m = f32::NEG_INFINITY;
            for k in 0..n {
                let v = src[base + k * inner];
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0f32;
            for k in 0..n {
                sum += (src[base + k * inner] - m).exp();
            }
            let lse = m + sum.ln();
            for k in 0..n {
                out[base + k * inner] = src[base + k * inner] - lse;
            }
        }
    }
    from_host(x.shape().clone(), out)
}

/// `logsumexp(x, axis) = max + ln Σ exp(x - max)`, with explicit `keepdim`.
pub fn logsumexp(x: &Tensor<'_>, axis: usize, keepdim: bool) -> Result<Tensor<'static>> {
    let (outer, n, inner) = split(x, axis, "logsumexp")?;
    let src = host_data(x, "logsumexp")?;
    let dims = x.shape().as_slice();
    let mut out_dims = dims.to_vec();
    if keepdim {
        out_dims[axis] = 1;
    } else {
        out_dims.remove(axis);
    }
    let out_shape = Shape::new(out_dims);
    let mut out = vec![0f32; outer * inner];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let mut m = f32::NEG_INFINITY;
            for k in 0..n {
                let v = src[base + k * inner];
                if v > m {
                    m = v;
                }
            }
            let mut sum = 0f32;
            for k in 0..n {
                sum += (src[base + k * inner] - m).exp();
            }
            out[o * inner + i] = m + sum.ln();
        }
    }
    from_host(out_shape, out)
}

/// VJP of `softmax`: given the incoming gradient `g` and the **softmax output** `y`,
/// returns `dx_i = y_i · (g_i − Σ_j g_j·y_j)` along `axis`.
pub fn softmax_backward(
    g: &Tensor<'_>,
    y: &Tensor<'_>,
    axis: usize,
) -> Result<Tensor<'static>> {
    if g.shape() != y.shape() {
        return Err(Error::Shape(format!(
            "softmax_backward: gradient shape {} does not match output shape {}",
            g.shape(),
            y.shape()
        )));
    }
    let (outer, n, inner) = split(y, axis, "softmax_backward")?;
    let gs = host_data(g, "softmax_backward")?;
    let ys = host_data(y, "softmax_backward")?;
    let mut out = vec![0f32; ys.len()];
    for o in 0..outer {
        for i in 0..inner {
            let base = o * n * inner + i;
            let mut dot = 0f32;
            for k in 0..n {
                dot += gs[base + k * inner] * ys[base + k * inner];
            }
            for k in 0..n {
                out[base + k * inner] = ys[base + k * inner] * (gs[base + k * inner] - dot);
            }
        }
    }
    from_host(y.shape().clone(), out)
}
