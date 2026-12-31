//! Reductions with explicit axes and keep-dims semantics.
//!
//! Contract (identical for every function in this file):
//!
//! * **input rank** — any, including rank 0. `axes` are dims of the input, each
//!   `0 <= a < rank`; an out-of-range axis, or the same axis twice, is
//!   [`Error::Shape`]. An **empty `axes` slice means "all axes"**.
//! * **output shape** — the input shape with each reduced dim kept as `1`
//!   (`keepdim = true`) or dropped (`keepdim = false`). Reducing every dim with
//!   `keepdim = false` gives the rank-0 scalar shape `()`. The output element count
//!   is the product of the surviving dims (0 when a surviving dim is 0).
//! * **dtype / device / layout** — f32, host tensors only (a device tensor is
//!   [`Error::Unsupported`]), contiguous row-major out.
//! * **numerics** — one sequential f32 accumulation per output element, in index
//!   order of the reduced dims (row-major over the input). `sum` of an empty
//!   reduction is `0.0`. `mean`, `max` and `min` of an empty reduction (a reduced dim
//!   of size 0) are [`Error::Shape`], never a silent `0` or `±inf`. `max`/`min`
//!   propagate `NaN`.
//! * **gradient** — `sum`: `1` broadcast back over the reduced dims; `mean`: `1/count`
//!   where `count` is the number of reduced elements; `max`/`min`: `1` at the winning
//!   position of each reduction (the first one on a tie, deterministically) and `0`
//!   elsewhere.
//! * **limits** — `sum`/`mean` of a non-empty tensor never allocate beyond the output
//!   size; no temporary of the input size is created.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// The layout of a reduction: which input dims are reduced, the output shape and the
/// per-input-dim weight of the output linear index.
struct Plan {
    out_shape: Shape,
    /// For each input dim: its contribution to the output linear index (0 when the dim
    /// is reduced).
    contrib: Vec<usize>,
    /// Number of elements folded into one output element (0 for an empty reduction).
    count: usize,
}

fn plan(shape: &Shape, axes: &[usize], keepdim: bool, op: &str) -> Result<Plan> {
    let dims = shape.as_slice();
    let rank = dims.len();
    let mut reduce = vec![false; rank];
    for &a in axes {
        if a >= rank {
            return Err(Error::Shape(format!(
                "{op}: axis {a} is out of range for rank {rank} (shape {shape})"
            )));
        }
        if reduce[a] {
            return Err(Error::Shape(format!("{op}: axis {a} appears twice in {axes:?}")));
        }
        reduce[a] = true;
    }
    if axes.is_empty() {
        for r in reduce.iter_mut() {
            *r = true;
        }
    }

    // Output shape and the output position of each surviving dim.
    let mut out_dims = Vec::new();
    let mut out_pos = vec![usize::MAX; rank];
    for d in 0..rank {
        if reduce[d] {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_pos[d] = out_dims.len();
            out_dims.push(dims[d]);
        }
    }
    let out_shape = Shape::new(out_dims);
    let out_strides = out_shape.contiguous_strides();
    let out_strides = out_strides.as_slice();

    let mut contrib = vec![0usize; rank];
    for d in 0..rank {
        if !reduce[d] {
            contrib[d] = out_strides[out_pos[d]];
        }
    }

    let mut count: usize = 1;
    for d in 0..rank {
        if reduce[d] {
            count = count.saturating_mul(dims[d]);
        }
    }

    Ok(Plan { out_shape, contrib, count })
}

/// Shared reduction driver: fold every input element into its output slot.
fn fold(
    x: &Tensor<'_>,
    axes: &[usize],
    keepdim: bool,
    op: &str,
    init: f32,
    combine: impl Fn(f32, f32) -> f32,
    finish: impl Fn(f32, usize) -> Result<f32>,
) -> Result<Tensor<'static>> {
    let p = plan(x.shape(), axes, keepdim, op)?;
    let src = host_data(x, op)?;
    let numel = src.len();
    let out_numel = p.out_shape.numel()?;
    let mut out = vec![init; out_numel];

    let dims = x.shape().as_slice();
    let in_strides = x.shape().contiguous_strides();
    let in_strides = in_strides.as_slice();
    for idx in 0..numel {
        let mut out_idx = 0usize;
        let mut rem = idx;
        for d in 0..dims.len() {
            let c = (rem / in_strides[d]) % dims[d];
            rem -= c * in_strides[d];
            out_idx += c * p.contrib[d];
        }
        out[out_idx] = combine(out[out_idx], src[idx]);
    }

    for v in out.iter_mut() {
        *v = finish(*v, p.count)?;
    }
    from_host(p.out_shape, out)
}

/// Sum over `axes` (empty `axes` = all axes). `keepdim` keeps reduced dims as `1`.
pub fn sum(x: &Tensor<'_>, axes: &[usize], keepdim: bool) -> Result<Tensor<'static>> {
    fold(x, axes, keepdim, "sum", 0.0, |acc, v| acc + v, |acc, _| Ok(acc))
}

/// Arithmetic mean over `axes`. An empty reduction is [`Error::Shape`].
pub fn mean(x: &Tensor<'_>, axes: &[usize], keepdim: bool) -> Result<Tensor<'static>> {
    fold(x, axes, keepdim, "mean", 0.0, |acc, v| acc + v, |acc, count| {
        if count == 0 {
            Err(Error::Shape("mean: the reduced dimensions contain no elements".to_string()))
        } else {
            Ok(acc / count as f32)
        }
    })
}

/// Maximum over `axes`. `NaN` propagates; an empty reduction is [`Error::Shape`].
pub fn max(x: &Tensor<'_>, axes: &[usize], keepdim: bool) -> Result<Tensor<'static>> {
    fold(x, axes, keepdim, "max", f32::NEG_INFINITY, |acc, v| {
        if acc.is_nan() || v.is_nan() {
            f32::NAN
        } else if v > acc {
            v
        } else {
            acc
        }
    }, |acc, count| {
        if count == 0 {
            Err(Error::Shape("max: the reduced dimensions contain no elements".to_string()))
        } else {
            Ok(acc)
        }
    })
}

/// Minimum over `axes`. `NaN` propagates; an empty reduction is [`Error::Shape`].
pub fn min(x: &Tensor<'_>, axes: &[usize], keepdim: bool) -> Result<Tensor<'static>> {
    fold(x, axes, keepdim, "min", f32::INFINITY, |acc, v| {
        if acc.is_nan() || v.is_nan() {
            f32::NAN
        } else if v < acc {
            v
        } else {
            acc
        }
    }, |acc, count| {
        if count == 0 {
            Err(Error::Shape("min: the reduced dimensions contain no elements".to_string()))
        } else {
            Ok(acc)
        }
    })
}

/// The sum of every element as a rank-0 tensor (the sum of an empty tensor is `0.0`).
pub fn sum_all(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    sum(x, &[], false)
}

/// The mean of every element as a rank-0 tensor (empty tensor is [`Error::Shape`]).
pub fn mean_all(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    mean(x, &[], false)
}
