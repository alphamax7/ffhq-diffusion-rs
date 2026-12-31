//! Embedding gather / scatter and one-hot.
//!
//! Contract:
//!
//! * `embedding(weight, indices)` — `weight: [V, D]` (rank 2), `indices` a slice of
//!   vocabulary indices in `0..V`. Output `[indices.len(), D]`, row `i` a copy of
//!   `weight[indices[i]]`. An index `>= V` (or a wrong weight rank) is
//!   [`Error::Shape`]. An empty index list gives a `[0, D]` tensor.
//! * `embedding_grad(weight, indices, grad_out)` — the VJP of `embedding`: a `[V, D]`
//!   tensor that adds `grad_out[i]` into row `indices[i]` for every `i`, **in index
//!   order** (repeated indices accumulate deterministically; no atomics, no ordering
//!   dependence). `grad_out` must be `[indices.len(), D]`.
//! * `one_hot(indices, depth)` — `[indices.len(), depth]` f32 with a `1.0` at
//!   `(i, indices[i])` and `0.0` elsewhere; an index `>= depth` is [`Error::Shape`].
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major out.
//! * **numerics** — exact copies and sums; no arithmetic beyond the accumulation of
//!   repeated indices.
//! * **limits** — the output is `V·D` (the weight's size) or `N·D`; no other temporary.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// Gather rows of `weight` by `indices`.
pub fn embedding(weight: &Tensor<'_>, indices: &[usize]) -> Result<Tensor<'static>> {
    if weight.rank() != 2 {
        return Err(Error::Shape(format!(
            "embedding: weight must be rank 2 [V, D], got {}",
            weight.shape()
        )));
    }
    let dims = weight.shape().as_slice();
    let (v, d) = (dims[0], dims[1]);
    for (i, &ix) in indices.iter().enumerate() {
        if ix >= v {
            return Err(Error::Shape(format!(
                "embedding: index {ix} at position {i} is out of range for {v} rows"
            )));
        }
    }
    let src = host_data(weight, "embedding")?;
    let mut out = Vec::with_capacity(indices.len() * d);
    for &ix in indices {
        out.extend_from_slice(&src[ix * d..ix * d + d]);
    }
    from_host(Shape::new(vec![indices.len(), d]), out)
}

/// The VJP of [`embedding`]: scatter-add `grad_out` rows into a zero `[V, D]` tensor.
pub fn embedding_grad(
    weight: &Tensor<'_>,
    indices: &[usize],
    grad_out: &Tensor<'_>,
) -> Result<Tensor<'static>> {
    if weight.rank() != 2 {
        return Err(Error::Shape(format!(
            "embedding_grad: weight must be rank 2 [V, D], got {}",
            weight.shape()
        )));
    }
    let dims = weight.shape().as_slice();
    let (v, d) = (dims[0], dims[1]);
    let gd = grad_out.shape().as_slice();
    if grad_out.rank() != 2 || gd[0] != indices.len() || gd[1] != d {
        return Err(Error::Shape(format!(
            "embedding_grad: grad_out must be [{}, {d}], got {}",
            indices.len(),
            grad_out.shape()
        )));
    }
    for (i, &ix) in indices.iter().enumerate() {
        if ix >= v {
            return Err(Error::Shape(format!(
                "embedding_grad: index {ix} at position {i} is out of range for {v} rows"
            )));
        }
    }
    let g = host_data(grad_out, "embedding_grad")?;
    let mut out = vec![0f32; v * d];
    for (i, &ix) in indices.iter().enumerate() {
        let row = &g[i * d..i * d + d];
        let dst = &mut out[ix * d..ix * d + d];
        for j in 0..d {
            dst[j] += row[j];
        }
    }
    from_host(Shape::new(vec![v, d]), out)
}

/// One-hot rows: `[indices.len(), depth]` f32.
pub fn one_hot(indices: &[usize], depth: usize) -> Result<Tensor<'static>> {
    if depth == 0 && !indices.is_empty() {
        return Err(Error::Shape(
            "one_hot: depth 0 cannot encode any index".to_string(),
        ));
    }
    for (i, &ix) in indices.iter().enumerate() {
        if ix >= depth {
            return Err(Error::Shape(format!(
                "one_hot: index {ix} at position {i} is out of range for depth {depth}"
            )));
        }
    }
    let mut out = vec![0f32; indices.len() * depth];
    for (i, &ix) in indices.iter().enumerate() {
        out[i * depth + ix] = 1.0;
    }
    from_host(Shape::new(vec![indices.len(), depth]), out)
}
