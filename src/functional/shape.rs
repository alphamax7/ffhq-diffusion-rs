//! Shape and layout operations, and the shape-contract table of the functional layer.
//!
//! # Shape-contract table (F05)
//!
//! Every public operation of `crate::functional` is listed here. `dtype` is `f32` and
//! `device` is "host tensors only" for all of them (a device tensor is
//! [`Error::Unsupported`], never a silent download); the layout is contiguous
//! row-major in and out. "none" in the broadcast column means shapes must match
//! exactly — broadcasting is only ever explicit, through [`broadcast_to`].
//!
//! | op | input ranks | broadcast rule | output shape |
//! | --- | --- | --- | --- |
//! | `add(a, b)` | any, any | none | `a.shape()` |
//! | `sub(a, b)` | any, any | none | `a.shape()` |
//! | `mul(a, b)` | any, any | none | `a.shape()` |
//! | `div(a, b)` | any, any | none | `a.shape()` |
//! | `maximum(a, b)` | any, any | none | `a.shape()` |
//! | `minimum(a, b)` | any, any | none | `a.shape()` |
//! | `neg(x)` | any | — | `x.shape()` |
//! | `exp(x)` | any | — | `x.shape()` |
//! | `ln(x)` | any | — | `x.shape()` |
//! | `sqrt(x)` | any | — | `x.shape()` |
//! | `abs(x)` | any | — | `x.shape()` |
//! | `relu(x)` | any | — | `x.shape()` |
//! | `sigmoid(x)` | any | — | `x.shape()` |
//! | `tanh(x)` | any | — | `x.shape()` |
//! | `silu(x)` | any | — | `x.shape()` |
//! | `add_scalar(x, s)` | any | — | `x.shape()` |
//! | `mul_scalar(x, s)` | any | — | `x.shape()` |
//! | `sum(x, axes, keepdim)` | any | — | dims of `x` with each reduced dim kept as 1 or dropped |
//! | `mean(x, axes, keepdim)` | any | — | as `sum` |
//! | `max(x, axes, keepdim)` | any | — | as `sum` |
//! | `min(x, axes, keepdim)` | any | — | as `sum` |
//! | `sum_all(x)` | any | — | `()` (rank 0) |
//! | `mean_all(x)` | any | — | `()` (rank 0) |
//! | `matmul(a, b)` | 2, 2 | none | `[a.0, b.1]` |
//! | `bmm(a, b)` | 3, 3 | none (same batch) | `[batch, a.1, b.2]` |
//! | `reshape(x, shape)` | any | — | `shape` (same element count) |
//! | `transpose(x, d0, d1)` | any (d0 ≠ d1) | — | `x.shape()` with dims d0 and d1 swapped |
//! | `permute(x, dims)` | any | — | `[x.shape[dims[0]], …]` |
//! | `contiguous(x)` | any | — | `x.shape()` |
//! | `broadcast_to(x, shape)` | any | explicit right-aligned, size-1 dims only | `shape` |
//! | `squeeze(x, dim)` | ≥ 1 | — | `x.shape()` without a size-1 dim |
//! | `unsqueeze(x, dim)` | any | — | `x.shape()` with a 1 inserted at `dim` |
//! | `cat(xs, dim)` | ≥ 1, equal ranks | none (equal except `dim`) | `dim` summed |
//! | `narrow(x, dim, start, len)` | ≥ 1 | — | `dim` replaced by `len` |
//! | `softmax(x, axis)` | ≥ 1 | — | `x.shape()` |
//! | `log_softmax(x, axis)` | ≥ 1 | — | `x.shape()` |
//! | `logsumexp(x, axis, keepdim)` | ≥ 1 | — | as `sum` |
//! | `softmax_backward(g, y, axis)` | ≥ 1, same shape | none | `g.shape()` |
//! | `cross_entropy(logits, targets)` | 2 (`[N, C]`) | — | `()` (mean over N) |
//! | `cross_entropy_grad(logits, targets)` | 2 (`[N, C]`) | — | `[N, C]` |
//! | `mse_loss(a, b)` | any, any | none | `()` (mean over all elements) |
//! | `mse_loss_grad(a, b)` | any, any | none | `a.shape()` |
//! | `rms_norm(x, weight, eps)` | ≥ 1 | none | `x.shape()` |
//! | `layer_norm(x, weight, bias, eps)` | ≥ 1 | none | `x.shape()` |
//! | `group_norm(x, groups, weight, bias, eps)` | 4 (`[N, C, H, W]`) | — | `x.shape()` |
//! | `embedding(weight, indices)` | 2 (`[V, D]`) | — | `[len(indices), D]` |
//! | `embedding_grad(weight, indices, g)` | 2 (`[V, D]`) | — | `[V, D]` |
//! | `one_hot(indices, depth)` | — | — | `[len(indices), depth]` |
//! | `attention_scores(q, k, scale)` | 2, 2 (`[Tq, D]`, `[Tk, D]`) | — | `[Tq, Tk]` |
//! | `causal_mask(tq, tk)` | — | — | `[tq, tk]` |
//! | `apply_mask(scores, mask)` | any, any | none | `scores.shape()` |
//! | `scaled_dot_product_attention(q, k, v, mask, scale)` | 2, 2, 2 | — | `[Tq, D]` |
//! | `conv2d(x, w, bias, stride, padding)` | 4, 4 (`[N,Cin,H,W]`, `[Cout,Cin,KH,KW]`) | — | `[N, Cout, Hout, Wout]` |
//! | `upsample_nearest2x(x)` | 4 (`[N, C, H, W]`) | — | `[N, C, 2H, 2W]` |
//! | `nchw_to_nhwc(x)` | 4 | — | `[N, H, W, C]` |
//! | `nhwc_to_nchw(x)` | 4 | — | `[N, C, H, W]` |
//!
//! `tests/functional.rs::shape_contract_table_covers_the_public_api` parses this table
//! and checks that every row names a public function of the layer.
//!
//! # Layout operations
//!
//! All tensors in this build are contiguous row-major, so these operations are real
//! copies: `reshape`/`transpose`/`permute`/`narrow`/`cat` produce a fresh contiguous
//! tensor with the requested shape (there is no non-contiguous view type yet), and
//! [`contiguous`] is the explicit copy that a view would need.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{check_permutation, device_alloc, device_data, from_host, host_data};

/// A contiguous copy of `x` with the same shape (the explicit "make it contiguous"
/// call; a no-op in value, always a fresh buffer).
pub fn contiguous(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    if let Some(dx) = device_data(x) {
        let shape = x.shape().clone();
        let mut out = device_alloc(dx.device(), &shape)?;
        crate::device_ops::copy(dx, &mut out)?;
        return Tensor::from_device_buf(shape, out);
    }
    let src = host_data(x, "contiguous")?;
    from_host(x.shape().clone(), src.to_vec())
}

/// Same elements, new shape. The element count must be unchanged (row-major order).
///
/// A device tensor is copied device-to-device (`copy_f32`); there are no shared buffers
/// yet, so the result is always a fresh allocation, as on the host.
pub fn reshape(x: &Tensor<'_>, shape: Shape) -> Result<Tensor<'static>> {
    let want = shape.numel()?;
    if want != x.numel() {
        return Err(Error::Shape(format!(
            "reshape: cannot reshape {} ({} elements) into {}",
            x.shape(),
            x.numel(),
            shape
        )));
    }
    if let Some(dx) = device_data(x) {
        let mut out = device_alloc(dx.device(), &shape)?;
        crate::device_ops::copy(dx, &mut out)?;
        return Tensor::from_device_buf(shape, out);
    }
    let src = host_data(x, "reshape")?;
    from_host(shape, src.to_vec())
}

/// Swap dims `d0` and `d1`. `d0 == d1` or an out-of-range dim is [`Error::Shape`].
pub fn transpose(x: &Tensor<'_>, d0: usize, d1: usize) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    let rank = dims.len();
    if d0 >= rank || d1 >= rank {
        return Err(Error::Shape(format!(
            "transpose: dims ({d0}, {d1}) are out of range for shape {}",
            x.shape()
        )));
    }
    if d0 == d1 {
        return Err(Error::Shape(format!(
            "transpose: dims must be distinct, got ({d0}, {d1})"
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims.swap(d0, d1);
    let out_shape = Shape::new(out_dims.clone());
    if let Some(dx) = device_data(x) {
        if rank != 2 {
            return Err(Error::Unsupported(format!(
                "transpose: the device path supports rank 2 only (got shape {}); \
                 call Tensor::to_host() first",
                x.shape()
            )));
        }
        let (rows, cols) = (dims[0], dims[1]);
        let mut out = device_alloc(dx.device(), &out_shape)?;
        crate::device_ops::transpose2d(dx, &mut out, rows, cols)?;
        return Tensor::from_device_buf(out_shape, out);
    }
    let src = host_data(x, "transpose")?;
    let out_strides = out_shape.contiguous_strides();
    let out_strides = out_strides.as_slice();
    let in_strides = x.shape().contiguous_strides();
    let in_strides = in_strides.as_slice();

    let mut out = vec![0f32; src.len()];
    for (oidx, slot) in out.iter_mut().enumerate() {
        let mut rem = oidx;
        let mut iidx = 0usize;
        for d in 0..rank {
            let c = (rem / out_strides[d]) % out_dims[d];
            rem -= c * out_strides[d];
            let src_dim = if d == d0 {
                d1
            } else if d == d1 {
                d0
            } else {
                d
            };
            iidx += c * in_strides[src_dim];
        }
        *slot = src[iidx];
    }
    from_host(out_shape, out)
}

/// Reorder the dims: output dim `i` is input dim `dims[i]`. `dims` must be a
/// permutation of `0..rank` (checked).
pub fn permute(x: &Tensor<'_>, dims: &[usize]) -> Result<Tensor<'static>> {
    let in_dims = x.shape().as_slice();
    let rank = in_dims.len();
    check_permutation(dims, rank, "permute")?;
    let src = host_data(x, "permute")?;
    let out_dims: Vec<usize> = dims.iter().map(|&d| in_dims[d]).collect();
    let out_shape = Shape::new(out_dims.clone());
    let out_strides = out_shape.contiguous_strides();
    let out_strides = out_strides.as_slice();
    let in_strides = x.shape().contiguous_strides();
    let in_strides = in_strides.as_slice();

    let mut out = vec![0f32; src.len()];
    for (oidx, slot) in out.iter_mut().enumerate() {
        let mut rem = oidx;
        let mut iidx = 0usize;
        for i in 0..rank {
            let c = (rem / out_strides[i]) % out_dims[i];
            rem -= c * out_strides[i];
            iidx += c * in_strides[dims[i]];
        }
        *slot = src[iidx];
    }
    from_host(out_shape, out)
}

/// Broadcast `x` to `shape` (right-aligned): each target dim must equal the source dim
/// or the source dim must be 1, and the target rank may not be smaller.
///
/// This is the **only** broadcasting in the functional layer; binary ops require equal
/// shapes. `x` must be a host tensor.
pub fn broadcast_to(x: &Tensor<'_>, shape: Shape) -> Result<Tensor<'static>> {
    let src_dims = x.shape().as_slice();
    let dst_dims = shape.as_slice();
    let r = src_dims.len();
    let tr = dst_dims.len();
    if tr < r {
        return Err(Error::Shape(format!(
            "broadcast_to: cannot broadcast {} to {} (target rank is smaller)",
            x.shape(),
            shape
        )));
    }
    let off = tr - r;
    for i in 0..r {
        let s = src_dims[i];
        let t = dst_dims[off + i];
        if s != t && s != 1 {
            return Err(Error::Shape(format!(
                "broadcast_to: cannot broadcast {} to {} (dim {i} is {s}, target {t})",
                x.shape(),
                shape
            )));
        }
    }
    let src = host_data(x, "broadcast_to")?;
    let out_numel = shape.numel()?;
    let out_strides = shape.contiguous_strides();
    let out_strides = out_strides.as_slice();
    let in_strides = x.shape().contiguous_strides();
    let in_strides = in_strides.as_slice();

    let mut out = vec![0f32; out_numel];
    for (oidx, slot) in out.iter_mut().enumerate() {
        let mut rem = oidx;
        let mut iidx = 0usize;
        for d in 0..tr {
            let c = if dst_dims[d] == 0 { 0 } else { (rem / out_strides[d]) % dst_dims[d] };
            rem -= c * out_strides[d];
            if d >= off {
                let i = d - off;
                let s = src_dims[i];
                if s != 1 {
                    iidx += c * in_strides[i];
                }
            }
        }
        *slot = src[iidx];
    }
    from_host(shape, out)
}

/// Drop a size-1 dim. A dim that is not 1, or is out of range, is [`Error::Shape`].
pub fn squeeze(x: &Tensor<'_>, dim: usize) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    if dim >= dims.len() {
        return Err(Error::Shape(format!(
            "squeeze: dim {dim} is out of range for shape {}",
            x.shape()
        )));
    }
    if dims[dim] != 1 {
        return Err(Error::Shape(format!(
            "squeeze: dim {dim} of {} is {} (must be 1)",
            x.shape(),
            dims[dim]
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims.remove(dim);
    let src = host_data(x, "squeeze")?;
    from_host(Shape::new(out_dims), src.to_vec())
}

/// Insert a size-1 dim at `dim` (`0..=rank`).
pub fn unsqueeze(x: &Tensor<'_>, dim: usize) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    if dim > dims.len() {
        return Err(Error::Shape(format!(
            "unsqueeze: dim {dim} is out of range for shape {} (max {})",
            x.shape(),
            dims.len()
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims.insert(dim, 1);
    let src = host_data(x, "unsqueeze")?;
    from_host(Shape::new(out_dims), src.to_vec())
}

/// Concatenate tensors along `dim`. Every operand must have the same rank and the same
/// shape except along `dim`; an empty list is [`Error::Shape`].
pub fn cat(xs: &[&Tensor<'_>], dim: usize) -> Result<Tensor<'static>> {
    let first = match xs.first() {
        Some(t) => *t,
        None => return Err(Error::Shape("cat: the tensor list is empty".to_string())),
    };
    let rank = first.rank();
    if dim >= rank {
        return Err(Error::Shape(format!(
            "cat: dim {dim} is out of range for shape {}",
            first.shape()
        )));
    }
    let base = first.shape().as_slice();
    let mut total = 0usize;
    for t in xs {
        if t.rank() != rank {
            return Err(Error::Shape(format!(
                "cat: rank mismatch, {} vs {}",
                t.shape(),
                first.shape()
            )));
        }
        let d = t.shape().as_slice();
        for i in 0..rank {
            if i != dim && d[i] != base[i] {
                return Err(Error::Shape(format!(
                    "cat: shape mismatch on dim {i}, {} vs {}",
                    t.shape(),
                    first.shape()
                )));
            }
        }
        total = total
            .checked_add(d[dim])
            .ok_or_else(|| Error::Shape("cat: concatenated dim overflows".to_string()))?;
    }

    let mut out_dims = base.to_vec();
    out_dims[dim] = total;
    let out_shape = Shape::new(out_dims.clone());
    let out_numel = out_shape.numel()?;
    let inner: usize = out_dims[dim + 1..].iter().product();
    let outer: usize = out_dims[..dim].iter().product();
    let mut out = vec![0f32; out_numel];

    let mut offset = 0usize;
    for t in xs {
        let src = host_data(t, "cat")?;
        let n = t.shape().as_slice()[dim];
        for o in 0..outer {
            let dst_start = (o * total + offset) * inner;
            let src_start = o * n * inner;
            out[dst_start..dst_start + n * inner]
                .copy_from_slice(&src[src_start..src_start + n * inner]);
        }
        offset += n;
    }
    from_host(out_shape, out)
}

/// Take `len` positions along `dim`, starting at `start` (a slice, as a copy).
pub fn narrow(x: &Tensor<'_>, dim: usize, start: usize, len: usize) -> Result<Tensor<'static>> {
    let dims = x.shape().as_slice();
    if dim >= dims.len() {
        return Err(Error::Shape(format!(
            "narrow: dim {dim} is out of range for shape {}",
            x.shape()
        )));
    }
    let end = start
        .checked_add(len)
        .ok_or_else(|| Error::Shape("narrow: start + len overflows".to_string()))?;
    if end > dims[dim] {
        return Err(Error::Shape(format!(
            "narrow: range [{start}, {end}) is out of range for dim {dim} of size {}",
            dims[dim]
        )));
    }
    let mut out_dims = dims.to_vec();
    out_dims[dim] = len;
    let out_shape = Shape::new(out_dims.clone());
    let inner: usize = out_dims[dim + 1..].iter().product();
    let outer: usize = out_dims[..dim].iter().product();
    let n = dims[dim];
    let src = host_data(x, "narrow")?;
    let mut out = vec![0f32; out_shape.numel()?];
    for o in 0..outer {
        let dst_start = o * len * inner;
        let src_start = (o * n + start) * inner;
        out[dst_start..dst_start + len * inner]
            .copy_from_slice(&src[src_start..src_start + len * inner]);
    }
    from_host(out_shape, out)
}
