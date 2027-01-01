//! L4 — functional operations over [`Tensor`].
//!
//! F05 adds one consistent functional API on top of the `Tensor` metadata of F02:
//! every operation takes `&Tensor`, validates rank/shape/dtype/device **before** doing
//! any arithmetic, and returns `Result<Tensor<'static>>` (a host tensor). The families
//! are the ones the programme needs for the existing models:
//!
//! | file | contents |
//! | --- | --- |
//! | `elementwise.rs` | `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `neg`, `exp`, `ln`, `sqrt`, `abs`, `relu`, `sigmoid`, `tanh`, `silu`, `add_scalar`, `mul_scalar` |
//! | `reduce.rs` | `sum`, `mean`, `max`, `min` with explicit `axes` + `keepdim`, and the full reductions `sum_all`, `mean_all` |
//! | `matmul.rs` | `matmul` (rank 2) and `bmm` (rank 3) |
//! | `shape.rs` | `reshape`, `transpose`, `permute`, `contiguous`, `broadcast_to`, `squeeze`, `unsqueeze`, `cat`, `narrow` — plus the shape-contract table |
//! | `softmax.rs` | `softmax`, `log_softmax`, `logsumexp`, `softmax_backward` |
//! | `loss.rs` | `cross_entropy`, `cross_entropy_grad`, `mse_loss`, `mse_loss_grad`, `cosine_loss`, `cosine_loss_grad`, `bce_with_logits`, `bce_with_logits_grad` |
//! | `norm.rs` | `rms_norm`, `layer_norm`, `group_norm` |
//! | `embed.rs` | `embedding`, `embedding_grad`, `one_hot` |
//! | `attn.rs` | `attention_scores`, `causal_mask`, `apply_mask`, `scaled_dot_product_attention` |
//! | `conv.rs` | `conv2d`, `upsample_nearest2x`, `nchw_to_nhwc`, `nhwc_to_nchw` |
//!
//! What this layer is:
//!
//! * **one implementation per op.** There is no separate CPU and CUDA formula: the
//!   arithmetic lives in this layer and is dispatched on the storage of the inputs.
//!   A host tensor takes the host reference path; a device tensor takes the device
//!   path of `crate::device_ops` for the ops that have a kernel (`add`, `mul_scalar`,
//!   `silu`, `matmul` rank 2, `transpose` rank 2, `reshape`, `contiguous`); any other
//!   op rejects a device tensor with [`Error::Unsupported`] rather than silently
//!   downloading it.
//! * **validated before launch.** Rank, dimension bounds, shape compatibility, index
//!   range and element-count overflow are checked first and reported as
//!   [`Error::Shape`]; nothing is truncated, broadcast implicitly or resized.
//! * **explicit, documented contracts.** Every op states its input ranks, output
//!   shape, dtype, device, layout, numerical behaviour, gradient and limits in its
//!   doc comment; the summary table is in [`shape`] and in
//!   `docs/FUNCTIONAL_CONTRACT.md`.
//! * **deterministic.** Every loop is a sequential row-major loop over the contiguous
//!   buffer, in index order, in f32. No threads, no `HashMap`, no random state.
//!
//! What this layer is not:
//!
//! * no autograd recording — the differentiable forward/VJP maths of F03 stays in
//!   `crate::autograd::ops` (its source rule in `tests/autograd.rs` allows `core`,
//!   `tensor` and `autograd` only, so F03's forward half was **not** moved here);
//!   the overlap (`add`, `mul`, `relu`, `silu`, `matmul`, `sum`, `mean`) is checked
//!   for bit-identical parity in `tests/functional.rs`;
//! * no layers, no parameters, no optimizers — those are F06/F07;
//! * no CUDA launch and no PTX name **in this directory**: `tests/functional.rs`
//!   asserts that no file under `src/functional/` names a CUDA type, escapes into raw
//!   FFI, reads the environment, keeps process-global state, or panics on a fallible
//!   path. The device kernels are reached through `crate::device_ops`, the only
//!   module the layer may call besides `core` and `tensor`;
//! * no change to the legacy GPU wrappers: `kernels::*` and `llm::*` keep their exact
//!   signatures and behaviour, so every existing caller and test still compiles and
//!   runs unchanged.

pub mod attn;
pub mod conv;
pub mod elementwise;
pub mod embed;
pub mod loss;
pub mod matmul;
pub mod norm;
pub mod reduce;
pub mod shape;
pub mod softmax;

pub use attn::{apply_mask, attention_scores, causal_mask, scaled_dot_product_attention};
pub use conv::{conv2d, nchw_to_nhwc, nhwc_to_nchw, upsample_nearest2x};
pub use elementwise::{
    abs, add, add_scalar, div, exp, ln, maximum, minimum, mul, mul_scalar, neg, relu, sigmoid,
    silu, sqrt, sub, tanh,
};
pub use embed::{embedding, embedding_grad, one_hot};
pub use loss::{
    bce_with_logits, bce_with_logits_grad, cosine_loss, cosine_loss_grad, cross_entropy,
    cross_entropy_grad, mse_loss, mse_loss_grad,
};
pub use matmul::{bmm, matmul};
pub use norm::{group_norm, layer_norm, rms_norm};
pub use reduce::{max, mean, min, sum, sum_all, mean_all};
pub use shape::{
    broadcast_to, cat, contiguous, narrow, permute, reshape, squeeze, transpose, unsqueeze,
};
pub use softmax::{log_softmax, logsumexp, softmax, softmax_backward};

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::{Device, DeviceBuf, Storage, Tensor};

/// The host buffer of `x`, or [`Error::Unsupported`] when `x` is a device tensor that
/// the op has no device path for.
///
/// This is the host dispatch point of the functional layer: a host tensor selects the
/// CPU reference path; a device tensor reaches here only when the op has no device
/// kernel yet, and is refused with a message that names the op. It is never an
/// implicit download.
pub(crate) fn host_data<'a>(x: &'a Tensor<'_>, op: &str) -> Result<&'a [f32]> {
    match x.storage() {
        Storage::Host(v) => Ok(v),
        Storage::Dev(_) => Err(Error::Unsupported(format!(
            "{op}: the input is a device tensor and this op has no device kernel yet \
             (no implicit download) — call Tensor::to_host() first"
        ))),
    }
}

/// The device buffer of `x` when `x` is a device tensor, else `None`.
pub(crate) fn device_data<'a, 'd>(x: &'a Tensor<'d>) -> Option<&'a DeviceBuf<'d>> {
    match x.storage() {
        Storage::Dev(b) => Some(b),
        Storage::Host(_) => None,
    }
}

/// `Some((a, b))` when both operands are device tensors; `Ok(None)` when both are host
/// tensors; `Error::Device` when one is host and the other is on the device.
pub(crate) fn both_device<'a, 'da, 'db>(
    a: &'a Tensor<'da>,
    b: &'a Tensor<'db>,
    op: &str,
) -> Result<Option<(&'a DeviceBuf<'da>, &'a DeviceBuf<'db>)>> {
    match (a.storage(), b.storage()) {
        (Storage::Dev(da), Storage::Dev(db)) => Ok(Some((da, db))),
        (Storage::Host(_), Storage::Host(_)) => Ok(None),
        _ => Err(Error::Device(format!(
            "{op}: the operands live on different device kinds (one host, one CUDA); \
             move both to the same device first"
        ))),
    }
}

/// Build a device tensor of `shape` from a freshly allocated buffer on `dev`.
///
/// The caller writes the whole buffer (through `crate::device_ops`) before wrapping it.
pub(crate) fn device_alloc(dev: &Device, shape: &Shape) -> Result<DeviceBuf<'static>> {
    dev.alloc(shape.numel()?)
}

/// Build a host tensor from `shape` and a buffer of exactly `shape.numel()` elements.
pub(crate) fn from_host(shape: crate::core::shape::Shape, data: Vec<f32>) -> Result<Tensor<'static>> {
    Tensor::from_vec(shape, data)
}

/// Check that `dims` is a permutation of `0..rank`, returning a clear error otherwise.
pub(crate) fn check_permutation(dims: &[usize], rank: usize, op: &str) -> Result<()> {
    if dims.len() != rank {
        return Err(Error::Shape(format!(
            "{op}: expected {rank} dims (a permutation of 0..{rank}), got {}",
            dims.len()
        )));
    }
    let mut seen = vec![false; rank];
    for &d in dims {
        if d >= rank {
            return Err(Error::Shape(format!("{op}: dim {d} is out of range for rank {rank}")));
        }
        if seen[d] {
            return Err(Error::Shape(format!("{op}: dim {d} appears twice in {dims:?}")));
        }
        seen[d] = true;
    }
    Ok(())
}
