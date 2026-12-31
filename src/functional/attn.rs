//! Attention primitives and additive masks.
//!
//! Contract:
//!
//! * `attention_scores(q, k, scale)` — `q: [Tq, D]`, `k: [Tk, D]` (both rank 2, same
//!   `D`); returns `[Tq, Tk]` with `scores[i][j] = scale · Σ_d q[i][d]·k[j][d]`, the dot
//!   accumulated in f32 in increasing `d` and scaled once afterwards.
//! * `causal_mask(tq, tk)` — the additive `[tq, tk]` mask: `0.0` where query `i` may
//!   attend to key `j` (`j <= i + (tk − tq)` when `tk >= tq`, i.e. the last `tq`
//!   positions of a `tk`-long context; `j <= i` when `tq == tk`) and `-inf` elsewhere.
//!   `tq > tk` has no consistent alignment and is [`Error::Shape`].
//! * `apply_mask(scores, mask)` — elementwise `scores + mask` (equal shapes required;
//!   this is [`crate::functional::elementwise::add`] with a mask-specific error text).
//! * `scaled_dot_product_attention(q, k, v, mask, scale)` — `q: [Tq, D]`,
//!   `k: [Tk, D]`, `v: [Tk, D]`; `scale` defaults to `1/√D`. Returns `[Tq, D]`:
//!   `softmax(mask(scores), last axis) @ v`. `Tk == 0` or `D == 0` is
//!   [`Error::Shape`]; `Tq == 0` gives a `[0, D]` tensor.
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major out.
//! * **numerics** — the score matrix is computed with [`crate::functional::matmul`]-free
//!   row loops (no allocation of `[Tq, Tk]` beyond the returned score tensor), the
//!   softmax subtracts the row max, and the output sums `p·v` in increasing key index.
//!   Deterministic. A `-inf` mask entry gives `0` weight, and an all-masked row gives
//!   `0/0 = NaN` — the mask is the caller's contract, not silently repaired.
//! * **gradient** — `dQ = scale · (dS @ K)` with `dS = softmax_backward(dP, P)` after
//!   `dP = dO @ Vᵀ`; `dK = scale · (dSᵀ @ Q)`; `dV = Pᵀ @ dO`. The pieces are the
//!   public ops of this layer ([`crate::functional::softmax::softmax_backward`],
//!   [`crate::functional::matmul::matmul`]); the legacy kernels
//!   (`kernels::attention_bwd`, `llm::softmax_bwd`) are unchanged.
//! * **limits** — the score tensor is the only `[Tq, Tk]` allocation; no dropout, no
//!   causal flag hidden in the op (a mask is passed explicitly).

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// `scale · q @ kᵀ` for `q: [Tq, D]`, `k: [Tk, D]` → `[Tq, Tk]`.
pub fn attention_scores(q: &Tensor<'_>, k: &Tensor<'_>, scale: f32) -> Result<Tensor<'static>> {
    if q.rank() != 2 || k.rank() != 2 {
        return Err(Error::Shape(format!(
            "attention_scores: q and k must be rank 2, got {} and {}",
            q.shape(),
            k.shape()
        )));
    }
    let qd = q.shape().as_slice();
    let kd = k.shape().as_slice();
    let (tq, d) = (qd[0], qd[1]);
    let (tk, d2) = (kd[0], kd[1]);
    if d != d2 {
        return Err(Error::Shape(format!(
            "attention_scores: head dim mismatch, {} vs {}",
            q.shape(),
            k.shape()
        )));
    }
    let qs = host_data(q, "attention_scores")?;
    let ks = host_data(k, "attention_scores")?;
    let mut out = vec![0f32; tq * tk];
    for i in 0..tq {
        for j in 0..tk {
            let mut acc = 0f32;
            for dd in 0..d {
                acc += qs[i * d + dd] * ks[j * d + dd];
            }
            out[i * tk + j] = acc * scale;
        }
    }
    from_host(Shape::new(vec![tq, tk]), out)
}

/// The additive causal mask for `tq` queries over `tk` keys (`0.0` allowed, `-inf` not).
pub fn causal_mask(tq: usize, tk: usize) -> Result<Tensor<'static>> {
    if tq > tk {
        return Err(Error::Shape(format!(
            "causal_mask: {tq} queries over {tk} keys has no causal alignment"
        )));
    }
    let offset = tk - tq;
    let mut out = vec![f32::NEG_INFINITY; tq * tk];
    for i in 0..tq {
        for j in 0..=i + offset {
            out[i * tk + j] = 0.0;
        }
    }
    from_host(Shape::new(vec![tq, tk]), out)
}

/// Add an additive mask to a score tensor (equal shapes required).
pub fn apply_mask(scores: &Tensor<'_>, mask: &Tensor<'_>) -> Result<Tensor<'static>> {
    if scores.shape() != mask.shape() {
        return Err(Error::Shape(format!(
            "apply_mask: mask shape {} does not match score shape {}",
            mask.shape(),
            scores.shape()
        )));
    }
    crate::functional::elementwise::add(scores, mask)
}

/// `softmax(mask(scale · q @ kᵀ)) @ v` with an optional additive mask.
pub fn scaled_dot_product_attention(
    q: &Tensor<'_>,
    k: &Tensor<'_>,
    v: &Tensor<'_>,
    mask: Option<&Tensor<'_>>,
    scale: Option<f32>,
) -> Result<Tensor<'static>> {
    if q.rank() != 2 || k.rank() != 2 || v.rank() != 2 {
        return Err(Error::Shape(format!(
            "scaled_dot_product_attention: q, k and v must be rank 2, got {}, {}, {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    let qd = q.shape().as_slice();
    let kd = k.shape().as_slice();
    let vd = v.shape().as_slice();
    let d = qd[1];
    let (tk, dk) = (kd[0], kd[1]);
    if d != dk || vd[0] != tk || vd[1] != d {
        return Err(Error::Shape(format!(
            "scaled_dot_product_attention: incompatible shapes q {}, k {}, v {}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if tk == 0 || d == 0 {
        return Err(Error::Shape(format!(
            "scaled_dot_product_attention: empty key axis or head dim (k {})",
            k.shape()
        )));
    }
    let s = scale.unwrap_or(1.0 / (d as f32).sqrt());
    let scores = attention_scores(q, k, s)?;
    let scores = match mask {
        Some(m) => apply_mask(&scores, m)?,
        None => scores,
    };
    let probs = crate::functional::softmax::softmax(&scores, 1)?;
    crate::functional::matmul::matmul(&probs, v)
}
