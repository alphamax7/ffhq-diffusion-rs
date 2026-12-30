//! Device-resident JEPA predictor: the same maths as [`super::predictor`], but the
//! predictor weights, activations and gradients live on the GPU.
//!
//! The host path uploads `h` (a `[rows, d]` hidden-state batch) and runs two matmuls in
//! Rust; for the medium model that is ~0.7 GFLOP of CPU work per step, serialised with the
//! GPU. Here `h` stays where the LLM produced it (`cache.hf`), the forward is two
//! `gemm_tc` calls plus a SiLU, the loss is the `cosine_rows` kernel, and only one float
//! (the loss) comes back per sequence.
//!
//! ```text
//!   z    = h_t @ w1 + b1        (gemm_tc + bias_add_nhwc)
//!   act  = silu(z)              (silu_fwd)
//!   pred = act @ w2 + b2        (gemm_tc + bias_add_nhwc)
//!   loss, dpred = cosine_rows(pred, h_{t+horizon})   target stop-grad
//!   dpred *= lambda / rows      (mean over positions and the JEPA weight)
//!   dw2  = act^T @ dpred        db2 = colsum(dpred)
//!   dact = dpred @ w2^T ;  dz = dact * silu'(z)
//!   dw1  = h_t^T @ dz           db1 = colsum(dz)
//!   dh   = dz @ w1^T            ([rows, d], zero on the target-only rows)
//! ```
//!
//! The gradient buffers accumulate across the batch (call `zeros` once per step, then
//! `download` once per step).

use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels as k;

use super::{JepaConfig, JepaPredictor};

/// Device copy of the predictor weights.
pub struct JepaDev {
    pub d: usize,
    pub hidden: usize,
    pub w1: Buffer, // [d, hidden]
    pub b1: Buffer, // [hidden]
    pub w2: Buffer, // [hidden, d]
    pub b2: Buffer, // [d]
}

impl JepaDev {
    pub fn upload(gpu: &Gpu, p: &JepaPredictor) -> Result<JepaDev, String> {
        Ok(JepaDev {
            d: p.d,
            hidden: p.hidden,
            w1: Buffer::from_slice(gpu, &p.w1)?,
            b1: Buffer::from_slice(gpu, &p.b1)?,
            w2: Buffer::from_slice(gpu, &p.w2)?,
            b2: Buffer::from_slice(gpu, &p.b2)?,
        })
    }
}

/// Device gradient buffers, in `JepaPredictor::to_flat` order (`w1, b1, w2, b2`).
pub struct JepaDevGrads {
    pub w1: Buffer,
    pub b1: Buffer,
    pub w2: Buffer,
    pub b2: Buffer,
}

impl JepaDevGrads {
    pub fn zeros(gpu: &Gpu, d: usize, hidden: usize) -> Result<JepaDevGrads, String> {
        Ok(JepaDevGrads {
            w1: Buffer::zeros(gpu, d * hidden)?,
            b1: Buffer::zeros(gpu, hidden)?,
            w2: Buffer::zeros(gpu, hidden * d)?,
            b2: Buffer::zeros(gpu, d)?,
        })
    }

    /// One download of the flat gradient vector.
    pub fn download(&self) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        out.extend_from_slice(&self.w1.to_vec()?);
        out.extend_from_slice(&self.b1.to_vec()?);
        out.extend_from_slice(&self.w2.to_vec()?);
        out.extend_from_slice(&self.b2.to_vec()?);
        Ok(out)
    }
}

/// One JEPA term on the device.
///
/// `h` is a `[rows, d]` device buffer of hidden states (the LLM's `cache.hf`); the target
/// `h_{t+horizon}` is a pointer offset into the same buffer, so nothing is copied.
/// Returns `(loss, dh)` where `loss` is the mean over the `rows - horizon` positions and
/// `dh` is a `[rows, d]` device buffer holding `lambda * dL/dh` (non-zero on the `h_t`
/// rows only) — add it to `d_hf` in the LLM backward. Predictor gradients are added to
/// `grads`. Only the loss (one float) is downloaded.
pub fn jepa_term_dev(
    gpu: &Gpu,
    w: &JepaDev,
    h: &Buffer,
    rows: usize,
    d: usize,
    cfg: &JepaConfig,
    grads: &mut JepaDevGrads,
) -> Result<(f32, Buffer), String> {
    if h.len != rows * d {
        return Err(format!(
            "jepa_term_dev: h has {} values, expected {}x{}",
            h.len, rows, d
        ));
    }
    jepa_term_dev_ptr(gpu, w, h.ptr(), rows, d, cfg, grads)
}

/// [`jepa_term_dev`] on a raw device pointer — used to score one sequence inside a
/// batched `[b*t, d]` hidden-state buffer (the target must not cross a sequence boundary).
pub fn jepa_term_dev_ptr(
    gpu: &Gpu,
    w: &JepaDev,
    h: CUdeviceptr,
    rows: usize,
    d: usize,
    cfg: &JepaConfig,
    grads: &mut JepaDevGrads,
) -> Result<(f32, Buffer), String> {
    cfg.check(rows)?;
    if w.d != d {
        return Err(format!(
            "jepa_term_dev: predictor is for d={}, hidden states are d={}",
            w.d, d
        ));
    }
    let hd = w.hidden;
    let n = rows - cfg.horizon;
    let x = h;
    let target = h + (cfg.horizon * d * 4) as u64;

    // forward: z = x @ w1 + b1, act = silu(z), pred = act @ w2 + b2
    let z = gpu.alloc(n * hd)?;
    k::gemm_tc_raw(gpu, x, w.w1.ptr(), z.ptr(), n, hd, d)?;
    k::bias_add_nhwc_raw(gpu, z.ptr(), w.b1.ptr(), n * hd, hd)?;
    let act = gpu.alloc(n * hd)?;
    k::silu_fwd_raw(gpu, z.ptr(), act.ptr(), n * hd)?;
    let pred = gpu.alloc(n * d)?;
    k::gemm_tc_raw(gpu, act.ptr(), w.w2.ptr(), pred.ptr(), n, d, hd)?;
    k::bias_add_nhwc_raw(gpu, pred.ptr(), w.b2.ptr(), n * d, d)?;

    // cosine loss per row and dpred (un-normalised)
    let loss_rows = gpu.alloc(n)?;
    let dpred = gpu.alloc(n * d)?;
    k::cosine_rows_raw(gpu, pred.ptr(), target, loss_rows.ptr(), dpred.ptr(), n, d)?;

    // mean over positions: one float back
    let total = gpu.alloc(1)?;
    k::colsum_rows_raw(gpu, loss_rows.ptr(), total.ptr(), n, 1)?;
    let loss = total.to_vec()?[0] / n as f32;

    // dpred *= lambda / n
    k::scale_f32_raw(gpu, dpred.ptr(), dpred.ptr(), n * d, cfg.lambda / n as f32)?;

    // backward: dparams (accumulated) and dh
    let act_t = gpu.alloc(hd * n)?;
    k::transpose_raw(gpu, act.ptr(), act_t.ptr(), n, hd)?; // [hd, n]
    let dw2 = gpu.alloc(hd * d)?;
    k::gemm_tc_raw(gpu, act_t.ptr(), dpred.ptr(), dw2.ptr(), hd, d, n)?;
    k::add_f32_raw(gpu, grads.w2.ptr(), dw2.ptr(), grads.w2.ptr(), hd * d)?;
    let db2 = gpu.alloc(d)?;
    k::colsum_rows_raw(gpu, dpred.ptr(), db2.ptr(), n, d)?;
    k::add_f32_raw(gpu, grads.b2.ptr(), db2.ptr(), grads.b2.ptr(), d)?;

    let w2t = gpu.alloc(d * hd)?;
    k::transpose_raw(gpu, w.w2.ptr(), w2t.ptr(), hd, d)?; // [d, hd]
    let dact = gpu.alloc(n * hd)?;
    k::gemm_tc_raw(gpu, dpred.ptr(), w2t.ptr(), dact.ptr(), n, hd, d)?;
    let dz = gpu.alloc(n * hd)?;
    k::silu_bwd_raw(gpu, z.ptr(), dact.ptr(), dz.ptr(), n * hd)?;

    let xt = gpu.alloc(d * n)?;
    k::transpose_raw(gpu, x, xt.ptr(), n, d)?; // [d, n]
    let dw1 = gpu.alloc(d * hd)?;
    k::gemm_tc_raw(gpu, xt.ptr(), dz.ptr(), dw1.ptr(), d, hd, n)?;
    k::add_f32_raw(gpu, grads.w1.ptr(), dw1.ptr(), grads.w1.ptr(), d * hd)?;
    let db1 = gpu.alloc(hd)?;
    k::colsum_rows_raw(gpu, dz.ptr(), db1.ptr(), n, hd)?;
    k::add_f32_raw(gpu, grads.b1.ptr(), db1.ptr(), grads.b1.ptr(), hd)?;

    let w1t = gpu.alloc(hd * d)?;
    k::transpose_raw(gpu, w.w1.ptr(), w1t.ptr(), d, hd)?; // [hd, d]
    let dh = Buffer::zeros(gpu, rows * d)?;
    k::gemm_tc_raw(gpu, dz.ptr(), w1t.ptr(), dh.ptr(), n, d, hd)?;

    Ok((loss, dh))
}
