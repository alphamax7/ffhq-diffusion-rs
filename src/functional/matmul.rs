//! Matrix multiplication with explicit shape checks.
//!
//! Contract:
//!
//! * `matmul(a, b)` — `a: [m, k]`, `b: [k, n]` (both rank 2) → `[m, n]`. A rank other
//!   than 2, or `a.shape[1] != b.shape[0]`, is [`Error::Shape`].
//! * `bmm(a, b)` — `a: [batch, m, k]`, `b: [batch, k, n]` (both rank 3, same batch) →
//!   `[batch, m, n]`.
//! * **dtype / device / layout** — f32, host tensors only (a device tensor is
//!   [`Error::Unsupported`]), contiguous row-major out.
//! * **numerics** — `C[i][j] = Σ_k A[i][k]·B[k][j]` accumulated in f32 in increasing
//!   `k`, j-inner loop (exactly the loop order of `autograd::ops::matmul`, so the two
//!   are bit-identical; `tests/functional.rs` checks that). An empty inner dimension
//!   (`k == 0`) is the zero matrix; `m == 0` or `n == 0` gives an empty output.
//! * **gradient** — `dA = dC·Bᵀ` (`[m, k]`), `dB = Aᵀ·dC` (`[k, n]`); the VJP
//!   formulas are `autograd::ops::matmul_vjp_a` / `matmul_vjp_b`.
//! * **limits** — no blocking, no temporary of the output size beyond the result; the
//!   work is `m·n·k` multiply-adds (O(mnk), no attempt at a faster algorithm).

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{both_device, device_alloc, from_host, host_data};

/// `a @ b` for rank-2 operands: `[m, k] @ [k, n] -> [m, n]`.
pub fn matmul(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    if a.rank() != 2 || b.rank() != 2 {
        return Err(Error::Shape(format!(
            "matmul: both operands must be rank 2, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let ad = a.shape().as_slice();
    let bd = b.shape().as_slice();
    let (m, k) = (ad[0], ad[1]);
    let (k2, n) = (bd[0], bd[1]);
    if k != k2 {
        return Err(Error::Shape(format!(
            "matmul: inner dimensions disagree, {} @ {}",
            a.shape(),
            b.shape()
        )));
    }
    if let Some((da, db)) = both_device(a, b, "matmul")? {
        let shape = Shape::new(vec![m, n]);
        if k == 0 {
            // an empty inner dimension is the zero matrix (the kernel would do nothing)
            let out = da.device().alloc_zeros(m * n)?;
            return Tensor::from_device_buf(shape, out);
        }
        let mut out = device_alloc(da.device(), &shape)?;
        crate::device_ops::matmul2d(da, db, &mut out, m, n, k)?;
        return Tensor::from_device_buf(shape, out);
    }
    let x = host_data(a, "matmul")?;
    let y = host_data(b, "matmul")?;
    let out = gemm(x, y, m, k, n);
    from_host(Shape::new(vec![m, n]), out)
}

/// Batched `a @ b` for rank-3 operands: `[b, m, k] @ [b, k, n] -> [b, m, n]`.
pub fn bmm(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    if a.rank() != 3 || b.rank() != 3 {
        return Err(Error::Shape(format!(
            "bmm: both operands must be rank 3, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let ad = a.shape().as_slice();
    let bd = b.shape().as_slice();
    let (batch, m, k) = (ad[0], ad[1], ad[2]);
    let (batch2, k2, n) = (bd[0], bd[1], bd[2]);
    if batch != batch2 || k != k2 {
        return Err(Error::Shape(format!(
            "bmm: batch or inner dimension mismatch, {} @ {}",
            a.shape(),
            b.shape()
        )));
    }
    let x = host_data(a, "bmm")?;
    let y = host_data(b, "bmm")?;
    let mut out = Vec::with_capacity(batch.saturating_mul(m).saturating_mul(n));
    for bi in 0..batch {
        let xs = &x[bi * m * k..bi * m * k + m * k];
        let ys = &y[bi * k * n..bi * k * n + k * n];
        out.extend_from_slice(&gemm(xs, ys, m, k, n));
    }
    from_host(Shape::new(vec![batch, m, n]), out)
}

/// Row-major `[m, k] @ [k, n] -> [m, n]`, f32, accumulated in increasing `k`.
fn gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        let arow = &a[i * k..i * k + k];
        let orow = &mut out[i * n..i * n + n];
        for kk in 0..k {
            let av = arow[kk];
            let brow = &b[kk * n..kk * n + n];
            for j in 0..n {
                orow[j] += av * brow[j];
            }
        }
    }
    out
}
