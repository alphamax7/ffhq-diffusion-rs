//! Pure host implementations of the differentiable operations of F03.
//!
//! Every function here is `&[f32] -> Vec<f32>` (or `-> f32`): no graph, no `Tensor`,
//! no driver call, no allocation of device memory. The autograd layer calls them from
//! `graph.rs` (forward) and `engine.rs` (vector-Jacobian products), so the
//! *differentiable* part of an operation is separated from any *backend* launch: when
//! F05 lands `functional`, the forward half moves there and this file keeps only the
//! VJP formulas; when F11 lands the backend split, the device kernel launchers move
//! behind the backend interface. Nothing in this file launches a kernel.
//!
//! Determinism: every loop is a plain sequential loop over the contiguous row-major
//! buffer, in index order, with f32 arithmetic. There is no accumulation order that
//! depends on thread scheduling, no `HashMap` iteration and no random state, so two
//! runs on the same input produce bit-identical output.
//!
//! Numerical notes:
//! * `sigmoid` is evaluated in the branch that cannot overflow: `1/(1+e^-x)` for
//!   `x >= 0`, `e^x/(1+e^x)` for `x < 0`. `silu(x) = x * sigmoid(x)` is therefore
//!   finite for every finite `x` (`silu(-1e30) = -0.0`, `silu(1e30) = 1e30`).
//! * `relu'(0) = 0` (the subgradient at the kink is fixed at 0, deterministically).

/// `a + b`, elementwise. Callers have already checked the lengths match.
pub fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `a * b`, elementwise.
pub fn mul(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

/// `g * b` — the VJP of `mul` with respect to its first operand (`g * a` for the
/// second).
pub fn mul_vjp(g: &[f32], other: &[f32]) -> Vec<f32> {
    g.iter().zip(other).map(|(x, y)| x * y).collect()
}

/// `max(x, 0)`.
pub fn relu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect()
}

/// VJP of `relu`: `g * 1[x > 0]` (`relu'(0)` is fixed at 0).
pub fn relu_vjp(g: &[f32], x: &[f32]) -> Vec<f32> {
    g.iter()
        .zip(x)
        .map(|(&gi, &xi)| if xi > 0.0 { gi } else { 0.0 })
        .collect()
}

/// The logistic function, overflow-safe for any finite input.
pub fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// `x * sigmoid(x)`.
pub fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|&v| v * sigmoid(v)).collect()
}

/// VJP of `silu`: `g * sigmoid(x) * (1 + x * (1 - sigmoid(x)))`.
pub fn silu_vjp(g: &[f32], x: &[f32]) -> Vec<f32> {
    g.iter()
        .zip(x)
        .map(|(&gi, &xi)| {
            let s = sigmoid(xi);
            gi * s * (1.0 + xi * (1.0 - s))
        })
        .collect()
}

/// `a @ b` with `a: [m, k]`, `b: [k, n]`, output `[m, n]` (row-major).
///
/// An empty inner dimension (`k == 0`) is the zero matrix, and `m == 0` or `n == 0`
/// gives an empty output.
pub fn matmul(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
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

/// VJP of `matmul` with respect to `a`: `g @ bᵀ`, `g: [m, n]`, `b: [k, n]` -> `[m, k]`.
pub fn matmul_vjp_a(g: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * k];
    for i in 0..m {
        let grow = &g[i * n..i * n + n];
        let orow = &mut out[i * k..i * k + k];
        for kk in 0..k {
            let brow = &b[kk * n..kk * n + n];
            let mut acc = 0f32;
            for j in 0..n {
                acc += grow[j] * brow[j];
            }
            orow[kk] = acc;
        }
    }
    out
}

/// VJP of `matmul` with respect to `b`: `aᵀ @ g`, `a: [m, k]`, `g: [m, n]` -> `[k, n]`.
pub fn matmul_vjp_b(a: &[f32], g: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; k * n];
    for i in 0..m {
        let arow = &a[i * k..i * k + k];
        let grow = &g[i * n..i * n + n];
        for kk in 0..k {
            let av = arow[kk];
            let orow = &mut out[kk * n..kk * n + n];
            for j in 0..n {
                orow[j] += av * grow[j];
            }
        }
    }
    out
}

/// Sum of every element, in index order. The sum of an empty slice is `0.0`.
pub fn sum_all(x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for &v in x {
        acc += v;
    }
    acc
}

/// Arithmetic mean. The caller guarantees `x` is not empty.
pub fn mean_all(x: &[f32]) -> f32 {
    sum_all(x) / x.len() as f32
}

/// `n` copies of `v` — the VJP of a full reduction (sum or mean).
pub fn fill(v: f32, n: usize) -> Vec<f32> {
    vec![v; n]
}

// =====================================================================================
// F06 — the additional differentiable operations the layer set needs.
// =====================================================================================
//
// F03 defined eight ops. F06 builds `Linear`, `Embedding`, `RmsNorm`, `LayerNorm`,
// `SiLU`, `SwiGLU`, a residual block, multi-head causal self-attention, `RoPE` and a
// sequential container on the tape, and those layers need ten more primitives. They
// follow the same rule as the F03 set: the forward half and the VJP live here, pure
// `&[f32] -> Vec<f32>`, no graph, no driver call, no allocation of device memory.
//
// Every function is a sequential row-major loop in index order, in f32: deterministic
// and free of hidden state.

/// Multiply every element by a constant scalar.
pub fn scale(x: &[f32], s: f32) -> Vec<f32> {
    x.iter().map(|&v| v * s).collect()
}

/// Transpose of a rank-2 `[m, n]` buffer to `[n, m]`.
pub fn transpose2(x: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            out[j * m + i] = x[i * n + j];
        }
    }
    out
}

/// General permutation of a contiguous buffer.
///
/// `dims[k]` is the **input** axis that becomes output axis `k`, so the output shape is
/// `out_shape[k] = in_shape[dims[k]]`. `dims` must be a permutation of `0..in_shape.len()`.
pub fn permute(x: &[f32], in_shape: &[usize], dims: &[usize]) -> Vec<f32> {
    let rank = in_shape.len();
    let out_shape: Vec<usize> = dims.iter().map(|&d| in_shape[d]).collect();
    let total: usize = out_shape.iter().product();
    let mut out = vec![0f32; total];
    if rank == 0 {
        // a scalar has no axes to permute: the permutation is the identity
        out[0] = x[0];
        return out;
    }
    if total == 0 {
        return out;
    }
    let mut in_stride = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        in_stride[i] = in_stride[i + 1] * in_shape[i + 1];
    }
    let mut out_stride = vec![1usize; rank];
    for i in (0..rank - 1).rev() {
        out_stride[i] = out_stride[i + 1] * out_shape[i + 1];
    }
    for (oi, slot) in out.iter_mut().enumerate() {
        let mut rem = oi;
        let mut src = 0usize;
        for k in 0..rank {
            let coord = rem / out_stride[k];
            rem %= out_stride[k];
            src += coord * in_stride[dims[k]];
        }
        *slot = x[src];
    }
    out
}

/// The inverse of a permutation: `inv[dims[k]] = k`.
pub fn inverse_perm(dims: &[usize]) -> Vec<usize> {
    let mut inv = vec![0usize; dims.len()];
    for (k, &d) in dims.iter().enumerate() {
        inv[d] = k;
    }
    inv
}

/// Batched matrix product: `a: [batch, m, k]`, `b: [batch, k, n]` → `[batch, m, n]`.
pub fn bmm(a: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; batch * m * n];
    for bi in 0..batch {
        let ab = &a[bi * m * k..(bi + 1) * m * k];
        let bb = &b[bi * k * n..(bi + 1) * k * n];
        let ob = matmul(ab, bb, m, k, n);
        out[bi * m * n..(bi + 1) * m * n].copy_from_slice(&ob);
    }
    out
}

/// VJP of [`bmm`] with respect to `a`: `g @ bᵀ` in every batch element.
pub fn bmm_vjp_a(g: &[f32], b: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; batch * m * k];
    for bi in 0..batch {
        let gb = &g[bi * m * n..(bi + 1) * m * n];
        let bb = &b[bi * k * n..(bi + 1) * k * n];
        let da = matmul_vjp_a(gb, bb, m, k, n);
        out[bi * m * k..(bi + 1) * m * k].copy_from_slice(&da);
    }
    out
}

/// VJP of [`bmm`] with respect to `b`: `aᵀ @ g` in every batch element.
pub fn bmm_vjp_b(a: &[f32], g: &[f32], batch: usize, m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![0f32; batch * k * n];
    for bi in 0..batch {
        let ab = &a[bi * m * k..(bi + 1) * m * k];
        let gb = &g[bi * m * n..(bi + 1) * m * n];
        let db = matmul_vjp_b(ab, gb, m, k, n);
        out[bi * k * n..(bi + 1) * k * n].copy_from_slice(&db);
    }
    out
}

/// Softmax over the last axis of a `[rows, cols]` view: shift by the row maximum, exp,
/// divide by the row sum.
///
/// A row whose entries are all `-inf` has no defined softmax; the shift then produces a
/// `NaN`, which is the same result the legacy row kernel produces. The causal attention
/// layer never creates such a row (every query attends to itself).
pub fn softmax_rows(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0f32;
        for j in 0..cols {
            let e = (row[j] - m).exp();
            out[r * cols + j] = e;
            sum += e;
        }
        for j in 0..cols {
            out[r * cols + j] /= sum;
        }
    }
    out
}

/// VJP of the row softmax given its own output `y`:
/// `dx[i, j] = y[i, j] · (g[i, j] − Σ_k g[i, k]·y[i, k])`.
pub fn softmax_rows_vjp(g: &[f32], y: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        let mut dot = 0f32;
        for j in 0..cols {
            dot += g[r * cols + j] * y[r * cols + j];
        }
        for j in 0..cols {
            out[r * cols + j] = y[r * cols + j] * (g[r * cols + j] - dot);
        }
    }
    out
}

/// Additive mask: `y[i] = x[i] + mask[i % mask.len()]`. A mask entry is `0` (keep) or
/// `-inf` (block).
///
/// The modulo makes the mask broadcast over leading axes: a `[T, T]` mask applies to a
/// `[H, T, T]` score block because the last two axes are the ones the mask describes.
pub fn mask_add(x: &[f32], mask: &[f32]) -> Vec<f32> {
    let n = mask.len();
    x.iter()
        .enumerate()
        .map(|(i, a)| a + mask[i % n])
        .collect()
}

/// VJP of the additive mask: `g` where the mask entry is finite, `0` where it is not.
///
/// A blocked position receives no gradient because its output does not depend on its
/// input (it is `-inf` for every finite input).
pub fn mask_add_vjp(g: &[f32], mask: &[f32]) -> Vec<f32> {
    let n = mask.len();
    g.iter()
        .enumerate()
        .map(|(i, &gi)| if mask[i % n].is_finite() { gi } else { 0.0 })
        .collect()
}

/// Broadcast a bias over rows: `y[i, j] = x[i, j] + b[j]` for `x: [rows, cols]`.
pub fn add_bias(x: &[f32], b: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = x[i * cols + j] + b[j];
        }
    }
    out
}

/// VJP of [`add_bias`] with respect to the bias: the column sums of `g`.
pub fn add_bias_vjp_b(g: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut db = vec![0f32; cols];
    for i in 0..rows {
        for j in 0..cols {
            db[j] += g[i * cols + j];
        }
    }
    db
}

/// Row gather: `y[i, :] = w[indices[i], :]` for `w: [vocab, dim]`.
///
/// `indices` are validated by the caller (`< vocab`).
pub fn gather_rows(w: &[f32], indices: &[usize], dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; indices.len() * dim];
    for (i, &row) in indices.iter().enumerate() {
        out[i * dim..(i + 1) * dim].copy_from_slice(&w[row * dim..(row + 1) * dim]);
    }
    out
}

/// VJP of the row gather with respect to `w`: scatter-add the rows of `g`.
pub fn gather_rows_vjp(g: &[f32], indices: &[usize], vocab: usize, dim: usize) -> Vec<f32> {
    let mut dw = vec![0f32; vocab * dim];
    for (i, &row) in indices.iter().enumerate() {
        for j in 0..dim {
            dw[row * dim + j] += g[i * dim + j];
        }
    }
    dw
}

/// The inverse RMS of one row: `1 / sqrt(mean(x²) + eps)`.
pub fn inv_rms(row: &[f32], eps: f32) -> f32 {
    let mut ss = 0f32;
    for &v in row {
        ss += v * v;
    }
    1.0 / (ss / row.len() as f32 + eps).sqrt()
}

/// RMSNorm over rows: `y[r, j] = x[r, j] · rsqrt(mean_j(x²) + eps) · w[j]`.
pub fn rms_norm(x: &[f32], w: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let inv = inv_rms(row, eps);
        for j in 0..d {
            out[r * d + j] = row[j] * inv * w[j];
        }
    }
    out
}

/// VJP of [`rms_norm`] with respect to `x`:
/// `dx[k] = g[k]·w[k]·r − (r³/d)·x[k]·Σ_i g[i]·w[i]·x[i]`.
pub fn rms_norm_vjp_x(
    g: &[f32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let inv = inv_rms(row, eps);
        let mut dot = 0f32;
        for i in 0..d {
            dot += g[r * d + i] * w[i] * row[i];
        }
        let k = inv * inv * inv / d as f32;
        for i in 0..d {
            out[r * d + i] = g[r * d + i] * w[i] * inv - k * row[i] * dot;
        }
    }
    out
}

/// VJP of [`rms_norm`] with respect to `w`: `dw[j] = Σ_r g[r, j]·x[r, j]·r_r`.
pub fn rms_norm_vjp_w(g: &[f32], x: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut dw = vec![0f32; d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let inv = inv_rms(row, eps);
        for j in 0..d {
            dw[j] += g[r * d + j] * row[j] * inv;
        }
    }
    dw
}

/// LayerNorm over rows: `x̂ = (x − μ)·rsqrt(σ² + eps)`, then `y = x̂·w + b`.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mut mu = 0f32;
        for &v in row {
            mu += v;
        }
        mu /= d as f32;
        let mut var = 0f32;
        for &v in row {
            let dv = v - mu;
            var += dv * dv;
        }
        var /= d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..d {
            let xh = (row[j] - mu) * inv;
            out[r * d + j] = xh * w[j] + b[j];
        }
    }
    out
}

/// VJP of [`layer_norm`] with respect to `x`:
/// `dx[k] = (r/d)·(d·g'[k] − Σ_i g'[i] − x̂[k]·Σ_i g'[i]·x̂[i])` with `g' = g·w`.
pub fn layer_norm_vjp_x(
    g: &[f32],
    x: &[f32],
    w: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> Vec<f32> {
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mut mu = 0f32;
        for &v in row {
            mu += v;
        }
        mu /= d as f32;
        let mut var = 0f32;
        for &v in row {
            let dv = v - mu;
            var += dv * dv;
        }
        var /= d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let mut sum_g = 0f32;
        let mut sum_gx = 0f32;
        for i in 0..d {
            let gp = g[r * d + i] * w[i];
            let xh = (row[i] - mu) * inv;
            sum_g += gp;
            sum_gx += gp * xh;
        }
        for k in 0..d {
            let gp = g[r * d + k] * w[k];
            let xh = (row[k] - mu) * inv;
            out[r * d + k] = (inv / d as f32) * (d as f32 * gp - sum_g - xh * sum_gx);
        }
    }
    out
}

/// VJP of [`layer_norm`] with respect to `w`: `dw[j] = Σ_r g[r, j]·x̂[r, j]`.
pub fn layer_norm_vjp_w(g: &[f32], x: &[f32], rows: usize, d: usize, eps: f32) -> Vec<f32> {
    let mut dw = vec![0f32; d];
    for r in 0..rows {
        let row = &x[r * d..(r + 1) * d];
        let mut mu = 0f32;
        for &v in row {
            mu += v;
        }
        mu /= d as f32;
        let mut var = 0f32;
        for &v in row {
            let dv = v - mu;
            var += dv * dv;
        }
        var /= d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..d {
            dw[j] += g[r * d + j] * (row[j] - mu) * inv;
        }
    }
    dw
}

/// VJP of [`layer_norm`] with respect to `b`: `db[j] = Σ_r g[r, j]`.
pub fn layer_norm_vjp_b(g: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let mut db = vec![0f32; d];
    for r in 0..rows {
        for j in 0..d {
            db[j] += g[r * d + j];
        }
    }
    db
}

/// Rotary position embedding in the **split-half** layout the legacy kernel uses.
///
/// For row `r` and pair index `i < d/2`, with `c = cos[r·(d/2) + i]`,
/// `s = sin[r·(d/2) + i]`:
/// `y[r, i] = x[r, i]·c − x[r, i+d/2]·s`, `y[r, i+d/2] = x[r, i]·s + x[r, i+d/2]·c`.
pub fn rope(x: &[f32], cos: &[f32], sin: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        for i in 0..half {
            let a = x[r * d + i];
            let b = x[r * d + i + half];
            let c = cos[r * half + i];
            let s = sin[r * half + i];
            out[r * d + i] = a * c - b * s;
            out[r * d + i + half] = a * s + b * c;
        }
    }
    out
}

/// VJP of [`rope`]: the transpose of the rotation,
/// `dx[r, i] = g[r, i]·c + g[r, i+d/2]·s`, `dx[r, i+d/2] = −g[r, i]·s + g[r, i+d/2]·c`.
pub fn rope_vjp(g: &[f32], cos: &[f32], sin: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let half = d / 2;
    let mut out = vec![0f32; rows * d];
    for r in 0..rows {
        for i in 0..half {
            let ga = g[r * d + i];
            let gb = g[r * d + i + half];
            let c = cos[r * half + i];
            let s = sin[r * half + i];
            out[r * d + i] = ga * c + gb * s;
            out[r * d + i + half] = -ga * s + gb * c;
        }
    }
    out
}
