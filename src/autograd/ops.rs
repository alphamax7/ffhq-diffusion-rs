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
