//! Elementwise operations: same-shape binary ops and unary maps.
//!
//! Contract (identical for every function in this file):
//!
//! * **rank** — any, including rank 0 (a scalar tensor) and zero-size tensors.
//! * **shape** — binary ops require `a.shape() == b.shape()` **exactly**; there is no
//!   implicit broadcasting in F05 (use [`crate::functional::shape::broadcast_to`] first).
//!   A mismatch is [`Error::Shape`]. Unary ops preserve the shape.
//! * **dtype** — `f32` only (the only dtype this build has).
//! * **device** — host tensors only in F05; a device tensor is
//!   [`Error::Unsupported`] and is never downloaded.
//! * **layout** — contiguous row-major in, contiguous row-major out (a fresh tensor).
//! * **numerics** — IEEE-754 f32 with the ordinary operator for the op. `div` by zero
//!   yields `±inf`/`NaN` (no check, no trap); `ln`/`sqrt` of a negative value yields
//!   `NaN`. The result is deterministic: one sequential pass in index order.
//! * **gradient** — elementwise: `d/da add = 1`, `sub = ±1`, `mul = other`,
//!   `div = 1/b` and `-a/b²`, `maximum`/`minimum` route the gradient to the winner
//!   (ties go to the first operand), `neg = -1`, `exp` = `exp(x)`, `ln = 1/x`,
//!   `sqrt = 1/(2√x)`, `abs = sign(x)` (0 at 0), `relu = 1[x > 0]` (0 at the kink),
//!   `sigmoid = σ(1-σ)`, `tanh = 1 - tanh²`, `silu = σ(1 + x(1-σ))`. The VJP formulas
//!   for `add`/`mul`/`relu`/`silu` live in `crate::autograd::ops` (F03).
//! * **limits** — the output is one `Vec<f32>` of `numel` elements; the element count
//!   is the input's, checked by [`crate::core::shape::Shape::numel`] when the tensor
//!   was built, so no allocation here is unbounded by the input size.

use crate::core::error::{Error, Result};
use crate::tensor::Tensor;

use super::{both_device, device_alloc, device_data, from_host, host_data};

/// Apply `f` to every element of `x` (unary map).
fn map_unary(x: &Tensor<'_>, op: &str, f: impl Fn(f32) -> f32) -> Result<Tensor<'static>> {
    let src = host_data(x, op)?;
    let out: Vec<f32> = src.iter().map(|&v| f(v)).collect();
    from_host(x.shape().clone(), out)
}

/// Apply `f` to the matching elements of `a` and `b` (same-shape binary map).
fn map_binary(
    a: &Tensor<'_>,
    b: &Tensor<'_>,
    op: &str,
    f: impl Fn(f32, f32) -> f32,
) -> Result<Tensor<'static>> {
    if a.shape() != b.shape() {
        return Err(Error::Shape(format!(
            "{op}: shapes must match exactly (no implicit broadcasting); got {} and {} — \
             call functional::shape::broadcast_to first",
            a.shape(),
            b.shape()
        )));
    }
    let x = host_data(a, op)?;
    let y = host_data(b, op)?;
    let out: Vec<f32> = x.iter().zip(y).map(|(&p, &q)| f(p, q)).collect();
    from_host(a.shape().clone(), out)
}

/// `a + b`, elementwise.
///
/// Device tensors (both on the same CUDA device) take the `add_f32` kernel; host
/// tensors take the reference loop. Mixed host/device operands are `Error::Device`.
pub fn add(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    if let Some((da, db)) = both_device(a, b, "add")? {
        if a.shape() != b.shape() {
            return Err(Error::Shape(format!(
                "add: shapes must match exactly (no implicit broadcasting); got {} and {} — \
                 call functional::shape::broadcast_to first",
                a.shape(),
                b.shape()
            )));
        }
        let shape = a.shape().clone();
        let mut out = device_alloc(da.device(), &shape)?;
        crate::device_ops::add(da, db, &mut out)?;
        return Tensor::from_device_buf(shape, out);
    }
    map_binary(a, b, "add", |x, y| x + y)
}

/// `a - b`, elementwise.
pub fn sub(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_binary(a, b, "sub", |x, y| x - y)
}

/// `a * b`, elementwise.
pub fn mul(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_binary(a, b, "mul", |x, y| x * y)
}

/// `a / b`, elementwise (IEEE f32 division; `x/0` is `±inf` or `NaN`).
pub fn div(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_binary(a, b, "div", |x, y| x / y)
}

/// `max(a, b)` elementwise. `NaN` in either operand propagates.
pub fn maximum(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_binary(a, b, "maximum", |x, y| {
        if x.is_nan() || y.is_nan() {
            f32::NAN
        } else if x >= y {
            x
        } else {
            y
        }
    })
}

/// `min(a, b)` elementwise. `NaN` in either operand propagates.
pub fn minimum(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_binary(a, b, "minimum", |x, y| {
        if x.is_nan() || y.is_nan() {
            f32::NAN
        } else if x <= y {
            x
        } else {
            y
        }
    })
}

/// `-x`.
pub fn neg(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "neg", |v| -v)
}

/// `e^x` (f32 `exp`; overflow gives `inf`).
pub fn exp(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "exp", |v| v.exp())
}

/// Natural logarithm (`ln(x)`; `x <= 0` gives `-inf` / `NaN`, never a trap).
pub fn ln(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "ln", |v| v.ln())
}

/// `√x` (negative input gives `NaN`).
pub fn sqrt(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "sqrt", |v| v.sqrt())
}

/// `|x|`.
pub fn abs(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "abs", |v| v.abs())
}

/// `max(x, 0)` — the kink at 0 has subgradient 0, matching `autograd::ops::relu`.
pub fn relu(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "relu", |v| if v > 0.0 { v } else { 0.0 })
}

/// The logistic function, evaluated in the branch that cannot overflow.
pub fn sigmoid(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "sigmoid", |v| {
        if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        }
    })
}

/// Hyperbolic tangent.
pub fn tanh(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    map_unary(x, "tanh", |v| v.tanh())
}

/// `x * sigmoid(x)`, finite for every finite `x`. Device tensors use `silu_fwd`.
pub fn silu(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    if let Some(dx) = device_data(x) {
        let shape = x.shape().clone();
        let mut out = device_alloc(dx.device(), &shape)?;
        crate::device_ops::silu(dx, &mut out)?;
        return Tensor::from_device_buf(shape, out);
    }
    map_unary(x, "silu", |v| {
        let s = if v >= 0.0 {
            1.0 / (1.0 + (-v).exp())
        } else {
            let e = v.exp();
            e / (1.0 + e)
        };
        v * s
    })
}

/// `x + s` for a scalar `s`.
pub fn add_scalar(x: &Tensor<'_>, s: f32) -> Result<Tensor<'static>> {
    map_unary(x, "add_scalar", |v| v + s)
}

/// `x * s` for a scalar `s`. Device tensors use `scale_f32`.
pub fn mul_scalar(x: &Tensor<'_>, s: f32) -> Result<Tensor<'static>> {
    if let Some(dx) = device_data(x) {
        let shape = x.shape().clone();
        let mut out = device_alloc(dx.device(), &shape)?;
        crate::device_ops::mul_scalar(dx, &mut out, s)?;
        return Tensor::from_device_buf(shape, out);
    }
    map_unary(x, "mul_scalar", |v| v * s)
}
