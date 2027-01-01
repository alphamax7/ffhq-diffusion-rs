//! Loss functions and their gradients.
//!
//! Contract:
//!
//! * `cross_entropy(logits, targets)` — `logits: [N, C]` (rank 2), `targets` a slice of
//!   `N` class indices in `0..C`. A wrong rank, `targets.len() != N`, an index out of
//!   range or `N == 0` / `C == 0` is [`Error::Shape`]. Output: a rank-0 tensor holding
//!   the **mean** negative log-likelihood `(1/N) Σ_i (logsumexp(logits_i) −
//!   logits_i[target_i])`, computed with the max-subtraction of
//!   [`crate::functional::softmax::logsumexp`] so large logits cannot overflow.
//! * `cross_entropy_grad(logits, targets)` — the gradient of that mean loss with
//!   respect to `logits`: `(softmax(logits_i) − onehot(target_i)) / N`, shape `[N, C]`.
//! * `mse_loss(a, b)` — same-shape operands (any rank), the mean of `(a − b)²` over all
//!   elements, as a rank-0 tensor. An empty tensor is [`Error::Shape`].
//! * `mse_loss_grad(a, b)` — `2(a − b)/numel`, shape `a.shape()`.
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major.
//! * **numerics** — one sequential f32 accumulation in index order; deterministic.
//!   A `NaN` logit propagates to the loss.
//! * **gradient checks** — `tests/functional.rs` compares `cross_entropy_grad` and
//!   `mse_loss_grad` against central finite differences of the losses.
//! * **limits** — no temporary larger than one row of `C` elements.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// The mean cross-entropy of `[N, C]` logits against `N` class indices (rank-0 out).
pub fn cross_entropy(logits: &Tensor<'_>, targets: &[usize]) -> Result<Tensor<'static>> {
    if logits.rank() != 2 {
        return Err(Error::Shape(format!(
            "cross_entropy: logits must be rank 2 [N, C], got {}",
            logits.shape()
        )));
    }
    let dims = logits.shape().as_slice();
    let (n, c) = (dims[0], dims[1]);
    if targets.len() != n {
        return Err(Error::Shape(format!(
            "cross_entropy: {} targets for a batch of {n}",
            targets.len()
        )));
    }
    if n == 0 || c == 0 {
        return Err(Error::Shape(format!(
            "cross_entropy: empty batch or empty class axis in {}",
            logits.shape()
        )));
    }
    for (i, &t) in targets.iter().enumerate() {
        if t >= c {
            return Err(Error::Shape(format!(
                "cross_entropy: target {t} at row {i} is out of range for {c} classes"
            )));
        }
    }
    let src = host_data(logits, "cross_entropy")?;
    let mut total = 0f32;
    for i in 0..n {
        let row = &src[i * c..i * c + c];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0f32;
        for &v in row {
            sum += (v - m).exp();
        }
        total += (m + sum.ln()) - row[targets[i]];
    }
    from_host(Shape::scalar(), vec![total / n as f32])
}

/// The gradient of [`cross_entropy`] with respect to `logits`, shape `[N, C]`.
pub fn cross_entropy_grad(logits: &Tensor<'_>, targets: &[usize]) -> Result<Tensor<'static>> {
    if logits.rank() != 2 {
        return Err(Error::Shape(format!(
            "cross_entropy_grad: logits must be rank 2 [N, C], got {}",
            logits.shape()
        )));
    }
    let dims = logits.shape().as_slice();
    let (n, c) = (dims[0], dims[1]);
    if targets.len() != n {
        return Err(Error::Shape(format!(
            "cross_entropy_grad: {} targets for a batch of {n}",
            targets.len()
        )));
    }
    if n == 0 || c == 0 {
        return Err(Error::Shape(format!(
            "cross_entropy_grad: empty batch or empty class axis in {}",
            logits.shape()
        )));
    }
    for (i, &t) in targets.iter().enumerate() {
        if t >= c {
            return Err(Error::Shape(format!(
                "cross_entropy_grad: target {t} at row {i} is out of range for {c} classes"
            )));
        }
    }
    let src = host_data(logits, "cross_entropy_grad")?;
    let inv_n = 1.0 / n as f32;
    let mut out = vec![0f32; n * c];
    for i in 0..n {
        let row = &src[i * c..i * c + c];
        let mut m = f32::NEG_INFINITY;
        for &v in row {
            if v > m {
                m = v;
            }
        }
        let mut sum = 0f32;
        for &v in row {
            sum += (v - m).exp();
        }
        for j in 0..c {
            let p = (row[j] - m).exp() / sum;
            let g = if j == targets[i] { p - 1.0 } else { p };
            out[i * c + j] = g * inv_n;
        }
    }
    from_host(logits.shape().clone(), out)
}

/// Mean squared error over all elements, as a rank-0 tensor.
pub fn mse_loss(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    if a.shape() != b.shape() {
        return Err(Error::Shape(format!(
            "mse_loss: shapes must match, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let x = host_data(a, "mse_loss")?;
    let y = host_data(b, "mse_loss")?;
    if x.is_empty() {
        return Err(Error::Shape("mse_loss: empty tensor".to_string()));
    }
    let mut total = 0f32;
    for i in 0..x.len() {
        let d = x[i] - y[i];
        total += d * d;
    }
    from_host(Shape::scalar(), vec![total / x.len() as f32])
}

/// The gradient of [`mse_loss`] with respect to `a`: `2(a − b)/numel`.
pub fn mse_loss_grad(a: &Tensor<'_>, b: &Tensor<'_>) -> Result<Tensor<'static>> {
    if a.shape() != b.shape() {
        return Err(Error::Shape(format!(
            "mse_loss_grad: shapes must match, got {} and {}",
            a.shape(),
            b.shape()
        )));
    }
    let x = host_data(a, "mse_loss_grad")?;
    let y = host_data(b, "mse_loss_grad")?;
    if x.is_empty() {
        return Err(Error::Shape("mse_loss_grad: empty tensor".to_string()));
    }
    let k = 2.0 / x.len() as f32;
    let out: Vec<f32> = x.iter().zip(y).map(|(&p, &q)| (p - q) * k).collect();
    from_host(a.shape().clone(), out)
}

/// Mean binary cross-entropy with logits over all elements, as a rank-0 tensor.
///
/// For one element the term is `m − x·t + ln(1 + exp(−|x|))` with `m = max(x, 0)` —
/// the numerically stable form, reproduced from `k2::model::bce_with_logits` so the two
/// agree bit for bit. `targets` is a constant (stop-gradient).
///
/// Contract: both operands have the same shape (any rank) and the same element count;
/// a shape mismatch or an empty tensor is [`Error::Shape`]; host tensors only.
pub fn bce_with_logits(logits: &Tensor<'_>, targets: &Tensor<'_>) -> Result<Tensor<'static>> {
    if logits.shape() != targets.shape() {
        return Err(Error::Shape(format!(
            "bce_with_logits: shapes must match, got {} and {}",
            logits.shape(),
            targets.shape()
        )));
    }
    let x = host_data(logits, "bce_with_logits")?;
    let t = host_data(targets, "bce_with_logits")?;
    if x.is_empty() {
        return Err(Error::Shape("bce_with_logits: empty tensor".to_string()));
    }
    let mut total = 0f32;
    for i in 0..x.len() {
        let m = if x[i] > 0.0 { x[i] } else { 0.0 };
        total += m - x[i] * t[i] + (1.0 + (-x[i].abs()).exp()).ln();
    }
    from_host(Shape::scalar(), vec![total / x.len() as f32])
}

/// The gradient of [`bce_with_logits`] with respect to `logits`: `(sigmoid(x) − t)/numel`.
pub fn bce_with_logits_grad(logits: &Tensor<'_>, targets: &Tensor<'_>) -> Result<Tensor<'static>> {
    if logits.shape() != targets.shape() {
        return Err(Error::Shape(format!(
            "bce_with_logits_grad: shapes must match, got {} and {}",
            logits.shape(),
            targets.shape()
        )));
    }
    let x = host_data(logits, "bce_with_logits_grad")?;
    let t = host_data(targets, "bce_with_logits_grad")?;
    if x.is_empty() {
        return Err(Error::Shape("bce_with_logits_grad: empty tensor".to_string()));
    }
    let inv_n = 1.0 / x.len() as f32;
    let out: Vec<f32> = x
        .iter()
        .zip(t)
        .map(|(&v, &y)| (1.0 / (1.0 + (-v).exp()) - y) * inv_n)
        .collect();
    from_host(logits.shape().clone(), out)
}

/// Shared shape validation for the two cosine-loss ops: two rank-2 tensors of the same
/// shape `[rows, d]`, neither axis empty.
fn cosine_shape(
    pred: &Tensor<'_>,
    target: &Tensor<'_>,
    op: &str,
) -> Result<(usize, usize)> {
    if pred.rank() != 2 || target.rank() != 2 {
        return Err(Error::Shape(format!(
            "{op}: both operands must be rank 2 [rows, d], got {} and {}",
            pred.shape(),
            target.shape()
        )));
    }
    if pred.shape() != target.shape() {
        return Err(Error::Shape(format!(
            "{op}: shapes must match, got {} and {}",
            pred.shape(),
            target.shape()
        )));
    }
    let dims = pred.shape().as_slice();
    let (rows, d) = (dims[0], dims[1]);
    if rows == 0 || d == 0 {
        return Err(Error::Shape(format!(
            "{op}: empty tensor {}",
            pred.shape()
        )));
    }
    Ok((rows, d))
}

/// Mean cosine distance `1 − cos(pred, target)` over the rows of two `[rows, d]`
/// tensors, as a rank-0 tensor.
///
/// Mirrors the legacy `crate::jepa::loss::cosine_loss` bit for bit: the per-row dot
/// product and the two squared norms are accumulated in `f64`, the denominator is
/// `(|pred| · |target|).max(1e-12)`, and the mean is `(1/rows) Σ (1 − dot/denom)`.
/// The target is a constant (stop-gradient); [`cosine_loss_grad`] is the gradient with
/// respect to `pred`.
///
/// Contract: both operands rank 2 with the same shape `[rows, d]`; a wrong rank, a
/// shape mismatch or an empty tensor is [`Error::Shape`]; host tensors only (a device
/// tensor is [`Error::Unsupported`], no implicit download).
pub fn cosine_loss(pred: &Tensor<'_>, target: &Tensor<'_>) -> Result<Tensor<'static>> {
    let (rows, d) = cosine_shape(pred, target, "cosine_loss")?;
    let p = host_data(pred, "cosine_loss")?;
    let t = host_data(target, "cosine_loss")?;
    let mut acc = 0f64;
    for r in 0..rows {
        let (pr, tr) = (&p[r * d..(r + 1) * d], &t[r * d..(r + 1) * d]);
        let (mut dot, mut np, mut nt) = (0f64, 0f64, 0f64);
        for j in 0..d {
            let (a, b) = (pr[j] as f64, tr[j] as f64);
            dot += a * b;
            np += a * a;
            nt += b * b;
        }
        let denom = (np.sqrt() * nt.sqrt()).max(1e-12);
        acc += 1.0 - dot / denom;
    }
    from_host(Shape::scalar(), vec![(acc / rows.max(1) as f64) as f32])
}

/// The gradient of [`cosine_loss`] with respect to `pred`, shape `[rows, d]`.
///
/// For one row: `d(1 − cos)/dp = c · p / |p|² − t / (|p| · |t|)` with `c = cos(p, t)`,
/// divided by `rows`. Accumulated in `f64` and cast to `f32`, exactly as
/// `crate::jepa::loss::cosine_loss_grad`. The target is treated as a constant.
pub fn cosine_loss_grad(pred: &Tensor<'_>, target: &Tensor<'_>) -> Result<Tensor<'static>> {
    let (rows, d) = cosine_shape(pred, target, "cosine_loss_grad")?;
    let p = host_data(pred, "cosine_loss_grad")?;
    let t = host_data(target, "cosine_loss_grad")?;
    let inv_rows = 1.0 / rows.max(1) as f64;
    let mut g = vec![0f32; rows * d];
    for r in 0..rows {
        let (pr, tr) = (&p[r * d..(r + 1) * d], &t[r * d..(r + 1) * d]);
        let (mut dot, mut np, mut nt) = (0f64, 0f64, 0f64);
        for j in 0..d {
            let (a, b) = (pr[j] as f64, tr[j] as f64);
            dot += a * b;
            np += a * a;
            nt += b * b;
        }
        let np = np.sqrt().max(1e-12);
        let nt = nt.sqrt().max(1e-12);
        let c = dot / (np * nt);
        for j in 0..d {
            let v = c * (pr[j] as f64) / (np * np) - (tr[j] as f64) / (np * nt);
            g[r * d + j] = (v * inv_rows) as f32;
        }
    }
    from_host(pred.shape().clone(), g)
}
