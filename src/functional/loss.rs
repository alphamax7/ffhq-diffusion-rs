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
