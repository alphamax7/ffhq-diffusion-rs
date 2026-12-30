//! JEPA (Joint Embedding Predictive Architecture) side loss for the tiny LLM.
//!
//! Experimental. The idea is a second loss next to next-byte cross-entropy: from the
//! hidden state at position `t` a small predictor MLP guesses the hidden state at
//! `t + horizon`, and the mismatch is measured in embedding space (cosine distance) with
//! the target **stop-gradient** — the classic JEPA shape.
//!
//! ```text
//!     loss = CE(next byte) + lambda * mean_t (1 - cos(P(h_t), sg(h_{t+horizon})))
//! ```
//!
//! Everything here is plain host (CPU) maths on `[rows, d]` row-major slices, so it is
//! testable without a GPU and can be wired into either the host or the device LLM path.
//! The gradient with respect to `h` is what goes back into the model: in
//! `llm_model::backward` that means adding `lambda * dh` to `d_hf` (the gradient of the
//! post-final-RMSNorm hidden state, which is what the lm head consumes).
//!
//! Layout:
//! - [`predictor`]: the two-layer MLP `h_t -> h_{t+horizon}`, with forward, backward and
//!   a flat parameter view (so it can share the AdamW step and the checkpoint)
//! - [`device`]: the same predictor on the GPU ([`jepa_term_dev`], [`JepaDev`],
//!   [`JepaDevGrads`]) — this is what `llmtrain` uses, so `h` never leaves the device
//! - [`loss`]: the cosine loss, its gradient, and the two diagnostics that decide whether
//!   the term is doing anything at all
//!
//! Read before training with it:
//! - `baseline_cosine` is the mean cosine between `h_t` and `h_{t+horizon}` with no
//!   predictor. A causal LM's hidden states are already close at nearby positions; if the
//!   baseline is ~0.95 the head has almost nothing to learn.
//! - `collapse_stats` is the per-dimension standard deviation of `h` across the batch.
//!   If it falls toward zero the encoder has collapsed to a constant and the JEPA loss is
//!   excellent for the wrong reason.
//! - the last `horizon` positions have no target and are excluded from the loss.
//!
//! Prior work this follows: LLM-JEPA (arXiv 2509.14252) adds a JEPA term with paired views
//! and a cosine metric; LR-JEPA (arXiv 2612.35332) predicts the embedding of the next
//! sentence and prevents collapse with a variance regulariser (SIGReg).

pub mod device;
pub mod loss;
pub mod predictor;

pub use device::{jepa_term_dev, jepa_term_dev_ptr, JepaDev, JepaDevGrads};
pub use loss::{baseline_cosine, collapse_stats, cosine_loss, cosine_loss_grad};
pub use predictor::JepaPredictor;

/// JEPA side-loss settings.
#[derive(Clone, Copy, Debug)]
pub struct JepaConfig {
    /// Predict the hidden state `horizon` positions ahead (1..rows-1).
    pub horizon: usize,
    /// Weight of the JEPA term against the cross-entropy loss.
    pub lambda: f32,
    /// Width of the predictor's hidden layer.
    pub hidden: usize,
}

impl Default for JepaConfig {
    fn default() -> Self {
        JepaConfig {
            horizon: 8,
            lambda: 0.1,
            hidden: 256,
        }
    }
}

impl JepaConfig {
    /// `horizon` must leave at least one target position.
    pub fn check(&self, rows: usize) -> Result<(), String> {
        if self.horizon == 0 || self.horizon >= rows {
            return Err(format!(
                "jepa: horizon {} must be in 1..{}",
                self.horizon, rows
            ));
        }
        if self.hidden == 0 {
            return Err("jepa: hidden must be > 0".to_string());
        }
        Ok(())
    }
}

/// One JEPA term: the loss, the gradient wrt the hidden states, and the predictor's
/// parameter gradients.
pub struct JepaLoss {
    /// Mean over the `rows - horizon` positions of `1 - cos(pred, target)`.
    pub loss: f32,
    /// Gradient wrt the hidden states, `[rows, d]`; non-zero on the `h_t` rows only.
    /// The caller adds `lambda * dh` to the model's `d_hf`.
    pub dh: Vec<f32>,
    /// Gradient wrt the predictor's flat parameters (`JepaPredictor::to_flat` order).
    pub dparams: Vec<f32>,
}

/// One JEPA step: the loss and the gradients.
///
/// `h` is `[rows, d]` row-major. The target side is stop-gradient: only the predictor
/// and the `h_t` side move.
pub fn jepa_term(
    predictor: &JepaPredictor,
    h: &[f32],
    rows: usize,
    d: usize,
    cfg: &JepaConfig,
) -> Result<JepaLoss, String> {
    cfg.check(rows)?;
    if h.len() != rows * d {
        return Err(format!(
            "jepa_term: h has {} values, expected {}x{}",
            h.len(),
            rows,
            d
        ));
    }
    if predictor.d != d {
        return Err(format!(
            "jepa_term: predictor is for d={}, hidden states are d={}",
            predictor.d, d
        ));
    }
    let n = rows - cfg.horizon;
    let x = &h[..n * d]; // h_t
    let target = &h[cfg.horizon * d..]; // h_{t+horizon}, stop-grad

    let (pred, z) = predictor.forward_cached(x, n);
    let loss = cosine_loss(&pred, target, n, d);
    let dpred = cosine_loss_grad(&pred, target, n, d);
    let (dhx, dparams) = predictor.backward_cached(x, &z, n, &dpred);

    let mut dh = vec![0f32; rows * d];
    dh[..n * d].copy_from_slice(&dhx);
    Ok(JepaLoss { loss, dh, dparams })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A random hidden-state batch and a predictor; the analytic dh must match a finite
    /// difference of the loss along that direction.
    #[test]
    fn jepa_term_gradient_matches_finite_difference() {
        let (rows, d, hidden) = (12usize, 8usize, 16usize);
        let mut rng = crate::unet::Rng::new(11);
        let h: Vec<f32> = (0..rows * d).map(|_| rng.normal() * 0.5).collect();
        let pred = JepaPredictor::init(d, hidden, 3);
        let cfg = JepaConfig {
            horizon: 3,
            lambda: 1.0,
            hidden,
        };

        let jl = jepa_term(&pred, &h, rows, d, &cfg).unwrap();
        let loss = jl.loss;
        let dh = &jl.dh;
        assert!(loss.is_finite() && loss >= 0.0 && loss <= 2.0, "loss {loss}");
        assert_eq!(jl.dparams.len(), pred.n_params());

        // The target is stop-grad, so the finite difference must keep the target rows
        // fixed (they overlap the h_t rows for other positions) and perturb only h_t.
        let n = rows - cfg.horizon;
        let norm = dh[..n * d].iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm > 0.0, "zero gradient");
        let eps = 1e-3f32;
        let shifted = |s: f32| -> Vec<f32> {
            let mut v = h.clone();
            for i in 0..n * d {
                v[i] += s * dh[i] / norm;
            }
            v
        };
        let loss_at = |hh: &[f32]| -> f32 {
            let pr = pred.forward(&hh[..n * d], n);
            cosine_loss(&pr, &h[cfg.horizon * d..], n, d)
        };
        let num = (loss_at(&shifted(eps)) - loss_at(&shifted(-eps))) / (2.0 * eps);
        assert!(
            (num - norm).abs() < 0.05 * norm,
            "numeric {num} vs analytic {norm}"
        );
    }

    #[test]
    fn horizon_zero_is_rejected() {
        let pred = JepaPredictor::init(4, 8, 1);
        let h = vec![0f32; 4 * 4];
        let cfg = JepaConfig {
            horizon: 0,
            lambda: 0.1,
            hidden: 8,
        };
        assert!(jepa_term(&pred, &h, 4, 4, &cfg).is_err());
    }
}
