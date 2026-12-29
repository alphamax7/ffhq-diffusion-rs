//! The cosine JEPA loss, its gradient, and the diagnostics that say whether it is useful.

/// Mean over rows of `1 - cos(pred, target)`.
///
/// Rows are `[rows, d]` row-major slices. `1 - cos` lies in `[0, 2]`: 0 when the
/// prediction is parallel to the target, 2 when it points the other way.
pub fn cosine_loss(pred: &[f32], target: &[f32], rows: usize, d: usize) -> f32 {
    let mut acc = 0f64;
    for r in 0..rows {
        let (p, t) = (&pred[r * d..(r + 1) * d], &target[r * d..(r + 1) * d]);
        let (mut dot, mut np, mut nt) = (0f64, 0f64, 0f64);
        for j in 0..d {
            let (a, b) = (p[j] as f64, t[j] as f64);
            dot += a * b;
            np += a * a;
            nt += b * b;
        }
        let denom = (np.sqrt() * nt.sqrt()).max(1e-12);
        acc += 1.0 - dot / denom;
    }
    (acc / rows.max(1) as f64) as f32
}

/// Gradient of [`cosine_loss`] with respect to `pred` (the target is stop-grad).
///
/// For one row: `d(1 - cos)/dp = c * p / |p|^2 - t / (|p| |t|)`, with `c = cos(p, t)`.
pub fn cosine_loss_grad(pred: &[f32], target: &[f32], rows: usize, d: usize) -> Vec<f32> {
    let mut g = vec![0f32; rows * d];
    let inv_rows = 1.0 / rows.max(1) as f64;
    for r in 0..rows {
        let (p, t) = (&pred[r * d..(r + 1) * d], &target[r * d..(r + 1) * d]);
        let (mut dot, mut np, mut nt) = (0f64, 0f64, 0f64);
        for j in 0..d {
            let (a, b) = (p[j] as f64, t[j] as f64);
            dot += a * b;
            np += a * a;
            nt += b * b;
        }
        let np = np.sqrt().max(1e-12);
        let nt = nt.sqrt().max(1e-12);
        let c = dot / (np * nt);
        for j in 0..d {
            let v = c * (p[j] as f64) / (np * np) - (t[j] as f64) / (np * nt);
            g[r * d + j] = (v * inv_rows) as f32;
        }
    }
    g
}

/// Mean cosine between `h_t` and `h_{t+horizon}` with **no predictor** — the baseline the
/// JEPA head has to beat. If this is already ~0.95 the head has almost nothing to learn.
pub fn baseline_cosine(h: &[f32], rows: usize, d: usize, horizon: usize) -> f32 {
    if horizon == 0 || horizon >= rows {
        return 0.0;
    }
    let n = rows - horizon;
    let mut acc = 0f64;
    for r in 0..n {
        let (p, t) = (&h[r * d..(r + 1) * d], &h[(r + horizon) * d..(r + horizon + 1) * d]);
        let (mut dot, mut np, mut nt) = (0f64, 0f64, 0f64);
        for j in 0..d {
            let (a, b) = (p[j] as f64, t[j] as f64);
            dot += a * b;
            np += a * a;
            nt += b * b;
        }
        let denom = (np.sqrt() * nt.sqrt()).max(1e-12);
        acc += dot / denom;
    }
    (acc / n as f64) as f32
}

/// Collapse diagnostic: the per-dimension standard deviation of `h` across rows.
///
/// Returns `(mean_std, min_std)`. If both fall toward zero the encoder has collapsed to a
/// constant vector and the JEPA loss looks excellent for the wrong reason.
pub fn collapse_stats(h: &[f32], rows: usize, d: usize) -> (f32, f32) {
    if rows == 0 || d == 0 {
        return (0.0, 0.0);
    }
    let mut sum = 0f64;
    let mut min = f64::INFINITY;
    for j in 0..d {
        let mut mean = 0f64;
        for r in 0..rows {
            mean += h[r * d + j] as f64;
        }
        mean /= rows as f64;
        let mut var = 0f64;
        for r in 0..rows {
            let v = h[r * d + j] as f64 - mean;
            var += v * v;
        }
        let sd = (var / rows as f64).sqrt();
        sum += sd;
        if sd < min {
            min = sd;
        }
    }
    ((sum / d as f64) as f32, min as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_loss_is_zero_for_parallel_rows() {
        let rows = 3usize;
        let d = 4usize;
        let a: Vec<f32> = (0..rows * d).map(|i| (i % 5) as f32 + 1.0).collect();
        let b: Vec<f32> = a.iter().map(|v| v * 3.0).collect();
        let l = cosine_loss(&a, &b, rows, d);
        assert!(l.abs() < 1e-6, "parallel rows: loss {l}");
        let flipped: Vec<f32> = a.iter().map(|v| -v).collect();
        let l2 = cosine_loss(&a, &flipped, rows, d);
        assert!((l2 - 2.0).abs() < 1e-5, "anti-parallel rows: loss {l2}");
    }

    #[test]
    fn cosine_loss_grad_matches_finite_difference() {
        let (rows, d) = (4usize, 6usize);
        let pred: Vec<f32> = (0..rows * d).map(|i| ((i * 37) % 11) as f32 * 0.1 - 0.5).collect();
        let target: Vec<f32> = (0..rows * d).map(|i| ((i * 53) % 13) as f32 * 0.1 - 0.6).collect();
        let g = cosine_loss_grad(&pred, &target, rows, d);
        let norm = g.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(norm > 0.0);
        let eps = 1e-3f32;
        let mut up = pred.clone();
        let mut dn = pred.clone();
        for i in 0..pred.len() {
            up[i] += eps * g[i] / norm;
            dn[i] -= eps * g[i] / norm;
        }
        let num = (cosine_loss(&up, &target, rows, d) - cosine_loss(&dn, &target, rows, d))
            / (2.0 * eps);
        assert!(
            (num - norm).abs() < 0.02 * norm,
            "numeric {num} vs analytic {norm}"
        );
    }

    #[test]
    fn baseline_and_collapse_stats_are_sane() {
        let (rows, d, hz) = (10usize, 4usize, 2usize);
        // a smooth ramp: h_t and h_{t+2} are close, so the baseline cosine is high
        let h: Vec<f32> = (0..rows * d).map(|i| (i / d + 1) as f32).collect();
        let c = baseline_cosine(&h, rows, d, hz);
        assert!(c > 0.9, "ramp baseline cosine {c}");
        let (mean, min) = collapse_stats(&h, rows, d);
        assert!(mean > 0.0 && min >= 0.0);
        // a constant vector collapses: every std is zero
        let flat = vec![1.0f32; rows * d];
        let (m2, n2) = collapse_stats(&flat, rows, d);
        assert!(m2 < 1e-9 && n2 < 1e-9, "constant h: {m2} {n2}");
        assert!(baseline_cosine(&flat, rows, d, hz) > 0.99);
    }
}
