//! Noise schedule and sampler maths (CPU, pure f64) - a direct port of
//! `ffhq_diffusion/diffusion.py`. No GPU needed, so these run in any test environment.

use std::f64::consts::FRAC_PI_2;

/// Cosine beta schedule (Nichol & Dhariwal), same as `make_beta_schedule("cosine", timesteps)`.
pub fn cosine_betas(timesteps: usize, s: f64) -> Vec<f64> {
    let t = timesteps as f64;
    let mut ac: Vec<f64> = (0..=timesteps)
        .map(|i| {
            let v = ((i as f64 / t + s) / (1.0 + s) * FRAC_PI_2).cos();
            v * v
        })
        .collect();
    let first = ac[0];
    for v in ac.iter_mut() {
        *v /= first;
    }
    (0..timesteps)
        .map(|i| (1.0 - ac[i + 1] / ac[i]).clamp(0.0, 0.999))
        .collect()
}

/// alpha_bar_t = prod_{s<=t} (1 - beta_s)
pub fn alphas_cumprod(betas: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(betas.len());
    let mut acc = 1.0;
    for b in betas {
        acc *= 1.0 - b;
        out.push(acc);
    }
    out
}

/// x_t = sqrt(alpha_bar_t) * x0 + sqrt(1 - alpha_bar_t) * noise
pub fn q_sample(x0: f64, noise: f64, alpha_bar: f64) -> f64 {
    alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * noise
}
