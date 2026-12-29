//! m10: AdamW and EMA against PyTorch's numbers.

mod common;

use ffhq_diffusion_rs::kernels;

use common::*;

// ---------------------------------------------------------------- m10: AdamW + EMA

#[test]
fn m10_adamw_and_ema() {
    announce();
    let Some(gpu) = gpu_or_skip("m10") else { return };

    let p0 = [1.0f32, -0.5, 0.25, 2.0, -1.5, 0.75, 0.0, 3.0];
    let g = [0.1f32, -0.2, 0.05, 0.3, -0.15, 0.02, 0.4, -0.1];
    let (lr, b1, b2, eps, wd) = (1e-2f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);

    let mut p = p0.to_vec();
    let mut m = vec![0f32; 8];
    let mut v = vec![0f32; 8];

    // CPU reference of the same formula
    let mut p_ref = p0.to_vec();
    let mut m_ref = vec![0f32; 8];
    let mut v_ref = vec![0f32; 8];

    for step in 1..=3usize {
        kernels::adamw_step(&gpu, &mut p, &g, &mut m, &mut v, lr, b1, b2, eps, wd, step)
            .expect("adamw failed");
        for i in 0..8 {
            m_ref[i] = b1 * m_ref[i] + (1.0 - b1) * g[i];
            v_ref[i] = b2 * v_ref[i] + (1.0 - b2) * g[i] * g[i];
            let bc1 = 1.0 - b1.powi(step as i32);
            let bc2 = 1.0 - b2.powi(step as i32);
            let mhat = m_ref[i] / bc1;
            let vhat = v_ref[i] / bc2;
            p_ref[i] = p_ref[i] * (1.0 - lr * wd) - lr * mhat / (vhat.sqrt() + eps);
        }
    }
    let d_p = max_diff(&p, &p_ref);
    let d_m = max_diff(&m, &m_ref);
    let d_v = max_diff(&v, &v_ref);
    println!("adamw (3 steps): p {d_p:.2e}  m {d_m:.2e}  v {d_v:.2e}");
    assert!(d_p < 1e-6 && d_m < 1e-6 && d_v < 1e-6, "adamw diffs {d_p} {d_m} {d_v}");

    // torch anchor: torch.optim.AdamW(lr=1e-2, betas=(0.9,0.999), eps=1e-8, wd=0.01)
    // after 3 steps p[0] = 0.969703, p[1] = -0.469853
    assert!((p[0] - 0.969703f32).abs() < 1e-4, "torch anchor p[0] = {}", p[0]);
    assert!((p[1] - (-0.469853f32)).abs() < 1e-4, "torch anchor p[1] = {}", p[1]);

    // EMA
    let mut shadow = vec![0.5f32, -1.0, 2.0, 0.0];
    let src = vec![1.0f32, 1.0, -1.0, 4.0];
    let decay = 0.9f32;
    kernels::ema_update(&gpu, &mut shadow, &src, decay).expect("ema failed");
    let ref_shadow: Vec<f32> = (0..4).map(|i| decay * [0.5f32, -1.0, 2.0, 0.0][i] + (1.0 - decay) * src[i]).collect();
    let d_ema = max_diff(&shadow, &ref_shadow);
    println!("ema: max diff {d_ema:.2e}");
    assert!(d_ema < 1e-6, "ema max diff {d_ema}");
}
