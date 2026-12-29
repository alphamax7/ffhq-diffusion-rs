//! m11: the DDIM step and a 5-step loop against the CPU reference.

mod common;

use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas};
use ffhq_diffusion_rs::kernels;

use common::*;

// ---------------------------------------------------------------- m11: DDIM step

#[test]
fn m11_ddim_sampler() {
    announce();
    let Some(gpu) = gpu_or_skip("m11") else { return };

    let betas = cosine_betas(1000, 0.008);
    let abc = alphas_cumprod(&betas);

    // --- one step at t=500 -> 250, anchored to torch ---
    let x = [0.5f32, -1.0, 0.25, 0.75, -0.5, 1.5, 0.0, -0.25];
    let eps = [0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let got = kernels::ddim_step(&gpu, &x, &eps, abc[500] as f32, abc[250] as f32, true)
        .expect("ddim_step failed");
    let want = [
        0.6012722849845886f32, -0.9982358813285828, 0.16527290642261505, 0.7626932263374329,
        -0.7234361171722412, 0.6841790080070496, -0.3790169656276703, 0.1054534912109375,
    ];
    let d_step = max_diff(&got, &want);
    println!("ddim step t=500->250 vs torch: max diff {d_step:.2e}");
    assert!(d_step < 1e-5, "ddim step max diff {d_step}");

    // --- full 5-step loop with a fake model, vs a CPU loop ---
    let seq = [999usize, 749, 500, 250, 0];
    let x_t: Vec<f32> = (0..8).map(|i| ((i % 5) as f32 - 2.0) * 0.3).collect();
    let fake_eps = |xx: &[f32], t: usize| -> Vec<f32> {
        xx.iter().map(|v| v * 0.3 + 0.01 * t as f32).collect()
    };
    let gpu_out = kernels::ddim_sample(&gpu, &x_t, &seq, &abc, fake_eps, true).expect("ddim_sample");

    // CPU reference of the same loop
    let mut x_ref = x_t.clone();
    for i in 0..seq.len() {
        let t = seq[i];
        let e: Vec<f32> = x_ref.iter().map(|v| v * 0.3 + 0.01 * t as f32).collect();
        if i + 1 == seq.len() {
            let a = abc[t] as f32;
            x_ref = x_ref
                .iter()
                .zip(&e)
                .map(|(xv, ev)| ((xv - (1.0 - a).sqrt() * ev) / a.sqrt()).clamp(-1.0, 1.0))
                .collect();
        } else {
            let a_t = abc[t] as f32;
            let a_p = abc[seq[i + 1]] as f32;
            x_ref = x_ref
                .iter()
                .zip(&e)
                .map(|(xv, ev)| {
                    let x0 = ((xv - (1.0 - a_t).sqrt() * ev) / a_t.sqrt()).clamp(-1.0, 1.0);
                    a_p.sqrt() * x0 + (1.0 - a_p).sqrt() * ev
                })
                .collect();
        }
    }
    let d_loop = max_diff(&gpu_out, &x_ref);
    println!("ddim 5-step loop vs CPU: max diff {d_loop:.2e}");
    assert!(d_loop < 1e-5, "ddim loop max diff {d_loop}");
}
