//! m9 UNet forward parity, m12 training step, and the tc-vs-fp32 checks.

mod common;

use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas};
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

use common::*;

// ---------------------------------------------------------------- m9: UNet parity

#[test]
fn m9_unet_forward_parity() {
    announce();
    let Some(gpu) = gpu_or_skip("m9") else { return };

    let bytes = include_bytes!("data/unet_parity.bin");
    let (m, x, t, y_ref) =
        ffhq_diffusion_rs::unet::load_with_io(bytes).expect("load unet_parity.bin");

    let y = ffhq_diffusion_rs::unet::forward(&gpu, &m, &x, t, false).expect("unet forward failed");
    let d = max_diff(&y, &y_ref);
    println!("unet forward vs pytorch ({} values, t={t}): max diff {d:.2e}", y.len());
    assert!(d < 1e-5, "unet parity max diff {d}");
}

// ---------------------------------------------------------------- m12: training step

#[test]
fn m12_training_step_parity() {
    announce();
    let Some(gpu) = gpu_or_skip("m12") else { return };

    let (mut m, _x0, _t0, _y0) =
        ffhq_diffusion_rs::unet::load_with_io(include_bytes!("data/unet_parity.bin"))
            .expect("load unet_parity.bin");
    let mut r = BinReader { d: include_bytes!("data/train_step.bin"), p: 0 };

    let nt = r.u32();
    let grads_ref: Vec<Vec<f32>> = (0..nt).map(|_| r.f32s()).collect();
    let x = r.f32s();
    let noise = r.f32s();
    let t = r.f32s()[0];
    let loss_ref = r.f32s()[0];
    let nw = r.u32();
    let new_w_ref: Vec<Vec<f32>> = (0..nw).map(|_| r.f32s()).collect();
    assert_eq!(nt, 128);
    assert_eq!(nw, 128);

    // x_t from the cosine schedule (same as the Python side)
    let betas = cosine_betas(1000, 0.008);
    let abc = alphas_cumprod(&betas);
    let a = abc[t as usize] as f32;
    let x_t: Vec<f32> = x
        .iter()
        .zip(&noise)
        .map(|(xv, nv)| a.sqrt() * xv + (1.0 - a).sqrt() * nv)
        .collect();

    let mut wc = ffhq_diffusion_rs::unet::WeightCache::new();
    let (pred, cache) = ffhq_diffusion_rs::unet::forward_with_cache(&gpu, &m, &x_t, t, false, &mut wc)
        .expect("forward failed");
    let n_el = pred.len() as f32;
    let loss: f32 = pred.iter().zip(&noise).map(|(p, q)| (p - q) * (p - q)).sum::<f32>() / n_el;
    println!("train step loss: {loss:.6} (torch {loss_ref:.6})");
    assert!((loss - loss_ref).abs() < 1e-4, "loss {loss} vs torch {loss_ref}");

    let d_pred: Vec<f32> = pred.iter().zip(&noise).map(|(p, q)| 2.0 * (p - q) / n_el).collect();
    let grads = ffhq_diffusion_rs::unet::backward(&gpu, &m, &cache, &d_pred, false, &mut wc)
        .expect("backward failed");
    let flat = grads.flatten();
    assert_eq!(flat.len(), grads_ref.len());

    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for (i, (g, g_ref)) in flat.iter().zip(&grads_ref).enumerate() {
        assert_eq!(g.len(), g_ref.len(), "grad {i}: length mismatch");
        if g.is_empty() {
            continue;
        }
        let d = g.iter().zip(g_ref).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    println!("grads: worst max abs diff {worst:.2e} (tensor {worst_i} of {nt})");
    assert!(worst < 1e-4, "grad diff {worst} at tensor {worst_i}");

    // one AdamW step on every tensor, then compare with torch's weights
    let weights = ffhq_diffusion_rs::unet::flatten_weights(&mut m);
    let (lr, b1, b2, eps, wd) = (1e-3f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);
    let mut worst_w = 0f32;
    let mut worst_wi = 0usize;
    let mut skipped = 0usize;
    let mut total = 0usize;
    for (i, (w, g)) in weights.iter().zip(&flat).enumerate() {
        if w.is_empty() {
            continue;
        }
        let mut p = w.clone();
        let mut mm = vec![0f32; w.len()];
        let mut vv = vec![0f32; w.len()];
        kernels::adamw_step(&gpu, &mut p, g, &mut mm, &mut vv, lr, b1, b2, eps, wd, 1)
            .expect("adamw failed");
        for j in 0..w.len() {
            total += 1;
            // AdamW's g/(|g|+eps) is ill-conditioned where the gradient is ~0: a 2e-7
            // gradient difference there moves the update by up to lr. Compare the rest.
            if g[j].abs() < 1e-6 {
                skipped += 1;
                continue;
            }
            let d = (p[j] - new_w_ref[i][j]).abs();
            if d > worst_w {
                worst_w = d;
                worst_wi = i;
            }
        }
    }
    println!(
        "adamw step: worst max abs diff vs torch {worst_w:.2e} (tensor {worst_wi}); skipped {skipped}/{total} near-zero-grad elements"
    );
    assert!(worst_w < 1e-4, "weight delta diff {worst_w}");
    assert!(skipped * 10 < total, "too many skipped elements: {skipped}/{total}");
}

#[test]
fn gemm_tf32_matches_fp32() {
    let Some(gpu) = gpu_or_skip("gemm_tc") else { return };

    for (m, n, k) in [(64usize, 64usize, 64usize), (33, 45, 17), (128, 96, 40)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let got = kernels::gemm_tc(&gpu, &a, &b, m, n, k).expect("gemm_tc failed");

        let mut worst = 0f64;
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f64;
                for p in 0..k {
                    s += a[i * k + p] as f64 * b[p * n + j] as f64;
                }
                let rel = (got[i * n + j] as f64 - s).abs() / s.abs().max(1.0);
                if rel > worst {
                    worst = rel;
                }
            }
        }
        println!("gemm_tc {m}x{n}x{k}: worst relative diff {worst:.2e} (tf32)");
        assert!(worst < 1e-3, "gemm_tc {m}x{n}x{k} relative diff {worst}");
    }
}

#[test]
fn unet_tc_matches_fp32() {
    let Some(gpu) = gpu_or_skip("unet tc") else { return };

    let (m, x, t, _y_ref) =
        ffhq_diffusion_rs::unet::load_with_io(include_bytes!("data/unet_parity.bin")).expect("load");

    let y0 = ffhq_diffusion_rs::unet::forward(&gpu, &m, &x, t, false).expect("fp32 forward");
    let y1 = ffhq_diffusion_rs::unet::forward(&gpu, &m, &x, t, true).expect("tc forward");
    let scale = y0.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    let d_fwd = y0.iter().zip(&y1).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / scale;
    println!("unet tc fwd vs fp32: worst rel diff {d_fwd:.2e}");
    assert!(d_fwd < 2e-3, "unet tc fwd rel {d_fwd}");

    let d_out: Vec<f32> = (0..y0.len()).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let mut wc = ffhq_diffusion_rs::unet::WeightCache::new();
    let (_, c0) = ffhq_diffusion_rs::unet::forward_with_cache(&gpu, &m, &x, t, false, &mut wc)
        .expect("fwd");
    let (_, c1) = ffhq_diffusion_rs::unet::forward_with_cache(&gpu, &m, &x, t, true, &mut wc)
        .expect("fwd tc");
    let g0 = ffhq_diffusion_rs::unet::backward(&gpu, &m, &c0, &d_out, false, &mut wc)
        .expect("bwd")
        .flatten();
    let g1 = ffhq_diffusion_rs::unet::backward(&gpu, &m, &c1, &d_out, true, &mut wc)
        .expect("bwd tc")
        .flatten();
    assert_eq!(g0.len(), g1.len());

    let mut worst = 0f32;
    let mut worst_i = 0usize;
    for (i, (a, b)) in g0.iter().zip(&g1).enumerate() {
        if a.is_empty() {
            continue;
        }
        let scale = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-2);
        let d = a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) / scale;
        if d > worst {
            worst = d;
            worst_i = i;
        }
    }
    println!("unet tc bwd vs fp32 grads: worst rel diff {worst:.2e} (tensor {worst_i})");
    assert!(worst < 1e-2, "unet tc bwd rel {worst} at tensor {worst_i}");
}
