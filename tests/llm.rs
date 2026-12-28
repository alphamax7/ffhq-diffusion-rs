//! Parity tests for the LLM building blocks in `src/llm.rs`.
//! Each kernel is checked against a plain CPU reference written here.

use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::llm;

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn data(n: usize, seed: u64) -> Vec<f32> {
    // deterministic, mildly spread values
    (0..n)
        .map(|i| {
            let z = ((i as u64).wrapping_mul(6364136223846793005).wrapping_add(seed) >> 33) as f32;
            (z / 2147483648.0) * 2.0 - 1.0
        })
        .collect()
}

fn gpu_or_skip(tag: &str) -> Option<Gpu> {
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            println!("SKIP {tag}: no CUDA driver here ({e})");
            None
        }
    }
}

#[test]
fn llm_rmsnorm_forward_and_backward() {
    let Some(gpu) = gpu_or_skip("llm_rmsnorm") else { return };
    let (rows, d) = (4usize, 16usize);
    let eps = 1e-5f32;
    let x = data(rows * d, 1);
    let w = data(d, 2);

    let (y, rstd) = llm::rmsnorm_fwd(&gpu, &x, &w, rows, d, eps).expect("rmsnorm_fwd");

    let mut y_ref = vec![0f32; rows * d];
    let mut rstd_ref = vec![0f32; rows];
    for r in 0..rows {
        let mut s = 0f32;
        for i in 0..d {
            s += x[r * d + i] * x[r * d + i];
        }
        let rs = 1.0 / (s / d as f32 + eps).sqrt();
        rstd_ref[r] = rs;
        for i in 0..d {
            y_ref[r * d + i] = x[r * d + i] * rs * w[i];
        }
    }
    let dy_f = max_diff(&y, &y_ref);
    let dr = max_diff(&rstd, &rstd_ref);
    println!("rmsnorm fwd: y {dy_f:.2e}  rstd {dr:.2e}");
    assert!(dy_f < 1e-5 && dr < 1e-5);

    // backward against the analytic form
    let dy = data(rows * d, 3);
    let (dx, dw) = llm::rmsnorm_bwd(&gpu, &x, &w, &dy, &rstd, rows, d).expect("rmsnorm_bwd");
    let mut dx_ref = vec![0f32; rows * d];
    let mut dw_ref = vec![0f32; d];
    for r in 0..rows {
        let mut s = 0f32;
        for i in 0..d {
            s += x[r * d + i] * dy[r * d + i] * w[i];
        }
        let c = rstd[r] * rstd[r] * s / d as f32;
        for i in 0..d {
            let g = dy[r * d + i] * w[i];
            dx_ref[r * d + i] = rstd[r] * (g - x[r * d + i] * c);
            dw_ref[i] += dy[r * d + i] * x[r * d + i] * rstd[r];
        }
    }
    let dxf = max_diff(&dx, &dx_ref);
    let dwf = max_diff(&dw, &dw_ref);
    println!("rmsnorm bwd: dx {dxf:.2e}  dw {dwf:.2e}");
    assert!(dxf < 1e-5 && dwf < 1e-5);
}

#[test]
fn llm_rope_forward_and_backward() {
    let Some(gpu) = gpu_or_skip("llm_rope") else { return };
    let (rows, d) = (5usize, 8usize);
    let half = d / 2;
    let x = data(rows * d, 4);
    let (cos, sin) = llm::rope_tables(&(0..rows).collect::<Vec<usize>>(), d, 10000.0);

    let y = llm::rope_fwd(&gpu, &x, &cos, &sin, rows, d).expect("rope_fwd");
    let mut y_ref = vec![0f32; rows * d];
    for r in 0..rows {
        for i in 0..half {
            let a = x[r * d + i];
            let b = x[r * d + half + i];
            let c = cos[r * half + i];
            let s = sin[r * half + i];
            y_ref[r * d + i] = a * c - b * s;
            y_ref[r * d + half + i] = a * s + b * c;
        }
    }
    let f = max_diff(&y, &y_ref);
    println!("rope fwd: {f:.2e}");
    assert!(f < 1e-5);

    // backward must undo the rotation: rope_bwd(rope_fwd(x)) == x
    let back = llm::rope_bwd(&gpu, &y, &cos, &sin, rows, d).expect("rope_bwd");
    let b = max_diff(&back, &x);
    println!("rope bwd (round trip): {b:.2e}");
    assert!(b < 1e-5);
}

#[test]
fn llm_swiglu_forward_and_backward() {
    let Some(gpu) = gpu_or_skip("llm_swiglu") else { return };
    let n = 64usize;
    let gate = data(n, 5);
    let up = data(n, 6);
    let dy = data(n, 7);

    let y = llm::swiglu_fwd(&gpu, &gate, &up).expect("swiglu_fwd");
    let y_ref: Vec<f32> = (0..n).map(|i| gate[i] * sigmoid(gate[i]) * up[i]).collect();
    let f = max_diff(&y, &y_ref);
    println!("swiglu fwd: {f:.2e}");
    assert!(f < 1e-5);

    let (dg, du) = llm::swiglu_bwd(&gpu, &gate, &up, &dy).expect("swiglu_bwd");
    let mut dg_ref = vec![0f32; n];
    let mut du_ref = vec![0f32; n];
    for i in 0..n {
        let s = sigmoid(gate[i]);
        let silu = gate[i] * s;
        let dsilu = s * (1.0 + gate[i] * (1.0 - s));
        dg_ref[i] = dy[i] * up[i] * dsilu;
        du_ref[i] = dy[i] * silu;
    }
    let a = max_diff(&dg, &dg_ref);
    let b = max_diff(&du, &du_ref);
    println!("swiglu bwd: dg {a:.2e}  du {b:.2e}");
    assert!(a < 1e-5 && b < 1e-5);
}

#[test]
fn llm_softmax_rows_matches_cpu() {
    let Some(gpu) = gpu_or_skip("llm_softmax") else { return };
    let (rows, d) = (3usize, 37usize);
    let x = data(rows * d, 8);
    let y = llm::softmax_rows(&gpu, &x, rows, d).expect("softmax_rows");
    let mut y_ref = vec![0f32; rows * d];
    for r in 0..rows {
        let m = x[r * d..(r + 1) * d].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f32;
        for i in 0..d {
            s += (x[r * d + i] - m).exp();
        }
        for i in 0..d {
            y_ref[r * d + i] = (x[r * d + i] - m).exp() / s;
        }
    }
    let f = max_diff(&y, &y_ref);
    println!("softmax rows: {f:.2e}");
    assert!(f < 1e-5);
}

#[test]
fn llm_cross_entropy_matches_cpu() {
    let Some(gpu) = gpu_or_skip("llm_cross_entropy") else { return };
    let (rows, v) = (3usize, 41usize);
    let logits = data(rows * v, 9);
    let targets: Vec<u32> = vec![5, 0, 40];

    let (loss, dlogits) = llm::cross_entropy(&gpu, &logits, &targets, rows, v).expect("cross_entropy");

    let mut loss_ref = 0f32;
    let mut dl_ref = vec![0f32; rows * v];
    for r in 0..rows {
        let m = logits[r * v..(r + 1) * v].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f32;
        for i in 0..v {
            s += (logits[r * v + i] - m).exp();
        }
        loss_ref += (m + s.ln() - logits[r * v + targets[r] as usize]) / rows as f32;
        for i in 0..v {
            let p = (logits[r * v + i] - m).exp() / s;
            let onehot = if i == targets[r] as usize { 1.0 } else { 0.0 };
            dl_ref[r * v + i] = (p - onehot) / rows as f32;
        }
    }
    let lf = (loss - loss_ref).abs();
    let df = max_diff(&dlogits, &dl_ref);
    println!("cross entropy: loss {lf:.2e} (got {loss}, ref {loss_ref})  dlogits {df:.2e}");
    assert!(lf < 1e-5 && df < 1e-5);

    let am = llm::argmax_rows(&logits, rows, v);
    let am_ref: Vec<u32> = (0..rows)
        .map(|r| {
            let mut bi = 0u32;
            let mut bv = f32::NEG_INFINITY;
            for i in 0..v {
                if logits[r * v + i] > bv {
                    bv = logits[r * v + i];
                    bi = i as u32;
                }
            }
            bi
        })
        .collect();
    assert_eq!(am, am_ref);
}
