//! Milestone tests for ffhq-diffusion-rs.
//!
//! One test per milestone; add the next one at the bottom. Run with:
//!
//!     cargo test -- --nocapture
//!
//! The GPU tests skip themselves (printing SKIP) when no CUDA driver is present,
//! so the file passes on a laptop without a GPU too.
//!
//! Reference numbers in the m3/m4 tests were produced by PyTorch 2.16 on CPU with
//! the same formula as ffhq_diffusion/diffusion.py - they are the parity anchor.

use std::sync::Once;

use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas, q_sample};
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::kernels;

static ANNOUNCE: Once = Once::new();

/// Print the build line once per test process: `ffhq-diffusion-rs 0.1.0 (built ...)`.
fn announce() {
    ANNOUNCE.call_once(ffhq_diffusion_rs::print_version);
}

/// The plan. `true` means the milestone has a test below.
const MILESTONES: &[(&str, &str, bool)] = &[
    ("m0", "crate builds with zero dependencies", true),
    ("m1", "CUDA driver loads, device name reported", true),
    ("m2", "PTX vector add on the GPU", true),
    ("m3", "cosine betas + alphas_cumprod match PyTorch", true),
    ("m4", "q_sample matches PyTorch", true),
    ("m5", "GEMM kernel matches a CPU reference", true),
    ("m6", "conv3x3 forward + backward", true),
    ("m7", "GroupNorm + SiLU forward + backward", true),
    ("m8", "scaled-dot-product attention forward + backward", true),
    ("m9", "UNet forward parity vs PyTorch (<1e-5)", true),
    ("m10", "AdamW + EMA step parity", true),
    ("m11", "DDIM sampler parity", true),
    ("m12", "training step parity: loss + weight deltas", true),
];

fn gpu_or_skip(what: &str) -> Option<Gpu> {
    announce();
    match Gpu::new() {
        Ok(g) => Some(g),
        Err(e) => {
            println!("SKIP {what}: no CUDA driver here ({e})");
            None
        }
    }
}

#[test]
fn m0_zero_dependencies() {
    announce();
    let manifest = include_str!("../Cargo.toml");
    let mut in_deps = false;
    for line in manifest.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_deps = l == "[dependencies]";
            continue;
        }
        if in_deps && !l.is_empty() && !l.starts_with('#') {
            panic!("dependency found in Cargo.toml: {l}");
        }
    }
}

#[test]
fn m1_cuda_driver_loads() {
    let Some(gpu) = gpu_or_skip("m1") else { return };
    println!("device: {}", gpu.name);
    assert!(!gpu.name.is_empty());
}

#[test]
fn m2_ptx_vector_add() {
    let Some(gpu) = gpu_or_skip("m2") else { return };
    let n = 4096usize;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
    let mut out = vec![0.0f32; n];

    kernels::vadd(&gpu, &a, &b, &mut out).expect("vadd launch failed");

    for i in 0..n {
        let want = a[i] + b[i];
        assert!(
            (out[i] - want).abs() < 1e-5,
            "index {i}: got {}, want {want}",
            out[i]
        );
    }
    println!("vadd: {n} elements correct");
}

#[test]
fn m3_cosine_schedule_matches_pytorch() {
    announce();
    let betas = cosine_betas(1000, 0.008);
    assert_eq!(betas.len(), 1000);

    let close = |got: f64, want: f64, name: &str| {
        assert!((got - want).abs() < 1e-12, "{name}: got {got}, want {want}");
    };
    close(betas[0], 4.128422482196914e-05, "beta[0]");
    close(betas[1], 4.614175273665033e-05, "beta[1]");
    close(betas[500], 0.003155691441585007, "beta[500]");
    close(betas[999], 0.999, "beta[999]");
    close(betas.iter().sum::<f64>(), 12.441496417056296, "sum(betas)");

    let abc = alphas_cumprod(&betas);
    close(abc[0], 0.999958715775178, "alpha_bar[0]");
    close(abc[500], 0.4922851724488026, "alpha_bar[500]");
    close(abc[999], 2.4287669070348542e-09, "alpha_bar[999]");
}

#[test]
fn m4_q_sample_matches_pytorch() {
    announce();
    let abc = alphas_cumprod(&cosine_betas(1000, 0.008));
    let got = q_sample(0.5, -1.0, abc[500]);
    assert!(
        (got - (-0.3617259221709497)).abs() < 1e-12,
        "q_sample: got {got}, want -0.3617259221709497"
    );
}

#[test]
fn m5_gemm_matches_cpu_reference() {
    announce();
    let Some(gpu) = gpu_or_skip("m5") else { return };

    // One tile-aligned size and one ragged size (bounds checks in the kernel).
    for (m, n, k) in [(64usize, 64usize, 64usize), (33, 45, 17)] {
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();

        let got = kernels::gemm(&gpu, &a, &b, m, n, k).expect("gemm launch failed");

        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f32;
                for p in 0..k {
                    s += a[i * k + p] * b[p * n + j];
                }
                want[i * n + j] = s;
            }
        }

        let max_diff = got
            .iter()
            .zip(&want)
            .map(|(g, w)| (g - w).abs())
            .fold(0f32, f32::max);
        println!("gemm {m}x{n}x{k}: max abs diff {max_diff:.2e}");
        assert!(max_diff < 1e-4, "gemm {m}x{n}x{k}: max abs diff {max_diff}");
    }
}

/// Prints the checklist. Not a correctness test - it is the roadmap.
#[test]
fn milestone_plan() {
    announce();
    for (id, what, done) in MILESTONES {
        println!("{:>4}  {}  {}", id, if *done { "[x]" } else { "[ ]" }, what);
    }
}

// ---------------------------------------------------------------- m6 helpers

fn conv_fwd_ref(
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> Vec<f32> {
    let mut y = vec![0f32; n * oc * h * wd];
    for ni in 0..n {
        for oi in 0..oc {
            for yy in 0..h {
                for xx in 0..wd {
                    let mut acc = b[oi];
                    for ci in 0..c {
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let iy = yy as isize + ky as isize - 1;
                                let ix = xx as isize + kx as isize - 1;
                                if iy < 0 || iy >= h as isize || ix < 0 || ix >= wd as isize {
                                    continue;
                                }
                                let xv = x[((ni * c + ci) * h + iy as usize) * wd + ix as usize];
                                let wv = w[((oi * c + ci) * 3 + ky) * 3 + kx];
                                acc += xv * wv;
                            }
                        }
                    }
                    y[((ni * oc + oi) * h + yy) * wd + xx] = acc;
                }
            }
        }
    }
    y
}

fn conv_bwd_ref(
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut dx = vec![0f32; n * c * h * wd];
    let mut dw = vec![0f32; oc * c * 9];
    let mut db = vec![0f32; oc];
    for ni in 0..n {
        for oi in 0..oc {
            for yy in 0..h {
                for xx in 0..wd {
                    let g = dy[((ni * oc + oi) * h + yy) * wd + xx];
                    db[oi] += g;
                    for ci in 0..c {
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let iy = yy as isize + ky as isize - 1;
                                let ix = xx as isize + kx as isize - 1;
                                if iy < 0 || iy >= h as isize || ix < 0 || ix >= wd as isize {
                                    continue;
                                }
                                let (iyu, ixu) = (iy as usize, ix as usize);
                                let xi = ((ni * c + ci) * h + iyu) * wd + ixu;
                                let wi = ((oi * c + ci) * 3 + ky) * 3 + kx;
                                dw[wi] += g * x[xi];
                                dx[xi] += g * w[wi];
                            }
                        }
                    }
                }
            }
        }
    }
    (dx, dw, db)
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn m6_conv3x3_forward_and_backward() {
    announce();
    let Some(gpu) = gpu_or_skip("m6") else { return };

    let (n, c, h, wd, oc) = (2usize, 3usize, 8usize, 8usize, 4usize);
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let w: Vec<f32> = (0..oc * c * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
    let b: Vec<f32> = (0..oc).map(|i| i as f32 * 0.01).collect();
    let dy: Vec<f32> = (0..n * oc * h * wd).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();

    // ---- forward ----
    let y = kernels::conv2d_fwd(&gpu, &x, &w, &b, n, c, h, wd, oc).expect("conv fwd failed");
    let y_ref = conv_fwd_ref(&x, &w, &b, n, c, h, wd, oc);
    let d_fwd = max_diff(&y, &y_ref);
    println!("conv3x3 fwd (n{n} c{c} {h}x{wd} -> oc{oc}): max diff {d_fwd:.2e}");
    assert!(d_fwd < 1e-4, "conv fwd max diff {d_fwd}");

    // ---- backward ----
    let (dx, dw, db) =
        kernels::conv2d_bwd(&gpu, &x, &w, &dy, n, c, h, wd, oc).expect("conv bwd failed");
    let (dx_ref, dw_ref, db_ref) = conv_bwd_ref(&x, &w, &dy, n, c, h, wd, oc);
    let (d_dx, d_dw, d_db) = (max_diff(&dx, &dx_ref), max_diff(&dw, &dw_ref), max_diff(&db, &db_ref));
    println!("conv3x3 bwd: dX {d_dx:.2e}  dW {d_dw:.2e}  dB {d_db:.2e}");
    assert!(d_dx < 1e-4, "conv dX max diff {d_dx}");
    assert!(d_dw < 1e-4, "conv dW max diff {d_dw}");
    assert!(d_db < 1e-4, "conv dB max diff {d_db}");

    // ---- finite differences on L = sum(dy * y): the backward really is the gradient ----
    let loss = |xx: &[f32], ww: &[f32]| -> f64 {
        let yy = conv_fwd_ref(xx, ww, &b, n, c, h, wd, oc);
        yy.iter().zip(&dy).map(|(a, d)| *a as f64 * *d as f64).sum()
    };
    let eps = 1e-2f32;
    for &i in &[0usize, 37, 200] {
        let mut xp = x.clone();
        xp[i] += eps;
        let mut xm = x.clone();
        xm[i] -= eps;
        let num = (loss(&xp, &w) - loss(&xm, &w)) / (2.0 * eps as f64);
        assert!((num - dx[i] as f64).abs() < 5e-3, "dX[{i}]: numeric {num}, analytic {}", dx[i]);
    }
    for &i in &[0usize, 5, 40] {
        let mut wp = w.clone();
        wp[i] += eps;
        let mut wm = w.clone();
        wm[i] -= eps;
        let num = (loss(&x, &wp) - loss(&x, &wm)) / (2.0 * eps as f64);
        assert!((num - dw[i] as f64).abs() < 5e-3, "dW[{i}]: numeric {num}, analytic {}", dw[i]);
    }
    println!("conv3x3 finite-difference check ok");
}

// ---------------------------------------------------------------- m7 helpers

fn silu_ref(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn silu_bwd_ref(x: f32) -> f32 {
    let s = 1.0 / (1.0 + (-x).exp());
    s * (1.0 + x * (1.0 - s))
}

fn gn_fwd_ref(
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let hw = h * wd;
    let cpg = c / groups;
    let count = cpg * hw;
    let mut y = vec![0f32; x.len()];
    let mut mean = vec![0f32; n * groups];
    let mut rstd = vec![0f32; n * groups];
    for ni in 0..n {
        for g in 0..groups {
            let base = (ni * c + g * cpg) * hw;
            let mut sum = 0f64;
            let mut sq = 0f64;
            for i in 0..count {
                let v = x[base + i] as f64;
                sum += v;
                sq += v * v;
            }
            let m = (sum / count as f64) as f32;
            let v = (sq / count as f64) as f32 - m * m;
            let r = 1.0f32 / (v + eps).sqrt();
            mean[ni * groups + g] = m;
            rstd[ni * groups + g] = r;
            for i in 0..count {
                let ch = g * cpg + i / hw;
                y[base + i] = (x[base + i] - m) * r * gamma[ch] + beta[ch];
            }
        }
    }
    (y, mean, rstd)
}

fn gn_bwd_ref(
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (_, mean, rstd) = gn_fwd_ref(x, gamma, &vec![0f32; c], n, c, h, wd, groups, eps);
    let hw = h * wd;
    let cpg = c / groups;
    let count = cpg * hw;
    let mut dx = vec![0f32; x.len()];
    let mut dgamma = vec![0f32; c];
    let mut dbeta = vec![0f32; c];
    for ni in 0..n {
        for g in 0..groups {
            let base = (ni * c + g * cpg) * hw;
            let m = mean[ni * groups + g];
            let r = rstd[ni * groups + g];
            let mut a = 0f32;
            let mut b = 0f32;
            for i in 0..count {
                let ch = g * cpg + i / hw;
                let xhat = (x[base + i] - m) * r;
                let gy = dy[base + i] * gamma[ch];
                a += gy;
                b += gy * xhat;
                dgamma[ch] += dy[base + i] * xhat;
                dbeta[ch] += dy[base + i];
            }
            for i in 0..count {
                let ch = g * cpg + i / hw;
                let xhat = (x[base + i] - m) * r;
                dx[base + i] = r * (dy[base + i] * gamma[ch] - (a + xhat * b) / count as f32);
            }
        }
    }
    (dx, dgamma, dbeta)
}

#[test]
fn m7_groupnorm_and_silu() {
    announce();
    let Some(gpu) = gpu_or_skip("m7") else { return };

    // ---- SiLU forward / backward ----
    let xs: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) * 0.1).collect();
    let ys = kernels::silu(&gpu, &xs).expect("silu failed");
    let d_silu = xs
        .iter()
        .zip(&ys)
        .map(|(a, b)| (silu_ref(*a) - b).abs())
        .fold(0f32, f32::max);
    println!("silu fwd: max diff {d_silu:.2e}");
    assert!(d_silu < 1e-5, "silu fwd max diff {d_silu}");

    let dys: Vec<f32> = (0..64).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();
    let dxs = kernels::silu_bwd(&gpu, &xs, &dys).expect("silu_bwd failed");
    let d_silu_b = xs
        .iter()
        .zip(&dys)
        .zip(&dxs)
        .map(|((a, d), got)| (d * silu_bwd_ref(*a) - got).abs())
        .fold(0f32, f32::max);
    println!("silu bwd: max diff {d_silu_b:.2e}");
    assert!(d_silu_b < 1e-5, "silu bwd max diff {d_silu_b}");

    // ---- GroupNorm forward / backward ----
    let (n, c, h, wd, groups) = (2usize, 4usize, 4usize, 4usize, 2usize);
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let gamma: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.25).collect();
    let beta: Vec<f32> = (0..c).map(|i| (i as f32 - 1.5) * 0.1).collect();
    let dy: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();

    let (y, mean, rstd) =
        kernels::group_norm_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, groups, eps).expect("gn fwd");
    let (y_ref, mean_ref, rstd_ref) = gn_fwd_ref(&x, &gamma, &beta, n, c, h, wd, groups, eps);
    let (d_y, d_m, d_r) = (max_diff(&y, &y_ref), max_diff(&mean, &mean_ref), max_diff(&rstd, &rstd_ref));
    println!("groupnorm fwd: y {d_y:.2e}  mean {d_m:.2e}  rstd {d_r:.2e}");
    assert!(d_y < 1e-4 && d_m < 1e-5 && d_r < 1e-4, "groupnorm fwd diffs {d_y} {d_m} {d_r}");

    let (dx, dgamma, dbeta) =
        kernels::group_norm_bwd(&gpu, &dy, &x, &gamma, &mean, &rstd, n, c, h, wd, groups)
            .expect("gn bwd");
    let (dx_ref, dg_ref, db_ref) = gn_bwd_ref(&dy, &x, &gamma, n, c, h, wd, groups, eps);
    let (d_dx, d_dg, d_db) = (max_diff(&dx, &dx_ref), max_diff(&dgamma, &dg_ref), max_diff(&dbeta, &db_ref));
    println!("groupnorm bwd: dx {d_dx:.2e}  dgamma {d_dg:.2e}  dbeta {d_db:.2e}");
    assert!(d_dx < 1e-4 && d_dg < 1e-4 && d_db < 1e-4, "groupnorm bwd diffs {d_dx} {d_dg} {d_db}");

    // ---- finite differences on L = sum(dy * y) for dX and dGamma ----
    let loss = |xx: &[f32], gg: &[f32]| -> f64 {
        let (yy, _, _) = gn_fwd_ref(xx, gg, &beta, n, c, h, wd, groups, eps);
        yy.iter().zip(&dy).map(|(a, d)| *a as f64 * *d as f64).sum()
    };
    let step = 1e-2f32;
    for &i in &[0usize, 17, 40] {
        let mut xp = x.clone();
        xp[i] += step;
        let mut xm = x.clone();
        xm[i] -= step;
        let num = (loss(&xp, &gamma) - loss(&xm, &gamma)) / (2.0 * step as f64);
        assert!((num - dx[i] as f64).abs() < 5e-3, "gn dX[{i}]: numeric {num} vs {}", dx[i]);
    }
    for &i in &[0usize, 1, 3] {
        let mut gp = gamma.clone();
        gp[i] += step;
        let mut gm = gamma.clone();
        gm[i] -= step;
        let num = (loss(&x, &gp) - loss(&x, &gm)) / (2.0 * step as f64);
        assert!((num - dgamma[i] as f64).abs() < 5e-3, "gn dgamma[{i}]: numeric {num} vs {}", dgamma[i]);
    }
    println!("groupnorm finite-difference check ok");
}

// ---------------------------------------------------------------- m8 helpers

fn attn_ref(q: &[f32], k: &[f32], v: &[f32], bh: usize, n: usize, d: usize) -> Vec<f32> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut out = vec![0f32; bh * n * d];
    for h in 0..bh {
        for i in 0..n {
            let mut s = vec![0f32; n];
            for j in 0..n {
                let mut dot = 0f32;
                for e in 0..d {
                    dot += q[(h * n + i) * d + e] * k[(h * n + j) * d + e];
                }
                s[j] = dot * scale;
            }
            let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for j in 0..n {
                s[j] = (s[j] - m).exp();
                sum += s[j];
            }
            for j in 0..n {
                s[j] /= sum;
            }
            for e in 0..d {
                let mut acc = 0f32;
                for j in 0..n {
                    acc += s[j] * v[(h * n + j) * d + e];
                }
                out[(h * n + i) * d + e] = acc;
            }
        }
    }
    out
}

fn attn_bwd_ref(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    bh: usize,
    n: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0f32 / (d as f32).sqrt();
    let mut dq = vec![0f32; bh * n * d];
    let mut dk = vec![0f32; bh * n * d];
    let mut dv = vec![0f32; bh * n * d];
    for h in 0..bh {
        for i in 0..n {
            let mut p = vec![0f32; n];
            for j in 0..n {
                let mut dot = 0f32;
                for e in 0..d {
                    dot += q[(h * n + i) * d + e] * k[(h * n + j) * d + e];
                }
                p[j] = dot * scale;
            }
            let m = p.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for j in 0..n {
                p[j] = (p[j] - m).exp();
                sum += p[j];
            }
            for j in 0..n {
                p[j] /= sum;
            }
            let mut dp = vec![0f32; n];
            for j in 0..n {
                let mut acc = 0f32;
                for e in 0..d {
                    acc += dout[(h * n + i) * d + e] * v[(h * n + j) * d + e];
                }
                dp[j] = acc;
            }
            let rowsum: f32 = (0..n).map(|j| p[j] * dp[j]).sum();
            let ds: Vec<f32> = (0..n).map(|j| p[j] * (dp[j] - rowsum)).collect();
            for e in 0..d {
                let mut acc = 0f32;
                for j in 0..n {
                    acc += ds[j] * k[(h * n + j) * d + e];
                }
                dq[(h * n + i) * d + e] = acc * scale;
            }
            for j in 0..n {
                for e in 0..d {
                    dk[(h * n + j) * d + e] += scale * ds[j] * q[(h * n + i) * d + e];
                    dv[(h * n + j) * d + e] += p[j] * dout[(h * n + i) * d + e];
                }
            }
        }
    }
    (dq, dk, dv)
}

#[test]
fn m8_attention_forward_and_backward() {
    announce();
    let Some(gpu) = gpu_or_skip("m8") else { return };

    let (bh, n, d) = (2usize, 8usize, 4usize);
    let q: Vec<f32> = (0..bh * n * d).map(|i| ((i % 17) as f32 - 8.0) * 0.1).collect();
    let k: Vec<f32> = (0..bh * n * d).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
    let v: Vec<f32> = (0..bh * n * d).map(|i| ((i % 11) as f32 - 5.0) * 0.1).collect();
    let dout: Vec<f32> = (0..bh * n * d).map(|i| ((i % 7) as f32 - 3.0) * 0.1).collect();

    let out = kernels::attention_fwd(&gpu, &q, &k, &v, bh, n, d).expect("attn fwd failed");
    let out_ref = attn_ref(&q, &k, &v, bh, n, d);
    let d_fwd = max_diff(&out, &out_ref);
    println!("attention fwd (bh{bh} n{n} d{d}): max diff {d_fwd:.2e}");
    assert!(d_fwd < 1e-5, "attention fwd max diff {d_fwd}");

    let (dq, dk, dv) = kernels::attention_bwd(&gpu, &q, &k, &v, &dout, bh, n, d).expect("attn bwd");
    let (dq_ref, dk_ref, dv_ref) = attn_bwd_ref(&q, &k, &v, &dout, bh, n, d);
    let (d_dq, d_dk, d_dv) = (max_diff(&dq, &dq_ref), max_diff(&dk, &dk_ref), max_diff(&dv, &dv_ref));
    println!("attention bwd: dQ {d_dq:.2e}  dK {d_dk:.2e}  dV {d_dv:.2e}");
    assert!(d_dq < 1e-4 && d_dk < 1e-4 && d_dv < 1e-4, "attention bwd diffs {d_dq} {d_dk} {d_dv}");

    // finite differences on L = sum(dout * out)
    let loss = |qq: &[f32], kk: &[f32], vv: &[f32]| -> f64 {
        let o = attn_ref(qq, kk, vv, bh, n, d);
        o.iter().zip(&dout).map(|(a, b)| *a as f64 * *b as f64).sum()
    };
    let step = 1e-2f32;
    for &i in &[0usize, 9, 40] {
        let mut qp = q.clone();
        qp[i] += step;
        let mut qm = q.clone();
        qm[i] -= step;
        let num = (loss(&qp, &k, &v) - loss(&qm, &k, &v)) / (2.0 * step as f64);
        assert!((num - dq[i] as f64).abs() < 5e-3, "dQ[{i}]: numeric {num} vs {}", dq[i]);

        let mut kp = k.clone();
        kp[i] += step;
        let mut km = k.clone();
        km[i] -= step;
        let num = (loss(&q, &kp, &v) - loss(&q, &km, &v)) / (2.0 * step as f64);
        assert!((num - dk[i] as f64).abs() < 5e-3, "dK[{i}]: numeric {num} vs {}", dk[i]);

        let mut vp = v.clone();
        vp[i] += step;
        let mut vm = v.clone();
        vm[i] -= step;
        let num = (loss(&q, &k, &vp) - loss(&q, &k, &vm)) / (2.0 * step as f64);
        assert!((num - dv[i] as f64).abs() < 5e-3, "dV[{i}]: numeric {num} vs {}", dv[i]);
    }
    println!("attention finite-difference check ok");
}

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

// ---------------------------------------------------------------- NHWC conv parity

#[test]
fn conv_nhwc_matches_nchw() {
    announce();
    let Some(gpu) = gpu_or_skip("conv_nhwc") else { return };

    // ragged shapes on purpose: n > 1, wd not a multiple of 32, cin != cout
    let (n, c, h, wd, oc) = (2usize, 5usize, 9usize, 11usize, 7usize);
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let w: Vec<f32> = (0..oc * c * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
    let b: Vec<f32> = (0..oc).map(|i| i as f32 * 0.01).collect();
    let dy: Vec<f32> = (0..n * oc * h * wd).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();

    let x_nhwc = kernels::nchw_to_nhwc(&x, n, c, h, wd);
    let wt = kernels::transpose_conv_weight(&w, c, oc);

    let y_ref = kernels::conv2d_fwd(&gpu, &x, &w, &b, n, c, h, wd, oc).expect("nchw fwd");
    let y = kernels::conv3_nhwc_fwd(&gpu, &x_nhwc, &wt, &b, n, h, wd, c, oc).expect("nhwc fwd");
    let y = kernels::nhwc_to_nchw(&y, n, oc, h, wd);
    let d_fwd = max_diff(&y, &y_ref);
    println!("nhwc conv fwd (n{n} c{c} {h}x{wd} -> oc{oc}): max diff {d_fwd:.2e}");
    assert!(d_fwd < 1e-4, "nhwc fwd max diff {d_fwd}");

    let dy_nhwc = kernels::nchw_to_nhwc(&dy, n, oc, h, wd);
    let (dx_ref, dw_ref, db_ref) =
        kernels::conv2d_bwd(&gpu, &x, &w, &dy, n, c, h, wd, oc).expect("nchw bwd");
    let dx = kernels::conv3_nhwc_dx(&gpu, &dy_nhwc, &w, n, h, wd, c, oc).expect("nhwc dx");
    let dx = kernels::nhwc_to_nchw(&dx, n, c, h, wd);
    let dw = kernels::conv3_nhwc_dw(&gpu, &x_nhwc, &dy_nhwc, n, h, wd, c, oc).expect("nhwc dw");
    let db = kernels::conv3_nhwc_db(&gpu, &dy_nhwc, n, h, wd, oc).expect("nhwc db");
    let (d_dx, d_dw, d_db) =
        (max_diff(&dx, &dx_ref), max_diff(&dw, &dw_ref), max_diff(&db, &db_ref));
    println!("nhwc conv bwd: dX {d_dx:.2e}  dW {d_dw:.2e}  dB {d_db:.2e}");
    assert!(d_dx < 1e-4, "nhwc dX max diff {d_dx}");
    assert!(d_dw < 1e-4, "nhwc dW max diff {d_dw}");
    assert!(d_db < 1e-4, "nhwc dB max diff {d_db}");
}

// ---------------------------------------------------------------- NHWC op parity

#[test]
fn nhwc_ops_match_nchw() {
    announce();
    let Some(gpu) = gpu_or_skip("nhwc_ops") else { return };

    // ---- fused groupnorm + silu ----
    let (n, c, h, wd, groups) = (2usize, 8usize, 4usize, 5usize, 4usize);
    let hw = h * wd;
    let x: Vec<f32> = (0..n * c * hw).map(|i| ((i % 23) as f32 - 11.0) * 0.05).collect();
    let dy: Vec<f32> = (0..n * c * hw).map(|i| ((i % 17) as f32 - 8.0) * 0.04).collect();
    let gamma: Vec<f32> = (0..c).map(|i| 0.8 + 0.05 * i as f32).collect();
    let beta: Vec<f32> = (0..c).map(|i| -0.3 + 0.07 * i as f32).collect();
    let x_n = kernels::nchw_to_nhwc(&x, n, c, h, wd);
    let dy_n = kernels::nchw_to_nhwc(&dy, n, c, h, wd);

    let (y_ref, mean_ref, rstd_ref) =
        kernels::group_norm_silu_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, groups, 1e-5)
            .expect("gn fwd");
    let (y, mean, rstd) =
        kernels::gn_silu_nhwc_fwd(&gpu, &x_n, &gamma, &beta, n, c, hw, groups, 1e-5, true)
            .expect("gn nhwc fwd");
    let y = kernels::nhwc_to_nchw(&y, n, c, h, wd);
    let (d_y, d_m, d_r) = (max_diff(&y, &y_ref), max_diff(&mean, &mean_ref), max_diff(&rstd, &rstd_ref));
    println!("nhwc gn+silu fwd: y {d_y:.2e}  mean {d_m:.2e}  rstd {d_r:.2e}");
    assert!(d_y < 1e-5 && d_m < 1e-6 && d_r < 1e-5, "gn nhwc fwd {d_y} {d_m} {d_r}");

    let (dx_ref, dg_ref, db_ref) =
        kernels::group_norm_silu_bwd(&gpu, &dy, &x, &gamma, &beta, &mean_ref, &rstd_ref, n, c, h, wd, groups)
            .expect("gn bwd");
    let (dx, dg, db) =
        kernels::gn_silu_nhwc_bwd(&gpu, &dy_n, &x_n, &gamma, &beta, &mean, &rstd, n, c, hw, groups, true)
        .expect("gn nhwc bwd");
    let dx = kernels::nhwc_to_nchw(&dx, n, c, h, wd);
    let (d_dx, d_dg, d_db) = (max_diff(&dx, &dx_ref), max_diff(&dg, &dg_ref), max_diff(&db, &db_ref));
    println!("nhwc gn+silu bwd: dx {d_dx:.2e}  dgamma {d_dg:.2e}  dbeta {d_db:.2e}");
    assert!(d_dx < 1e-5 && d_dg < 1e-5 && d_db < 1e-6, "gn nhwc bwd {d_dx} {d_dg} {d_db}");

    // ---- 1x1 conv ----
    let (cin, cout, p) = (6usize, 5usize, 30usize);
    let x1: Vec<f32> = (0..p * cin).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
    let w1: Vec<f32> = (0..cout * cin).map(|i| ((i % 7) as f32 - 3.0) * 0.03).collect();
    let b1: Vec<f32> = (0..cout).map(|i| i as f32 * 0.02).collect();
    let dy1: Vec<f32> = (0..p * cout).map(|i| ((i % 5) as f32 - 2.0) * 0.04).collect();

    // x1/dy1 are channels-last (p, c); the NCHW kernels want (1, c, p)
    let x1_nchw = kernels::nhwc_to_nchw(&x1, 1, cin, 1, p);
    let dy1_nchw = kernels::nhwc_to_nchw(&dy1, 1, cout, 1, p);
    let y1_ref = kernels::conv1x1(&gpu, &x1_nchw, &w1, &b1, 1, cin, p, cout).expect("conv1x1");
    let wt = kernels::transpose_conv1x1_weight(&w1, cin, cout);
    let y1 = kernels::conv1x1_nhwc_fwd(&gpu, &x1, &wt, &b1, p, cin, cout).expect("conv1x1 nhwc");
    let y1 = kernels::nhwc_to_nchw(&y1, 1, cout, 1, p);
    let d_y1 = max_diff(&y1, &y1_ref);
    println!("nhwc conv1x1 fwd: max diff {d_y1:.2e}");
    assert!(d_y1 < 1e-5, "conv1x1 nhwc fwd {d_y1}");

    let (dx1_ref, dw1_ref, db1_ref) =
        kernels::conv1x1_bwd(&gpu, &x1_nchw, &w1, &dy1_nchw, 1, cin, p, cout).expect("conv1x1 bwd");
    let dx1 = kernels::conv1x1_nhwc_dx(&gpu, &dy1, &w1, p, cin, cout).expect("conv1x1 nhwc dx");
    let dx1 = kernels::nhwc_to_nchw(&dx1, 1, cin, 1, p);
    let dw1 = kernels::conv1x1_nhwc_dw(&gpu, &x1, &dy1, p, cin, cout).expect("conv1x1 nhwc dw");
    let (d_dx1, d_dw1) = (max_diff(&dx1, &dx1_ref), max_diff(&dw1, &dw1_ref));
    println!("nhwc conv1x1 bwd: dX {d_dx1:.2e}  dW {d_dw1:.2e}");
    assert!(d_dx1 < 1e-5 && d_dw1 < 1e-5, "conv1x1 nhwc bwd {d_dx1} {d_dw1}");
    let _ = db1_ref;

    // ---- concat / slice / upsample / permutes ----
    let (ca, cb, nn, hwn) = (3usize, 5usize, 2usize, 6usize);
    let a: Vec<f32> = (0..nn * hwn * ca).map(|i| i as f32 * 0.01).collect();
    let b: Vec<f32> = (0..nn * hwn * cb).map(|i| i as f32 * 0.02).collect();
    let cat = kernels::concat_ch_nhwc(&gpu, &a, ca, &b, cb, nn, hwn).expect("concat");
    let mut cat_ref = vec![0f32; nn * hwn * (ca + cb)];
    for px in 0..nn * hwn {
        for ch in 0..ca + cb {
            cat_ref[px * (ca + cb) + ch] = if ch < ca {
                a[px * ca + ch]
            } else {
                b[px * cb + ch - ca]
            };
        }
    }
    assert_eq!(max_diff(&cat, &cat_ref), 0.0);
    let sl = kernels::slice_ch_nhwc(&gpu, &cat, nn, hwn, ca + cb, ca, cb).expect("slice");
    let mut sl_ref = vec![0f32; nn * hwn * cb];
    for px in 0..nn * hwn {
        for ch in 0..cb {
            sl_ref[px * cb + ch] = cat[px * (ca + cb) + ca + ch];
        }
    }
    assert_eq!(max_diff(&sl, &sl_ref), 0.0);
    let _ = b;

    let (un, uc, uh, uw) = (1usize, 2usize, 3usize, 4usize);
    let ux: Vec<f32> = (0..un * uh * uw * uc).map(|i| i as f32 * 0.1).collect();
    let uy = kernels::upsample2x_nhwc(&gpu, &ux, un, uc, uh, uw).expect("upsample");
    let mut uy_ref = vec![0f32; un * 4 * uh * uw * uc];
    for b_ in 0..un {
        for y in 0..uh * 2 {
            for xx in 0..uw * 2 {
                for ch in 0..uc {
                    let src = ((b_ * uh + y / 2) * uw + xx / 2) * uc + ch;
                    let dst = ((b_ * uh * 2 + y) * uw * 2 + xx) * uc + ch;
                    uy_ref[dst] = ux[src];
                }
            }
        }
    }
    assert_eq!(max_diff(&uy, &uy_ref), 0.0);
    let udx = kernels::upsample2x_bwd_nhwc(&gpu, &uy, un, uc, uh, uw).expect("upsample bwd");
    // each input pixel feeds 4 outputs, so the backward sums 4 copies
    let ux4: Vec<f32> = ux.iter().map(|v| v * 4.0).collect();
    assert_eq!(max_diff(&udx, &ux4), 0.0);

    let (bn, bhw, bc, bheads) = (2usize, 6usize, 8usize, 2usize);
    let bx: Vec<f32> = (0..bn * bhw * bc).map(|i| i as f32 * 0.01).collect();
    let t = kernels::nhwc_to_bhnd(&gpu, &bx, bn, bhw, bc, bheads).expect("to bhnd");
    let back = kernels::bhnd_to_nhwc(&gpu, &t, bn, bhw, bc, bheads).expect("from bhnd");
    assert_eq!(max_diff(&back, &bx), 0.0);
    println!("nhwc concat/slice/upsample/permute: exact");
}

// ---------------------------------------------------------------- NHWC stride-2 conv

#[test]
fn nhwc_s2_matches_nchw() {
    announce();
    let Some(gpu) = gpu_or_skip("nhwc_s2") else { return };

    let (n, c, h, wd, oc) = (2usize, 5usize, 10usize, 12usize, 7usize);
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
    let w: Vec<f32> = (0..oc * c * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
    let b: Vec<f32> = (0..oc).map(|i| i as f32 * 0.01).collect();
    let ho = h / 2;
    let wo = wd / 2;
    let dy: Vec<f32> = (0..n * oc * ho * wo).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();

    let x_n = kernels::nchw_to_nhwc(&x, n, c, h, wd);
    let wt = kernels::transpose_conv_weight(&w, c, oc);

    let y_ref = kernels::conv3x3_s2(&gpu, &x, &w, &b, n, c, h, wd, oc).expect("s2 fwd");
    let y = kernels::conv3x3_s2_nhwc_fwd(&gpu, &x_n, &wt, &b, n, h, wd, c, oc).expect("s2 nhwc fwd");
    let y = kernels::nhwc_to_nchw(&y, n, oc, ho, wo);
    let d_fwd = max_diff(&y, &y_ref);
    println!("nhwc s2 fwd (n{n} c{c} {h}x{wd} -> oc{oc}): max diff {d_fwd:.2e}");
    assert!(d_fwd < 1e-4, "s2 nhwc fwd {d_fwd}");

    let dy_n = kernels::nchw_to_nhwc(&dy, n, oc, ho, wo);
    let (dx_ref, dw_ref, db_ref) =
        kernels::conv3x3_s2_bwd(&gpu, &x, &w, &dy, n, c, h, wd, oc).expect("s2 bwd");
    let dx = kernels::conv3x3_s2_nhwc_dx(&gpu, &dy_n, &w, n, h, wd, c, oc).expect("s2 nhwc dx");
    let dx = kernels::nhwc_to_nchw(&dx, n, c, h, wd);
    let dw = kernels::conv3x3_s2_nhwc_dw(&gpu, &x_n, &dy_n, n, h, wd, c, oc).expect("s2 nhwc dw");
    let db = kernels::conv3_nhwc_db(&gpu, &dy_n, n, ho, wo, oc).expect("s2 nhwc db");
    let (d_dx, d_dw, d_db) = (max_diff(&dx, &dx_ref), max_diff(&dw, &dw_ref), max_diff(&db, &db_ref));
    println!("nhwc s2 bwd: dX {d_dx:.2e}  dW {d_dw:.2e}  dB {d_db:.2e}");
    assert!(d_dx < 1e-4 && d_dw < 1e-4 && d_db < 1e-5, "s2 nhwc bwd {d_dx} {d_dw} {d_db}");
}

// ---------------------------------------------------------------- NHWC conv, tf32 tensor cores

#[test]
fn conv_nhwc_tc_matches_fp32() {
    announce();
    let Some(gpu) = gpu_or_skip("conv nhwc tc") else { return };

    for (n, cin, h, wd, cout) in [
        (1usize, 8usize, 16usize, 16usize, 8usize),
        (2usize, 5usize, 9usize, 11usize, 7usize),
        (1usize, 16usize, 9usize, 11usize, 12usize),
    ] {
        let x: Vec<f32> = (0..n * cin * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w: Vec<f32> = (0..cout * cin * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
        let b: Vec<f32> = (0..cout).map(|i| i as f32 * 0.01).collect();
        let dy: Vec<f32> = (0..n * cout * h * wd).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();
        let x_n = kernels::nchw_to_nhwc(&x, n, cin, h, wd);
        let dy_n = kernels::nchw_to_nhwc(&dy, n, cout, h, wd);
        let wt = kernels::transpose_conv_weight(&w, cin, cout);

        let y32 = kernels::conv3_nhwc_fwd(&gpu, &x_n, &wt, &b, n, h, wd, cin, cout).expect("fwd fp32");
        let ytc = kernels::conv3_nhwc_fwd_tc(&gpu, &x_n, &wt, &b, n, h, wd, cin, cout).expect("fwd tc");
        let scale = y32.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let d_fwd = y32.iter().zip(&ytc).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max) / scale;

        let dx32 = kernels::conv3_nhwc_dx(&gpu, &dy_n, &w, n, h, wd, cin, cout).expect("dx fp32");
        let dxtc = kernels::conv3_nhwc_dx_tc(&gpu, &dy_n, &w, n, h, wd, cin, cout).expect("dx tc");
        let sc = dx32.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let d_dx = dx32.iter().zip(&dxtc).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max) / sc;

        let dw32 = kernels::conv3_nhwc_dw(&gpu, &x_n, &dy_n, n, h, wd, cin, cout).expect("dw fp32");
        let dwtc = kernels::conv3_nhwc_dw_tc(&gpu, &x_n, &dy_n, n, h, wd, cin, cout).expect("dw tc");
        let sw = dw32.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let d_dw = dw32.iter().zip(&dwtc).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max) / sw;

        println!("nhwc conv tc (n{n} c{cin} {h}x{wd} -> oc{cout}): fwd {d_fwd:.2e}  dX {d_dx:.2e}  dW {d_dw:.2e}");
        assert!(d_fwd < 2e-3, "nhwc conv tc fwd {d_fwd}");
        assert!(d_dx < 2e-3, "nhwc conv tc dX {d_dx}");
        assert!(d_dw < 2e-3, "nhwc conv tc dW {d_dw}");
    }
}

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

struct BinReader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> BinReader<'a> {
    fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap()) as usize;
        self.p += 4;
        v
    }
    fn f32s(&mut self) -> Vec<f32> {
        let n = self.u32();
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(f32::from_le_bytes(
                self.d[self.p + i * 4..self.p + i * 4 + 4].try_into().unwrap(),
            ));
        }
        self.p += n * 4;
        v
    }
}

#[test]
fn m12_training_step_parity() {
    announce();
    let Some(gpu) = gpu_or_skip("m12") else { return };

    let (m, _x0, _t0, _y0) =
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
    let weights = ffhq_diffusion_rs::unet::flatten_weights(&m);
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
fn fused_groupnorm_silu_matches_unfused() {
    let Some(gpu) = gpu_or_skip("fused gn+silu") else { return };

    let (n, c, h, wd, groups) = (2usize, 4usize, 4usize, 4usize, 2usize);
    let eps = 1e-5f32;
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
    let gamma: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.25).collect();
    let beta: Vec<f32> = (0..c).map(|i| (i as f32 - 1.5) * 0.1).collect();
    let dy: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();

    let (y_f, mean_f, rstd_f) =
        kernels::group_norm_silu_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, groups, eps).expect("fused fwd");
    let (y0, mean0, rstd0) =
        kernels::group_norm_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, groups, eps).expect("gn fwd");
    let y_silu = kernels::silu(&gpu, &y0).expect("silu");
    let d_fwd = max_diff(&y_f, &y_silu);
    let d_stats = max_diff(&mean_f, &mean0).max(max_diff(&rstd_f, &rstd0));
    println!("fused gn+silu fwd: max diff {d_fwd:.2e}  stats {d_stats:.2e}");
    assert!(d_fwd < 1e-6 && d_stats < 1e-6, "fused fwd diff {d_fwd} / {d_stats}");

    let (dx_f, dg_f, db_f) = kernels::group_norm_silu_bwd(
        &gpu, &dy, &x, &gamma, &beta, &mean_f, &rstd_f, n, c, h, wd, groups,
    )
    .expect("fused bwd");
    let d_silu = kernels::silu_bwd(&gpu, &y0, &dy).expect("silu bwd");
    let (dx0, dg0, db0) =
        kernels::group_norm_bwd(&gpu, &d_silu, &x, &gamma, &mean0, &rstd0, n, c, h, wd, groups)
            .expect("gn bwd");
    let (d_dx, d_dg, d_db) = (max_diff(&dx_f, &dx0), max_diff(&dg_f, &dg0), max_diff(&db_f, &db0));
    println!("fused gn+silu bwd: dx {d_dx:.2e}  dgamma {d_dg:.2e}  dbeta {d_db:.2e}");
    assert!(d_dx < 1e-5 && d_dg < 1e-5 && d_db < 1e-5, "fused bwd diffs {d_dx} {d_dg} {d_db}");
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
fn conv_tc_matches_conv_fp32() {
    let Some(gpu) = gpu_or_skip("conv tc") else { return };

    for (n, cin, h, wd, cout) in [
        (1usize, 8usize, 16usize, 16usize, 8usize),
        (2usize, 3usize, 8usize, 8usize, 4usize),
        (1usize, 16usize, 9usize, 11usize, 12usize),
    ] {
        let x: Vec<f32> = (0..n * cin * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w: Vec<f32> = (0..cout * cin * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
        let b: Vec<f32> = (0..cout).map(|i| i as f32 * 0.01).collect();

        let y = kernels::conv2d_fwd(&gpu, &x, &w, &b, n, cin, h, wd, cout).expect("conv fwd");
        let yt = kernels::conv2d_fwd_tc(&gpu, &x, &w, &b, n, cin, h, wd, cout).expect("conv tc");
        let scale = y.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
        let worst = y.iter().zip(&yt).map(|(a, c)| (a - c).abs()).fold(0f32, f32::max) / scale;
        println!("conv tc (n{n} c{cin} {h}x{wd} -> oc{cout}): worst rel diff {worst:.2e}");
        assert!(worst < 2e-3, "conv tc relative diff {worst}");
    }
}

#[test]
fn conv_tc_backward_matches_fp32() {
    let Some(gpu) = gpu_or_skip("conv tc bwd") else { return };

    for (n, cin, h, wd, cout) in [
        (1usize, 8usize, 16usize, 16usize, 8usize),
        (2usize, 3usize, 8usize, 8usize, 4usize),
        (1usize, 16usize, 9usize, 11usize, 12usize),
    ] {
        let x: Vec<f32> = (0..n * cin * h * wd).map(|i| ((i % 19) as f32 - 9.0) * 0.05).collect();
        let w: Vec<f32> = (0..cout * cin * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.03).collect();
        let dy: Vec<f32> = (0..n * cout * h * wd).map(|i| ((i % 7) as f32 - 3.0) * 0.04).collect();

        let (dx0, dw0, db0) = kernels::conv2d_bwd(&gpu, &x, &w, &dy, n, cin, h, wd, cout).expect("fp32 bwd");
        let (dx1, dw1, db1) =
            kernels::conv2d_bwd_tc(&gpu, &x, &w, &dy, n, cin, h, wd, cout).expect("tc bwd");

        let rel = |a: &[f32], b: &[f32]| -> f32 {
            let scale = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
            a.iter().zip(b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max) / scale
        };
        let (r_dx, r_dw, r_db) = (rel(&dx0, &dx1), rel(&dw0, &dw1), rel(&db0, &db1));
        println!("conv tc bwd (n{n} c{cin} {h}x{wd} -> oc{cout}): dX {r_dx:.2e}  dW {r_dw:.2e}  dB {r_db:.2e}");
        assert!(r_dx < 2e-3 && r_dw < 2e-3 && r_db < 2e-3, "conv tc bwd rel {r_dx} {r_dw} {r_db}");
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
