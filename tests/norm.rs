//! m7: group norm + SiLU forward/backward against a CPU reference.

mod common;

use ffhq_diffusion_rs::kernels;

use common::*;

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
