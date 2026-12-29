//! m6: 3x3 conv forward/backward against a CPU reference + finite differences.

mod common;

use ffhq_diffusion_rs::kernels;

use common::*;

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
