//! m8: attention forward/backward against a CPU reference + finite differences.

mod common;

use ffhq_diffusion_rs::kernels;

use common::*;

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
