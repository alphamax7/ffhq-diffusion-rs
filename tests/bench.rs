//! Timing harness for the real FFHQ-64 UNet shape.
//!
//!     cargo test --release --test bench -- --ignored --nocapture
//!
//! Everything is `#[ignore]` so a plain `cargo test` stays fast. The numbers are
//! wall-clock per call including the upload/download round trip that every kernel
//! wrapper still does — that is the cost we are trying to see.

use std::time::Instant;

use ffhq_diffusion_rs::gpu::{self, Buffer, Gpu};
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

/// ms per call: one warm-up (the first call also JIT-compiles the module), then
/// three timed rounds of `reps` calls each, reporting the fastest round. The
/// GPU clocks wander by 30-50% between runs, so the minimum is the stable number.
fn bench<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        if ms < best {
            best = ms;
        }
    }
    best
}

/// ms of the fastest of three runs, plus the last value produced.

/// Like `bench`, but waits for the GPU after each call: a kernel launch is asynchronous,
/// so timing the launch alone measures the host call (~10 us), not the kernel.
fn bench_sync<F: FnMut()>(gpu: &Gpu, reps: usize, mut f: F) -> f64 {
    f();
    gpu.synchronize().unwrap();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        for _ in 0..reps {
            f();
            gpu.synchronize().unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        if ms < best {
            best = ms;
        }
    }
    best
}

fn best3<T, F: FnMut() -> T>(mut f: F) -> (f64, T) {
    let mut last = f();
    let mut best = f64::INFINITY;
    for _ in 0..3 {
        let t0 = Instant::now();
        last = f();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
        }
    }
    (best, last)
}

#[test]
#[ignore]
fn bench_ops() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");

    // conv3x3, 64 -> 64 channels at 64x64 (one of the heavy ops in the UNet)
    let (n, c, h, wd, oc) = (1usize, 64usize, 64usize, 64usize, 64usize);
    let x: Vec<f32> = (0..n * c * h * wd).map(|i| ((i % 17) as f32 - 8.0) * 0.01).collect();
    let w: Vec<f32> = (0..oc * c * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.001).collect();
    let b = vec![0.0f32; oc];
    let dy: Vec<f32> = (0..n * oc * h * wd).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();

    let ms = bench(3, || {
        kernels::conv2d_fwd(&gpu, &x, &w, &b, n, c, h, wd, oc).unwrap();
    });
    println!("bench  conv3x3 fwd   64ch 64x64      {ms:8.2} ms");

    let ms = bench(3, || {
        kernels::conv2d_fwd_tc(&gpu, &x, &w, &b, n, c, h, wd, oc).unwrap();
    });
    println!("bench  conv3x3 fwd TC 64ch 64x64     {ms:8.2} ms");

    let ms = bench(3, || {
        kernels::conv2d_bwd(&gpu, &x, &w, &dy, n, c, h, wd, oc).unwrap();
    });
    println!("bench  conv3x3 bwd   64ch 64x64      {ms:8.2} ms");

    let ms = bench(3, || {
        kernels::conv2d_bwd_tc(&gpu, &x, &w, &dy, n, c, h, wd, oc).unwrap();
    });
    println!("bench  conv3x3 bwd TC 64ch 64x64     {ms:8.2} ms");

    // NHWC implicit-GEMM conv at the same shape
    let x_nhwc = kernels::nchw_to_nhwc(&x, n, c, h, wd);
    let wt = kernels::transpose_conv_weight(&w, c, oc);
    let ms = bench(3, || {
        kernels::conv3_nhwc_fwd(&gpu, &x_nhwc, &wt, &b, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc fwd 64ch 64x64   {ms:8.2} ms");
    let dy_nhwc = kernels::nchw_to_nhwc(&dy, n, oc, h, wd);
    let ms = bench(3, || {
        kernels::conv3_nhwc_dx(&gpu, &dy_nhwc, &w, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc dX  64ch 64x64   {ms:8.2} ms");
    let ms = bench(3, || {
        kernels::conv3_nhwc_dw(&gpu, &x_nhwc, &dy_nhwc, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc dW  64ch 64x64   {ms:8.2} ms");
    let ms = bench(3, || {
        kernels::conv3_nhwc_db(&gpu, &dy_nhwc, n, h, wd, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc dB  64ch 64x64   {ms:8.2} ms");

    // tf32 tensor-core implicit GEMM at the same shape
    let ms = bench(3, || {
        kernels::conv3_nhwc_fwd_tc(&gpu, &x_nhwc, &wt, &b, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc fwd TC 64ch 64x64 {ms:8.2} ms");
    let ms = bench(3, || {
        kernels::conv3_nhwc_dx_tc(&gpu, &dy_nhwc, &w, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc dX  TC 64ch 64x64 {ms:8.2} ms");
    let ms = bench(3, || {
        kernels::conv3_nhwc_dw_tc(&gpu, &x_nhwc, &dy_nhwc, n, h, wd, c, oc).unwrap();
    });
    println!("bench  conv3x3 nhwc dW  TC 64ch 64x64 {ms:8.2} ms");

    // The lines above call the host wrappers (upload + launch + download). The ones below
    // time the kernels alone on device buffers, so they are the fair comparison.
    let u_wino = kernels::wino_weight_host(&w, c, oc);
    let bx_nhwc = Buffer::from_slice(&gpu, &x_nhwc).unwrap();
    let bwt = Buffer::from_slice(&gpu, &wt).unwrap();
    let bu_wino = Buffer::from_slice(&gpu, &u_wino).unwrap();
    let bb_wino = Buffer::from_slice(&gpu, &b).unwrap();
    let by_wino = Buffer::zeros(&gpu, n * h * wd * oc).unwrap();
    let bdy_nhwc = Buffer::from_slice(&gpu, &dy_nhwc).unwrap();
    let bw = Buffer::from_slice(&gpu, &w).unwrap();
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_fwd_tc_raw(
            &gpu, bx_nhwc.ptr(), bwt.ptr(), bb_wino.ptr(), by_wino.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
    });
    println!("bench  conv3x3 nhwc fwd TCraw 64ch 64x64   {ms:8.2} ms");
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_fwd_tc_db_raw(
            &gpu, bx_nhwc.ptr(), bwt.ptr(), bb_wino.ptr(), by_wino.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
    });
    println!("bench  conv3x3 nhwc fwd TCdb 64ch 64x64    {ms:8.2} ms");
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_dx_tc_raw(&gpu, bdy_nhwc.ptr(), bw.ptr(), by_wino.ptr(), n, h, wd, c, oc)
            .unwrap();
    });
    println!("bench  conv3x3 nhwc dX TCraw 64ch 64x64   {ms:8.2} ms");
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_fwd_wino_raw(
            &gpu, bx_nhwc.ptr(), bu_wino.ptr(), bb_wino.ptr(), by_wino.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
    });
    println!("bench  conv3x3 nhwc fwd WINO 64ch 64x64 {ms:8.2} ms");
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_fwd_wino_fused_raw(
            &gpu, bx_nhwc.ptr(), bu_wino.ptr(), bb_wino.ptr(), by_wino.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
    });
    println!("bench  conv3x3 nhwc fwd WINO-F 64ch 64x64 {ms:8.2} ms");
    let ms = bench_sync(&gpu, 3, || {
        kernels::conv3_nhwc_fwd_f16_raw(
            &gpu, bx_nhwc.ptr(), bu_wino.ptr(), bb_wino.ptr(), by_wino.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
    });
    println!("bench  conv3x3 nhwc fwd F16raw 64ch 64x64 {ms:8.2} ms");

    let gamma = vec![1.0f32; c];
    let beta = vec![0.0f32; c];
    let ms = bench(3, || {
        kernels::group_norm_silu_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, 8, 1e-5).unwrap();
    });
    println!("bench  gn+silu fwd   64ch 64x64      {ms:8.2} ms");

    let (y, mean, rstd) =
        kernels::group_norm_silu_fwd(&gpu, &x, &gamma, &beta, n, c, h, wd, 8, 1e-5).unwrap();
    let ms = bench(3, || {
        kernels::group_norm_silu_bwd(&gpu, &dy, &x, &gamma, &beta, &mean, &rstd, n, c, h, wd, 8)
            .unwrap();
    });
    println!("bench  gn+silu bwd   64ch 64x64      {ms:8.2} ms");
    drop(y);

    // attention at 16x16 tokens, 128 channels, 4 heads -> d = 32
    let (bh, nt, d) = (1usize, 256usize, 32usize);
    let q: Vec<f32> = (0..bh * nt * d).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let ms = bench(3, || {
        kernels::attention_fwd(&gpu, &q, &q, &q, bh, nt, d).unwrap();
    });
    println!("bench  attention fwd 256 tok d=32    {ms:8.2} ms");
    let ms = bench(3, || {
        kernels::attention_bwd(&gpu, &q, &q, &q, &q, bh, nt, d).unwrap();
    });
    println!("bench  attention bwd 256 tok d=32    {ms:8.2} ms");

    // AdamW on the full parameter count
    let params = 14_148_547usize;
    let mut p: Vec<f32> = (0..params).map(|i| (i % 101) as f32 * 1e-3).collect();
    let g: Vec<f32> = (0..params).map(|i| (i % 37) as f32 * 1e-5).collect();
    let mut m = vec![0f32; params];
    let mut v = vec![0f32; params];
    let ms = bench(2, || {
        kernels::adamw_step(&gpu, &mut p, &g, &mut m, &mut v, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1)
            .unwrap();
    });
    println!("bench  adamw 14.1M params            {ms:8.2} ms");

    // the trainer's path: device buffers, no round trips (half the params to stay in the pool)
    let rp = 7_000_000usize;
    let dp = gpu.alloc(rp).unwrap();
    let dg = gpu.alloc(rp).unwrap();
    let dm = gpu.alloc(rp).unwrap();
    let dv = gpu.alloc(rp).unwrap();
    let ms = bench_sync(&gpu, 3, || {
        kernels::adamw_step_raw(&gpu, dp.ptr(), dg.ptr(), dm.ptr(), dv.ptr(), rp, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1)
            .unwrap();
    });
    println!("bench  adamw raw 7.0M (device)       {ms:8.2} ms");
}

#[test]
#[ignore]
fn bench_unet_64() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");

    let mut m = unet::random_unet(unet::ffhq64_config(), 0x1234_5678_9abc_def0);
    let n_params: usize = unet::flatten_weights(&mut m).iter().map(|t| t.len()).sum();
    println!("bench  unet 64x64 params             {n_params} (torch: 14148547)");

    let x: Vec<f32> = (0..3 * 64 * 64).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();

    let (ms, out) = best3(|| unet::forward(&gpu, &m, &x, 500.0, false).expect("forward failed"));
    println!("bench  unet fwd  n=1 64x64           {ms:8.2} ms  ({} out values)", out.len());

    let mut wc = unet::WeightCache::new();
    let (ms, (out, cache)) = best3(|| {
        unet::forward_with_cache(&gpu, &m, &x, 500.0, false, &mut wc).expect("forward failed")
    });
    println!("bench  unet fwd+cache n=1 64x64      {ms:8.2} ms");

    let d_out: Vec<f32> = out.iter().map(|v| *v * 0.01).collect();
    let (ms, grads) = best3(|| {
        unet::backward(&gpu, &m, &cache, &d_out, false, &mut wc).expect("backward failed")
    });
    let n_grads: usize = grads.flatten().iter().map(|t| t.len()).sum();
    println!("bench  unet bwd  n=1 64x64           {ms:8.2} ms  ({n_grads} grad values)");

    // ---- the tensor-core path (3x3 convs on tf32 mma) ----
    let (ms, out_tc) = best3(|| unet::forward(&gpu, &m, &x, 500.0, true).expect("forward tc failed"));
    println!("bench  unet fwd TC n=1 64x64         {ms:8.2} ms  ({} out values)", out_tc.len());

    let (ms, (out_tc, cache_tc)) = best3(|| {
        unet::forward_with_cache(&gpu, &m, &x, 500.0, true, &mut wc).expect("forward tc failed")
    });
    println!("bench  unet fwd+cache TC n=1 64x64   {ms:8.2} ms");

    let d_out_tc: Vec<f32> = out_tc.iter().map(|v| *v * 0.01).collect();
    let (ms, grads_tc) = best3(|| {
        unet::backward(&gpu, &m, &cache_tc, &d_out_tc, true, &mut wc).expect("backward tc failed")
    });
    let n_grads_tc: usize = grads_tc.flatten().iter().map(|t| t.len()).sum();
    println!("bench  unet bwd TC n=1 64x64         {ms:8.2} ms  ({n_grads_tc} grad values)");
}

/// Bisect helper for the NaN: attention at the real UNet shapes against a CPU
/// reference, then the real-config forward at batch 1 and 2.
///     cargo test --release --test bench -- --ignored --nocapture diag_shapes
#[test]
#[ignore]
fn diag_shapes() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required");

    for (bh, n, d) in [(32usize, 256usize, 32usize), (32, 64, 64), (2, 8, 4)] {
        let q: Vec<f32> = (0..bh * n * d).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let k: Vec<f32> = (0..bh * n * d).map(|i| ((i % 11) as f32 - 5.0) * 0.05).collect();
        let v: Vec<f32> = (0..bh * n * d).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let out = kernels::attention_fwd(&gpu, &q, &k, &v, bh, n, d).expect("attn");
        let bad = out.iter().filter(|x| !x.is_finite()).count();
        // cpu reference for head 0
        let scale = 1.0f32 / (d as f32).sqrt();
        let mut ref0 = vec![0f32; n * d];
        for i in 0..n {
            let mut s = vec![0f32; n];
            for j in 0..n {
                let mut dot = 0f32;
                for e in 0..d {
                    dot += q[i * d + e] * k[j * d + e];
                }
                s[j] = dot * scale;
            }
            let mx = s.iter().cloned().fold(f32::MIN, f32::max);
            let mut sum = 0f32;
            for sj in s.iter_mut() {
                *sj = (*sj - mx).exp();
                sum += *sj;
            }
            for sj in s.iter_mut() {
                *sj /= sum;
            }
            for e in 0..d {
                let mut acc = 0f32;
                for j in 0..n {
                    acc += s[j] * v[j * d + e];
                }
                ref0[i * d + e] = acc;
            }
        }
        let mut worst = 0f32;
        for i in 0..n * d {
            worst = worst.max((out[i] - ref0[i]).abs());
        }
        println!("diag attn bh={bh} n={n} d={d}: non-finite {bad}, head0 max diff {worst:.2e}");
    }

    let m = unet::random_unet(unet::ffhq64_config(), 0x1234_5678_9abc_def0);
    let mut wc = unet::WeightCache::new();
    for n in [1usize, 2] {
        let x: Vec<f32> = (0..n * 3 * 64 * 64).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let (out, _c) = unet::forward_with_cache(&gpu, &m, &x, 500.0, false, &mut wc).expect("fwd");
        let bad = out.iter().filter(|v| !v.is_finite()).count();
        println!("diag fwd fp32 n={n}: non-finite {bad}/{}", out.len());
    }
}

/// Every combination of the optimisation switches, timed on the real UNet shape.
///
///     cargo test --release --test bench -- --ignored --nocapture --test-threads=1 bench_sweep
///
/// Switches: tensor cores on/off and the Winograd forward mode (off / fused / two-pass).
/// The trainer's `--tc`, `--no-tc`, `--wino`, `--wino2`, `--no-wino` flags map to the same
/// settings.
#[test]
#[ignore]
fn bench_sweep() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");
    let m = unet::random_unet(unet::ffhq64_config(), 0x1234_5678_9abc_def0);
    let x: Vec<f32> = (0..3 * 64 * 64).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();

    let combos: [(&str, bool, u8, bool); 5] = [
        ("fp32", false, 0, false),
        ("tc", true, 0, false),
        ("tc+f16", true, 0, true),
        ("tc+wino", true, 1, false),
        ("tc+wino2", true, 2, false),
    ];

    let mut rows: Vec<(String, f64, f64)> = Vec::new();
    for (name, tc, wino, f16) in combos {
        unet::set_wino_mode(wino);
        unet::set_f16_mode(f16);
        let mut wc = unet::WeightCache::new();
        // warm the pool and the weight cache once before timing
        unet::forward_with_cache(&gpu, &m, &x, 500.0, tc, &mut wc).expect("forward");

        let (fms, (out, cache)) = best3(|| {
            unet::forward_with_cache(&gpu, &m, &x, 500.0, tc, &mut wc).expect("forward")
        });
        let d_out: Vec<f32> = out.iter().map(|v| *v * 0.01).collect();
        let (bms, _g) = best3(|| {
            unet::backward(&gpu, &m, &cache, &d_out, tc, &mut wc).expect("backward")
        });
        println!(
            "sweep  {name:<10} fwd+cache {fms:8.2} ms   bwd {bms:8.2} ms   total {:8.2} ms",
            fms + bms
        );
        rows.push((name.to_string(), fms, bms));
    }

    rows.sort_by(|a, b| (a.1 + a.2).partial_cmp(&(b.1 + b.2)).unwrap());
    println!("sweep  ranking (fwd+cache + bwd):");
    for (name, f, b) in &rows {
        println!("sweep    {name:<10} {:8.2} ms", f + b);
    }
    println!("sweep  fastest: {} ({:.2} ms)", rows[0].0, rows[0].1 + rows[0].2);
    unet::set_wino_mode(0);
    unet::set_f16_mode(false);
}

/// f16 conv kernels vs the fp32 conv, op by op: catches a broken fragment layout or a
/// NaN source before the trainer.
#[test]
#[ignore]
fn diag_f16() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");
    // shapes and magnitudes the UNet actually uses: batch 8, 64/32/16/8 px, 3/64/128/256 ch
    let shapes: [(usize, usize, usize, usize, usize, f32); 6] = [
        (1, 16, 16, 64, 64, 0.01),
        (8, 64, 64, 64, 64, 0.01),
        (8, 64, 64, 64, 64, 1.0),
        (8, 64, 64, 3, 64, 1.0),
        (8, 64, 64, 64, 3, 1.0),
        (8, 8, 8, 256, 256, 1.0),
    ];
    for (n, h, wd, c, oc, scale) in shapes {
        let tag = format!("n{n} {h}x{wd} {c}->{oc} x{scale}");
        let x: Vec<f32> =
            (0..n * h * wd * c).map(|i| ((i % 13) as f32 - 6.0) * 0.1 * scale).collect();
        let w: Vec<f32> =
            (0..oc * c * 9).map(|i| ((i % 11) as f32 - 5.0) * 0.02 * scale).collect();
        let b: Vec<f32> = (0..oc).map(|i| (i % 5) as f32 * 0.01).collect();
        let wt = kernels::transpose_conv_weight(&w, c, oc);
        let wdx = kernels::transpose_conv_weight_dx(&w, c, oc);
        let dy: Vec<f32> =
            (0..n * h * wd * oc).map(|i| ((i % 7) as f32 - 3.0) * 0.1 * scale).collect();

        let y_ref = kernels::conv3_nhwc_fwd(&gpu, &x, &wt, &b, n, h, wd, c, oc).unwrap();
        let bx = Buffer::from_slice(&gpu, &x).unwrap();
        let bwt = Buffer::from_slice(&gpu, &wt).unwrap();
        let bb = Buffer::from_slice(&gpu, &b).unwrap();
        let by = Buffer::zeros(&gpu, n * h * wd * oc).unwrap();
        kernels::conv3_nhwc_fwd_f16_raw(
            &gpu, bx.ptr(), bwt.ptr(), bb.ptr(), by.ptr(), n, h, wd, c, oc,
        )
        .unwrap();
        let y = by.to_vec().unwrap();
        report(&format!("f16 fwd [{tag}]"), &y, &y_ref);

        let dx_ref = kernels::conv3_nhwc_dx(&gpu, &dy, &w, n, h, wd, c, oc).unwrap();
        let bdy = Buffer::from_slice(&gpu, &dy).unwrap();
        let bwdx = Buffer::from_slice(&gpu, &wdx).unwrap();
        let bdx = Buffer::zeros(&gpu, n * h * wd * c).unwrap();
        kernels::conv3_nhwc_dx_f16_raw(&gpu, bdy.ptr(), bwdx.ptr(), bdx.ptr(), n, h, wd, c, oc)
            .unwrap();
        let dx = bdx.to_vec().unwrap();
        report(&format!("f16 dX  [{tag}]"), &dx, &dx_ref);

        let dw_ref = kernels::conv3_nhwc_dw(&gpu, &x, &dy, n, h, wd, c, oc).unwrap();
        let bdw = Buffer::zeros(&gpu, oc * c * 9).unwrap();
        kernels::conv3_nhwc_dw_f16_raw(&gpu, bx.ptr(), bdy.ptr(), bdw.ptr(), n, h, wd, c, oc)
            .unwrap();
        let dw = bdw.to_vec().unwrap();
        report(&format!("f16 dW  [{tag}]"), &dw, &dw_ref);
    }
}

fn report(tag: &str, got: &[f32], want: &[f32]) {
    let bad = got.iter().filter(|v| !v.is_finite()).count();
    let mut worst = 0f32;
    let mut scale = 0f32;
    for i in 0..got.len().min(want.len()) {
        worst = worst.max((got[i] - want[i]).abs());
        scale = scale.max(want[i].abs());
    }
    println!(
        "diag {tag}: non-finite {bad}/{}  max abs diff {worst:.3e}  (max |ref| {scale:.3e})",
        got.len()
    );
}

/// Register count, shared memory and occupancy of the main kernels, straight from the
/// driver (cuFuncGetAttribute / cuOccupancyMaxActiveBlocksPerMultiprocessor).
#[test]
#[ignore]
fn diag_occupancy() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required");
    let sm = gpu.device_attr(gpu::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).unwrap();
    let max_thr = gpu
        .device_attr(gpu::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)
        .unwrap();
    let max_regs = gpu
        .device_attr(gpu::CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)
        .unwrap();
    let max_smem = gpu
        .device_attr(gpu::CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)
        .unwrap();
    println!("device: {} SMs, {max_thr} threads/SM, {max_regs} regs/SM, {max_smem} B shared/SM", sm);

    let kernels: [(&str, &str, &str, usize); 7] = [
        ("conv3_nhwc_fwd_tc", kernels::CONV3_NHWC_FWD_TC_PTX, "conv3_nhwc_fwd_tc", 128),
        ("conv3_nhwc_fwd_tc_db", kernels::CONV3_NHWC_FWD_TC_DB_PTX, "conv3_nhwc_fwd_tc_db", 128),
        ("conv3_nhwc_dx_tc", kernels::CONV3_NHWC_DX_TC_PTX, "conv3_nhwc_dx_tc", 128),
        ("conv3_nhwc_dw_tc", kernels::CONV3_NHWC_DW_TC_PTX, "conv3_nhwc_dw_tc", 128),
        ("conv3_nhwc_fwd_f16", kernels::CONV3_NHWC_FWD_F16_PTX, "conv3_nhwc_fwd_f16", 128),
        ("gn_silu_nhwc_fwd", kernels::GN_SILU_NHWC_FWD_PTX, "gn_silu_nhwc_fwd", 256),
        ("attn_fwd", kernels::ATTN_FWD_PTX, "attn_fwd", 128),
    ];
    for (tag, ptx, entry, block) in kernels {
        let module = match gpu.module(ptx) {
            Ok(m) => m,
            Err(e) => {
                println!("diag {tag}: module failed: {e}");
                continue;
            }
        };
        let f = match module.function(entry) {
            Ok(f) => f,
            Err(e) => {
                println!("diag {tag}: function failed: {e}");
                continue;
            }
        };
        let regs = f.num_regs().unwrap_or(-1);
        let smem = f.shared_bytes().unwrap_or(-1);
        let lmem = f.local_bytes().unwrap_or(-1);
        let maxb = f.max_blocks_per_sm(block).unwrap_or(-1);
        let occ = if max_thr > 0 {
            100.0 * (maxb as f64) * (block as f64) / (max_thr as f64)
        } else {
            0.0
        };
        println!(
            "diag {tag:<22} regs {regs:>3}  shared {smem:>5} B  local {lmem:>3} B  block {block:>3}  blocks/SM {maxb:>2}  occupancy {occ:5.1}%"
        );
    }
}

/// Sampling speed: the device forward at the sampler's batch, tc vs fp32, plus the
/// host-side DDIM step. Prints ms per DDIM step and the total for 50 steps.
#[test]
#[ignore]
fn bench_sample() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");
    let m = unet::random_unet(unet::ffhq64_config(), 0x1234_5678_9abc_def0);
    let per = 3 * 64 * 64;

    for count in [1usize, 16] {
        let x: Vec<f32> = (0..count * per).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
        let ts = vec![500.0f32; count];
        let mut wc = unet::WeightCache::new();
        for (tag, tc) in [("tc", true), ("fp32", false)] {
            let (ms, _out) = best3(|| {
                unet::forward_with_cache_ts(&gpu, &m, &x, &ts, tc, &mut wc).expect("forward failed")
            });
            println!(
                "bench  sample fwd {tag:<4} n={count:<2}           {ms:8.2} ms/step   {:6.1} s for 50 steps",
                ms * 50.0 / 1000.0
            );
        }
    }

    // the host-side DDIM step (upload x + eps, launch, download)
    let count = 16usize;
    let x: Vec<f32> = (0..count * per).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();
    let eps: Vec<f32> = x.iter().map(|v| *v * 0.1).collect();
    let (ms, _) = best3(|| {
        kernels::ddim_step(&gpu, &x, &eps, 0.5, 0.25, true).expect("ddim_step failed")
    });
    println!("bench  sample ddim_step n=16          {ms:8.2} ms");
}

/// A/B for the split-K dW kernels inside one process (same GPU clocks): the plain
/// kernel loops over every pixel in one block, the split one launches `nsplit` blocks
/// per tap and accumulates with atomics. Also checks both give the same dW.
#[test]
#[ignore]
fn bench_dw_split() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");
    let (n, h, cin, cout) = (8usize, 64usize, 64usize, 64usize);
    let p = n * h * h;
    let xv: Vec<f32> = (0..p * cin).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect();
    let dyv: Vec<f32> = (0..p * cout).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect();
    let x = Buffer::from_slice(&gpu, &xv).unwrap();
    let dy = Buffer::from_slice(&gpu, &dyv).unwrap();
    let dw1 = Buffer::zeros(&gpu, 9 * cin * cout).unwrap();
    let dw2 = Buffer::zeros(&gpu, 9 * cin * cout).unwrap();
    let db1 = Buffer::zeros(&gpu, cout).unwrap();
    let db2 = Buffer::zeros(&gpu, cout).unwrap();

    kernels::conv3_nhwc_dw_tc_raw(&gpu, x.ptr(), dy.ptr(), dw1.ptr(), n, h, h, cin, cout).unwrap();
    kernels::conv3_nhwc_db_raw(&gpu, dy.ptr(), db1.ptr(), p, cout).unwrap();
    let nsplit = 4usize;
    kernels::conv3_nhwc_dw_tc_split_raw(
        &gpu, x.ptr(), dy.ptr(), dw2.ptr(), db2.ptr(), n, h, h, cin, cout, nsplit,
    )
    .unwrap();
    let a = dw1.to_vec().unwrap();
    let b = dw2.to_vec().unwrap();
    let d = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    let scale = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    println!("bench  dw split vs plain: worst abs diff {d:.2e} (rel {:.2e})", d / scale);
    // the split kernel also produces the bias gradient
    let b1 = db1.to_vec().unwrap();
    let b2 = db2.to_vec().unwrap();
    let db_diff = b1.iter().zip(&b2).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    let db_scale = b1.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    println!("bench  db fused vs db kernel: worst abs diff {db_diff:.2e} (rel {:.2e})", db_diff / db_scale);

    let ms1 = bench_sync(&gpu, 20, || {
        kernels::conv3_nhwc_dw_tc_raw(&gpu, x.ptr(), dy.ptr(), dw1.ptr(), n, h, h, cin, cout).unwrap();
    });
    let ms2 = bench_sync(&gpu, 20, || {
        kernels::conv3_nhwc_dw_tc_split_raw(
            &gpu, x.ptr(), dy.ptr(), dw2.ptr(), db2.ptr(), n, h, h, cin, cout, nsplit,
        )
        .unwrap();
    });
    println!("bench  conv3 dW 64->64 n=8   plain {ms1:7.2} ms   split x{nsplit} {ms2:7.2} ms   {:.2}x", ms1 / ms2);

    // the 1x1 dW is a gemm over the pixels: (cout x p) * (p x cin)
    let dyt = Buffer::from_slice(&gpu, &vec![0.01f32; cout * p]).unwrap();
    let g1 = Buffer::zeros(&gpu, cout * cin).unwrap();
    let g2 = Buffer::zeros(&gpu, cout * cin).unwrap();
    let ms1 = bench_sync(&gpu, 20, || {
        kernels::gemm_tc_raw(&gpu, dyt.ptr(), x.ptr(), g1.ptr(), cout, cin, p).unwrap();
    });
    let ms2 = bench_sync(&gpu, 20, || {
        kernels::gemm_tc_split_raw(&gpu, dyt.ptr(), x.ptr(), g2.ptr(), cout, cin, p, 16).unwrap();
    });
    println!("bench  conv1x1 dW 64x64 k=32768  plain {ms1:7.2} ms   split x16 {ms2:7.2} ms   {:.2}x", ms1 / ms2);
}
