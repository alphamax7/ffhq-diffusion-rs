//! Timing harness for the real FFHQ-64 UNet shape.
//!
//!     cargo test --release --test bench -- --ignored --nocapture
//!
//! Everything is `#[ignore]` so a plain `cargo test` stays fast. The numbers are
//! wall-clock per call including the upload/download round trip that every kernel
//! wrapper still does — that is the cost we are trying to see.

use std::time::Instant;

use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

/// ms per call, after one warm-up call (the first call also JIT-compiles the module).
fn bench<F: FnMut()>(reps: usize, mut f: F) -> f64 {
    f();
    let t0 = Instant::now();
    for _ in 0..reps {
        f();
    }
    t0.elapsed().as_secs_f64() * 1000.0 / reps as f64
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
}

#[test]
#[ignore]
fn bench_unet_64() {
    ffhq_diffusion_rs::print_version();
    let gpu = Gpu::new().expect("CUDA driver required for the bench");

    let m = unet::random_unet(unet::ffhq64_config(), 0x1234_5678_9abc_def0);
    let n_params: usize = unet::flatten_weights(&m).iter().map(|t| t.len()).sum();
    println!("bench  unet 64x64 params             {n_params} (torch: 14148547)");

    let x: Vec<f32> = (0..3 * 64 * 64).map(|i| ((i % 19) as f32 - 9.0) * 0.01).collect();

    let t0 = Instant::now();
    let out = unet::forward(&gpu, &m, &x, 500.0, false).expect("forward failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("bench  unet fwd  n=1 64x64           {ms:8.2} ms  ({} out values)", out.len());

    let t0 = Instant::now();
    let mut wc = unet::WeightCache::new();
    let (out, cache) =
        unet::forward_with_cache(&gpu, &m, &x, 500.0, false, &mut wc).expect("forward failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("bench  unet fwd+cache n=1 64x64      {ms:8.2} ms");

    let d_out: Vec<f32> = out.iter().map(|v| *v * 0.01).collect();
    let t0 = Instant::now();
    let grads = unet::backward(&gpu, &m, &cache, &d_out, false, &mut wc).expect("backward failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_grads: usize = grads.flatten().iter().map(|t| t.len()).sum();
    println!("bench  unet bwd  n=1 64x64           {ms:8.2} ms  ({n_grads} grad values)");

    // ---- the tensor-core path (3x3 convs on tf32 mma) ----
    let t0 = Instant::now();
    let out_tc = unet::forward(&gpu, &m, &x, 500.0, true).expect("forward tc failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("bench  unet fwd TC n=1 64x64         {ms:8.2} ms  ({} out values)", out_tc.len());

    let t0 = Instant::now();
    let (out_tc, cache_tc) =
        unet::forward_with_cache(&gpu, &m, &x, 500.0, true, &mut wc).expect("forward tc failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("bench  unet fwd+cache TC n=1 64x64   {ms:8.2} ms");

    let d_out_tc: Vec<f32> = out_tc.iter().map(|v| *v * 0.01).collect();
    let t0 = Instant::now();
    let grads_tc =
        unet::backward(&gpu, &m, &cache_tc, &d_out_tc, true, &mut wc).expect("backward tc failed");
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let n_grads_tc: usize = grads_tc.flatten().iter().map(|t| t.len()).sum();
    println!("bench  unet bwd TC n=1 64x64         {ms:8.2} ms  ({n_grads_tc} grad values)");
}
