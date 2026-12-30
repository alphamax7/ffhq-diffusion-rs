//! End-to-end check for the tiny decoder-only LLM in `src/llm_model.rs`:
//! a forward/backward pass on a tiny config, then a few AdamW steps that must
//! reduce the loss on a fixed batch.

use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::gpu::Buffer;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::jepa::{self, JepaConfig, JepaDev, JepaDevGrads, JepaPredictor};
use ffhq_diffusion_rs::llm_model::{
    adamw_step, backward, backward_dev, backward_dev_batch_with, backward_dev_with, forward,
    forward_dev, forward_dev_batch, load_ckpt, save_ckpt, LlmCkpt, LlmConfig, LlmDev, LlmDevGrads,
    LlmWeights,
};

fn tiny_cfg() -> LlmConfig {
    LlmConfig {
        vocab: 32,
        d_model: 32,
        n_layers: 2,
        n_heads: 4,
        d_ff: 64,
        seq: 16,
    }
}

#[test]
fn llm_model_forward_backward_and_overfit() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let mut w = LlmWeights::init(&cfg, 7);
    let tokens: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq)
        .map(|i| ((i * 7 + 1) % cfg.vocab) as u32)
        .collect();

    let out = forward(&gpu, &cfg, &w, &tokens, &targets);
    println!("params {}  initial loss {:.4}", cfg.n_params(), out.loss);
    assert!(out.loss.is_finite(), "loss is not finite: {}", out.loss);

    let g = backward(&gpu, &cfg, &w, &out.cache, &targets);
    assert_eq!(g.len(), cfg.n_params(), "gradient length");
    let bad = g.iter().filter(|v| !v.is_finite()).count();
    println!("grad non-finite {bad}/{}", g.len());
    assert_eq!(bad, 0);

    // overfit the single batch
    let mut flat = w.to_flat(&cfg);
    let mut m = vec![0f32; flat.len()];
    let mut v = vec![0f32; flat.len()];
    let mut loss = out.loss;
    for step in 1..=25 {
        let o = forward(&gpu, &cfg, &w, &tokens, &targets);
        let gr = backward(&gpu, &cfg, &w, &o.cache, &targets);
        adamw_step(&mut flat, &gr, &mut m, &mut v, step, 3e-3, 0.9, 0.999, 1e-8, 0.0);
        // the next step must start from the updated weights
        w = LlmWeights::from_flat(&cfg, &flat);
        loss = forward(&gpu, &cfg, &w, &tokens, &targets).loss;
        println!("step {step:2}  loss {loss:.4}");
    }
    assert!(loss < out.loss, "loss did not go down: {} -> {}", out.loss, loss);
}

/// The layer gradients must be the true gradient of the loss: compare the analytic
/// directional derivative along the gradient with a finite difference. The embedding is
/// excluded (it has a direct path that is unaffected by the layer backward).
#[test]
fn layer_gradients_match_finite_difference() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let flat = LlmWeights::init(&cfg, 7).to_flat(&cfg);
    let x: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let y: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7 + 1) % cfg.vocab) as u32).collect();
    let run = |f: &[f32]| forward(&gpu, &cfg, &LlmWeights::from_flat(&cfg, f), &x, &y);

    let w = LlmWeights::from_flat(&cfg, &flat);
    let o = run(&flat);
    let mut g = backward(&gpu, &cfg, &w, &o.cache, &y);
    g[..cfg.vocab * cfg.d_model].fill(0.0); // layers + final norm only
    let norm = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 0.0, "zero gradient");

    let eps = 1e-2f32;
    let shifted = |s: f32| -> Vec<f32> {
        flat.iter().zip(&g).map(|(p, gi)| p + s * gi / norm).collect()
    };
    let num = (run(&shifted(eps)).loss - run(&shifted(-eps)).loss) / (2.0 * eps);
    println!("finite difference: numeric {num:.4} vs analytic {norm:.4}");
    assert!((num - norm).abs() < 0.2 * norm, "numeric {num} vs analytic {norm}");
}

/// The device-resident path must give the same loss and the same gradients as the host
/// path (same kernels, same order; only the transfers differ).
#[test]
fn device_path_matches_host() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let w = LlmWeights::init(&cfg, 7);
    let tokens: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7 + 1) % cfg.vocab) as u32).collect();

    let out = forward(&gpu, &cfg, &w, &tokens, &targets);
    let g_host = backward(&gpu, &cfg, &w, &out.cache, &targets);

    let dev = LlmDev::upload(&gpu, &cfg, &w).unwrap();
    let (loss_dev, cache) = forward_dev(&gpu, &cfg, &dev, &tokens, &targets).unwrap();
    let mut gg = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    backward_dev(&gpu, &cfg, &dev, &cache, &mut gg).unwrap();
    let g_dev = gg.download().unwrap();

    println!("loss: host {:.6}  device {:.6}", out.loss, loss_dev);
    assert!((out.loss - loss_dev).abs() < 1e-4, "loss {} vs {}", out.loss, loss_dev);
    assert_eq!(g_host.len(), g_dev.len(), "gradient length");
    let worst = g_host
        .iter()
        .zip(&g_dev)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let scale = g_host.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    println!("grads: worst abs diff {worst:.2e} (rel {:.2e})", worst / scale);
    assert!(worst / scale < 1e-3, "grad diff {worst} (rel {})", worst / scale);
}

/// The JEPA hook: adding an extra gradient on `hf` must change the model gradients, and
/// the JEPA term itself must be finite and in range on real hidden states.
#[test]
fn jepa_hook_reaches_the_model_gradients() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let w = LlmWeights::init(&cfg, 7);
    let tokens: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7 + 1) % cfg.vocab) as u32).collect();

    let dev = LlmDev::upload(&gpu, &cfg, &w).unwrap();
    let (loss, cache) = forward_dev(&gpu, &cfg, &dev, &tokens, &targets).unwrap();
    assert!(loss.is_finite());

    // h = the post-final-RMSNorm hidden state, as the trainer feeds it to jepa_term
    let h = cache.hf.to_vec().unwrap();
    let pred = JepaPredictor::init(cfg.d_model, 32, 5);
    let jcfg = JepaConfig {
        horizon: 4,
        lambda: 0.1,
        hidden: 32,
    };
    let jl = jepa::jepa_term(&pred, &h, cfg.seq, cfg.d_model, &jcfg).unwrap();
    println!(
        "jepa loss {:.4}  baseline cos {:.4}  collapse std {:.4}/{:.4}",
        jl.loss,
        jepa::baseline_cosine(&h, cfg.seq, cfg.d_model, jcfg.horizon),
        jepa::collapse_stats(&h, cfg.seq, cfg.d_model).0,
        jepa::collapse_stats(&h, cfg.seq, cfg.d_model).1,
    );
    assert!(jl.loss.is_finite() && (0.0..=2.0).contains(&jl.loss));
    assert_eq!(jl.dparams.len(), pred.n_params());

    let mut g0 = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    backward_dev(&gpu, &cfg, &dev, &cache, &mut g0).unwrap();
    let mut g1 = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    let mut dh = jl.dh.clone();
    for v in dh.iter_mut() {
        *v *= jcfg.lambda;
    }
    let dh_buf = Buffer::from_slice(&gpu, &dh).unwrap();
    backward_dev_with(&gpu, &cfg, &dev, &cache, &mut g1, Some(&dh_buf)).unwrap();
    let a = g0.download().unwrap();
    let b = g1.download().unwrap();
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("jepa hook: worst grad difference {diff:.3e}");
    assert!(diff > 0.0, "the JEPA gradient did not reach the model");
    assert!(b.iter().all(|v| v.is_finite()));
}

/// The device JEPA term must match the host one: same loss, same dh, same predictor grads.
#[test]
fn jepa_device_matches_host() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let w = LlmWeights::init(&cfg, 7);
    let tokens: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7 + 1) % cfg.vocab) as u32).collect();

    let dev = LlmDev::upload(&gpu, &cfg, &w).unwrap();
    let (_l, cache) = forward_dev(&gpu, &cfg, &dev, &tokens, &targets).unwrap();
    let h = cache.hf.to_vec().unwrap(); // host copy for the reference path

    let pred = JepaPredictor::init(cfg.d_model, 32, 5);
    let jcfg = JepaConfig {
        horizon: 4,
        lambda: 0.1,
        hidden: 32,
    };

    // host reference (lambda applied by the caller there)
    let jl = jepa::jepa_term(&pred, &h, cfg.seq, cfg.d_model, &jcfg).unwrap();
    let mut dh_ref = jl.dh.clone();
    let mut dp_ref = jl.dparams.clone();
    for v in dh_ref.iter_mut() {
        *v *= jcfg.lambda;
    }
    for v in dp_ref.iter_mut() {
        *v *= jcfg.lambda;
    }

    // device path (lambda applied inside)
    let jd = JepaDev::upload(&gpu, &pred).unwrap();
    let mut jg = JepaDevGrads::zeros(&gpu, cfg.d_model, 32).unwrap();
    let (loss_dev, dh_buf) =
        jepa::jepa_term_dev(&gpu, &jd, &cache.hf, cfg.seq, cfg.d_model, &jcfg, &mut jg).unwrap();
    let dh_dev = dh_buf.to_vec().unwrap();
    let dp_dev = jg.download().unwrap();

    println!("jepa loss: host {:.5}  device {:.5}", jl.loss, loss_dev);
    assert!((jl.loss - loss_dev).abs() < 1e-2, "loss {} vs {}", jl.loss, loss_dev);

    let worst = dh_ref.iter().zip(&dh_dev).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scale = dh_ref.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
    println!("jepa dh: worst abs {worst:.2e} (rel {:.2e})", worst / scale);
    assert!(worst / scale < 5e-2, "dh diff {worst} rel {}", worst / scale);

    assert_eq!(dp_ref.len(), dp_dev.len(), "dparams length");
    let worstp = dp_ref.iter().zip(&dp_dev).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    let scalep = dp_ref.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
    println!("jepa dparams: worst abs {worstp:.2e} (rel {:.2e})", worstp / scalep);
    assert!(worstp / scalep < 5e-2, "dparams diff {worstp} rel {}", worstp / scalep);
}

/// Kernels that accumulate with atomics (`rmsnorm_bwd`'s dw, the embedding scatter) need
/// a zeroed output buffer. `gpu.alloc` hands back recycled, dirty pool blocks, so run the
/// backward twice into fresh gradient buffers: a dirty buffer would change the second
/// result.
#[test]
fn device_backward_is_stable_across_repeated_calls() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let w = LlmWeights::init(&cfg, 7);
    let tokens: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7) % cfg.vocab) as u32).collect();
    let targets: Vec<u32> = (0..cfg.seq).map(|i| ((i * 7 + 1) % cfg.vocab) as u32).collect();

    let dev = LlmDev::upload(&gpu, &cfg, &w).unwrap();
    let (_l, cache) = forward_dev(&gpu, &cfg, &dev, &tokens, &targets).unwrap();

    let mut g1 = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    backward_dev(&gpu, &cfg, &dev, &cache, &mut g1).unwrap();
    let a = g1.download().unwrap();
    drop(g1); // returns its buffers to the pool, now dirty

    let mut g2 = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    backward_dev(&gpu, &cfg, &dev, &cache, &mut g2).unwrap();
    let b = g2.download().unwrap();

    let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let scale = a.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
    println!("repeat backward: worst grad diff {worst:.2e} (rel {:.2e})", worst / scale);
    assert!(
        worst / scale < 1e-4,
        "gradients changed on a repeat call: {worst} (rel {})",
        worst / scale
    );
}

/// Phase 1 of the speedup plan: the device optimiser must match the host one, including
/// weight decay and the bias correction over several steps.
#[test]
fn device_adamw_matches_host() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let n = 1000usize;
    let p0: Vec<f32> = (0..n).map(|i| ((i * 37) % 101) as f32 * 0.01 - 0.5).collect();
    let g: Vec<f32> = (0..n).map(|i| ((i * 53) % 97) as f32 * 0.01 - 0.4).collect();

    let (mut ph, mut mh, mut vh) = (p0.clone(), vec![0f32; n], vec![0f32; n]);
    for step in 1..=3 {
        adamw_step(&mut ph, &g, &mut mh, &mut vh, step, 1e-3, 0.9, 0.999, 1e-8, 0.01);
    }

    let bp = Buffer::from_slice(&gpu, &p0).unwrap();
    let bg = Buffer::from_slice(&gpu, &g).unwrap();
    let bm = Buffer::zeros(&gpu, n).unwrap();
    let bv = Buffer::zeros(&gpu, n).unwrap();
    for step in 1..=3 {
        kernels::adamw_step_raw(
            &gpu, bp.ptr(), bg.ptr(), bm.ptr(), bv.ptr(), n, 1e-3, 0.9, 0.999, 1e-8, 0.01, step,
        )
        .unwrap();
    }
    let pd = bp.to_vec().unwrap();
    let md = bm.to_vec().unwrap();
    let vd = bv.to_vec().unwrap();
    let d = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!(
        "adamw device vs host: p {:.2e}  m {:.2e}  v {:.2e}",
        d(&ph, &pd),
        d(&mh, &md),
        d(&vh, &vd)
    );
    assert!(d(&ph, &pd) < 1e-6 && d(&mh, &md) < 1e-6 && d(&vh, &vd) < 1e-6);
}

/// fill_f32 zeroes a buffer, sumsq_f32 adds the sum of squares into one float.
#[test]
fn fill_and_sumsq_kernels() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let n = 1000usize;
    let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 5.0).collect();
    let expect: f32 = x.iter().map(|v| v * v).sum();
    let bx = Buffer::from_slice(&gpu, &x).unwrap();
    let acc = Buffer::zeros(&gpu, 1).unwrap();
    kernels::sumsq_f32_raw(&gpu, bx.ptr(), acc.ptr(), n).unwrap();
    kernels::sumsq_f32_raw(&gpu, bx.ptr(), acc.ptr(), n).unwrap(); // accumulates
    let got = acc.to_vec().unwrap()[0];
    println!("sumsq: got {got:.4} expected {:.4}", 2.0 * expect);
    assert!((got - 2.0 * expect).abs() < 1e-2 * expect);

    let bf = Buffer::from_slice(&gpu, &vec![7.0f32; n]).unwrap();
    kernels::fill_f32_raw(&gpu, bf.ptr(), n, 0.0).unwrap();
    let z = bf.to_vec().unwrap();
    assert!(z.iter().all(|v| *v == 0.0), "fill did not zero");
}

/// Phase 3 check: a batched pass over B sequences must give the mean of B single-sequence
/// passes (loss and every gradient), with the RoPE positions and the causal mask
/// restarting at every sequence.
#[test]
fn batched_forward_backward_matches_single_sequences() {
    let Ok(gpu) = Gpu::new() else {
        println!("SKIP llm_model: no CUDA driver here");
        return;
    };
    let cfg = tiny_cfg();
    let w = LlmWeights::init(&cfg, 7);
    let dev = LlmDev::upload(&gpu, &cfg, &w).unwrap();
    let (b, t) = (4usize, cfg.seq);
    let mut tokens: Vec<u32> = Vec::new();
    let mut targets: Vec<u32> = Vec::new();
    for bi in 0..b {
        for i in 0..t {
            tokens.push(((i * 7 + bi * 5 + 3) % cfg.vocab) as u32);
            targets.push(((i * 7 + bi * 5 + 4) % cfg.vocab) as u32);
        }
    }

    // batched
    let acc = Buffer::zeros(&gpu, 1).unwrap();
    let cache = forward_dev_batch(&gpu, &cfg, &dev, &tokens, &targets, b, t, &acc).unwrap();
    let loss_b = acc.to_vec().unwrap()[0];
    let mut gb = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    backward_dev_batch_with(&gpu, &cfg, &dev, &cache, &mut gb, None).unwrap();
    let grad_b = gb.download().unwrap();

    // the same sequences one at a time
    let mut gs = LlmDevGrads::zeros(&gpu, &cfg).unwrap();
    let mut loss_s = 0f32;
    for bi in 0..b {
        let tk = &tokens[bi * t..(bi + 1) * t];
        let tg = &targets[bi * t..(bi + 1) * t];
        let (l, c) = forward_dev(&gpu, &cfg, &dev, tk, tg).unwrap();
        loss_s += l;
        backward_dev(&gpu, &cfg, &dev, &c, &mut gs).unwrap();
    }
    let loss_s = loss_s / b as f32;
    let grad_s = gs.download().unwrap();

    // the batched gradient is the mean over b sequences: compare with grad_s / b
    let worst = grad_b
        .iter()
        .zip(&grad_s)
        .map(|(a, s)| (a - s / b as f32).abs())
        .fold(0f32, f32::max);
    let scale = grad_b.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-9);
    println!(
        "batched b={b}: loss {loss_b:.5} vs single {loss_s:.5}; grads worst {worst:.2e} (rel {:.2e})",
        worst / scale
    );
    assert!((loss_b - loss_s).abs() < 1e-4, "loss {} vs {}", loss_b, loss_s);
    assert!(worst / scale < 1e-3, "grad diff {worst} (rel {})", worst / scale);
}

/// A checkpoint must carry everything a resume needs: weights, both AdamW moments, the
/// sampler RNG state and the schedule settings (and refuse a different model shape).
#[test]
fn ckpt_round_trip_keeps_moments_rng_and_schedule() {
    let cfg = tiny_cfg();
    let n = cfg.n_params();
    let flat: Vec<f32> = (0..n).map(|i| (i % 7) as f32 * 0.1).collect();
    let m: Vec<f32> = (0..n).map(|i| (i % 5) as f32 * 0.01).collect();
    let v: Vec<f32> = (0..n).map(|i| (i % 3) as f32 * 0.001).collect();
    let ck = LlmCkpt {
        cfg,
        step: 123,
        steps: 2000,
        warmup: 100,
        lr: 3e-4,
        rng: 0x1234_5678_9abc_def0,
        flat: flat.clone(),
        m: m.clone(),
        v: v.clone(),
    };
    let path = std::env::temp_dir().join("ffhq_llm_ckpt_test.bin");
    let p = path.to_str().unwrap().to_string();
    save_ckpt(&p, &ck).unwrap();
    let back = load_ckpt(&p).unwrap();
    assert_eq!(back.step, 123);
    assert_eq!(back.steps, 2000);
    assert_eq!(back.warmup, 100);
    assert!((back.lr - 3e-4).abs() < 1e-12, "lr {}", back.lr);
    assert_eq!(back.rng, 0x1234_5678_9abc_def0);
    assert_eq!(back.flat, flat, "weights");
    assert_eq!(back.m, m, "adamw m");
    assert_eq!(back.v, v, "adamw v");
    assert!(back.config_mismatch(&cfg).is_none());
    let mut other = cfg;
    other.n_heads = 8;
    assert!(back.config_mismatch(&other).is_some(), "shape change must be rejected");
    let _ = std::fs::remove_file(&p);
    let _ = std::fs::remove_file(format!("{p}.tmp"));
}
