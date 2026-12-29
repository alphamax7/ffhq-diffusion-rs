//! End-to-end check for the tiny decoder-only LLM in `src/llm_model.rs`:
//! a forward/backward pass on a tiny config, then a few AdamW steps that must
//! reduce the loss on a fixed batch.

use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::llm_model::{adamw_step, backward, forward, LlmConfig, LlmWeights};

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
