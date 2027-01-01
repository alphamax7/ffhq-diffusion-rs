//! F12 family 3 — the JEPA predictor: a whole framework training step in one file.
//!
//! ```text
//! cargo run --example jepa_predictor
//! ```
//!
//! It builds `models::jepa::JepaPredictor` (a two-layer `silu` MLP with `in == out == d`),
//! fits it to a fixed embedding target with the framework cosine loss
//! (`functional::cosine_loss` / `cosine_loss_grad`) and `optim::AdamW` on the F03
//! autograd tape, then writes a `MICROCHK` checkpoint (F10), reads it into a *fresh*
//! model and checks that the restored model reproduces the forward output bit for bit.
//!
//! Everything is host (CPU) and deterministic: there is no GPU path, no seed from the
//! environment and no global state, so two runs print the same numbers.

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::models::jepa::{JepaPredictor, JepaPredictorConfig};
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;

/// Deterministic data in `[-1, 1)`.
fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2) | 1;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as u32 as f32 / 2147483648.0) * 2.0 - 1.0
        })
        .collect()
}

fn main() -> Result<()> {
    // 1. the model: config in, module out
    let cfg = JepaPredictorConfig::new(4, 8, 7);
    let model = JepaPredictor::new(cfg)?;
    let params = named_parameters(&model)?;
    println!("model {} with {:?}", model.module_type(), cfg);
    for (name, p) in &params {
        println!("  {name:<14} {:?}", p.shape()?.dims());
    }
    println!("  {} trainable scalars", model.n_params()?);

    // 2. data: four rows of a hidden-state batch and a stop-gradient target
    let (rows, d) = (4usize, 4usize);
    let xs = data(rows * d, 11);
    let target = data(rows * d, 12);
    let target_t = Tensor::from_vec(Shape::new(vec![rows, d]), target.clone())?;

    // 3. the training loop: graph -> cosine loss -> backward with the analytic seed -> AdamW
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })?;
    for step in 0..=200usize {
        let mut g = Graph::new();
        let x = g.leaf(
            Tensor::from_vec(Shape::new(vec![rows, d]), xs.clone())?,
            false,
        );
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let loss = F::cosine_loss(out.tensor(), &target_t)?;
        let value = loss.host_data()?[0];
        if step % 50 == 0 {
            println!("step {step:>3}  cosine loss {value:.6}");
        }
        let dpred = F::cosine_loss_grad(out.tensor(), &target_t)?;
        g.backward_with_grad(&out, &dpred)?;
        let grads = Gradients::from_graph(&g, &params)?;
        opt.step(&params, &grads)?;
    }

    // 4. checkpoint: state + config, written atomically, read back strictly
    let mut ck = Checkpoint::from_module(&model)?;
    ck.set_config("model", "JepaPredictor");
    ck.set_config("d", &cfg.d.to_string());
    ck.set_config("hidden", &cfg.hidden.to_string());
    let path = std::env::temp_dir()
        .join("micromind_jepa_predictor.chk")
        .to_string_lossy()
        .to_string();
    ck.write_to(&path)?;
    println!("wrote {path} ({} tensors)", ck.state.len());

    let back = Checkpoint::read_from(&path)?;
    let cfg2 = JepaPredictorConfig::new(
        back.config_value("d").unwrap_or("4").parse().unwrap_or(4),
        back.config_value("hidden").unwrap_or("8").parse().unwrap_or(8),
        999,
    );
    let fresh = JepaPredictor::new(cfg2)?;
    let report = back.load_state_into(&fresh, &LoadOptions::strict())?;
    println!("restored {} tensors into a fresh model", report.loaded.len());

    // 5. the restored model gives the same output, bit for bit
    let forward = |m: &JepaPredictor| -> Result<Vec<f32>> {
        let mut g = Graph::new();
        let x = g.leaf(
            Tensor::from_vec(Shape::new(vec![rows, d]), xs.clone())?,
            false,
        );
        let out = m.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        Ok(out.host_data()?.to_vec())
    };
    let before = forward(&model)?;
    let after = forward(&fresh)?;
    assert_eq!(before, after, "the restored model must reproduce the forward");
    println!("forward before {before:?}");
    println!("forward after  {after:?}");
    println!("ok: restored forward is bit-identical");
    Ok(())
}
