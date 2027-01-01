//! F12 family 1 — the tiny MLP example: a whole framework training step in one file.
//!
//! ```text
//! cargo run --example tiny_mlp
//! ```
//!
//! It builds `models::mlp::TinyMlp` (2 -> 8 -> 1, `silu` hidden), fits it to a fixed
//! linear target with `optim::AdamW` on the F03 autograd tape, then writes a `MICROCHK`
//! checkpoint (F10), reads it into a *fresh* model and checks that the restored model
//! reproduces the forward output bit for bit.
//!
//! Everything is host (CPU) and deterministic: there is no GPU path, no seed from the
//! environment and no global state, so two runs print the same numbers.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::models::{MlpConfig, TinyMlp};
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;

/// `mean((out - target)^2)` recorded on the graph.
fn mse_loss(graph: &mut Graph, out: &Var, target: &[f32], rows: usize, cols: usize) -> Result<Var> {
    let t = graph.leaf(
        Tensor::from_vec(Shape::new(vec![rows, cols]), target.to_vec())?,
        false,
    );
    let neg = graph.mul_scalar(&t, -1.0)?;
    let diff = graph.add(out, &neg)?;
    let sq = graph.mul(&diff, &diff)?;
    graph.mean(&sq)
}

fn main() -> Result<()> {
    // 1. the model: config in, module out
    let cfg = MlpConfig::new(2, 8, 1, 7);
    let model = TinyMlp::new(cfg)?;
    let params = named_parameters(&model)?;
    println!("model {} with {:?}", model.module_type(), cfg);
    for (name, p) in &params {
        println!("  {name:<14} {:?}", p.shape()?.dims());
    }
    println!("  {} trainable scalars", model.n_params()?);

    // 2. data: y = 2*x0 - 3*x1 + 1 on four fixed rows
    let xs: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5];
    let ys: Vec<f32> = xs
        .chunks_exact(2)
        .map(|r| 2.0 * r[0] - 3.0 * r[1] + 1.0)
        .collect();
    let rows = 4usize;

    // 3. the training loop: graph -> loss -> backward -> gradients -> AdamW
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })?;
    for step in 0..=200usize {
        let mut g = Graph::new();
        let x = g.leaf(
            Tensor::from_vec(Shape::new(vec![rows, 2]), xs.clone())?,
            false,
        );
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let loss = mse_loss(&mut g, &out, &ys, rows, 1)?;
        let value = loss.host_data()?[0];
        if step % 50 == 0 {
            println!("step {step:>3}  loss {value:.6}");
        }
        g.backward(&loss)?;
        let grads = Gradients::from_graph(&g, &params)?;
        opt.step(&params, &grads)?;
    }

    // 4. checkpoint: state + config, written atomically, read back strictly
    let mut ck = Checkpoint::from_module(&model)?;
    ck.set_config("model", "TinyMlp");
    ck.set_config("in_dim", &cfg.in_dim.to_string());
    ck.set_config("hidden_dim", &cfg.hidden_dim.to_string());
    ck.set_config("out_dim", &cfg.out_dim.to_string());
    let path = std::env::temp_dir()
        .join("micromind_tiny_mlp.chk")
        .to_string_lossy()
        .to_string();
    ck.write_to(&path)?;
    println!("wrote {path} ({} tensors)", ck.state.len());

    let back = Checkpoint::read_from(&path)?;
    let cfg2 = MlpConfig::new(
        back.config_value("in_dim").unwrap_or("2").parse().unwrap_or(2),
        back.config_value("hidden_dim").unwrap_or("8").parse().unwrap_or(8),
        back.config_value("out_dim").unwrap_or("1").parse().unwrap_or(1),
        999,
    );
    let fresh = TinyMlp::new(cfg2)?;
    let report = back.load_state_into(&fresh, &LoadOptions::strict())?;
    println!("restored {} tensors into a fresh model", report.loaded.len());

    // 5. the restored model gives the same output, bit for bit
    let forward = |m: &TinyMlp| -> Result<Vec<f32>> {
        let mut g = Graph::new();
        let x = g.leaf(
            Tensor::from_vec(Shape::new(vec![rows, 2]), xs.clone())?,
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
