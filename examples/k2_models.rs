//! F12 family 5 — the K2 models on the framework: a whole training step in one file.
//!
//! ```text
//! cargo run --example k2_models
//! ```
//!
//! It builds `models::k2::Cln0` (the Cognitive Loop Network) and `models::k2::Looped` /
//! `models::k2::Deep`, fits CLN-0 to one fixed reachability label with the framework BCE
//! loss (`functional::bce_with_logits` / `bce_with_logits_grad`) and `optim::AdamW` on
//! the F03 autograd tape, then writes a `MICROCHK` checkpoint (F10), reads it into a
//! *fresh* model and checks that the restored model reproduces the logit bit for bit.
//!
//! This is a numerical-parity example for the framework migration. It is **not** an
//! evaluation of a K2 model and says nothing about general reasoning: the Cycle 010
//! experiment and its artifacts are unchanged.
//!
//! Everything is host (CPU) and deterministic: there is no GPU path, no seed from the
//! environment and no global state, so two runs print the same numbers.

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::models::k2::{
    Cln0, Cln0Config, Deep, DeepConfig, K2GraphInput, Looped, LoopedConfig,
};
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;

const FLAGS: usize = 3;

/// A tiny deterministic graph over `l` active slots: source 0, target `l - 1`, and a
/// pseudo-random edge set.
fn tiny_graph(l: usize, seed: u64) -> K2GraphInput {
    let mut s = seed.wrapping_mul(2) | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as u32 as f32) / 2147483648.0
    };
    let mut flags = vec![0f32; l * FLAGS];
    let mut adj = vec![0f32; l * l];
    let mask = vec![1f32; l];
    for i in 0..l {
        flags[i * FLAGS + 2] = 1.0;
        for j in 0..l {
            if i != j && next() < 0.35 {
                adj[i * l + j] = 1.0;
            }
        }
    }
    flags[0] = 1.0;
    flags[(l - 1) * FLAGS + 1] = 1.0;
    K2GraphInput::new(l, flags, adj, mask).expect("a valid graph input")
}

fn main() -> Result<()> {
    let input = tiny_graph(4, 17);
    let target = 1.0f32;
    let target_t = Tensor::from_vec(Shape::new(vec![1, 1]), vec![target])?;

    // 1. the three models: config in, module out
    let cfg = Cln0Config::new(4, 8, 3, 2, 2, 12, 2, 7);
    let model = Cln0::new(cfg)?;
    println!("model {} with {:?}", model.module_type(), cfg);
    for (name, p) in named_parameters(&model)? {
        println!("  {name:<22} {:?}", p.shape()?.dims());
    }
    println!("  {} trainable scalars", model.n_params()?);

    let looped = Looped::new(LoopedConfig::new(4, 8, 2, 2, 12, 2, 7))?;
    let deep = Deep::new(DeepConfig::new(4, 8, 2, 2, 12, 2, 7))?;
    for (tag, m) in [
        ("Looped", &looped as &dyn Module),
        ("Deep", &deep as &dyn Module),
    ] {
        let mut g = Graph::new();
        let v = match tag {
            "Looped" => looped.forward_var(&mut ForwardCtx::new(&mut g), &input)?,
            _ => deep.forward_var(&mut ForwardCtx::new(&mut g), &input)?,
        };
        println!(
            "{tag:<8} logit {:.6}  ({} parameter tensors)",
            v.host_data()?[0],
            named_parameters(m)?.len()
        );
    }

    // 2. the training loop: graph -> BCE loss -> backward with the analytic seed -> AdamW
    let params = named_parameters(&model)?;
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })?;
    for step in 0..=200usize {
        let mut g = Graph::new();
        let logit = model.forward_var(&mut ForwardCtx::new(&mut g), &input)?;
        let lt = Tensor::from_vec(Shape::new(vec![1, 1]), logit.host_data()?.to_vec())?;
        let loss = F::bce_with_logits(&lt, &target_t)?;
        if step % 50 == 0 {
            println!("step {step:>3}  bce loss {:.6}", loss.host_data()?[0]);
        }
        let dlogit = F::bce_with_logits_grad(&lt, &target_t)?;
        g.backward_with_grad(&logit, &dlogit)?;
        let grads = Gradients::from_graph(&g, &params)?;
        opt.step(&params, &grads)?;
    }

    // 3. checkpoint: state + config, written atomically, read back strictly
    let mut ck = Checkpoint::from_module(&model)?;
    ck.set_config("model", "Cln0");
    ck.set_config("d", &cfg.d.to_string());
    ck.set_config("k", &cfg.k.to_string());
    let path = std::env::temp_dir()
        .join("micromind_k2_models.chk")
        .to_string_lossy()
        .to_string();
    ck.write_to(&path)?;
    println!("wrote {path} ({} tensors)", ck.state.len());

    let back = Checkpoint::read_from(&path)?;
    let fresh = Cln0::new(Cln0Config { seed: 999, ..cfg })?;
    let report = back.load_state_into(&fresh, &LoadOptions::strict())?;
    println!("restored {} tensors into a fresh model", report.loaded.len());

    // 4. the restored model gives the same logit, bit for bit
    let logit_of = |m: &Cln0| -> Result<Vec<f32>> {
        let mut g = Graph::new();
        let v = m.forward_var(&mut ForwardCtx::new(&mut g), &input)?;
        Ok(v.host_data()?.to_vec())
    };
    let before = logit_of(&model)?;
    let after = logit_of(&fresh)?;
    assert_eq!(before, after, "the restored model must reproduce the logit");
    println!("logit before {before:?}");
    println!("logit after  {after:?}");
    println!("ok: restored forward is bit-identical");
    Ok(())
}
