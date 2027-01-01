//! F16 — graph reasoning: directed-graph reachability, verified by the BFS oracle.
//!
//! ```text
//! cargo run --example graph_reasoning
//! ```
//!
//! It is the graph counterpart of `examples/math_task.rs`, and it uses the K2 data
//! recipe that the Cycle 009/010 experiment froze:
//!
//! 1. generate positive graphs (a planted path of exactly `p` edges, accepted only when
//!    BFS confirms the shortest path is `p`) and degree-preserving negative rewires
//!    (accepted only when BFS confirms the target is unreachable) — `k2::graph`;
//! 2. encode each graph into the 32-slot `K2GraphInput` (flags, adjacency, active mask)
//!    with an explicit node → slot map — `k2::data::encode_graph`;
//! 3. train `models::k2::Cln0` (the Cognitive Loop Network) with the framework BCE loss
//!    and `optim::AdamW`;
//! 4. report the accuracy of the trained model against the oracle's label.
//!
//! The dataset is tiny and the model is small: this is an API walk-through, not an
//! evaluation. The frozen Cycle 010 experiment and its artifacts are untouched, and
//! nothing here is evidence about reasoning.
//!
//! **CPU only** and deterministic.

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::core::error::{Error, Result};
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::k2::data::{encode_graph, random_slot_map};
use ffhq_diffusion_rs::k2::graph::MAX_NODES;
use ffhq_diffusion_rs::k2::graph::{bfs, gen_negative, gen_positive, Sample};
use ffhq_diffusion_rs::models::k2::{Cln0, Cln0Config, K2GraphInput};
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{clip_grad_norm, AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;
use ffhq_diffusion_rs::unet::Rng;

/// One example: the encoded graph input and the oracle's label.
struct Example {
    input: K2GraphInput,
    label: bool,
}

/// Encode a sample with a random but deterministic node → slot map.
fn encode(s: &Sample, rng: &mut Rng) -> Result<K2GraphInput> {
    let map = random_slot_map(rng, s.n);
    let g = encode_graph(s, &map).map_err(Error::Other)?;
    let mask: Vec<f32> = g.mask.iter().map(|m| *m as f32).collect();
    K2GraphInput::new(MAX_NODES, g.flags, g.adj, mask)
}

/// Build `count` positives and their degree-preserving negatives.
fn build(count: usize, n: usize, p: usize, seed: u64) -> Result<Vec<Example>> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    let mut made = 0usize;
    while made < count {
        let Some(pos) = gen_positive(&mut rng, n, p, 0.5) else { continue };
        // the generator plants a path of p edges; BFS must confirm the shortest distance
        if bfs(&pos.adj, pos.src, pos.dst) != Some(p) {
            continue;
        }
        let Some(neg) = gen_negative(&mut rng, &pos) else { continue };
        if bfs(&neg.adj, neg.src, neg.dst).is_some() {
            continue; // a negative is only a negative when BFS says so
        }
        out.push(Example { input: encode(&pos, &mut rng)?, label: pos.label });
        out.push(Example { input: encode(&neg, &mut rng)?, label: neg.label });
        made += 1;
    }
    Ok(out)
}

/// One forward pass: the logit of the model for one example.
fn logit_of(model: &Cln0, ex: &Example) -> Result<f32> {
    let mut g = Graph::new();
    let v = model.forward_var(&mut ForwardCtx::new(&mut g), &ex.input)?;
    Ok(v.host_data()?[0])
}

fn main() -> Result<()> {
    let n = 6usize; // nodes per graph
    let p = 3usize; // planted path length
    let pairs = 8usize; // positives (each with one negative)
    let seed = 1234u64;

    // ---------------------------------------------------------------------------------
    // 1. verified data: the generator and the BFS oracle
    // ---------------------------------------------------------------------------------
    let data = build(pairs, n, p, seed)?;
    let positives = data.iter().filter(|e| e.label).count();
    let negatives = data.len() - positives;
    println!("built {} examples: {positives} reachable, {negatives} unreachable", data.len());
    println!("every label was checked by the BFS oracle before the example was kept");

    // ---------------------------------------------------------------------------------
    // 2. the model
    // ---------------------------------------------------------------------------------
    let cfg = Cln0Config::new(MAX_NODES, 16, 4, 2, 2, 32, 2, 7);
    let model = Cln0::new(cfg)?;
    let params = named_parameters(&model)?;
    println!(
        "{} with {} parameter tensors, {} trainable scalars",
        model.module_type(),
        params.len(),
        model.n_params()?
    );

    // ---------------------------------------------------------------------------------
    // 3. train: per example, forward -> BCE loss -> backward -> AdamW
    // ---------------------------------------------------------------------------------
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.01) })?;
    let epochs = 40usize;
    for epoch in 0..epochs {
        // one full-batch step: accumulate the gradient of every example, clip, step
        let mut batch = Gradients::new();
        let mut epoch_loss = 0.0f32;
        for ex in &data {
            let target = Tensor::from_vec(Shape::new(vec![1, 1]), vec![ex.label as u8 as f32])?;
            let mut g = Graph::new();
            let logit = model.forward_var(&mut ForwardCtx::new(&mut g), &ex.input)?;
            let lt = Tensor::from_vec(Shape::new(vec![1, 1]), logit.host_data()?.to_vec())?;
            let loss = F::bce_with_logits(&lt, &target)?;
            epoch_loss += loss.host_data()?[0];
            let dlogit = F::bce_with_logits_grad(&lt, &target)?;
            g.backward_with_grad(&logit, &dlogit)?;
            batch.accumulate(&Gradients::from_graph(&g, &params)?)?;
        }
        let clip = clip_grad_norm(&mut batch, 1.0)?;   // global-norm clip at 1.0
        let report = opt.step(&params, &batch)?;
        if epoch % 8 == 0 || epoch + 1 == epochs {
            println!(
                "epoch {epoch:>2}  mean bce loss {:.4}  grad_norm {:.3}  clipped {}  applied {}",
                epoch_loss / data.len() as f32,
                clip.total_norm,
                clip.clipped,
                report.applied
            );
        }
    }

    // ---------------------------------------------------------------------------------
    // 4. accuracy against the oracle's labels
    // ---------------------------------------------------------------------------------
    let mut correct = 0usize;
    let mut pos_correct = 0usize;
    let mut neg_correct = 0usize;
    for ex in &data {
        let logit = logit_of(&model, ex)?;
        let predicted = logit > 0.0;
        if predicted == ex.label {
            correct += 1;
            if ex.label {
                pos_correct += 1;
            } else {
                neg_correct += 1;
            }
        }
    }
    println!(
        "\naccuracy on the {} training graphs: {:.3} ({correct}/{}), reachable {}/{}, unreachable {}/{}",
        data.len(),
        correct as f64 / data.len() as f64,
        data.len(),
        pos_correct,
        positives,
        neg_correct,
        negatives
    );
    println!(
        "note: the graphs are the ones the model trained on, and the sample is tiny.\n\
         This shows the API, not a generalisation result; the frozen Cycle 010 experiment\n\
         and its evidence are unchanged."
    );
    println!("ok: graph_reasoning ran on the CPU");
    Ok(())
}
