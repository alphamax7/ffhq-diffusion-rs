//! F12 — family 1 of 5: the tiny MLP example.
//!
//! `examples/tiny_mlp.rs` is the runnable example; this file is its evidence. Every
//! test compares the framework model (`models::mlp::TinyMlp`) with the **unchanged**
//! legacy host MLP `jepa::predictor::JepaPredictor` — the same
//! `silu(x W1 + b1) W2 + b2` written as flat host maths before the framework existed —
//! on *identical* weights, and then exercises the framework path end to end
//! (optimizer update, checkpoint round-trip).
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor
//! (F04) and every layer is host-only (F06), so there is no device path to compare and
//! no GPU check to skip. No legacy file is modified by F12 family 1; the legacy model
//! stays available as the reference.

use std::fs;

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::jepa::predictor::JepaPredictor;
use ffhq_diffusion_rs::models::{MlpConfig, TinyMlp};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Module};
use ffhq_diffusion_rs::nn::{named_parameters, named_state};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;

// ---- helpers ----------------------------------------------------------------------

fn tensor(shape: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_vec(Shape::from_slice(shape), data.to_vec()).expect("tensor")
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch: {} vs {}", a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    let d = max_diff(got, want);
    assert!(d <= tol, "{what}: max |got - want| = {d} > {tol}");
}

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

/// `mean((out - target)^2)` recorded on the autograd tape.
fn mse_loss(graph: &mut Graph, out: &Var, target: &[f32], rows: usize, cols: usize) -> Result<Var> {
    let t = graph.leaf(tensor(&[rows, cols], target), false);
    let neg = graph.mul_scalar(&t, -1.0)?;
    let diff = graph.add(out, &neg)?;
    let sq = graph.mul(&diff, &diff)?;
    graph.mean(&sq)
}

/// A model and its legacy twin on the same weights.
fn paired(d: usize, hidden: usize, seed: u64) -> (TinyMlp, JepaPredictor) {
    let legacy = JepaPredictor::init(d, hidden, seed);
    let model = TinyMlp::new(MlpConfig::new(d, hidden, d, seed)).expect("tiny mlp");
    model.set_flat_parameters(&legacy.to_flat()).expect("copy the legacy weights");
    (model, legacy)
}

// =====================================================================================
// 1. State: stable names, shapes, and a config that is not learned state
// =====================================================================================

#[test]
fn the_model_names_its_parameters_like_the_traversal_specifies() {
    let model = TinyMlp::new(MlpConfig::new(3, 5, 2, 11)).expect("tiny mlp");
    let names: Vec<(String, Vec<usize>)> = named_parameters(&model)
        .expect("named parameters")
        .into_iter()
        .map(|(n, p)| (n, p.shape().expect("shape").dims().to_vec()))
        .collect();
    assert_eq!(
        names,
        vec![
            ("net.0.weight".to_string(), vec![3, 5]),
            ("net.0.bias".to_string(), vec![5]),
            ("net.2.weight".to_string(), vec![5, 2]),
            ("net.2.bias".to_string(), vec![2]),
        ],
        "the F04 traversal names the two Linear layers inside the `net` Sequential"
    );
    assert_eq!(model.n_params().expect("n params"), 3 * 5 + 5 + 5 * 2 + 2);
    assert_eq!(model.module_type(), "TinyMlp");

    // the config is a plain field: it never appears in the learned state
    let state_names: Vec<String> = named_state(&model)
        .expect("named state")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        state_names,
        vec!["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"]
    );
    assert_eq!(model.config(), MlpConfig::new(3, 5, 2, 11));
}

#[test]
fn two_builds_from_one_config_are_identical_and_a_zero_width_is_an_error() {
    let a = TinyMlp::new(MlpConfig::new(4, 6, 4, 99)).expect("a");
    let b = TinyMlp::new(MlpConfig::new(4, 6, 4, 99)).expect("b");
    assert_eq!(a.flat_parameters().expect("a"), b.flat_parameters().expect("b"));

    let c = TinyMlp::new(MlpConfig::new(4, 6, 4, 100)).expect("c");
    assert!(
        max_diff(&a.flat_parameters().expect("a"), &c.flat_parameters().expect("c")) > 0.0,
        "a different seed must give different weights"
    );

    for cfg in [
        MlpConfig::new(0, 4, 4, 1),
        MlpConfig::new(4, 0, 4, 1),
        MlpConfig::new(4, 4, 0, 1),
    ] {
        assert!(cfg.validate().is_err(), "{cfg:?} must be rejected");
        assert!(TinyMlp::new(cfg).is_err(), "{cfg:?} must not build a model");
    }
}

#[test]
fn a_wrong_input_rank_or_width_is_a_structured_error_not_a_panic() {
    let model = TinyMlp::new(MlpConfig::new(3, 4, 2, 1)).expect("tiny mlp");
    let mut g = Graph::new();
    let rank1 = g.leaf(tensor(&[3], &[1.0, 2.0, 3.0]), false);
    assert!(model.forward_var(&mut ForwardCtx::new(&mut g), &rank1).is_err());

    let mut g = Graph::new();
    let wrong = g.leaf(tensor(&[2, 5], &data(10, 1)), false);
    let err = model.forward_var(&mut ForwardCtx::new(&mut g), &wrong).expect_err("width 5");
    assert!(
        format!("{err}").contains("TinyMlp"),
        "the error should name the model: {err}"
    );

    // a flat slice of the wrong length writes nothing
    let before = model.flat_parameters().expect("params");
    assert!(model.set_flat_parameters(&[0.0; 3]).is_err());
    assert_eq!(model.flat_parameters().expect("params"), before);
}

// =====================================================================================
// 2. Forward parity against the legacy JepaPredictor on identical weights
// =====================================================================================

#[test]
fn forward_parity_with_the_legacy_jepa_predictor() {
    let (d, hidden, rows) = (4usize, 6usize, 3usize);
    let (model, legacy) = paired(d, hidden, 221);
    assert_eq!(
        model.flat_parameters().expect("params"),
        legacy.to_flat(),
        "the flat parameter order is the legacy w1, b1, w2, b2 order"
    );

    let xd = data(rows * d, 231);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let y = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    assert_eq!(y.shape().dims(), &[rows, d]);
    assert_close(
        y.host_data().expect("host"),
        &legacy.forward(&xd, rows),
        1e-5,
        "TinyMlp forward vs jepa::predictor::JepaPredictor forward",
    );
}

// =====================================================================================
// 3. Loss parity against the F05 functional reference
// =====================================================================================

#[test]
fn loss_parity_with_the_functional_mse() {
    let (d, hidden, rows) = (4usize, 6usize, 3usize);
    let (model, _legacy) = paired(d, hidden, 221);
    let xd = data(rows * d, 241);
    let target = data(rows * d, 251);

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    let loss = mse_loss(&mut g, &out, &target, rows, d).expect("mse");
    let got = loss.host_data().expect("host")[0];

    let want = F::mse_loss(out.tensor(), &tensor(&[rows, d], &target)).expect("mse");
    let want = want.host_data().expect("host")[0];
    assert!(
        (got - want).abs() <= 1e-6,
        "the tape loss {got} differs from functional::mse_loss {want}"
    );
}

// =====================================================================================
// 4. Gradient parity against the legacy backward
// =====================================================================================

#[test]
fn gradient_parity_with_the_legacy_jepa_backward() {
    let (d, hidden, rows) = (4usize, 6usize, 3usize);
    let (model, legacy) = paired(d, hidden, 221);
    let xd = data(rows * d, 261);
    let target = data(rows * d, 271);

    let params = named_parameters(&model).expect("params");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    let loss = mse_loss(&mut g, &out, &target, rows, d).expect("mse");
    g.backward(&loss).expect("backward");
    let grads = Gradients::from_graph(&g, &params).expect("gradients");

    // the legacy reference: dy = d mean((out - target)^2) / d out = 2(out - target)/n
    let n = (rows * d) as f32;
    let outv = out.host_data().expect("host").to_vec();
    let dy: Vec<f32> = outv
        .iter()
        .zip(target.iter())
        .map(|(&o, &t)| 2.0 * (o - t) / n)
        .collect();
    let (_dx, dparams) = legacy.backward(&xd, rows, &dy);

    let (dw1, rest) = dparams.split_at(d * hidden);
    let (db1, rest) = rest.split_at(hidden);
    let (dw2, db2) = rest.split_at(hidden * d);
    for (name, want) in [
        ("net.0.weight", dw1),
        ("net.0.bias", db1),
        ("net.2.weight", dw2),
        ("net.2.bias", db2),
    ] {
        let got = grads.get(name).unwrap_or_else(|| panic!("no gradient for {name}"));
        assert_close(got, want, 1e-5, &format!("gradient of {name}"));
    }
    assert_eq!(grads.len(), 4, "one gradient entry per trainable parameter");
}

// =====================================================================================
// 5. Optimizer-update parity over several steps
// =====================================================================================

/// One AdamW step on a flat parameter vector, the formula of `docs/OPTIM_CONTRACT.md`.
fn adamw_reference(w: &mut [f32], grad: &[f32], m: &mut [f32], v: &mut [f32], t: usize, lr: f32) {
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let bc1 = 1.0 - b1.powi(t as i32);
    let bc2 = 1.0 - b2.powi(t as i32);
    for i in 0..w.len() {
        let gi = grad[i];
        m[i] = b1 * m[i] + (1.0 - b1) * gi;
        v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        w[i] -= lr * (mh / (vh.sqrt() + eps));
    }
}

#[test]
fn optimizer_update_parity_against_a_manual_adamw_reference() {
    let (d, hidden, rows) = (3usize, 5usize, 4usize);
    let lr = 0.05f32;
    let (model, legacy) = paired(d, hidden, 313);
    let xd = data(rows * d, 323);
    let target = data(rows * d, 333);

    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) })
        .expect("adamw");

    // the reference state: flat weights plus the two moment buffers
    let mut w = legacy.to_flat();
    let mut m = vec![0f32; w.len()];
    let mut v = vec![0f32; w.len()];
    let n = (rows * d) as f32;

    let mut framework_losses = Vec::new();
    let mut reference_losses = Vec::new();
    for step in 1..=5usize {
        // framework path: graph -> loss -> backward -> AdamW
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = mse_loss(&mut g, &out, &target, rows, d).expect("mse");
        framework_losses.push(loss.host_data().expect("host")[0]);
        g.backward(&loss).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");

        // reference path: legacy forward -> analytic dy -> legacy backward -> manual AdamW
        let p = JepaPredictor::from_flat(d, hidden, &w).expect("legacy");
        let out_ref = p.forward(&xd, rows);
        let l: f32 = out_ref
            .iter()
            .zip(target.iter())
            .map(|(&o, &t)| (o - t) * (o - t))
            .sum::<f32>()
            / n;
        reference_losses.push(l);
        let dy: Vec<f32> = out_ref
            .iter()
            .zip(target.iter())
            .map(|(&o, &t)| 2.0 * (o - t) / n)
            .collect();
        let (_dx, dparams) = p.backward(&xd, rows, &dy);
        adamw_reference(&mut w, &dparams, &mut m, &mut v, step, lr);

        let got = model.flat_parameters().expect("params");
        assert_close(
            &got,
            &w,
            2e-5,
            &format!("weights after AdamW step {step}"),
        );
        assert!(
            (framework_losses[step - 1] - reference_losses[step - 1]).abs() <= 1e-5,
            "loss at step {step}: framework {} vs reference {}",
            framework_losses[step - 1],
            reference_losses[step - 1]
        );
    }
    assert!(
        framework_losses[4] < framework_losses[0],
        "the model must actually train: {:?}",
        framework_losses
    );
}

// =====================================================================================
// 6. Checkpoint round-trip
// =====================================================================================

#[test]
fn a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly() {
    let (d, hidden, rows) = (4usize, 6usize, 3usize);
    let cfg = MlpConfig::new(d, hidden, d, 401);
    let model = TinyMlp::new(cfg).expect("tiny mlp");
    // train one step so the parameters are no longer the initial values
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.1) })
        .expect("adamw");
    let xd = data(rows * d, 411);
    let target = data(rows * d, 421);
    {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = mse_loss(&mut g, &out, &target, rows, d).expect("mse");
        g.backward(&loss).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");
    }

    let forward_of = |m: &TinyMlp| -> (Vec<f32>, f32) {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = m.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = mse_loss(&mut g, &out, &target, rows, d).expect("mse");
        (
            out.host_data().expect("host").to_vec(),
            loss.host_data().expect("host")[0],
        )
    };
    let (out_before, loss_before) = forward_of(&model);

    // write the checkpoint: state + config, as F10 prescribes
    let mut ck = Checkpoint::from_module(&model).expect("checkpoint");
    ck.set_config("model", "TinyMlp");
    ck.set_config("in_dim", &cfg.in_dim.to_string());
    ck.set_config("hidden_dim", &cfg.hidden_dim.to_string());
    ck.set_config("out_dim", &cfg.out_dim.to_string());
    let path = std::env::temp_dir()
        .join(format!("micromind_f12_tiny_mlp_{}.chk", std::process::id()))
        .to_string_lossy()
        .to_string();
    ck.write_to(&path).expect("write");

    let back = Checkpoint::read_from(&path).expect("read");
    let _ = fs::remove_file(&path);

    // the config in the file rebuilds the same architecture; the state loads strictly
    let cfg2 = MlpConfig::new(
        back.config_value("in_dim").expect("in_dim").parse().expect("usize"),
        back.config_value("hidden_dim").expect("hidden_dim").parse().expect("usize"),
        back.config_value("out_dim").expect("out_dim").parse().expect("usize"),
        999, // a different seed: the load, not the init, must decide the weights
    );
    let fresh = TinyMlp::new(cfg2).expect("fresh");
    assert!(
        max_diff(&fresh.flat_parameters().expect("p"), &model.flat_parameters().expect("p")) > 0.0,
        "the fresh model starts from different weights"
    );
    let report = back.load_state_into(&fresh, &LoadOptions::strict()).expect("load");
    assert_eq!(report.loaded.len(), 4);
    assert!(report.missing.is_empty() && report.unexpected.is_empty());

    let (out_after, loss_after) = forward_of(&fresh);
    assert_eq!(out_after, out_before, "the restored forward must be bit-identical");
    assert_eq!(loss_after, loss_before, "the restored loss must be bit-identical");
}

// =====================================================================================
// 7. The model trains end to end through the framework
// =====================================================================================

#[test]
fn the_tiny_mlp_trains_and_the_loss_falls() {
    let cfg = MlpConfig::new(2, 8, 1, 7);
    let model = TinyMlp::new(cfg).expect("tiny mlp");
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })
        .expect("adamw");

    // y = 2*x0 - 3*x1 + 1 on four fixed rows
    let xs: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5];
    let ys: Vec<f32> = xs.chunks_exact(2).map(|r| 2.0 * r[0] - 3.0 * r[1] + 1.0).collect();
    let rows = 4usize;

    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..200 {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, 2], &xs), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = mse_loss(&mut g, &out, &ys, rows, 1).expect("mse");
        let l = loss.host_data().expect("host")[0];
        if step == 0 {
            first = l;
        }
        last = l;
        g.backward(&loss).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");
    }
    assert!(first.is_finite() && last.is_finite(), "loss {first} -> {last}");
    assert!(last < first * 0.5, "the tiny MLP did not train: {first} -> {last}");
}

// =====================================================================================
// 8. Source rules for the new layer
// =====================================================================================

/// Drop `//` and `/* */` comments, so the rules are checked against code only.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if depth > 0 {
            if c == '*' && next == Some('/') {
                depth -= 1;
                i += 2;
                continue;
            }
            if c == '/' && next == Some('*') {
                depth += 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            depth += 1;
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

#[test]
fn models_layer_source_rules() {
    let allowed = ["core", "tensor", "autograd", "functional", "nn", "models"];
    let mut seen = 0usize;
    for entry in fs::read_dir("src/models").expect("read src/models") {
        let path = entry.expect("entry").path();
        if path.extension().map(|e| e != "rs").unwrap_or(true) {
            continue;
        }
        seen += 1;
        let name = path.to_string_lossy().replace('\\', "/");
        let text = strip_comments(&fs::read_to_string(&path).expect("read"));

        // dependency rule: L9 models -> core, tensor, autograd, functional, nn, itself
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let m: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                allowed.contains(&m.as_str()),
                "{name} refers to crate::{m}; models may use core, tensor, autograd, functional, nn and itself only"
            );
            rest = after;
        }

        // the framework invariants of the new layer
        assert!(!text.contains("unsafe"), "{name} contains `unsafe`");
        assert!(!text.contains("std::env"), "{name} reads the environment");
        assert!(!text.contains("static mut"), "{name} declares a `static mut`");
        assert!(!text.contains("thread_local!"), "{name} uses a thread-local");
        assert!(!text.contains(".unwrap("), "{name} calls unwrap()");
        assert!(!text.contains(".expect("), "{name} calls expect()");
        assert!(!text.contains("panic!("), "{name} calls panic!()");
        for sym in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult"] {
            assert!(!text.contains(sym), "{name} names the CUDA symbol `{sym}`");
        }
    }
    assert!(seen >= 2, "expected src/models to hold the module and the mlp, found {seen}");
}
