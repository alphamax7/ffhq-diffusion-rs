//! F12 — family 3 of 5: the JEPA predictor and cosine loss.
//!
//! Every test compares the framework migration (`models::jepa::JepaPredictor` built on
//! the F06 layers, and `functional::cosine_loss` / `cosine_loss_grad`) with the
//! **unchanged** legacy host implementation (`jepa::predictor::JepaPredictor`,
//! `jepa::loss::cosine_loss` / `cosine_loss_grad`, `jepa::jepa_term`) on *identical*
//! weights, and then exercises the framework path end to end (optimizer update,
//! checkpoint round-trip, training).
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor (F04)
//! and every layer is host-only (F06), so there is no device path to compare and no GPU
//! check to skip. No legacy file is modified by F12 family 3; the legacy implementation
//! stays available as the reference.

use std::fs;

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::jepa::loss::{
    cosine_loss as legacy_cosine_loss, cosine_loss_grad as legacy_cosine_loss_grad,
};
use ffhq_diffusion_rs::jepa::predictor::JepaPredictor as LegacyPredictor;
use ffhq_diffusion_rs::jepa::{jepa_term, JepaConfig};
use ffhq_diffusion_rs::models::jepa::{JepaPredictor, JepaPredictorConfig};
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

/// A model and its legacy twin on the same weights (`w1, b1, w2, b2` flat order).
fn paired(d: usize, hidden: usize, seed: u64) -> (JepaPredictor, LegacyPredictor) {
    let legacy = LegacyPredictor::init(d, hidden, seed);
    let model = JepaPredictor::new(JepaPredictorConfig::new(d, hidden, seed)).expect("jepa");
    model.set_flat_parameters(&legacy.to_flat()).expect("copy the legacy weights");
    (model, legacy)
}

/// The framework gradients flattened in traversal order (`net.0.weight`, `net.0.bias`,
/// `net.2.weight`, `net.2.bias`) — the same order as the legacy `dparams`.
fn flat_grads(grads: &Gradients) -> Vec<f32> {
    let mut out = Vec::new();
    for name in ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"] {
        let g = grads.get(name).unwrap_or_else(|| panic!("no gradient for {name}"));
        out.extend_from_slice(g);
    }
    out
}

// =====================================================================================
// 1. State: stable names, shapes, and a config that is not learned state
// =====================================================================================

#[test]
fn the_model_names_its_parameters_like_the_traversal_specifies() {
    let model = JepaPredictor::new(JepaPredictorConfig::new(4, 7, 11)).expect("jepa");
    let names: Vec<(String, Vec<usize>)> = named_parameters(&model)
        .expect("named parameters")
        .into_iter()
        .map(|(n, p)| (n, p.shape().expect("shape").dims().to_vec()))
        .collect();
    assert_eq!(
        names,
        vec![
            ("net.0.weight".to_string(), vec![4, 7]),
            ("net.0.bias".to_string(), vec![7]),
            ("net.2.weight".to_string(), vec![7, 4]),
            ("net.2.bias".to_string(), vec![4]),
        ],
        "the F04 traversal names the two Linear layers inside the `net` Sequential"
    );
    assert_eq!(model.n_params().expect("n params"), 4 * 7 + 7 + 7 * 4 + 4);
    assert_eq!(model.module_type(), "JepaPredictor");

    let state_names: Vec<String> = named_state(&model)
        .expect("named state")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        state_names,
        vec!["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias"]
    );
    assert_eq!(model.config(), JepaPredictorConfig::new(4, 7, 11));
}

#[test]
fn two_builds_from_one_config_are_identical_and_a_zero_width_is_an_error() {
    let a = JepaPredictor::new(JepaPredictorConfig::new(4, 6, 99)).expect("a");
    let b = JepaPredictor::new(JepaPredictorConfig::new(4, 6, 99)).expect("b");
    assert_eq!(a.flat_parameters().expect("a"), b.flat_parameters().expect("b"));

    let c = JepaPredictor::new(JepaPredictorConfig::new(4, 6, 100)).expect("c");
    assert!(
        max_diff(&a.flat_parameters().expect("a"), &c.flat_parameters().expect("c")) > 0.0,
        "a different seed must give different weights"
    );

    for cfg in [
        JepaPredictorConfig::new(0, 4, 1),
        JepaPredictorConfig::new(4, 0, 1),
    ] {
        assert!(cfg.validate().is_err(), "{cfg:?} must be rejected");
        assert!(JepaPredictor::new(cfg).is_err(), "{cfg:?} must not build a model");
    }
}

#[test]
fn a_wrong_input_rank_or_width_is_a_structured_error_not_a_panic() {
    let model = JepaPredictor::new(JepaPredictorConfig::new(3, 4, 1)).expect("jepa");
    let mut g = Graph::new();
    let rank1 = g.leaf(tensor(&[3], &[1.0, 2.0, 3.0]), false);
    assert!(model.forward_var(&mut ForwardCtx::new(&mut g), &rank1).is_err());

    let mut g = Graph::new();
    let wrong = g.leaf(tensor(&[2, 5], &data(10, 1)), false);
    let err = model.forward_var(&mut ForwardCtx::new(&mut g), &wrong).expect_err("width 5");
    assert!(
        format!("{err}").contains("JepaPredictor"),
        "the error should name the model: {err}"
    );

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
        "models::jepa::JepaPredictor forward vs jepa::predictor::JepaPredictor forward",
    );
}

// =====================================================================================
// 3. Loss parity against the legacy cosine loss (bit-identical)
// =====================================================================================

#[test]
fn loss_parity_with_the_legacy_cosine_loss() {
    let (d, rows) = (5usize, 4usize);
    let pred = data(rows * d, 301);
    let target = data(rows * d, 311);
    let pt = tensor(&[rows, d], &pred);
    let tt = tensor(&[rows, d], &target);

    let got = F::cosine_loss(&pt, &tt).expect("cosine_loss");
    let got = got.host_data().expect("host")[0];
    let want = legacy_cosine_loss(&pred, &target, rows, d);
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "functional::cosine_loss {got} must match jepa::loss::cosine_loss {want} bit for bit"
    );

    let ggot = F::cosine_loss_grad(&pt, &tt).expect("cosine_loss_grad");
    let ggot = ggot.host_data().expect("host");
    let gwant = legacy_cosine_loss_grad(&pred, &target, rows, d);
    assert_eq!(
        ggot.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        gwant.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "functional::cosine_loss_grad must match jepa::loss::cosine_loss_grad bit for bit"
    );

    // shape contract: rank 2, matching shapes, non-empty
    assert!(F::cosine_loss(&tensor(&[rows * d], &pred), &tt).is_err());
    assert!(F::cosine_loss(&pt, &tensor(&[rows, d + 1], &data(rows * (d + 1), 1))).is_err());
    assert!(F::cosine_loss(&tensor(&[0, d], &[]), &tensor(&[0, d], &[])).is_err());
}

#[test]
fn the_functional_cosine_loss_grad_matches_finite_differences() {
    let (rows, d) = (4usize, 6usize);
    let pred: Vec<f32> = (0..rows * d).map(|i| ((i * 37) % 11) as f32 * 0.1 - 0.5).collect();
    let target: Vec<f32> = (0..rows * d).map(|i| ((i * 53) % 13) as f32 * 0.1 - 0.6).collect();
    let g = F::cosine_loss_grad(&tensor(&[rows, d], &pred), &tensor(&[rows, d], &target))
        .expect("grad")
        .host_data()
        .expect("host")
        .to_vec();
    let norm = g.iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!(norm > 0.0);
    let eps = 1e-3f32;
    let mut up = pred.clone();
    let mut dn = pred.clone();
    for i in 0..pred.len() {
        up[i] += eps * g[i] / norm;
        dn[i] -= eps * g[i] / norm;
    }
    let lu = F::cosine_loss(&tensor(&[rows, d], &up), &tensor(&[rows, d], &target))
        .expect("loss")
        .host_data()
        .expect("host")[0];
    let ld = F::cosine_loss(&tensor(&[rows, d], &dn), &tensor(&[rows, d], &target))
        .expect("loss")
        .host_data()
        .expect("host")[0];
    let num = (lu - ld) / (2.0 * eps);
    assert!(
        (num - norm).abs() < 0.02 * norm,
        "numeric {num} vs analytic {norm}"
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

    // dL/dpred from the functional cosine-loss gradient, seeded into the tape.
    let dpred = F::cosine_loss_grad(out.tensor(), &tensor(&[rows, d], &target)).expect("grad");
    g.backward_with_grad(&out, &dpred).expect("backward");
    let grads = Gradients::from_graph(&g, &params).expect("gradients");

    // legacy reference: the same dy through the legacy predictor's analytic backward.
    let dpred_legacy = legacy_cosine_loss_grad(
        &out.host_data().expect("host").to_vec(),
        &target,
        rows,
        d,
    );
    let (_dx, dparams) = legacy.backward(&xd, rows, &dpred_legacy);
    assert_close(
        &flat_grads(&grads),
        &dparams,
        1e-5,
        "JEPA predictor gradients vs the legacy backward",
    );
    assert_eq!(grads.len(), 4, "one gradient entry per trainable parameter");
}

// =====================================================================================
// 5. Full JEPA term parity (loss, dh and dparams) against jepa::jepa_term
// =====================================================================================

#[test]
fn jepa_term_parity_with_the_legacy_term() {
    let (rows, d, hidden, horizon) = (12usize, 8usize, 16usize, 3usize);
    let h = data(rows * d, 511);
    let cfg = JepaConfig { horizon, lambda: 1.0, hidden };
    let (model, legacy) = paired(d, hidden, 71);

    let jl = jepa_term(&legacy, &h, rows, d, &cfg).expect("legacy jepa_term");

    let n = rows - horizon;
    let xd = &h[..n * d];
    let target = &h[horizon * d..];

    let params = named_parameters(&model).expect("params");
    let mut g = Graph::new();
    let xv = g.leaf(tensor(&[n, d], xd), true);
    let pred = model.forward_var(&mut ForwardCtx::new(&mut g), &xv).expect("forward");
    let loss = F::cosine_loss(pred.tensor(), &tensor(&[n, d], target)).expect("loss");
    let dpred = F::cosine_loss_grad(pred.tensor(), &tensor(&[n, d], target)).expect("grad");
    g.backward_with_grad(&pred, &dpred).expect("backward");
    let grads = Gradients::from_graph(&g, &params).expect("grads");

    assert_eq!(
        loss.host_data().expect("host")[0].to_bits(),
        jl.loss.to_bits(),
        "the framework JEPA term loss must match jepa_term's loss bit for bit"
    );

    let dh = g
        .grad(&xv)
        .expect("grad")
        .expect("the hidden-state gradient")
        .host_data()
        .expect("host")
        .to_vec();
    assert_close(&dh, &jl.dh[..n * d], 1e-5, "dh (gradient wrt the hidden states)");
    assert_close(&flat_grads(&grads), &jl.dparams, 1e-5, "dparams");
}

// =====================================================================================
// 6. Optimizer-update parity over several steps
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
    let target_t = tensor(&[rows, d], &target);

    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) })
        .expect("adamw");

    let mut w = legacy.to_flat();
    let mut m = vec![0f32; w.len()];
    let mut v = vec![0f32; w.len()];

    let mut framework_losses = Vec::new();
    let mut reference_losses = Vec::new();
    for step in 1..=5usize {
        // framework path: forward -> functional cosine grad -> backward -> AdamW
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = F::cosine_loss(out.tensor(), &target_t).expect("loss");
        framework_losses.push(loss.host_data().expect("host")[0]);
        let dpred = F::cosine_loss_grad(out.tensor(), &target_t).expect("grad");
        g.backward_with_grad(&out, &dpred).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");

        // reference path: legacy forward -> legacy cosine grad -> legacy backward -> AdamW
        let p = LegacyPredictor::from_flat(d, hidden, &w).expect("legacy");
        let out_ref = p.forward(&xd, rows);
        reference_losses.push(legacy_cosine_loss(&out_ref, &target, rows, d));
        let dpred_ref = legacy_cosine_loss_grad(&out_ref, &target, rows, d);
        let (_dx, dparams) = p.backward(&xd, rows, &dpred_ref);
        adamw_reference(&mut w, &dparams, &mut m, &mut v, step, lr);

        let got = model.flat_parameters().expect("params");
        assert_close(&got, &w, 2e-5, &format!("weights after AdamW step {step}"));
        assert!(
            (framework_losses[step - 1] - reference_losses[step - 1]).abs() <= 1e-5,
            "loss at step {step}: framework {} vs reference {}",
            framework_losses[step - 1],
            reference_losses[step - 1]
        );
    }
}

// =====================================================================================
// 7. Checkpoint round-trip
// =====================================================================================

#[test]
fn a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly() {
    let (d, hidden, rows) = (4usize, 6usize, 3usize);
    let cfg = JepaPredictorConfig::new(d, hidden, 401);
    let model = JepaPredictor::new(cfg).expect("jepa");
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.1) })
        .expect("adamw");
    let xd = data(rows * d, 411);
    let target = data(rows * d, 421);
    let target_t = tensor(&[rows, d], &target);
    {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let dpred = F::cosine_loss_grad(out.tensor(), &target_t).expect("grad");
        g.backward_with_grad(&out, &dpred).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");
    }

    let forward_of = |m: &JepaPredictor| -> (Vec<f32>, f32) {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = m.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = F::cosine_loss(out.tensor(), &target_t).expect("loss");
        (
            out.host_data().expect("host").to_vec(),
            loss.host_data().expect("host")[0],
        )
    };
    let (out_before, loss_before) = forward_of(&model);

    let mut ck = Checkpoint::from_module(&model).expect("checkpoint");
    ck.set_config("model", "JepaPredictor");
    ck.set_config("d", &cfg.d.to_string());
    ck.set_config("hidden", &cfg.hidden.to_string());
    let path = std::env::temp_dir()
        .join(format!("micromind_f12_jepa_{}.chk", std::process::id()))
        .to_string_lossy()
        .to_string();
    ck.write_to(&path).expect("write");

    let back = Checkpoint::read_from(&path).expect("read");
    let _ = fs::remove_file(&path);

    let cfg2 = JepaPredictorConfig::new(
        back.config_value("d").expect("d").parse().expect("usize"),
        back.config_value("hidden").expect("hidden").parse().expect("usize"),
        999, // a different seed: the load, not the init, must decide the weights
    );
    let fresh = JepaPredictor::new(cfg2).expect("fresh");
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
// 8. The predictor trains end to end through the framework
// =====================================================================================

#[test]
fn the_predictor_trains_and_the_cosine_loss_falls() {
    let (d, hidden, rows) = (4usize, 8usize, 4usize);
    let model = JepaPredictor::new(JepaPredictorConfig::new(d, hidden, 7)).expect("jepa");
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })
        .expect("adamw");
    let xd = data(rows * d, 811);
    let target = data(rows * d, 821);
    let target_t = tensor(&[rows, d], &target);

    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..200 {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
        let loss = F::cosine_loss(out.tensor(), &target_t).expect("loss");
        let l = loss.host_data().expect("host")[0];
        if step == 0 {
            first = l;
        }
        last = l;
        let dpred = F::cosine_loss_grad(out.tensor(), &target_t).expect("grad");
        g.backward_with_grad(&out, &dpred).expect("backward");
        let grads = Gradients::from_graph(&g, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");
    }
    assert!(first.is_finite() && last.is_finite(), "loss {first} -> {last}");
    assert!(
        last < first * 0.5,
        "the JEPA predictor did not train: {first} -> {last}"
    );
}
