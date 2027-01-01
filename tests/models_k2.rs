//! F12 — family 5 of 5: the K2 models (CLN-0, the looped Transformer and the deep
//! Transformer).
//!
//! Every test compares the framework migration (`models::k2::{Cln0, Looped, Deep}` built
//! on the F04 `Module`/`Parameter` state and the F06 layers, plus the functional BCE
//! loss `functional::bce_with_logits` / `bce_with_logits_grad`) with the **unchanged**
//! legacy host implementation (`k2::model::{Cln0, Looped, Deep, bce_with_logits,
//! bce_grad}`) on *identical* weights, and then exercises the framework path end to end
//! (optimizer update, checkpoint round-trip).
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor (F04)
//! and every layer is host-only (F06), so there is no device path to compare and no GPU
//! check to skip. No legacy file is modified by F12 family 5; `src/k2/*` stays the
//! reference and the Cycle 010 artifacts (`k2/*.json`, `k2/PROTOCOL.md`,
//! `k2/CYCLE010_MANIFEST.sha256`) are untouched and unread by this file.
//!
//! Nothing in this file claims that a K2 model was evaluated for general reasoning: the
//! tests check numerical parity with the legacy models, nothing more.

use std::fs;

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::k2::model as legacy;
use ffhq_diffusion_rs::models::k2::{
    Cln0, Cln0Config, Deep, DeepConfig, K2GraphInput, Looped, LoopedConfig,
};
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

/// A tiny deterministic graph input over `l` active slots: a random edge set, source
/// slot 0, target slot `l - 1`. Mirrors `tests/k2_model.rs::tiny_graph`.
fn tiny_graph(l: usize, seed: u64) -> data::GraphInput {
    let mut s = seed.wrapping_mul(2) | 1;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 33) as u32 as f32) / 2147483648.0
    };
    let mut flags = vec![0f32; l * data::FLAGS];
    let mut adj = vec![0f32; l * l];
    let mut mask = vec![0u8; l];
    for i in 0..l {
        mask[i] = 1;
        flags[i * data::FLAGS + 2] = 1.0;
        for j in 0..l {
            if i != j && next() < 0.35 {
                adj[i * l + j] = 1.0;
            }
        }
    }
    flags[0] = 1.0;
    flags[(l - 1) * data::FLAGS + 1] = 1.0;
    data::GraphInput { flags, adj, mask }
}

/// The framework view of a legacy graph input.
fn k2_input(g: &data::GraphInput, slots: usize) -> K2GraphInput {
    let mask: Vec<f32> = g.mask.iter().map(|m| if *m == 0 { 0.0 } else { 1.0 }).collect();
    K2GraphInput::new(slots, g.flags.clone(), g.adj.clone(), mask).expect("K2GraphInput")
}

fn cln0_cfg(seed: u64) -> Cln0Config {
    Cln0Config::new(4, 8, 3, 2, 2, 12, 2, seed)
}

fn cln0_legacy_cfg() -> legacy::Cln0Config {
    legacy::Cln0Config { slots: 4, d: 8, k: 3, heads: 2, cycles: 2, d_ff: 12, enc_hops: 2 }
}

fn looped_cfg(seed: u64) -> LoopedConfig {
    LoopedConfig::new(5, 8, 2, 3, 12, 2, seed)
}

fn looped_legacy_cfg() -> legacy::LoopedConfig {
    legacy::LoopedConfig { slots: 5, d: 8, heads: 2, cycles: 3, d_ff: 12, enc_hops: 2 }
}

fn deep_cfg(seed: u64) -> DeepConfig {
    DeepConfig::new(5, 8, 2, 3, 12, 2, seed)
}

fn deep_legacy_cfg() -> legacy::DeepConfig {
    legacy::DeepConfig { slots: 5, d: 8, heads: 2, layers: 3, d_ff: 12, enc_hops: 2 }
}

/// The flat gradient vector in traversal order.
fn flat_grads(model: &dyn Module, grads: &Gradients) -> Vec<f32> {
    let mut out = Vec::new();
    for (name, _) in named_parameters(model).expect("named parameters") {
        let g = grads.get(&name).unwrap_or_else(|| panic!("no gradient for {name}"));
        out.extend_from_slice(g);
    }
    out
}

// =====================================================================================
// 1. State: the traversal names the parameters in the legacy flat order
// =====================================================================================

#[test]
fn the_models_name_their_parameters_like_the_traversal_specifies() {
    let m = Cln0::new(cln0_cfg(1)).expect("cln0");
    assert_eq!(m.module_type(), "Cln0");
    let names: Vec<String> = named_parameters(&m)
        .expect("named parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        names,
        vec![
            "enc.flag.weight".to_string(),
            "enc.flag.bias".to_string(),
            "enc.self_proj_0.weight".to_string(),
            "enc.self_proj_1.weight".to_string(),
            "enc.nbr_proj_0.weight".to_string(),
            "enc.nbr_proj_1.weight".to_string(),
            "enc.hop_bias_0".to_string(),
            "enc.hop_bias_1".to_string(),
            "lat".to_string(),
            "ca.ln.weight".to_string(),
            "ca.ln.bias".to_string(),
            "ca.wq.weight".to_string(),
            "ca.wk.weight".to_string(),
            "ca.wv.weight".to_string(),
            "ca.wo.weight".to_string(),
            "sa.ln.weight".to_string(),
            "sa.ln.bias".to_string(),
            "sa.wq.weight".to_string(),
            "sa.wk.weight".to_string(),
            "sa.wv.weight".to_string(),
            "sa.wo.weight".to_string(),
            "mlp.ln.weight".to_string(),
            "mlp.ln.bias".to_string(),
            "mlp.w1.weight".to_string(),
            "mlp.w1.bias".to_string(),
            "mlp.w2.weight".to_string(),
            "mlp.w2.bias".to_string(),
            "head.weight".to_string(),
            "head.bias".to_string(),
        ],
        "the F04 traversal names the CLN-0 state in the legacy to_flat order"
    );
    let l = Looped::new(looped_cfg(1)).expect("looped");
    let lnames: Vec<String> = named_parameters(&l)
        .expect("named parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        lnames,
        vec![
            "enc.flag.weight".to_string(),
            "enc.flag.bias".to_string(),
            "enc.self_proj_0.weight".to_string(),
            "enc.self_proj_1.weight".to_string(),
            "enc.nbr_proj_0.weight".to_string(),
            "enc.nbr_proj_1.weight".to_string(),
            "enc.hop_bias_0".to_string(),
            "enc.hop_bias_1".to_string(),
            "attn.ln.weight".to_string(),
            "attn.ln.bias".to_string(),
            "attn.wq.weight".to_string(),
            "attn.wk.weight".to_string(),
            "attn.wv.weight".to_string(),
            "attn.wo.weight".to_string(),
            "mlp.ln.weight".to_string(),
            "mlp.ln.bias".to_string(),
            "mlp.w1.weight".to_string(),
            "mlp.w1.bias".to_string(),
            "mlp.w2.weight".to_string(),
            "mlp.w2.bias".to_string(),
            "head.weight".to_string(),
            "head.bias".to_string(),
        ],
        "the looped Transformer's state, in the legacy to_flat order"
    );
    let d = Deep::new(deep_cfg(1)).expect("deep");
    let dnames: Vec<String> = named_state(&d)
        .expect("named state")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(dnames.contains(&"block_0.attn.wq.weight".to_string()));
    assert!(dnames.contains(&"block_2.mlp.w2.bias".to_string()));
    assert_eq!(d.blocks().len(), 3);

    // the state size is the legacy flat size for every model
    assert_eq!(
        m.n_params().expect("n"),
        legacy::Cln0::init(cln0_legacy_cfg(), 1).to_flat().len()
    );
    assert_eq!(
        l.n_params().expect("n"),
        legacy::Looped::init(looped_legacy_cfg(), 1).to_flat().len()
    );
    assert_eq!(
        d.n_params().expect("n"),
        legacy::Deep::init(deep_legacy_cfg(), 1).to_flat().len()
    );
}

#[test]
fn two_builds_from_one_config_are_identical_and_a_bad_config_is_an_error() {
    let a = Cln0::new(cln0_cfg(7)).expect("a");
    let b = Cln0::new(cln0_cfg(7)).expect("b");
    assert_eq!(a.flat_parameters().expect("a"), b.flat_parameters().expect("b"));
    let c = Cln0::new(cln0_cfg(8)).expect("c");
    assert!(max_diff(&a.flat_parameters().expect("a"), &c.flat_parameters().expect("c")) > 0.0);

    // a width that is not a multiple of the head count is rejected
    assert!(Cln0Config::new(4, 8, 3, 3, 2, 12, 2, 1).validate().is_err());
    assert!(Cln0::new(Cln0Config::new(4, 8, 3, 3, 2, 12, 2, 1)).is_err());
    assert!(LoopedConfig::new(5, 8, 3, 3, 12, 2, 1).validate().is_err());
    assert!(DeepConfig::new(5, 8, 3, 3, 12, 2, 1).validate().is_err());
    // zero dimensions are rejected
    assert!(Cln0Config::new(0, 8, 3, 2, 2, 12, 2, 1).validate().is_err());
    assert!(LoopedConfig::new(5, 0, 2, 3, 12, 2, 1).validate().is_err());
    assert!(DeepConfig::new(5, 8, 2, 0, 12, 2, 1).validate().is_err());

    // a flat vector of the wrong length writes nothing
    let before = a.flat_parameters().expect("params");
    assert!(a.set_flat_parameters(&[0.0; 3]).is_err());
    assert_eq!(a.flat_parameters().expect("params"), before);
}

#[test]
fn a_wrong_input_shape_is_a_structured_error_not_a_panic() {
    let model = Cln0::new(cln0_cfg(1)).expect("cln0");
    // an input with the wrong number of slots is rejected by name
    let g = tiny_graph(5, 3);
    let input = k2_input(&g, 5);
    let mut gr = Graph::new();
    let err = model
        .forward_var(&mut ForwardCtx::new(&mut gr), &input)
        .expect_err("5 slots for a 4-slot model");
    assert!(
        format!("{err}").contains("Cln0"),
        "the error should name the model: {err}"
    );

    // the input constructor validates its three buffers
    assert!(K2GraphInput::new(0, vec![], vec![], vec![]).is_err());
    assert!(K2GraphInput::new(2, vec![0.0; 5], vec![0.0; 4], vec![1.0; 2]).is_err());
    assert!(K2GraphInput::new(2, vec![0.0; 6], vec![0.0; 3], vec![1.0; 2]).is_err());
    assert!(K2GraphInput::new(2, vec![0.0; 6], vec![0.0; 4], vec![1.0; 1]).is_err());
    assert!(K2GraphInput::new(2, vec![0.0; 6], vec![0.0; 4], vec![2.0; 2]).is_err());
    assert!(K2GraphInput::new(2, vec![0.0; 6], vec![0.0; 4], vec![0.0; 2]).is_err());
}

// =====================================================================================
// 2. Forward parity against the legacy models on identical weights
// =====================================================================================

#[test]
fn forward_parity_with_the_legacy_cln0() {
    let lcfg = cln0_legacy_cfg();
    let lg = legacy::Cln0::init(lcfg, 3);
    let model = Cln0::new(cln0_cfg(99)).expect("cln0");
    model.set_flat_parameters(&lg.to_flat()).expect("copy legacy weights");
    assert_eq!(
        model.flat_parameters().expect("params"),
        lg.to_flat(),
        "the flat parameter order is the legacy Cln0::to_flat order"
    );

    let g = tiny_graph(lcfg.slots, 17);
    let input = k2_input(&g, lcfg.slots);
    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    assert_eq!(logit.shape().dims(), &[1, 1]);
    let (want, _cache) = lg.forward(&g, 1.0);
    let got = logit.host_data().expect("host")[0];
    assert_close(&[got], &[want], 1e-5, "models::k2::Cln0 logit vs k2::model::Cln0 forward");
    println!("cln0 forward: framework {got:.7} legacy {want:.7} diff {:.2e}", (got - want).abs());
}

#[test]
fn forward_parity_with_the_legacy_looped() {
    let lcfg = looped_legacy_cfg();
    let lg = legacy::Looped::init(lcfg, 3);
    let model = Looped::new(looped_cfg(99)).expect("looped");
    model.set_flat_parameters(&lg.to_flat()).expect("copy legacy weights");
    assert_eq!(model.flat_parameters().expect("params"), lg.to_flat());

    let g = tiny_graph(lcfg.slots, 23);
    let input = k2_input(&g, lcfg.slots);
    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let (want, _cache) = lg.forward(&g);
    let got = logit.host_data().expect("host")[0];
    assert_close(&[got], &[want], 1e-5, "models::k2::Looped logit vs k2::model::Looped forward");
    println!("looped forward: framework {got:.7} legacy {want:.7} diff {:.2e}", (got - want).abs());
}

#[test]
fn forward_parity_with_the_legacy_deep() {
    let lcfg = deep_legacy_cfg();
    let lg = legacy::Deep::init(lcfg, 3);
    let model = Deep::new(deep_cfg(99)).expect("deep");
    model.set_flat_parameters(&lg.to_flat()).expect("copy legacy weights");
    assert_eq!(model.flat_parameters().expect("params"), lg.to_flat());

    let g = tiny_graph(lcfg.slots, 29);
    let input = k2_input(&g, lcfg.slots);
    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let (want, _cache) = lg.forward(&g);
    let got = logit.host_data().expect("host")[0];
    assert_close(&[got], &[want], 1e-5, "models::k2::Deep logit vs k2::model::Deep forward");
    println!("deep forward: framework {got:.7} legacy {want:.7} diff {:.2e}", (got - want).abs());
}

#[test]
fn a_slot_permutation_leaves_the_logit_unchanged() {
    // The encoder is permutation-equivariant and the pooled readout averages the K
    // latent slots (CLN-0) or the active slots (looped/deep), so relabelling the slots
    // must leave the logit unchanged: this is the invariant the legacy encoder was
    // designed for, checked on the framework model.
    let lcfg = cln0_legacy_cfg();
    let lg = legacy::Cln0::init(lcfg, 5);
    let model = Cln0::new(cln0_cfg(1)).expect("cln0");
    model.set_flat_parameters(&lg.to_flat()).expect("weights");

    let l = lcfg.slots;
    let g = tiny_graph(l, 31);
    let input = k2_input(&g, l);
    let mut gr = Graph::new();
    let base = model
        .forward_var(&mut ForwardCtx::new(&mut gr), &input)
        .expect("forward")
        .host_data()
        .expect("host")[0];

    // permute the slots: p[i] = the new slot of old slot i (a rotation by one)
    let mut perm = vec![0usize; l];
    for i in 0..l {
        perm[i] = (i + 1) % l;
    }
    let mut flags = vec![0f32; l * data::FLAGS];
    let mut adj = vec![0f32; l * l];
    let mut mask = vec![0f32; l];
    for i in 0..l {
        mask[perm[i]] = g.mask[i] as f32;
        for f in 0..data::FLAGS {
            flags[perm[i] * data::FLAGS + f] = g.flags[i * data::FLAGS + f];
        }
        for j in 0..l {
            if g.adj[i * l + j] != 0.0 {
                adj[perm[i] * l + perm[j]] = 1.0;
            }
        }
    }
    let permuted = K2GraphInput::new(l, flags, adj, mask).expect("input");
    let mut gr = Graph::new();
    let moved = model
        .forward_var(&mut ForwardCtx::new(&mut gr), &permuted)
        .expect("forward")
        .host_data()
        .expect("host")[0];
    assert_close(&[moved], &[base], 1e-5, "a slot permutation must not change the logit");
}

// =====================================================================================
// 3. Loss parity against the legacy BCE-with-logits (bit-identical)
// =====================================================================================

#[test]
fn loss_parity_with_the_legacy_bce_with_logits() {
    for (logit, target) in [(-2.5f32, 0.0f32), (0.0, 1.0), (0.37, 1.0), (4.0, 0.0), (-0.001, 1.0)] {
        let lt = tensor(&[1, 1], &[logit]);
        let tt = tensor(&[1, 1], &[target]);
        let got = F::bce_with_logits(&lt, &tt).expect("bce").host_data().expect("host")[0];
        let want = legacy::bce_with_logits(logit, target);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "functional::bce_with_logits {got} must match k2::model::bce_with_logits {want} bit for bit"
        );
        let ggot = F::bce_with_logits_grad(&lt, &tt).expect("bce grad").host_data().expect("host")[0];
        let gwant = legacy::bce_grad(logit, target);
        assert_eq!(
            ggot.to_bits(),
            gwant.to_bits(),
            "functional::bce_with_logits_grad must match k2::model::bce_grad bit for bit"
        );
    }

    // shape contract
    assert!(F::bce_with_logits(&tensor(&[1, 1], &[0.5]), &tensor(&[2, 1], &[0.5, 0.5])).is_err());
    assert!(F::bce_with_logits(&tensor(&[0], &[]), &tensor(&[0], &[])).is_err());
    assert!(F::bce_with_logits_grad(&tensor(&[1], &[0.5]), &tensor(&[2], &[0.0, 1.0])).is_err());
    assert!(F::bce_with_logits_grad(&tensor(&[0], &[]), &tensor(&[0], &[])).is_err());
}

#[test]
fn the_functional_bce_grad_matches_finite_differences() {
    let logits: Vec<f32> = (0..6).map(|i| (i as f32 - 2.5) * 0.37).collect();
    let targets: Vec<f32> = (0..6).map(|i| if i % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let lt = tensor(&[6, 1], &logits);
    let tt = tensor(&[6, 1], &targets);
    let g = F::bce_with_logits_grad(&lt, &tt).expect("grad").host_data().expect("host").to_vec();
    let eps = 1e-3f32;
    for i in 0..logits.len() {
        let mut up = logits.clone();
        let mut dn = logits.clone();
        up[i] += eps;
        dn[i] -= eps;
        let lu = F::bce_with_logits(&tensor(&[6, 1], &up), &tt).expect("loss").host_data().expect("host")[0];
        let ld = F::bce_with_logits(&tensor(&[6, 1], &dn), &tt).expect("loss").host_data().expect("host")[0];
        let num = (lu - ld) / (2.0 * eps);
        assert!(
            (num - g[i]).abs() < 1e-3,
            "logit {i}: numeric {num} vs analytic {}",
            g[i]
        );
    }
}

// =====================================================================================
// 4. Gradient parity against the legacy analytic backward
// =====================================================================================

#[test]
fn gradient_parity_with_the_legacy_cln0_backward() {
    let lcfg = cln0_legacy_cfg();
    let lg = legacy::Cln0::init(lcfg, 3);
    let model = Cln0::new(cln0_cfg(99)).expect("cln0");
    model.set_flat_parameters(&lg.to_flat()).expect("weights");
    let params = named_parameters(&model).expect("params");

    let g0 = tiny_graph(lcfg.slots, 41);
    let input = k2_input(&g0, lcfg.slots);
    let target = 1.0f32;

    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let lt = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
    let tt = tensor(&[1, 1], &[target]);
    let dlogit = F::bce_with_logits_grad(&lt, &tt).expect("grad");
    gr.backward_with_grad(&logit, &dlogit).expect("backward");
    let grads = Gradients::from_graph(&gr, &params).expect("gradients");
    let got = flat_grads(&model, &grads);

    let (l_logit, cache) = lg.forward(&g0, target);
    let want = lg.backward(&cache, legacy::bce_grad(l_logit, target)).to_flat();
    assert_eq!(got.len(), want.len(), "gradient length");
    assert_close(&got, &want, 1e-5, "Cln0 gradients vs the legacy Cln0::backward");
    println!(
        "cln0 gradients: {} params, max |diff| {:.2e}",
        got.len(),
        max_diff(&got, &want)
    );
}

#[test]
fn gradient_parity_with_the_legacy_looped_backward() {
    let lcfg = looped_legacy_cfg();
    let lg = legacy::Looped::init(lcfg, 3);
    let model = Looped::new(looped_cfg(99)).expect("looped");
    model.set_flat_parameters(&lg.to_flat()).expect("weights");
    let params = named_parameters(&model).expect("params");

    let g0 = tiny_graph(lcfg.slots, 43);
    let input = k2_input(&g0, lcfg.slots);
    let target = 0.0f32;

    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let lt = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
    let tt = tensor(&[1, 1], &[target]);
    let dlogit = F::bce_with_logits_grad(&lt, &tt).expect("grad");
    gr.backward_with_grad(&logit, &dlogit).expect("backward");
    let grads = Gradients::from_graph(&gr, &params).expect("gradients");
    let got = flat_grads(&model, &grads);

    let (l_logit, cache) = lg.forward(&g0);
    let want = lg.backward(&cache, legacy::bce_grad(l_logit, target)).to_flat();
    assert_eq!(got.len(), want.len(), "gradient length");
    assert_close(&got, &want, 1e-5, "Looped gradients vs the legacy Looped::backward");
    println!(
        "looped gradients: {} params, max |diff| {:.2e}",
        got.len(),
        max_diff(&got, &want)
    );
}

#[test]
fn gradient_parity_with_the_legacy_deep_backward() {
    let lcfg = deep_legacy_cfg();
    let lg = legacy::Deep::init(lcfg, 3);
    let model = Deep::new(deep_cfg(99)).expect("deep");
    model.set_flat_parameters(&lg.to_flat()).expect("weights");
    let params = named_parameters(&model).expect("params");

    let g0 = tiny_graph(lcfg.slots, 47);
    let input = k2_input(&g0, lcfg.slots);
    let target = 1.0f32;

    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let lt = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
    let tt = tensor(&[1, 1], &[target]);
    let dlogit = F::bce_with_logits_grad(&lt, &tt).expect("grad");
    gr.backward_with_grad(&logit, &dlogit).expect("backward");
    let grads = Gradients::from_graph(&gr, &params).expect("gradients");
    let got = flat_grads(&model, &grads);

    let (l_logit, cache) = lg.forward(&g0);
    let want = lg.backward(&cache, legacy::bce_grad(l_logit, target)).to_flat();
    assert_eq!(got.len(), want.len(), "gradient length");
    assert_close(&got, &want, 1e-5, "Deep gradients vs the legacy Deep::backward");
    println!(
        "deep gradients: {} params, max |diff| {:.2e}",
        got.len(),
        max_diff(&got, &want)
    );
}

#[test]
fn the_framework_gradients_match_finite_differences_of_the_loss() {
    // An independent check of the tape (not against the legacy backward): central
    // differences of the framework loss on a handful of parameters.
    let cfg = cln0_cfg(11);
    let model = Cln0::new(cfg).expect("cln0");
    let g0 = tiny_graph(cfg.slots, 53);
    let input = k2_input(&g0, cfg.slots);
    let target = 1.0f32;
    let tt = tensor(&[1, 1], &[target]);

    let params = named_parameters(&model).expect("params");
    let mut gr = Graph::new();
    let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
    let dlogit = F::bce_with_logits_grad(
        &tensor(&[1, 1], &logit.host_data().expect("host").to_vec()),
        &tt,
    )
    .expect("grad");
    gr.backward_with_grad(&logit, &dlogit).expect("backward");
    let grads = Gradients::from_graph(&gr, &params).expect("gradients");
    let flat_g = flat_grads(&model, &grads);
    let flat = model.flat_parameters().expect("params");
    assert_eq!(flat.len(), flat_g.len());

    let loss_of = |flat: &[f32]| -> f32 {
        let m = Cln0::new(cln0_cfg(11)).expect("cln0");
        m.set_flat_parameters(flat).expect("set");
        let mut g = Graph::new();
        let logit = m.forward_var(&mut ForwardCtx::new(&mut g), &input).expect("forward");
        let lv = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
        F::bce_with_logits(&lv, &tt).expect("loss").host_data().expect("host")[0]
    };
    let eps = 1e-2f32;
    let mut worst = 0f32;
    for i in (0..flat.len()).step_by(23) {
        let mut p1 = flat.clone();
        let mut p2 = flat.clone();
        p1[i] += eps;
        p2[i] -= eps;
        let num = (loss_of(&p1) - loss_of(&p2)) / (2.0 * eps);
        worst = worst.max((num - flat_g[i]).abs());
    }
    assert!(worst < 5e-2, "worst |numeric - analytic| = {worst}");
    println!("cln0 finite differences: worst |numeric - analytic| {worst:.2e}");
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
    let lcfg = cln0_legacy_cfg();
    let lr = 0.05f32;
    let model = Cln0::new(cln0_cfg(313)).expect("cln0");
    model
        .set_flat_parameters(&legacy::Cln0::init(lcfg, 313).to_flat())
        .expect("weights");
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) })
        .expect("adamw");

    let g0 = tiny_graph(lcfg.slots, 61);
    let input = k2_input(&g0, lcfg.slots);
    let target = 1.0f32;
    let tt = tensor(&[1, 1], &[target]);

    let mut w = legacy::Cln0::init(lcfg, 313).to_flat();
    let mut m = vec![0f32; w.len()];
    let mut v = vec![0f32; w.len()];

    for step in 1..=5usize {
        // framework path
        let mut gr = Graph::new();
        let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
        let lt = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
        let loss = F::bce_with_logits(&lt, &tt).expect("loss").host_data().expect("host")[0];
        let dlogit = F::bce_with_logits_grad(&lt, &tt).expect("grad");
        gr.backward_with_grad(&logit, &dlogit).expect("backward");
        let grads = Gradients::from_graph(&gr, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");

        // reference path: the legacy model rebuilt from the flat weights, the legacy
        // forward/backward and the AdamW formula above
        let lg = legacy::Cln0::from_flat(lcfg, &w);
        let (l_logit, cache) = lg.forward(&g0, target);
        let l_loss = legacy::bce_with_logits(l_logit, target);
        let dparams = lg.backward(&cache, legacy::bce_grad(l_logit, target)).to_flat();
        adamw_reference(&mut w, &dparams, &mut m, &mut v, step, lr);

        let got = model.flat_parameters().expect("params");
        assert_close(&got, &w, 2e-5, &format!("weights after AdamW step {step}"));
        assert!(
            (loss - l_loss).abs() <= 1e-5,
            "loss at step {step}: framework {loss} vs reference {l_loss}"
        );
    }
}

// =====================================================================================
// 6. Checkpoint round-trip
// =====================================================================================

#[test]
fn a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly() {
    let cfg = cln0_cfg(401);
    let model = Cln0::new(cfg).expect("cln0");
    let params = named_parameters(&model).expect("params");
    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.1) })
        .expect("adamw");
    let g0 = tiny_graph(cfg.slots, 67);
    let input = k2_input(&g0, cfg.slots);
    let target = 1.0f32;
    let tt = tensor(&[1, 1], &[target]);
    {
        let mut gr = Graph::new();
        let logit = model.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
        let lt = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
        let dlogit = F::bce_with_logits_grad(&lt, &tt).expect("grad");
        gr.backward_with_grad(&logit, &dlogit).expect("backward");
        let grads = Gradients::from_graph(&gr, &params).expect("gradients");
        opt.step(&params, &grads).expect("step");
    }

    let forward_of = |m: &Cln0| -> (Vec<f32>, f32) {
        let mut gr = Graph::new();
        let logit = m.forward_var(&mut ForwardCtx::new(&mut gr), &input).expect("forward");
        let out = logit.host_data().expect("host").to_vec();
        let lv = tensor(&[1, 1], &logit.host_data().expect("host").to_vec());
        let loss = F::bce_with_logits(&lv, &tt).expect("loss").host_data().expect("host")[0];
        (out, loss)
    };
    let (out_before, loss_before) = forward_of(&model);

    let mut ck = Checkpoint::from_module(&model).expect("checkpoint");
    ck.set_config("model", "Cln0");
    ck.set_config("d", &cfg.d.to_string());
    ck.set_config("k", &cfg.k.to_string());
    let path = std::env::temp_dir()
        .join(format!("micromind_f12_k2_{}.chk", std::process::id()))
        .to_string_lossy()
        .to_string();
    ck.write_to(&path).expect("write");

    let back = Checkpoint::read_from(&path).expect("read");
    let _ = fs::remove_file(&path);

    let fresh = Cln0::new(Cln0Config { seed: 999, ..cfg }).expect("fresh");
    assert!(
        max_diff(&fresh.flat_parameters().expect("p"), &model.flat_parameters().expect("p")) > 0.0,
        "the fresh model starts from different weights"
    );
    let report = back.load_state_into(&fresh, &LoadOptions::strict()).expect("load");
    assert_eq!(report.loaded.len(), named_state(&model).expect("state").len());
    assert!(report.missing.is_empty() && report.unexpected.is_empty());

    let (out_after, loss_after) = forward_of(&fresh);
    assert_eq!(out_after, out_before, "the restored forward must be bit-identical");
    assert_eq!(loss_after, loss_before, "the restored loss must be bit-identical");
}

#[test]
fn the_looped_and_deep_models_also_survive_a_checkpoint_round_trip() {
    let lcfg = looped_cfg(411);
    let lmodel = Looped::new(lcfg).expect("looped");
    let dcfg = deep_cfg(421);
    let dmodel = Deep::new(dcfg).expect("deep");

    for (tag, m) in [("looped", &lmodel as &dyn Module), ("deep", &dmodel as &dyn Module)] {
        let before = {
            let mut out = Vec::new();
            for (_, p) in named_parameters(m).expect("params") {
                out.extend_from_slice(&p.data().expect("data"));
            }
            out
        };
        let mut ck = Checkpoint::from_module(m).expect("checkpoint");
        ck.set_config("model", tag);
        let path = std::env::temp_dir()
            .join(format!("micromind_f12_k2_{tag}_{}.chk", std::process::id()))
            .to_string_lossy()
            .to_string();
        ck.write_to(&path).expect("write");
        let back = Checkpoint::read_from(&path).expect("read");
        let _ = fs::remove_file(&path);
        let report = back.load_state_into(m, &LoadOptions::strict()).expect("load");
        assert!(report.missing.is_empty() && report.unexpected.is_empty());
        let after = {
            let mut out = Vec::new();
            for (_, p) in named_parameters(m).expect("params") {
                out.extend_from_slice(&p.data().expect("data"));
            }
            out
        };
        assert_eq!(before, after, "{tag}: the checkpoint must restore every parameter");
    }
}

// =====================================================================================
// 7. The graph input is validated, and the model reports it
// =====================================================================================

#[test]
fn the_input_accessors_and_validation_agree() {
    let l = 4usize;
    let g = tiny_graph(l, 71);
    let input = k2_input(&g, l);
    assert_eq!(input.n_active(), l);
    assert_eq!(input.key_mask().len(), l);
    assert!(input.key_mask().iter().all(|m| *m == 0.0), "no padding slot here");

    // one padded slot
    let mut flags = g.flags.clone();
    let mut adj = g.adj.clone();
    let mut mask = vec![1f32; l];
    mask[l - 1] = 0.0;
    for f in 0..data::FLAGS {
        flags[(l - 1) * data::FLAGS + f] = 0.0;
    }
    for j in 0..l {
        adj[(l - 1) * l + j] = 0.0;
        adj[j * l + (l - 1)] = 0.0;
    }
    let padded = K2GraphInput::new(l, flags, adj, mask).expect("padded input");
    assert_eq!(padded.n_active(), l - 1);
    let km = padded.key_mask();
    assert_eq!(km[l - 1], -1e30);
    assert!(km[..l - 1].iter().all(|m| *m == 0.0));
}
