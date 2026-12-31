//! F07 — optimizers, gradient clipping, LR schedules and EMA.
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor
//! (F04), so the update loop is a host loop. The GPU checks of F07 are SKIPPED in the
//! scheduled environment (they need the user's RTX 3050); see `docs/OPTIM_CONTRACT.md`
//! §8 for the exact commands the user can run, and `tests/optim.rs` for the legacy
//! device AdamW/EMA parity test, which is untouched.

use ffhq_diffusion_rs::autograd::{Graph, Op};
use ffhq_diffusion_rs::core::error::Error;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::nn::{named_parameters, Parameter};
use ffhq_diffusion_rs::optim::{
    clip_grad_norm, global_norm, AdamW, AdamWConfig, AdamWSlot, AdamWState, ConstantLr,
    CosineDecay, Ema, Gradients, LinearWarmup, LrSchedule, MissingGradPolicy, NonFinitePolicy,
    Optimizer, StepReport, WarmupCosine,
};
use ffhq_diffusion_rs::tensor::Tensor;

fn t(dims: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_vec(Shape::new(dims.to_vec()), data.to_vec()).expect("tensor")
}

fn param(dims: &[usize], data: &[f32]) -> Parameter {
    Parameter::new(t(dims, data)).expect("parameter")
}

fn named_one(p: &Parameter) -> Vec<(String, Parameter)> {
    vec![("p".to_string(), p.clone())]
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

// ---- 1. a small analytic AdamW update ---------------------------------------------

#[test]
fn adamw_single_step_matches_the_hand_computed_value() {
    // p = 1.0, g = 0.5, lr = 0.1, b1 = 0.9, b2 = 0.999, eps = 1e-8, wd = 0.1, first step.
    //   m = 0.1 * 0.5            = 0.05
    //   v = 0.001 * 0.25         = 0.00025
    //   bc1 = 0.1, bc2 = 0.001   ->  mhat = 0.5, vhat = 0.25, sqrt(vhat) = 0.5
    //   p <- 1.0 - 0.1 * (0.5 / (0.5 + 1e-8) + 0.1 * 1.0) = 0.8900000020
    let p = param(&[1], &[1.0]);
    let cfg = AdamWConfig {
        lr: 0.1,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.1,
        grad_clip: None,
        non_finite: NonFinitePolicy::Error,
        missing_grad: MissingGradPolicy::Error,
    };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let mut grads = Gradients::new();
    grads.add("p", Shape::new(vec![1]), &[0.5]).expect("grad");
    let report = opt.step(&named_one(&p), &grads).expect("step");

    assert_eq!(report.step, 1);
    assert_eq!(report.updated, 1);
    assert!(report.applied);
    assert!(!report.clipped);
    assert!((report.lr - 0.1).abs() < 1e-9);
    assert!((report.grad_norm - 0.5).abs() < 1e-6, "grad_norm {}", report.grad_norm);

    let value = p.data().expect("data")[0];
    assert!((value - 0.8900000020).abs() < 1e-6, "p = {value}");

    let slot = opt.slot("p").expect("slot");
    assert_eq!(slot.shape, Shape::new(vec![1]));
    assert!((slot.m[0] - 0.05).abs() < 1e-7, "m = {}", slot.m[0]);
    assert!((slot.v[0] - 0.00025).abs() < 1e-7, "v = {}", slot.v[0]);
}

// ---- 2. CPU reference: the legacy host AdamW rule --------------------------------

#[test]
fn adamw_matches_the_legacy_update_rule() {
    // The legacy host rule is `llm_model::adamw_step` (the one `src/bin/k2.rs` calls).
    let p0 = [1.0f32, -0.5, 0.25, 2.0, -1.5, 0.75, 0.0, 3.0];
    let g = [0.1f32, -0.2, 0.05, 0.3, -0.15, 0.02, 0.4, -0.1];
    let (lr, b1, b2, eps, wd) = (1e-2f32, 0.9f32, 0.999f32, 1e-8f32, 0.01f32);

    let p = param(&[8], &p0);
    let cfg = AdamWConfig {
        lr,
        beta1: b1,
        beta2: b2,
        eps,
        weight_decay: wd,
        ..AdamWConfig::default()
    };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let mut grads = Gradients::new();

    let mut p_legacy = p0.to_vec();
    let mut m_legacy = vec![0f32; 8];
    let mut v_legacy = vec![0f32; 8];

    for step in 1..=5usize {
        grads.clear();
        grads.add("p", Shape::new(vec![8]), &g).expect("grad");
        let report = opt.step(&named_one(&p), &grads).expect("step");
        assert_eq!(report.step, step);

        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut p_legacy,
            &g,
            &mut m_legacy,
            &mut v_legacy,
            step,
            lr,
            b1,
            b2,
            eps,
            wd,
        );

        let mine = p.data().expect("data");
        let d = max_diff(&mine, &p_legacy);
        assert!(d < 1e-7, "step {step}: framework vs legacy max diff {d}");
        let slot = opt.slot("p").expect("slot");
        assert!(max_diff(&slot.m, &m_legacy) < 1e-7, "step {step}: m differs");
        assert!(max_diff(&slot.v, &v_legacy) < 1e-7, "step {step}: v differs");
    }

    // The torch anchor the legacy test pins (`tests/optim.rs`): after 3 steps with these
    // inputs, p[0] = 0.969703, p[1] = -0.469853.
    let p3 = param(&[8], &p0);
    let mut opt3 = AdamW::new(AdamWConfig { lr, beta1: b1, beta2: b2, eps, weight_decay: wd, ..AdamWConfig::default() })
        .expect("optimizer");
    for _ in 0..3 {
        grads.clear();
        grads.add("p", Shape::new(vec![8]), &g).expect("grad");
        opt3.step(&named_one(&p3), &grads).expect("step");
    }
    let v3 = p3.data().expect("data");
    assert!((v3[0] - 0.969703f32).abs() < 1e-4, "anchor p[0] = {}", v3[0]);
    assert!((v3[1] - (-0.469853f32)).abs() < 1e-4, "anchor p[1] = {}", v3[1]);
}

// ---- 3. clipping ------------------------------------------------------------------

#[test]
fn clip_grad_norm_scales_by_the_global_norm() {
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![2]), &[3.0, 4.0]).expect("a"); // norm 5
    grads.add("b", Shape::new(vec![1]), &[0.0]).expect("b");
    assert!((global_norm(&grads) - 5.0).abs() < 1e-6);

    let report = clip_grad_norm(&mut grads, 2.5).expect("clip");
    assert!(report.clipped);
    assert_eq!(report.max_norm, 2.5);
    assert!((report.total_norm - 5.0).abs() < 1e-6);
    assert!((report.scale - 0.5).abs() < 1e-6);
    assert!(report.non_finite.is_empty());
    assert!((grads.get("a").expect("a")[0] - 1.5).abs() < 1e-6);
    assert!((grads.get("a").expect("a")[1] - 2.0).abs() < 1e-6);
    assert!((global_norm(&grads) - 2.5).abs() < 1e-6);
}

#[test]
fn clipping_below_the_threshold_changes_nothing() {
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![2]), &[0.3, 0.4]).expect("a"); // norm 0.5
    let before = grads.get("a").expect("a").to_vec();
    let report = clip_grad_norm(&mut grads, 1.0).expect("clip");
    assert!(!report.clipped);
    assert_eq!(report.scale, 1.0);
    assert!((report.total_norm - 0.5).abs() < 1e-6);
    assert_eq!(grads.get("a").expect("a"), before.as_slice());
}

#[test]
fn clipping_rejects_a_bad_threshold() {
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![1]), &[1.0]).expect("a");
    for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
        let err = clip_grad_norm(&mut grads, bad).expect_err("bad max_norm must fail");
        assert_eq!(err.kind(), "other", "{err}");
    }
    assert_eq!(grads.get("a").expect("a"), &[1.0]);
}

#[test]
fn the_global_norm_survives_extreme_scales() {
    // A naive sum of squares overflows for 1e30 (its square is inf in f32) and underflows
    // to 0 for 1e-30; the scaled reduction must return the true norm at both ends.
    let mut big = Gradients::new();
    big.add("a", Shape::new(vec![2]), &[1e30, 0.0]).expect("a");
    let n = global_norm(&big);
    assert!(n.is_finite(), "norm overflowed: {n}");
    assert!((n / 1e30 - 1.0).abs() < 1e-6, "norm {n}");

    let mut small = Gradients::new();
    small.add("a", Shape::new(vec![2]), &[3e-30, 4e-30]).expect("a");
    let n = global_norm(&small);
    assert!(n > 0.0, "norm underflowed: {n}");
    assert!((n / 5e-30 - 1.0).abs() < 1e-6, "norm {n}");

    // zero and empty
    let mut zero = Gradients::new();
    zero.add("a", Shape::new(vec![3]), &[0.0, 0.0, 0.0]).expect("a");
    assert_eq!(global_norm(&zero), 0.0);
    assert_eq!(global_norm(&Gradients::new()), 0.0);
}

#[test]
fn a_non_finite_gradient_is_reported_and_never_scaled() {
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![2]), &[f32::NAN, 1.0]).expect("a");
    grads.add("b", Shape::new(vec![1]), &[2.0]).expect("b");
    let before = grads.get("a").expect("a").to_vec();

    assert!(global_norm(&grads).is_nan());
    assert!(!grads.all_finite());
    assert_eq!(grads.non_finite(), vec!["a".to_string()]);

    let report = clip_grad_norm(&mut grads, 1.0).expect("clip");
    assert!(report.total_norm.is_nan(), "total_norm {}", report.total_norm);
    assert_eq!(report.max_norm, 1.0);
    assert_eq!(report.scale, 1.0);
    assert!(!report.clipped);
    assert_eq!(report.non_finite, vec!["a".to_string()]);
    let after = grads.get("a").expect("a");
    assert!(after[0].is_nan(), "the NaN entry is unchanged");
    assert_eq!(after[1], before[1], "the finite entry is unchanged");
    assert_eq!(grads.get("b").expect("b"), &[2.0]);
}

// ---- 4. accumulation and zeroing --------------------------------------------------

#[test]
fn gradients_accumulate_and_zero() {
    let mut grads = Gradients::new();
    grads.add("w", Shape::new(vec![2, 2]), &[1.0, 2.0, 3.0, 4.0]).expect("w");
    grads.add("w", Shape::new(vec![2, 2]), &[0.5, 0.5, 0.5, 0.5]).expect("w");
    assert_eq!(grads.get("w").expect("w"), &[1.5, 2.5, 3.5, 4.5]);
    assert_eq!(grads.len(), 1);
    assert_eq!(grads.names(), vec!["w"]);

    let mut micro = Gradients::new();
    micro.add("w", Shape::new(vec![2, 2]), &[1.0, 1.0, 1.0, 1.0]).expect("w");
    micro.add("b", Shape::new(vec![1]), &[7.0]).expect("b");
    grads.accumulate(&micro).expect("accumulate");
    assert_eq!(grads.get("w").expect("w"), &[2.5, 3.5, 4.5, 5.5]);
    assert_eq!(grads.get("b").expect("b"), &[7.0]);
    assert_eq!(grads.names(), vec!["b", "w"], "entries are sorted by name");

    // zero keeps the keys and the shapes
    grads.zero();
    assert_eq!(grads.len(), 2);
    assert_eq!(grads.get("w").expect("w"), &[0.0, 0.0, 0.0, 0.0]);
    assert_eq!(grads.get("b").expect("b"), &[0.0]);
    assert_eq!(grads.get_entry("w").expect("w").shape, Shape::new(vec![2, 2]));

    grads.clear();
    assert!(grads.is_empty());
    assert!(grads.get("w").is_none());

    // the optimizer's zero_grad is Gradients::zero
    let mut g2 = Gradients::new();
    g2.add("w", Shape::new(vec![1]), &[5.0]).expect("w");
    let opt = AdamW::new(AdamWConfig::default()).expect("optimizer");
    opt.zero_grad(&mut g2);
    assert_eq!(g2.get("w").expect("w"), &[0.0]);
}

#[test]
fn gradients_reject_a_mismatched_shape_on_accumulation() {
    let mut grads = Gradients::new();
    grads.add("w", Shape::new(vec![2]), &[1.0, 2.0]).expect("w");
    let err = grads.add("w", Shape::new(vec![3]), &[1.0, 2.0, 3.0]).expect_err("shape mismatch");
    assert_eq!(err.kind(), "shape");
    let err = grads.add("v", Shape::new(vec![2]), &[1.0]).expect_err("length mismatch");
    assert_eq!(err.kind(), "shape");
    assert_eq!(grads.get("w").expect("w"), &[1.0, 2.0], "the entry is unchanged");
}

// ---- 5. gradient collection from the graph ----------------------------------------

#[test]
fn a_parameter_leaf_is_tagged_with_the_parameter_id() {
    let p = param(&[2], &[1.0, 2.0]);
    let mut g = Graph::new();
    let w = p.as_graph_leaf(&mut g).expect("leaf");
    let node = g.node(w.node()).expect("node");
    assert_eq!(node.op(), Op::Leaf);
    assert_eq!(node.tag(), Some(p.id()));

    // an untagged leaf keeps tag None
    let x = g.leaf(t(&[2], &[1.0, 1.0]), false);
    assert_eq!(g.node(x.node()).expect("node").tag(), None);
}

#[test]
fn from_graph_collects_and_sums_the_leaves_of_a_parameter() {
    // One parameter used twice in one forward pass: its two leaf gradients must be added.
    let p = param(&[2], &[1.0, 2.0]);
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[3.0, 5.0]), false);
    let w1 = p.as_graph_leaf(&mut g).expect("leaf 1");
    let y1 = g.mul(&x, &w1).expect("mul 1");
    let w2 = p.as_graph_leaf(&mut g).expect("leaf 2");
    let y2 = g.mul(&x, &w2).expect("mul 2");
    let s = g.add(&y1, &y2).expect("add");
    let loss = g.sum(&s).expect("sum");
    g.backward(&loss).expect("backward");

    let grads = Gradients::from_graph(&g, &named_one(&p)).expect("grads");
    assert_eq!(grads.get("p").expect("p"), &[6.0, 10.0], "the two leaves are summed");
}

#[test]
fn from_graph_omits_a_parameter_without_a_gradient() {
    let used = param(&[2], &[1.0, 1.0]);
    let unused = param(&[2], &[2.0, 2.0]);
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 1.0]), false);
    let w = used.as_graph_leaf(&mut g).expect("leaf");
    let y = g.mul(&x, &w).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");

    let named = vec![("used".to_string(), used.clone()), ("unused".to_string(), unused.clone())];
    let grads = Gradients::from_graph(&g, &named).expect("grads");
    assert_eq!(grads.names(), vec!["used"]);
    assert_eq!(grads.get("used").expect("used"), &[1.0, 1.0]);
    assert!(grads.get("unused").is_none());
}

// ---- 6. policies: missing and non-finite gradients --------------------------------

#[test]
fn a_missing_gradient_is_an_error_by_default() {
    let p = param(&[2], &[1.0, 2.0]);
    let mut opt = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let grads = Gradients::new();
    let err = opt.step(&named_one(&p), &grads).expect_err("missing gradient");
    assert_eq!(err.kind(), "other");
    assert!(err.message().contains("no gradient"), "{err}");
    assert_eq!(p.data().expect("data"), vec![1.0, 2.0], "the parameter is untouched");
    assert_eq!(opt.step_count(), 0);
}

#[test]
fn the_skip_missing_policy_skips_only_that_parameter() {
    let a = param(&[1], &[1.0]);
    let b = param(&[1], &[1.0]);
    let named = vec![("a".to_string(), a.clone()), ("b".to_string(), b.clone())];
    let cfg = AdamWConfig { missing_grad: MissingGradPolicy::Skip, ..AdamWConfig::new(0.1) };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![1]), &[1.0]).expect("grad");

    let report = opt.step(&named, &grads).expect("step");
    assert_eq!(report.updated, 1);
    assert_eq!(report.skipped_missing, vec!["b".to_string()]);
    assert!(report.applied);
    assert_ne!(a.data().expect("data"), vec![1.0], "a was updated");
    assert_eq!(b.data().expect("data"), vec![1.0], "b was skipped");
    assert!(opt.slot("b").is_none());
}

#[test]
fn a_frozen_parameter_is_skipped_not_an_error() {
    let trainable = param(&[1], &[1.0]);
    let frozen = Parameter::frozen(t(&[1], &[5.0])).expect("frozen");
    let named = vec![("t".to_string(), trainable.clone()), ("f".to_string(), frozen.clone())];
    let mut opt = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let mut grads = Gradients::new();
    grads.add("t", Shape::new(vec![1]), &[1.0]).expect("grad");
    // even with the strict missing policy, a frozen parameter needs no gradient
    let report = opt.step(&named, &grads).expect("step");
    assert_eq!(report.skipped_frozen, 1);
    assert_eq!(report.updated, 1);
    assert_eq!(frozen.data().expect("data"), vec![5.0]);
    assert_eq!(opt.step_count(), 1);

    // a step in which nothing at all was written is not a completed step
    let mut opt2 = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let report = opt2
        .step(&[("f".to_string(), frozen.clone())], &Gradients::new())
        .expect("step");
    assert_eq!(report.updated, 0);
    assert_eq!(report.skipped_frozen, 1);
    assert_eq!(opt2.step_count(), 0, "the counter only advances when something was written");
    assert_eq!(frozen.data().expect("data"), vec![5.0]);
}

#[test]
fn non_finite_gradients_follow_the_configured_policy() {
    let a = param(&[1], &[1.0]);
    let b = param(&[1], &[1.0]);
    let named = vec![("a".to_string(), a.clone()), ("b".to_string(), b.clone())];
    let mut grads = Gradients::new();
    grads.add("a", Shape::new(vec![1]), &[f32::NAN]).expect("grad");
    grads.add("b", Shape::new(vec![1]), &[1.0]).expect("grad");

    // Error: the step is refused, nothing is written, the counter does not advance
    let cfg = AdamWConfig { non_finite: NonFinitePolicy::Error, ..AdamWConfig::new(0.1) };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let err = opt.step(&named, &grads).expect_err("non-finite gradient");
    assert_eq!(err.kind(), "other");
    assert!(err.message().contains("non-finite"), "{err}");
    assert_eq!(a.data().expect("data"), vec![1.0]);
    assert_eq!(b.data().expect("data"), vec![1.0]);
    assert_eq!(opt.step_count(), 0);

    // SkipStep: the whole step is skipped and reported
    let cfg = AdamWConfig { non_finite: NonFinitePolicy::SkipStep, ..AdamWConfig::new(0.1) };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let report = opt.step(&named, &grads).expect("step");
    assert!(!report.applied);
    assert_eq!(report.updated, 0);
    assert_eq!(report.step, 0);
    assert_eq!(report.skipped_non_finite, vec!["a".to_string()]);
    assert!(report.grad_norm.is_nan());
    assert_eq!(a.data().expect("data"), vec![1.0]);
    assert_eq!(b.data().expect("data"), vec![1.0]);
    assert_eq!(opt.step_count(), 0);

    // SkipParameter: only the offending parameter is left alone
    let cfg = AdamWConfig { non_finite: NonFinitePolicy::SkipParameter, ..AdamWConfig::new(0.1) };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let report = opt.step(&named, &grads).expect("step");
    assert!(report.applied);
    assert_eq!(report.updated, 1);
    assert_eq!(report.step, 1);
    assert_eq!(report.skipped_non_finite, vec!["a".to_string()]);
    assert_eq!(a.data().expect("data"), vec![1.0], "a is untouched");
    assert_ne!(b.data().expect("data"), vec![1.0], "b was updated");
}

// ---- 7. gradient clipping inside the optimizer ------------------------------------

#[test]
fn the_optimizer_clips_a_copy_of_the_gradients() {
    let p = param(&[2], &[0.0, 0.0]);
    let cfg = AdamWConfig { grad_clip: Some(1.0), ..AdamWConfig::new(0.1) };
    let mut opt = AdamW::new(cfg).expect("optimizer");
    let mut grads = Gradients::new();
    grads.add("p", Shape::new(vec![2]), &[30.0, 40.0]).expect("grad"); // norm 50

    let report = opt.step(&named_one(&p), &grads).expect("step");
    assert!(report.clipped);
    assert!((report.grad_norm - 50.0).abs() < 1e-4, "pre-clip norm {}", report.grad_norm);
    assert_eq!(grads.get("p").expect("p"), &[30.0, 40.0], "the caller's buffer is not modified");

    // With the norm clipped to 1.0 the update is bounded: |Δp| <= lr * (1 + wd*|p|) ~ lr.
    let moved = p.data().expect("data");
    for v in moved.iter() {
        assert!(v.abs() <= 0.1 + 1e-5, "update too large: {v}");
    }
}

// ---- 8. learning-rate schedules ---------------------------------------------------

#[test]
fn constant_schedule_returns_the_same_rate_everywhere() {
    let s = ConstantLr::new(0.25).expect("schedule");
    assert_eq!(s.name(), "constant");
    for step in [0usize, 1, 7, 1000] {
        assert_eq!(s.lr_at(step), 0.25);
    }
    assert!(ConstantLr::new(-1.0).is_err());
    assert!(ConstantLr::new(f32::NAN).is_err());
}

#[test]
fn linear_warmup_boundaries() {
    let s = LinearWarmup::new(1.0, 4).expect("schedule");
    assert_eq!(s.name(), "linear_warmup");
    assert!((s.lr_at(0) - 0.25).abs() < 1e-7);
    assert!((s.lr_at(1) - 0.50).abs() < 1e-7);
    assert!((s.lr_at(2) - 0.75).abs() < 1e-7);
    assert_eq!(s.lr_at(3), 1.0, "the last warm-up step reaches the peak");
    assert_eq!(s.lr_at(4), 1.0, "after the warm-up the rate is constant");
    assert_eq!(s.lr_at(1000), 1.0);

    let zero = LinearWarmup::new(0.5, 0).expect("schedule");
    assert_eq!(zero.lr_at(0), 0.5, "a zero-length warm-up is constant");
    let one = LinearWarmup::new(0.5, 1).expect("schedule");
    assert_eq!(one.lr_at(0), 0.5);
}

#[test]
fn cosine_decay_boundaries() {
    let s = CosineDecay::new(1.0, 10, 0.0).expect("schedule");
    assert_eq!(s.name(), "cosine_decay");
    assert!((s.lr_at(0) - 1.0).abs() < 1e-7, "start at the peak");
    assert!((s.lr_at(5) - 0.5).abs() < 1e-6, "half way: {}", s.lr_at(5));
    assert!(s.lr_at(10).abs() < 1e-6, "end at the floor: {}", s.lr_at(10));
    assert!(s.lr_at(11).abs() < 1e-6, "clamped after the end");
    assert!(s.lr_at(10_000).abs() < 1e-6);

    let floored = CosineDecay::new(2.0, 4, 0.1).expect("schedule");
    assert!((floored.lr_at(0) - 2.0).abs() < 1e-6);
    assert!((floored.lr_at(4) - 0.2).abs() < 1e-6, "floor 0.1 * lr");

    assert!(CosineDecay::new(1.0, 0, 0.0).is_err(), "total_steps must be > 0");
    assert!(CosineDecay::new(1.0, 10, 1.5).is_err(), "min_ratio must be in [0, 1]");
}

#[test]
fn warmup_cosine_boundaries() {
    let s = WarmupCosine::new(1.0, 2, 12, 0.05).expect("schedule");
    assert_eq!(s.name(), "warmup_cosine");
    assert!((s.lr_at(0) - 0.5).abs() < 1e-7, "first warm-up step");
    assert!((s.lr_at(1) - 1.0).abs() < 1e-7, "peak at the last warm-up step");
    assert!((s.lr_at(2) - 1.0).abs() < 1e-6, "cosine starts at the peak");
    assert!((s.lr_at(12) - 0.05).abs() < 1e-6, "ends at min_ratio * lr");
    assert!((s.lr_at(50) - 0.05).abs() < 1e-6, "clamped after the end");
    // monotone non-increasing after the warm-up
    let mut prev = s.lr_at(2);
    for step in 3..=20usize {
        let cur = s.lr_at(step);
        assert!(cur <= prev + 1e-7, "step {step}: {cur} > {prev}");
        prev = cur;
    }
}

#[test]
fn the_warmup_cosine_schedule_reproduces_the_legacy_formula() {
    // The closure `lr_at` of `src/bin/llmtrain.rs`, transcribed verbatim.
    fn legacy(lr: f32, warmup: usize, steps: usize, step: usize) -> f32 {
        let warm = warmup.max(1);
        if step < warm {
            lr * (step as f32 + 1.0) / warm as f32
        } else {
            let total = (steps.saturating_sub(warm)).max(1);
            let prog = ((step - warm) as f32 / total as f32).min(1.0);
            lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        }
    }

    for &(lr, warmup, steps) in &[(1e-3f32, 10usize, 100usize), (3e-4, 0, 50), (2e-3, 1, 20), (5e-4, 40, 40)] {
        let s = WarmupCosine::legacy(lr, warmup, steps).expect("schedule");
        for step in 0..=(steps + 5) {
            let d = (s.lr_at(step) - legacy(lr, warmup, steps, step)).abs();
            assert!(
                d < 1e-7,
                "lr={lr} warmup={warmup} steps={steps} step={step}: {} vs {} (diff {d})",
                s.lr_at(step),
                legacy(lr, warmup, steps, step)
            );
        }
    }
}

#[test]
fn a_schedule_drives_the_optimizer_through_step_scheduled() {
    let p = param(&[1], &[1.0]);
    let mut opt = AdamW::new(AdamWConfig::new(0.0)).expect("optimizer");
    let sched = LinearWarmup::new(1.0, 2).expect("schedule");
    let mut grads = Gradients::new();
    grads.add("p", Shape::new(vec![1]), &[1.0]).expect("grad");

    let r0 = opt.step_scheduled(&named_one(&p), &grads, &sched).expect("step 0");
    assert!((r0.lr - 0.5).abs() < 1e-7, "lr at step 0: {}", r0.lr);
    let r1 = opt.step_scheduled(&named_one(&p), &grads, &sched).expect("step 1");
    assert!((r1.lr - 1.0).abs() < 1e-7, "lr at step 1: {}", r1.lr);
    let r2 = opt.step_scheduled(&named_one(&p), &grads, &sched).expect("step 2");
    assert!((r2.lr - 1.0).abs() < 1e-7, "lr at step 2: {}", r2.lr);
    assert_eq!(opt.lr(), 1.0);
    assert_eq!(opt.step_count(), 3);
}

// ---- 9. resume state --------------------------------------------------------------

#[test]
fn the_optimizer_state_round_trips_and_resumes_exactly() {
    let p0 = [0.5f32, -1.0, 2.0, 0.25];
    let grads_seq: [[f32; 4]; 6] = [
        [0.1, -0.2, 0.3, 0.4],
        [-0.1, 0.2, -0.3, 0.1],
        [0.05, 0.05, 0.05, 0.05],
        [0.2, 0.0, -0.2, 0.1],
        [-0.3, 0.1, 0.2, -0.1],
        [0.15, -0.05, 0.25, -0.2],
    ];
    let cfg = AdamWConfig::new(0.01);

    // A continuous run of 6 steps.
    let p_full = param(&[4], &p0);
    let mut opt_full = AdamW::new(cfg).expect("optimizer");
    let mut g = Gradients::new();
    for gs in grads_seq.iter() {
        g.clear();
        g.add("p", Shape::new(vec![4]), gs).expect("grad");
        opt_full.step(&named_one(&p_full), &g).expect("step");
    }

    // A run of 3 steps, a state save, a fresh optimizer, and 3 more steps.
    let p_a = param(&[4], &p0);
    let mut opt_a = AdamW::new(cfg).expect("optimizer");
    for gs in grads_seq.iter().take(3) {
        g.clear();
        g.add("p", Shape::new(vec![4]), gs).expect("grad");
        opt_a.step(&named_one(&p_a), &g).expect("step");
    }
    let state: AdamWState = opt_a.state();
    assert_eq!(state.step, 3);
    assert_eq!(state.slots.len(), 1);

    let p_b = param(&[4], &p0);
    // A resume restores *both* halves of a checkpoint: the parameter values and the
    // optimizer state. (Writing the values is the checkpoint's job — F10.)
    p_b.copy_from_slice(&p_a.data().expect("data")).expect("restore weights");
    let mut opt_b = AdamW::new(cfg).expect("optimizer");
    opt_b.load_state(&state).expect("load state");
    assert_eq!(opt_b.step_count(), 3, "the step counter is restored");
    assert_eq!(opt_b.slots(), opt_a.slots());
    for gs in grads_seq.iter().skip(3) {
        g.clear();
        g.add("p", Shape::new(vec![4]), gs).expect("grad");
        opt_b.step(&named_one(&p_b), &g).expect("step");
    }

    assert_eq!(
        p_b.data().expect("data"),
        p_full.data().expect("data"),
        "the resumed run is bit-identical to the continuous one"
    );
    assert_eq!(opt_b.step_count(), opt_full.step_count());
}

#[test]
fn a_mismatched_optimizer_state_is_rejected() {
    let mut opt = AdamW::new(AdamWConfig::new(0.01)).expect("optimizer");

    // a slot whose moments do not match its shape
    let bad = AdamWState {
        step: 1,
        lr: 0.01,
        slots: vec![AdamWSlot {
            name: "p".to_string(),
            shape: Shape::new(vec![2, 2]),
            m: vec![0.0; 3],
            v: vec![0.0; 3],
        }],
    };
    let err = opt.load_state(&bad).expect_err("mismatched moments");
    assert_eq!(err.kind(), "state");
    assert_eq!(opt.step_count(), 0, "the optimizer is unchanged");

    // duplicate slot names
    let dup = AdamWState {
        step: 1,
        lr: 0.01,
        slots: vec![
            AdamWSlot { name: "p".to_string(), shape: Shape::new(vec![2]), m: vec![0.0; 2], v: vec![0.0; 2] },
            AdamWSlot { name: "p".to_string(), shape: Shape::new(vec![2]), m: vec![0.0; 2], v: vec![0.0; 2] },
        ],
    };
    assert_eq!(opt.load_state(&dup).expect_err("duplicate").kind(), "state");

    // a slot that already exists with a different shape
    let p = param(&[4], &[0.0; 4]);
    let mut g = Gradients::new();
    g.add("p", Shape::new(vec![4]), &[1.0; 4]).expect("grad");
    opt.step(&named_one(&p), &g).expect("step");
    let wrong_shape = AdamWState {
        step: 5,
        lr: 0.01,
        slots: vec![AdamWSlot {
            name: "p".to_string(),
            shape: Shape::new(vec![2, 2]),
            m: vec![0.0; 4],
            v: vec![0.0; 4],
        }],
    };
    let err = opt.load_state(&wrong_shape).expect_err("shape mismatch");
    assert_eq!(err.kind(), "state");
    assert_eq!(opt.step_count(), 1, "the failed load changed nothing");
    assert_eq!(opt.slot("p").expect("slot").shape, Shape::new(vec![4]));

    // a state that omits a slot the optimizer already holds
    let missing = AdamWState { step: 5, lr: 0.01, slots: Vec::new() };
    assert_eq!(opt.load_state(&missing).expect_err("missing slot").kind(), "state");

    // a bad learning rate in the state
    let bad_lr = AdamWState { step: 0, lr: f32::NAN, slots: Vec::new() };
    assert_eq!(opt.load_state(&bad_lr).expect_err("bad lr").kind(), "state");
}

#[test]
fn a_mismatched_gradient_shape_is_rejected() {
    let p = param(&[2, 2], &[0.0; 4]);
    let mut opt = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let mut g = Gradients::new();
    g.add("p", Shape::new(vec![4]), &[1.0; 4]).expect("grad");
    let err = opt.step(&named_one(&p), &g).expect_err("shape mismatch");
    assert_eq!(err.kind(), "shape");
    assert_eq!(opt.step_count(), 0);
    assert_eq!(p.data().expect("data"), vec![0.0; 4]);

    // the optimizer's own slot must match the parameter too
    let p2 = param(&[4], &[0.0; 4]);
    let mut opt2 = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let mut g2 = Gradients::new();
    g2.add("p", Shape::new(vec![4]), &[1.0; 4]).expect("grad");
    opt2.step(&named_one(&p2), &g2).expect("first step");
    let p_bigger = param(&[5], &[0.0; 5]);
    let mut g3 = Gradients::new();
    g3.add("p", Shape::new(vec![5]), &[1.0; 5]).expect("grad");
    let err = opt2.step(&named_one(&p_bigger), &g3).expect_err("slot shape mismatch");
    assert_eq!(err.kind(), "state");
}

#[test]
fn a_gradient_for_an_unknown_parameter_is_rejected() {
    let p = param(&[1], &[1.0]);
    let mut opt = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let mut g = Gradients::new();
    g.add("p", Shape::new(vec![1]), &[1.0]).expect("grad");
    g.add("ghost", Shape::new(vec![1]), &[1.0]).expect("grad");
    let err = opt.step(&named_one(&p), &g).expect_err("unknown parameter");
    assert_eq!(err.kind(), "other");
    assert!(err.message().contains("ghost"), "{err}");
}

// ---- 10. determinism --------------------------------------------------------------

#[test]
fn the_update_is_deterministic() {
    let p0 = [0.3f32, -0.7, 1.2, 0.05, 2.0, -0.25];
    let g0 = [0.11f32, -0.07, 0.2, 0.03, -0.5, 0.25];
    let cfg = AdamWConfig { grad_clip: Some(1.0), ..AdamWConfig::new(0.02) };

    let run = || -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let p = param(&[2, 3], &p0);
        let mut opt = AdamW::new(cfg).expect("optimizer");
        let mut g = Gradients::new();
        for _ in 0..4 {
            g.clear();
            g.add("p", Shape::new(vec![2, 3]), &g0).expect("grad");
            opt.step(&named_one(&p), &g).expect("step");
        }
        let slot = opt.slot("p").expect("slot");
        (p.data().expect("data"), slot.m.clone(), slot.v.clone())
    };
    let a = run();
    let b = run();
    assert_eq!(a.0, b.0, "the parameters are bit-identical");
    assert_eq!(a.1, b.1, "the first moments are bit-identical");
    assert_eq!(a.2, b.2, "the second moments are bit-identical");

    // and a bad hyperparameter is refused rather than producing NaN weights
    assert!(AdamW::new(AdamWConfig { beta1: 1.0, ..AdamWConfig::default() }).is_err());
    assert!(AdamW::new(AdamWConfig { beta2: -0.1, ..AdamWConfig::default() }).is_err());
    assert!(AdamW::new(AdamWConfig { eps: 0.0, ..AdamWConfig::default() }).is_err());
    assert!(AdamW::new(AdamWConfig { lr: f32::NAN, ..AdamWConfig::default() }).is_err());
    assert!(AdamW::new(AdamWConfig { grad_clip: Some(0.0), ..AdamWConfig::default() }).is_err());
}

// ---- 11. a tiny model trains ------------------------------------------------------

#[test]
fn a_tiny_model_trains_with_the_optimizer_and_scheduler() {
    // y = x @ W1 + b1 -> SiLU -> @ W2 + b2, fitted to a fixed 4-row target.
    let model = Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 4), 7).expect("linear 1")))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(4, 1), 11).expect("linear 2")));

    let x_data = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, -0.5];
    let t_data = [0.5f32, -0.25, 0.75, -0.5];

    let named = named_parameters(&model).expect("parameters");
    assert_eq!(named.len(), 4, "two weights and two biases: {named:?}");
    assert_eq!(named[0].0, "0.weight");

    let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.0) })
        .expect("optimizer");
    let sched = ConstantLr::new(0.05).expect("schedule");
    let mut grads = Gradients::new();

    let mut first = f32::NAN;
    let mut last = f32::NAN;
    for step in 0..200 {
        let mut graph = Graph::new();
        let loss_value;
        {
            let x = graph.leaf(t(&[4, 2], &x_data), false);
            let target = graph.leaf(t(&[4, 1], &t_data), false);
            let mut ctx = ForwardCtx::new(&mut graph);
            let y = model.forward_var(&mut ctx, &x).expect("forward");
            let neg_t = ctx.graph().mul_scalar(&target, -1.0).expect("negate target");
            let diff = ctx.graph().add(&y, &neg_t).expect("difference");
            let sq = ctx.graph().mul(&diff, &diff).expect("square");
            let loss = ctx.graph().mean(&sq).expect("mean");
            loss_value = loss.host_data().expect("host")[0];
            drop(ctx);
            graph.backward(&loss).expect("backward");
        }
        if step == 0 {
            first = loss_value;
        }
        last = loss_value;

        opt.zero_grad(&mut grads);
        let batch = Gradients::from_graph(&graph, &named).expect("gradients");
        assert_eq!(batch.len(), 4, "every parameter gets a gradient: {:?}", batch.names());
        grads.accumulate(&batch).expect("accumulate");
        let report = opt.step_scheduled(&named, &grads, &sched).expect("step");
        assert_eq!(report.updated, 4);
        assert!(report.applied);
    }

    assert!(first.is_finite() && last.is_finite(), "loss {first} -> {last}");
    assert!(
        last < first * 0.5,
        "the tiny model did not train: loss {first} -> {last}"
    );
    assert_eq!(opt.step_count(), 200);
}

#[test]
fn micro_batch_accumulation_matches_one_full_batch() {
    // Two micro-batches accumulated into one buffer must equal the sum of the two
    // separate gradient sets, and the optimizer must consume the sum.
    let p = param(&[2], &[1.0, 1.0]);
    let mut opt = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");

    let mut acc = Gradients::new();
    let mut m1 = Gradients::new();
    m1.add("p", Shape::new(vec![2]), &[1.0, 2.0]).expect("m1");
    let mut m2 = Gradients::new();
    m2.add("p", Shape::new(vec![2]), &[3.0, 4.0]).expect("m2");
    acc.accumulate(&m1).expect("accumulate 1");
    acc.accumulate(&m2).expect("accumulate 2");
    assert_eq!(acc.get("p").expect("p"), &[4.0, 6.0]);

    let report = opt.step(&named_one(&p), &acc).expect("step");
    assert_eq!(report.updated, 1);
    assert!((report.grad_norm - (16.0f32 + 36.0).sqrt()).abs() < 1e-5, "{}", report.grad_norm);

    // the same update from one full batch
    let p_full = param(&[2], &[1.0, 1.0]);
    let mut opt_full = AdamW::new(AdamWConfig::new(0.1)).expect("optimizer");
    let mut full = Gradients::new();
    full.add("p", Shape::new(vec![2]), &[4.0, 6.0]).expect("full");
    opt_full.step(&named_one(&p_full), &full).expect("step");
    assert_eq!(p.data().expect("data"), p_full.data().expect("data"));
}

// ---- 12. EMA ----------------------------------------------------------------------

#[test]
fn ema_averages_the_parameters() {
    let p = param(&[2], &[1.0, 3.0]);
    let named = named_one(&p);
    let mut ema = Ema::new(0.9).expect("ema");
    assert_eq!(ema.update(&named).expect("first update"), 1);
    assert_eq!(ema.shadow("p").expect("shadow"), &[1.0, 3.0], "the first shadow is a copy");

    p.copy_from_slice(&[3.0, 5.0]).expect("write");
    ema.update(&named).expect("second update");
    let s = ema.shadow("p").expect("shadow");
    assert!((s[0] - (0.9 * 1.0 + 0.1 * 3.0)).abs() < 1e-6, "{s:?}");
    assert!((s[1] - (0.9 * 3.0 + 0.1 * 5.0)).abs() < 1e-6, "{s:?}");

    // the shadow can be written back into the parameters
    assert_eq!(ema.copy_into(&named).expect("copy"), 1);
    assert_eq!(p.data().expect("data"), s.to_vec());

    assert!(Ema::new(1.5).is_err());
    assert!(Ema::new(f32::NAN).is_err());
}

// ---- 13. layer rules --------------------------------------------------------------

#[test]
fn optim_source_rules() {
    fn walk(dir: &str, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk("src/optim", &mut files);
    files.sort();
    assert!(files.len() >= 5, "expected the optim modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = std::fs::read_to_string(p).expect("read");
        // L7 may use core, tensor, autograd, nn and itself — nothing above it
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "tensor", "autograd", "nn", "optim"].contains(&name.as_str()),
                "{path} refers to crate::{name}; optim (L7) may only use core, tensor, autograd, nn and optim"
            );
            rest = after;
        }
        for forbidden in
            ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("]
        {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult", "crate::gpu"] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }
}

// ---- 14. the Optimizer trait is object safe ---------------------------------------

#[test]
fn the_optimizer_trait_is_object_safe() {
    let p = param(&[1], &[1.0]);
    let mut opt: Box<dyn Optimizer> = Box::new(AdamW::new(AdamWConfig::new(0.1)).expect("opt"));
    let sched = ConstantLr::new(0.1).expect("schedule");
    let mut g = Gradients::new();
    g.add("p", Shape::new(vec![1]), &[1.0]).expect("grad");
    let report: StepReport = opt.step_scheduled(&named_one(&p), &g, &sched).expect("step");
    assert_eq!(report.updated, 1);
    assert_eq!(opt.step_count(), 1);
    opt.zero_grad(&mut g);
    assert_eq!(g.get("p").expect("p"), &[0.0]);
    assert!((opt.lr() - 0.1).abs() < 1e-9);
    assert_eq!(Error::Other("x".into()).kind(), "other");
}
