//! F04 — module composition, parameter/buffer state and named traversal.
//!
//! The task's acceptance is "a reusable module/parameter API demonstrated by a small test
//! model". The model is `TinyMlp` below: two `Linear` submodules with an `Activation`
//! between them, a `Buffer` of non-trainable state and a config that is deliberately not
//! part of the state.
//!
//! Every check here is host (CPU) only; F04 introduces no device code at all. The
//! contract is `docs/MODULE_CONTRACT.md`.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::core::{Result, Shape};
use ffhq_diffusion_rs::nn::{
    load_state, named_buffers, named_modules, named_parameters, named_state, set_mode,
    tied_parameters, validate, validate_unique_parameters, Buffer, Forward, ForwardCtx, Mode,
    ModeCell, Module, Parameter, Registrar,
};
use ffhq_diffusion_rs::tensor::Tensor;

// ---- helpers ----------------------------------------------------------------------

fn tensor(shape: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_vec(Shape::from_slice(shape), data.to_vec()).expect("tensor")
}

/// Deterministic 64-bit LCG so the demo model's initial weights are reproducible.
struct Lcg {
    state: u64,
}

impl Lcg {
    fn new(seed: u64) -> Lcg {
        Lcg { state: seed.wrapping_mul(2) | 1 }
    }

    fn next(&mut self) -> f32 {
        self.state = self
            .state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.state >> 33) as u32; // 31 random bits
        (bits as f32 / 2147483648.0) * 2.0 - 1.0 // [-1, 1)
    }
}

// ---- the demo model ---------------------------------------------------------------

/// Model configuration. Deliberately *not* registered state: it never appears in
/// `named_state`, so a checkpoint cannot confuse a hyper-parameter with a learned tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MlpConfig {
    in_dim: usize,
    hidden: usize,
    out_dim: usize,
    seed: u64,
}

/// `y = act(x @ w)` — one trainable parameter and one childless, mode-aware leaf.
struct Linear {
    weight: Parameter,
    mode: ModeCell,
}

impl Linear {
    fn new(seed: u64, in_dim: usize, out_dim: usize) -> Linear {
        let mut rng = Lcg::new(seed);
        let data: Vec<f32> = (0..in_dim * out_dim).map(|_| rng.next() * 0.5).collect();
        let weight = Parameter::new(tensor(&[in_dim, out_dim], &data)).expect("parameter");
        Linear { weight, mode: ModeCell::new() }
    }
}

impl Module for Linear {
    fn module_type(&self) -> &'static str {
        "Linear"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)
    }
}

impl Forward for Linear {
    type Input = Var;
    type Output = Var;

    fn forward(&self, ctx: &mut ForwardCtx<'_>, x: Var) -> Result<Var> {
        let w = self.weight.as_graph_leaf(ctx.graph())?;
        ctx.graph().matmul(&x, &w)
    }
}

/// A module that uses the mode: `silu` while training, `relu` while evaluating. It has
/// no state and no children at all.
struct Activation {
    mode: ModeCell,
}

impl Module for Activation {
    fn module_type(&self) -> &'static str {
        "Activation"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }
    // `register` is left at its default: an empty registration.
}

impl Forward for Activation {
    type Input = Var;
    type Output = Var;

    fn forward(&self, ctx: &mut ForwardCtx<'_>, x: Var) -> Result<Var> {
        if self.is_training() {
            ctx.graph().silu(&x)
        } else {
            ctx.graph().relu(&x)
        }
    }
}

/// The small test model: `l1 -> act -> l2`, plus a non-trainable counter buffer.
struct TinyMlp {
    cfg: MlpConfig,
    l1: Linear,
    act: Activation,
    l2: Linear,
    seen: Buffer,
    mode: ModeCell,
}

impl TinyMlp {
    fn new(cfg: MlpConfig) -> TinyMlp {
        TinyMlp {
            cfg,
            l1: Linear::new(cfg.seed, cfg.in_dim, cfg.hidden),
            act: Activation { mode: ModeCell::new() },
            l2: Linear::new(cfg.seed ^ 0x9E37_79B9, cfg.hidden, cfg.out_dim),
            seen: Buffer::new(tensor(&[1], &[0.0])).expect("buffer"),
            mode: ModeCell::new(),
        }
    }
}

impl Module for TinyMlp {
    fn module_type(&self) -> &'static str {
        "TinyMlp"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("l1", &self.l1)?;
        reg.submodule("act", &self.act)?;
        reg.submodule("l2", &self.l2)?;
        reg.buffer("seen", &self.seen)
    }
}

impl Forward for TinyMlp {
    type Input = Var;
    type Output = Var;

    fn forward(&self, ctx: &mut ForwardCtx<'_>, x: Var) -> Result<Var> {
        // non-trainable state that changes during a forward pass
        let n = self.seen.data()?[0] + 1.0;
        self.seen.copy_from_slice(&[n])?;
        let h = self.l1.forward(ctx, x)?;
        let h = self.act.forward(ctx, h)?;
        self.l2.forward(ctx, h)
    }
}

fn demo_cfg() -> MlpConfig {
    MlpConfig { in_dim: 3, hidden: 4, out_dim: 2, seed: 0x5EED }
}

// ---- 1. nested traversal, stable names and order ----------------------------------

#[test]
fn nested_state_has_stable_hierarchical_names_and_order() {
    let mlp = TinyMlp::new(demo_cfg());
    assert_eq!(mlp.cfg, demo_cfg(), "the config is held by the module, outside its state");
    let state = named_state(&mlp).expect("named state");
    let names: Vec<&str> = state.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["l1.weight", "l2.weight", "seen"], "depth-first, registration order");

    // the config is not state
    assert!(!names.iter().any(|n| n.contains("cfg") || n.contains("in_dim")));

    // kinds: parameters are parameters, the buffer is a buffer
    assert!(state[0].1.is_parameter());
    assert!(state[1].1.is_parameter());
    assert_eq!(state[2].1.kind(), "buffer");
    assert_eq!(state[0].1.shape().expect("shape"), Shape::from_slice(&[3, 4]));
    assert_eq!(state[1].1.shape().expect("shape"), Shape::from_slice(&[4, 2]));
    assert_eq!(state[2].1.shape().expect("shape"), Shape::from_slice(&[1]));

    // modules: root under "", then pre-order
    let modules: Vec<String> = named_modules(&mlp)
        .expect("named modules")
        .into_iter()
        .map(|(n, m)| format!("{n}:{}", m.module_type()))
        .collect();
    assert_eq!(
        modules,
        vec![":TinyMlp", "l1:Linear", "act:Activation", "l2:Linear"]
    );
}

#[test]
fn names_and_order_are_identical_across_two_builds() {
    let a = TinyMlp::new(demo_cfg());
    let b = TinyMlp::new(demo_cfg());
    let names = |m: &TinyMlp| -> Vec<String> {
        named_state(m).expect("state").into_iter().map(|(n, _)| n).collect()
    };
    assert_eq!(names(&a), names(&b));
    assert_eq!(names(&a), vec!["l1.weight", "l2.weight", "seen"]);

    // and the values are identical too: the seed is the only randomness
    let data = |m: &TinyMlp| -> Vec<Vec<f32>> {
        named_state(m).expect("state").into_iter().map(|(_, i)| i.data().expect("data")).collect()
    };
    assert_eq!(data(&a), data(&b));
}

// ---- 2. tied weights ---------------------------------------------------------------

/// Two names for one parameter, and a second, independent one.
struct Tied {
    a: Parameter,
    b: Parameter,
    other: Parameter,
    mode: ModeCell,
}

impl Tied {
    fn new() -> Tied {
        let shared = Parameter::new(tensor(&[2], &[1.0, 2.0])).expect("parameter");
        Tied {
            a: shared.clone(),
            b: shared,
            other: Parameter::new(tensor(&[2], &[9.0, 9.0])).expect("parameter"),
            mode: ModeCell::new(),
        }
    }
}

impl Module for Tied {
    fn module_type(&self) -> &'static str {
        "Tied"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("a", &self.a)?;
        reg.parameter("b", &self.b)?;
        reg.parameter("other", &self.other)
    }
}

#[test]
fn tied_weights_keep_identity_and_update_once() {
    let m = Tied::new();
    assert!(m.a.is_same(&m.b), "the two handles are the same parameter");
    assert!(!m.a.is_same(&m.other));

    // state lists every name ...
    let state = named_state(&m).expect("state");
    let names: Vec<&str> = state.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["a", "b", "other"]);
    assert_eq!(state[0].1.id(), state[1].1.id(), "same identity under both names");

    // ... while the optimizer list has each parameter exactly once, under its first name
    let params = named_parameters(&m).expect("named parameters");
    let names: Vec<&str> = params.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["a", "other"], "tied parameter appears once");
    assert!(params[0].1.is_same(&m.a));
    assert!(params[1].1.is_same(&m.other));

    // the sharing is reported, and can be rejected where tying is not intended
    let tied = tied_parameters(&m).expect("tied");
    assert_eq!(tied, vec![("a".to_string(), vec!["b".to_string()])]);
    assert!(validate(&m).is_ok(), "tying is legal");
    let err = validate_unique_parameters(&m).expect_err("strict check rejects tying");
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("a") && err.message().contains("b"), "{err}");

    // one write is seen through both names: the weight is updated once, not twice
    m.a.copy_from_slice(&[4.0, 5.0]).expect("write");
    assert_eq!(m.b.data().expect("data"), vec![4.0, 5.0]);
    assert_eq!(m.other.data().expect("data"), vec![9.0, 9.0], "the other parameter is untouched");
}

#[test]
fn distinct_parameters_of_the_same_shape_are_not_confused() {
    let m = TinyMlp::new(demo_cfg());
    let params = named_parameters(&m).expect("params");
    assert_eq!(params.len(), 2);
    assert!(!params[0].1.is_same(&params[1].1));
    assert!(tied_parameters(&m).expect("tied").is_empty());
    assert!(validate_unique_parameters(&m).is_ok());
}

// ---- 3. buffers are not optimizer parameters --------------------------------------

#[test]
fn buffers_are_excluded_from_named_parameters() {
    let mlp = TinyMlp::new(demo_cfg());
    let param_names: Vec<String> =
        named_parameters(&mlp).expect("params").into_iter().map(|(n, _)| n).collect();
    assert_eq!(param_names, vec!["l1.weight", "l2.weight"]);
    assert!(!param_names.contains(&"seen".to_string()), "a buffer is not a parameter");

    let buffers = named_buffers(&mlp).expect("buffers");
    assert_eq!(buffers.len(), 1);
    assert_eq!(buffers[0].0, "seen");
    assert_eq!(buffers[0].1.data().expect("data"), vec![0.0]);

    // a buffer is still writable state, and a forward pass updates it
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[1, 3], &[0.5, -0.5, 0.25]), false);
    let mut ctx = ForwardCtx::new(&mut g);
    let _ = mlp.forward(&mut ctx, x).expect("forward");
    assert_eq!(buffers[0].1.data().expect("data"), vec![1.0], "buffer updated by forward");
}

// ---- 4. train/eval mode ------------------------------------------------------------

#[test]
fn mode_propagates_to_every_submodule_and_changes_behaviour() {
    let mlp = TinyMlp::new(demo_cfg());
    // default: training
    for (name, m) in named_modules(&mlp).expect("modules") {
        assert_eq!(m.mode(), Mode::Train, "{name:?} defaults to Train");
        assert!(m.is_training());
    }

    set_mode(&mlp, Mode::Eval).expect("set eval");
    for (name, m) in named_modules(&mlp).expect("modules") {
        assert_eq!(m.mode(), Mode::Eval, "{name:?} is in Eval");
        assert!(m.mode().is_eval());
    }
    assert_eq!(mlp.mode(), Mode::Eval);
    assert_eq!(mlp.l1.mode(), Mode::Eval);
    assert_eq!(mlp.act.mode(), Mode::Eval);
    assert_eq!(mlp.l2.mode(), Mode::Eval);

    set_mode(&mlp, Mode::Train).expect("set train");
    assert_eq!(mlp.act.mode(), Mode::Train);

    // the mode-aware module really behaves differently: silu(x) != relu(x) for x < 0
    let x_data = [-2.0f32, -1.0, -0.5, 0.0, 0.5, 1.0];
    let run = |m: &TinyMlp| -> Vec<f32> {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[2, 3], &x_data), false);
        let mut ctx = ForwardCtx::new(&mut g);
        let y = m.forward(&mut ctx, x).expect("forward");
        y.host_data().expect("host").to_vec()
    };
    set_mode(&mlp, Mode::Train).expect("train");
    let train_out = run(&mlp);
    set_mode(&mlp, Mode::Eval).expect("eval");
    let eval_out = run(&mlp);
    assert!(
        train_out.iter().zip(&eval_out).any(|(a, b)| (a - b).abs() > 1e-6),
        "train and eval must differ: {train_out:?} vs {eval_out:?}"
    );

    // an isolated leaf module: silu(-2) = -2 * sigmoid(-2) != 0 = relu(-2)
    let act = Activation { mode: ModeCell::new() };
    let one = |mode: Mode| -> f32 {
        act.set_mode(mode).expect("set mode");
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[1, 1], &[-2.0]), false);
        let mut ctx = ForwardCtx::new(&mut g);
        act.forward(&mut ctx, x).expect("forward").host_data().expect("host")[0]
    };
    let train_val = one(Mode::Train);
    let eval_val = one(Mode::Eval);
    assert!((eval_val - 0.0).abs() < 1e-7, "eval uses relu: {eval_val}");
    let expected_silu = -2.0 / (1.0 + (2.0f32).exp()); // silu(x) = x * sigmoid(x)
    assert!((train_val - expected_silu).abs() < 1e-6, "train uses silu: {train_val}");
}

// ---- 5. empty modules --------------------------------------------------------------

struct Empty {
    mode: ModeCell,
}

impl Module for Empty {
    fn module_type(&self) -> &'static str {
        "Empty"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }
}

#[test]
fn an_empty_module_is_a_valid_module() {
    let m = Empty { mode: ModeCell::new() };
    assert_eq!(m.module_type(), "Empty");
    assert!(named_state(&m).expect("state").is_empty());
    assert!(named_parameters(&m).expect("params").is_empty());
    assert!(named_buffers(&m).expect("buffers").is_empty());
    assert!(tied_parameters(&m).expect("tied").is_empty());
    assert!(validate(&m).is_ok());

    let modules = named_modules(&m).expect("modules");
    assert_eq!(modules.len(), 1, "only the root");
    assert_eq!(modules[0].0, "");

    set_mode(&m, Mode::Eval).expect("set mode");
    assert_eq!(m.mode(), Mode::Eval);

    // a module with no state inside a tree is still traversed (Activation is one)
    let mlp = TinyMlp::new(demo_cfg());
    let names: Vec<String> =
        named_modules(&mlp).expect("modules").into_iter().map(|(n, _)| n).collect();
    assert!(names.contains(&"act".to_string()));
}

// ---- 6. name validation ------------------------------------------------------------

/// Registers whatever names it is told to, so the validation paths can be exercised.
struct BadNames {
    names: Vec<String>,
    p: Parameter,
    b: Buffer,
    mode: ModeCell,
}

impl BadNames {
    fn new(names: &[&str]) -> BadNames {
        BadNames {
            names: names.iter().map(|s| s.to_string()).collect(),
            p: Parameter::new(tensor(&[1], &[1.0])).expect("parameter"),
            b: Buffer::new(tensor(&[1], &[2.0])).expect("buffer"),
            mode: ModeCell::new(),
        }
    }
}

impl Module for BadNames {
    fn module_type(&self) -> &'static str {
        "BadNames"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        for name in &self.names {
            reg.parameter(name, &self.p)?;
            reg.buffer(name, &self.b)?;
        }
        Ok(())
    }
}

#[test]
fn duplicate_names_are_rejected() {
    let m = BadNames::new(&["w", "w"]);
    let err = named_state(&m).expect_err("duplicate name");
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("duplicate"), "{err}");
    assert!(validate(&m).is_err());

    // a parameter and a buffer may not share a name either
    let m = BadNames::new(&["w"]);
    let err = named_state(&m).expect_err("param and buffer with one name");
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("duplicate"), "{err}");

    // the same handle registered twice under one name is the same duplicate check
    struct Twice {
        p: Parameter,
        mode: ModeCell,
    }
    impl Module for Twice {
        fn module_type(&self) -> &'static str {
            "Twice"
        }
        fn mode_cell(&self) -> &ModeCell {
            &self.mode
        }
        fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
            reg.parameter("w", &self.p)?;
            reg.parameter("w", &self.p)
        }
    }
    let t = Twice { p: Parameter::new(tensor(&[1], &[1.0])).expect("parameter"), mode: ModeCell::new() };
    let err = named_state(&t).expect_err("accidental duplicate registration");
    assert_eq!(err.kind(), "state");
}

#[test]
fn invalid_names_are_rejected() {
    for bad in ["", "a.b", "a b"] {
        let m = BadNames::new(&[bad]);
        let err = named_state(&m).expect_err("invalid name");
        assert_eq!(err.kind(), "state", "name {bad:?}");
    }

    // a valid name still works, and a registrar reports what it holds
    let mut reg = Registrar::new();
    assert!(reg.is_empty());
    let p = Parameter::new(tensor(&[1], &[1.0])).expect("parameter");
    reg.parameter("w", &p).expect("register");
    assert_eq!(reg.len(), 1);
    assert_eq!(reg.names(), vec!["w"]);
}

// ---- 7. serialization-ready state iteration ---------------------------------------

#[test]
fn state_iteration_is_serialization_ready() {
    let a = TinyMlp::new(demo_cfg());
    let b = TinyMlp::new(MlpConfig { seed: 0xABCD, ..demo_cfg() });

    // dump: name -> (kind, shape, values), exactly what a checkpoint would store
    let dump: Vec<(String, &'static str, Shape, Vec<f32>)> = named_state(&a)
        .expect("state")
        .into_iter()
        .map(|(n, i)| {
            let kind = i.kind();
            let shape = i.shape().expect("shape");
            (n, kind, shape, i.data().expect("data"))
        })
        .collect();
    assert_eq!(dump.len(), 3);
    assert_eq!(dump[0].1, "parameter");
    assert_eq!(dump[2].1, "buffer");

    // a fresh model has different values ...
    assert_ne!(
        named_state(&a).expect("state")[0].1.data().expect("data"),
        named_state(&b).expect("state")[0].1.data().expect("data")
    );

    // ... and loading the dump by name restores them
    let entries: Vec<(String, Vec<f32>)> = dump.iter().map(|(n, _, _, d)| (n.clone(), d.clone())).collect();
    load_state(&b, &entries).expect("load state");
    let reloaded: Vec<Vec<f32>> =
        named_state(&b).expect("state").into_iter().map(|(_, i)| i.data().expect("data")).collect();
    let original: Vec<Vec<f32>> = dump.iter().map(|(_, _, _, d)| d.clone()).collect();
    assert_eq!(reloaded, original);

    // partial load: entries not mentioned keep their value
    let before = named_state(&b).expect("state")[2].1.data().expect("data");
    load_state(&b, &[("l1.weight".to_string(), vec![0.25; 12])]).expect("partial load");
    assert_eq!(named_state(&b).expect("state")[0].1.data().expect("data"), vec![0.25; 12]);
    assert_eq!(named_state(&b).expect("state")[2].1.data().expect("data"), before);

    // an unknown name, a wrong length and a repeated name are all rejected
    let err = load_state(&b, &[("nope".to_string(), vec![0.0])]).expect_err("unknown name");
    assert_eq!(err.kind(), "state");
    let err = load_state(&b, &[("l1.weight".to_string(), vec![0.0; 3])]).expect_err("bad length");
    assert_eq!(err.kind(), "shape");
    let err = load_state(
        &b,
        &[("l1.weight".to_string(), vec![0.0; 12]), ("l1.weight".to_string(), vec![1.0; 12])],
    )
    .expect_err("repeated name");
    assert_eq!(err.kind(), "state");

    // a failed load leaves the state unchanged
    assert_eq!(named_state(&b).expect("state")[0].1.data().expect("data"), vec![0.25; 12]);
}

// ---- 8. parameters in the autograd graph -------------------------------------------

#[test]
fn a_parameter_enters_the_graph_as_a_leaf_snapshot() {
    let p = Parameter::new(tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0])).expect("parameter");
    let mut g = Graph::new();
    let w = p.as_graph_leaf(&mut g).expect("leaf");
    assert!(w.requires_grad(), "a Parameter is trainable by default");
    let loss = g.sum(&w).expect("sum");
    g.backward(&loss).expect("backward");
    let grad = g.grad(&w).expect("grad query").expect("gradient");
    assert_eq!(grad.host_data().expect("host"), &[1.0, 1.0, 1.0, 1.0]);

    // the graph owns its leaf: the parameter is unchanged by the backward pass ...
    assert_eq!(p.data().expect("data"), vec![1.0, 2.0, 3.0, 4.0]);
    // ... and a write-back is explicit
    p.copy_from_slice(&[0.9, 1.9, 2.9, 3.9]).expect("write back");
    assert_eq!(p.data().expect("data"), vec![0.9, 1.9, 2.9, 3.9]);
}

#[test]
fn a_frozen_parameter_requests_no_gradient() {
    let p = Parameter::frozen(tensor(&[2], &[2.0, 3.0])).expect("parameter");
    assert!(!p.requires_grad());
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2], &[1.0, 1.0]), true);
    let w = p.as_graph_leaf(&mut g).expect("leaf");
    assert!(!w.requires_grad());
    let y = g.mul(&x, &w).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    assert_eq!(g.grad(&x).expect("grad query").expect("x grad").host_data().expect("host"), &[2.0, 3.0]);
    assert!(g.grad(&w).expect("grad query").is_none(), "no gradient for a frozen parameter");
}

// ---- 9. no panics on the fallible paths --------------------------------------------

#[test]
fn a_borrow_conflict_is_an_error_not_a_panic() {
    let p = Parameter::new(tensor(&[1], &[1.0])).expect("parameter");
    let held = p.tensor().expect("read borrow");
    let err = p.copy_from_slice(&[2.0]).expect_err("write while borrowed");
    assert_eq!(err.kind(), "state");
    drop(held);
    p.copy_from_slice(&[2.0]).expect("write after the borrow ends");
    assert_eq!(p.data().expect("data"), vec![2.0]);
}

// ---- 10. layer rules ---------------------------------------------------------------

#[test]
fn nn_layer_source_rules() {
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
    walk("src/nn", &mut files);
    files.sort();
    assert!(files.len() >= 4, "expected the nn modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = std::fs::read_to_string(p).expect("read");
        // L6 may use core, tensor, autograd and itself — nothing above it
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "tensor", "autograd", "nn"].contains(&name.as_str()),
                "{path} refers to crate::{name}; nn (L6) may only use core, tensor, autograd and nn"
            );
            rest = after;
        }
        for forbidden in ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        // no CUDA symbols above the backend
        for cuda in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult", "crate::gpu"] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }
}

// ---- 11. no hidden global registry -------------------------------------------------

#[test]
fn the_module_tree_is_the_only_registry() {
    // Two independent trees with the same shape never see each other's state, and the
    // traversal of one is unaffected by building the other: there is no shared registry.
    let a = TinyMlp::new(demo_cfg());
    let before = named_state(&a).expect("state").len();
    let _b = TinyMlp::new(demo_cfg());
    let _c = Tied::new();
    assert_eq!(named_state(&a).expect("state").len(), before);
    assert_eq!(
        named_parameters(&a).expect("params").len(),
        2,
        "parameters of another tree are not visible"
    );

    // two live trees never share a parameter identity, so a name lookup can never
    // resolve into another tree's state
    let ids_a: Vec<usize> = named_parameters(&a).expect("params").iter().map(|(_, p)| p.id()).collect();
    let ids_b: Vec<usize> =
        named_parameters(&_b).expect("params").iter().map(|(_, p)| p.id()).collect();
    assert!(ids_a.iter().all(|i| !ids_b.contains(i)), "{ids_a:?} vs {ids_b:?}");

    // Cell-based mode is per module, not process-wide
    let m1 = Empty { mode: ModeCell::new() };
    let m2 = Empty { mode: ModeCell::new() };
    m1.set_mode(Mode::Eval).expect("set");
    assert_eq!(m1.mode(), Mode::Eval);
    assert_eq!(m2.mode(), Mode::Train);
}
