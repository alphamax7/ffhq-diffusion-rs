//! F06 — reusable layers and model composition.
//!
//! The acceptance of F06 is "examples compile/run; parity evidence exists; no
//! unsupported feature claims". This file is that evidence:
//!
//! * `parity_*` tests compare a framework layer's forward against an **existing**
//!   reference on the same weights — the F05 functional ops (which F05 validated
//!   against the CPU references in `tests/llm.rs` and the legacy kernels), the legacy
//!   `llm::rope_tables` tables and the legacy host MLP `jepa::predictor::JepaPredictor`;
//! * `grad_*` tests compare the analytic gradient from one `backward` against a central
//!   finite difference of the same scalar loss;
//! * `errors_*` tests check that a bad shape or a bad configuration is a structured
//!   `Error`, never a panic;
//! * `state_*` tests check parameter naming, the parameter count and weight tying.
//!
//! Everything here is host (CPU) only: F06 adds no device code (the L6 source rule
//! forbids it), so there is no CPU-vs-CUDA parity to measure. The contract is
//! `docs/LAYERS_CONTRACT.md`.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::core::{Result, Shape};
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::jepa::predictor::JepaPredictor;
use ffhq_diffusion_rs::nn::layers::{
    AttentionConfig, Embedding, EmbeddingConfig, Layer, LayerNorm, LayerNormConfig, Linear,
    LinearConfig, MultiHeadAttention, Residual, RmsNorm, RmsNormConfig, Rope, RopeConfig,
    Sequential, Silu, SwiGlu,
};
use ffhq_diffusion_rs::nn::{
    named_buffers, named_parameters, tied_parameters, Forward, ForwardCtx, Mode, ModeCell, Module,
    Parameter, Registrar,
};
use ffhq_diffusion_rs::tensor::Tensor;

// ---- helpers ----------------------------------------------------------------------

fn tensor(shape: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_vec(Shape::from_slice(shape), data.to_vec()).expect("tensor")
}

fn host(t: &Tensor<'_>) -> Vec<f32> {
    t.host_data().expect("host data").to_vec()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "length mismatch");
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max)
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

/// Overwrite a parameter with a deterministic value so two implementations can be
/// compared on *identical* weights.
fn set_param(p: &Parameter, values: &[f32]) {
    p.copy_from_slice(values).expect("copy into parameter");
}

/// Central finite difference of `loss()` with respect to `param[i]`, step `h`.
fn numeric_grad(loss: &dyn Fn() -> Result<f32>, param: &Parameter, h: f32) -> Vec<f32> {
    let base = param.data().expect("parameter data");
    let mut out = vec![0f32; base.len()];
    for i in 0..base.len() {
        let mut plus = base.clone();
        plus[i] += h;
        param.copy_from_slice(&plus).expect("perturb");
        let lp = loss().expect("loss at +h");
        let mut minus = base.clone();
        minus[i] -= h;
        param.copy_from_slice(&minus).expect("perturb");
        let lm = loss().expect("loss at -h");
        out[i] = (lp - lm) / (2.0 * h);
    }
    param.copy_from_slice(&base).expect("restore");
    out
}

// ---- 1. configuration validation ---------------------------------------------------

#[test]
fn configs_validate_dimensions_at_construction() {
    assert_eq!(
        Linear::new(LinearConfig::new(0, 4), 1).expect_err("zero in_features").kind(),
        "shape"
    );
    assert_eq!(
        Linear::new(LinearConfig::new(4, 0), 1).expect_err("zero out_features").kind(),
        "shape"
    );
    assert_eq!(
        Embedding::new(EmbeddingConfig::new(0, 4), 1).expect_err("zero vocab").kind(),
        "shape"
    );
    assert_eq!(
        Embedding::new(EmbeddingConfig::new(4, 0), 1).expect_err("zero dim").kind(),
        "shape"
    );
    assert_eq!(
        RmsNorm::new(RmsNormConfig { dim: 0, eps: 1e-5 }).expect_err("zero dim").kind(),
        "shape"
    );
    assert_eq!(
        RmsNorm::new(RmsNormConfig { dim: 4, eps: -1.0 }).expect_err("negative eps").kind(),
        "shape"
    );
    assert_eq!(
        LayerNorm::new(LayerNormConfig { dim: 4, eps: f32::NAN })
            .expect_err("non-finite eps")
            .kind(),
        "shape"
    );
    // d_model not divisible by n_heads
    assert_eq!(
        MultiHeadAttention::new(AttentionConfig::new(7, 2, 4), 1)
            .expect_err("not divisible")
            .kind(),
        "shape"
    );
    // odd head width: RoPE rotates pairs
    assert_eq!(
        MultiHeadAttention::new(AttentionConfig::new(6, 2, 4), 1)
            .expect_err("odd head dim")
            .kind(),
        "shape"
    );
    assert_eq!(
        MultiHeadAttention::new(AttentionConfig::new(8, 0, 4), 1)
            .expect_err("zero heads")
            .kind(),
        "shape"
    );
    assert_eq!(
        MultiHeadAttention::new(AttentionConfig::new(8, 2, 0), 1)
            .expect_err("zero max_seq")
            .kind(),
        "shape"
    );
    assert_eq!(
        Rope::new(RopeConfig { max_seq: 4, head_dim: 3, base: 10000.0 })
            .expect_err("odd rope head dim")
            .kind(),
        "shape"
    );
    assert_eq!(
        Rope::new(RopeConfig { max_seq: 4, head_dim: 4, base: 1.0 })
            .expect_err("bad rope base")
            .kind(),
        "shape"
    );

    // the valid cases construct
    assert!(Linear::new(LinearConfig::new(4, 3), 1).is_ok());
    assert!(MultiHeadAttention::new(AttentionConfig::new(8, 2, 6), 1).is_ok());
    assert!(Rope::new(RopeConfig::new(8, 4)).is_ok());
}

// ---- 2. forward shape errors are structured -----------------------------------------

#[test]
fn forward_shape_errors_are_structured_not_panics() {
    let lin = Linear::new(LinearConfig::new(3, 2), 7).expect("linear");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 4], &data(8, 1)), false);
    let e = lin.forward_var(&mut ForwardCtx::new(&mut g), &x).expect_err("width mismatch");
    assert_eq!(e.kind(), "shape");
    assert!(e.message().contains("Linear"), "{e}");

    // wrong rank
    let mut g = Graph::new();
    let x1 = g.leaf(tensor(&[3], &data(3, 1)), false);
    assert_eq!(
        lin.forward_var(&mut ForwardCtx::new(&mut g), &x1)
            .expect_err("rank 1")
            .kind(),
        "shape"
    );

    // norm width
    let rms = RmsNorm::new(RmsNormConfig::new(4)).expect("rms");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 5], &data(10, 2)), false);
    assert_eq!(
        rms.forward_var(&mut ForwardCtx::new(&mut g), &x)
            .expect_err("rms width")
            .kind(),
        "shape"
    );

    // embedding index out of range
    let emb = Embedding::new(EmbeddingConfig::new(5, 3), 3).expect("embedding");
    let mut g = Graph::new();
    let e = emb
        .forward_tokens(&mut ForwardCtx::new(&mut g), &[0, 5])
        .expect_err("index out of range");
    assert_eq!(e.kind(), "shape");

    // attention width
    let attn = MultiHeadAttention::new(AttentionConfig::new(8, 2, 6), 5).expect("attention");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[3, 7], &data(21, 4)), false);
    assert_eq!(
        attn.forward_var(&mut ForwardCtx::new(&mut g), &x)
            .expect_err("attn width")
            .kind(),
        "shape"
    );

    // sequence longer than the mask buffer
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[9, 8], &data(72, 5)), false);
    assert_eq!(
        attn.forward_var(&mut ForwardCtx::new(&mut g), &x)
            .expect_err("too long")
            .kind(),
        "shape"
    );

    // rope position overflow
    let rope = Rope::new(RopeConfig::new(2, 4)).expect("rope");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[6, 4], &data(24, 6)), false);
    assert_eq!(
        rope.apply(&mut ForwardCtx::new(&mut g), &x, 2)
            .expect_err("too many positions")
            .kind(),
        "shape"
    );
}

// ---- 3. linear parity with the F05 functional layer --------------------------------

#[test]
fn parity_linear_matches_functional_matmul_and_bias() {
    let rows = 3;
    let i = 5;
    let o = 4;
    let lin = Linear::new(LinearConfig::new(i, o), 11).expect("linear");
    let w = data(i * o, 21);
    let b = data(o, 31);
    set_param(lin.weight(), &w);
    set_param(lin.bias().expect("bias"), &b);

    let xd = data(rows * i, 41);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, i], &xd), false);
    let y = lin.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    let got = host(y.tensor());

    // reference: x @ W (+ b) with the F05 functional ops, in the same [in, out] layout
    let xt = tensor(&[rows, i], &xd);
    let wt = tensor(&[i, o], &w);
    let bt = tensor(&[o], &b);
    let mm = F::matmul(&xt, &wt).expect("functional matmul");
    let want = host(&F::add(&mm, &bcast_rows(&bt, rows, o)).expect("functional add"));
    assert_eq!(max_diff(&got, &want), 0.0, "linear must be bit-identical to x@W+b");

    // the no-bias variant is exactly x @ W
    let lin_nb = Linear::new(LinearConfig { in_features: i, out_features: o, bias: false }, 12)
        .expect("linear");
    set_param(lin_nb.weight(), &w);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, i], &xd), false);
    let y = lin_nb.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    assert_eq!(host(y.tensor()), host(&mm), "bias-free linear must be bit-identical");
}

/// Tile a `[cols]` vector over `rows` rows, for a functional `add` reference.
fn bcast_rows(b: &Tensor<'_>, rows: usize, cols: usize) -> Tensor<'static> {
    let bd = host(b);
    let mut out = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        out.extend_from_slice(&bd);
    }
    tensor(&[rows, cols], &out)
}

// ---- 4. norm parity ----------------------------------------------------------------

#[test]
fn parity_rmsnorm_and_layernorm_match_the_functional_layer() {
    let rows = 4;
    let d = 6;
    let xd = data(rows * d, 51);

    let rms = RmsNorm::new(RmsNormConfig { dim: d, eps: 1e-5 }).expect("rms");
    let w = data(d, 61);
    set_param(rms.weight(), &w);

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let y = rms.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("rms forward");
    let want = F::rms_norm(&tensor(&[rows, d], &xd), Some(&tensor(&[d], &w)), 1e-5)
        .expect("functional rms_norm");
    assert_close(&host(y.tensor()), &host(&want), 1e-6, "rms_norm parity");

    let ln = LayerNorm::new(LayerNormConfig { dim: d, eps: 1e-5 }).expect("layernorm");
    let lw = data(d, 71);
    let lb = data(d, 81);
    set_param(ln.weight(), &lw);
    set_param(ln.bias(), &lb);

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let y = ln.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("ln forward");
    let want = F::layer_norm(
        &tensor(&[rows, d], &xd),
        Some(&tensor(&[d], &lw)),
        Some(&tensor(&[d], &lb)),
        1e-5,
    )
    .expect("functional layer_norm");
    assert_close(&host(y.tensor()), &host(&want), 1e-6, "layer_norm parity");
}

// ---- 5. embedding parity -----------------------------------------------------------

#[test]
fn parity_embedding_matches_the_functional_gather() {
    let emb = Embedding::new(EmbeddingConfig::new(6, 4), 91).expect("embedding");
    let w = data(24, 101);
    set_param(emb.weight(), &w);
    let tokens = [3usize, 0, 5, 3];

    let mut g = Graph::new();
    let y = emb
        .forward_tokens(&mut ForwardCtx::new(&mut g), &tokens)
        .expect("embedding forward");
    let want = F::embedding(&tensor(&[6, 4], &w), &tokens).expect("functional embedding");
    assert_eq!(host(y.tensor()), host(&want), "embedding parity (bit-identical)");
    assert_eq!(y.shape().as_slice(), &[4, 4]);
}

// ---- 6. activation parity ----------------------------------------------------------

#[test]
fn parity_silu_and_swiglu_match_the_functional_layer() {
    let xd = data(12, 111);
    let silu = Silu::new();
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[3, 4], &xd), false);
    let y = silu.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("silu");
    let want = F::silu(&tensor(&[3, 4], &xd)).expect("functional silu");
    assert_eq!(host(y.tensor()), host(&want), "silu parity (bit-identical)");

    let sw = SwiGlu::new(4, 6, 121).expect("swiglu");
    let gw = data(24, 131);
    let uw = data(24, 141);
    set_param(sw.gate().weight(), &gw);
    set_param(sw.up().weight(), &uw);

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[3, 4], &xd), false);
    let y = sw.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("swiglu");
    let xt = tensor(&[3, 4], &xd);
    let gate = F::matmul(&xt, &tensor(&[4, 6], &gw)).expect("gate");
    let up = F::matmul(&xt, &tensor(&[4, 6], &uw)).expect("up");
    let want = F::mul(&F::silu(&gate).expect("silu"), &up).expect("mul");
    assert_close(&host(y.tensor()), &host(&want), 1e-6, "swiglu parity");
}

// ---- 7. RoPE parity against the legacy tables --------------------------------------

#[test]
fn parity_rope_matches_the_legacy_tables_and_rotation() {
    let positions = 3;
    let heads = 2;
    let d = 4; // head dim
    let half = d / 2;
    let rope = Rope::new(RopeConfig::new(positions, d)).expect("rope");

    // the legacy table builder, one row per (position, head)
    let mut pos = Vec::new();
    for t in 0..positions {
        for _ in 0..heads {
            pos.push(t);
        }
    }
    let (legacy_cos, legacy_sin) = ffhq_diffusion_rs::llm::rope_tables(&pos, d, 10000.0);

    // the module's stored tables must agree with the legacy tables for every position
    let cos_buf = rope.cos().data().expect("cos");
    let sin_buf = rope.sin().data().expect("sin");
    for (r, &p) in pos.iter().enumerate() {
        for i in 0..half {
            let lc = legacy_cos[r * half + i];
            let ls = legacy_sin[r * half + i];
            assert!(
                (cos_buf[p * half + i] - lc).abs() < 1e-7,
                "cos table differs at position {p}, pair {i}"
            );
            assert!(
                (sin_buf[p * half + i] - ls).abs() < 1e-7,
                "sin table differs at position {p}, pair {i}"
            );
        }
    }

    // and the rotation must be the legacy split-half rotation
    let xd = data(positions * heads * d, 151);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[positions * heads, d], &xd), false);
    let y = rope
        .apply(&mut ForwardCtx::new(&mut g), &x, heads)
        .expect("rope forward");
    let rows = positions * heads;
    let mut want = vec![0f32; rows * d];
    for r in 0..rows {
        for i in 0..half {
            let a = xd[r * d + i];
            let b = xd[r * d + i + half];
            let c = legacy_cos[r * half + i];
            let s = legacy_sin[r * half + i];
            want[r * d + i] = a * c - b * s;
            want[r * d + i + half] = a * s + b * c;
        }
    }
    assert_close(&host(y.tensor()), &want, 1e-6, "rope parity with the legacy rotation");
}

// ---- 8. attention parity with the F05 scaled-dot-product reference -----------------

#[test]
fn parity_attention_matches_the_functional_scaled_dot_product_reference() {
    let t = 3;
    let d = 8;
    let heads = 2;
    let hd = d / heads;
    let attn = MultiHeadAttention::new(AttentionConfig::new(d, heads, 6), 161).expect("attention");
    let xd = data(t * d, 171);
    let wq = data(d * d, 181);
    let wk = data(d * d, 191);
    let wv = data(d * d, 201);
    let wo = data(d * d, 211);
    set_param(attn.wq().weight(), &wq);
    set_param(attn.wk().weight(), &wk);
    set_param(attn.wv().weight(), &wv);
    set_param(attn.wo().weight(), &wo);

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[t, d], &xd), false);
    let y = attn.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("attention");
    let got = host(y.tensor());

    // reference, built from the F05 functional ops only
    let xt = tensor(&[t, d], &xd);
    let q = F::matmul(&xt, &tensor(&[d, d], &wq)).expect("q");
    let k = F::matmul(&xt, &tensor(&[d, d], &wk)).expect("k");
    let v = F::matmul(&xt, &tensor(&[d, d], &wv)).expect("v");

    let positions: Vec<usize> = (0..t).collect();
    let (cos, sin) = ffhq_diffusion_rs::llm::rope_tables(&positions, hd, 10000.0);
    let qr = rope_rows(&host(&q), t, hd, &cos, &sin);
    let kr = rope_rows(&host(&k), t, hd, &cos, &sin);

    let mask = F::causal_mask(t, t).expect("causal mask");
    let scale = 1.0 / (hd as f32).sqrt();
    let vh = host(&v);
    let mut out = vec![0f32; t * d];
    for h in 0..heads {
        let qh = head(&qr, t, h, heads, hd);
        let kh = head(&kr, t, h, heads, hd);
        let vhh = head(&vh, t, h, heads, hd);
        let oh = F::scaled_dot_product_attention(
            &tensor(&[t, hd], &qh),
            &tensor(&[t, hd], &kh),
            &tensor(&[t, hd], &vhh),
            Some(&mask),
            Some(scale),
        )
        .expect("reference attention");
        let ohd = host(&oh);
        for i in 0..t {
            for j in 0..hd {
                out[i * d + h * hd + j] = ohd[i * hd + j];
            }
        }
    }
    let want = host(&F::matmul(&tensor(&[t, d], &out), &tensor(&[d, d], &wo)).expect("wo"));
    assert_close(&got, &want, 1e-5, "attention parity with the F05 reference");
}

/// Apply the split-half rotation to every head of a `[T, H*hd]` buffer.
fn rope_rows(x: &[f32], t: usize, hd: usize, cos: &[f32], sin: &[f32]) -> Vec<f32> {
    let half = hd / 2;
    let d = x.len() / t;
    let heads = d / hd;
    let mut out = x.to_vec();
    for i in 0..t {
        for h in 0..heads {
            let base = i * d + h * hd;
            for j in 0..half {
                let a = x[base + j];
                let b = x[base + j + half];
                let c = cos[i * half + j];
                let s = sin[i * half + j];
                out[base + j] = a * c - b * s;
                out[base + j + half] = a * s + b * c;
            }
        }
    }
    out
}

/// Extract head `h` of a `[T, H*hd]` buffer as a contiguous `[T, hd]`.
fn head(x: &[f32], t: usize, h: usize, heads: usize, hd: usize) -> Vec<f32> {
    let d = heads * hd;
    let mut out = Vec::with_capacity(t * hd);
    for i in 0..t {
        out.extend_from_slice(&x[i * d + h * hd..i * d + h * hd + hd]);
    }
    out
}

// ---- 9. the tiny MLP against the legacy JEPA predictor -----------------------------

#[test]
fn parity_tiny_mlp_matches_the_legacy_jepa_predictor() {
    let d = 4;
    let hidden = 6;
    let rows = 3;
    let p = JepaPredictor::init(d, hidden, 221);

    // the same model built from framework layers only
    let l1 = Linear::new(LinearConfig::new(d, hidden), 1).expect("l1");
    let act = Silu::new();
    let l2 = Linear::new(LinearConfig::new(hidden, d), 2).expect("l2");
    set_param(l1.weight(), &p.w1);
    set_param(l1.bias().expect("b1"), &p.b1);
    set_param(l2.weight(), &p.w2);
    set_param(l2.bias().expect("b2"), &p.b2);

    let xd = data(rows * d, 231);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), false);
    let mut ctx = ForwardCtx::new(&mut g);
    let h = l1.forward_var(&mut ctx, &x).expect("l1");
    let h = act.forward_var(&mut ctx, &h).expect("silu");
    let y = l2.forward_var(&mut ctx, &h).expect("l2");
    let got = host(y.tensor());

    let want = p.forward(&xd, rows);
    assert_close(&got, &want, 1e-5, "MLP parity with jepa::predictor::JepaPredictor");
}

// ---- 10. the same MLP as a Sequential ----------------------------------------------

#[test]
fn sequential_composes_in_order_and_names_its_children() {
    let l1 = Linear::new(LinearConfig::new(3, 4), 5).expect("l1");
    let l2 = Linear::new(LinearConfig::new(4, 2), 6).expect("l2");
    let seq = Sequential::new()
        .push(Box::new(l1))
        .push(Box::new(Silu::new()))
        .push(Box::new(l2));

    assert_eq!(seq.len(), 3);
    assert!(!seq.is_empty());

    let names: Vec<String> = named_parameters(&seq)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        names,
        vec!["0.weight", "0.bias", "2.weight", "2.bias"],
        "children are named by index, in push order"
    );

    let xd = data(2 * 3, 241);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3], &xd), false);
    let y = seq.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("sequential");
    assert_eq!(y.shape().as_slice(), &[2, 2]);

    // the empty chain is the identity
    let empty = Sequential::new();
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3], &xd), false);
    let y = empty.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("empty sequential");
    assert_eq!(host(y.tensor()), xd);
}

// ---- 11. the residual wrapper ------------------------------------------------------

#[test]
fn residual_adds_the_input_to_the_inner_layer() {
    let inner = Linear::new(LinearConfig::new(3, 3), 7).expect("inner");
    let w = data(9, 251);
    set_param(inner.weight(), &w);
    let res = Residual::new(inner);

    let xd = data(2 * 3, 261);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3], &xd), false);
    let y = res.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("residual");
    let want = host(
        &F::add(
            &tensor(&[2, 3], &xd),
            &F::matmul(&tensor(&[2, 3], &xd), &tensor(&[3, 3], &w)).expect("matmul"),
        )
        .expect("add"),
    );
    assert_eq!(host(y.tensor()), want, "residual is bit-identical to x + x@W");

    let names: Vec<String> = named_parameters(&res)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, vec!["inner.weight", "inner.bias"]);
}

// ---- 12. parameter naming, counts and tying ----------------------------------------

#[test]
fn state_names_are_stable_and_a_tied_weight_is_reported_once() {
    let emb = Embedding::new(EmbeddingConfig::new(8, 4), 271).expect("embedding");
    let head = Linear::tied(emb.weight().clone()).expect("tied head");

    let names: Vec<String> = named_parameters(&emb)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(names, vec!["weight"]);

    // the tied head shares the handle: the pair reports one parameter
    struct Tied {
        emb: Embedding,
        head: Linear,
        mode: ModeCell,
    }
    impl Module for Tied {
        fn module_type(&self) -> &'static str {
            "Tied"
        }
        fn mode_cell(&self) -> &ModeCell {
            &self.mode
        }
        fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
            reg.submodule("emb", &self.emb)?;
            reg.submodule("head", &self.head)?;
            Ok(())
        }
    }
    let tied = Tied { emb, head, mode: ModeCell::new() };
    let all = named_parameters(&tied).expect("parameters");
    assert_eq!(
        all.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        vec!["emb.weight"],
        "a tied weight is reported once, under the first name it was reached by"
    );
    let pairs = tied_parameters(&tied).expect("tied");
    assert_eq!(pairs.len(), 1);
    assert_eq!(pairs[0].0, "emb.weight", "the first name the parameter was reached by");
    assert_eq!(
        pairs[0].1,
        vec!["head.weight".to_string()],
        "the other names the one parameter is registered under"
    );

    // the tied layer's own forward works: the shared weight is [vocab, dim] = [8, 4], so
    // the tied head is a `Linear` with in = 8, out = 4 and maps a [2, 8] input to [2, 4]
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 8], &data(16, 281)), false);
    let y = tied.head.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("tied forward");
    assert_eq!(y.shape().as_slice(), &[2, 4]);
}

// ---- 13. gradient checks ------------------------------------------------------------

#[test]
fn grad_linear_and_norms_match_finite_differences() {
    let rows = 2;
    let i = 3;
    let o = 4;
    let lin = Linear::new(LinearConfig::new(i, o), 291).expect("linear");
    set_param(lin.weight(), &data(i * o, 301));
    set_param(lin.bias().expect("bias"), &data(o, 311));
    let xd = data(rows * i, 321);
    let seed = data(rows * o, 331);

    // L = sum(y * seed)
    let loss = || -> Result<f32> {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, i], &xd), false);
        let y = lin.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let s = g.leaf(tensor(&[rows, o], &seed), false);
        let p = g.mul(&y, &s)?;
        let t = g.sum(&p)?;
        g.backward(&t)?;
        Ok(t.host_data()?[0])
    };

    // the analytic gradients, from one backward pass over the same computation
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, i], &xd), false);
    let w = lin.weight().as_graph_leaf(&mut g).expect("weight leaf");
    let b = lin.bias().expect("bias").as_graph_leaf(&mut g).expect("bias leaf");
    let mm = g.matmul(&x, &w).expect("matmul");
    let y = g.add_bias(&mm, &b).expect("bias");
    let s = g.leaf(tensor(&[rows, o], &seed), false);
    let p = g.mul(&y, &s).expect("mul");
    let t = g.sum(&p).expect("sum");
    g.backward(&t).expect("backward");
    let dw = host(g.grad(&w).expect("grad").expect("weight grad"));
    let db = host(g.grad(&b).expect("grad").expect("bias grad"));

    let num_w = numeric_grad(&loss, lin.weight(), 1e-3);
    let num_b = numeric_grad(&loss, lin.bias().expect("bias"), 1e-3);
    assert_close(&dw, &num_w, 2e-3, "linear weight gradient");
    assert_close(&db, &num_b, 2e-3, "linear bias gradient");
}

#[test]
fn grad_norms_match_finite_differences() {
    let rows = 2;
    let d = 4;
    let xd = data(rows * d, 341);
    let seed = data(rows * d, 351);

    let rms = RmsNorm::new(RmsNormConfig { dim: d, eps: 1e-5 }).expect("rms");
    set_param(rms.weight(), &data(d, 361));

    let loss = || -> Result<f32> {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let y = rms.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let s = g.leaf(tensor(&[rows, d], &seed), false);
        let prod = g.mul(&y, &s)?;
        let t = g.sum(&prod)?;
        g.backward(&t)?;
        Ok(t.host_data()?[0])
    };

    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), true);
    let w = rms.weight().as_graph_leaf(&mut g).expect("w");
    let y = g.rms_norm(&x, &w, 1e-5).expect("rms");
    let s = g.leaf(tensor(&[rows, d], &seed), false);
    let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
    g.backward(&t).expect("backward");
    let dx = host(g.grad(&x).expect("grad").expect("dx"));
    let dw = host(g.grad(&w).expect("grad").expect("dw"));

    let num_dw = numeric_grad(&loss, rms.weight(), 1e-3);
    assert_close(&dw, &num_dw, 2e-3, "rms_norm weight gradient");
    // the input gradient: perturb x by rebuilding the graph with a shifted leaf
    let mut num_dx = vec![0f32; rows * d];
    let h = 1e-3;
    for i in 0..rows * d {
        let mut xp = xd.clone();
        xp[i] += h;
        let mut g = Graph::new();
        let xx = g.leaf(tensor(&[rows, d], &xp), false);
        let y = rms.forward_var(&mut ForwardCtx::new(&mut g), &xx).expect("rms");
        let s = g.leaf(tensor(&[rows, d], &seed), false);
        let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
        let lp = t.host_data().expect("loss")[0];
        let mut xm = xd.clone();
        xm[i] -= h;
        let mut g = Graph::new();
        let xx = g.leaf(tensor(&[rows, d], &xm), false);
        let y = rms.forward_var(&mut ForwardCtx::new(&mut g), &xx).expect("rms");
        let s = g.leaf(tensor(&[rows, d], &seed), false);
        let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
        let lm = t.host_data().expect("loss")[0];
        num_dx[i] = (lp - lm) / (2.0 * h);
    }
    assert_close(&dx, &num_dx, 2e-3, "rms_norm input gradient");

    // LayerNorm: all three gradients
    let ln = LayerNorm::new(LayerNormConfig { dim: d, eps: 1e-5 }).expect("ln");
    set_param(ln.weight(), &data(d, 371));
    set_param(ln.bias(), &data(d, 381));
    let ln_loss = || -> Result<f32> {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[rows, d], &xd), false);
        let y = ln.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let s = g.leaf(tensor(&[rows, d], &seed), false);
        let prod = g.mul(&y, &s)?;
        let t = g.sum(&prod)?;
        g.backward(&t)?;
        Ok(t.host_data()?[0])
    };
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[rows, d], &xd), true);
    let w = ln.weight().as_graph_leaf(&mut g).expect("w");
    let b = ln.bias().as_graph_leaf(&mut g).expect("b");
    let y = g.layer_norm(&x, &w, &b, 1e-5).expect("ln");
    let s = g.leaf(tensor(&[rows, d], &seed), false);
    let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
    g.backward(&t).expect("backward");
    assert_close(
        &host(g.grad(&w).expect("grad").expect("dw")),
        &numeric_grad(&ln_loss, ln.weight(), 1e-3),
        2e-3,
        "layer_norm weight gradient",
    );
    assert_close(
        &host(g.grad(&b).expect("grad").expect("db")),
        &numeric_grad(&ln_loss, ln.bias(), 1e-3),
        2e-3,
        "layer_norm bias gradient",
    );
}

#[test]
fn grad_embedding_scatter_adds_repeated_rows() {
    let emb = Embedding::new(EmbeddingConfig::new(5, 3), 391).expect("embedding");
    set_param(emb.weight(), &data(15, 401));
    let tokens = [2usize, 0, 2];
    let seed = data(3 * 3, 411);

    let loss = || -> Result<f32> {
        let mut g = Graph::new();
        let y = emb.forward_tokens(&mut ForwardCtx::new(&mut g), &tokens)?;
        let s = g.leaf(tensor(&[3, 3], &seed), false);
        let prod = g.mul(&y, &s)?;
        let t = g.sum(&prod)?;
        g.backward(&t)?;
        Ok(t.host_data()?[0])
    };

    // the analytic weight gradient, from a graph that owns the weight leaf
    let mut g = Graph::new();
    let w = emb.weight().as_graph_leaf(&mut g).expect("w");
    let y = g.gather(&w, &tokens).expect("gather");
    let s = g.leaf(tensor(&[3, 3], &seed), false);
    let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
    g.backward(&t).expect("backward");
    let dw = host(g.grad(&w).expect("grad").expect("dw"));

    let num = numeric_grad(&loss, emb.weight(), 1e-3);
    assert_close(&dw, &num, 1e-4, "embedding weight gradient");

    // row 2 is gathered twice: its gradient is the sum of both contributions
    for j in 0..3 {
        let expect = seed[j] + seed[2 * 3 + j];
        assert!(
            (dw[2 * 3 + j] - expect).abs() < 1e-6,
            "row 2 gradient must accumulate both gathers: got {} want {expect}",
            dw[2 * 3 + j]
        );
    }
    for j in 0..3 {
        assert_eq!(dw[1 * 3 + j], 0.0, "an untouched row gets no gradient");
    }
}

// ---- 14. the tiny decoder block ------------------------------------------------------

/// A tiny decoder block built only from the public framework API: pre-attention RMSNorm,
/// causal multi-head self-attention with RoPE, a residual add, pre-MLP RMSNorm, a
/// SwiGLU MLP, a down projection and a second residual add.
struct TinyDecoderBlock {
    attn_norm: RmsNorm,
    attn: MultiHeadAttention,
    mlp_norm: RmsNorm,
    mlp: SwiGlu,
    down: Linear,
    mode: ModeCell,
}

impl TinyDecoderBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, max_seq: usize, seed: u64) -> Result<Self> {
        Ok(TinyDecoderBlock {
            attn_norm: RmsNorm::new(RmsNormConfig::new(d_model))?,
            attn: MultiHeadAttention::new(AttentionConfig::new(d_model, n_heads, max_seq), seed)?,
            mlp_norm: RmsNorm::new(RmsNormConfig::new(d_model))?,
            mlp: SwiGlu::new(d_model, d_ff, seed.wrapping_add(1))?,
            down: Linear::new(LinearConfig { in_features: d_ff, out_features: d_model, bias: false }, seed.wrapping_add(2))?,
            mode: ModeCell::new(),
        })
    }
}

impl Module for TinyDecoderBlock {
    fn module_type(&self) -> &'static str {
        "TinyDecoderBlock"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("attn_norm", self.attn_norm.as_module())?;
        reg.submodule("attn", self.attn.as_module())?;
        reg.submodule("mlp_norm", self.mlp_norm.as_module())?;
        reg.submodule("mlp", self.mlp.as_module())?;
        reg.submodule("down", self.down.as_module())
    }
}

impl Layer for TinyDecoderBlock {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let h = self.attn_norm.forward_var(ctx, x)?;
        let a = self.attn.forward_var(ctx, &h)?;
        let x_mid = ctx.graph().add(x, &a)?;
        let h2 = self.mlp_norm.forward_var(ctx, &x_mid)?;
        let m = self.mlp.forward_var(ctx, &h2)?;
        let d = self.down.forward_var(ctx, &m)?;
        ctx.graph().add(&x_mid, &d)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}

#[test]
fn tiny_decoder_block_runs_and_has_a_stable_parameter_count() {
    let d = 8;
    let heads = 2;
    let d_ff = 12;
    let block = TinyDecoderBlock::new(d, heads, d_ff, 6, 421).expect("decoder block");

    let names: Vec<String> = named_parameters(&block)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(
        names,
        vec![
            "attn_norm.weight",
            "attn.wq.weight",
            "attn.wk.weight",
            "attn.wv.weight",
            "attn.wo.weight",
            "mlp_norm.weight",
            "mlp.gate.weight",
            "mlp.up.weight",
            "down.weight",
        ],
        "parameter names are stable and depth-first"
    );

    // parameter count, computed from the registration and from the shapes
    let total: usize = named_parameters(&block)
        .expect("parameters")
        .iter()
        .map(|(_, p)| p.numel().expect("numel"))
        .sum();
    let expect = d // attn_norm
        + 4 * d * d // wq, wk, wv, wo
        + d // mlp_norm
        + 2 * d * d_ff // gate, up
        + d_ff * d; // down
    assert_eq!(total, expect, "parameter count matches the layer shapes");

    // buffers are reported separately and never as parameters
    let buffers: Vec<String> = named_buffers(&block)
        .expect("buffers")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert_eq!(buffers, vec!["attn.rope.cos", "attn.rope.sin", "attn.causal_mask"]);

    // the forward runs on a [T, d] input and produces finite values
    let t = 3;
    let xd = data(t * d, 431);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[t, d], &xd), false);
    let y = block.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    assert_eq!(y.shape().as_slice(), &[t, d]);
    assert!(host(y.tensor()).iter().all(|v| v.is_finite()), "forward output must be finite");

    // mode propagation reaches every child
    ffhq_diffusion_rs::nn::set_mode(&block, Mode::Eval).expect("set_mode");
    assert_eq!(block.mode(), Mode::Eval);
    assert_eq!(block.attn.mode(), Mode::Eval);
    assert_eq!(block.attn.rope().mode(), Mode::Eval);
}

#[test]
fn tiny_decoder_block_has_finite_gradients_that_match_finite_differences() {
    let d = 4;
    let heads = 2;
    let d_ff = 6;
    let t = 3;
    let block = TinyDecoderBlock::new(d, heads, d_ff, 4, 441).expect("decoder block");
    let xd = data(t * d, 451);
    let seed = data(t * d, 461);

    // L = sum(y * seed), through the block's own forward
    let loss = || -> Result<f32> {
        let mut g = Graph::new();
        let x = g.leaf(tensor(&[t, d], &xd), false);
        let y = block.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let s = g.leaf(tensor(&[t, d], &seed), false);
        let prod = g.mul(&y, &s)?;
        let tot = g.sum(&prod)?;
        Ok(tot.host_data()?[0])
    };

    // The analytic side. `Parameter::as_graph_leaf` hands the graph a *snapshot* of the
    // parameter, so the leaves a layer creates inside its forward are not reachable from
    // the test. The reference forward below is assembled from the same graph ops in the
    // same order with the block's own parameters as explicit leaves; it must reproduce
    // the block's output bit-for-bit (asserted below), and its leaf gradients are then
    // the block's analytic gradients.
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[t, d], &xd), false);
    let leaf_params: Vec<&Parameter> = vec![
        block.attn_norm.weight(),
        block.attn.wq().weight(),
        block.attn.wk().weight(),
        block.attn.wv().weight(),
        block.attn.wo().weight(),
        block.mlp_norm.weight(),
        block.mlp.gate().weight(),
        block.mlp.up().weight(),
        block.down.weight(),
    ];
    let mut leaves: Vec<Var> = Vec::new();
    for p in &leaf_params {
        leaves.push(p.as_graph_leaf(&mut g).expect("leaf"));
    }
    let y_ref = block_reference_forward(&block, &mut g, &x, &leaves).expect("reference forward");

    // the reference forward is the same computation as the block's forward
    let mut g2 = Graph::new();
    let x2 = g2.leaf(tensor(&[t, d], &xd), false);
    let y_blk = block
        .forward_var(&mut ForwardCtx::new(&mut g2), &x2)
        .expect("block forward");
    assert_eq!(
        host(y_ref.tensor()),
        host(y_blk.tensor()),
        "the explicit-leaf reference forward must equal TinyDecoderBlock::forward_var"
    );

    let s = g.leaf(tensor(&[t, d], &seed), false);
    let prod = g.mul(&y_ref, &s).expect("mul");
        let tot = g.sum(&prod).expect("sum");
    g.backward(&tot).expect("backward");
    assert!(
        tot.host_data().expect("loss")[0].is_finite(),
        "the scalar loss must be finite"
    );

    let grads: Vec<Vec<f32>> = leaves
        .iter()
        .map(|v| {
            host(g.grad(v).expect("grad").expect("leaf gradient"))
        })
        .collect();
    for (i, gr) in grads.iter().enumerate() {
        assert!(
            gr.iter().all(|v| v.is_finite()),
            "every gradient of leaf {i} must be finite"
        );
    }

    // finite-difference comparison, sampling up to 6 elements of each parameter
    let h = 1e-3;
    for (li, param) in leaf_params.iter().enumerate() {
        let base = param.data().expect("data");
        let mut worst = 0f32;
        for i in 0..base.len().min(6) {
            let mut p = base.clone();
            p[i] += h;
            param.copy_from_slice(&p).expect("perturb");
            let lp = loss().expect("loss +h");
            let mut m = base.clone();
            m[i] -= h;
            param.copy_from_slice(&m).expect("perturb");
            let lm = loss().expect("loss -h");
            param.copy_from_slice(&base).expect("restore");
            let numeric = (lp - lm) / (2.0 * h);
            let analytic = grads[li][i];
            let diff = (numeric - analytic).abs();
            if diff > worst {
                worst = diff;
            }
        }
        assert!(
            worst < 5e-3,
            "leaf {li}: max |analytic - numeric| = {worst} over the first 6 elements"
        );
    }
}

/// The same computation as `TinyDecoderBlock::forward_var`, assembled from graph ops with
/// the block's parameters passed in as explicit leaves. The leaf order is
/// `attn_norm.weight, wq, wk, wv, wo, mlp_norm.weight, gate, up, down`.
fn block_reference_forward(
    block: &TinyDecoderBlock,
    g: &mut Graph,
    x: &Var,
    leaves: &[Var],
) -> Result<Var> {
    let cfg = block.attn.config();
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let t = x.shape().as_slice()[0];

    let h1 = g.rms_norm(x, &leaves[0], 1e-5)?;
    let q = g.matmul(&h1, &leaves[1])?;
    let k = g.matmul(&h1, &leaves[2])?;
    let v = g.matmul(&h1, &leaves[3])?;

    // the same [positions * heads, head_dim] cos/sin rows the Rope module builds
    let half = hd / 2;
    let rows = t * h;
    let cos_src = block.attn.rope().cos().data()?;
    let sin_src = block.attn.rope().sin().data()?;
    let mut cos = vec![0f32; rows * half];
    let mut sin = vec![0f32; rows * half];
    for r in 0..rows {
        let p = r / h;
        cos[r * half..(r + 1) * half].copy_from_slice(&cos_src[p * half..(p + 1) * half]);
        sin[r * half..(r + 1) * half].copy_from_slice(&sin_src[p * half..(p + 1) * half]);
    }
    let cos_t = Tensor::from_vec(Shape::new(vec![rows, half]), cos)?;
    let sin_t = Tensor::from_vec(Shape::new(vec![rows, half]), sin)?;

    let q3 = g.reshape(&q, Shape::new(vec![rows, hd]))?;
    let q3 = g.rope(&q3, &cos_t, &sin_t)?;
    let q4 = g.reshape(&q3, Shape::new(vec![t, h, hd]))?;
    let qh = g.permute(&q4, &[1, 0, 2])?;

    let k3 = g.reshape(&k, Shape::new(vec![rows, hd]))?;
    let k3 = g.rope(&k3, &cos_t, &sin_t)?;
    let k4 = g.reshape(&k3, Shape::new(vec![t, h, hd]))?;
    let kh = g.permute(&k4, &[1, 0, 2])?;
    let kh_t = g.permute(&kh, &[0, 2, 1])?;

    let v4 = g.reshape(&v, Shape::new(vec![t, h, hd]))?;
    let vh = g.permute(&v4, &[1, 0, 2])?;

    let scores = g.bmm(&qh, &kh_t)?;
    let scaled = g.mul_scalar(&scores, 1.0 / (hd as f32).sqrt())?;
    let mask_src = block.attn.mask().data()?;
    let seq = cfg.max_seq;
    let mut mask = vec![0f32; t * t];
    for i in 0..t {
        mask[i * t..(i + 1) * t].copy_from_slice(&mask_src[i * seq..i * seq + t]);
    }
    let mask_t = Tensor::from_vec(Shape::new(vec![t, t]), mask)?;
    let masked = g.mask(&scaled, &mask_t)?;
    let p = g.softmax(&masked)?;
    let o = g.bmm(&p, &vh)?;
    let o2 = g.permute(&o, &[1, 0, 2])?;
    let o3 = g.reshape(&o2, Shape::new(vec![t, d]))?;
    let proj = g.matmul(&o3, &leaves[4])?;
    let x_mid = g.add(x, &proj)?;

    let h2 = g.rms_norm(&x_mid, &leaves[5], 1e-5)?;
    let gate = g.matmul(&h2, &leaves[6])?;
    let gate = g.silu(&gate)?;
    let up = g.matmul(&h2, &leaves[7])?;
    let m = g.mul(&gate, &up)?;
    let down = g.matmul(&m, &leaves[8])?;
    g.add(&x_mid, &down)
}

// ---- 15. no unsupported claims: the layers add no device path ----------------------

#[test]
fn layers_are_host_only_and_keep_no_global_state() {
    // The L6 source rule in tests/nn_module.rs walks src/nn recursively, so it covers
    // src/nn/layers as well: no `crate::gpu`, no CUDA type, no `static mut`, no
    // `thread_local`, no `unsafe`, no `panic!`. This test states the behavioural half:
    // a layer forward runs on a host graph with no device available at all.
    let lin = Linear::new(LinearConfig::new(2, 2), 471).expect("linear");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[1, 2], &[1.0, 2.0]), false);
    let y = lin.forward_var(&mut ForwardCtx::new(&mut g), &x).expect("forward");
    assert!(y.tensor().is_host(), "a layer output is a host tensor");
    assert!(lin.weight().tensor().expect("tensor").is_host());
}

// ---- 16. the Forward impl of a Layer ------------------------------------------------

#[test]
fn every_layer_is_also_a_forward_with_var_input_and_output() {
    let lin = Linear::new(LinearConfig::new(3, 2), 481).expect("linear");
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3], &data(6, 491)), false);
    // `Forward` is implemented for every `Layer` with Input = Var, Output = Var
    let y = Forward::forward(&lin, &mut ForwardCtx::new(&mut g), x).expect("forward trait");
    assert_eq!(y.shape().as_slice(), &[2, 2]);
}

// ---- 17. the new autograd ops match the F05 functional layer ------------------------

#[test]
fn parity_new_autograd_ops_match_the_functional_layer() {
    // softmax over the last axis of a rank-3 tensor
    let xd = data(2 * 3 * 4, 501);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3, 4], &xd), false);
    let y = g.softmax(&x).expect("softmax");
    let want = F::softmax(&tensor(&[2, 3, 4], &xd), 2).expect("functional softmax");
    assert_close(&host(y.tensor()), &host(&want), 1e-7, "softmax parity");

    // permute
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, 3, 4], &xd), false);
    let y = g.permute(&x, &[1, 0, 2]).expect("permute");
    let want = F::permute(&tensor(&[2, 3, 4], &xd), &[1, 0, 2]).expect("functional permute");
    assert_eq!(host(y.tensor()), host(&want), "permute parity (bit-identical)");

    // add_bias
    let bd = data(4, 511);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[3, 4], &xd[..12]), false);
    let b = g.leaf(tensor(&[4], &bd), false);
    let y = g.add_bias(&x, &b).expect("add_bias");
    let want = F::add(
        &tensor(&[3, 4], &xd[..12]),
        &bcast_rows(&tensor(&[4], &bd), 3, 4),
    )
    .expect("functional add");
    assert_eq!(host(y.tensor()), host(&want), "add_bias parity (bit-identical)");

    // mask with a broadcast [T, T] mask over [H, T, T]
    let t = 3;
    let mask = F::causal_mask(t, t).expect("causal mask");
    let scores = data(2 * t * t, 521);
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[2, t, t], &scores), false);
    let y = g.mask(&x, &mask).expect("mask");
    let mut want = Vec::new();
    for h in 0..2 {
        let block = F::apply_mask(&tensor(&[t, t], &scores[h * t * t..(h + 1) * t * t]), &mask)
            .expect("functional mask");
        want.extend_from_slice(&host(&block));
    }
    assert_eq!(host(y.tensor()), want, "mask parity (bit-identical)");

    // bmm
    let a = data(2 * 3 * 4, 531);
    let b = data(2 * 4 * 2, 541);
    let mut g = Graph::new();
    let av = g.leaf(tensor(&[2, 3, 4], &a), false);
    let bv = g.leaf(tensor(&[2, 4, 2], &b), false);
    let y = g.bmm(&av, &bv).expect("bmm");
    let want = F::bmm(&tensor(&[2, 3, 4], &a), &tensor(&[2, 4, 2], &b)).expect("functional bmm");
    assert_eq!(host(y.tensor()), host(&want), "bmm parity (bit-identical)");

    // mul_scalar
    let mut g = Graph::new();
    let x = g.leaf(tensor(&[3], &[1.0, -2.0, 0.5]), false);
    let y = g.mul_scalar(&x, 0.25).expect("mul_scalar");
    assert_eq!(host(y.tensor()), vec![0.25, -0.5, 0.125]);
}

// ---- 18. the new autograd ops' gradients -------------------------------------------

#[test]
fn grad_new_autograd_ops_match_finite_differences() {
    let xd = data(3 * 4, 551);
    let seed = data(3 * 4, 561);
    let h = 1e-3;

    // a helper closure: loss = sum(f(x) * w) for a graph function f, where the weight `w`
    // has the shape f's output happens to have
    let check = |name: &str, f: &dyn Fn(&mut Graph, &Var) -> Result<Var>, tol: f32| {
        let loss = |x: &[f32]| -> f32 {
            let mut g = Graph::new();
            let v = g.leaf(tensor(&[3, 4], x), false);
            let y = f(&mut g, &v).expect("f");
            let s = g.leaf(tensor(y.shape().as_slice(), &seed[..y.numel()]), false);
            let prod = g.mul(&y, &s).expect("mul");
            let t = g.sum(&prod).expect("sum");
            t.host_data().expect("loss")[0]
        };
        let mut g = Graph::new();
        let v = g.leaf(tensor(&[3, 4], &xd), true);
        let y = f(&mut g, &v).expect("f");
        let s = g.leaf(tensor(y.shape().as_slice(), &seed[..y.numel()]), false);
        let prod = g.mul(&y, &s).expect("mul");
        let t = g.sum(&prod).expect("sum");
        g.backward(&t).expect("backward");
        let dx = host(g.grad(&v).expect("grad").expect("dx"));
        let mut num = vec![0f32; xd.len()];
        for i in 0..xd.len() {
            let mut p = xd.clone();
            p[i] += h;
            let lp = loss(&p);
            let mut m = xd.clone();
            m[i] -= h;
            let lm = loss(&m);
            num[i] = (lp - lm) / (2.0 * h);
        }
        assert_close(&dx, &num, tol, name);
    };

    check(
        "softmax",
        &|g: &mut Graph, x: &Var| g.softmax(x),
        2e-3,
    );
    check(
        "permute",
        &|g: &mut Graph, x: &Var| g.permute(x, &[1, 0]),
        2e-3,
    );
    check("mul_scalar", &|g: &mut Graph, x: &Var| g.mul_scalar(x, 0.37), 2e-3);
    check(
        "rope",
        &|g: &mut Graph, x: &Var| {
            let half = 2;
            let rows = 3;
            let mut cos = vec![0f32; rows * half];
            let mut sin = vec![0f32; rows * half];
            for r in 0..rows {
                for i in 0..half {
                    let ang = r as f32 * (0.5 + i as f32);
                    cos[r * half + i] = ang.cos();
                    sin[r * half + i] = ang.sin();
                }
            }
            let c = Tensor::from_vec(Shape::new(vec![rows, half]), cos)?;
            let s = Tensor::from_vec(Shape::new(vec![rows, half]), sin)?;
            g.rope(x, &c, &s)
        },
        2e-3,
    );
    // masked softmax: the blocked positions must receive exactly zero gradient
    check(
        "masked softmax",
        &|g: &mut Graph, x: &Var| {
            // the mask must match the trailing shape of the input, so a [3, 4] input
            // takes the [3, 4] causal mask (3 queries over 4 keys)
            let mask = F::causal_mask(3, 4)?;
            let m = g.mask(x, &mask)?;
            g.softmax(&m)
        },
        2e-3,
    );
}

// ---- 19. no silent weakening of the existing contract -------------------------------

#[test]
fn a_parameter_is_registered_once_and_only_once() {
    // every layer type declares its state in one `register`; a duplicate name is an
    // error, and `named_state` therefore has no duplicates
    let block = TinyDecoderBlock::new(4, 2, 6, 4, 571).expect("decoder block");
    let state = ffhq_diffusion_rs::nn::named_state(&block).expect("state");
    let mut names: Vec<&str> = state.iter().map(|(n, _)| n.as_str()).collect();
    let before = names.len();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), before, "state names must be unique");
    ffhq_diffusion_rs::nn::validate(&block).expect("validate");
    ffhq_diffusion_rs::nn::validate_unique_parameters(&block).expect("unique parameters");

    // a duplicate registration is a structured error, not a silent overwrite
    struct Dup {
        a: Parameter,
        mode: ModeCell,
    }
    impl Module for Dup {
        fn module_type(&self) -> &'static str {
            "Dup"
        }
        fn mode_cell(&self) -> &ModeCell {
            &self.mode
        }
        fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
            reg.parameter("w", &self.a)?;
            reg.parameter("w", &self.a)
        }
    }
    let dup = Dup {
        a: Parameter::new(tensor(&[2], &[1.0, 2.0])).expect("parameter"),
        mode: ModeCell::new(),
    };
    assert_eq!(
        ffhq_diffusion_rs::nn::named_state(&dup).expect_err("duplicate").kind(),
        "state"
    );
}
