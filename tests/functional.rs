//! F05 — tests for the functional operation layer (`src/functional/`).
//!
//! What is covered here (and what is not):
//!
//! * shape/error contracts of every family (rank, dim bounds, mismatch, zero-size);
//! * CPU reference values checked against a hand-written reference implementation
//!   inside this file (not against the op itself);
//! * central finite differences for the ops that publish a VJP helper
//!   (`softmax_backward`, the log-softmax VJP, `cross_entropy_grad`, `mse_loss_grad`);
//! * randomized small shapes (fixed LCG seed, deterministic);
//! * bit-identical parity with the F03 host kernels in `autograd::ops` for the ops the
//!   two layers share (`add`, `mul`, `relu`, `silu`, `matmul`, `sum_all`, `mean_all`);
//! * static source rules of the layer (allowed `crate::` refs, no FFI/env/global state,
//!   no CUDA names, no panic on a fallible path);
//! * the shape-contract table in `src/functional/shape.rs` names every public op.
//!
//! What is **not** covered here: CUDA parity. The scheduled environment has no GPU;
//! the device half of the layer (`add`, `mul_scalar`, `silu`, `matmul`, `transpose`,
//! `reshape`, `contiguous`) is checked by `tests/device_ops.rs`, which self-skips with a
//! `SKIP ...` line when there is no CUDA driver, and
//! `device_ops_run_on_device_and_host_only_ops_are_refused` below does the same. The
//! user command for a machine with the RTX 3050 is in `research/framework/PROGRESS.md`.

use ffhq_diffusion_rs::core::error::Error;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::tensor::{Device, Tensor};

// ---- helpers ------------------------------------------------------------------------

fn t(shape: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_vec(Shape::from_slice(shape), data.to_vec()).expect("test tensor")
}

fn host(x: &Tensor<'_>) -> Vec<f32> {
    x.host_data().expect("host tensor").to_vec()
}

fn assert_close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let mut worst = 0f32;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = if g == w { 0.0 } else { (g - w).abs() };
        if d > worst {
            worst = d;
        }
        assert!(
            d <= tol || (g.is_nan() && w.is_nan()),
            "{what}: index {i} got {g}, want {w} (|d| = {d} > {tol})"
        );
    }
}

fn shape_of(x: &Tensor<'_>) -> Vec<usize> {
    x.shape().as_slice().to_vec()
}

/// Deterministic LCG (no external RNG, no time seed).
struct Lcg(u64);
impl Lcg {
    fn new(seed: u64) -> Lcg {
        Lcg(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    /// A value in [-1, 1).
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

// ---- source rules -------------------------------------------------------------------

fn source_files(dir: &str) -> Vec<(String, String)> {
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
    walk(dir, &mut files);
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let text = std::fs::read_to_string(&p).expect("read source");
            (p.to_string_lossy().replace('\\', "/"), text)
        })
        .collect()
}

/// Drop `//` and `/* */` comments so the source rules are checked against code only
/// (documentation is allowed to name other layers) — the same rule as `tests/architecture.rs`.
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let next = chars.get(i + 1).copied();
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            i += 2;
            while i + 1 < chars.len() && !(chars[i] == '*' && chars[i + 1] == '/') {
                i += 1;
            }
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

#[test]
fn functional_layer_source_rules() {
    let files: Vec<(String, String)> = source_files("src/functional")
        .into_iter()
        .map(|(p, t)| (p, strip_comments(&t)))
        .collect();
    assert!(files.len() >= 10, "expected the functional modules, found {files:?}");

    for (path, text) in &files {
        // L4 may use core, tensor and itself — nothing above it
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "tensor", "functional", "device_ops"].contains(&name.as_str()),
                "{path} refers to crate::{name}; functional (L4) may only use core, tensor, \
                 functional and the device implementation layer (device_ops)"
            );
            rest = after;
        }
        for forbidden in [
            "unsafe",
            "std::env",
            "static mut",
            "thread_local",
            "panic!(",
            ".unwrap(",
            ".expect(",
        ] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in [
            "CUdeviceptr",
            "CUcontext",
            "CUmodule",
            "CUfunction",
            "CUresult",
            "crate::gpu",
        ] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }
}

#[test]
fn shape_contract_table_covers_the_public_api() {
    let table = std::fs::read_to_string("src/functional/shape.rs").expect("read shape.rs");
    let mut listed = Vec::new();
    for line in table.lines() {
        let line = line.trim_start();
        let rest = match line.strip_prefix("//! | `") {
            Some(r) => r,
            None => continue,
        };
        let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
        if !name.is_empty() {
            listed.push(name);
        }
    }
    assert!(
        listed.len() >= 45,
        "the shape-contract table should list the whole public op set, found {} rows: {listed:?}",
        listed.len()
    );

    let mut sources = String::new();
    for (_, text) in source_files("src/functional") {
        sources.push_str(&text);
        sources.push('\n');
    }
    for name in &listed {
        assert!(
            sources.contains(&format!("pub fn {name}(")),
            "the shape-contract table lists `{name}` but no `pub fn {name}` exists in src/functional/"
        );
    }
}

// ---- elementwise --------------------------------------------------------------------

#[test]
fn elementwise_binary_ops_match_hand_values() {
    let a = t(&[2, 2], &[1.0, -2.0, 3.5, 0.0]);
    let b = t(&[2, 2], &[2.0, 4.0, -1.0, 5.0]);
    assert_close(&host(&F::add(&a, &b).unwrap()), &[3.0, 2.0, 2.5, 5.0], 0.0, "add");
    assert_close(&host(&F::sub(&a, &b).unwrap()), &[-1.0, -6.0, 4.5, -5.0], 0.0, "sub");
    assert_close(&host(&F::mul(&a, &b).unwrap()), &[2.0, -8.0, -3.5, 0.0], 0.0, "mul");
    assert_close(&host(&F::div(&a, &b).unwrap()), &[0.5, -0.5, -3.5, 0.0], 0.0, "div");
    assert_close(&host(&F::maximum(&a, &b).unwrap()), &[2.0, 4.0, 3.5, 5.0], 0.0, "maximum");
    assert_close(&host(&F::minimum(&a, &b).unwrap()), &[1.0, -2.0, -1.0, 0.0], 0.0, "minimum");
    assert_eq!(shape_of(&F::add(&a, &b).unwrap()), vec![2, 2]);
    assert_eq!(F::add(&a, &b).unwrap().dtype(), ffhq_diffusion_rs::core::dtype::DType::F32);

    // NaN propagates through maximum/minimum; ties keep the first operand's value.
    let nan = t(&[2], &[f32::NAN, 1.0]);
    let one = t(&[2], &[1.0, 1.0]);
    let m = host(&F::maximum(&nan, &one).unwrap());
    assert!(m[0].is_nan());
    assert_eq!(m[1], 1.0);
    let n = host(&F::minimum(&one, &nan).unwrap());
    assert!(n[0].is_nan());

    // IEEE division by zero, not a trap.
    let z = t(&[1], &[0.0]);
    let one1 = t(&[1], &[1.0]);
    assert!(host(&F::div(&one1, &z).unwrap())[0].is_infinite());
}

#[test]
fn elementwise_shape_mismatch_is_an_error() {
    let a = t(&[2, 3], &[0.0; 6]);
    let b = t(&[3, 2], &[0.0; 6]);
    for (name, r) in [
        ("add", F::add(&a, &b)),
        ("sub", F::sub(&a, &b)),
        ("mul", F::mul(&a, &b)),
        ("div", F::div(&a, &b)),
        ("maximum", F::maximum(&a, &b)),
        ("minimum", F::minimum(&a, &b)),
    ] {
        let e = r.expect_err(name);
        assert_eq!(e.kind(), "shape", "{name}: {e}");
    }
    // A [1, 3] and a [2, 3] do NOT broadcast implicitly.
    let c = t(&[1, 3], &[0.0; 3]);
    assert_eq!(F::add(&a, &c).expect_err("no implicit broadcast").kind(), "shape");
}

#[test]
fn unary_ops_match_hand_values() {
    let x = t(&[4], &[0.0, 1.0, -1.0, 2.0]);
    assert_close(&host(&F::neg(&x).unwrap()), &[-0.0, -1.0, 1.0, -2.0], 0.0, "neg");
    assert_close(&host(&F::abs(&x).unwrap()), &[0.0, 1.0, 1.0, 2.0], 0.0, "abs");
    assert_close(&host(&F::relu(&x).unwrap()), &[0.0, 1.0, 0.0, 2.0], 0.0, "relu");
    assert_close(&host(&F::exp(&x).unwrap()), &[1.0, 1.0f32.exp(), (-1.0f32).exp(), 2.0f32.exp()], 0.0, "exp");
    assert_close(&host(&F::sqrt(&t(&[2], &[4.0, 9.0])).unwrap()), &[2.0, 3.0], 1e-7, "sqrt");
    assert_close(&host(&F::ln(&t(&[1], &[1.0])).unwrap()), &[0.0], 0.0, "ln(1)");
    let s = host(&F::sigmoid(&x).unwrap());
    assert_close(&s, &[0.5, 1.0 / (1.0 + (-1.0f32).exp()), 1.0 / (1.0 + 1.0f32.exp()), 1.0 / (1.0 + (-2.0f32).exp())], 1e-7, "sigmoid");
    assert_close(&host(&F::tanh(&t(&[1], &[0.0])).unwrap()), &[0.0], 0.0, "tanh(0)");
    // silu(x) = x * sigmoid(x)
    let sil = host(&F::silu(&x).unwrap());
    for i in 0..4 {
        assert!((sil[i] - host(&x)[i] * s[i]).abs() < 1e-7, "silu index {i}");
    }
    assert_close(&host(&F::add_scalar(&x, 2.0).unwrap()), &[2.0, 3.0, 1.0, 4.0], 0.0, "add_scalar");
    assert_close(&host(&F::mul_scalar(&x, -0.5).unwrap()), &[-0.0, -0.5, 0.5, -1.0], 0.0, "mul_scalar");

    // overflow-safe: sigmoid(±1e30) is 0/1, silu is finite
    let big = t(&[2], &[1e30, -1e30]);
    assert_close(&host(&F::sigmoid(&big).unwrap()), &[1.0, 0.0], 0.0, "sigmoid(±1e30)");
    let sb = host(&F::silu(&big).unwrap());
    assert!(sb[0].is_finite() && sb[1].is_finite(), "silu must be finite at ±1e30: {sb:?}");
}

#[test]
fn zero_size_tensors_flow_through() {
    let a = t(&[0, 3], &[]);
    let b = t(&[0, 3], &[]);
    let r = F::add(&a, &b).unwrap();
    assert_eq!(shape_of(&r), vec![0, 3]);
    assert_eq!(r.numel(), 0);
    assert_eq!(shape_of(&F::exp(&a).unwrap()), vec![0, 3]);
    assert_eq!(shape_of(&F::matmul(&t(&[0, 2], &[]), &t(&[2, 3], &[0.0; 6])).unwrap()), vec![0, 3]);
}

// ---- reductions ---------------------------------------------------------------------

#[test]
fn reductions_over_axes_and_keepdim() {
    // [2, 3]
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_close(&host(&F::sum(&x, &[1], false).unwrap()), &[6.0, 15.0], 0.0, "sum axis 1");
    assert_close(&host(&F::sum(&x, &[0], false).unwrap()), &[5.0, 7.0, 9.0], 0.0, "sum axis 0");
    assert_eq!(shape_of(&F::sum(&x, &[1], true).unwrap()), vec![2, 1]);
    assert_eq!(shape_of(&F::sum(&x, &[0], true).unwrap()), vec![1, 3]);
    assert_close(&host(&F::mean(&x, &[1], false).unwrap()), &[2.0, 5.0], 0.0, "mean axis 1");
    assert_close(&host(&F::max(&x, &[0], false).unwrap()), &[4.0, 5.0, 6.0], 0.0, "max axis 0");
    assert_close(&host(&F::min(&x, &[1], true).unwrap()), &[1.0, 4.0], 0.0, "min axis 1 keepdim");
    assert_eq!(shape_of(&F::min(&x, &[1], true).unwrap()), vec![2, 1]);

    // 3-D, two axes at once, order of the axis list does not matter
    let y = t(&[2, 2, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let s = F::sum(&y, &[0, 2], false).unwrap();
    assert_eq!(shape_of(&s), vec![2]);
    assert_close(&host(&s), &[1.0 + 2.0 + 5.0 + 6.0, 3.0 + 4.0 + 7.0 + 8.0], 0.0, "sum axes [0,2]");
    let s2 = F::sum(&y, &[2, 0], false).unwrap();
    assert_eq!(host(&s2), host(&s), "axis order must not matter");
}

#[test]
fn full_reductions_are_rank_zero() {
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let s = F::sum_all(&x).unwrap();
    assert_eq!(s.rank(), 0);
    assert_eq!(shape_of(&s), Vec::<usize>::new());
    assert_close(&host(&s), &[21.0], 0.0, "sum_all");
    assert_close(&host(&F::mean_all(&x).unwrap()), &[3.5], 0.0, "mean_all");
    // empty axes = all axes
    assert_close(&host(&F::sum(&x, &[], false).unwrap()), &[21.0], 0.0, "sum(&[])");
    assert_close(&host(&F::sum(&x, &[], true).unwrap()), &[21.0], 0.0, "sum(&[], keepdim)");
    assert_eq!(shape_of(&F::sum(&x, &[], true).unwrap()), vec![1, 1]);
    // rank-0 input reduces to itself
    let r0 = t(&[], &[7.0]);
    assert_close(&host(&F::sum_all(&r0).unwrap()), &[7.0], 0.0, "sum_all of a scalar");
    assert_close(&host(&F::max(&r0, &[], false).unwrap()), &[7.0], 0.0, "max of a scalar");
}

#[test]
fn reduce_axis_errors() {
    let x = t(&[2, 3], &[0.0; 6]);
    assert_eq!(F::sum(&x, &[2], false).expect_err("axis out of range").kind(), "shape");
    assert_eq!(F::sum(&x, &[1, 1], false).expect_err("duplicate axis").kind(), "shape");
    assert_eq!(F::mean(&x, &[5], false).expect_err("axis out of range").kind(), "shape");
    let r0 = t(&[], &[1.0]);
    assert_eq!(F::sum(&r0, &[0], false).expect_err("rank 0 has no axis 0").kind(), "shape");
}

#[test]
fn reduce_empty_semantics() {
    // sum of an empty reduction is 0.0; mean/max/min are errors, never a silent 0/inf.
    let x = t(&[2, 0], &[]);
    let s = F::sum(&x, &[1], false).unwrap();
    assert_eq!(shape_of(&s), vec![2]);
    assert_close(&host(&s), &[0.0, 0.0], 0.0, "sum over an empty axis");
    assert_eq!(F::mean(&x, &[1], false).expect_err("mean of nothing").kind(), "shape");
    assert_eq!(F::max(&x, &[1], false).expect_err("max of nothing").kind(), "shape");
    assert_eq!(F::min(&x, &[1], false).expect_err("min of nothing").kind(), "shape");
    assert_eq!(F::sum_all(&x).unwrap().rank(), 0);
    assert_close(&host(&F::sum_all(&x).unwrap()), &[0.0], 0.0, "sum_all of empty");
    assert_eq!(F::mean_all(&x).expect_err("mean_all of empty").kind(), "shape");
    // an empty output is fine: reducing a non-empty axis of a zero-row tensor
    let y = t(&[0, 3], &[]);
    assert_eq!(shape_of(&F::sum(&y, &[1], false).unwrap()), vec![0]);
}

#[test]
fn max_min_propagate_nan() {
    let x = t(&[2, 2], &[1.0, f32::NAN, 3.0, 4.0]);
    assert!(host(&F::max(&x, &[1], false).unwrap())[0].is_nan());
    assert!(host(&F::min(&x, &[1], false).unwrap())[0].is_nan());
    assert_eq!(host(&F::max(&x, &[1], false).unwrap())[1], 4.0);
}

// ---- matmul -------------------------------------------------------------------------

#[test]
fn matmul_matches_hand_values() {
    let a = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let b = t(&[3, 2], &[7.0, 8.0, 9.0, 10.0, 11.0, 12.0]);
    let c = F::matmul(&a, &b).unwrap();
    assert_eq!(shape_of(&c), vec![2, 2]);
    assert_close(&host(&c), &[58.0, 64.0, 139.0, 154.0], 0.0, "matmul 2x3 @ 3x2");
}

#[test]
fn matmul_shape_errors() {
    let a = t(&[2, 3], &[0.0; 6]);
    assert_eq!(F::matmul(&a, &t(&[2, 3], &[0.0; 6])).expect_err("inner mismatch").kind(), "shape");
    assert_eq!(F::matmul(&a, &t(&[3], &[0.0; 3])).expect_err("rank 1").kind(), "shape");
    assert_eq!(F::matmul(&t(&[2, 3, 1], &[0.0; 6]), &a).expect_err("rank 3").kind(), "shape");
}

#[test]
fn matmul_empty_dims() {
    // k == 0 is the zero matrix
    let a = t(&[2, 0], &[]);
    let b = t(&[0, 3], &[]);
    let c = F::matmul(&a, &b).unwrap();
    assert_eq!(shape_of(&c), vec![2, 3]);
    assert_close(&host(&c), &[0.0; 6], 0.0, "k = 0");
    // n == 0 and m == 0 are empty outputs
    assert_eq!(shape_of(&F::matmul(&t(&[2, 3], &[0.0; 6]), &t(&[3, 0], &[])).unwrap()), vec![2, 0]);
    assert_eq!(shape_of(&F::matmul(&t(&[0, 3], &[]), &t(&[3, 2], &[0.0; 6])).unwrap()), vec![0, 2]);
}

#[test]
fn bmm_batches_and_errors() {
    let a = t(&[2, 2, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 4.0]);
    let b = t(&[2, 2, 2], &[5.0, 6.0, 7.0, 8.0, 1.0, 0.0, 0.0, 1.0]);
    let c = F::bmm(&a, &b).unwrap();
    assert_eq!(shape_of(&c), vec![2, 2, 2]);
    assert_close(&host(&c), &[5.0, 6.0, 7.0, 8.0, 1.0, 2.0, 3.0, 4.0], 0.0, "bmm");
    assert_eq!(
        F::bmm(&a, &t(&[3, 2, 2], &[0.0; 12])).expect_err("batch mismatch").kind(),
        "shape"
    );
    assert_eq!(F::bmm(&a, &t(&[2, 2], &[0.0; 4])).expect_err("rank 2").kind(), "shape");
}

// ---- shape ops ----------------------------------------------------------------------

#[test]
fn reshape_transpose_permute_values() {
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let r = F::reshape(&x, Shape::new(vec![3, 2])).unwrap();
    assert_eq!(shape_of(&r), vec![3, 2]);
    assert_close(&host(&r), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 0.0, "reshape keeps row-major order");
    assert_eq!(shape_of(&F::reshape(&x, Shape::new(vec![6])).unwrap()), vec![6]);
    // 6 elements cannot become a rank-0 (1-element) tensor
    assert_eq!(F::reshape(&x, Shape::scalar()).expect_err("6 -> 1 element").kind(), "shape");
    assert_eq!(shape_of(&F::reshape(&t(&[1], &[5.0]), Shape::scalar()).unwrap()), Vec::<usize>::new());
    assert_eq!(
        F::reshape(&x, Shape::new(vec![4, 2])).expect_err("numel mismatch").kind(),
        "shape"
    );

    let tr = F::transpose(&x, 0, 1).unwrap();
    assert_eq!(shape_of(&tr), vec![3, 2]);
    assert_close(&host(&tr), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0], 0.0, "transpose 0<->1");
    assert_eq!(F::transpose(&x, 0, 0).expect_err("same dim").kind(), "shape");
    assert_eq!(F::transpose(&x, 0, 2).expect_err("out of range").kind(), "shape");

    // [2, 3, 4] -> permute [2, 0, 1] gives [4, 2, 3]
    let y = t(&[2, 3, 4], &(0..24).map(|i| i as f32).collect::<Vec<f32>>());
    let p = F::permute(&y, &[2, 0, 1]).unwrap();
    assert_eq!(shape_of(&p), vec![4, 2, 3]);
    // check one element: out[k][i][j] == in[i][j][k]
    let h = host(&p);
    let idx = |k: usize, i: usize, j: usize| k * 6 + i * 3 + j;
    for k in 0..4 {
        for i in 0..2 {
            for j in 0..3 {
                assert_eq!(h[idx(k, i, j)], (i * 12 + j * 4 + k) as f32, "permute at ({k},{i},{j})");
            }
        }
    }
    assert_eq!(F::permute(&y, &[0, 1]).expect_err("wrong length").kind(), "shape");
    assert_eq!(F::permute(&y, &[0, 0, 1]).expect_err("duplicate dim").kind(), "shape");
    assert_eq!(F::permute(&y, &[0, 1, 3]).expect_err("out of range").kind(), "shape");
    // permute of a 3-D tensor then the inverse permute is the identity
    let back = F::permute(&p, &[1, 2, 0]).unwrap();
    assert_eq!(host(&back), host(&y), "inverse permute");
    assert_eq!(host(&F::contiguous(&y).unwrap()), host(&y), "contiguous copy");
}

#[test]
fn broadcast_to_values_and_errors() {
    let x = t(&[3], &[1.0, 2.0, 3.0]);
    let b = F::broadcast_to(&x, Shape::new(vec![2, 3])).unwrap();
    assert_eq!(shape_of(&b), vec![2, 3]);
    assert_close(&host(&b), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0], 0.0, "row broadcast");
    let col = F::broadcast_to(&t(&[2, 1], &[10.0, 20.0]), Shape::new(vec![2, 3])).unwrap();
    assert_close(&host(&col), &[10.0, 10.0, 10.0, 20.0, 20.0, 20.0], 0.0, "column broadcast");
    let sc = F::broadcast_to(&t(&[], &[5.0]), Shape::new(vec![2, 2])).unwrap();
    assert_close(&host(&sc), &[5.0; 4], 0.0, "scalar broadcast");
    assert_eq!(
        F::broadcast_to(&t(&[2], &[0.0; 2]), Shape::new(vec![3, 3])).expect_err("2 -> 3").kind(),
        "shape"
    );
    // a size-1 dim broadcasts up: [1, 2] -> [3, 2] repeats the row
    let up = F::broadcast_to(&t(&[1, 2], &[7.0, 8.0]), Shape::new(vec![3, 2])).unwrap();
    assert_close(&host(&up), &[7.0, 8.0, 7.0, 8.0, 7.0, 8.0], 0.0, "size-1 dim broadcast");
    assert_eq!(
        F::broadcast_to(&x, Shape::new(vec![2])).expect_err("smaller rank").kind(),
        "shape"
    );
    // broadcast then a binary op: the explicit way to add a bias row
    let m = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let biased = F::add(&m, &b).unwrap();
    assert_close(&host(&biased), &[2.0, 4.0, 6.0, 5.0, 7.0, 9.0], 0.0, "broadcast add");
}

#[test]
fn squeeze_unsqueeze_cat_narrow() {
    let x = t(&[1, 2, 1], &[1.0, 2.0]);
    let s = F::squeeze(&x, 0).unwrap();
    assert_eq!(shape_of(&s), vec![2, 1]);
    assert_eq!(host(&s), vec![1.0, 2.0]);
    assert_eq!(F::squeeze(&x, 1).expect_err("dim is 2, not 1").kind(), "shape");
    assert_eq!(F::squeeze(&x, 3).expect_err("out of range").kind(), "shape");
    let u = F::unsqueeze(&t(&[2], &[1.0, 2.0]), 1).unwrap();
    assert_eq!(shape_of(&u), vec![2, 1]);
    assert_eq!(shape_of(&F::unsqueeze(&t(&[2], &[1.0, 2.0]), 0).unwrap()), vec![1, 2]);
    assert_eq!(shape_of(&F::unsqueeze(&t(&[], &[1.0]), 0).unwrap()), vec![1]);
    assert_eq!(F::unsqueeze(&t(&[2], &[1.0, 2.0]), 5).expect_err("out of range").kind(), "shape");

    let a = t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = t(&[2, 2], &[5.0, 6.0, 7.0, 8.0]);
    let c = F::cat(&[&a, &b], 0).unwrap();
    assert_eq!(shape_of(&c), vec![4, 2]);
    assert_close(&host(&c), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 0.0, "cat dim 0");
    let c1 = F::cat(&[&a, &b], 1).unwrap();
    assert_eq!(shape_of(&c1), vec![2, 4]);
    assert_close(&host(&c1), &[1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0], 0.0, "cat dim 1");
    assert_eq!(F::cat(&[], 0).expect_err("empty list").kind(), "shape");
    assert_eq!(
        F::cat(&[&a, &t(&[2, 3], &[0.0; 6])], 0).expect_err("shape mismatch").kind(),
        "shape"
    );
    assert_eq!(F::cat(&[&a, &b], 2).expect_err("dim out of range").kind(), "shape");

    let n = F::narrow(&a, 1, 1, 1).unwrap();
    assert_eq!(shape_of(&n), vec![2, 1]);
    assert_close(&host(&n), &[2.0, 4.0], 0.0, "narrow dim 1");
    let n0 = F::narrow(&a, 0, 0, 1).unwrap();
    assert_close(&host(&n0), &[1.0, 2.0], 0.0, "narrow dim 0");
    assert_eq!(F::narrow(&a, 0, 1, 2).expect_err("out of range").kind(), "shape");
    assert_eq!(F::narrow(&a, 2, 0, 1).expect_err("dim out of range").kind(), "shape");
}

// ---- softmax / losses ---------------------------------------------------------------

#[test]
fn softmax_and_log_softmax_values() {
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
    let s = F::softmax(&x, 1).unwrap();
    assert_eq!(shape_of(&s), vec![2, 3]);
    let e: Vec<f32> = [1.0f32, 2.0, 3.0].iter().map(|v| v.exp()).collect();
    let sum: f32 = e.iter().sum();
    assert_close(&host(&s)[..3], &e.iter().map(|v| v / sum).collect::<Vec<f32>>(), 1e-7, "softmax row 0");
    assert_close(&host(&s)[3..], &[1.0 / 3.0; 3], 1e-7, "softmax row 1");

    let ls = F::log_softmax(&x, 1).unwrap();
    let hs = host(&s);
    let hl = host(&ls);
    for i in 0..6 {
        assert!((hl[i] - hs[i].ln()).abs() < 1e-5, "log_softmax vs ln(softmax) at {i}");
    }
    // column-wise softmax (axis 0): each column of the 2x3 matrix normalises on its own
    let sc = F::softmax(&x, 0).unwrap();
    let hsc = host(&sc);
    for j in 0..3 {
        let a = hsc[j];
        let b = hsc[3 + j];
        assert!((a + b - 1.0).abs() < 1e-6, "softmax axis 0 column {j}");
        // a > b because row 0 is larger in every column
        assert!(a > b, "softmax axis 0 column {j} order");
    }
    assert_close(&hsc[..3], &[1.0 / (1.0 + (-1.0f32).exp()), 1.0 / (1.0 + (-2.0f32).exp()), 1.0 / (1.0 + (-3.0f32).exp())], 1e-6, "softmax axis 0 row 0");

    let lse = F::logsumexp(&x, 1, false).unwrap();
    assert_eq!(shape_of(&lse), vec![2]);
    assert_close(&host(&lse), &[3.0f32 + (1.0f32 + (-1.0f32).exp() + (-2.0f32).exp()).ln(), 3.0f32.ln()], 1e-6, "logsumexp");
    assert_eq!(shape_of(&F::logsumexp(&x, 1, true).unwrap()), vec![2, 1]);
    // 3-D axis 1
    let y = t(&[2, 2, 2], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]);
    let s3 = F::softmax(&y, 1).unwrap();
    let h3 = host(&s3);
    // for each (n, :, k) the two entries must sum to 1
    for n in 0..2 {
        for k in 0..2 {
            let a = h3[n * 4 + k];
            let b = h3[n * 4 + 2 + k];
            assert!((a + b - 1.0).abs() < 1e-6, "softmax over axis 1 at ({n}, {k})");
        }
    }
}

#[test]
fn softmax_is_stable_for_large_logits() {
    let x = t(&[2], &[1000.0, 1000.0]);
    assert_close(&host(&F::softmax(&x, 0).unwrap()), &[0.5, 0.5], 1e-7, "softmax(1000, 1000)");
    let y = t(&[2], &[-1000.0, -1000.0]);
    assert_close(&host(&F::softmax(&y, 0).unwrap()), &[0.5, 0.5], 1e-7, "softmax(-1000, -1000)");
    let big = t(&[2], &[1e30, -1e30]);
    assert_close(&host(&F::softmax(&big, 0).unwrap()), &[1.0, 0.0], 0.0, "softmax(±1e30)");
    let lse = F::logsumexp(&t(&[2], &[1e30, 1e30]), 0, false).unwrap();
    assert!(host(&lse)[0].is_finite(), "logsumexp of 1e30 must stay finite");
}

#[test]
fn softmax_axis_errors() {
    let x = t(&[2, 3], &[0.0; 6]);
    assert_eq!(F::softmax(&x, 2).expect_err("axis out of range").kind(), "shape");
    assert_eq!(F::log_softmax(&x, 2).expect_err("axis out of range").kind(), "shape");
    assert_eq!(F::logsumexp(&x, 9, false).expect_err("axis out of range").kind(), "shape");
    let r0 = t(&[], &[1.0]);
    assert_eq!(F::softmax(&r0, 0).expect_err("rank 0").kind(), "shape");
    let empty = t(&[2, 0], &[]);
    assert_eq!(F::softmax(&empty, 1).expect_err("empty axis").kind(), "shape");
}

#[test]
fn softmax_backward_matches_finite_differences() {
    // f(x) = sum_i w_i * softmax(x)_i ; check dx by central differences.
    let mut rng = Lcg::new(7);
    for shape in [vec![4usize], vec![3, 4], vec![2, 3, 2]] {
        let n: usize = shape.iter().product();
        let x = t(&shape, &rng.vec(n));
        let w = t(&shape, &rng.vec(n));
        let axis = shape.len() - 1;
        let y = F::softmax(&x, axis).unwrap();
        let g = F::softmax_backward(&w, &y, axis).unwrap();

        let eps = 1e-3f32;
        let mut numeric = vec![0f32; n];
        for i in 0..n {
            let mut plus = host(&x);
            let mut minus = host(&x);
            plus[i] += eps;
            minus[i] -= eps;
            let fp = host(&F::mul(&F::softmax(&t(&shape, &plus), axis).unwrap(), &w).unwrap())
                .iter()
                .sum::<f32>();
            let fm = host(&F::mul(&F::softmax(&t(&shape, &minus), axis).unwrap(), &w).unwrap())
                .iter()
                .sum::<f32>();
            numeric[i] = (fp - fm) / (2.0 * eps);
        }
        assert_close(&host(&g), &numeric, 2e-3, &format!("softmax VJP {shape:?}"));
    }
    assert_eq!(
        F::softmax_backward(&t(&[2], &[1.0, 2.0]), &t(&[3], &[1.0, 2.0, 3.0]), 0)
            .expect_err("shape mismatch")
            .kind(),
        "shape"
    );
}

#[test]
fn log_softmax_vjp_matches_finite_differences() {
    // For y = log_softmax(x) and loss L = sum(w * y): dL/dx_i = w_i - exp(y_i) * sum(w).
    let mut rng = Lcg::new(11);
    let shape = vec![3, 5usize];
    let n = 15;
    let x = t(&shape, &rng.vec(n));
    let w = t(&shape, &rng.vec(n));
    let y = F::log_softmax(&x, 1).unwrap();
    let p = F::exp(&y).unwrap();
    let hw = host(&w);
    let hp = host(&p);
    // the softmax is per row (axis 1, 5 classes): sum(w) is a per-row sum
    let row_sums: Vec<f32> = (0..3)
        .map(|r| hw[r * 5..r * 5 + 5].iter().sum::<f32>())
        .collect();
    let analytic: Vec<f32> = (0..n)
        .map(|i| hw[i] - hp[i] * row_sums[i / 5])
        .collect();

    let eps = 1e-3f32;
    let mut numeric = vec![0f32; n];
    for i in 0..n {
        let mut plus = host(&x);
        let mut minus = host(&x);
        plus[i] += eps;
        minus[i] -= eps;
        let fp = host(&F::mul(&F::log_softmax(&t(&shape, &plus), 1).unwrap(), &w).unwrap())
            .iter()
            .sum::<f32>();
        let fm = host(&F::mul(&F::log_softmax(&t(&shape, &minus), 1).unwrap(), &w).unwrap())
            .iter()
            .sum::<f32>();
        numeric[i] = (fp - fm) / (2.0 * eps);
    }
    assert_close(&analytic, &numeric, 2e-3, "log_softmax VJP");
}

#[test]
fn cross_entropy_matches_reference_and_its_gradient() {
    let logits = t(&[2, 3], &[1.0, 2.0, 3.0, 0.0, 0.0, 0.0]);
    let targets = [2usize, 0];
    // reference: mean of (logsumexp(row) - row[target])
    let row0 = 3.0 + (1.0f32 + (-1.0f32).exp() + (-2.0f32).exp()).ln();
    let row1 = 3.0f32.ln();
    let want = ((row0 - 3.0) + (row1 - 0.0)) / 2.0;
    let loss = F::cross_entropy(&logits, &targets).unwrap();
    assert_eq!(loss.rank(), 0);
    assert_close(&host(&loss), &[want], 1e-6, "cross_entropy");

    let g = F::cross_entropy_grad(&logits, &targets).unwrap();
    assert_eq!(shape_of(&g), vec![2, 3]);
    // softmax - onehot, divided by N
    let s = host(&F::softmax(&logits, 1).unwrap());
    for i in 0..6 {
        let want_g = if i == 2 || i == 3 { s[i] - 1.0 } else { s[i] };
        assert!((host(&g)[i] - want_g / 2.0).abs() < 1e-6, "cross_entropy_grad at {i}");
    }

    // finite differences on the loss itself
    let eps = 1e-3f32;
    for i in 0..6 {
        let mut plus = host(&logits);
        let mut minus = host(&logits);
        plus[i] += eps;
        minus[i] -= eps;
        let fp = host(&F::cross_entropy(&t(&[2, 3], &plus), &targets).unwrap())[0];
        let fm = host(&F::cross_entropy(&t(&[2, 3], &minus), &targets).unwrap())[0];
        let numeric = (fp - fm) / (2.0 * eps);
        assert!(
            (host(&g)[i] - numeric).abs() < 2e-3,
            "cross_entropy_grad[{i}] = {} vs numeric {numeric}",
            host(&g)[i]
        );
    }
}

#[test]
fn mse_loss_and_its_gradient() {
    let a = t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = t(&[2, 2], &[0.0, 0.0, 0.0, 0.0]);
    let loss = F::mse_loss(&a, &b).unwrap();
    assert_eq!(loss.rank(), 0);
    assert_close(&host(&loss), &[(1.0 + 4.0 + 9.0 + 16.0) / 4.0], 1e-6, "mse_loss");
    let g = F::mse_loss_grad(&a, &b).unwrap();
    assert_close(&host(&g), &[0.5, 1.0, 1.5, 2.0], 1e-6, "mse_loss_grad");
    let eps = 1e-3f32;
    for i in 0..4 {
        let mut plus = host(&a);
        let mut minus = host(&a);
        plus[i] += eps;
        minus[i] -= eps;
        let fp = host(&F::mse_loss(&t(&[2, 2], &plus), &b).unwrap())[0];
        let fm = host(&F::mse_loss(&t(&[2, 2], &minus), &b).unwrap())[0];
        let numeric = (fp - fm) / (2.0 * eps);
        assert!((host(&g)[i] - numeric).abs() < 2e-3, "mse_loss_grad[{i}]");
    }
}

#[test]
fn loss_errors() {
    let logits = t(&[2, 3], &[0.0; 6]);
    assert_eq!(F::cross_entropy(&logits, &[0]).expect_err("targets len").kind(), "shape");
    assert_eq!(F::cross_entropy(&logits, &[0, 3]).expect_err("target out of range").kind(), "shape");
    assert_eq!(F::cross_entropy(&t(&[3], &[0.0; 3]), &[0]).expect_err("rank 1").kind(), "shape");
    assert_eq!(F::cross_entropy(&t(&[0, 3], &[]), &[]).expect_err("empty batch").kind(), "shape");
    assert_eq!(F::cross_entropy_grad(&logits, &[0, 9]).expect_err("target range").kind(), "shape");
    assert_eq!(
        F::mse_loss(&t(&[2], &[0.0; 2]), &t(&[3], &[0.0; 3])).expect_err("shape").kind(),
        "shape"
    );
    assert_eq!(F::mse_loss(&t(&[0], &[]), &t(&[0], &[])).expect_err("empty").kind(), "shape");
}

// ---- norms --------------------------------------------------------------------------

#[test]
fn rms_norm_matches_reference() {
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 0.0, 0.0]);
    let w = t(&[3], &[1.0, 0.5, 2.0]);
    let eps = 1e-5f32;
    let y = F::rms_norm(&x, Some(&w), eps).unwrap();
    assert_eq!(shape_of(&y), vec![2, 3]);
    let hx = host(&x);
    let hy = host(&y);
    for r in 0..2 {
        let row = &hx[r * 3..r * 3 + 3];
        let ms = row.iter().map(|v| v * v).sum::<f32>() / 3.0;
        let inv = 1.0 / (ms + eps).sqrt();
        for j in 0..3 {
            let want = row[j] * inv * host(&w)[j];
            assert!((hy[r * 3 + j] - want).abs() < 1e-6, "rms_norm at ({r},{j})");
        }
    }
    // without a weight it is the plain normalisation
    let y0 = F::rms_norm(&x, None, eps).unwrap();
    assert!((host(&y0)[0] - hx[0] / (14.0f32 / 3.0 + eps).sqrt()).abs() < 1e-6, "rms_norm without weight");
}

#[test]
fn layer_norm_matches_reference() {
    let x = t(&[2, 3], &[1.0, 2.0, 3.0, -1.0, 0.0, 1.0]);
    let w = t(&[3], &[1.0, 2.0, 0.5]);
    let b = t(&[3], &[0.1, -0.2, 0.3]);
    let eps = 1e-5f32;
    let y = F::layer_norm(&x, Some(&w), Some(&b), eps).unwrap();
    let hx = host(&x);
    let hy = host(&y);
    for r in 0..2 {
        let row = &hx[r * 3..r * 3 + 3];
        let mean = row.iter().sum::<f32>() / 3.0;
        let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 3.0;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..3 {
            let want = (row[j] - mean) * inv * host(&w)[j] + host(&b)[j];
            assert!((hy[r * 3 + j] - want).abs() < 1e-6, "layer_norm at ({r},{j})");
        }
    }
    // each row is zero-mean / unit-variance after normalisation with w=1, b=0
    let z = F::layer_norm(&x, None, None, eps).unwrap();
    let hz = host(&z);
    for r in 0..2 {
        let row = &hz[r * 3..r * 3 + 3];
        let mean: f32 = row.iter().sum::<f32>() / 3.0;
        assert!(mean.abs() < 1e-6, "layer_norm row mean {mean}");
        let var: f32 = row.iter().map(|v| v * v).sum::<f32>() / 3.0;
        assert!((var - 1.0).abs() < 1e-3, "layer_norm row var {var}");
    }
}

#[test]
fn group_norm_matches_reference() {
    // [1, 4, 1, 2], 2 groups of 2 channels
    let x = t(&[1, 4, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    let w = t(&[4], &[1.0, 2.0, 0.5, 1.5]);
    let b = t(&[4], &[0.0, 0.1, -0.1, 0.2]);
    let eps = 1e-5f32;
    let y = F::group_norm(&x, 2, Some(&w), Some(&b), eps).unwrap();
    assert_eq!(shape_of(&y), vec![1, 4, 1, 2]);
    let hx = host(&x);
    let hy = host(&y);
    let hw = host(&w);
    let hb = host(&b);
    for g in 0..2 {
        let start = g * 4;
        let slice = &hx[start..start + 4];
        let mean = slice.iter().sum::<f32>() / 4.0;
        let var = slice.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / 4.0;
        let inv = 1.0 / (var + eps).sqrt();
        for ci in 0..2 {
            let ch = g * 2 + ci;
            for k in 0..2 {
                let i = ch * 2 + k;
                let want = (hx[i] - mean) * inv * hw[ch] + hb[ch];
                assert!((hy[i] - want).abs() < 1e-6, "group_norm at channel {ch} elem {k}");
            }
        }
    }
    // groups = 1 equals layer_norm over the whole [C, H, W] of each sample
    let flat = t(&[1, 8], &host(&x));
    let ln = F::layer_norm(&flat, None, None, eps).unwrap();
    let gn = F::group_norm(&x, 1, None, None, eps).unwrap();
    assert_close(&host(&gn), &host(&ln), 1e-6, "group_norm(groups=1) vs layer_norm");
}

#[test]
fn norm_errors() {
    let x = t(&[2, 3], &[0.0; 6]);
    assert_eq!(F::rms_norm(&x, Some(&t(&[2], &[1.0, 1.0])), 1e-5).expect_err("weight shape").kind(), "shape");
    assert_eq!(F::layer_norm(&x, None, Some(&t(&[4], &[0.0; 4])), 1e-5).expect_err("bias shape").kind(), "shape");
    assert_eq!(F::rms_norm(&t(&[], &[1.0]), None, 1e-5).expect_err("rank 0").kind(), "shape");
    assert_eq!(F::rms_norm(&t(&[2, 0], &[]), None, 1e-5).expect_err("empty last dim").kind(), "shape");
    let g = t(&[1, 3, 1, 1], &[0.0; 3]);
    assert_eq!(F::group_norm(&g, 2, None, None, 1e-5).expect_err("C % groups").kind(), "shape");
    assert_eq!(F::group_norm(&g, 0, None, None, 1e-5).expect_err("groups = 0").kind(), "shape");
    assert_eq!(F::group_norm(&x, 1, None, None, 1e-5).expect_err("rank 2").kind(), "shape");
}

// ---- embedding ----------------------------------------------------------------------

#[test]
fn embedding_gather_and_scatter() {
    let w = t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let idx = [2usize, 0, 2];
    let out = F::embedding(&w, &idx).unwrap();
    assert_eq!(shape_of(&out), vec![3, 2]);
    assert_close(&host(&out), &[5.0, 6.0, 1.0, 2.0, 5.0, 6.0], 0.0, "embedding gather");

    // the VJP accumulates the repeated row 2 twice
    let g = t(&[3, 2], &[1.0, 1.0, 2.0, 2.0, 3.0, 3.0]);
    let gw = F::embedding_grad(&w, &idx, &g).unwrap();
    assert_eq!(shape_of(&gw), vec![3, 2]);
    assert_close(&host(&gw), &[2.0, 2.0, 0.0, 0.0, 4.0, 4.0], 0.0, "embedding_grad scatter-add");

    // one_hot
    let oh = F::one_hot(&[1, 0], 3).unwrap();
    assert_eq!(shape_of(&oh), vec![2, 3]);
    assert_close(&host(&oh), &[0.0, 1.0, 0.0, 1.0, 0.0, 0.0], 0.0, "one_hot");
    // empty index list gives an empty [0, D] tensor
    assert_eq!(shape_of(&F::embedding(&w, &[]).unwrap()), vec![0, 2]);
    assert_eq!(shape_of(&F::one_hot(&[], 4).unwrap()), vec![0, 4]);
}

#[test]
fn embedding_errors() {
    let w = t(&[3, 2], &[0.0; 6]);
    assert_eq!(F::embedding(&w, &[3]).expect_err("index out of range").kind(), "shape");
    assert_eq!(F::embedding(&t(&[3], &[0.0; 3]), &[0]).expect_err("weight rank").kind(), "shape");
    assert_eq!(
        F::embedding_grad(&w, &[0], &t(&[1, 3], &[0.0; 3])).expect_err("grad shape").kind(),
        "shape"
    );
    assert_eq!(F::embedding_grad(&w, &[5], &t(&[1, 2], &[0.0; 2])).expect_err("index").kind(), "shape");
    assert_eq!(F::one_hot(&[3], 3).expect_err("index out of range").kind(), "shape");
    assert_eq!(F::one_hot(&[0], 0).expect_err("depth 0").kind(), "shape");
}

// ---- attention ----------------------------------------------------------------------

#[test]
fn causal_mask_shape_and_values() {
    let m = F::causal_mask(3, 3).unwrap();
    assert_eq!(shape_of(&m), vec![3, 3]);
    let h = host(&m);
    for i in 0..3 {
        for j in 0..3 {
            if j <= i {
                assert_eq!(h[i * 3 + j], 0.0, "({i},{j}) must be allowed");
            } else {
                assert!(h[i * 3 + j].is_infinite() && h[i * 3 + j] < 0.0, "({i},{j}) must be masked");
            }
        }
    }
    // incremental decoding: 1 query over a 4-key cache may see every key
    let d = F::causal_mask(1, 4).unwrap();
    assert_eq!(shape_of(&d), vec![1, 4]);
    assert_close(&host(&d), &[0.0, 0.0, 0.0, 0.0], 0.0, "decode mask");
    let d2 = F::causal_mask(2, 4).unwrap();
    let h2 = host(&d2);
    assert_close(&h2[..4], &[0.0, 0.0, 0.0, f32::NEG_INFINITY], 0.0, "decode mask row 0");
    assert_close(&h2[4..], &[0.0, 0.0, 0.0, 0.0], 0.0, "decode mask row 1");
    assert_eq!(F::causal_mask(4, 2).expect_err("tq > tk").kind(), "shape");
}

#[test]
fn attention_scores_and_sdpa_match_reference() {
    let q = t(&[2, 2], &[1.0, 0.0, 0.0, 1.0]);
    let k = t(&[2, 2], &[1.0, 0.0, 1.0, 1.0]);
    let s = F::attention_scores(&q, &k, 1.0).unwrap();
    assert_eq!(shape_of(&s), vec![2, 2]);
    assert_close(&host(&s), &[1.0, 1.0, 0.0, 1.0], 0.0, "attention_scores");
    let s2 = F::attention_scores(&q, &k, 0.5).unwrap();
    assert_close(&host(&s2), &[0.5, 0.5, 0.0, 0.5], 0.0, "attention_scores scaled");

    let v = t(&[2, 2], &[1.0, 10.0, 2.0, 20.0]);
    let o = F::scaled_dot_product_attention(&q, &k, &v, None, Some(1.0)).unwrap();
    assert_eq!(shape_of(&o), vec![2, 2]);
    // reference: softmax over keys, then p @ v
    let p = host(&F::softmax(&s, 1).unwrap());
    let hv = host(&v);
    let want = [
        p[0] * hv[0] + p[1] * hv[2],
        p[0] * hv[1] + p[1] * hv[3],
        p[2] * hv[0] + p[3] * hv[2],
        p[2] * hv[1] + p[3] * hv[3],
    ];
    assert_close(&host(&o), &want, 1e-6, "sdpa");

    // default scale is 1/sqrt(D)
    let o_def = F::scaled_dot_product_attention(&q, &k, &v, None, None).unwrap();
    let s_def = host(&F::attention_scores(&q, &k, 1.0 / 2f32.sqrt()).unwrap());
    let p_def = host(&F::softmax(&t(&[2, 2], &s_def), 1).unwrap());
    let want_def = [
        p_def[0] * hv[0] + p_def[1] * hv[2],
        p_def[0] * hv[1] + p_def[1] * hv[3],
        p_def[2] * hv[0] + p_def[3] * hv[2],
        p_def[2] * hv[1] + p_def[3] * hv[3],
    ];
    assert_close(&host(&o_def), &want_def, 1e-6, "sdpa default scale");

    // a causal mask makes the first query attend only to key 0
    let mask = F::causal_mask(2, 2).unwrap();
    let oc = F::scaled_dot_product_attention(&q, &k, &v, Some(&mask), Some(1.0)).unwrap();
    let hc = host(&oc);
    assert_close(&hc[..2], &[hv[0], hv[1]], 1e-6, "causal row 0 = v[0]");

    // apply_mask is scores + mask
    let masked = F::apply_mask(&s, &mask).unwrap();
    assert_close(&host(&masked), &[1.0, f32::NEG_INFINITY, 0.0, 1.0], 0.0, "apply_mask");
}

#[test]
fn attention_errors() {
    let q = t(&[2, 2], &[0.0; 4]);
    let k3 = t(&[3, 2], &[0.0; 6]);
    let v3 = t(&[3, 2], &[0.0; 6]);
    assert_eq!(F::attention_scores(&q, &t(&[2, 3], &[0.0; 6]), 1.0).expect_err("head dim").kind(), "shape");
    assert_eq!(F::attention_scores(&q, &t(&[2], &[0.0; 2]), 1.0).expect_err("rank 1").kind(), "shape");
    assert_eq!(
        F::scaled_dot_product_attention(&q, &k3, &t(&[2, 2], &[0.0; 4]), None, None)
            .expect_err("v rows")
            .kind(),
        "shape"
    );
    assert_eq!(
        F::scaled_dot_product_attention(&q, &k3, &v3, Some(&t(&[2, 2], &[0.0; 4])), None)
            .expect_err("mask shape")
            .kind(),
        "shape"
    );
    let empty = t(&[0, 2], &[]);
    assert_eq!(
        F::scaled_dot_product_attention(&q, &empty, &empty, None, None)
            .expect_err("empty keys")
            .kind(),
        "shape"
    );
}

// ---- convolution and layout ---------------------------------------------------------

/// A naive reference convolution written independently of `functional::conv2d` (it walks
/// the output and looks up the input with a bounds test), used as the CPU reference.
fn conv2d_reference(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    kh: usize,
    kw: usize,
    stride: (usize, usize),
    pad: (usize, usize),
) -> (Vec<f32>, usize, usize) {
    let hout = (h + 2 * pad.0 - kh) / stride.0 + 1;
    let wout = (wd + 2 * pad.1 - kw) / stride.1 + 1;
    let mut out = vec![0f32; n * cout * hout * wout];
    for ni in 0..n {
        for co in 0..cout {
            for oh in 0..hout {
                for ow in 0..wout {
                    let mut acc = bias.map(|b| b[co]).unwrap_or(0.0);
                    for ci in 0..cin {
                        for kh_i in 0..kh {
                            for kw_i in 0..kw {
                                let ih = oh as isize * stride.0 as isize + kh_i as isize - pad.0 as isize;
                                let iw = ow as isize * stride.1 as isize + kw_i as isize - pad.1 as isize;
                                if ih < 0 || ih >= h as isize || iw < 0 || iw >= wd as isize {
                                    continue;
                                }
                                let xv = x[((ni * cin + ci) * h + ih as usize) * wd + iw as usize];
                                let wv = w[((co * cin + ci) * kh + kh_i) * kw + kw_i];
                                acc += xv * wv;
                            }
                        }
                    }
                    out[((ni * cout + co) * hout + oh) * wout + ow] = acc;
                }
            }
        }
    }
    (out, hout, wout)
}

#[test]
fn conv2d_matches_reference() {
    let mut rng = Lcg::new(2024);
    // [1, 2, 4, 4] input, [3, 2, 3, 3] kernel, bias, stride 1, pad 1
    let x = t(&[1, 2, 4, 4], &rng.vec(32));
    let w = t(&[3, 2, 3, 3], &rng.vec(54));
    let b = t(&[3], &[0.1, -0.2, 0.3]);
    let y = F::conv2d(&x, &w, Some(&b), (1, 1), (1, 1)).unwrap();
    assert_eq!(shape_of(&y), vec![1, 3, 4, 4]);
    let (want, hout, wout) = conv2d_reference(
        &host(&x),
        &host(&w),
        Some(&host(&b)),
        1,
        2,
        4,
        4,
        3,
        3,
        3,
        (1, 1),
        (1, 1),
    );
    assert_eq!((hout, wout), (4, 4));
    assert_close(&host(&y), &want, 1e-5, "conv2d stride 1 pad 1");

    // stride 2, no padding, no bias: [1, 1, 5, 5] with a 3x3 kernel -> [1, 1, 2, 2]
    let x2 = t(&[1, 1, 5, 5], &(0..25).map(|i| i as f32).collect::<Vec<f32>>());
    let w2 = t(&[1, 1, 3, 3], &[1.0; 9]);
    let y2 = F::conv2d(&x2, &w2, None, (2, 2), (0, 0)).unwrap();
    assert_eq!(shape_of(&y2), vec![1, 1, 2, 2]);
    let (want2, _, _) = conv2d_reference(&host(&x2), &host(&w2), None, 1, 1, 5, 5, 1, 3, 3, (2, 2), (0, 0));
    assert_close(&host(&y2), &want2, 1e-5, "conv2d stride 2");

    // a delta kernel copies the input (padding 0, 1x1 kernel)
    let ident = t(&[1, 1, 1, 1], &[1.0]);
    let y3 = F::conv2d(&x2, &ident, None, (1, 1), (0, 0)).unwrap();
    assert_eq!(host(&y3), host(&x2), "1x1 identity kernel");

    // batch of 2 with different content: the reference must match too
    let x4 = t(&[2, 1, 3, 3], &rng.vec(18));
    let w4 = t(&[1, 1, 2, 2], &rng.vec(4));
    let y4 = F::conv2d(&x4, &w4, None, (1, 1), (0, 0)).unwrap();
    assert_eq!(shape_of(&y4), vec![2, 1, 2, 2]);
    let (want4, _, _) = conv2d_reference(&host(&x4), &host(&w4), None, 2, 1, 3, 3, 1, 2, 2, (1, 1), (0, 0));
    assert_close(&host(&y4), &want4, 1e-5, "conv2d batch 2");
}

#[test]
fn conv2d_errors() {
    let x = t(&[1, 2, 4, 4], &[0.0; 32]);
    let w = t(&[3, 2, 3, 3], &[0.0; 54]);
    assert_eq!(F::conv2d(&x, &t(&[3, 3, 3, 3], &[0.0; 81]), None, (1, 1), (0, 0)).expect_err("cin").kind(), "shape");
    assert_eq!(F::conv2d(&x, &w, None, (0, 1), (0, 0)).expect_err("stride 0").kind(), "shape");
    assert_eq!(F::conv2d(&x, &t(&[1, 2, 9, 9], &[0.0; 162]), None, (1, 1), (0, 0)).expect_err("kernel too large").kind(), "shape");
    assert_eq!(F::conv2d(&x, &w, Some(&t(&[2], &[0.0; 2])), (1, 1), (0, 0)).expect_err("bias").kind(), "shape");
    assert_eq!(F::conv2d(&t(&[2, 3], &[0.0; 6]), &w, None, (1, 1), (0, 0)).expect_err("rank").kind(), "shape");
}

#[test]
fn upsample_and_layout_roundtrip() {
    let x = t(&[1, 1, 2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let u = F::upsample_nearest2x(&x).unwrap();
    assert_eq!(shape_of(&u), vec![1, 1, 4, 4]);
    assert_close(
        &host(&u),
        &[1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0],
        0.0,
        "upsample_nearest2x",
    );
    assert_eq!(F::upsample_nearest2x(&t(&[2, 2], &[0.0; 4])).expect_err("rank").kind(), "shape");

    let y = t(&[2, 3, 2, 2], &(0..24).map(|i| i as f32).collect::<Vec<f32>>());
    let nhwc = F::nchw_to_nhwc(&y).unwrap();
    assert_eq!(shape_of(&nhwc), vec![2, 2, 2, 3]);
    // out[n][h][w][c] == in[n][c][h][w]
    let hy = host(&y);
    let hn = host(&nhwc);
    for n in 0..2 {
        for h in 0..2 {
            for w in 0..2 {
                for c in 0..3 {
                    let src = ((n * 3 + c) * 2 + h) * 2 + w;
                    let dst = ((n * 2 + h) * 2 + w) * 3 + c;
                    assert_eq!(hn[dst], hy[src], "nchw_to_nhwc at ({n},{c},{h},{w})");
                }
            }
        }
    }
    let back = F::nhwc_to_nchw(&nhwc).unwrap();
    assert_eq!(shape_of(&back), vec![2, 3, 2, 2]);
    assert_eq!(host(&back), hy, "layout round trip");
    assert_eq!(F::nchw_to_nhwc(&t(&[2, 2], &[0.0; 4])).expect_err("rank").kind(), "shape");
    assert_eq!(F::nhwc_to_nchw(&t(&[2, 2], &[0.0; 4])).expect_err("rank").kind(), "shape");
}

// ---- parity with the F03 host kernels -----------------------------------------------

#[test]
fn functional_matches_the_f03_autograd_kernels_bit_for_bit() {
    use ffhq_diffusion_rs::autograd::ops as A;
    let mut rng = Lcg::new(99);
    for n in [1usize, 5, 17, 64] {
        let a = rng.vec(n);
        let b = rng.vec(n);
        let ta = t(&[n], &a);
        let tb = t(&[n], &b);
        assert_eq!(host(&F::add(&ta, &tb).unwrap()), A::add(&a, &b), "add parity (n={n})");
        assert_eq!(host(&F::mul(&ta, &tb).unwrap()), A::mul(&a, &b), "mul parity (n={n})");
        assert_eq!(host(&F::relu(&ta).unwrap()), A::relu(&a), "relu parity (n={n})");
        assert_eq!(host(&F::silu(&ta).unwrap()), A::silu(&a), "silu parity (n={n})");
        assert_eq!(host(&F::sum_all(&ta).unwrap())[0], A::sum_all(&a), "sum_all parity (n={n})");
        assert_eq!(host(&F::mean_all(&ta).unwrap())[0], A::mean_all(&a), "mean_all parity (n={n})");
    }
    for (m, k, n) in [(2usize, 3usize, 4usize), (5, 1, 7), (4, 4, 4), (1, 8, 2)] {
        let a = rng.vec(m * k);
        let b = rng.vec(k * n);
        let ta = t(&[m, k], &a);
        let tb = t(&[k, n], &b);
        assert_eq!(
            host(&F::matmul(&ta, &tb).unwrap()),
            A::matmul(&a, &b, m, k, n),
            "matmul parity ({m}x{k}x{n})"
        );
    }
}

// ---- randomized small shapes --------------------------------------------------------

#[test]
fn randomized_small_shapes_preserve_contracts() {
    let mut rng = Lcg::new(12345);
    let shapes: Vec<Vec<usize>> = vec![
        vec![1],
        vec![7],
        vec![1, 1],
        vec![3, 5],
        vec![5, 3],
        vec![2, 3, 4],
        vec![1, 4, 1, 3],
        vec![2, 2, 2, 2],
    ];
    for shape in &shapes {
        let n: usize = shape.iter().product();
        let data = rng.vec(n);
        let x = t(shape, &data);

        // elementwise: shape preserved, values in range
        let y = F::exp(&F::mul_scalar(&x, 0.5).unwrap()).unwrap();
        assert_eq!(shape_of(&y), *shape);
        assert_eq!(y.numel(), n);

        // reductions: keepdim keeps the rank, no keepdim drops the reduced dim
        for axis in 0..shape.len() {
            let s_keep = F::sum(&x, &[axis], true).unwrap();
            assert_eq!(s_keep.rank(), shape.len(), "keepdim rank for {shape:?} axis {axis}");
            let mut want = shape.clone();
            want[axis] = 1;
            assert_eq!(shape_of(&s_keep), want);
            let s_drop = F::sum(&x, &[axis], false).unwrap();
            let mut want_drop = shape.clone();
            want_drop.remove(axis);
            assert_eq!(shape_of(&s_drop), want_drop);
            // sum then mean consistency
            let m = F::mean(&x, &[axis], false).unwrap();
            for (sv, mv) in host(&s_drop).iter().zip(host(&m)) {
                assert!((sv / shape[axis] as f32 - mv).abs() < 1e-4, "mean == sum/n");
            }
            // softmax over the axis sums to 1 per slice
            let sm = F::softmax(&x, axis).unwrap();
            assert_eq!(shape_of(&sm), *shape);
            let hs = host(&sm);
            let inner: usize = shape[axis + 1..].iter().product();
            let outer: usize = shape[..axis].iter().product();
            for o in 0..outer {
                for i in 0..inner {
                    let mut acc = 0f32;
                    for k in 0..shape[axis] {
                        acc += hs[(o * shape[axis] + k) * inner + i];
                    }
                    assert!((acc - 1.0).abs() < 1e-5, "softmax slice sum {acc} for {shape:?} axis {axis}");
                }
            }
        }

        // transpose of a 2-D tensor is an involution
        if shape.len() == 2 {
            let tr = F::transpose(&x, 0, 1).unwrap();
            assert_eq!(shape_of(&tr), vec![shape[1], shape[0]]);
            let back = F::transpose(&tr, 0, 1).unwrap();
            assert_eq!(host(&back), data, "transpose involution for {shape:?}");
            // and matmul with the transpose gives a symmetric square matrix
            let g = F::matmul(&x, &tr).unwrap();
            assert_eq!(shape_of(&g), vec![shape[0], shape[0]]);
            let hg = host(&g);
            for i in 0..shape[0] {
                for j in 0..shape[0] {
                    assert!((hg[i * shape[0] + j] - hg[j * shape[0] + i]).abs() < 1e-4, "x @ xᵀ symmetric");
                }
            }
        }

        // broadcast to a bigger shape and back via sum reproduces the original counts
        let big = F::broadcast_to(&x, {
            let mut v = vec![2usize];
            v.extend_from_slice(shape);
            Shape::new(v)
        })
        .unwrap();
        assert_eq!(big.numel(), 2 * n);
        let summed = F::sum(&big, &[0], false).unwrap();
        assert_eq!(shape_of(&summed), *shape);
        assert_close(&host(&summed), &data.iter().map(|v| 2.0 * v).collect::<Vec<f32>>(), 1e-5, "broadcast then sum");

        // a 1-D slice of the data as a rank-1 tensor: norms keep the shape
        let r = F::rms_norm(&x, None, 1e-5).unwrap();
        assert_eq!(shape_of(&r), *shape);
        let ln = F::layer_norm(&x, None, None, 1e-5).unwrap();
        assert_eq!(shape_of(&ln), *shape);
        assert!(host(&r).iter().all(|v| v.is_finite()), "rms_norm finite");
        assert!(host(&ln).iter().all(|v| v.is_finite()), "layer_norm finite");
    }
}

// ---- device policy ------------------------------------------------------------------

#[test]
fn device_ops_run_on_device_and_host_only_ops_are_refused() {
    let dev = match Device::cuda() {
        Ok(d) => d,
        Err(e) => {
            println!("SKIP device_ops_run_on_device_and_host_only_ops_are_refused: no CUDA driver here ({e})");
            return;
        }
    };
    let shape = Shape::from_slice(&[2, 2]);
    let x = Tensor::zeros(shape.clone(), &dev).expect("device zeros");
    let y = Tensor::zeros(shape.clone(), &dev).expect("device zeros");

    // ops with a device kernel return a device tensor (never a host download)
    for (name, r) in [
        ("add", F::add(&x, &y)),
        ("mul_scalar", F::mul_scalar(&x, 2.0)),
        ("silu", F::silu(&x)),
        ("matmul", F::matmul(&x, &y)),
        ("transpose", F::transpose(&x, 0, 1)),
        ("reshape", F::reshape(&x, Shape::from_slice(&[4]))),
        ("contiguous", F::contiguous(&x)),
    ] {
        let t = r.unwrap_or_else(|e| panic!("{name} must run on the device, got {e}"));
        assert!(t.is_cuda(), "{name} must return a device tensor");
    }

    // ops without a device kernel are still refused, never downloaded
    for (name, r) in [
        ("exp", F::exp(&x)),
        ("sum", F::sum(&x, &[1], false)),
        ("softmax", F::softmax(&x, 1)),
        ("rms_norm", F::rms_norm(&x, None, 1e-5)),
    ] {
        let e = r.expect_err(name);
        assert_eq!(e.kind(), "unsupported", "{name}: {e}");
    }

    // mixed host / device operands are refused, not copied
    let h = Tensor::zeros_host(shape.clone()).expect("host zeros");
    let e = F::add(&x, &h).expect_err("mixed add");
    assert_eq!(e.kind(), "device", "mixed add: {e}");

    // a device tensor still works with the explicit download
    let host = x.to_host().expect("explicit to_host");
    assert_eq!(host.shape().as_slice(), &[2, 2]);
}
