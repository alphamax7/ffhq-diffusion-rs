//! F03 — autograd engine: finite differences for every op, scalar and batched shapes,
//! shared subgraphs, gradient accumulation, disconnected values, zero-size and invalid
//! shapes, graph lifetime and memory release, plus a gradient-parity proof against the
//! hand-written JEPA predictor backward.
//!
//! All checks are host (CPU) only. The CUDA parity test self-skips with an explicit
//! `SKIP ...` line: F03 has no device implementation of any differentiable op (see
//! `docs/AUTOGRAD_CONTRACT.md` §Limitations), and the scheduled agent has no GPU.

use ffhq_diffusion_rs::autograd::{Graph, Op};
use ffhq_diffusion_rs::core::{Error, Shape};
use ffhq_diffusion_rs::jepa::JepaPredictor;
use ffhq_diffusion_rs::tensor::Tensor;
use ffhq_diffusion_rs::unet::Rng;

mod common;

// ---- helpers ----------------------------------------------------------------------

fn t(shape: &[usize], data: &[f32]) -> Tensor<'static> {
    Tensor::from_slice(Shape::from_slice(shape), data).expect("tensor")
}

fn vals(v: &ffhq_diffusion_rs::autograd::Var) -> Vec<f32> {
    v.host_data().expect("host data").to_vec()
}

fn grad_of(g: &Graph, v: &ffhq_diffusion_rs::autograd::Var) -> Vec<f32> {
    g.grad(v)
        .expect("grad query")
        .expect("gradient present")
        .host_data()
        .expect("host data")
        .to_vec()
}

/// Central finite difference of a scalar f64 function at the f32 point `x`.
fn fd(f: &dyn Fn(&[f64]) -> f64, x: &[f32], eps: f64) -> Vec<f64> {
    let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
    let mut out = vec![0f64; xf.len()];
    for i in 0..xf.len() {
        let mut xp = xf.clone();
        xp[i] += eps;
        let mut xm = xf.clone();
        xm[i] -= eps;
        out[i] = (f(&xp) - f(&xm)) / (2.0 * eps);
    }
    out
}

/// Compare an analytic f32 gradient with a numeric f64 one.
fn fd_check(label: &str, analytic: &[f32], numeric: &[f64], tol: f64) {
    assert_eq!(analytic.len(), numeric.len(), "{label}: gradient length");
    let mut worst = 0f64;
    for (i, (a, n)) in analytic.iter().zip(numeric).enumerate() {
        let d = (*a as f64 - n).abs();
        worst = worst.max(d);
        assert!(
            d <= tol,
            "{label}[{i}]: analytic {a} vs numeric {n} (|diff| {d:.3e} > {tol:.1e})"
        );
    }
    println!("FD {label}: max |analytic - numeric| = {worst:.3e} (tol {tol:.1e})");
}

fn sigmoid64(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

// ---- finite differences: one test per op -------------------------------------------

#[test]
fn finite_difference_add() {
    let (a_data, b_data) = (vec![0.5f32, -1.25, 2.0, 0.75, -0.5, 1.5], vec![0.25f32, 0.5, -0.75, 1.0, 2.0, -1.0]);
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &a_data), true);
    let b = g.leaf(t(&[2, 3], &b_data), true);
    let y = g.add(&a, &b).expect("add");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");

    // d/da sum(a + b) = 1, d/db = 1
    let fa = |x: &[f64]| x.iter().zip(b_data.iter()).map(|(u, v)| u + *v as f64).sum::<f64>();
    let fb = |x: &[f64]| x.iter().zip(a_data.iter()).map(|(u, v)| u + *v as f64).sum::<f64>();
    fd_check("add/da", &grad_of(&g, &a), &fd(&fa, &a_data, 1e-4), 1e-4);
    fd_check("add/db", &grad_of(&g, &b), &fd(&fb, &b_data, 1e-4), 1e-4);
}

#[test]
fn finite_difference_mul() {
    let (a_data, b_data) = (vec![0.5f32, -1.25, 2.0, 0.75], vec![0.25f32, 0.5, -0.75, 1.0]);
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 2], &a_data), true);
    let b = g.leaf(t(&[2, 2], &b_data), true);
    let y = g.mul(&a, &b).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");

    let fa = |x: &[f64]| x.iter().zip(b_data.iter()).map(|(u, v)| u * *v as f64).sum::<f64>();
    let fb = |x: &[f64]| x.iter().zip(a_data.iter()).map(|(u, v)| u * *v as f64).sum::<f64>();
    fd_check("mul/da", &grad_of(&g, &a), &fd(&fa, &a_data, 1e-4), 1e-4);
    fd_check("mul/db", &grad_of(&g, &b), &fd(&fb, &b_data, 1e-4), 1e-4);
}

#[test]
fn finite_difference_matmul() {
    let (m, k, n) = (3usize, 4usize, 2usize);
    let mut rng = Rng::new(11);
    let a_data: Vec<f32> = (0..m * k).map(|_| rng.normal() * 0.5).collect();
    let b_data: Vec<f32> = (0..k * n).map(|_| rng.normal() * 0.5).collect();
    let mut g = Graph::new();
    let a = g.leaf(t(&[m, k], &a_data), true);
    let b = g.leaf(t(&[k, n], &b_data), true);
    let y = g.matmul(&a, &b).expect("matmul");
    assert_eq!(y.shape(), &Shape::new(vec![m, n]));
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");

    let mm = |av: &[f64], bv: &[f64]| -> f64 {
        let mut s = 0f64;
        for i in 0..m {
            for j in 0..n {
                for kk in 0..k {
                    s += av[i * k + kk] * bv[kk * n + j];
                }
            }
        }
        s
    };
    let bv: Vec<f64> = b_data.iter().map(|&v| v as f64).collect();
    let av: Vec<f64> = a_data.iter().map(|&v| v as f64).collect();
    let fa = |x: &[f64]| mm(x, &bv);
    let fb = |x: &[f64]| mm(&av, x);
    fd_check("matmul/da", &grad_of(&g, &a), &fd(&fa, &a_data, 1e-4), 1e-3);
    fd_check("matmul/db", &grad_of(&g, &b), &fd(&fb, &b_data, 1e-4), 1e-3);
}

#[test]
fn finite_difference_sum_and_mean() {
    let data = vec![0.5f32, -1.25, 2.0, 0.75, -0.5, 1.5];
    for mean in [false, true] {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 3], &data), true);
        let y = if mean { g.mean(&x) } else { g.sum(&x) }.expect("reduce");
        assert_eq!(y.shape(), &Shape::scalar());
        assert_eq!(y.numel(), 1);
        g.backward(&y).expect("backward");
        let label = if mean { "mean" } else { "sum" };
        let n = data.len() as f64;
        let f = move |v: &[f64]| {
            let s: f64 = v.iter().sum();
            if mean {
                s / n
            } else {
                s
            }
        };
        fd_check(label, &grad_of(&g, &x), &fd(&f, &data, 1e-4), 1e-4);
    }
}

#[test]
fn finite_difference_reshape() {
    let data = vec![0.5f32, -1.25, 2.0, 0.75, -0.5, 1.5];
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &data), true);
    let y = g.reshape(&x, Shape::new(vec![3, 2])).expect("reshape");
    assert_eq!(y.shape(), &Shape::new(vec![3, 2]));
    assert_eq!(vals(&y), data, "reshape must not permute the elements");
    // weight each output element differently so the seed is not the all-ones vector
    let seed = t(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    g.backward_with_grad(&y, &seed).expect("backward");
    // d/dx sum(seed * reshape(x)) = seed, flattened back in the original layout
    assert_eq!(grad_of(&g, &x), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let f = |v: &[f64]| {
        v.iter()
            .zip([1.0, 2.0, 3.0, 4.0, 5.0, 6.0].iter())
            .map(|(u, s)| u * s)
            .sum::<f64>()
    };
    fd_check("reshape", &grad_of(&g, &x), &fd(&f, &data, 1e-4), 1e-4);
}

#[test]
fn finite_difference_relu() {
    // no value is exactly zero: the subgradient at the kink is fixed at 0 by contract
    let data = vec![0.5f32, -1.25, 2.0, -0.75, 0.25, -2.0];
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &data), true);
    let y = g.relu(&x).expect("relu");
    assert_eq!(vals(&y), vec![0.5, 0.0, 2.0, 0.0, 0.25, 0.0]);
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    let f = |v: &[f64]| v.iter().map(|u| if *u > 0.0 { *u } else { 0.0 }).sum::<f64>();
    fd_check("relu", &grad_of(&g, &x), &fd(&f, &data, 1e-4), 1e-4);
    // relu'(0) is defined as 0
    assert_eq!(grad_of(&g, &x), vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn finite_difference_silu() {
    let data = vec![0.5f32, -1.25, 2.0, -0.75, 0.25, -2.0];
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &data), true);
    let y = g.silu(&x).expect("silu");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    let f = |v: &[f64]| v.iter().map(|u| u * sigmoid64(*u)).sum::<f64>();
    fd_check("silu", &grad_of(&g, &x), &fd(&f, &data, 1e-4), 1e-4);
    // silu is finite at extreme inputs (overflow-safe sigmoid)
    let mut g2 = Graph::new();
    let big = g2.leaf(t(&[2], &[-1.0e30f32, 1.0e30]), true);
    let out = g2.silu(&big).expect("silu extremes");
    let o = vals(&out);
    assert!(o[0].is_finite() && o[1].is_finite(), "silu must stay finite: {o:?}");
}

// ---- scalar and batched shapes -----------------------------------------------------

#[test]
fn scalar_and_batched_shapes() {
    // rank-0 scalar leaf
    let mut g = Graph::new();
    let s = g.leaf(t(&[], &[2.0]), true);
    assert_eq!(s.shape(), &Shape::scalar());
    assert_eq!(s.numel(), 1);
    let sq = g.mul(&s, &s).expect("mul");
    g.backward(&sq).expect("backward");
    assert_eq!(vals(&sq), vec![4.0]);
    assert_eq!(grad_of(&g, &s), vec![4.0]);

    // rank-1 vector, elementwise ops keep the shape
    let mut g = Graph::new();
    let v = g.leaf(t(&[3], &[1.0, -2.0, 3.0]), true);
    let w = g.leaf(t(&[3], &[2.0, 2.0, 2.0]), true);
    let y = g.add(&v, &w).expect("add");
    assert_eq!(y.shape(), &Shape::new(vec![3]));
    let z = g.mul(&y, &v).expect("mul");
    let m = g.mean(&z).expect("mean");
    g.backward(&m).expect("backward");
    // z = (v + w) * v = v^2 + 2v ; d/dv mean = (2v + 2)/3
    let gv = grad_of(&g, &v);
    for (i, &expect) in [4.0f32 / 3.0, -2.0 / 3.0, 8.0 / 3.0].iter().enumerate() {
        assert!((gv[i] - expect).abs() < 1e-6, "dv[{i}] = {} want {expect}", gv[i]);
    }

    // rank-3 batched elementwise and full reduction
    let data: Vec<f32> = (0..24).map(|i| (i as f32 - 11.0) / 7.0).collect();
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3, 4], &data), true);
    let b = g.leaf(t(&[2, 3, 4], &vec![1.5f32; 24]), true);
    let y = g.mul(&a, &b).expect("mul");
    assert_eq!(y.shape(), &Shape::new(vec![2, 3, 4]));
    let s = g.sum(&y).expect("sum");
    g.backward(&s).expect("backward");
    // y = a * b with b = 1.5 everywhere: da = 1.5 and db = a
    assert!(grad_of(&g, &a).iter().all(|&v| v == 1.5));
    assert_eq!(grad_of(&g, &b), data, "db must be the left operand a");

    // rank-2 batched matmul already covered; rank-2 x rank-2 with m = 1
    let mut g = Graph::new();
    let a = g.leaf(t(&[1, 3], &[1.0, 2.0, 3.0]), true);
    let b = g.leaf(t(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]), true);
    let y = g.matmul(&a, &b).expect("matmul");
    assert_eq!(vals(&y), vec![4.0, 5.0]);
}

// ---- shared subgraphs and gradient accumulation ------------------------------------

#[test]
fn shared_subgraph_accumulates_both_contributions() {
    // y = x * x  ->  dy/dx = 2x
    let mut g = Graph::new();
    let x = g.leaf(t(&[3], &[1.0, -2.0, 3.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    assert_eq!(grad_of(&g, &x), vec![2.0, -4.0, 6.0]);
    // the two parent edges of the mul node point at the same node
    let mul_node = g.node(y.node()).expect("node");
    assert_eq!(mul_node.op(), Op::Mul);
    assert_eq!(mul_node.parents(), &[x.node(), x.node()]);
}

#[test]
fn diamond_graph_accumulates_through_two_paths() {
    // t = x + c ; y = t * t ; loss = sum(y) -> dt = 2t, dx = 2t
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[0.5, 1.5]), true);
    let c = g.leaf(t(&[2], &[1.0, 1.0]), false);
    let tt = g.add(&x, &c).expect("add");
    let y = g.mul(&tt, &tt).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    // t = (1.5, 2.5) -> dx = 2t = (3.0, 5.0)
    assert_eq!(grad_of(&g, &x), vec![3.0, 5.0]);
    // the constant leaf does not require grad: no gradient is recorded for it
    assert!(g.grad(&c).expect("grad query").is_none());
}

#[test]
fn gradient_accumulation_over_three_consumers() {
    // loss = sum(a*b) + sum(a*a) + sum(a)  ->  da = b + 2a + 1
    let (a_data, b_data) = (vec![1.0f32, 2.0], vec![3.0f32, 4.0]);
    let mut g = Graph::new();
    let a = g.leaf(t(&[2], &a_data), true);
    let b = g.leaf(t(&[2], &b_data), true);
    let p = g.mul(&a, &b).expect("mul");
    let q = g.mul(&a, &a).expect("mul");
    let p1 = g.sum(&p).expect("sum");
    let p2 = g.sum(&q).expect("sum");
    let p3 = g.sum(&a).expect("sum");
    let t1 = g.add(&p1, &p2).expect("add");
    let loss = g.add(&t1, &p3).expect("add");
    g.backward(&loss).expect("backward");
    assert_eq!(grad_of(&g, &a), vec![3.0 + 2.0 + 1.0, 4.0 + 4.0 + 1.0]);
    assert_eq!(grad_of(&g, &b), vec![1.0, 2.0]);
}

#[test]
fn disconnected_tensor_keeps_no_gradient() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let y = g.leaf(t(&[2], &[3.0, 4.0]), true);
    let loss = g.sum(&x).expect("sum");
    g.backward(&loss).expect("backward");
    assert!(g.grad(&x).expect("grad query").is_some());
    assert!(g.grad(&y).expect("grad query").is_none(), "y is not an ancestor of the root");
    // a leaf with requires_grad = false never receives a gradient either
    let mut g = Graph::new();
    let a = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let c = g.leaf(t(&[2], &[5.0, 5.0]), false);
    let y = g.mul(&a, &c).expect("mul");
    let loss = g.sum(&y).expect("sum");
    g.backward(&loss).expect("backward");
    assert!(g.grad(&c).expect("grad query").is_none());
    assert_eq!(grad_of(&g, &a), vec![5.0, 5.0]);
}

// ---- zero-size shapes and invalid shapes -------------------------------------------

#[test]
fn zero_size_shapes() {
    // sum of an empty tensor is 0.0 and its gradient is an empty tensor
    let mut g = Graph::new();
    let x = g.leaf(t(&[0, 3], &[]), true);
    let s = g.sum(&x).expect("sum of empty");
    assert_eq!(vals(&s), vec![0.0]);
    g.backward(&s).expect("backward");
    let gx = g.grad(&x).expect("grad query").expect("gradient present");
    assert_eq!(gx.shape(), &Shape::new(vec![0, 3]));
    assert_eq!(gx.numel(), 0);

    // elementwise ops on empty tensors
    let mut g = Graph::new();
    let a = g.leaf(t(&[0, 3], &[]), true);
    let b = g.leaf(t(&[0, 3], &[]), true);
    let y = g.add(&a, &b).expect("add of empty");
    assert_eq!(y.numel(), 0);
    let z = g.relu(&y).expect("relu of empty");
    let w = g.silu(&z).expect("silu of empty");
    assert_eq!(w.numel(), 0);
    let r = g.reshape(&w, Shape::new(vec![3, 0])).expect("reshape of empty");
    assert_eq!(r.shape(), &Shape::new(vec![3, 0]));

    // matmul with a zero inner dimension is the zero matrix
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 0], &[]), true);
    let b = g.leaf(t(&[0, 2], &[]), true);
    let y = g.matmul(&a, &b).expect("matmul with k = 0");
    assert_eq!(y.shape(), &Shape::new(vec![2, 2]));
    assert_eq!(vals(&y), vec![0.0, 0.0, 0.0, 0.0]);
    let s = g.sum(&y).expect("sum");
    g.backward(&s).expect("backward");
    assert_eq!(grad_of(&g, &a).len(), 0);
    assert_eq!(grad_of(&g, &b).len(), 0);

    // matmul with a zero batch dimension
    let mut g = Graph::new();
    let a = g.leaf(t(&[0, 2], &[]), true);
    let b = g.leaf(t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), true);
    let y = g.matmul(&a, &b).expect("matmul with m = 0");
    assert_eq!(y.shape(), &Shape::new(vec![0, 3]));

    // the mean of an empty tensor is undefined
    let mut g = Graph::new();
    let e = g.leaf(t(&[0], &[]), true);
    let err = g.mean(&e).expect_err("mean of empty must fail");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
}

#[test]
fn invalid_shapes_are_rejected() {
    // add / mul shape mismatch (no broadcasting in F03)
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[1.0; 6]), true);
    let b = g.leaf(t(&[3], &[1.0, 1.0, 1.0]), true);
    let err = g.add(&a, &b).expect_err("add mismatch");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
    assert!(err.to_string().contains("broadcasting"), "{err}");
    let err = g.mul(&a, &b).expect_err("mul mismatch");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");

    // matmul: rank must be 2 and the inner dimensions must agree
    let mut g = Graph::new();
    let v = g.leaf(t(&[3], &[1.0, 2.0, 3.0]), true);
    let m = g.leaf(t(&[3, 2], &[1.0; 6]), true);
    let err = g.matmul(&v, &m).expect_err("rank 1 matmul");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
    let err = g.matmul(&m, &v).expect_err("rank 1 matmul rhs");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
    let k = g.leaf(t(&[3, 2], &[1.0; 6]), true);
    let err = g.matmul(&m, &k).expect_err("inner dimension mismatch");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");

    // reshape must preserve the element count
    let mut g = Graph::new();
    let a = g.leaf(t(&[2, 3], &[1.0; 6]), true);
    let err = g.reshape(&a, Shape::new(vec![4, 2])).expect_err("reshape numel");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
    // a shape whose element count overflows is rejected, not wrapped
    let err = g
        .reshape(&a, Shape::new(vec![usize::MAX, 2]))
        .expect_err("reshape overflow");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
}

// ---- backward validation -----------------------------------------------------------

#[test]
fn non_scalar_root_requires_an_explicit_reduction() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let err = g.backward(&y).expect_err("non-scalar root must be rejected");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    assert!(err.to_string().contains("scalar"), "{err}");

    // explicit seed of the right shape works and equals the sum() reduction
    let seed = t(&[2, 3], &[1.0; 6]);
    g.backward_with_grad(&y, &seed).expect("seeded backward");
    assert_eq!(grad_of(&g, &x), vec![2.0, 4.0, 6.0, 8.0, 10.0, 12.0]);

    // a fresh graph reduced with sum() first gives the same gradient
    let mut g2 = Graph::new();
    let x2 = g2.leaf(t(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), true);
    let y2 = g2.mul(&x2, &x2).expect("mul");
    let loss = g2.sum(&y2).expect("sum");
    g2.backward(&loss).expect("backward");
    assert_eq!(grad_of(&g2, &x2), grad_of(&g, &x));
}

#[test]
fn backward_validates_the_seed_shape() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let bad = t(&[4], &[1.0, 1.0, 1.0, 1.0]);
    let err = g.backward_with_grad(&y, &bad).expect_err("seed shape mismatch");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
    // the failed call must not have consumed the graph
    assert!(!g.has_backwarded());
    g.backward_with_grad(&y, &t(&[2, 2], &[1.0; 4])).expect("valid seed");
    assert_eq!(grad_of(&g, &x), vec![2.0, 4.0, 6.0, 8.0]);
}

#[test]
fn root_without_requires_grad_is_rejected() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 2.0]), false);
    let y = g.mul(&x, &x).expect("mul");
    assert!(!y.requires_grad());
    let err = g.backward(&y).expect_err("no grad");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    let err = g.backward_with_grad(&y, &t(&[2], &[1.0, 1.0])).expect_err("no grad");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
}

#[test]
fn a_var_from_another_graph_is_rejected() {
    let mut g1 = Graph::new();
    let mut g2 = Graph::new();
    let a = g1.leaf(t(&[2], &[1.0, 2.0]), true);
    let b = g2.leaf(t(&[2], &[3.0, 4.0]), true);
    let err = g1.add(&a, &b).expect_err("cross-graph add");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    assert!(err.to_string().contains("different graph"), "{err}");
    let err = g2.mul(&a, &b).expect_err("cross-graph mul");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    let err = g1.grad(&b).expect_err("cross-graph grad query");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    // and backward from a root that belongs to the other graph
    let loss = g2.sum(&b).expect("sum");
    let err = g1.backward(&loss).expect_err("cross-graph backward");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
}

// ---- graph lifetime, retention and memory release ----------------------------------

#[test]
fn a_graph_is_backwarded_once_and_then_spent() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let loss = g.sum(&y).expect("sum");
    assert!(!g.has_backwarded());
    g.backward(&loss).expect("first backward");
    assert!(g.has_backwarded());
    assert_eq!(grad_of(&g, &x), vec![2.0, 4.0]);

    // retain_graph is not supported: a second pass is an explicit error, not a silent
    // zero-gradient or a wrong number
    let err = g.backward(&loss).expect_err("second backward");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
    assert!(err.to_string().contains("retain_graph"), "{err}");
    let err = g.backward_with_grad(&y, &t(&[2], &[1.0, 1.0])).expect_err("second backward");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");

    // a spent graph cannot record new nodes either
    let err = g.add(&x, &x).expect_err("record after backward");
    assert!(matches!(err, Error::Autograd(_)), "got {err:?}");
}

#[test]
fn backward_releases_saved_context_and_intermediate_gradients() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let z = g.silu(&y).expect("silu");
    let loss = g.sum(&z).expect("sum");

    // before backward the ops hold what they need
    assert!(!g.node(y.node()).expect("node").saved().is_empty());
    assert!(!g.node(z.node()).expect("node").saved().is_empty());

    g.backward(&loss).expect("backward");

    // after backward nothing is retained
    for id in 0..g.len() {
        assert!(
            g.node(id).expect("node").saved().is_empty(),
            "node {id} still holds a saved tensor after backward"
        );
    }
    // leaf gradient survives; intermediate gradients are released
    assert!(g.grad(&x).expect("grad query").is_some());
    assert!(g.grad(&y).expect("grad query").is_none(), "non-leaf gradient is an intermediate");
    assert!(g.grad(&z).expect("grad query").is_none());
    assert!(g.grad(&loss).expect("grad query").is_none());
    // ... but the leaf gradient is still the right number
    let s = sigmoid64(1.0);
    let want0 = 2.0 * (1.0 * s * (1.0 + 1.0 * (1.0 - s)));
    let s2 = sigmoid64(4.0);
    let want1 = 4.0 * (s2 * (1.0 + 4.0 * (1.0 - s2)));
    let gx = grad_of(&g, &x);
    assert!((gx[0] - want0 as f32).abs() < 1e-5, "dx[0] = {} want {want0}", gx[0]);
    assert!((gx[1] - want1 as f32).abs() < 1e-5, "dx[1] = {} want {want1}", gx[1]);
}

#[test]
fn the_tape_is_explicit_and_records_operations_and_edges() {
    let mut g = Graph::new();
    assert!(g.is_empty());
    let a = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let b = g.leaf(t(&[2], &[3.0, 4.0]), false);
    assert_eq!(g.len(), 2);
    let c = g.add(&a, &b).expect("add");
    let d = g.mul(&c, &a).expect("mul");
    assert_eq!(g.len(), 4);

    let node_c = g.node(c.node()).expect("node");
    assert_eq!(node_c.op(), Op::Add);
    assert_eq!(node_c.parents(), &[a.node(), b.node()]);
    assert_eq!(node_c.shape(), &Shape::new(vec![2]));
    assert!(node_c.requires_grad());
    let node_d = g.node(d.node()).expect("node");
    assert_eq!(node_d.op(), Op::Mul);
    assert_eq!(node_d.parents(), &[c.node(), a.node()]);
    // the leaf has no parents
    assert!(g.node(a.node()).expect("node").parents().is_empty());
    assert_eq!(g.node(a.node()).expect("node").op(), Op::Leaf);
    // op names are stable
    assert_eq!(Op::Add.name(), "add");
    assert!(!Op::Leaf.is_differentiable());
    assert!(Op::Silu.is_differentiable());
}

#[test]
fn detach_returns_a_non_differentiable_handle() {
    let mut g = Graph::new();
    let x = g.leaf(t(&[2], &[1.0, 2.0]), true);
    let y = g.mul(&x, &x).expect("mul");
    let d = g.detach(&y).expect("detach");
    assert!(!d.requires_grad());
    assert_eq!(vals(&d), vals(&y));
    // a gradient flows into x through the recorded path only, never through `d`
    let z = g.mul(&d, &x).expect("mul");
    let loss = g.sum(&z).expect("sum");
    g.backward(&loss).expect("backward");
    // z = detach(x^2) * x: the path through `d` is cut, so dz/dx = d = x^2 = (1, 4)
    assert_eq!(grad_of(&g, &x), vec![1.0, 4.0]);
    assert!(g.grad(&d).expect("grad query").is_none());
}

#[test]
fn backward_is_deterministic() {
    let build = || -> (Vec<f32>, Vec<f32>) {
        let mut g = Graph::new();
        let x = g.leaf(t(&[2, 2], &[0.5, -1.5, 2.5, -3.5]), true);
        let w = g.leaf(t(&[2, 2], &[0.25, 0.75, -0.5, 1.25]), true);
        let y = g.matmul(&x, &w).expect("matmul");
        let h = g.silu(&y).expect("silu");
        let loss = g.mean(&h).expect("mean");
        g.backward(&loss).expect("backward");
        (grad_of(&g, &x), grad_of(&g, &w))
    };
    let (ax, aw) = build();
    for _ in 0..4 {
        let (bx, bw) = build();
        assert_eq!(ax, bx, "dx must be bit-identical across runs");
        assert_eq!(aw, bw, "dw must be bit-identical across runs");
    }
}

// ---- proof point: the JEPA predictor's hand-written backward ----------------------

/// F03's proof that the engine is numerically right on a real model: the two-layer
/// SiLU MLP of `jepa::predictor`, rebuilt on the autograd graph, must reproduce
/// `JepaPredictor::forward` and `JepaPredictor::backward` (both `dx` and every
/// parameter gradient). The predictor itself is not modified.
#[test]
fn jepa_predictor_gradient_parity_with_handwritten_backward() {
    let (rows, d, hidden) = (5usize, 6usize, 9usize);
    let p = JepaPredictor::init(d, hidden, 5);
    let mut rng = Rng::new(9);
    let x_data: Vec<f32> = (0..rows * d).map(|_| rng.normal() * 0.3).collect();
    let dy_data: Vec<f32> = (0..rows * d).map(|_| rng.normal() * 0.3).collect();

    // hand-written reference
    let (out_ref, _z) = p.forward_cached(&x_data, rows);
    let (dx_ref, dparams_ref) = p.backward(&x_data, rows, &dy_data);

    // the same computation on the autograd graph.
    // bias b1 is folded into the first matmul as an extra input column of ones, so no
    // broadcasting is needed: x' = [rows, d+1] = [x | 1], w1' = [d+1, hidden] = [w1 ; b1].
    let mut x_aug = vec![0f32; rows * (d + 1)];
    for r in 0..rows {
        x_aug[r * (d + 1)..r * (d + 1) + d].copy_from_slice(&x_data[r * d..(r + 1) * d]);
        x_aug[r * (d + 1) + d] = 1.0;
    }
    let mut w1_aug = vec![0f32; (d + 1) * hidden];
    w1_aug[..d * hidden].copy_from_slice(&p.w1);
    w1_aug[d * hidden..].copy_from_slice(&p.b1);
    // bias b2 tiled to [rows, d]: its gradient is d out, and the column sums of that
    // gradient are db2 (computed in the test, not by the engine)
    let mut b2_tiled = vec![0f32; rows * d];
    for r in 0..rows {
        b2_tiled[r * d..(r + 1) * d].copy_from_slice(&p.b2);
    }

    let mut g = Graph::new();
    let x = g.leaf(t(&[rows, d + 1], &x_aug), true);
    let w1 = g.leaf(t(&[d + 1, hidden], &w1_aug), true);
    let w2 = g.leaf(t(&[hidden, d], &p.w2), true);
    let b2 = g.leaf(t(&[rows, d], &b2_tiled), true);

    let z = g.matmul(&x, &w1).expect("matmul 1");
    let a = g.silu(&z).expect("silu");
    let h = g.matmul(&a, &w2).expect("matmul 2");
    let out = g.add(&h, &b2).expect("add bias 2");

    let out_graph = vals(&out);
    let out_diff = out_graph
        .iter()
        .zip(&out_ref)
        .map(|(u, v)| (u - v).abs())
        .fold(0f32, f32::max);
    println!("jepa forward parity: max |graph - reference| = {out_diff:.3e}");
    assert!(out_diff < 1e-5, "forward mismatch: {out_diff}");

    g.backward_with_grad(&out, &t(&[rows, d], &dy_data)).expect("backward");

    // dx = the first d columns of d(x_aug)
    let dx_aug = grad_of(&g, &x);
    let mut dx = vec![0f32; rows * d];
    for r in 0..rows {
        dx[r * d..(r + 1) * d].copy_from_slice(&dx_aug[r * (d + 1)..r * (d + 1) + d]);
    }
    let dx_diff = dx.iter().zip(&dx_ref).map(|(u, v)| (u - v).abs()).fold(0f32, f32::max);
    println!("jepa dx parity: max |graph - reference| = {dx_diff:.3e}");
    assert!(dx_diff < 1e-5, "dx mismatch: {dx_diff}");

    // parameters, in to_flat order: w1, b1, w2, b2
    let dw1_aug = grad_of(&g, &w1);
    let mut dparams = Vec::with_capacity(p.n_params());
    dparams.extend_from_slice(&dw1_aug[..d * hidden]); // dw1
    dparams.extend_from_slice(&dw1_aug[d * hidden..]); // db1
    dparams.extend_from_slice(&grad_of(&g, &w2)); // dw2
    let db2_tiled = grad_of(&g, &b2);
    for j in 0..d {
        let mut acc = 0f32;
        for r in 0..rows {
            acc += db2_tiled[r * d + j];
        }
        dparams.push(acc);
    }
    assert_eq!(dparams.len(), p.n_params());
    assert_eq!(dparams.len(), dparams_ref.len());
    let dp_diff = dparams
        .iter()
        .zip(&dparams_ref)
        .map(|(u, v)| (u - v).abs())
        .fold(0f32, f32::max);
    println!("jepa dparams parity: max |graph - reference| = {dp_diff:.3e}");
    assert!(dp_diff < 1e-5, "parameter gradient mismatch: {dp_diff}");

    // and the reference agrees with a finite difference of the reference forward
    let eps = 1e-3f32;
    let obj = |xv: &[f32]| -> f32 {
        p.forward(xv, rows).iter().zip(&dy_data).map(|(u, v)| u * v).sum()
    };
    for i in [0usize, 7, rows * d - 1] {
        let mut up = x_data.clone();
        let mut dn = x_data.clone();
        up[i] += eps;
        dn[i] -= eps;
        let num = (obj(&up) - obj(&dn)) / (2.0 * eps);
        assert!(
            (num - dx_ref[i]).abs() < 2e-3,
            "reference dx[{i}] {num} vs finite difference {}",
            dx_ref[i]
        );
    }
}

// ---- source rules for the new layer -------------------------------------------------

#[test]
fn autograd_layer_source_rules() {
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
    walk("src/autograd", &mut files);
    files.sort();
    assert!(files.len() >= 3, "expected the autograd modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = std::fs::read_to_string(p).expect("read");
        // the layer may only use core, tensor and itself
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                ["core", "tensor", "autograd"].contains(&name.as_str()),
                "{path} refers to crate::{name}; autograd (L5) may only use core, tensor and autograd"
            );
            rest = after;
        }
        for forbidden in ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
    }
}

// ---- CUDA parity --------------------------------------------------------------------

#[test]
fn cuda_parity_of_autograd_ops() {
    // F03 has no device implementation of any differentiable op — a `Var` holds a host
    // `Tensor<'static>`, so there is no device reference to compare against yet. The
    // parity check becomes meaningful with the device ops of F05/F11. It self-skips on a
    // machine without the CUDA driver (the scheduled agent has none).
    if common::gpu_or_skip("autograd CUDA parity").is_none() {
        return;
    }
    println!(
        "SKIP autograd CUDA parity: F03 differentiable ops are host-only; device kernels arrive in F05/F11"
    );
}
