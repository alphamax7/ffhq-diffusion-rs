//! F16 — the getting-started example: the framework's whole surface in one file.
//!
//! ```text
//! cargo run --example getting_started
//! ```
//!
//! It walks the eight steps of `docs/API_GUIDE.md` §3 in order:
//!
//! 1. device discovery (`Device::cpu`, and `Device::cuda` when a driver is present);
//! 2. what the backend declares (`backend::capability::declared`);
//! 3. tensor creation (`Tensor::from_vec`, `zeros_host`, `zeros`);
//! 4. an operation (`functional::{add, matmul, softmax, reshape}`);
//! 5. a model (`nn::layers::Sequential` of `Linear` + `Silu`);
//! 6. a loss (`mse` on the autograd tape);
//! 7. backward (`Graph::backward`) and the named gradients (`optim::Gradients`);
//! 8. an optimizer step (`optim::AdamW`).
//!
//! **CPU only.** Nothing here touches a GPU: the framework's ops, layers and tape run on
//! host tensors, and a CUDA device is only *looked for* (a missing driver is reported,
//! not an error). The whole program is deterministic — no clock, no environment, no
//! global state — so two runs print the same numbers.

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::backend::capability;
use ffhq_diffusion_rs::core::dtype::DType;
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::functional as F;
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode};
use ffhq_diffusion_rs::nn::{named_parameters, set_mode, Module};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::{Device, Tensor};

fn main() -> Result<()> {
    // ------------------------------------------------------------------------------
    // 1. device discovery
    // ------------------------------------------------------------------------------
    println!("== 1. device discovery ==");
    let cpu = Device::cpu();
    println!("cpu device: is_cpu={} kind={:?}", cpu.is_cpu(), cpu.kind());
    match Device::cuda() {
        Ok(cuda) => println!(
            "cuda device: {} (is_cuda={})",
            cuda.gpu().map(|g| g.name.as_str()).unwrap_or("?"),
            cuda.is_cuda()
        ),
        // no driver on this machine is a reportable condition, not a crash
        Err(e) => println!("no CUDA device here: {} (kind={})", e.message(), e.kind()),
    }

    // ------------------------------------------------------------------------------
    // 2. what the backend declares
    // ------------------------------------------------------------------------------
    println!("\n== 2. declared capabilities ==");
    let caps = capability::declared();
    println!("dtypes : {:?}", caps.dtypes().iter().map(|d| format!("{d:?}")).collect::<Vec<_>>());
    println!(
        "layouts: {:?}",
        caps.layouts().iter().map(|l| l.name()).collect::<Vec<_>>()
    );
    println!("ops    : {} families", caps.ops().len());
    let names: Vec<&str> = caps.ops().iter().map(|o| o.name()).collect();
    println!("         {}", names.join(" "));
    println!(
        "supports f32 = {}, supports GEMM = {}, supports layout nchw = {}",
        caps.supports_dtype(DType::F32),
        caps.supports(capability::Op::GEMM),
        caps.supports_layout(capability::Layout::Nchw)
    );

    // ------------------------------------------------------------------------------
    // 3. tensor creation
    // ------------------------------------------------------------------------------
    println!("\n== 3. tensors ==");
    let xs: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5];
    let x = Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?;
    println!(
        "x shape={:?} strides={:?} numel={} dtype={:?} host={} contiguous={}",
        x.shape().dims(),
        x.strides().as_slice(),
        x.numel(),
        x.dtype(),
        x.is_host(),
        x.is_contiguous()
    );
    let zeros = Tensor::zeros_host(Shape::new(vec![3, 3]))?;
    println!("zeros_host [3,3] -> {} elements, all zero = {}", zeros.numel(), zeros.host_data()?.iter().all(|v| *v == 0.0));
    // a device-bound allocation: host memory on the CPU device
    let on_cpu = Tensor::zeros(Shape::new(vec![2, 2]), &cpu)?;
    println!("zeros on the cpu device -> shape {:?}", on_cpu.shape().dims());
    // a shape that does not match its data is an error, not a resize
    let bad = Tensor::from_vec(Shape::new(vec![3, 3]), vec![1.0, 2.0]);
    println!(
        "mismatched shape -> {} ({})",
        bad.as_ref().map(|_| "ok").unwrap_or("error"),
        bad.err().map(|e| e.kind()).unwrap_or("none")
    );

    // ------------------------------------------------------------------------------
    // 4. an operation
    // ------------------------------------------------------------------------------
    println!("\n== 4. functional operations ==");
    let a = Tensor::from_vec(Shape::new(vec![2, 2]), vec![1.0, 2.0, 3.0, 4.0])?;
    let b = Tensor::from_vec(Shape::new(vec![2, 2]), vec![10.0, 20.0, 30.0, 40.0])?;
    let sum = F::add(&a, &b)?;
    let prod = F::matmul(&a, &b)?;
    let sm = F::softmax(&a, 1)?;
    let flat = F::reshape(&sum, Shape::new(vec![4]))?;
    println!("add      -> {:?}", sum.host_data()?);
    println!("matmul   -> {:?}", prod.host_data()?);
    println!("softmax  -> {:?}", sm.host_data()?.iter().map(|v| (v * 1e6).round() / 1e6).collect::<Vec<_>>());
    println!("reshape  -> shape {:?}", flat.shape().dims());
    // no implicit broadcasting: [2,2] + [2,1] is an error that says so
    let col = Tensor::from_vec(Shape::new(vec![2, 1]), vec![1.0, 2.0])?;
    match F::add(&a, &col) {
        Ok(_) => println!("add [2,2] + [2,1] -> ok (unexpected)"),
        Err(e) => println!("add [2,2] + [2,1] -> {} ({})", e.kind(), e.message()),
    }

    // ------------------------------------------------------------------------------
    // 5. a model
    // ------------------------------------------------------------------------------
    println!("\n== 5. a model ==");
    let model = Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 8), 7)?))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(8, 1), 11)?));
    let params = named_parameters(&model)?;
    println!("{} with {} parameter tensors", model.module_type(), params.len());
    for (name, p) in &params {
        println!("  {name:<12} {:?}  requires_grad={}", p.shape()?.dims(), p.requires_grad());
    }
    let total: usize = params.iter().map(|(_, p)| p.numel().unwrap_or(0)).sum();
    println!("  {total} trainable scalars");
    set_mode(&model, Mode::Train)?;
    println!("  mode = {}", model.mode().name());

    // ------------------------------------------------------------------------------
    // 6. forward and loss
    // ------------------------------------------------------------------------------
    println!("\n== 6. forward + loss ==");
    let ys: Vec<f32> = xs.chunks_exact(2).map(|r| 2.0 * r[0] - 3.0 * r[1] + 1.0).collect();
    let mut graph = Graph::new();
    let xv = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?, false);
    let out = {
        let mut ctx = ForwardCtx::new(&mut graph);
        model.forward_var(&mut ctx, &xv)?
    };
    println!("forward -> shape {:?} data {:?}", out.shape().dims(), out.host_data()?);
    let target = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 1]), ys.clone())?, false);
    let neg = graph.mul_scalar(&target, -1.0)?;
    let diff = graph.add(&out, &neg)?;
    let sq = graph.mul(&diff, &diff)?;
    let loss = graph.mean(&sq)?;
    println!("mse loss = {:.6}", loss.host_data()?[0]);

    // ------------------------------------------------------------------------------
    // 7. backward
    // ------------------------------------------------------------------------------
    println!("\n== 7. backward ==");
    graph.backward(&loss)?;
    let grads = Gradients::from_graph(&graph, &params)?;
    println!(
        "{} named gradients, {} scalars, all finite = {}",
        grads.len(),
        grads.numel(),
        grads.all_finite()
    );
    for name in grads.names() {
        let entry = grads.get_entry(name).expect("a gradient entry");
        let first = entry.data.first().copied().unwrap_or(0.0);
        println!("  {name:<12} {:?} first={first:.6}", entry.shape.dims());
    }

    // ------------------------------------------------------------------------------
    // 8. an optimizer step
    // ------------------------------------------------------------------------------
    println!("\n== 8. optimizer steps ==");
    let mut opt = AdamW::new(AdamWConfig::new(0.05))?;
    let before: Vec<f32> = params[0].1.data()?;
    let report = opt.step(&params, &grads)?;
    let after: Vec<f32> = params[0].1.data()?;
    println!(
        "step {} at lr {}: updated {} tensors, skipped frozen {}, non-finite {}, grad_norm {:.4}, applied {}",
        report.step,
        report.lr,
        report.updated,
        report.skipped_frozen,
        report.skipped_non_finite.len(),
        report.grad_norm,
        report.applied
    );
    println!("first parameter before {:.6} -> after {:.6}", before[0], after[0]);

    // the same three lines, in a loop: a fresh graph, backward, collect, step
    let mut last: f32;
    for step in 1..=40usize {
        let mut g = Graph::new();
        let xv = g.leaf(Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?, false);
        let out = {
            let mut ctx = ForwardCtx::new(&mut g);
            model.forward_var(&mut ctx, &xv)?
        };
        let t = g.leaf(Tensor::from_vec(Shape::new(vec![4, 1]), ys.clone())?, false);
        let neg = g.mul_scalar(&t, -1.0)?;
        let d = g.add(&out, &neg)?;
        let s = g.mul(&d, &d)?;
        let l = g.mean(&s)?;
        last = l.host_data()?[0];
        g.backward(&l)?;
        let grads = Gradients::from_graph(&g, &params)?;
        opt.step(&params, &grads)?;
        if step % 10 == 0 {
            println!("  step {step:>3}  loss {last:.6}");
        }
    }
    println!("\nok: getting_started ran on the CPU with no GPU");
    Ok(())
}
