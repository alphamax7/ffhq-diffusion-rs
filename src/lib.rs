//! Zero-dependency Rust port of ffhq-ddpm-4gb, plus the MicroMind neural-network framework.
//!
//! The crate is two things in one library:
//!
//! * the **framework** (layers L1–L9 of the programme, tasks F02–F15): `core`, `tensor`,
//!   `autograd`, `functional`, `nn`, `optim`, `data`, `train`, `checkpoint`, `models`,
//!   `reasoning`, `reasoning_arch`, `scaling` and the `backend`/`kernels` split;
//! * the **legacy GPU implementation** that came first: the diffusion U-Net (`unet`),
//!   the LLM (`llm`, `llm_model`), the JEPA side loss (`jepa`), the K2 experiment
//!   (`k2`), the BPE tokenizer (`bpe`) and the DDPM schedule (`diffusion`). Those keep
//!   their own CUDA/PTX paths and their own tests and are **unchanged** by the
//!   framework work.
//!
//! # Getting started
//!
//! The whole framework step — device, tensor, model, loss, backward, optimizer — is
//! this, and it runs on the CPU with no GPU and no dependencies:
//!
//! ```
//! use ffhq_diffusion_rs::autograd::Graph;
//! use ffhq_diffusion_rs::core::error::Result;
//! use ffhq_diffusion_rs::core::shape::Shape;
//! use ffhq_diffusion_rs::models::{MlpConfig, TinyMlp};
//! use ffhq_diffusion_rs::nn::module::ForwardCtx;
//! use ffhq_diffusion_rs::nn::{named_parameters, Module};
//! use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
//! use ffhq_diffusion_rs::tensor::{Device, Tensor};
//!
//! fn main() -> Result<()> {
//!     // 1. device discovery: the CPU device always exists, CUDA only with a driver
//!     let cpu = Device::cpu();
//!     assert!(cpu.is_cpu());
//!     if let Ok(cuda) = Device::cuda() {
//!         println!("cuda device: {}", cuda.gpu().map(|g| g.name.as_str()).unwrap_or("?"));
//!     }
//!
//!     // 2. tensors: shape + data, contiguous, f32
//!     let xs = vec![1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5];
//!     let x = Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?;
//!     assert_eq!(x.shape().dims(), &[4, 2]);
//!     assert_eq!(x.numel(), 8);
//!
//!     // 3. a model: config in, Module out
//!     let model = TinyMlp::new(MlpConfig::new(2, 8, 1, 7))?;
//!     let params = named_parameters(&model)?;
//!     println!("{} with {} parameter tensors", model.module_type(), params.len());
//!
//!     // 4. one training step: forward -> loss -> backward -> gradients -> AdamW
//!     let ys: Vec<f32> = xs.chunks_exact(2).map(|r| 2.0 * r[0] - 3.0 * r[1] + 1.0).collect();
//!     let mut opt = AdamW::new(AdamWConfig::new(0.05))?;
//!     let mut graph = Graph::new();
//!     let x = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?, false);
//!     let out = model.forward_var(&mut ForwardCtx::new(&mut graph), &x)?;
//!     let target = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 1]), ys)?, false);
//!     let neg = graph.mul_scalar(&target, -1.0)?;
//!     let diff = graph.add(&out, &neg)?;
//!     let sq = graph.mul(&diff, &diff)?;
//!     let loss = graph.mean(&sq)?;
//!     let value = loss.host_data()?[0];
//!     graph.backward(&loss)?;
//!     let grads = Gradients::from_graph(&graph, &params)?;
//!     let report = opt.step(&params, &grads)?;
//!     println!("loss {value:.6} -> step {} at lr {}", report.step, report.lr);
//!     Ok(())
//! }
//! ```
//!
//! # Where the rest is written down
//!
//! | document | what it answers |
//! | --- | --- |
//! | `docs/API_GUIDE.md` | the public API, layer by layer, with a walk-through |
//! | `docs/CAPABILITIES.md` | what the backend and the device kinds support, and what they do not |
//! | `docs/MIGRATION_GUIDE.md` | how a legacy call site moves onto the framework (and what did not move) |
//! | `docs/PERFORMANCE_GUIDE.md` | transfers, synchronisation, memory, profiling |
//! | `docs/REPRODUCIBILITY.md` | seeds, determinism, resume, the tested toolchain |
//! | `docs/*_CONTRACT.md` | the per-module contracts (shapes, errors, invariants, limits) |
//! | `examples/` | runnable programs: `getting_started`, `tiny_mlp`, `decoder_block`, `math_task`, `graph_reasoning`, `dataset_trainer`, `checkpoint_resume`, … |
//!
//! # Modules
//!
//! Framework layers:
//! - [`core`]: `Shape`, `Strides`, `DType`, `DeviceKind`, `Error`/`Result` — the types
//!   everything else is written in terms of
//! - [`tensor`]: [`tensor::Tensor`] (contiguous f32 buffer + metadata) and [`tensor::Device`]
//!   (`cpu()` / `cuda()`, allocation, explicit `upload` / `download` / `synchronize`)
//! - [`autograd`]: the explicit reverse-mode tape — [`autograd::Graph`], [`autograd::Var`],
//!   `backward` / `backward_with_grad`
//! - [`functional`]: validated, host-reference operations over `Tensor` (elementwise,
//!   reduce, matmul, shape, softmax, loss, norm, embed, attention, conv)
//! - [`device_ops`]: the device (CUDA) implementations of the functional ops that have
//!   a PTX kernel — `functional` dispatches to it when the operands are device tensors
//! - [`nn`]: [`nn::Module`], [`nn::Parameter`], `Buffer`, traversal (`named_parameters`,
//!   `named_state`, `set_mode`), and the layer set in [`nn::layers`]
//! - [`optim`]: `AdamW`, gradient clipping, learning-rate schedules, EMA, the `Gradients`
//!   buffer
//! - [`data`]: `Dataset`, `Sample`, `Target`, samplers, `Batch`, `DataLoader`, provenance
//!   and the FFHQ / K2 / token-file adapters
//! - [`train`]: the reusable `Trainer`, its `Task` trait, metrics, callbacks, the phase
//!   profiler and the failure classification
//! - [`checkpoint`]: the `MICROCHK` envelope, state dicts, load options, the device map,
//!   `TrainingState` and the legacy `FFHQCHK1/2` adapter
//! - [`models`]: the migrated model families — `models::mlp::TinyMlp`,
//!   `models::jepa::JepaPredictor`, `models::k2::{Cln0, Looped, Deep}`
//! - [`reasoning`]: verified mathematics/reasoning data — schema, exact oracles,
//!   generators, leakage checks, curriculum, corpus and dataset
//! - [`reasoning_arch`]: the modular multi-domain reasoning architecture — encoder,
//!   attention, recurrent refinement, working memory, early exit, answer heads, ablation
//! - [`scaling`]: staged dataset volumes, the frozen benchmark, extended metrics,
//!   model-scaling sweeps, bootstrap statistics and the resource report
//!
//! Backend and kernels:
//! - [`backend`]: typed backend error, immutable kernel plan, capability queries, kernel
//!   registry and the CUDA driver shim (`backend::cuda`, the only `unsafe` in the crate)
//! - [`gpu`]: re-export shim for `backend::cuda` (nvcuda.dll / libcuda.so.1, loaded at runtime)
//! - [`kernels`]: hand-written PTX kernels and their launch helpers, split by family
//!
//! Legacy (unchanged by the framework programme):
//! - [`diffusion`]: noise schedule and sampler maths (CPU, pure f64)
//! - [`unet`]: the UNet: weights, device-resident forward/backward, `WeightCache`, `KernelPlan`
//! - [`llm`], [`llm_model`]: LLM building blocks and the tiny decoder-only LLM
//! - [`jepa`]: experimental JEPA side loss for the LLM (predictor MLP + cosine loss)
//! - [`k2`]: the MicroMind Cycle 009/010 graph-reachability experiment (frozen)
//! - [`bpe`]: byte-level BPE, the same `BPEV1`/`BPEM1` files as `tools/bpe.py`
//! - [`ckpt`]: the legacy checkpoint file format (`last.bin`)
//! - [`data`] also holds the flat binary image reader used by the legacy trainer
//! - [`cli`]: shared argument scanning for the binaries
//! - [`prof`]: optional per-op profiling (`FFHQ_PROFILE=1`)
//! - [`progress`]: zero-dependency tqdm-style progress bar
//!
//! # Conventions in one paragraph
//!
//! Every fallible boundary returns [`core::error::Result`]. A shape, rank or index that
//! does not fit is an `Error::Shape`, never a panic and never a silent resize. Tensors
//! are contiguous, row-major, `f32` only; a non-contiguous layout is not constructible.
//! Host ↔ device movement is always explicit (`to_device` / `to_host`, `upload` /
//! `download`); no read or copy downloads behind your back. The framework's ops,
//! layers and autograd tape run on **host tensors**; the device path exists only for
//! the ops `device_ops` covers (`add`, `mul_scalar`, `silu`, `matmul`, `transpose`,
//! `reshape`, `contiguous`), and a device tensor handed to any other functional op is
//! refused with `Error::Unsupported`, not silently copied. The rest of the CUDA path
//! is the legacy `unet` / `llm` / `kernels` code. See `docs/CAPABILITIES.md`.

pub mod autograd;
pub mod bpe;
pub mod checkpoint;
pub mod backend;
pub mod cli;
pub mod ckpt;
pub mod core;
pub mod data;
pub mod device_ops;
pub mod diffusion;
pub mod functional;
pub mod gpu;
pub mod jepa;
pub mod k2;
pub mod kernels;
pub mod llm;
pub mod llm_model;
pub mod models;
pub mod nn;
pub mod optim;
pub mod prof;
pub mod progress;
pub mod r01;
pub mod r2;
pub mod reasoning;
pub mod reasoning_arch;
pub mod scaling;
pub mod tensor;
pub mod train;
pub mod unet;

/// Crate version from Cargo.toml.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Build timestamp, set by build.rs.
pub const BUILD_STAMP: &str = env!("BUILD_STAMP");

/// Print the build line: `ffhq-diffusion-rs 0.1.0 (built 2026-12-27 06:40:00 UTC)`.
pub fn print_version() {
    println!("ffhq-diffusion-rs {} (built {})", VERSION, BUILD_STAMP);
}
