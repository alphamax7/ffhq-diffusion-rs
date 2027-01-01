//! Zero-dependency Rust port of ffhq-ddpm-4gb.
//!
//! Modules:
//! - [`backend`]: typed backend error, immutable kernel plan, capability queries, kernel
//!   registry and the CUDA driver shim (`backend::cuda`, the only `unsafe` in the crate)
//! - [`gpu`]: re-export shim for `backend::cuda` (nvcuda.dll / libcuda.so.1, loaded at runtime)
//! - [`kernels`]: hand-written PTX kernels and their launch helpers, split by family
//! - [`diffusion`]: noise schedule and sampler maths (CPU, pure f64)
//! - [`cli`]: shared argument scanning for the binaries
//! - [`checkpoint`]: versioned checkpoint envelope, state dicts, device map, legacy adapter (F10)
//! - [`ckpt`]: checkpoint file format (`last.bin`)
//! - [`llm`]: LLM building blocks (RMSNorm, RoPE, SwiGLU, softmax, cross-entropy)
//! - [`llm_model`]: tiny decoder-only LLM (RMSNorm/RoPE/causal attention/SwiGLU)
//! - [`models`]: the F12 model migration layer — `models::mlp::TinyMlp` (family 1 of 5)
//! - [`jepa`]: experimental JEPA side loss for the LLM (predictor MLP + cosine loss)
//! - [`optim`]: optimizers, gradient clipping, LR schedules and EMA (F07)
//! - [`train`]: the reusable training engine — trainer, metrics, callbacks, profiling (F09)
//! - [`prof`]: optional per-op profiling (`FFHQ_PROFILE=1`)
//! - [`progress`]: zero-dependency tqdm-style progress bar
//! - [`reasoning`]: verified mathematics/reasoning data — schema, exact oracles, generators,
//!   leakage checks, curriculum, corpus and dataset (F13)
//! - [`reasoning_arch`]: the modular multi-domain reasoning architecture — encoder, attention,
//!   recurrent refinement, working memory, early exit, answer heads, ablation suite (F14)
//! - [`scaling`]: evaluation and scaling — staged dataset volumes, the frozen benchmark,
//!   extended reasoning metrics, model-scaling sweeps, bootstrap statistics and the
//!   resource report (F15)

pub mod autograd;
pub mod bpe;
pub mod checkpoint;
pub mod backend;
pub mod cli;
pub mod ckpt;
pub mod core;
pub mod data;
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
