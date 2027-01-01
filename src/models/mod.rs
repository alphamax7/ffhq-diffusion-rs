//! L9 — migrated model families (F12).
//!
//! F12 moves the existing model families onto the reusable framework APIs (F02–F10)
//! **one family at a time**, each with parity evidence against the legacy
//! implementation. The layer is deliberately empty except for what has actually been
//! migrated: a model that has not been migrated stays where it is and keeps working.
//!
//! | family | legacy code (unchanged) | framework model | status |
//! | --- | --- | --- | --- |
//! | 1. tiny MLP example | `jepa::predictor::JepaPredictor` (reference oracle only) | `models::mlp::TinyMlp` | migrated, parity in `tests/models_mlp.rs` |
//! | 2. LLM decoder components and model | `src/llm.rs`, `src/llm_model.rs` | — | not started |
//! | 3. JEPA predictor/loss | `src/jepa/*` | `models::jepa::JepaPredictor` (+ `functional::cosine_loss`) | migrated, parity in `tests/models_jepa.rs` |
//! | 4. U-Net / diffusion | `src/unet.rs` | — | not started |
//! | 5. K2 models (CLN-0, looped, deep) | `src/k2/model.rs` | `models::k2::{Cln0, Looped, Deep}` (+ `functional::bce_with_logits`) | migrated, parity in `tests/models_k2.rs` |
//!
//! ## What this layer is
//!
//! * models built from the F06 layers (`nn::layers`) and the F04 `Module` trait, so
//!   `nn::named_parameters`, `optim::AdamW`, `train::Trainer` and
//!   `checkpoint::Checkpoint` work on them without a per-model adapter;
//! * host (CPU) models: every framework `Parameter` is a host tensor (F04) and every
//!   layer is host-only (F06). No model here has a device path.
//!
//! ## What this layer is not
//!
//! * **not a rewrite of the legacy models.** `unet`, `llm`, `llm_model`, `jepa` and `k2`
//!   are untouched by this module; they stay the reference the parity tests compare
//!   against, and the binaries keep using them.
//! * **no training loop, no optimizer, no checkpoint format** — those are `train`,
//!   `optim` and `checkpoint`, and the dependency rule below forbids this layer from
//!   importing `optim`, `train` or `checkpoint`.
//! * **no cross-model import.** `models::llm` must never import `models::jepa`: the
//!   wiring between two models belongs to the application layer (`src/bin/*`), as it
//!   does today in `src/bin/llmtrain.rs`.
//!
//! ## Dependency rule
//!
//! `models` imports `crate::{core, tensor, autograd, functional, nn}` and itself only
//! (checked by `tests/models_mlp.rs::models_layer_source_rules`), holds no global or
//! thread-local state, reads no environment variable, has no `unsafe`, and names no CUDA
//! symbol. The contract and the per-family parity evidence are
//! `docs/MODELS_CONTRACT.md`.

pub mod jepa;
pub mod k2;
pub mod mlp;

pub use jepa::{JepaPredictor, JepaPredictorConfig};
pub use k2::{
    Cln0, Cln0Config, Deep, DeepConfig, EncoderConfig, GraphEncoder, K2GraphInput, Looped,
    LoopedConfig,
};
pub use mlp::{MlpConfig, TinyMlp};
