//! The backend layer (F11): typed backend errors, capability queries, the immutable
//! kernel plan, the kernel registry and the CUDA driver shim.
//!
//! Layering: `backend` sits *below* `tensor`, `functional`, `nn`, `optim`, `train` and
//! `checkpoint`. It may use `core` and `std`; it must not use `tensor`, `functional`,
//! `nn`, `optim`, `train`, `data` or `checkpoint`.
//!
//! The only module in the crate that contains `unsafe` is [`cuda`] — the CUDA driver
//! shim. Everything above it sees [`error::BackendError`], [`plan::KernelPlan`] and
//! [`capability::Capabilities`] as plain values.
//!
//! Compatibility: `crate::gpu` (the pre-F11 path) is a re-export of [`cuda`], so every
//! `gpu::Gpu`, `gpu::Buffer`, `gpu::CUdeviceptr` … path keeps resolving.

pub mod capability;
pub mod cuda;
pub mod error;
pub mod plan;
pub mod registry;

pub use capability::{Capabilities, DeviceProperties, Op};
pub use error::BackendError;
pub use plan::{Conv3Variant, KernelPlan};
