//! Compatibility shim (F11): the CUDA driver bindings now live in
//! `crate::backend::cuda`. Every `gpu::*` path keeps resolving through this re-export —
//! `gpu::Gpu`, `gpu::Buffer`, `gpu::Module`, `gpu::Function`, `gpu::CUdeviceptr`, the
//! `CU_DEVICE_ATTRIBUTE_*` constants and the `Cuda` symbol table — so no caller had to
//! change.
//!
//! The re-export is not a removal: the names stay for the whole programme
//! (FRAMEWORK_ARCHITECTURE §9.3). New code should use `crate::backend::cuda` directly.

pub use crate::backend::cuda::*;
