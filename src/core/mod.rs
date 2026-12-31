//! L1 — framework core primitives.
//!
//! This layer depends on nothing else in the crate (only `std`): it holds the error
//! type, the dtype enum, shape/stride metadata and the device kind. Device ownership
//! and storage live one layer up in [`crate::tensor`], because the CUDA context is
//! owned through the grandfathered `crate::gpu` backend shim until F11.
//!
//! See `docs/TENSOR_CONTRACT.md` for the tensor invariants these types carry.

pub mod device;
pub mod dtype;
pub mod error;
pub mod shape;

pub use device::DeviceKind;
pub use dtype::DType;
pub use error::{Error, Result};
pub use shape::{Shape, Strides};
