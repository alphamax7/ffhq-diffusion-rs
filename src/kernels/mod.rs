//! Hand-written PTX kernels and their launch helpers, split by family (F11).
//!
//! Each kernel is a PTX string embedded in the binary, loaded through the driver at
//! first use. `.target sm_86` is the RTX 3050 (Ampere). CUDA 13 dropped offline
//! compilation for sm_70/sm_72 (Volta), so the driver's JIT rejects a sm_70 module
//! with CUDA_ERROR_INVALID_PTX (code 218) - keep the target at sm_75 or newer.
//!
//! The module split is a pure re-organisation: every `pub fn`, `pub const` and its
//! signature is unchanged and is re-exported from here, so `crate::kernels::<name>`
//! keeps working for every caller. The PTX sources live in `ptx/` and are included
//! from exactly one place, [`ptx`]. Launch geometry and argument packing helpers
//! live in [`launch`].

pub mod ptx;
pub mod launch;
pub mod elementwise;
pub mod gemm;
pub mod norm;
pub mod attention;
pub mod optim;
pub mod sampling;
pub mod layout;
pub mod conv;
pub mod conv_nhwc;
pub mod conv_tc;
pub mod conv_wino;
pub mod conv_f16;

pub use ptx::*;
pub use elementwise::*;
pub use gemm::*;
pub use norm::*;
pub use attention::*;
pub use optim::*;
pub use sampling::*;
pub use layout::*;
pub use conv::*;
pub use conv_nhwc::*;
pub use conv_tc::*;
pub use conv_wino::*;
pub use conv_f16::*;
