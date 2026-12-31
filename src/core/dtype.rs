//! Element types.
//!
//! The backend stores and transfers f32 only: the existing kernels take f32 buffers
//! (the f16 conv PTX variant still consumes f32 buffers and accumulates in f32), so
//! `DType` has exactly one variant and any other request is a typed error rather than
//! a silent downcast.

use std::fmt;

use super::error::{Error, Result};

/// The element type of a tensor's storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// 32-bit IEEE-754 float — the only dtype the backend supports.
    F32,
}

impl DType {
    /// Every dtype this build supports.
    pub const ALL: [DType; 1] = [DType::F32];

    /// Size of one element in bytes.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
        }
    }

    /// Canonical lower-case name (`"f32"`).
    pub const fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
        }
    }

    /// Parse a dtype name; anything other than f32 is an `Unsupported` error.
    pub fn from_name(name: &str) -> Result<DType> {
        match name {
            "f32" | "float32" | "F32" | "Float32" => Ok(DType::F32),
            other => Err(Error::Unsupported(format!(
                "dtype `{other}` is not supported; this build supports f32 only"
            ))),
        }
    }

    /// Byte size of `numel` elements, with checked arithmetic.
    pub fn bytes_for(self, numel: usize) -> Result<usize> {
        numel.checked_mul(self.size_bytes()).ok_or_else(|| {
            Error::Shape(format!(
                "byte count overflow: {numel} elements of {} bytes",
                self.size_bytes()
            ))
        })
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
