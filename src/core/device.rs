//! Which backend a tensor's storage lives on.
//!
//! `core` stays free of backend types, so this module only names the device *kind*.
//! The owning handle ([`crate::tensor::Device`]) and the device buffer live in the
//! `tensor` layer, which is allowed to reach the grandfathered `gpu` shim.

use std::fmt;

/// The kind of device a tensor lives on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Host memory (`Vec<f32>`).
    Cpu,
    /// Device memory on the single CUDA context (device 0).
    Cuda,
}

impl DeviceKind {
    /// Canonical lower-case name.
    pub const fn name(self) -> &'static str {
        match self {
            DeviceKind::Cpu => "cpu",
            DeviceKind::Cuda => "cuda",
        }
    }

    /// True for [`DeviceKind::Cuda`].
    pub const fn is_cuda(self) -> bool {
        matches!(self, DeviceKind::Cuda)
    }
}

impl fmt::Display for DeviceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
