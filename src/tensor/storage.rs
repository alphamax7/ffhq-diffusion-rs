//! Where a tensor's elements live: host `Vec<f32>` or a borrowed device buffer.
//!
//! There is no mixed storage and no automatic copy between the two: a tensor is on
//! exactly one device kind, and moving it is an explicit `to_host` / `to_device` call
//! on [`crate::tensor::Tensor`].
//!
//! `Storage` is deliberately not `Clone`: duplicating a large buffer has to be written
//! down as `Tensor::copy()`.

use crate::core::device::DeviceKind;

use super::device::DeviceBuf;

/// Backing memory of a tensor.
pub enum Storage<'d> {
    /// Host memory, contiguous row-major.
    Host(Vec<f32>),
    /// Device memory on the single CUDA context, borrowed from its [`crate::tensor::Device`].
    Dev(DeviceBuf<'d>),
}

impl<'d> Storage<'d> {
    /// Which device kind this storage lives on.
    pub fn kind(&self) -> DeviceKind {
        match self {
            Storage::Host(_) => DeviceKind::Cpu,
            Storage::Dev(b) => b.device_kind(),
        }
    }

    /// Number of f32 elements held.
    pub fn len(&self) -> usize {
        match self {
            Storage::Host(v) => v.len(),
            Storage::Dev(b) => b.len(),
        }
    }

    /// True when no elements are held.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The host slice, or `None` for device storage (no implicit download).
    pub fn as_host(&self) -> Option<&[f32]> {
        match self {
            Storage::Host(v) => Some(v),
            Storage::Dev(_) => None,
        }
    }

    /// Mutable host slice, or `None` for device storage.
    pub fn as_host_mut(&mut self) -> Option<&mut [f32]> {
        match self {
            Storage::Host(v) => Some(v),
            Storage::Dev(_) => None,
        }
    }

    /// The device buffer, or `None` for host storage (no implicit upload).
    pub fn as_dev(&self) -> Option<&DeviceBuf<'d>> {
        match self {
            Storage::Host(_) => None,
            Storage::Dev(b) => Some(b),
        }
    }

    /// Mutable device buffer, or `None` for host storage.
    pub fn as_dev_mut(&mut self) -> Option<&mut DeviceBuf<'d>> {
        match self {
            Storage::Host(_) => None,
            Storage::Dev(b) => Some(b),
        }
    }
}

impl std::fmt::Debug for Storage<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Storage::Host(v) => write!(f, "Host({} floats)", v.len()),
            Storage::Dev(b) => write!(f, "Dev({b:?})"),
        }
    }
}
