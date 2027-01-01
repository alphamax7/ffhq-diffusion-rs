//! Device ownership: one CUDA context per process; a buffer keeps its device alive.
//!
//! This implements ADR-0002 (`docs/adr/0002-device-owns-context.md`):
//!
//! * [`Device`] owns the CUDA context and the allocation pool (through the
//!   grandfathered [`crate::gpu`] backend shim, which is the only module allowed to
//!   touch the driver until F11).
//! * [`DeviceBuf`] holds its own [`Device`] handle (a reference-counted clone, see
//!   [`Device::share`]), so a device buffer can never outlive the context that owns
//!   its memory — the use-after-free that `gpu::Buffer` allows (it holds an
//!   `Rc<Cuda>` and can outlive `Gpu`) is impossible here. The `'d` parameter is a
//!   phantom kept for source compatibility: a `DeviceBuf<'static>` is constructible,
//!   which is what lets a functional op return a device `Tensor<'static>`.
//! * `Device` is `!Send` and `!Sync` (`Rc`, `RefCell` inside `gpu::Gpu`); host tensors
//!   are plain `Vec<f32>` and stay `Send`.
//! * All transfers are explicit and synchronous; there are no streams or events.
//!
//! `Device::cuda()` returns the single device 0 through a shared handle: a second call
//! while the first handle is alive returns the *same* context, never a second one.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::rc::{Rc, Weak};

use crate::core::device::DeviceKind;
use crate::core::error::{Error, Result};
use crate::gpu;

thread_local! {
    /// Weak handle to the single CUDA device of this thread. A new context is created
    /// only after every `Device` sharing the previous one has been dropped.
    static CUDA_DEVICE: RefCell<Weak<gpu::Gpu>> = RefCell::new(Weak::new());
}

/// A device handle: the CPU, or the single CUDA context of this process.
///
/// Obtained with [`Device::cpu`] or [`Device::cuda`]. Cloning is not implemented on
/// purpose: the device is shared by reference (`&Device`) or through a second
/// `Device::cuda()` call, which returns a handle to the same context.
pub struct Device {
    kind: DeviceKind,
    cuda: Option<Rc<gpu::Gpu>>,
}

impl Device {
    /// The host (CPU) device. Holds no context and allocates no device memory.
    pub fn cpu() -> Device {
        Device { kind: DeviceKind::Cpu, cuda: None }
    }

    /// The CUDA device 0: loads the driver, initialises it and creates the one context
    /// of this process (through `gpu::Gpu::new`).
    ///
    /// Fails with [`Error::Device`] when the driver or a GPU is missing. Calling it
    /// again while a handle is alive returns a handle to the same context.
    pub fn cuda() -> Result<Device> {
        let existing = CUDA_DEVICE.with(|cell| cell.borrow().upgrade());
        if let Some(gpu) = existing {
            return Ok(Device { kind: DeviceKind::Cuda, cuda: Some(gpu) });
        }
        let gpu = gpu::Gpu::new()
            .map_err(|e| Error::Device(format!("CUDA device unavailable: {e}")))?;
        let gpu = Rc::new(gpu);
        CUDA_DEVICE.with(|cell| *cell.borrow_mut() = Rc::downgrade(&gpu));
        Ok(Device { kind: DeviceKind::Cuda, cuda: Some(gpu) })
    }

    /// Adopt a context that was created with `gpu::Gpu::new()` — the only bridge from
    /// the legacy `Gpu` API into the framework's ownership model.
    ///
    /// Fails with [`Error::Device`] if a CUDA device handle is already alive: two live
    /// contexts in one process are not supported (ADR-0002).
    pub fn from_gpu(gpu: gpu::Gpu) -> Result<Device> {
        let existing = CUDA_DEVICE.with(|cell| cell.borrow().upgrade());
        if existing.is_some() {
            return Err(Error::Device(
                "a CUDA device is already active in this process; drop it before adopting another context"
                    .to_string(),
            ));
        }
        let gpu = Rc::new(gpu);
        CUDA_DEVICE.with(|cell| *cell.borrow_mut() = Rc::downgrade(&gpu));
        Ok(Device { kind: DeviceKind::Cuda, cuda: Some(gpu) })
    }

    /// A second handle to the same device (same context, never a new context).
    ///
    /// Cheap: the context handle is reference-counted. [`DeviceBuf`] keeps one of
    /// these so that a buffer outliving the caller's `Device` handle still has a live
    /// context.
    pub fn share(&self) -> Device {
        Device { kind: self.kind, cuda: self.cuda.clone() }
    }

    /// Which kind of device this is.
    pub fn kind(&self) -> DeviceKind {
        self.kind
    }

    /// True for the CPU device.
    pub fn is_cpu(&self) -> bool {
        self.kind == DeviceKind::Cpu
    }

    /// True for the CUDA device.
    pub fn is_cuda(&self) -> bool {
        self.kind == DeviceKind::Cuda
    }

    /// The underlying legacy `Gpu` handle, when this is a CUDA device. Adapter for
    /// code that still calls `gpu::Gpu` methods directly; the framework itself never
    /// uses it.
    pub fn gpu(&self) -> Option<&gpu::Gpu> {
        self.cuda.as_deref()
    }

    /// True when both handles refer to the same device (same CUDA context). Cross-device
    /// operations are rejected with [`Error::Device`] unless an explicit transfer is
    /// used.
    pub fn same_device(&self, other: &Device) -> bool {
        match (&self.cuda, &other.cuda) {
            (Some(a), Some(b)) => Rc::ptr_eq(a, b),
            (None, None) => self.kind == other.kind,
            _ => false,
        }
    }

    /// Allocate `floats` f32 values of uninitialised device memory.
    ///
    /// Errors: [`Error::Device`] on the CPU device, on a zero-element request (the
    /// driver rejects a zero-byte allocation, and zero-element tensors are a host-only
    /// case in F02), or when the driver allocation fails.
    pub fn alloc(&self, floats: usize) -> Result<DeviceBuf<'static>> {
        let buf = self.alloc_raw(floats)?;
        Ok(DeviceBuf { buf, dev: self.share(), _life: PhantomData })
    }

    /// Allocate `floats` f32 values of device memory filled with zeros.
    pub fn alloc_zeros(&self, floats: usize) -> Result<DeviceBuf<'static>> {
        let buf = self.alloc_raw(floats)?;
        let zeros = vec![0f32; floats];
        buf.copy_from(&zeros).map_err(|e| Error::Device(format!("cuMemcpyHtoD: {e}")))?;
        Ok(DeviceBuf { buf, dev: self.share(), _life: PhantomData })
    }

    /// Raw (untyped, un-lengthed by a shape) allocation used by the adapters below.
    pub(crate) fn alloc_raw(&self, floats: usize) -> Result<gpu::Buffer> {
        let g = match &self.cuda {
            Some(g) => g,
            None => {
                return Err(Error::Device(
                    "cannot allocate device memory on the CPU device".to_string(),
                ))
            }
        };
        if floats == 0 {
            return Err(Error::Device(
                "cannot allocate a zero-element device buffer; zero-element tensors live on the host"
                    .to_string(),
            ));
        }
        g.alloc(floats).map_err(|e| Error::Device(format!("cuMemAlloc: {e}")))
    }

    /// Wait for all work queued on this device (the backend is synchronous, so this is
    /// only needed after driver calls made outside the framework).
    pub fn synchronize(&self) -> Result<()> {
        match &self.cuda {
            Some(g) => g
                .synchronize()
                .map_err(|e| Error::Device(format!("cuCtxSynchronize: {e}"))),
            None => Ok(()),
        }
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Device({})", self.kind)
    }
}

/// A device buffer of `len` f32 values that owns a handle to the [`Device`] whose
/// context allocated it.
///
/// The CUDA pointer is private; nothing in the public API exposes it. Drop returns the
/// block to the device's allocation pool (through `gpu::Buffer`). The `'d` parameter is
/// a phantom kept for source compatibility (see the module header).
pub struct DeviceBuf<'d> {
    buf: gpu::Buffer,
    dev: Device,
    _life: PhantomData<&'d ()>,
}

impl<'d> DeviceBuf<'d> {
    /// Number of f32 elements.
    pub fn len(&self) -> usize {
        self.buf.len
    }

    /// True when the buffer holds no elements (not constructible in F02).
    pub fn is_empty(&self) -> bool {
        self.buf.len == 0
    }

    /// The device this buffer belongs to.
    pub fn device(&self) -> &Device {
        &self.dev
    }

    /// The legacy `gpu::Buffer` behind this buffer (crate-internal: the device ops of
    /// `crate::device_ops` read its pointer).
    pub(crate) fn raw_buffer(&self) -> &gpu::Buffer {
        &self.buf
    }

    /// Which kind of device this buffer lives on (always CUDA in F02).
    pub fn device_kind(&self) -> DeviceKind {
        self.dev.kind()
    }

    /// Copy `src` (host) into the buffer. Lengths must match exactly.
    pub fn upload(&mut self, src: &[f32]) -> Result<()> {
        if src.len() != self.buf.len {
            return Err(Error::Shape(format!(
                "upload: buffer holds {} floats, got {}",
                self.buf.len,
                src.len()
            )));
        }
        self.buf
            .copy_from(src)
            .map_err(|e| Error::Device(format!("cuMemcpyHtoD: {e}")))
    }

    /// Copy the buffer into `dst` (host). Lengths must match exactly. This is the only
    /// way to read device memory back; no operation downloads implicitly.
    pub fn download(&self, dst: &mut [f32]) -> Result<()> {
        if dst.len() != self.buf.len {
            return Err(Error::Shape(format!(
                "download: buffer holds {} floats, destination {}",
                self.buf.len,
                dst.len()
            )));
        }
        let v = self
            .buf
            .to_vec()
            .map_err(|e| Error::Device(format!("cuMemcpyDtoH: {e}")))?;
        dst.copy_from_slice(&v);
        Ok(())
    }

    /// Device-to-device copy from `src`, which must live on the same device (same
    /// context). Lengths must match exactly.
    pub fn copy_from(&mut self, src: &DeviceBuf<'_>) -> Result<()> {
        if !self.dev.same_device(&src.dev) {
            return Err(Error::Device(
                "copy_from: source buffer belongs to a different device".to_string(),
            ));
        }
        if src.buf.len != self.buf.len {
            return Err(Error::Shape(format!(
                "copy_from: source holds {} floats, destination {}",
                src.buf.len, self.buf.len
            )));
        }
        src.buf
            .copy_to(&self.buf)
            .map_err(|e| Error::Device(format!("cuMemcpyDtoD: {e}")))
    }

    /// Adapter: copy a legacy `gpu::Buffer` into this buffer (device-to-device).
    ///
    /// Precondition: `src` was allocated from `device.gpu()` — the same context. The
    /// legacy `Buffer` carries no device identity, so this cannot be checked here; use
    /// [`crate::tensor::Tensor::from_gpu_buffer`], which takes the device, instead of
    /// calling this directly.
    pub(crate) fn copy_from_gpu_buffer(&mut self, src: &gpu::Buffer) -> Result<()> {
        if src.len != self.buf.len {
            return Err(Error::Shape(format!(
                "copy_from_gpu_buffer: source holds {} floats, destination {}",
                src.len, self.buf.len
            )));
        }
        src.copy_to(&self.buf)
            .map_err(|e| Error::Device(format!("cuMemcpyDtoD: {e}")))
    }

    /// Adapter: copy this buffer into a legacy `gpu::Buffer` on the same device.
    pub(crate) fn copy_to_gpu_buffer(&self, dst: &gpu::Buffer) -> Result<()> {
        if dst.len != self.buf.len {
            return Err(Error::Shape(format!(
                "copy_to_gpu_buffer: source holds {} floats, destination {}",
                self.buf.len, dst.len
            )));
        }
        self.buf
            .copy_to(dst)
            .map_err(|e| Error::Device(format!("cuMemcpyDtoD: {e}")))
    }
}

impl std::fmt::Debug for DeviceBuf<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "DeviceBuf(len={})", self.buf.len)
    }
}
