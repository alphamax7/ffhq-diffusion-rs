//! L3 — tensor metadata and storage.
//!
//! `Tensor` is a contiguous row-major f32 buffer plus its [`Shape`] and [`Strides`],
//! living either in host memory (`Vec<f32>`) or in device memory borrowed from a
//! [`Device`]. The invariants are written down in `docs/TENSOR_CONTRACT.md`:
//!
//! 1. `numel == shape.numel()` and the storage holds exactly `numel` f32 elements.
//! 2. `strides == shape.contiguous_strides()` — every tensor built in F02 is
//!    contiguous; non-contiguous layout is not constructible yet.
//! 3. A tensor is on exactly one device kind; host <-> device movement is always an
//!    explicit `to_device` / `to_host` call, never a side effect of a read or a copy.
//! 4. `dtype()` is always `DType::F32`; other dtypes are rejected at the boundary.
//! 5. No `Clone`: duplicating a buffer is spelled `Tensor::copy()`, so a large copy is
//!    always visible in the code that triggers it.
//!
//! There is no autograd here (F03) and no arithmetic (F05); this is metadata and
//! storage only.

pub mod device;
pub mod storage;

pub use device::{Device, DeviceBuf};
pub use storage::Storage;

use crate::core::device::DeviceKind;
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::core::shape::{Shape, Strides};
use crate::gpu;

/// A contiguous f32 tensor with explicit shape, strides and storage.
pub struct Tensor<'d> {
    shape: Shape,
    strides: Strides,
    numel: usize,
    storage: Storage<'d>,
}

impl<'d> Tensor<'d> {
    /// Host tensor from an owned `Vec<f32>` (no copy).
    ///
    /// The vector must hold exactly `shape.numel()` elements.
    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Result<Tensor<'static>> {
        let numel = shape.numel()?;
        if data.len() != numel {
            return Err(Error::Shape(format!(
                "Tensor::from_vec: shape {shape} needs {numel} elements, got {}",
                data.len()
            )));
        }
        let strides = shape.contiguous_strides();
        Ok(Tensor { shape, strides, numel, storage: Storage::Host(data) })
    }

    /// Host tensor copied from a slice.
    pub fn from_slice(shape: Shape, data: &[f32]) -> Result<Tensor<'static>> {
        Tensor::from_vec(shape, data.to_vec())
    }

    /// A tensor of zeros on `device`.
    ///
    /// On the CPU device this is host memory. On the CUDA device it is an allocation
    /// uploaded with zeros. A zero-element shape is host-only in F02: the driver
    /// rejects a zero-byte allocation, so `zeros` on CUDA with `numel == 0` is an
    /// [`Error::Device`].
    ///
    /// The returned tensor owns its device handle (see [`DeviceBuf`]): it can outlive
    /// the `Device` value it was built from, so a device tensor is a `Tensor<'static>`.
    pub fn zeros(shape: Shape, device: &Device) -> Result<Tensor<'static>> {
        let numel = shape.numel()?;
        let strides = shape.contiguous_strides();
        let storage = match device.kind() {
            DeviceKind::Cpu => Storage::Host(vec![0f32; numel]),
            DeviceKind::Cuda => Storage::Dev(device.alloc_zeros(numel)?),
        };
        Ok(Tensor { shape, strides, numel, storage })
    }

    /// A host tensor of zeros. Equivalent to `zeros(shape, &Device::cpu())` without the
    /// device binding (the result is `Tensor<'static>`).
    pub fn zeros_host(shape: Shape) -> Result<Tensor<'static>> {
        let numel = shape.numel()?;
        let strides = shape.contiguous_strides();
        Ok(Tensor { shape, strides, numel, storage: Storage::Host(vec![0f32; numel]) })
    }

    /// Wrap an existing device buffer. Its length must equal `shape.numel()`.
    pub fn from_device_buf(shape: Shape, buf: DeviceBuf<'d>) -> Result<Tensor<'d>> {
        let numel = shape.numel()?;
        if buf.len() != numel {
            return Err(Error::Shape(format!(
                "Tensor::from_device_buf: shape {shape} needs {numel} elements, buffer holds {}",
                buf.len()
            )));
        }
        let strides = shape.contiguous_strides();
        Ok(Tensor { shape, strides, numel, storage: Storage::Dev(buf) })
    }

    /// Adapter: copy a legacy `gpu::Buffer` into a new device tensor on `device`
    /// (device-to-device, no host round trip).
    ///
    /// Precondition: `buf` was allocated from `device.gpu()` — the same context. The
    /// legacy `Buffer` does not record which device it belongs to, so this is checked
    /// only by the length and by `device` being a CUDA device.
    pub fn from_gpu_buffer(
        device: &Device,
        shape: Shape,
        buf: &gpu::Buffer,
    ) -> Result<Tensor<'static>> {
        let numel = shape.numel()?;
        if buf.len != numel {
            return Err(Error::Shape(format!(
                "Tensor::from_gpu_buffer: shape {shape} needs {numel} elements, buffer holds {}",
                buf.len
            )));
        }
        let mut dst = device.alloc(numel)?;
        dst.copy_from_gpu_buffer(buf)?;
        let strides = shape.contiguous_strides();
        Ok(Tensor { shape, strides, numel, storage: Storage::Dev(dst) })
    }

    /// Adapter: copy this tensor into a new legacy `gpu::Buffer` on `device`.
    ///
    /// A host tensor is uploaded; a device tensor is copied device-to-device and must
    /// already live on `device` (a different device is an [`Error::Device`]).
    pub fn to_gpu_buffer(&self, device: &Device) -> Result<gpu::Buffer> {
        let dst = device.alloc_raw(self.numel)?;
        match &self.storage {
            Storage::Host(v) => {
                dst.copy_from(v)
                    .map_err(|e| Error::Device(format!("cuMemcpyHtoD: {e}")))?;
            }
            Storage::Dev(b) => {
                if !b.device().same_device(device) {
                    return Err(Error::Device(
                        "to_gpu_buffer: tensor lives on a different device".to_string(),
                    ));
                }
                b.copy_to_gpu_buffer(&dst)?;
            }
        }
        Ok(dst)
    }

    // ---- metadata ----------------------------------------------------------------

    /// The shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// The strides (contiguous row-major in F02).
    pub fn strides(&self) -> &Strides {
        &self.strides
    }

    /// The element type — always [`DType::F32`] in this build.
    pub fn dtype(&self) -> DType {
        DType::F32
    }

    /// Number of elements.
    pub fn numel(&self) -> usize {
        self.numel
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.shape.rank()
    }

    /// Which device kind the storage lives on.
    pub fn device_kind(&self) -> DeviceKind {
        self.storage.kind()
    }

    /// True when the storage is device memory.
    pub fn is_cuda(&self) -> bool {
        self.device_kind() == DeviceKind::Cuda
    }

    /// True when the storage is host memory.
    pub fn is_host(&self) -> bool {
        self.device_kind() == DeviceKind::Cpu
    }

    /// True when the strides equal the contiguous row-major strides of the shape
    /// (always true in F02).
    pub fn is_contiguous(&self) -> bool {
        self.strides.is_contiguous(&self.shape)
    }

    /// The device a device tensor belongs to; `None` for a host tensor.
    pub fn device(&self) -> Option<&Device> {
        self.storage.as_dev().map(|b| b.device())
    }

    /// The backing storage (read-only).
    pub fn storage(&self) -> &Storage<'d> {
        &self.storage
    }

    // ---- host access -------------------------------------------------------------

    /// The host slice. An [`Error::Device`] for a device tensor — reading device memory
    /// is `to_host()`, never an implicit download.
    pub fn host_data(&self) -> Result<&[f32]> {
        match &self.storage {
            Storage::Host(v) => Ok(v),
            Storage::Dev(_) => Err(Error::Device(
                "host_data: tensor lives on the device; call to_host() to download it".to_string(),
            )),
        }
    }

    /// Mutable host slice; [`Error::Device`] for a device tensor.
    pub fn host_data_mut(&mut self) -> Result<&mut [f32]> {
        match &mut self.storage {
            Storage::Host(v) => Ok(v),
            Storage::Dev(_) => Err(Error::Device(
                "host_data_mut: tensor lives on the device; use upload() or to_host()"
                    .to_string(),
            )),
        }
    }

    /// The device buffer of a device tensor; `None` for a host tensor.
    pub fn device_data(&self) -> Option<&DeviceBuf<'d>> {
        self.storage.as_dev()
    }

    // ---- copies and transfers ----------------------------------------------------

    /// Overwrite the elements of a *host* tensor from `data` (length-checked).
    ///
    /// A device tensor is an [`Error::Device`]: use [`Tensor::upload`].
    pub fn copy_from_slice(&mut self, data: &[f32]) -> Result<()> {
        let numel = self.numel;
        match &mut self.storage {
            Storage::Host(v) => {
                if data.len() != numel {
                    return Err(Error::Shape(format!(
                        "copy_from_slice: tensor holds {numel} elements, got {}",
                        data.len()
                    )));
                }
                v.copy_from_slice(data);
                Ok(())
            }
            Storage::Dev(_) => Err(Error::Device(
                "copy_from_slice: tensor lives on the device; use upload()".to_string(),
            )),
        }
    }

    /// Upload `data` into a *device* tensor (length-checked).
    ///
    /// A host tensor is an [`Error::Device`]: use [`Tensor::copy_from_slice`].
    pub fn upload(&mut self, data: &[f32]) -> Result<()> {
        let numel = self.numel;
        match &mut self.storage {
            Storage::Dev(b) => {
                if data.len() != numel {
                    return Err(Error::Shape(format!(
                        "upload: tensor holds {numel} elements, got {}",
                        data.len()
                    )));
                }
                b.upload(data)
            }
            Storage::Host(_) => Err(Error::Device(
                "upload: tensor lives on the host; use copy_from_slice()".to_string(),
            )),
        }
    }

    /// Copy `src` into `self` (both must have the same shape and live on the same
    /// device; a device copy also requires the same context).
    pub fn copy_from(&mut self, src: &Tensor<'_>) -> Result<()> {
        if src.shape != self.shape {
            return Err(Error::Shape(format!(
                "copy_from: shape mismatch, destination {} vs source {}",
                self.shape, src.shape
            )));
        }
        if src.device_kind() != self.device_kind() {
            return Err(Error::Device(format!(
                "copy_from: destination on {}, source on {}",
                self.device_kind(),
                src.device_kind()
            )));
        }
        match (&mut self.storage, &src.storage) {
            (Storage::Host(d), Storage::Host(s)) => {
                d.copy_from_slice(s);
                Ok(())
            }
            (Storage::Dev(d), Storage::Dev(s)) => {
                if !d.device().same_device(s.device()) {
                    return Err(Error::Device(
                        "copy_from: source and destination live on different devices".to_string(),
                    ));
                }
                d.copy_from(s)
            }
            // Unreachable: the device kinds were compared above.
            _ => Err(Error::Device("copy_from: mismatched storage kinds".to_string())),
        }
    }

    /// An explicit full copy of the tensor (same shape, strides and device).
    ///
    /// This is the replacement for `Clone`: a device tensor is copied device-to-device
    /// on its own device, a host tensor duplicates its `Vec<f32>`.
    pub fn copy(&self) -> Result<Tensor<'d>> {
        let storage: Storage<'d> = match &self.storage {
            Storage::Host(v) => Storage::Host(v.clone()),
            Storage::Dev(b) => {
                let mut nb = b.device().alloc(self.numel)?;
                nb.copy_from(b)?;
                Storage::Dev(nb)
            }
        };
        Ok(Tensor {
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            numel: self.numel,
            storage,
        })
    }

    /// Explicit download to a new host tensor. A host tensor is copied, a device tensor
    /// is read back through `cuMemcpyDtoH` (synchronous).
    pub fn to_host(&self) -> Result<Tensor<'static>> {
        let data = match &self.storage {
            Storage::Host(v) => v.clone(),
            Storage::Dev(b) => {
                let mut v = vec![0f32; self.numel];
                b.download(&mut v)?;
                v
            }
        };
        Ok(Tensor {
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            numel: self.numel,
            storage: Storage::Host(data),
        })
    }

    /// Explicit upload to a new tensor on `device`.
    ///
    /// A host tensor is uploaded (`cuMemcpyHtoD`); a device tensor is copied
    /// device-to-device and must already live on `device`. `device` must be the CUDA
    /// device — use [`Tensor::to_host`] to go back to the host.
    pub fn to_device(&self, device: &Device) -> Result<Tensor<'static>> {
        if device.is_cpu() {
            return Err(Error::Device(
                "to_device: destination is the CPU device; use to_host()".to_string(),
            ));
        }
        let mut buf = device.alloc(self.numel)?;
        match &self.storage {
            Storage::Host(v) => buf.upload(v)?,
            Storage::Dev(b) => {
                if !b.device().same_device(device) {
                    return Err(Error::Device(
                        "to_device: tensor lives on a different device".to_string(),
                    ));
                }
                buf.copy_from(b)?;
            }
        }
        Ok(Tensor {
            shape: self.shape.clone(),
            strides: self.strides.clone(),
            numel: self.numel,
            storage: Storage::Dev(buf),
        })
    }
}

impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Tensor(shape={}, dtype={}, device={})",
            self.shape,
            self.dtype(),
            self.device_kind()
        )
    }
}
