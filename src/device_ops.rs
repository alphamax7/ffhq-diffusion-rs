//! L4b — device implementations of the functional operations that have a PTX kernel.
//!
//! `crate::functional` validates shapes and then dispatches on storage: host tensors
//! take the reference loop in `functional/*.rs`, device tensors call the functions here,
//! which launch the existing kernels of `crate::kernels` on the buffers of a
//! [`DeviceBuf`]. There is no host round trip in either direction: the result is a
//! fresh device buffer on the operands' device, allocated by `functional::device_alloc`.
//!
//! This module may use `core`, `tensor`, `gpu` and `kernels` — nothing above L4. It
//! contains no `unsafe`, reads no environment and keeps no global state; every failure
//! is a [`Error::Device`] carrying the driver's own message.
//!
//! Covered in this increment (the kernels that already existed as `*_raw` launchers):
//!
//! | function | kernel | notes |
//! | --- | --- | --- |
//! | [`add`] | `add_f32_raw` | `out[i] = a[i] + b[i]`, `out` must not alias |
//! | [`mul_scalar`] | `scale_f32_raw` | `out[i] = x[i] * s` |
//! | [`silu`] | `silu_fwd_raw` | `out[i] = x[i] * sigmoid(x[i])` |
//! | [`matmul2d`] | `gemm_fp32_raw` | fp32 GEMM, `c[m, n] = a[m, k] @ b[k, n]` |
//! | [`transpose2d`] | `transpose_raw` | rank-2 only: `dst[c*rows + r] = src[r*cols + c]` |
//! | [`copy`] | `copy_f32_raw` | device-to-device copy (`reshape`, `contiguous`) |
//!
//! Everything else in `functional` stays host-only: a device tensor handed to it is
//! still [`Error::Unsupported`].

use crate::core::error::{Error, Result};
use crate::gpu::Gpu;
use crate::kernels;
use crate::tensor::DeviceBuf;

/// The CUDA context behind a device buffer.
fn gpu_of<'a>(buf: &'a DeviceBuf<'_>) -> Result<&'a Gpu> {
    match buf.device().gpu() {
        Some(g) => Ok(g),
        None => Err(Error::Device(
            "device_ops: the buffer's device has no CUDA context".to_string(),
        )),
    }
}

/// Both buffers must live on the same device (same context).
fn same_device(a: &DeviceBuf<'_>, b: &DeviceBuf<'_>, op: &str) -> Result<()> {
    if a.device().same_device(b.device()) {
        Ok(())
    } else {
        Err(Error::Device(format!(
            "{op}: the operands live on different devices"
        )))
    }
}

/// `out[i] = a[i] + b[i]` over `a.len()` elements (all three same length).
pub fn add(a: &DeviceBuf<'_>, b: &DeviceBuf<'_>, out: &mut DeviceBuf<'_>) -> Result<()> {
    same_device(a, b, "device_ops::add")?;
    same_device(a, out, "device_ops::add")?;
    let g = gpu_of(a)?;
    let len = a.len();
    kernels::add_f32_raw(
        g,
        a.raw_buffer().ptr(),
        b.raw_buffer().ptr(),
        out.raw_buffer().ptr(),
        len,
    )
    .map_err(|e| Error::Device(format!("device_ops::add: {e}")))
}

/// `out[i] = x[i] * s` over `x.len()` elements.
pub fn mul_scalar(x: &DeviceBuf<'_>, out: &mut DeviceBuf<'_>, s: f32) -> Result<()> {
    same_device(x, out, "device_ops::mul_scalar")?;
    let g = gpu_of(x)?;
    let len = x.len();
    kernels::scale_f32_raw(g, x.raw_buffer().ptr(), out.raw_buffer().ptr(), len, s)
        .map_err(|e| Error::Device(format!("device_ops::mul_scalar: {e}")))
}

/// `out[i] = x[i] * sigmoid(x[i])` over `x.len()` elements.
pub fn silu(x: &DeviceBuf<'_>, out: &mut DeviceBuf<'_>) -> Result<()> {
    same_device(x, out, "device_ops::silu")?;
    let g = gpu_of(x)?;
    let len = x.len();
    kernels::silu_fwd_raw(g, x.raw_buffer().ptr(), out.raw_buffer().ptr(), len)
        .map_err(|e| Error::Device(format!("device_ops::silu: {e}")))
}

/// `out[m, n] = a[m, k] @ b[k, n]` (fp32 GEMM, row-major operands).
pub fn matmul2d(
    a: &DeviceBuf<'_>,
    b: &DeviceBuf<'_>,
    out: &mut DeviceBuf<'_>,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    same_device(a, b, "device_ops::matmul")?;
    same_device(a, out, "device_ops::matmul")?;
    let g = gpu_of(a)?;
    kernels::gemm_fp32_raw(
        g,
        a.raw_buffer().ptr(),
        b.raw_buffer().ptr(),
        out.raw_buffer().ptr(),
        m,
        n,
        k,
    )
    .map_err(|e| Error::Device(format!("device_ops::matmul: {e}")))
}

/// Rank-2 transpose: `src[rows, cols] -> dst[cols, rows]`.
pub fn transpose2d(
    src: &DeviceBuf<'_>,
    dst: &mut DeviceBuf<'_>,
    rows: usize,
    cols: usize,
) -> Result<()> {
    same_device(src, dst, "device_ops::transpose")?;
    let g = gpu_of(src)?;
    kernels::transpose_raw(
        g,
        src.raw_buffer().ptr(),
        dst.raw_buffer().ptr(),
        rows,
        cols,
    )
    .map_err(|e| Error::Device(format!("device_ops::transpose: {e}")))
}

/// Device-to-device copy of `src.len()` elements into `dst`.
pub fn copy(src: &DeviceBuf<'_>, dst: &mut DeviceBuf<'_>) -> Result<()> {
    same_device(src, dst, "device_ops::copy")?;
    let g = gpu_of(src)?;
    let len = src.len();
    kernels::copy_f32_raw(g, src.raw_buffer().ptr(), dst.raw_buffer().ptr(), len)
        .map_err(|e| Error::Device(format!("device_ops::copy: {e}")))
}
