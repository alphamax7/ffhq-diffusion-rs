//! Element-wise and pointwise kernels (add, scale, fill, sum-of-squares, SiLU, cosine rows).

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

/// Allocate on the GPU, copy in, run `vadd`, copy back.
pub fn vadd(gpu: &Gpu, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), String> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err("vadd: length mismatch".to_string());
    }
    if a.is_empty() {
        return Ok(());
    }

    let da = Buffer::from_slice(gpu, a)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dc = Buffer::zeros(gpu, out.len())?;

    let module = gpu.module(VADD_PTX)?;
    let func = module.function("vadd")?;

    let mut pa: CUdeviceptr = da.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut pc: CUdeviceptr = dc.ptr();
    let mut n: u32 = a.len() as u32;

    let mut params: [*mut c_void; 4] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];

    let block: u32 = 256;
    let grid: u32 = (a.len() as u32 + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, &mut params)?;

    out.copy_from_slice(&dc.to_vec()?);
    Ok(())
}

/// y = x * sigmoid(x), elementwise.
pub fn silu(gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, String> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let module = gpu.module(SILU_FWD_PTX)?;
    let func = module.function("silu_fwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut n: u32 = x.len() as u32;
    let mut params: [*mut c_void; 3] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, x.len(), &mut params)?;
    by.to_vec()
}

/// dL/dx for y = silu(x), given dL/dy.
pub fn silu_bwd(gpu: &Gpu, x: &[f32], dy: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != dy.len() {
        return Err("silu_bwd: length mismatch".to_string());
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let module = gpu.module(SILU_BWD_PTX)?;
    let func = module.function("silu_bwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pdy: CUdeviceptr = bdy.ptr();
    let mut pdx: CUdeviceptr = bdx.ptr();
    let mut n: u32 = x.len() as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, x.len(), &mut params)?;
    bdx.to_vec()
}

/// out[i] = a[i] + b[i] on device buffers (out may alias a or b).
pub fn add_f32_raw(gpu: &Gpu, a: CUdeviceptr, b: CUdeviceptr, out: CUdeviceptr, len: usize) -> Result<(), String> {
    let module = gpu.module(ADD_F32_PTX)?;
    let func = module.function("add_f32")?;
    let mut pa = a;
    let mut pb = b;
    let mut po = out;
    let mut pn: u32 = len as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, len, &mut params)
}

/// y = x * s over `len` floats (in place allowed).
pub fn scale_f32_raw(gpu: &Gpu, x: CUdeviceptr, y: CUdeviceptr, len: usize, s: f32) -> Result<(), String> {
    let module = gpu.module(SCALE_F32_PTX)?;
    let func = module.function("scale_f32")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = len as u32;
    let mut ps: f32 = s;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ps as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, len, &mut params)
}

/// Per-row cosine loss `loss[r] = 1 - cos(pred[r], target[r])` and the gradient wrt
/// `pred` (`grad`, not divided by rows — the caller scales). One block of 256 threads per
/// row; `loss` holds `rows` floats.
#[allow(clippy::too_many_arguments)]
pub fn cosine_rows_raw(
    gpu: &Gpu,
    pred: CUdeviceptr,
    target: CUdeviceptr,
    loss: CUdeviceptr,
    grad: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(COSINE_ROWS_PTX)?;
    let func = module.function("cosine_rows")?;
    let mut pp = pred;
    let mut pt = target;
    let mut pl = loss;
    let mut pg = grad;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut CUdeviceptr as *mut c_void,
        &mut pl as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    func.launch((rows as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// Device-pointer SiLU forward: `y = x * sigmoid(x)` over `n` floats.
pub fn silu_fwd_raw(gpu: &Gpu, x: CUdeviceptr, y: CUdeviceptr, n: usize) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(SILU_FWD_PTX)?;
    let func = module.function("silu_fwd")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 3] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// Device-pointer SiLU backward: `dx = dy * silu'(x)` over `n` floats.
pub fn silu_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(SILU_BWD_PTX)?;
    let func = module.function("silu_bwd")?;
    let mut px = x;
    let mut pdy = dy;
    let mut pdx = dx;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// y[i] = v over `n` floats.
pub fn fill_f32_raw(gpu: &Gpu, y: CUdeviceptr, n: usize, v: f32) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(FILL_F32_PTX)?;
    let func = module.function("fill_f32")?;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pv: f32 = v;
    let mut params: [*mut c_void; 3] = [
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pv as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// `out[0] += sum_i x[i]^2` (atomic add — zero `out` first).
pub fn sumsq_f32_raw(gpu: &Gpu, x: CUdeviceptr, out: CUdeviceptr, n: usize) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(SUMSQ_F32_PTX)?;
    let func = module.function("sumsq_f32")?;
    let mut px = x;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 3] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    func.launch((((n + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}
