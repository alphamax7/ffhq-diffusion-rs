//! General matrix multiply kernels (fp32, tf32 tensor cores, split-K) and their launchers.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;

/// Compute C = A @ B on the GPU and copy the result back.
pub fn gemm(gpu: &Gpu, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
    if a.len() != m * k || b.len() != k * n {
        return Err(format!(
            "gemm: bad shapes, got |a|={} |b|={} for m={m} n={n} k={k}",
            a.len(),
            b.len()
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(vec![0.0; m * n]);
    }

    let da = Buffer::from_slice(gpu, a)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dc = Buffer::zeros(gpu, m * n)?;

    let module = gpu.module(GEMM_PTX)?;
    let func = module.function("gemm")?;

    let mut pa: CUdeviceptr = da.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut pc: CUdeviceptr = dc.ptr();
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;

    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];

    let grid = (((n as u32) + 15) / 16, ((m as u32) + 15) / 16, 1);
    func.launch(grid, (16, 16, 1), 0, &mut params)?;

    dc.to_vec()
}

/// C = A @ B on tensor cores: mma.sync.m16n8k8 with tf32 inputs, fp32 accumulate.
/// A is (m, k) row-major, B is (k, n) row-major, C is (m, n).
/// 128 threads per block (4 warps, 2x2), each warp does a 16x16 tile -> 32x32 per block.
/// Inputs are rounded to tf32 (10 mantissa bits) by the instruction itself, so results
/// agree with fp32 only to ~1e-3 relative — use `gemm` when exact fp32 is required.
pub fn gemm_tc(gpu: &Gpu, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
    if a.len() != m * k || b.len() != k * n {
        return Err("gemm_tc: bad shapes".to_string());
    }
    let ba = Buffer::from_slice(gpu, a)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let bc = Buffer::zeros(gpu, m * n)?;
    let module = gpu.module(GEMM_TC_PTX)?;
    let func = module.function("gemm_tc")?;

    let mut pa: CUdeviceptr = ba.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut pc: CUdeviceptr = bc.ptr();
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 31) / 32, ((m as u32) + 31) / 32, 1);
    func.launch(grid, (128, 1, 1), 0, &mut params)?;
    bc.to_vec()
}

/// C = A @ B on tensor cores, all operands already on the device (no copies).
pub fn gemm_tc_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    let module = gpu.module(GEMM_TC_PTX)?;
    let func = module.function("gemm_tc")?;
    let mut pa = a;
    let mut pb = b;
    let mut pc = c;
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 31) / 32, ((m as u32) + 31) / 32, 1);
    func.launch(grid, (128, 1, 1), 0, &mut params)
}

/// fp32 GEMM on device pointers: c[m, n] = a[m, k] * b[k, n] (the fp32 oracle path).
pub fn gemm_fp32_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    let module = gpu.module(GEMM_PTX)?;
    let func = module.function("gemm")?;
    let mut pa = a;
    let mut pb = b;
    let mut pc = c;
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 15) / 16, ((m as u32) + 15) / 16, 1);
    func.launch(grid, (16, 16, 1), 0, &mut params)
}

/// out[c] = sum over the n rows of an (n, c) row-major matrix.
pub fn colsum_rows_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    c: usize,
) -> Result<(), String> {
    let module = gpu.module(COLSUM_ROWS_PTX)?;
    let func = module.function("colsum_rows")?;
    let mut px = x;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
    ];
    let grid = (((c as u32) + 255) / 256, 1, 1);
    func.launch(grid, (256, 1, 1), 0, &mut params)
}

/// gemm_tc with the k loop split over `nsplit` blocks that accumulate into `c` with
/// atomics (so `c` must start at zero). The plain kernel's grid is only
/// (ceil(n/32), ceil(m/32)) blocks — 4 for a 64x64 dW with k = 32768 pixels.
#[allow(clippy::too_many_arguments)]
pub fn gemm_tc_split_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: usize,
    n: usize,
    k: usize,
    nsplit: usize,
) -> Result<(), String> {
    let module = gpu.module(GEMM_TC_SPLIT_PTX)?;
    let func = module.function("gemm_tc_split")?;
    let mut pa = a;
    let mut pb = b;
    let mut pc = c;
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut pns: u32 = nsplit as u32;
    let mut params: [*mut c_void; 7] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
        &mut pns as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 31) / 32, ((m as u32) + 31) / 32, nsplit as u32);
    func.launch(grid, (128, 1, 1), 0, &mut params)
}
