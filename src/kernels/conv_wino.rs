//! Winograd F(2x2,3x3) forward: input/output transforms and the fused/two-pass tensor-core GEMMs.

use std::ffi::c_void;
use crate::gpu::{CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;
use crate::kernels::layout::*;

// ---------------------------------------------------------------- Winograd F(2x2, 3x3) forward
// U = G g G^T (weight transform, host, cached), V = B^T d B (input transform kernel),
// M[p] = V[p] x U[p]^T (16 gemm_tc calls), Y = A^T M A (output transform kernel).

/// Winograd weight transform: returns U^T with layout (16, cin, cout).
pub fn wino_weight_host(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 16 * cin * cout];
    for co in 0..cout {
        for ci in 0..cin {
            let mut g = [[0f32; 3]; 3];
            for ky in 0..3 {
                for kx in 0..3 {
                    g[ky][kx] = w[(co * cin + ci) * 9 + ky * 3 + kx];
                }
            }
            let mut t = [[0f32; 3]; 4];
            for j in 0..3 {
                t[0][j] = g[0][j];
                t[1][j] = 0.5 * (g[0][j] + g[1][j] + g[2][j]);
                t[2][j] = 0.5 * (g[0][j] - g[1][j] + g[2][j]);
                t[3][j] = g[2][j];
            }
            for i in 0..4 {
                let u = [
                    t[i][0],
                    0.5 * (t[i][0] + t[i][1] + t[i][2]),
                    0.5 * (t[i][0] - t[i][1] + t[i][2]),
                    t[i][2],
                ];
                for j in 0..4 {
                    out[((i * 4 + j) * cin + ci) * cout + co] = u[j];
                }
            }
        }
    }
    out
}

pub fn wino_in_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    v: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_IN_PTX)?;
    let func = module.function("wino_in")?;
    let mut p_x = x;
    let mut p_v = v;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_v as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    launch_1d(&func, n * th * tw * cin, &mut params)
}

pub fn wino_out_raw(
    gpu: &Gpu,
    m: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_OUT_PTX)?;
    let func = module.function("wino_out")?;
    let mut p_m = m;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    launch_1d(&func, n * th * tw * cout, &mut params)
}

/// 3x3 stride-1 conv forward via Winograd F(2x2, 3x3) on tf32 tensor cores.
/// `u` is the transformed weight from `wino_weight_host` (16, cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_wino_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    let v = gpu.alloc(16 * ntiles * cin)?;
    let m = gpu.alloc(16 * ntiles * cout)?;
    wino_in_raw(gpu, x, v.ptr(), n, h, wd, cin)?;
    wino_gemm_raw(gpu, v.ptr(), u, m.ptr(), ntiles, cin, cout)?;
    wino_out_raw(gpu, m.ptr(), y, n, h, wd, cout)?;
    bias_add_nhwc_raw(gpu, y, b, n * h * wd * cout, cout)
}

/// Winograd point-wise product for all 16 transform points in one launch:
/// M[p] = V[p] (ntiles x cin) x U[p]^T (cin x cout), p = blockIdx.z.
pub fn wino_gemm_raw(
    gpu: &Gpu,
    v: CUdeviceptr,
    u: CUdeviceptr,
    m: CUdeviceptr,
    ntiles: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_GEMM_PTX)?;
    let func = module.function("wino_gemm")?;
    let mut p_v = v;
    let mut p_u = u;
    let mut p_m = m;
    let mut p_nt: u32 = ntiles as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_v as *mut CUdeviceptr as *mut c_void,
        &mut p_u as *mut CUdeviceptr as *mut c_void,
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_nt as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((ntiles + 31) / 32) as u32, ((cout + 31) / 32) as u32, 16u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Winograd point-wise product with the input transform fused into the A-tile load:
/// reads the NHWC input directly (4 patch values per tile and channel for a given
/// transform point), so V is never materialised. Grid z is the transform point.
#[allow(clippy::too_many_arguments)]
pub fn wino_gemm_fused_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    m: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_GEMM_FUSED_PTX)?;
    let func = module.function("wino_gemm_fused")?;
    let mut p_x = x;
    let mut p_u = u;
    let mut p_m = m;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_u as *mut CUdeviceptr as *mut c_void,
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    func.launch(
        (((ntiles + 31) / 32) as u32, ((cout + 31) / 32) as u32, 16u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv forward via Winograd F(2x2, 3x3) with the input transform fused
/// into the GEMM: fused point-wise product, then the output transform and bias.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_wino_fused_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    let m = gpu.alloc(16 * ntiles * cout)?;
    wino_gemm_fused_raw(gpu, x, u, m.ptr(), n, h, wd, cin, cout)?;
    wino_out_raw(gpu, m.ptr(), y, n, h, wd, cout)?;
    bias_add_nhwc_raw(gpu, y, b, n * h * wd * cout, cout)
}
