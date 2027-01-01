//! Tensor-core (tf32 / mma.sync) convolution variants, including the double-buffered cp.async forward.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;
use crate::kernels::gemm::*;
use crate::kernels::layout::*;
use crate::kernels::conv_nhwc::*;

/// 3x3 conv forward on NHWC tensors, tf32 tensor cores (mma.sync.m16n8k8).
/// `wt` is the transposed weight (9*cin, cout).
pub fn conv3_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_TC_PTX)?;
    let func = module.function("conv3_nhwc_fwd_tc")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv forward (tf32 tensor cores) with the residual add fused into the
/// epilogue: `y = conv(x) + bias + res`.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_tc_res_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    res: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_TC_RES_PTX)?;
    let func = module.function("conv3_nhwc_fwd_tc_res")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_res = res;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 10] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_res as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv input gradient on NHWC tensors, tf32 tensor cores.
/// `wdx` is the weight in the (9, cout, cin) layout (see `transpose_conv_weight_dx`).
pub fn conv3_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    wdx: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DX_TC_PTX)?;
    let func = module.function("conv3_nhwc_dx_tc")?;
    let mut p_dy = dy;
    let mut p_w = wdx;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv weight gradient on NHWC tensors, tf32 tensor cores; output is the model layout.
pub fn conv3_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DW_TC_PTX)?;
    let func = module.function("conv3_nhwc_dw_tc")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv weight gradient on tf32 tensor cores, split over the pixel dimension: the grid
/// is (ceil(cout/32), ceil(cin/32), 9 * nsplit) and every block accumulates its partial into
/// `dw` with atomics, so `dw` must start at zero. The unsplit kernel launches only
/// 9 * ceil(cout/32) * ceil(cin/32) blocks (36 for 64->64), which starves the 14 SMs.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw_tc_split_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    nsplit: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DW_TC_SPLIT_PTX)?;
    let func = module.function("conv3_nhwc_dw_tc_split")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_db = db;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut p_ns: u32 = nsplit as u32;
    let mut params: [*mut c_void; 10] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
        &mut p_ns as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9 * nsplit as u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv backward with tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3_nhwc_dx_tc_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    // split the pixel loop until the grid is wide enough for the SMs
    let base = ((cout + 31) / 32) * ((cin + 31) / 32) * 9;
    let tiles = ((n * h * wd) / 32).max(1);
    let nsplit = ((128 + base - 1) / base).clamp(1, 16).min(tiles);
    if nsplit > 1 {
        // the split kernel also produces the bias gradient, so the db launch goes away
        conv3_nhwc_dw_tc_split_raw(gpu, x, dy, dw, db, n, h, wd, cin, cout, nsplit)?;
    } else {
        conv3_nhwc_dw_tc_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
        conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)?;
    }
    Ok(())
}

/// Host-level tf32 3x3 conv forward on NHWC tensors (for tests).
pub fn conv3_nhwc_fwd_tc(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * h * wd * cout)?;
    conv3_nhwc_fwd_tc_raw(gpu, bx.ptr(), bw.ptr(), bb.ptr(), by.ptr(), n, h, wd, cin, cout)?;
    by.to_vec()
}

/// Host-level tf32 3x3 conv dX on NHWC tensors (for tests).
pub fn conv3_nhwc_dx_tc(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bdy = Buffer::from_slice(gpu, dy)?;
    let wdx = transpose_conv_weight_dx(w, cin, cout);
    let bw = Buffer::from_slice(gpu, &wdx)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    conv3_nhwc_dx_tc_raw(gpu, bdy.ptr(), bw.ptr(), bdx.ptr(), n, h, wd, cin, cout)?;
    bdx.to_vec()
}

/// Host-level tf32 3x3 conv dW on NHWC tensors (for tests).
pub fn conv3_nhwc_dw_tc(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    conv3_nhwc_dw_tc_raw(gpu, bx.ptr(), bdy.ptr(), bdw.ptr(), n, h, wd, cin, cout)?;
    bdw.to_vec()
}

// ---------------------------------------------------------------- 1x1 conv on tensor cores
// A 1x1 conv in NHWC is a plain GEMM over the pixels, so the tested gemm_tc kernel does it.

/// 1x1 conv forward with tf32 tensor cores: y = x (P x cin) x wt (cin x cout) + b.
pub fn conv1x1_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    gemm_tc_raw(gpu, x, wt, y, p, cout, cin)?;
    bias_add_nhwc_raw(gpu, y, b, p * cout, cout)
}

/// 1x1 conv input gradient with tf32 tensor cores: dx = dy (P x cout) x w (cout x cin).
pub fn conv1x1_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    gemm_tc_raw(gpu, dy, w, dx, p, cin, cout)
}

/// 1x1 conv weight gradient with tf32 tensor cores: dw = dy^T x (cout x cin).
pub fn conv1x1_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let dyt = gpu.alloc(cout * p)?;
    transpose_raw(gpu, dy, dyt.ptr(), p, cout)?;
    // split the k (pixel) loop until the grid is wide enough for the SMs
    let base = ((cin + 31) / 32) * ((cout + 31) / 32);
    let chunks = (p / 32).max(1);
    let nsplit = ((128 + base - 1) / base).clamp(1, 16).min(chunks);
    if nsplit > 1 {
        gemm_tc_split_raw(gpu, dyt.ptr(), x, dw, cout, cin, p, nsplit)
    } else {
        gemm_tc_raw(gpu, dyt.ptr(), x, dw, cout, cin, p)
    }
}

/// 1x1 conv backward with tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv1x1_nhwc_dx_tc_raw(gpu, dy, w, dx, p, cin, cout)?;
    conv1x1_nhwc_dw_tc_raw(gpu, x, dy, dw, p, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, p, cout)
}

/// Stride-2 3x3 conv forward on tf32 tensor cores; `wt` is (9*cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_FWD_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_fwd_tc")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let ho = h / 2;
    let wo = wd / 2;
    let p = n * ho * wo;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv input gradient on tf32 tensor cores; `wdx` is (9, cout, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DX_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dx_tc")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv weight gradient on tf32 tensor cores; output is the model layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DW_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dw_tc")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv backward on tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3x3_s2_nhwc_dx_tc_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    conv3x3_s2_nhwc_dw_tc_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * (h / 2) * (wd / 2), cout)
}

/// Device-side weight transposes for the trainer: same layouts as
/// `transpose_conv_weight` / `transpose_conv_weight_dx` / `transpose_conv1x1_weight`
/// but reading the weight straight from a device buffer (no host round trip).
#[allow(clippy::too_many_arguments)]
fn wt_dev_raw(
    gpu: &Gpu,
    ptx: &str,
    entry: &str,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
    total: usize,
) -> Result<(), String> {
    let module = gpu.module(ptx)?;
    let func = module.function(entry)?;
    let mut p_src = src;
    let mut p_dst = dst;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_src as *mut CUdeviceptr as *mut c_void,
        &mut p_dst as *mut CUdeviceptr as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)
}

/// w (cout, cin, 3, 3) -> (9*cin, cout), on device.
pub fn wt_conv3_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_conv3_dev", src, dst, cin, cout, 9 * cin * cout)
}

/// w (cout, cin, 3, 3) -> (9, cout, cin), on device.
pub fn wt_dx3_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_dx3_dev", src, dst, cin, cout, 9 * cin * cout)
}

/// w (cout, cin) -> (cin, cout), on device.
pub fn wt_1x1_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_1x1_dev", src, dst, cin, cout, cin * cout)
}

/// 3x3 stride-1 conv forward, tf32 tensor cores, **double-buffered**: the shared tiles are
/// 2 x 1056 floats and each k-chunk is prefetched with `cp.async` into the other buffer
/// while the current one is consumed by the mma loop.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_tc_db_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_TC_DB_PTX)?;
    let func = module.function("conv3_nhwc_fwd_tc_db")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}
