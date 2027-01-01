//! f16 tensor-core convolution variants (m16n8k16, f32 accumulate).

use std::ffi::c_void;
use crate::gpu::{CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::conv_nhwc::*;

/// 3x3 stride-1 conv forward on f16 tensor cores (m16n8k16, f32 accumulate).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_f16_raw(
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
    let module = gpu.module(CONV3_NHWC_FWD_F16_PTX)?;
    let func = module.function("conv3_nhwc_fwd_f16")?;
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

/// 3x3 stride-1 conv input gradient on f16 tensor cores; `w` is the (9, cout, cin) layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx_f16_raw(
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
    let module = gpu.module(CONV3_NHWC_DX_F16_PTX)?;
    let func = module.function("conv3_nhwc_dx_f16")?;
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

/// 3x3 stride-1 conv weight gradient on f16 tensor cores; output is the model layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw_f16_raw(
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
    let module = gpu.module(CONV3_NHWC_DW_F16_PTX)?;
    let func = module.function("conv3_nhwc_dw_f16")?;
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

/// 3x3 stride-1 conv backward on f16 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_f16_raw(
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
    conv3_nhwc_dx_f16_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    conv3_nhwc_dw_f16_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)
}
