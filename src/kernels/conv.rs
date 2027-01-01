//! Convolution kernels on the NCHW host path: conv2d, conv1x1, conv3x3 stride-2, upsampling and im2col/col2im.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;
use crate::kernels::elementwise::*;
use crate::kernels::gemm::*;
use crate::kernels::norm::*;
use crate::kernels::layout::*;

/// 3x3 convolution forward. Returns y with shape (n, oc, h, wd).
pub fn conv2d_fwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> Result<Vec<f32>, String> {
    let total = n * oc * h * wd;
    if x.len() != n * c * h * wd || w.len() != oc * c * 9 || b.len() != oc {
        return Err("conv2d_fwd: bad shapes".to_string());
    }
    if total == 0 {
        return Ok(Vec::new());
    }

    let dx = Buffer::from_slice(gpu, x)?;
    let dw = Buffer::from_slice(gpu, w)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dy = Buffer::zeros(gpu, total)?;

    let module = gpu.module(CONV_FWD_PTX)?;
    let func = module.function("conv_fwd")?;

    let mut px: CUdeviceptr = dx.ptr();
    let mut pw: CUdeviceptr = dw.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut py: CUdeviceptr = dy.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = oc as u32;

    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];

    launch_1d(&func, total, &mut params)?;
    dy.to_vec()
}

/// 3x3 convolution backward. Given x, w and dY returns (dX, dW, dB).
pub fn conv2d_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || w.len() != oc * c * 9 || dy.len() != n * oc * h * wd {
        return Err("conv2d_bwd: bad shapes".to_string());
    }

    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * c * h * wd)?;
    let bdw = Buffer::zeros(gpu, oc * c * 9)?;
    let bdb = Buffer::zeros(gpu, oc)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = oc as u32;

    // dX
    let m_dx = gpu.module(CONV_BWD_INPUT_PTX)?;
    let f_dx = m_dx.function("conv_bwd_input")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * c * h * wd, &mut params_dx)?;

    // dW
    let m_dw = gpu.module(CONV_BWD_WEIGHT_PTX)?;
    let f_dw = m_dw.function("conv_bwd_weight")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, oc * c * 9, &mut params_dw)?;

    // dB
    let m_db = gpu.module(CONV_BWD_BIAS_PTX)?;
    let f_db = m_db.function("conv_bwd_bias")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, oc, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}

/// 1x1 convolution (NCHW): y[b, oc, i] = sum_ic w[oc, ic] * x[b, ic, i] + b[oc].
pub fn conv1x1(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let total = n * cout * hw;
    if x.len() != n * cin * hw || w.len() != cout * cin || b.len() != cout {
        return Err("conv1x1: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(CONV1X1_PTX)?;
    let func = module.function("conv1x1")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pw: CUdeviceptr = bw.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// 3x3 convolution, stride 2, padding 1. Output is (h/2, wd/2).
pub fn conv3x3_s2(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let total = n * cout * (h / 2) * (wd / 2);
    if x.len() != n * cin * h * wd || w.len() != cout * cin * 9 || b.len() != cout {
        return Err("conv3x3_s2: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(CONV3X3_S2_PTX)?;
    let func = module.function("conv3x3_s2")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pw: CUdeviceptr = bw.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// Nearest-neighbour 2x upsample of an NCHW tensor.
pub fn upsample2x(gpu: &Gpu, x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * c * 4 * h * wd;
    if x.len() != n * c * h * wd {
        return Err("upsample2x: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(UPSAMPLE2X_PTX)?;
    let func = module.function("upsample2x")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// 1x1 conv backward: returns (dX, dW, dB) for y = conv1x1(x, w, b).
pub fn conv1x1_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * cin * hw || dy.len() != n * cout * hw || w.len() != cout * cin {
        return Err("conv1x1_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * cin * hw)?;
    let bdw = Buffer::zeros(gpu, cout * cin)?;
    let bdb = Buffer::zeros(gpu, cout)?;

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV1X1_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv1x1_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 7] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * hw, &mut params_dx)?;

    let m_dw = gpu.module(CONV1X1_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv1x1_bwd_w")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin, &mut params_dw)?;

    let m_db = gpu.module(CONV1X1_BWD_B_PTX)?;
    let f_db = m_db.function("conv1x1_bwd_b")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}

/// 3x3 stride-2 conv backward: returns (dX, dW, dB).
pub fn conv3x3_s2_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let hout = h / 2;
    let wout = wd / 2;
    if x.len() != n * cin * h * wd || dy.len() != n * cout * hout * wout || w.len() != cout * cin * 9 {
        return Err("conv3x3_s2_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * cin * h * wd)?;
    let bdw = Buffer::zeros(gpu, cout * cin * 9)?;
    let bdb = Buffer::zeros(gpu, cout)?;

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut phout: u32 = hout as u32;
    let mut pwout: u32 = wout as u32;

    let m_dx = gpu.module(CONV3X3_S2_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv3x3_s2_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cout * hout * wout, &mut params_dx)?;

    let m_dw = gpu.module(CONV3X3_S2_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv3x3_s2_bwd_w")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV3X3_S2_BWD_B_PTX)?;
    let f_db = m_db.function("conv3x3_s2_bwd_b")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phout as *mut u32 as *mut c_void,
        &mut pwout as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}

/// Nearest-neighbour 2x upsample backward: sums each 2x2 block.
pub fn upsample2x_bwd(
    gpu: &Gpu,
    dy: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * c * 4 * h * wd {
        return Err("upsample2x_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * c * h * wd)?;
    let module = gpu.module(UPSAMPLE2X_BWD_PTX)?;
    let func = module.function("upsample2x_bwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pdx: CUdeviceptr = bdx.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)?;
    bdx.to_vec()
}

/// im2col for a 3x3, stride 1, padding 1 conv: returns the (cin*9, h*wd) matrix
/// for one batch element, laid out row-major as [k][p] with k = ic*9 + ky*3 + kx.
pub fn im2col(gpu: &Gpu, x: &[f32], cin: usize, h: usize, wd: usize, batch: usize) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    let n_batches = x.len() / (cin * hw);
    if batch >= n_batches {
        return Err("im2col: batch out of range".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bcol = Buffer::zeros(gpu, k * hw)?;
    let module = gpu.module(IM2COL_PTX)?;
    let func = module.function("im2col")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pc: CUdeviceptr = bcol.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, k * hw, &mut params)?;
    bcol.to_vec()
}

/// im2col transposed: the same (cin*9, h*wd) matrix but laid out [p][k],
/// which is what the dW GEMM wants as its right operand.
pub fn im2col_t(gpu: &Gpu, x: &[f32], cin: usize, h: usize, wd: usize, batch: usize) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    if batch >= x.len() / (cin * hw) {
        return Err("im2col_t: batch out of range".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bcol = Buffer::zeros(gpu, k * hw)?;
    let module = gpu.module(IM2COL_T_PTX)?;
    let func = module.function("im2col_t")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pc: CUdeviceptr = bcol.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, k * hw, &mut params)?;
    bcol.to_vec()
}

/// col2im: gather dcol (cin*9, h*wd) back into dx (n, cin, h, wd) for one batch element.
pub fn col2im(
    gpu: &Gpu,
    dcol: &[f32],
    dx: &mut [f32],
    cin: usize,
    h: usize,
    wd: usize,
    batch: usize,
) -> Result<(), String> {
    let hw = h * wd;
    let n = dx.len() / (cin * hw);
    if dcol.len() != cin * 9 * hw || batch >= n {
        return Err("col2im: bad shapes".to_string());
    }
    let bdc = Buffer::from_slice(gpu, dcol)?;
    let bdx = Buffer::from_slice(gpu, dx)?;
    let module = gpu.module(COL2IM_PTX)?;
    let func = module.function("col2im")?;
    let mut pd: CUdeviceptr = bdc.ptr();
    let mut px: CUdeviceptr = bdx.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * hw, &mut params)?;
    dx.copy_from_slice(&bdx.to_vec()?);
    Ok(())
}

pub fn im2col_raw(gpu: &Gpu, x: CUdeviceptr, col: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(IM2COL_PTX)?;
    let func = module.function("im2col")?;
    let mut px = x;
    let mut pc = col;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * 9 * h * wd, &mut params)
}

pub fn im2col_t_raw(gpu: &Gpu, x: CUdeviceptr, col: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(IM2COL_T_PTX)?;
    let func = module.function("im2col_t")?;
    let mut px = x;
    let mut pc = col;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * 9 * h * wd, &mut params)
}

pub fn col2im_raw(gpu: &Gpu, dcol: CUdeviceptr, dx: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(COL2IM_PTX)?;
    let func = module.function("col2im")?;
    let mut pd = dcol;
    let mut px = dx;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * h * wd, &mut params)
}

/// 3x3 conv forward on tensor cores, device-side: x, w and b are uploaded once, the
/// im2col matrix never leaves the GPU, the result comes back once.
pub fn conv2d_fwd_tc(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    if x.len() != n * cin * hw || w.len() != cout * k || b.len() != cout {
        return Err("conv2d_fwd_tc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, n * cout * hw)?;
    let bcol = gpu.alloc(k * hw)?;
    for bi in 0..n {
        im2col_raw(gpu, bx.ptr(), bcol.ptr(), cin, h, wd, bi)?;
        let c_off = by.ptr() + (bi * cout * hw * 4) as CUdeviceptr;
        gemm_tc_raw(gpu, bw.ptr(), bcol.ptr(), c_off, cout, hw, k)?;
    }
    bias_add_raw(gpu, by.ptr(), bb.ptr(), n, cout, hw)?;
    by.to_vec()
}

/// 3x3 conv backward on tensor cores, device-side: returns (dX, dW, dB).
pub fn conv2d_bwd_tc(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let hw = h * wd;
    let k = cin * 9;
    if x.len() != n * cin * hw || w.len() != cout * k || dy.len() != n * cout * hw {
        return Err("conv2d_bwd_tc: bad shapes".to_string());
    }
    let mut wt = vec![0f32; k * cout];
    for oc in 0..cout {
        for kk in 0..k {
            wt[kk * cout + oc] = w[oc * k + kk];
        }
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bwt = Buffer::from_slice(gpu, &wt)?;
    let bdx = Buffer::zeros(gpu, n * cin * hw)?;
    let bcolt = gpu.alloc(k * hw)?;
    let bdcol = gpu.alloc(k * hw)?;
    let bdw = gpu.alloc(cout * k)?;

    let mut dw = vec![0f32; cout * k];
    let mut db = vec![0f32; cout];
    for bi in 0..n {
        let dy_off = bdy.ptr() + (bi * cout * hw * 4) as CUdeviceptr;
        im2col_t_raw(gpu, bx.ptr(), bcolt.ptr(), cin, h, wd, bi)?;
        gemm_tc_raw(gpu, dy_off, bcolt.ptr(), bdw.ptr(), cout, k, hw)?;
        let dw_b = bdw.to_vec()?;
        for i in 0..dw.len() {
            dw[i] += dw_b[i];
        }
        let dy_b = &dy[bi * cout * hw..(bi + 1) * cout * hw];
        for oc in 0..cout {
            let mut s = 0f32;
            for p in 0..hw {
                s += dy_b[oc * hw + p];
            }
            db[oc] += s;
        }
        gemm_tc_raw(gpu, bwt.ptr(), dy_off, bdcol.ptr(), k, hw, cout)?;
        col2im_raw(gpu, bdcol.ptr(), bdx.ptr(), cin, h, wd, bi)?;
    }
    Ok((bdx.to_vec()?, dw, db))
}

/// 3x3 conv forward between device buffers (tc = tensor-core path).
#[allow(clippy::too_many_arguments)]
pub fn conv3_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        let hw = h * wd;
        let k = cin * 9;
        let bcol = gpu.alloc(k * hw)?;
        for bi in 0..n {
            im2col_raw(gpu, x, bcol.ptr(), cin, h, wd, bi)?;
            let c_off = y + (bi * cout * hw * 4) as CUdeviceptr;
            gemm_tc_raw(gpu, w, bcol.ptr(), c_off, cout, hw, k)?;
        }
        return bias_add_raw(gpu, y, b, n, cout, hw);
    }
    let module = gpu.module(CONV_FWD_PTX)?;
    let func = module.function("conv_fwd")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * h * wd, &mut params)
}

/// 3x3 conv backward between device buffers: dx, dw and db are written in place
/// (dw and db must start at zero when tc is true).
#[allow(clippy::too_many_arguments)]
pub fn conv3_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        let hw = h * wd;
        let k = cin * 9;
        let bwt = gpu.alloc(k * cout)?;
        transpose_raw(gpu, w, bwt.ptr(), cout, k)?;
        let bcolt = gpu.alloc(k * hw)?;
        let bdcol = gpu.alloc(k * hw)?;
        let bdw = gpu.alloc(cout * k)?;
        for bi in 0..n {
            let dy_off = dy + (bi * cout * hw * 4) as CUdeviceptr;
            im2col_t_raw(gpu, x, bcolt.ptr(), cin, h, wd, bi)?;
            gemm_tc_raw(gpu, dy_off, bcolt.ptr(), bdw.ptr(), cout, k, hw)?;
            add_f32_raw(gpu, dw, bdw.ptr(), dw, cout * k)?;
            gemm_tc_raw(gpu, bwt.ptr(), dy_off, bdcol.ptr(), k, hw, cout)?;
            col2im_raw(gpu, bdcol.ptr(), dx, cin, h, wd, bi)?;
        }
        return sum_ch_raw(gpu, dy, db, n, cout, hw);
    }

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV_BWD_INPUT_PTX)?;
    let f_dx = m_dx.function("conv_bwd_input")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * h * wd, &mut params_dx)?;

    let m_dw = gpu.module(CONV_BWD_WEIGHT_PTX)?;
    let f_dw = m_dw.function("conv_bwd_weight")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV_BWD_BIAS_PTX)?;
    let f_db = m_db.function("conv_bwd_bias")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}

/// 1x1 conv forward between device buffers.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_PTX)?;
    let func = module.function("conv1x1")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * hw, &mut params)
}

/// 1x1 conv backward between device buffers.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV1X1_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv1x1_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 7] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * hw, &mut params_dx)?;

    let m_dw = gpu.module(CONV1X1_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv1x1_bwd_w")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin, &mut params_dw)?;

    let m_db = gpu.module(CONV1X1_BWD_B_PTX)?;
    let f_db = m_db.function("conv1x1_bwd_b")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}

/// Stride-2 3x3 conv forward between device buffers (output is h/2 x wd/2).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_PTX)?;
    let func = module.function("conv3x3_s2")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * (h / 2) * (wd / 2), &mut params)
}

/// Stride-2 3x3 conv backward between device buffers (dx, dw, db written in place;
/// dx must start at zero because the dx kernel scatters with atomics).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let hout = h / 2;
    let wout = wd / 2;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut phout: u32 = hout as u32;
    let mut pwout: u32 = wout as u32;

    let m_dx = gpu.module(CONV3X3_S2_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv3x3_s2_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cout * hout * wout, &mut params_dx)?;

    let m_dw = gpu.module(CONV3X3_S2_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv3x3_s2_bwd_w")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV3X3_S2_BWD_B_PTX)?;
    let f_db = m_db.function("conv3x3_s2_bwd_b")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phout as *mut u32 as *mut c_void,
        &mut pwout as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}

/// Nearest-neighbour 2x upsample between device buffers.
pub fn upsample2x_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_PTX)?;
    let func = module.function("upsample2x")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * 4 * h * wd, &mut params)
}

/// Upsample backward (2x2 block sum) between device buffers.
pub fn upsample2x_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_BWD_PTX)?;
    let func = module.function("upsample2x_bwd")?;
    let mut px = dy;
    let mut pdx = dx;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}
