//! Convolution kernels on the NHWC device path (fp32): conv3x3, conv1x1, stride-2, group-norm+SiLU and upsampling.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

/// 3x3 conv forward on NHWC tensors: x (n, h, wd, cin) -> y (n, h, wd, cout).
/// `wt` is the transposed weight, shape (9*cin, cout), k = (ky*3 + kx)*cin + ci.
pub fn conv3_nhwc_fwd(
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
    if x.len() != n * h * wd * cin || wt.len() != 9 * cin * cout || b.len() != cout {
        return Err("conv3_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * h * wd * cout)?;
    let module = gpu.module(CONV3_NHWC_FWD_PTX)?;
    let func = module.function("conv3_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    let nbx = (wd + 31) / 32;
    func.launch(
        ((nbx * h * n) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    by.to_vec()
}

/// 3x3 conv input gradient on NHWC tensors. `w` is the model weight, (cout, 9, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * h * wd * cout || w.len() != cout * 9 * cin {
        return Err("conv3_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    let module = gpu.module(CONV3_NHWC_DX_PTX)?;
    let func = module.function("conv3_nhwc_dx")?;
    let mut pdy = bdy.ptr();
    let mut pw = bw.ptr();
    let mut pdx = bdx.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    let nbx = (wd + 31) / 32;
    func.launch(
        ((nbx * h * n) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdx.to_vec()
}

/// 3x3 conv weight gradient on NHWC tensors, returned in the model layout (cout, 9, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || dy.len() != n * h * wd * cout {
        return Err("conv3_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    let module = gpu.module(CONV3_NHWC_DW_PTX)?;
    let func = module.function("conv3_nhwc_dw")?;
    let mut px = bx.ptr();
    let mut pdy = bdy.ptr();
    let mut pdw = bdw.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdw.to_vec()
}

/// 3x3 conv bias gradient: sum of dy over all pixels, per output channel.
pub fn conv3_nhwc_db(
    gpu: &Gpu,
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * h * wd * cout {
        return Err("conv3_nhwc_db: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdb = gpu.alloc(cout)?;
    let module = gpu.module(CONV3_NHWC_DB_PTX)?;
    let func = module.function("conv3_nhwc_db")?;
    let mut pdy = bdy.ptr();
    let mut pdb = bdb.ptr();
    let mut pp: u32 = (n * h * wd) as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdb as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 127) / 128) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    bdb.to_vec()
}

/// Nearest-neighbour 2x upsample on channels-last tensors.
pub fn upsample2x_nhwc(gpu: &Gpu, x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * 4 * h * wd * c;
    if x.len() != n * h * wd * c {
        return Err("upsample2x_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(UPSAMPLE2X_NHWC_PTX)?;
    let func = module.function("upsample2x_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// Upsample backward (2x2 block sum) on channels-last tensors.
pub fn upsample2x_bwd_nhwc(gpu: &Gpu, dy: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * h * wd * c;
    if dy.len() != 4 * total {
        return Err("upsample2x_bwd_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, dy)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(UPSAMPLE2X_BWD_NHWC_PTX)?;
    let func = module.function("upsample2x_bwd_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// 1x1 conv forward on channels-last tensors: (P, cin) x wt(cin, cout) + b.
pub fn conv1x1_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != p * cin || wt.len() != cin * cout || b.len() != cout {
        return Err("conv1x1_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(p * cout)?;
    let module = gpu.module(CONV1X1_NHWC_FWD_PTX)?;
    let func = module.function("conv1x1_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// 1x1 conv input gradient: dx = dy (P, cout) x w (cout, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != p * cout || w.len() != cout * cin {
        return Err("conv1x1_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(p * cin)?;
    let module = gpu.module(CONV1X1_NHWC_DX_PTX)?;
    let func = module.function("conv1x1_nhwc_dx")?;
    let mut pdy = bdy.ptr();
    let mut pw = bw.ptr();
    let mut pdx = bdx.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)?;
    bdx.to_vec()
}

/// 1x1 conv weight gradient: dw (cout, cin) = dy^T x.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != p * cin || dy.len() != p * cout {
        return Err("conv1x1_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * cin)?;
    let module = gpu.module(CONV1X1_NHWC_DW_PTX)?;
    let func = module.function("conv1x1_nhwc_dw")?;
    let mut px = bx.ptr();
    let mut pdy = bdy.ptr();
    let mut pdw = bdw.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdw.to_vec()
}

/// Fused GroupNorm + SiLU forward on channels-last tensors.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    hw: usize,
    groups: usize,
    eps: f32,
    silu: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * hw * c || gamma.len() != c || beta.len() != c || c % groups != 0 {
        return Err("gn_silu_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = gpu.alloc(x.len())?;
    let bm = gpu.alloc(n * groups)?;
    let br = gpu.alloc(n * groups)?;
    let module = gpu.module(GN_SILU_NHWC_FWD_PTX)?;
    let func = module.function("gn_silu_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pg = bg.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pm = bm.ptr();
    let mut pr = br.ptr();
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut psilu: u32 = silu as u32;
    let mut params: [*mut c_void; 11] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut psilu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((by.to_vec()?, bm.to_vec()?, br.to_vec()?))
}

/// Fused GroupNorm + SiLU backward on channels-last tensors. dgamma/dbeta accumulate.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    hw: usize,
    groups: usize,
    silu: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != n * hw * c || x.len() != dy.len() || gamma.len() != c || beta.len() != c {
        return Err("gn_silu_nhwc_bwd: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bbeta = Buffer::from_slice(gpu, beta)?;
    let bm = Buffer::from_slice(gpu, mean)?;
    let br = Buffer::from_slice(gpu, rstd)?;
    let bdx = gpu.alloc(x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;
    let module = gpu.module(GN_SILU_NHWC_BWD_PTX)?;
    let func = module.function("gn_silu_nhwc_bwd")?;
    let mut pdy = bdy.ptr();
    let mut px = bx.ptr();
    let mut pg = bg.ptr();
    let mut pm = bm.ptr();
    let mut pr = br.ptr();
    let mut pdx = bdx.ptr();
    let mut pdg = bdg.ptr();
    let mut pdb = bdb.ptr();
    let mut pbeta = bbeta.ptr();
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pgroups: u32 = groups as u32;
    let mut psilu: u32 = silu as u32;
    let mut params: [*mut c_void; 13] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pdg as *mut CUdeviceptr as *mut c_void,
        &mut pdb as *mut CUdeviceptr as *mut c_void,
        &mut pbeta as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut psilu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}

// ---------------------------------------------------------------- NHWC raw launchers

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_raw(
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
    let module = gpu.module(CONV3_NHWC_FWD_PTX)?;
    let func = module.function("conv3_nhwc_fwd")?;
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
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx_raw(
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
    let module = gpu.module(CONV3_NHWC_DX_PTX)?;
    let func = module.function("conv3_nhwc_dx")?;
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
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw_raw(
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
    let module = gpu.module(CONV3_NHWC_DW_PTX)?;
    let func = module.function("conv3_nhwc_dw")?;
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
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_db_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    db: CUdeviceptr,
    pixels: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DB_PTX)?;
    let func = module.function("conv3_nhwc_db")?;
    let mut p_dy = dy;
    let mut p_db = db;
    let mut p_pixels: u32 = pixels as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut p_pixels as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 127) / 128) as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd_raw(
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
    let module = gpu.module(CONV3X3_S2_NHWC_FWD_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_fwd")?;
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
    func.launch((((((wd / 2) + 31) / 32) * (h / 2) * n) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx_raw(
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
    let module = gpu.module(CONV3X3_S2_NHWC_DX_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dx")?;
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
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw_raw(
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
    let module = gpu.module(CONV3X3_S2_NHWC_DW_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dw")?;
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
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_FWD_PTX)?;
    let func = module.function("conv1x1_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dx_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_DX_PTX)?;
    let func = module.function("conv1x1_nhwc_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_DW_PTX)?;
    let func = module.function("conv1x1_nhwc_dw")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    c: usize,
    hw: usize,
    groups: usize,
    eps: f32,
    silu: bool,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_NHWC_FWD_PTX)?;
    let func = module.function("gn_silu_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_gamma = gamma;
    let mut p_beta = beta;
    let mut p_y = y;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_groups: u32 = groups as u32;
    let mut p_eps: f32 = eps;
    let mut p_silu: u32 = silu as u32;
    let mut params: [*mut c_void; 11] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_gamma as *mut CUdeviceptr as *mut c_void,
        &mut p_beta as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_groups as *mut u32 as *mut c_void,
        &mut p_eps as *mut f32 as *mut c_void,
        &mut p_silu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    beta: CUdeviceptr,
    c: usize,
    hw: usize,
    groups: usize,
    silu: bool,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_NHWC_BWD_PTX)?;
    let func = module.function("gn_silu_nhwc_bwd")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_gamma = gamma;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut p_dgamma = dgamma;
    let mut p_dbeta = dbeta;
    let mut p_beta = beta;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_groups: u32 = groups as u32;
    let mut p_silu: u32 = silu as u32;
    let mut params: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_gamma as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_dgamma as *mut CUdeviceptr as *mut c_void,
        &mut p_dbeta as *mut CUdeviceptr as *mut c_void,
        &mut p_beta as *mut CUdeviceptr as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_groups as *mut u32 as *mut c_void,
        &mut p_silu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn upsample2x_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_NHWC_PTX)?;
    let func = module.function("upsample2x_nhwc")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn upsample2x_nhwc_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    total: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_BWD_NHWC_PTX)?;
    let func = module.function("upsample2x_bwd_nhwc")?;
    let mut p_dy = dy;
    let mut p_dx = dx;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// Stride-2 3x3 conv forward on channels-last tensors; `wt` is the transposed weight (9*cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd(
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
    if x.len() != n * h * wd * cin || wt.len() != 9 * cin * cout || b.len() != cout {
        return Err("conv3x3_s2_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * (h / 2) * (wd / 2) * cout)?;
    conv3x3_s2_nhwc_fwd_raw(gpu, bx.ptr(), bw.ptr(), bb.ptr(), by.ptr(), n, h, wd, cin, cout)?;
    by.to_vec()
}

/// Stride-2 3x3 conv input gradient on channels-last tensors; `w` is (cout, cin, 3, 3).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * (h / 2) * (wd / 2) * cout || w.len() != cout * 9 * cin {
        return Err("conv3x3_s2_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    conv3x3_s2_nhwc_dx_raw(gpu, bdy.ptr(), bw.ptr(), bdx.ptr(), n, h, wd, cin, cout)?;
    bdx.to_vec()
}

/// Stride-2 3x3 conv weight gradient, returned in the model layout (cout, cin, 3, 3).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || dy.len() != n * (h / 2) * (wd / 2) * cout {
        return Err("conv3x3_s2_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    conv3x3_s2_nhwc_dw_raw(gpu, bx.ptr(), bdy.ptr(), bdw.ptr(), n, h, wd, cin, cout)?;
    bdw.to_vec()
}

/// 3x3 conv backward on channels-last tensors: dX, dW (model layout) and dB in one call.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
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
    conv3_nhwc_dx_raw(gpu, dy, w, dx, n, h, wd, cin, cout)?;
    conv3_nhwc_dw_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)
}

/// 1x1 conv backward on channels-last tensors: dX, dW (model layout) and dB in one call.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_bwd_raw(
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
    conv1x1_nhwc_dx_raw(gpu, dy, w, dx, p, cin, cout)?;
    conv1x1_nhwc_dw_raw(gpu, x, dy, dw, p, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, p, cout)
}

/// Stride-2 3x3 conv backward on channels-last tensors: dX, dW (model layout) and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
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
    conv3x3_s2_nhwc_dx_raw(gpu, dy, w, dx, n, h, wd, cin, cout)?;
    conv3x3_s2_nhwc_dw_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * (h / 2) * (wd / 2), cout)
}
