//! Group-norm, group-norm+SiLU and the channel-reduction helpers that go with them.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

/// GroupNorm forward. x: (n, c, h, wd), gamma/beta: (c), `groups` divides c.
/// Returns (y, mean, rstd) with mean/rstd of shape (n * groups).
pub fn group_norm_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || gamma.len() != c || beta.len() != c {
        return Err("group_norm_fwd: bad shapes".to_string());
    }
    if c % groups != 0 {
        return Err("group_norm_fwd: groups must divide channels".to_string());
    }
    let ng = n * groups;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let bmean = Buffer::zeros(gpu, ng)?;
    let brstd = Buffer::zeros(gpu, ng)?;

    let module = gpu.module(GN_FWD_PTX)?;
    let func = module.function("gn_fwd")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pm: CUdeviceptr = bmean.ptr();
    let mut pr: CUdeviceptr = brstd.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;

    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];

    func.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params)?;

    Ok((by.to_vec()?, bmean.to_vec()?, brstd.to_vec()?))
}

/// GroupNorm backward: given dy, x, gamma and the saved mean/rstd returns (dx, dgamma, dbeta).
pub fn group_norm_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != x.len() || x.len() != n * c * h * wd || gamma.len() != c {
        return Err("group_norm_bwd: bad shapes".to_string());
    }
    let ng = n * groups;
    if mean.len() != ng || rstd.len() != ng {
        return Err("group_norm_bwd: mean/rstd length must be n*groups".to_string());
    }

    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bmean = Buffer::from_slice(gpu, mean)?;
    let brstd = Buffer::from_slice(gpu, rstd)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    // dX
    let m_dx = gpu.module(GN_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_g: CUdeviceptr = bg.ptr();
    let mut p_mean: CUdeviceptr = bmean.ptr();
    let mut p_rstd: CUdeviceptr = brstd.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    // dgamma, dbeta
    let m_p = gpu.module(GN_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_bwd_params")?;
    let mut p_dg: CUdeviceptr = bdg.ptr();
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_p: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)?;

    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}

/// GroupNorm followed by SiLU in one kernel: y = silu(gamma * xhat + beta).
pub fn group_norm_silu_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || gamma.len() != c || beta.len() != c {
        return Err("group_norm_silu_fwd: bad shapes".to_string());
    }
    let ng = n * groups;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let bmean = Buffer::zeros(gpu, ng)?;
    let brstd = Buffer::zeros(gpu, ng)?;
    let module = gpu.module(GN_SILU_FWD_PTX)?;
    let func = module.function("gn_silu_fwd")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pm: CUdeviceptr = bmean.ptr();
    let mut pr: CUdeviceptr = brstd.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;

    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((by.to_vec()?, bmean.to_vec()?, brstd.to_vec()?))
}

/// Backward of `group_norm_silu_fwd`: dy is dL/d(silu(gn(x))); returns (dx, dgamma, dbeta).
pub fn group_norm_silu_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != x.len() || gamma.len() != c || beta.len() != c {
        return Err("group_norm_silu_bwd: bad shapes".to_string());
    }
    let ng = n * groups;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let bmean = Buffer::from_slice(gpu, mean)?;
    let brstd = Buffer::from_slice(gpu, rstd)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_SILU_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_silu_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_g: CUdeviceptr = bg.ptr();
    let mut p_b: CUdeviceptr = bb.ptr();
    let mut p_mean: CUdeviceptr = bmean.ptr();
    let mut p_rstd: CUdeviceptr = brstd.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 12] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_SILU_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_silu_bwd_params")?;
    let mut p_dg: CUdeviceptr = bdg.ptr();
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_p: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)?;

    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}

/// y[b, c, i] += bias[c], in place on a device buffer.
pub fn bias_add_raw(gpu: &Gpu, y: CUdeviceptr, bias: CUdeviceptr, n: usize, c: usize, hw: usize) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_PTX)?;
    let func = module.function("bias_add")?;
    let mut py = y;
    let mut pb = bias;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * hw, &mut params)
}

/// out[c] = sum over (n, hw) of x[n][c][hw].
pub fn sum_ch_raw(gpu: &Gpu, x: CUdeviceptr, out: CUdeviceptr, n: usize, c: usize, hw: usize) -> Result<(), String> {
    let module = gpu.module(SUM_CH_PTX)?;
    let func = module.function("sum_ch")?;
    let mut px = x;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, c, &mut params)
}

/// GroupNorm+SiLU forward into device buffers: y, mean and rstd are written in place.
pub fn gn_silu_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_FWD_PTX)?;
    let func = module.function("gn_silu_fwd")?;
    let mut px = x;
    let mut pg = gamma;
    let mut pb = beta;
    let mut py = y;
    let mut pm = mean;
    let mut pr = rstd;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// GroupNorm+SiLU backward into device buffers: dx, dgamma and dbeta are written in place.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_SILU_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_silu_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_g = gamma;
    let mut p_b = beta;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 12] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_SILU_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_silu_bwd_params")?;
    let mut p_dg = dgamma;
    let mut p_db = dbeta;
    let mut params_p: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)
}

/// GroupNorm forward into device buffers.
#[allow(clippy::too_many_arguments)]
pub fn gn_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(), String> {
    let module = gpu.module(GN_FWD_PTX)?;
    let func = module.function("gn_fwd")?;
    let mut px = x;
    let mut pg = gamma;
    let mut pb = beta;
    let mut py = y;
    let mut pm = mean;
    let mut pr = rstd;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// GroupNorm backward into device buffers.
#[allow(clippy::too_many_arguments)]
pub fn gn_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_g = gamma;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_bwd_params")?;
    let mut p_dg = dgamma;
    let mut p_db = dbeta;
    let mut params_p: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)
}
