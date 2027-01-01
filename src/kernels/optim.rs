//! Optimiser kernels: AdamW, EMA and the fused AdamW+EMA multi-tensor step.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

// ---------------------------------------------------------------- m10: AdamW + EMA

/// One AdamW step, in place on `p` and on the two moments.
/// Matches torch.optim.AdamW: p *= (1 - lr*wd); p -= lr * mhat / (sqrt(vhat) + eps).
pub fn adamw_step(
    gpu: &Gpu,
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
) -> Result<(), String> {
    let n = p.len();
    if g.len() != n || m.len() != n || v.len() != n {
        return Err("adamw_step: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(());
    }
    let bp = Buffer::from_slice(gpu, p)?;
    let bg = Buffer::from_slice(gpu, g)?;
    let bm = Buffer::from_slice(gpu, m)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let module = gpu.module(ADAMW_PTX)?;
    let func = module.function("adamw_step")?;

    let mut pp: CUdeviceptr = bp.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pm: CUdeviceptr = bm.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut pn: u32 = n as u32;
    let mut plr: f32 = lr;
    let mut pb1: f32 = b1;
    let mut pb2: f32 = b2;
    let mut peps: f32 = eps;
    let mut pwd: f32 = wd;
    let mut pbc1: f32 = 1.0 - b1.powi(step as i32);
    let mut pbc2: f32 = 1.0 - b2.powi(step as i32);

    let mut params: [*mut c_void; 12] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut plr as *mut f32 as *mut c_void,
        &mut pb1 as *mut f32 as *mut c_void,
        &mut pb2 as *mut f32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut pwd as *mut f32 as *mut c_void,
        &mut pbc1 as *mut f32 as *mut c_void,
        &mut pbc2 as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;

    p.copy_from_slice(&bp.to_vec()?);
    m.copy_from_slice(&bm.to_vec()?);
    v.copy_from_slice(&bv.to_vec()?);
    Ok(())
}

/// shadow = decay * shadow + (1 - decay) * src, in place on `shadow`.
pub fn ema_update(gpu: &Gpu, shadow: &mut [f32], src: &[f32], decay: f32) -> Result<(), String> {
    let n = shadow.len();
    if src.len() != n {
        return Err("ema_update: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(());
    }
    let bs = Buffer::from_slice(gpu, shadow)?;
    let bsrc = Buffer::from_slice(gpu, src)?;
    let module = gpu.module(EMA_PTX)?;
    let func = module.function("ema_update")?;
    let mut ps: CUdeviceptr = bs.ptr();
    let mut psrc: CUdeviceptr = bsrc.ptr();
    let mut pn: u32 = n as u32;
    let mut pdecay: f32 = decay;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut psrc as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdecay as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;
    shadow.copy_from_slice(&bs.to_vec()?);
    Ok(())
}

/// One AdamW step on device buffers (p, g, m, v already on the device).
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_raw(
    gpu: &Gpu,
    p: CUdeviceptr,
    g: CUdeviceptr,
    m: CUdeviceptr,
    v: CUdeviceptr,
    n: usize,
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(ADAMW_PTX)?;
    let func = module.function("adamw_step")?;
    let mut pp = p;
    let mut pg = g;
    let mut pm = m;
    let mut pv = v;
    let mut pn: u32 = n as u32;
    let mut plr: f32 = lr;
    let mut pb1: f32 = b1;
    let mut pb2: f32 = b2;
    let mut peps: f32 = eps;
    let mut pwd: f32 = wd;
    let mut pbc1: f32 = 1.0 - b1.powi(step as i32);
    let mut pbc2: f32 = 1.0 - b2.powi(step as i32);
    let mut params: [*mut c_void; 12] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut plr as *mut f32 as *mut c_void,
        &mut pb1 as *mut f32 as *mut c_void,
        &mut pb2 as *mut f32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut pwd as *mut f32 as *mut c_void,
        &mut pbc1 as *mut f32 as *mut c_void,
        &mut pbc2 as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// EMA update on device buffers: shadow = decay*shadow + (1-decay)*src.
pub fn ema_update_raw(
    gpu: &Gpu,
    shadow: CUdeviceptr,
    src: CUdeviceptr,
    n: usize,
    decay: f32,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(EMA_PTX)?;
    let func = module.function("ema_update")?;
    let mut ps = shadow;
    let mut psrc = src;
    let mut pn: u32 = n as u32;
    let mut pdecay: f32 = decay;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut psrc as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdecay as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// Fused AdamW + EMA over every tensor in one launch: block i is tensor i, reading its
/// five device pointers and length from descriptor arrays (u64 x5 + u32, built once).
#[allow(clippy::too_many_arguments)]
pub fn adamw_ema_multi_raw(
    gpu: &Gpu,
    wp: CUdeviceptr,
    gp: CUdeviceptr,
    mp: CUdeviceptr,
    vp: CUdeviceptr,
    ep: CUdeviceptr,
    lp: CUdeviceptr,
    nt: usize,
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    bc1: f32,
    bc2: f32,
    decay: f32,
) -> Result<(), String> {
    if nt == 0 {
        return Ok(());
    }
    let module = gpu.module(ADAMW_EMA_MULTI_PTX)?;
    let func = module.function("adamw_ema_multi")?;
    let mut p_wp = wp;
    let mut p_gp = gp;
    let mut p_mp = mp;
    let mut p_vp = vp;
    let mut p_ep = ep;
    let mut p_lp = lp;
    let mut p_nt: u32 = nt as u32;
    let mut p_lr = lr;
    let mut p_b1 = b1;
    let mut p_b2 = b2;
    let mut p_eps = eps;
    let mut p_wd = wd;
    let mut p_bc1 = bc1;
    let mut p_bc2 = bc2;
    let mut p_decay = decay;
    let mut params: [*mut c_void; 15] = [
        &mut p_wp as *mut CUdeviceptr as *mut c_void,
        &mut p_gp as *mut CUdeviceptr as *mut c_void,
        &mut p_mp as *mut CUdeviceptr as *mut c_void,
        &mut p_vp as *mut CUdeviceptr as *mut c_void,
        &mut p_ep as *mut CUdeviceptr as *mut c_void,
        &mut p_lp as *mut CUdeviceptr as *mut c_void,
        &mut p_nt as *mut u32 as *mut c_void,
        &mut p_lr as *mut f32 as *mut c_void,
        &mut p_b1 as *mut f32 as *mut c_void,
        &mut p_b2 as *mut f32 as *mut c_void,
        &mut p_eps as *mut f32 as *mut c_void,
        &mut p_wd as *mut f32 as *mut c_void,
        &mut p_bc1 as *mut f32 as *mut c_void,
        &mut p_bc2 as *mut f32 as *mut c_void,
        &mut p_decay as *mut f32 as *mut c_void,
    ];
    func.launch((nt as u32, 1, 1), (256, 1, 1), 0, &mut params)
}
