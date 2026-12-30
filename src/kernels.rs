//! Hand-written PTX kernels and their launch helpers.
//!
//! Each kernel is a PTX string embedded in the binary, loaded through the driver at
//! first use. `.target sm_86` is the RTX 3050 (Ampere). CUDA 13 dropped offline
//! compilation for sm_70/sm_72 (Volta), so the driver's JIT rejects a sm_70 module
//! with CUDA_ERROR_INVALID_PTX (code 218) - keep the target at sm_75 or newer.

use std::ffi::c_void;

use crate::gpu::{Buffer, Function, Gpu, CUdeviceptr};

/// out[i] = a[i] + b[i]. One thread per element.
///
/// Milestone m2: proves the whole chain works (driver load, module load, launch,
/// memory copy). Every later kernel follows the same shape.
pub const VADD_PTX: &str = include_str!("../ptx/vadd.ptx");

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

/// C = A @ B. A: M x K row-major, B: K x N row-major, C: M x N row-major.
///
/// 16x16 threads per block, 16x16 shared tiles, one fp32 accumulator per thread.
/// Milestone m5: plain fp32 SIMT - correct first, tensor cores (mma.sync) later.
pub const GEMM_PTX: &str = include_str!("../ptx/gemm.ptx");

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


/// 3x3 convolution, stride 1, padding 1, NCHW.
/// x: (n, c, h, wd), w: (oc, c, 3, 3), b: (oc) -> y: (n, oc, h, wd).
///
/// Milestone m6. One thread per output element, direct triple loop (ic, ky, kx).
pub const CONV_FWD_PTX: &str = include_str!("../ptx/conv_fwd.ptx");

pub const CONV_BWD_INPUT_PTX: &str = include_str!("../ptx/conv_bwd_input.ptx");

pub const CONV_BWD_WEIGHT_PTX: &str = include_str!("../ptx/conv_bwd_weight.ptx");

pub const CONV_BWD_BIAS_PTX: &str = include_str!("../ptx/conv_bwd_bias.ptx");


fn launch_1d(func: &Function, total: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    let block: u32 = 256;
    let grid: u32 = ((total as u32) + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, params)?;
    Ok(())
}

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


// ---------------------------------------------------------------- m7: GroupNorm + SiLU

pub const SILU_FWD_PTX: &str = include_str!("../ptx/silu_fwd.ptx");

pub const SILU_BWD_PTX: &str = include_str!("../ptx/silu_bwd.ptx");

pub const GN_FWD_PTX: &str = include_str!("../ptx/gn_fwd.ptx");

pub const GN_BWD_DX_PTX: &str = include_str!("../ptx/gn_bwd_dx.ptx");

pub const GN_BWD_PARAMS_PTX: &str = include_str!("../ptx/gn_bwd_params.ptx");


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


// ---------------------------------------------------------------- m8: attention

pub const ATTN_FWD_PTX: &str = include_str!("../ptx/attn_fwd.ptx");

pub const ATTN_BWD_PTX: &str = include_str!("../ptx/attn_bwd.ptx");

pub const ADAMW_PTX: &str = include_str!("../ptx/adamw.ptx");

pub const EMA_PTX: &str = include_str!("../ptx/ema.ptx");

pub const DDIM_STEP_PTX: &str = include_str!("../ptx/ddim_step.ptx");


const ATTN_MAX_N: usize = 256;

/// Scaled dot-product attention forward.
/// q, k, v, out: (bh, n, d) with `bh` = batch * heads. scale is normally 1/sqrt(d).
pub fn attention_fwd(
    gpu: &Gpu,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bh: usize,
    n: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if q.len() != bh * n * d || k.len() != q.len() || v.len() != q.len() {
        return Err("attention_fwd: bad shapes".to_string());
    }
    if n > ATTN_MAX_N {
        return Err(format!("attention_fwd: n={n} exceeds the {ATTN_MAX_N} row buffer"));
    }
    let scale = 1.0f32 / (d as f32).sqrt();
    let bq = Buffer::from_slice(gpu, q)?;
    let bk = Buffer::from_slice(gpu, k)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let bo = Buffer::zeros(gpu, q.len())?;
    let module = gpu.module(ATTN_FWD_PTX)?;
    let func = module.function("attn_fwd")?;
    let mut pq: CUdeviceptr = bq.ptr();
    let mut pk: CUdeviceptr = bk.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut po: CUdeviceptr = bo.ptr();
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 8] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    bo.to_vec()
}

/// Attention backward: given dOut returns (dQ, dK, dV).
pub fn attention_bwd(
    gpu: &Gpu,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if q.len() != bh * n * d || k.len() != q.len() || v.len() != q.len() || dout.len() != q.len() {
        return Err("attention_bwd: bad shapes".to_string());
    }
    if n > ATTN_MAX_N {
        return Err(format!("attention_bwd: n={n} exceeds the {ATTN_MAX_N} row buffer"));
    }
    let scale = 1.0f32 / (d as f32).sqrt();
    let bq = Buffer::from_slice(gpu, q)?;
    let bk = Buffer::from_slice(gpu, k)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let bdo = Buffer::from_slice(gpu, dout)?;
    let bdq = Buffer::zeros(gpu, q.len())?;
    let bdk = Buffer::zeros(gpu, q.len())?;
    let bdv = Buffer::zeros(gpu, q.len())?;
    let module = gpu.module(ATTN_BWD_PTX)?;
    let func = module.function("attn_bwd")?;
    let mut pq: CUdeviceptr = bq.ptr();
    let mut pk: CUdeviceptr = bk.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut pdo: CUdeviceptr = bdo.ptr();
    let mut pdq: CUdeviceptr = bdq.ptr();
    let mut pdk: CUdeviceptr = bdk.ptr();
    let mut pdv: CUdeviceptr = bdv.ptr();
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 11] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pdo as *mut CUdeviceptr as *mut c_void,
        &mut pdq as *mut CUdeviceptr as *mut c_void,
        &mut pdk as *mut CUdeviceptr as *mut c_void,
        &mut pdv as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    Ok((bdq.to_vec()?, bdk.to_vec()?, bdv.to_vec()?))
}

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

// ---------------------------------------------------------------- m11: DDIM step

/// One DDIM step (eta = 0): x_prev = sqrt(a_prev) * clamp(x0) + sqrt(1 - a_prev) * eps,
/// with x0 = (x - sqrt(1 - a_t) * eps) / sqrt(a_t).
pub fn ddim_step(
    gpu: &Gpu,
    x: &[f32],
    eps: &[f32],
    alpha_t: f32,
    alpha_prev: f32,
    clip: bool,
) -> Result<Vec<f32>, String> {
    let n = x.len();
    if eps.len() != n {
        return Err("ddim_step: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let be = Buffer::from_slice(gpu, eps)?;
    let bo = Buffer::zeros(gpu, n)?;
    let module = gpu.module(DDIM_STEP_PTX)?;
    let func = module.function("ddim_step")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pe: CUdeviceptr = be.ptr();
    let mut po: CUdeviceptr = bo.ptr();
    let mut pn: u32 = n as u32;
    let mut s1: f32 = (1.0 - alpha_t).sqrt();
    let mut s2: f32 = 1.0 / alpha_t.sqrt();
    let mut s3: f32 = alpha_prev.sqrt();
    let mut s4: f32 = (1.0 - alpha_prev).sqrt();
    let mut pclip: u32 = if clip { 1 } else { 0 };

    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pe as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut s1 as *mut f32 as *mut c_void,
        &mut s2 as *mut f32 as *mut c_void,
        &mut s3 as *mut f32 as *mut c_void,
        &mut s4 as *mut f32 as *mut c_void,
        &mut pclip as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;
    bo.to_vec()
}

/// Full DDIM loop: `seq` is the list of timesteps (descending), `eps_fn(x, t)` predicts
/// the noise. The last step returns x0.
pub fn ddim_sample<F>(
    gpu: &Gpu,
    x_t: &[f32],
    seq: &[usize],
    alphas_cumprod: &[f64],
    eps_fn: F,
    clip: bool,
) -> Result<Vec<f32>, String>
where
    F: Fn(&[f32], usize) -> Vec<f32>,
{
    let mut x = x_t.to_vec();
    for i in 0..seq.len() {
        let t = seq[i];
        let eps = eps_fn(&x, t);
        if i + 1 == seq.len() {
            let a = alphas_cumprod[t] as f32;
            let s1 = (1.0 - a).sqrt();
            let s2 = 1.0 / a.sqrt();
            return Ok(x
                .iter()
                .zip(&eps)
                .map(|(xv, e)| {
                    let v = (xv - s1 * e) * s2;
                    if clip {
                        v.clamp(-1.0, 1.0)
                    } else {
                        v
                    }
                })
                .collect());
        }
        let t_prev = seq[i + 1];
        x = ddim_step(
            gpu,
            &x,
            &eps,
            alphas_cumprod[t] as f32,
            alphas_cumprod[t_prev] as f32,
            clip,
        )?;
    }
    Ok(x)
}


// ---------------------------------------------------------------- m9: UNet helpers

pub const CONV1X1_PTX: &str = include_str!("../ptx/conv1x1.ptx");

pub const CONV3X3_S2_PTX: &str = include_str!("../ptx/conv3x3_s2.ptx");

pub const UPSAMPLE2X_PTX: &str = include_str!("../ptx/upsample2x.ptx");

pub const NCHW_TO_BHND_PTX: &str = include_str!("../ptx/nchw_to_bhnd.ptx");

pub const BHND_TO_NCHW_PTX: &str = include_str!("../ptx/bhnd_to_nchw.ptx");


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

/// (n, c, h, wd) -> (n * heads, h*wd, c/heads)
pub fn nchw_to_bhnd(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * c * h * wd || c % heads != 0 {
        return Err("nchw_to_bhnd: bad shapes".to_string());
    }
    let total = n * c * h * wd;
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(NCHW_TO_BHND_PTX)?;
    let func = module.function("nchw_to_bhnd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// (n * heads, h*wd, c/heads) -> (n, c, h, wd)
pub fn bhnd_to_nchw(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * c * h * wd || c % heads != 0 {
        return Err("bhnd_to_nchw: bad shapes".to_string());
    }
    let total = n * c * h * wd;
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(BHND_TO_NCHW_PTX)?;
    let func = module.function("bhnd_to_nchw")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}


// ---------------------------------------------------------------- m12: backward helpers

pub const CONV1X1_BWD_DX_PTX: &str = include_str!("../ptx/conv1x1_bwd_dx.ptx");

pub const CONV1X1_BWD_W_PTX: &str = include_str!("../ptx/conv1x1_bwd_w.ptx");

pub const CONV1X1_BWD_B_PTX: &str = include_str!("../ptx/conv1x1_bwd_b.ptx");

pub const CONV3X3_S2_BWD_DX_PTX: &str = include_str!("../ptx/conv3x3_s2_bwd_dx.ptx");

pub const CONV3X3_S2_BWD_W_PTX: &str = include_str!("../ptx/conv3x3_s2_bwd_w.ptx");

pub const CONV3X3_S2_BWD_B_PTX: &str = include_str!("../ptx/conv3x3_s2_bwd_b.ptx");

pub const UPSAMPLE2X_BWD_PTX: &str = include_str!("../ptx/upsample2x_bwd.ptx");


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


// ---------------------------------------------------------------- fused GroupNorm + SiLU

pub const GN_SILU_FWD_PTX: &str = include_str!("../ptx/gn_silu_fwd.ptx");

pub const GN_SILU_BWD_DX_PTX: &str = include_str!("../ptx/gn_silu_bwd_dx.ptx");

pub const GN_SILU_BWD_PARAMS_PTX: &str = include_str!("../ptx/gn_silu_bwd_params.ptx");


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


// ---------------------------------------------------------------- tensor-core GEMM (tf32)

pub const GEMM_TC_PTX: &str = include_str!("../ptx/gemm_tc.ptx");
pub const COLSUM_ROWS_PTX: &str = include_str!("../ptx/colsum_rows.ptx");
pub const GEMM_TC_SPLIT_PTX: &str = include_str!("../ptx/gemm_tc_split.ptx");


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


// ---------------------------------------------------------------- implicit-GEMM conv (tf32)

pub const IM2COL_PTX: &str = include_str!("../ptx/im2col.ptx");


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

// ---------------------------------------------------------------- implicit-GEMM conv backward

pub const IM2COL_T_PTX: &str = include_str!("../ptx/im2col_t.ptx");

pub const COL2IM_PTX: &str = include_str!("../ptx/col2im.ptx");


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



// ---------------------------------------------------------------- device-side tc conv

pub const BIAS_ADD_PTX: &str = include_str!("../ptx/bias_add.ptx");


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


// ---------------------------------------------------------------- device-side (arena) ops

pub const ADD_F32_PTX: &str = include_str!("../ptx/add_f32.ptx");

pub const SUM_CH_PTX: &str = include_str!("../ptx/sum_ch.ptx");

pub const TRANSPOSE_PTX: &str = include_str!("../ptx/transpose.ptx");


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

pub const SCALE_F32_PTX: &str = include_str!("../ptx/scale_f32.ptx");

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

/// dst[c*rows + r] = src[r*cols + c].
pub fn transpose_raw(gpu: &Gpu, src: CUdeviceptr, dst: CUdeviceptr, rows: usize, cols: usize) -> Result<(), String> {
    let module = gpu.module(TRANSPOSE_PTX)?;
    let func = module.function("transpose")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pr: u32 = rows as u32;
    let mut pc: u32 = cols as u32;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, rows * cols, &mut params)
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

/// (n, c, h, wd) -> (n*heads, h*wd, c/heads) between device buffers.
pub fn nchw_to_bhnd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<(), String> {
    let module = gpu.module(NCHW_TO_BHND_PTX)?;
    let func = module.function("nchw_to_bhnd")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}

/// (n*heads, h*wd, c/heads) -> (n, c, h, wd) between device buffers.
pub fn bhnd_to_nchw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<(), String> {
    let module = gpu.module(BHND_TO_NCHW_PTX)?;
    let func = module.function("bhnd_to_nchw")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}

/// Scaled dot-product attention forward between device buffers.
pub fn attention_fwd_raw(
    gpu: &Gpu,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    out: CUdeviceptr,
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let module = gpu.module(ATTN_FWD_PTX)?;
    let func = module.function("attn_fwd")?;
    let mut pq = q;
    let mut pk = k;
    let mut pv = v;
    let mut po = out;
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 8] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

/// Attention backward between device buffers (dq/dk/dv must start at zero).
#[allow(clippy::too_many_arguments)]
pub fn attention_bwd_raw(
    gpu: &Gpu,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    dout: CUdeviceptr,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let module = gpu.module(ATTN_BWD_PTX)?;
    let func = module.function("attn_bwd")?;
    let mut pq = q;
    let mut pk = k;
    let mut pv = v;
    let mut pdo = dout;
    let mut pdq = dq;
    let mut pdk = dk;
    let mut pdv = dv;
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 11] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pdo as *mut CUdeviceptr as *mut c_void,
        &mut pdq as *mut CUdeviceptr as *mut c_void,
        &mut pdk as *mut CUdeviceptr as *mut c_void,
        &mut pdv as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)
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


pub const CONCAT_CH_PTX: &str = include_str!("../ptx/concat_ch.ptx");


/// out = [a | b] along the channel axis: (n, ca, hw) + (n, cb, hw) -> (n, ca+cb, hw).
#[allow(clippy::too_many_arguments)]
pub fn concat_ch_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    ca: usize,
    b: CUdeviceptr,
    cb: usize,
    out: CUdeviceptr,
    n: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("concat_ch")?;
    let mut pa = a;
    let mut pb = b;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut pca: u32 = ca as u32;
    let mut pcb: u32 = cb as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 7] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pca as *mut u32 as *mut c_void,
        &mut pcb as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * (ca + cb) * hw, &mut params)
}

/// dst = src[:, c_off .. c_off + c_sel, :].
#[allow(clippy::too_many_arguments)]
pub fn slice_ch_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("slice_ch")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pn: u32 = n as u32;
    let mut pct: u32 = c_total as u32;
    let mut pco: u32 = c_off as u32;
    let mut pcs: u32 = c_sel as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 7] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
        &mut pco as *mut u32 as *mut c_void,
        &mut pcs as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c_sel * hw, &mut params)
}

/// dst = src (device to device).
pub fn copy_f32_raw(gpu: &Gpu, src: CUdeviceptr, dst: CUdeviceptr, len: usize) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("copy_f32")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pn: u32 = len as u32;
    let mut params: [*mut c_void; 3] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, len, &mut params)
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


// ---------------------------------------------------------------- NHWC implicit-GEMM conv

pub const CONV3_NHWC_FWD_PTX: &str = include_str!("../ptx/conv3_nhwc_fwd.ptx");

pub const CONV3_NHWC_DX_PTX: &str = include_str!("../ptx/conv3_nhwc_dx.ptx");

pub const CONV3_NHWC_DW_PTX: &str = include_str!("../ptx/conv3_nhwc_dw.ptx");

pub const CONV3_NHWC_DB_PTX: &str = include_str!("../ptx/conv3_nhwc_db.ptx");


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

/// Model weight (cout, 9, cin) -> transposed (9*cin, cout) for the NHWC forward kernel.
pub fn transpose_conv_weight(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 9 * cin * cout];
    for co in 0..cout {
        for tap in 0..9 {
            for ci in 0..cin {
                out[(tap * cin + ci) * cout + co] = w[(co * cin + ci) * 9 + tap];
            }
        }
    }
    out
}

/// NCHW (n, c, h, wd) -> NHWC (n, h, wd, c), host side (used by the layout switch).
pub fn nchw_to_nhwc(x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for b in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..wd {
                    out[((b * h + y) * wd + xx) * c + ch] = x[((b * c + ch) * h + y) * wd + xx];
                }
            }
        }
    }
    out
}

/// NHWC (n, h, wd, c) -> NCHW (n, c, h, wd), host side.
pub fn nhwc_to_nchw(x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for b in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..wd {
                    out[((b * c + ch) * h + y) * wd + xx] = x[((b * h + y) * wd + xx) * c + ch];
                }
            }
        }
    }
    out
}


// ---------------------------------------------------------------- NHWC helper ops

pub const BIAS_ADD_NHWC_PTX: &str = include_str!("../ptx/bias_add_nhwc.ptx");

pub const CONCAT_CH_NHWC_PTX: &str = include_str!("../ptx/concat_ch_nhwc.ptx");

pub const SLICE_CH_NHWC_PTX: &str = include_str!("../ptx/slice_ch_nhwc.ptx");

pub const UPSAMPLE2X_NHWC_PTX: &str = include_str!("../ptx/upsample2x_nhwc.ptx");

pub const UPSAMPLE2X_BWD_NHWC_PTX: &str = include_str!("../ptx/upsample2x_bwd_nhwc.ptx");

pub const NHWC_TO_BHND_PTX: &str = include_str!("../ptx/nhwc_to_bhnd.ptx");

pub const BHND_TO_NHWC_PTX: &str = include_str!("../ptx/bhnd_to_nhwc.ptx");


fn grid_for(total: usize) -> u32 {
    ((total + 255) / 256) as u32
}

/// y[i] += bias[i % c] on a channels-last tensor.
pub fn bias_add_nhwc(gpu: &Gpu, y: &mut [f32], bias: &[f32], c: usize) -> Result<(), String> {
    if y.len() % c != 0 || bias.len() != c {
        return Err("bias_add_nhwc: bad shapes".to_string());
    }
    let by = Buffer::from_slice(gpu, y)?;
    let bb = Buffer::from_slice(gpu, bias)?;
    let module = gpu.module(BIAS_ADD_NHWC_PTX)?;
    let func = module.function("bias_add_nhwc")?;
    let mut py = by.ptr();
    let mut pb = bb.ptr();
    let mut pt: u32 = y.len() as u32;
    let mut pc: u32 = c as u32;
    let mut params: [*mut c_void; 4] = [
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(y.len()), 1, 1), (256, 1, 1), 0, &mut params)?;
    let v = by.to_vec()?;
    y.copy_from_slice(&v);
    Ok(())
}

/// Channel concat on channels-last tensors: (n, hw, ca) + (n, hw, cb) -> (n, hw, ca+cb).
pub fn concat_ch_nhwc(
    gpu: &Gpu,
    a: &[f32],
    ca: usize,
    b: &[f32],
    cb: usize,
    n: usize,
    hw: usize,
) -> Result<Vec<f32>, String> {
    let total = n * hw * (ca + cb);
    if a.len() != n * hw * ca || b.len() != n * hw * cb {
        return Err("concat_ch_nhwc: bad shapes".to_string());
    }
    let ba = Buffer::from_slice(gpu, a)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let bo = gpu.alloc(total)?;
    let module = gpu.module(CONCAT_CH_NHWC_PTX)?;
    let func = module.function("concat_ch_nhwc")?;
    let mut pa = ba.ptr();
    let mut pb = bb.ptr();
    let mut po = bo.ptr();
    let mut pt: u32 = total as u32;
    let mut pca: u32 = ca as u32;
    let mut pct: u32 = (ca + cb) as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pca as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    bo.to_vec()
}

/// Channel slice on channels-last tensors: dst = src[:, :, c_off .. c_off + c_sel].
pub fn slice_ch_nhwc(
    gpu: &Gpu,
    src: &[f32],
    n: usize,
    hw: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
) -> Result<Vec<f32>, String> {
    let total = n * hw * c_sel;
    if src.len() != n * hw * c_total {
        return Err("slice_ch_nhwc: bad shapes".to_string());
    }
    let bs = Buffer::from_slice(gpu, src)?;
    let bd = gpu.alloc(total)?;
    let module = gpu.module(SLICE_CH_NHWC_PTX)?;
    let func = module.function("slice_ch_nhwc")?;
    let mut ps = bs.ptr();
    let mut pd = bd.ptr();
    let mut pt: u32 = total as u32;
    let mut pct: u32 = c_total as u32;
    let mut pco: u32 = c_off as u32;
    let mut pcs: u32 = c_sel as u32;
    let mut params: [*mut c_void; 6] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
        &mut pco as *mut u32 as *mut c_void,
        &mut pcs as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    bd.to_vec()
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

/// (n, hw, c) -> (n*heads, hw, d) with c = heads*d.
pub fn nhwc_to_bhnd(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    hw: usize,
    c: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    let total = x.len();
    if total != n * hw * c || c % heads != 0 {
        return Err("nhwc_to_bhnd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(NHWC_TO_BHND_PTX)?;
    let func = module.function("nhwc_to_bhnd")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pheads: u32 = heads as u32;
    let mut pd: u32 = (c / heads) as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// (n*heads, hw, d) -> (n, hw, c) with c = heads*d.
pub fn bhnd_to_nhwc(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    hw: usize,
    c: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    let total = x.len();
    if total != n * hw * c || c % heads != 0 {
        return Err("bhnd_to_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(BHND_TO_NHWC_PTX)?;
    let func = module.function("bhnd_to_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pheads: u32 = heads as u32;
    let mut pd: u32 = (c / heads) as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}


// ---------------------------------------------------------------- NHWC conv1x1 / groupnorm

pub const CONV1X1_NHWC_FWD_PTX: &str = include_str!("../ptx/conv1x1_nhwc_fwd.ptx");

pub const CONV1X1_NHWC_DX_PTX: &str = include_str!("../ptx/conv1x1_nhwc_dx.ptx");

pub const CONV1X1_NHWC_DW_PTX: &str = include_str!("../ptx/conv1x1_nhwc_dw.ptx");

pub const GN_SILU_NHWC_FWD_PTX: &str = include_str!("../ptx/gn_silu_nhwc_fwd.ptx");

pub const GN_SILU_NHWC_BWD_PTX: &str = include_str!("../ptx/gn_silu_nhwc_bwd.ptx");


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

/// Transpose a 1x1 weight (cout, cin) -> (cin, cout) for the forward kernel.
pub fn transpose_conv1x1_weight(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; cin * cout];
    for co in 0..cout {
        for ci in 0..cin {
            out[ci * cout + co] = w[co * cin + ci];
        }
    }
    out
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


// ---------------------------------------------------------------- NHWC stride-2 conv

pub const CONV3X3_S2_NHWC_FWD_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_fwd.ptx");

pub const CONV3X3_S2_NHWC_DX_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_dx.ptx");

pub const CONV3X3_S2_NHWC_DW_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_dw.ptx");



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
pub fn bias_add_nhwc_raw(
    gpu: &Gpu,
    y: CUdeviceptr,
    bias: CUdeviceptr,
    total: usize,
    c: usize,
) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_NHWC_PTX)?;
    let func = module.function("bias_add_nhwc")?;
    let mut p_y = y;
    let mut p_bias = bias;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_bias as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn concat_ch_nhwc_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    total: usize,
    ca: usize,
    ctot: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_NHWC_PTX)?;
    let func = module.function("concat_ch_nhwc")?;
    let mut p_a = a;
    let mut p_b = b;
    let mut p_out = out;
    let mut p_total: u32 = total as u32;
    let mut p_ca: u32 = ca as u32;
    let mut p_ctot: u32 = ctot as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_a as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_out as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_ca as *mut u32 as *mut c_void,
        &mut p_ctot as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn slice_ch_nhwc_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    total: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
) -> Result<(), String> {
    let module = gpu.module(SLICE_CH_NHWC_PTX)?;
    let func = module.function("slice_ch_nhwc")?;
    let mut p_src = src;
    let mut p_dst = dst;
    let mut p_total: u32 = total as u32;
    let mut p_c_total: u32 = c_total as u32;
    let mut p_c_off: u32 = c_off as u32;
    let mut p_c_sel: u32 = c_sel as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_src as *mut CUdeviceptr as *mut c_void,
        &mut p_dst as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c_total as *mut u32 as *mut c_void,
        &mut p_c_off as *mut u32 as *mut c_void,
        &mut p_c_sel as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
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

#[allow(clippy::too_many_arguments)]
pub fn nhwc_to_bhnd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
    heads: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(NHWC_TO_BHND_PTX)?;
    let func = module.function("nhwc_to_bhnd")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_heads: u32 = heads as u32;
    let mut p_d: u32 = d as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_heads as *mut u32 as *mut c_void,
        &mut p_d as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn bhnd_to_nhwc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
    heads: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(BHND_TO_NHWC_PTX)?;
    let func = module.function("bhnd_to_nhwc")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_heads: u32 = heads as u32;
    let mut p_d: u32 = d as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_heads as *mut u32 as *mut c_void,
        &mut p_d as *mut u32 as *mut c_void,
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


// ---------------------------------------------------------------- NHWC conv, tf32 tensor cores

pub const CONV3_NHWC_FWD_TC_PTX: &str = include_str!("../ptx/conv3_nhwc_fwd_tc.ptx");
pub const CONV3_NHWC_FWD_TC_RES_PTX: &str = include_str!("../ptx/conv3_nhwc_fwd_tc_res.ptx");

pub const CONV3_NHWC_DX_TC_PTX: &str = include_str!("../ptx/conv3_nhwc_dx_tc.ptx");

pub const CONV3_NHWC_DW_TC_PTX: &str = include_str!("../ptx/conv3_nhwc_dw_tc.ptx");
pub const CONV3_NHWC_DW_TC_SPLIT_PTX: &str = include_str!("../ptx/conv3_nhwc_dw_tc_split.ptx");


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

/// Model weight (cout, cin, 3, 3) -> (9, cout, cin) for the tc dX kernel.
pub fn transpose_conv_weight_dx(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 9 * cout * cin];
    for co in 0..cout {
        for ci in 0..cin {
            for tap in 0..9 {
                out[(tap * cout + co) * cin + ci] = w[(co * cin + ci) * 9 + tap];
            }
        }
    }
    out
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


// ---------------------------------------------------------------- stride-2 conv on tensor cores

pub const CONV3X3_S2_NHWC_FWD_TC_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_fwd_tc.ptx");

pub const CONV3X3_S2_NHWC_DX_TC_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_dx_tc.ptx");

pub const CONV3X3_S2_NHWC_DW_TC_PTX: &str = include_str!("../ptx/conv3x3_s2_nhwc_dw_tc.ptx");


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

// ---------------------------------------------------------------- per-sample time bias
// With one timestep per image the time projection gives a per-sample bias vector (n, c).

pub const BIAS_ADD_NHWC_PS_PTX: &str = include_str!("../ptx/bias_add_nhwc_ps.ptx");

pub const SUM_PS_NHWC_PTX: &str = include_str!("../ptx/sum_ps_nhwc.ptx");

/// Per-sample bias add: y[p*c + co] += bias[(p/hw)*c + co].
pub fn bias_add_nhwc_ps_raw(
    gpu: &Gpu,
    y: CUdeviceptr,
    bias: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_NHWC_PS_PTX)?;
    let func = module.function("bias_add_nhwc_ps")?;
    let mut p_y = y;
    let mut p_b = bias;
    let mut p_t: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_t as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)
}

/// Per-sample channel sum: out[s*c + co] = sum_p dy[(s*hw + p)*c + co].
pub fn sum_ps_nhwc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    hw: usize,
    c: usize,
) -> Result<(), String> {
    let module = gpu.module(SUM_PS_NHWC_PTX)?;
    let func = module.function("sum_ps_nhwc")?;
    let mut p_dy = dy;
    let mut p_o = out;
    let mut p_n: u32 = n as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_c: u32 = c as u32;
    let mut params: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_o as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c, &mut params)
}


// ---------------------------------------------------------------- Winograd transforms

pub const WINO_IN_PTX: &str = include_str!("../ptx/wino_in.ptx");

pub const WINO_OUT_PTX: &str = include_str!("../ptx/wino_out.ptx");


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


pub const WINO_GEMM_PTX: &str = include_str!("../ptx/wino_gemm.ptx");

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


pub const WINO_GEMM_FUSED_PTX: &str = include_str!("../ptx/wino_gemm_fused.ptx");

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


// ---------------------------------------------------------------- f16 conv (m16n8k16)

pub const CONV3_NHWC_FWD_F16_PTX: &str = include_str!("../ptx/conv3_nhwc_fwd_f16.ptx");

pub const CONV3_NHWC_DX_F16_PTX: &str = include_str!("../ptx/conv3_nhwc_dx_f16.ptx");

pub const CONV3_NHWC_DW_F16_PTX: &str = include_str!("../ptx/conv3_nhwc_dw_f16.ptx");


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



pub const WT_CONV3_DEV_PTX: &str = include_str!("../ptx/wt_conv3_dev.ptx");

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



pub const CONV3_NHWC_FWD_TC_DB_PTX: &str = include_str!("../ptx/conv3_nhwc_fwd_tc_db.ptx");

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


pub const ADAMW_EMA_MULTI_PTX: &str = include_str!("../ptx/adamw_ema_multi.ptx");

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

// ---------------------------------------------------------------------------------------
// JEPA side-loss kernels (device-resident predictor)
// ---------------------------------------------------------------------------------------

pub const COSINE_ROWS_PTX: &str = include_str!("../ptx/cosine_rows.ptx");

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

// ---------------------------------------------------------------------------------------
// Device optimiser helpers (LLM trainer: zero the gradients, global norm)
// ---------------------------------------------------------------------------------------

pub const FILL_F32_PTX: &str = include_str!("../ptx/fill_f32.ptx");
pub const SUMSQ_F32_PTX: &str = include_str!("../ptx/sumsq_f32.ptx");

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
