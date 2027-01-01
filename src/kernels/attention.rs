//! Self-attention forward and backward kernels.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;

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
