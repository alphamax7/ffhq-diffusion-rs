//! LLM building blocks on the same raw driver layer as the diffusion kernels.
//!
//! Everything here is a hand-written PTX kernel plus a host wrapper that takes and returns
//! `Vec<f32>` (or device buffers), in the style of `kernels.rs`:
//!
//! - [`rmsnorm_fwd`] / [`rmsnorm_bwd`]   row-wise RMSNorm (Llama-style, no mean subtraction)
//! - [`rope_fwd`] / [`rope_bwd`]         rotary position embedding, rotate-half layout
//! - [`swiglu_fwd`] / [`swiglu_bwd`]     gated MLP: silu(gate) * up
//! - [`softmax_rows`]                    row-wise softmax (attention rows, sampling)
//! - [`cross_entropy`]                   fused log-softmax + NLL loss and dlogits
//! - [`argmax_rows`]                     greedy token pick per row
//!
//! Shapes are row-major: `[rows, d]` with `rows = tokens * heads` for RoPE.

use std::ffi::c_void;

use crate::gpu::{Buffer, CUdeviceptr, Function, Gpu};

fn launch_1d_llm(func: &Function, total: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    let block: u32 = 256;
    let grid: u32 = ((total as u32) + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, params)?;
    Ok(())
}



pub const RMSNORM_FWD_PTX: &str = include_str!("../ptx/rmsnorm_fwd.ptx");
pub const RMSNORM_BWD_PTX: &str = include_str!("../ptx/rmsnorm_bwd.ptx");
pub const ROPE_FWD_PTX: &str = include_str!("../ptx/rope_fwd.ptx");
pub const ROPE_BWD_PTX: &str = include_str!("../ptx/rope_bwd.ptx");
pub const SWIGLU_FWD_PTX: &str = include_str!("../ptx/swiglu_fwd.ptx");
pub const SWIGLU_BWD_PTX: &str = include_str!("../ptx/swiglu_bwd.ptx");
pub const SOFTMAX_ROWS_PTX: &str = include_str!("../ptx/softmax_rows.ptx");
pub const CROSS_ENTROPY_PTX: &str = include_str!("../ptx/cross_entropy.ptx");

fn launch_rows(func: &Function, rows: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    func.launch((rows as u32, 1, 1), (256, 1, 1), 0, params)
}

/// Row-wise RMSNorm forward: y = x * rsqrt(mean(x^2) + eps) * w. Returns (y, rstd).
pub fn rmsnorm_fwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if x.len() != rows * d || w.len() != d {
        return Err("rmsnorm_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let br = Buffer::zeros(gpu, rows)?;
    let module = gpu.module(RMSNORM_FWD_PTX)?;
    let func = module.function("rmsnorm_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut py = by.ptr();
    let mut pr = br.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    Ok((by.to_vec()?, br.to_vec()?))
}

/// RMSNorm backward: dx and the weight gradient (accumulated with atomics).
pub fn rmsnorm_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rstd: &[f32],
    rows: usize,
    d: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if x.len() != rows * d || dy.len() != rows * d || w.len() != d || rstd.len() != rows {
        return Err("rmsnorm_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, rows * d)?;
    let bdw = Buffer::zeros(gpu, d)?;
    let br = Buffer::from_slice(gpu, rstd)?;
    let module = gpu.module(RMSNORM_BWD_PTX)?;
    let func = module.function("rmsnorm_bwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pdy = bdy.ptr();
    let mut pdx = bdx.ptr();
    let mut pdw = bdw.ptr();
    let mut pr = br.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    Ok((bdx.to_vec()?, bdw.to_vec()?))
}

/// Rotary position embedding forward (rotate-half layout, cos/sin are [rows, d/2]).
pub fn rope_fwd(
    gpu: &Gpu,
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if d % 2 != 0 || x.len() != rows * d || cos.len() != rows * (d / 2) || sin.len() != cos.len() {
        return Err("rope_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bc = Buffer::from_slice(gpu, cos)?;
    let bs = Buffer::from_slice(gpu, sin)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(ROPE_FWD_PTX)?;
    let func = module.function("rope_fwd")?;
    let mut px = bx.ptr();
    let mut pc = bc.ptr();
    let mut ps = bs.ptr();
    let mut py = by.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)?;
    by.to_vec()
}

/// Rotary position embedding backward (the transpose of the rotation).
pub fn rope_bwd(
    gpu: &Gpu,
    dy: &[f32],
    cos: &[f32],
    sin: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if d % 2 != 0 || dy.len() != rows * d || cos.len() != rows * (d / 2) || sin.len() != cos.len() {
        return Err("rope_bwd: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bc = Buffer::from_slice(gpu, cos)?;
    let bs = Buffer::from_slice(gpu, sin)?;
    let bdx = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(ROPE_BWD_PTX)?;
    let func = module.function("rope_bwd")?;
    let mut pdy = bdy.ptr();
    let mut pc = bc.ptr();
    let mut ps = bs.ptr();
    let mut pdx = bdx.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)?;
    bdx.to_vec()
}

/// SwiGLU forward: y = silu(gate) * up.
pub fn swiglu_fwd(gpu: &Gpu, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if gate.len() != up.len() {
        return Err("swiglu_fwd: bad shapes".to_string());
    }
    let bg = Buffer::from_slice(gpu, gate)?;
    let bu = Buffer::from_slice(gpu, up)?;
    let by = Buffer::zeros(gpu, gate.len())?;
    let module = gpu.module(SWIGLU_FWD_PTX)?;
    let func = module.function("swiglu_fwd")?;
    let mut pg = bg.ptr();
    let mut pu = bu.ptr();
    let mut py = by.ptr();
    let mut n: u32 = gate.len() as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, gate.len(), &mut params)?;
    by.to_vec()
}

/// SwiGLU backward: (dgate, dup) given dy.
pub fn swiglu_bwd(
    gpu: &Gpu,
    gate: &[f32],
    up: &[f32],
    dy: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if gate.len() != up.len() || gate.len() != dy.len() {
        return Err("swiglu_bwd: bad shapes".to_string());
    }
    let bg = Buffer::from_slice(gpu, gate)?;
    let bu = Buffer::from_slice(gpu, up)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdg = Buffer::zeros(gpu, gate.len())?;
    let bdu = Buffer::zeros(gpu, gate.len())?;
    let module = gpu.module(SWIGLU_BWD_PTX)?;
    let func = module.function("swiglu_bwd")?;
    let mut pg = bg.ptr();
    let mut pu = bu.ptr();
    let mut pdy = bdy.ptr();
    let mut pdg = bdg.ptr();
    let mut pdu = bdu.ptr();
    let mut n: u32 = gate.len() as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdg as *mut CUdeviceptr as *mut c_void,
        &mut pdu as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, gate.len(), &mut params)?;
    Ok((bdg.to_vec()?, bdu.to_vec()?))
}

/// Row-wise softmax over [rows, d].
pub fn softmax_rows(gpu: &Gpu, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>, String> {
    if x.len() != rows * d {
        return Err("softmax_rows: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(SOFTMAX_ROWS_PTX)?;
    let func = module.function("softmax_rows")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    by.to_vec()
}

/// Fused cross-entropy: returns the mean NLL loss over rows and dlogits = (softmax - onehot)/rows.
pub fn cross_entropy(
    gpu: &Gpu,
    logits: &[f32],
    targets: &[u32],
    rows: usize,
    v: usize,
) -> Result<(f32, Vec<f32>), String> {
    if logits.len() != rows * v || targets.len() != rows {
        return Err("cross_entropy: bad shapes".to_string());
    }
    let bl = Buffer::from_slice(gpu, logits)?;
    let tbits: Vec<f32> = targets.iter().map(|&t| f32::from_bits(t)).collect();
    let bt = Buffer::from_slice(gpu, &tbits)?;
    let bloss = Buffer::zeros(gpu, rows)?;
    let bdl = Buffer::zeros(gpu, rows * v)?;
    let module = gpu.module(CROSS_ENTROPY_PTX)?;
    let func = module.function("cross_entropy")?;
    let mut pl = bl.ptr();
    let mut pt = bt.ptr();
    let mut plo = bloss.ptr();
    let mut pdl = bdl.ptr();
    let mut prows: u32 = rows as u32;
    let mut pv: u32 = v as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pl as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut CUdeviceptr as *mut c_void,
        &mut plo as *mut CUdeviceptr as *mut c_void,
        &mut pdl as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pv as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    let loss = bloss.to_vec()?;
    Ok((loss.iter().sum::<f32>(), bdl.to_vec()?))
}

/// Greedy argmax per row, on the host (the logits are already downloaded).
pub fn argmax_rows(logits: &[f32], rows: usize, d: usize) -> Vec<u32> {
    let mut out = vec![0u32; rows];
    for r in 0..rows {
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0u32;
        for i in 0..d {
            let v = logits[r * d + i];
            if v > best {
                best = v;
                bi = i as u32;
            }
        }
        out[r] = bi;
    }
    out
}

/// Build the cos/sin tables for RoPE: rows = positions, d/2 entries each.
pub fn rope_tables(positions: &[usize], d: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for &p in positions {
        for i in 0..half {
            let freq = base.powf(-(2.0 * i as f32) / d as f32);
            let ang = p as f32 * freq;
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    }
    (cos, sin)
}


pub const CAUSAL_MASK_PTX: &str = include_str!("../ptx/causal_mask.ptx");
pub const SOFTMAX_BWD_PTX: &str = include_str!("../ptx/softmax_bwd.ptx");
pub const EMBED_GATHER_PTX: &str = include_str!("../ptx/embed_gather.ptx");
pub const EMBED_SCATTER_PTX: &str = include_str!("../ptx/embed_scatter.ptx");

/// Zero out (set to -inf) the strictly upper triangle of every [n, n] score block.
/// `scores` is [rows, n] with rows = batch * heads * n.
pub fn causal_mask(gpu: &Gpu, scores: &[f32], rows: usize, n: usize) -> Result<Vec<f32>, String> {
    if scores.len() != rows * n {
        return Err("causal_mask: bad shapes".to_string());
    }
    let bs = Buffer::from_slice(gpu, scores)?;
    let module = gpu.module(CAUSAL_MASK_PTX)?;
    let func = module.function("causal_mask")?;
    let mut ps = bs.ptr();
    let mut prows: u32 = rows as u32;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 3] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * n, &mut params)?;
    bs.to_vec()
}

/// Row-wise softmax backward: ds = p * (dp - sum(p * dp)).
pub fn softmax_bwd(
    gpu: &Gpu,
    p: &[f32],
    dp: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if p.len() != rows * d || dp.len() != p.len() {
        return Err("softmax_bwd: bad shapes".to_string());
    }
    let bp = Buffer::from_slice(gpu, p)?;
    let bdp = Buffer::from_slice(gpu, dp)?;
    let bds = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(SOFTMAX_BWD_PTX)?;
    let func = module.function("softmax_bwd")?;
    let mut pp = bp.ptr();
    let mut pdp = bdp.ptr();
    let mut pds = bds.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pdp as *mut CUdeviceptr as *mut c_void,
        &mut pds as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    bds.to_vec()
}

/// Embedding lookup: out[t] = table[tokens[t]].
pub fn embed_gather(
    gpu: &Gpu,
    table: &[f32],
    tokens: &[u32],
    n: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if table.len() % d != 0 || tokens.len() != n {
        return Err("embed_gather: bad shapes".to_string());
    }
    let btab = Buffer::from_slice(gpu, table)?;
    let tbits: Vec<f32> = tokens.iter().map(|&t| f32::from_bits(t)).collect();
    let btok = Buffer::from_slice(gpu, &tbits)?;
    let bout = Buffer::zeros(gpu, n * d)?;
    let module = gpu.module(EMBED_GATHER_PTX)?;
    let func = module.function("embed_gather")?;
    let mut ptab = btab.ptr();
    let mut ptok = btok.ptr();
    let mut pout = bout.ptr();
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pout as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)?;
    bout.to_vec()
}

/// Embedding backward: table[tokens[t]] += dout[t].
pub fn embed_scatter_add(
    gpu: &Gpu,
    dtable: &mut [f32],
    tokens: &[u32],
    dout: &[f32],
    n: usize,
    d: usize,
) -> Result<(), String> {
    if dtable.len() % d != 0 || tokens.len() != n || dout.len() != n * d {
        return Err("embed_scatter_add: bad shapes".to_string());
    }
    let btab = Buffer::from_slice(gpu, dtable)?;
    let tbits: Vec<f32> = tokens.iter().map(|&t| f32::from_bits(t)).collect();
    let btok = Buffer::from_slice(gpu, &tbits)?;
    let bd = Buffer::from_slice(gpu, dout)?;
    let module = gpu.module(EMBED_SCATTER_PTX)?;
    let func = module.function("embed_scatter_add")?;
    let mut ptab = btab.ptr();
    let mut ptok = btok.ptr();
    let mut pd = bd.ptr();
    let mut pn: u32 = n as u32;
    let mut pdd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)?;
    dtable.copy_from_slice(&btab.to_vec()?);
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Device-pointer variants: same kernels, but the caller owns the buffers, so nothing is
// uploaded or downloaded per op. This is what the device-resident LLM path in
// `llm_model` uses (the host wrappers above stay for the parity tests).
// ---------------------------------------------------------------------------------------

/// y = x * rsqrt(mean(x^2) + eps) * w, and rstd. All pointers are device.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    y: CUdeviceptr,
    rstd: CUdeviceptr,
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<(), String> {
    let module = gpu.module(RMSNORM_FWD_PTX)?;
    let func = module.function("rmsnorm_fwd")?;
    let mut px = x;
    let mut pw = w;
    let mut py = y;
    let mut pr = rstd;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)
}

/// dx and dw (accumulated with atomics: `dw` must start at zero).
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    rstd: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(RMSNORM_BWD_PTX)?;
    let func = module.function("rmsnorm_bwd")?;
    let mut px = x;
    let mut pw = w;
    let mut pdy = dy;
    let mut pdx = dx;
    let mut pdw = dw;
    let mut pr = rstd;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)
}

pub fn rope_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    cos: CUdeviceptr,
    sin: CUdeviceptr,
    y: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(ROPE_FWD_PTX)?;
    let func = module.function("rope_fwd")?;
    let mut px = x;
    let mut pc = cos;
    let mut ps = sin;
    let mut py = y;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)
}

pub fn rope_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    cos: CUdeviceptr,
    sin: CUdeviceptr,
    dx: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(ROPE_BWD_PTX)?;
    let func = module.function("rope_bwd")?;
    let mut pdy = dy;
    let mut pc = cos;
    let mut ps = sin;
    let mut pdx = dx;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)
}

pub fn swiglu_fwd_raw(
    gpu: &Gpu,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(SWIGLU_FWD_PTX)?;
    let func = module.function("swiglu_fwd")?;
    let mut pg = gate;
    let mut pu = up;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n, &mut params)
}

pub fn swiglu_bwd_raw(
    gpu: &Gpu,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    dy: CUdeviceptr,
    dgate: CUdeviceptr,
    dup: CUdeviceptr,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(SWIGLU_BWD_PTX)?;
    let func = module.function("swiglu_bwd")?;
    let mut pg = gate;
    let mut pu = up;
    let mut pdy = dy;
    let mut pdg = dgate;
    let mut pdu = dup;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdg as *mut CUdeviceptr as *mut c_void,
        &mut pdu as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n, &mut params)
}

pub fn softmax_rows_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(SOFTMAX_ROWS_PTX)?;
    let func = module.function("softmax_rows")?;
    let mut px = x;
    let mut py = y;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)
}

pub fn softmax_bwd_raw(
    gpu: &Gpu,
    p: CUdeviceptr,
    dp: CUdeviceptr,
    ds: CUdeviceptr,
    rows: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(SOFTMAX_BWD_PTX)?;
    let func = module.function("softmax_bwd")?;
    let mut pp = p;
    let mut pdp = dp;
    let mut pds = ds;
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pdp as *mut CUdeviceptr as *mut c_void,
        &mut pds as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)
}

/// In place: the strictly upper triangle of every [n, n] block becomes -inf.
pub fn causal_mask_raw(gpu: &Gpu, scores: CUdeviceptr, rows: usize, n: usize) -> Result<(), String> {
    let module = gpu.module(CAUSAL_MASK_PTX)?;
    let func = module.function("causal_mask")?;
    let mut ps = scores;
    let mut prows: u32 = rows as u32;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 3] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * n, &mut params)
}

/// Writes the per-row loss into `loss` (rows floats) and dlogits into `dlogits`.
pub fn cross_entropy_raw(
    gpu: &Gpu,
    logits: CUdeviceptr,
    targets: CUdeviceptr,
    loss: CUdeviceptr,
    dlogits: CUdeviceptr,
    rows: usize,
    v: usize,
) -> Result<(), String> {
    let module = gpu.module(CROSS_ENTROPY_PTX)?;
    let func = module.function("cross_entropy")?;
    let mut pl = logits;
    let mut pt = targets;
    let mut plo = loss;
    let mut pdl = dlogits;
    let mut prows: u32 = rows as u32;
    let mut pv: u32 = v as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pl as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut CUdeviceptr as *mut c_void,
        &mut plo as *mut CUdeviceptr as *mut c_void,
        &mut pdl as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pv as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)
}

pub fn embed_gather_raw(
    gpu: &Gpu,
    table: CUdeviceptr,
    tokens: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(EMBED_GATHER_PTX)?;
    let func = module.function("embed_gather")?;
    let mut ptab = table;
    let mut ptok = tokens;
    let mut pout = out;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pout as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)
}

/// table[tokens[t]] += dout[t] (atomics: `table` accumulates).
pub fn embed_scatter_add_raw(
    gpu: &Gpu,
    dtable: CUdeviceptr,
    tokens: CUdeviceptr,
    dout: CUdeviceptr,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(EMBED_SCATTER_PTX)?;
    let func = module.function("embed_scatter_add")?;
    let mut ptab = dtable;
    let mut ptok = tokens;
    let mut pd = dout;
    let mut pn: u32 = n as u32;
    let mut pdd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)
}
