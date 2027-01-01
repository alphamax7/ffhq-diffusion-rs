//! Layout transforms (transpose, NCHW<->NHWC, NCHW/BHND, concat/slice channels, bias add, weight repacking).

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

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
