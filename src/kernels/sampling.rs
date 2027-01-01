//! Diffusion sampling: one DDIM step and the host-side DDIM loop.

use std::ffi::c_void;
use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels::ptx::*;
use crate::kernels::launch::*;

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
