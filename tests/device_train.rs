//! The trainer's device path — device-bound weights, per-sample timesteps, GradSink
//! gradient capture and the fused AdamW+EMA launch — must agree with the host reference
//! path that the parity tests cover.
//!
//! m12 checks `forward_with_cache` + `backward` + per-tensor AdamW; this file checks the
//! path the trainer actually runs.

mod common;

use ffhq_diffusion_rs::gpu::Buffer;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

use common::*;

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max)
}

#[test]
fn device_training_path_matches_host() {
    let Some(gpu) = gpu_or_skip("device train") else { return };
    let (mut m, x, t, _y) =
        unet::load_with_io(include_bytes!("data/unet_parity.bin")).expect("load");
    let per = m.cfg.in_ch * m.cfg.image_size * m.cfg.image_size;
    let n_img = x.len() / per;

    // ---- host reference: forward_with_cache + backward
    let mut wc_h = unet::WeightCache::new();
    let (pred_h, cache_h) = unet::forward_with_cache(&gpu, &m, &x, t, false, &mut wc_h).unwrap();
    let n_el = pred_h.len() as f32;
    let d_pred: Vec<f32> = pred_h
        .iter()
        .enumerate()
        .map(|(i, p)| 2.0 * (p - 0.1 * ((i % 7) as f32)) / n_el)
        .collect();
    let grads_h = unet::backward(&gpu, &m, &cache_h, &d_pred, false, &mut wc_h)
        .unwrap()
        .flatten();

    // ---- device path: weights bound to device buffers, GradSink into g_dev
    let weights = unet::flatten_weights(&mut m);
    let n_t = weights.len();
    let mut w_dev = Vec::with_capacity(n_t);
    let mut g_dev = Vec::with_capacity(n_t);
    for i in 0..n_t {
        // empty tensors still get a 1-float buffer: cuMemAlloc(0) is an error
        let len = weights[i].len().max(1);
        if weights[i].is_empty() {
            w_dev.push(Buffer::zeros(&gpu, 1).unwrap());
        } else {
            w_dev.push(Buffer::from_slice(&gpu, &weights[i]).unwrap());
        }
        g_dev.push(Buffer::zeros(&gpu, len).unwrap());
    }
    let addrs = unet::weight_addrs(&mut m);
    let mut wc = unet::WeightCache::new();
    for i in 0..n_t {
        if !weights[i].is_empty() {
            wc.bind_addr(addrs[i], weights[i].len(), w_dev[i].ptr());
        }
    }

    let ts = vec![t; n_img];
    let (pred_d, cache_d) =
        unet::forward_with_cache_ts(&gpu, &m, &x, &ts, false, &mut wc).unwrap();
    let fwd = max_abs(&pred_h, &pred_d);
    println!("device fwd vs host fwd: max diff {fwd:.2e}");
    assert!(fwd < 1e-5, "device forward differs: {fwd}");

    let grads_d = {
        let sink = unet::GradSink { bufs: &g_dev };
        unet::backward_into(&gpu, &m, &cache_d, &d_pred, false, &mut wc, &sink)
            .unwrap()
            .flatten()
    };

    // the tensor-core path on the same device weights: the fused bias+residual conv
    // epilogue (conv3_nhwc_fwd_tc_res) only runs here, never on the host path
    let (pred_tc, _cache_tc) =
        unet::forward_with_cache_ts(&gpu, &m, &x, &ts, true, &mut wc).unwrap();
    let scale = pred_d.iter().map(|v| v.abs()).fold(0f32, f32::max).max(1e-6);
    let tc_diff = max_abs(&pred_d, &pred_tc) / scale;
    println!("device tc fwd vs fp32 fwd: worst rel diff {tc_diff:.2e}");
    assert!(tc_diff < 2e-3, "tc device forward rel {tc_diff}");

    let mut diffs: Vec<(f32, usize)> = Vec::new();
    for i in 0..n_t {
        if weights[i].is_empty() {
            continue;
        }
        // host-computed grads come back in the returned vector; device-computed ones
        // (including tp_w / tp_b now) are in g_dev via the sink, with an empty host vector
        let got: Vec<f32> = if !grads_d[i].is_empty() {
            grads_d[i].clone()
        } else {
            g_dev[i].to_vec().unwrap()
        };
        diffs.push((max_abs(&got, &grads_h[i]), i));
    }
    diffs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    println!("device grads vs host grads: {} tensors checked", diffs.len());
    for (d, i) in diffs.iter().take(6) {
        println!("  tensor {i:3}: diff {d:.2e}  (len {})", weights[*i].len());
    }
    let worst = diffs[0].0;
    assert!(worst < 1e-4, "device gradient diff {worst} at tensor {}", diffs[0].1);

    // ---- fused AdamW+EMA vs the per-tensor kernels
    let lens: Vec<usize> = vec![17, 64, 5];
    let mk = |k: usize, len: usize| -> Vec<f32> {
        (0..len).map(|i| ((i * 13 + k * 7) % 23) as f32 * 0.01 - 0.1).collect()
    };
    let (mut p_ref, mut g_ref, mut m_ref, mut v_ref, mut e_ref) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (k, &len) in lens.iter().enumerate() {
        p_ref.push(mk(k, len));
        g_ref.push(mk(k + 1, len));
        m_ref.push(vec![0f32; len]);
        v_ref.push(vec![0f32; len]);
        e_ref.push(mk(k + 2, len));
    }
    let p_fused = p_ref.clone();
    let e_fused = e_ref.clone();

    // reference: per-tensor adamw_step_raw then ema_update_raw
    let (mut pb, mut gb, mut mb, mut vb, mut eb) = (
        Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(),
    );
    for k in 0..lens.len() {
        pb.push(Buffer::from_slice(&gpu, &p_ref[k]).unwrap());
        gb.push(Buffer::from_slice(&gpu, &g_ref[k]).unwrap());
        mb.push(Buffer::from_slice(&gpu, &m_ref[k]).unwrap());
        vb.push(Buffer::from_slice(&gpu, &v_ref[k]).unwrap());
        eb.push(Buffer::from_slice(&gpu, &e_ref[k]).unwrap());
        kernels::adamw_step_raw(
            &gpu, pb[k].ptr(), gb[k].ptr(), mb[k].ptr(), vb[k].ptr(), lens[k], 2e-4, 0.9, 0.999, 1e-8,
            0.01, 7,
        )
        .unwrap();
        kernels::ema_update_raw(&gpu, eb[k].ptr(), pb[k].ptr(), lens[k], 0.999).unwrap();
    }

    // fused: one launch over the descriptor arrays
    let (mut pw, mut gw, mut mw, mut vw, mut ew) = (
        Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(),
    );
    for k in 0..lens.len() {
        pw.push(Buffer::from_slice(&gpu, &p_fused[k]).unwrap());
        gw.push(Buffer::from_slice(&gpu, &g_ref[k]).unwrap());
        mw.push(Buffer::from_slice(&gpu, &m_ref[k]).unwrap());
        vw.push(Buffer::from_slice(&gpu, &v_ref[k]).unwrap());
        ew.push(Buffer::from_slice(&gpu, &e_fused[k]).unwrap());
    }
    let pack = |bufs: &[Buffer]| -> Vec<f32> {
        let mut v = Vec::new();
        for b in bufs {
            let p = b.ptr();
            v.push(f32::from_bits((p & 0xFFFF_FFFF) as u32));
            v.push(f32::from_bits((p >> 32) as u32));
        }
        v
    };
    let d_wp = Buffer::from_slice(&gpu, &pack(&pw)).unwrap();
    let d_gp = Buffer::from_slice(&gpu, &pack(&gw)).unwrap();
    let d_mp = Buffer::from_slice(&gpu, &pack(&mw)).unwrap();
    let d_vp = Buffer::from_slice(&gpu, &pack(&vw)).unwrap();
    let d_ep = Buffer::from_slice(&gpu, &pack(&ew)).unwrap();
    let lens_bits: Vec<f32> = lens.iter().map(|&l| f32::from_bits(l as u32)).collect();
    let d_lp = Buffer::from_slice(&gpu, &lens_bits).unwrap();
    kernels::adamw_ema_multi_raw(
        &gpu,
        d_wp.ptr(),
        d_gp.ptr(),
        d_mp.ptr(),
        d_vp.ptr(),
        d_ep.ptr(),
        d_lp.ptr(),
        lens.len(),
        2e-4,
        0.9,
        0.999,
        1e-8,
        0.01,
        1.0 - 0.9f32.powi(7),
        1.0 - 0.999f32.powi(7),
        0.999,
    )
    .unwrap();

    for k in 0..lens.len() {
        let dp = max_abs(&pb[k].to_vec().unwrap(), &pw[k].to_vec().unwrap());
        let dm = max_abs(&mb[k].to_vec().unwrap(), &mw[k].to_vec().unwrap());
        let dv = max_abs(&vb[k].to_vec().unwrap(), &vw[k].to_vec().unwrap());
        let de = max_abs(&eb[k].to_vec().unwrap(), &ew[k].to_vec().unwrap());
        println!("fused adamw+ema tensor {k}: p {dp:.2e}  m {dm:.2e}  v {dv:.2e}  ema {de:.2e}");
        assert!(dp < 1e-6 && dm < 1e-6 && dv < 1e-6 && de < 1e-6, "fused optimizer differs");
    }
}
