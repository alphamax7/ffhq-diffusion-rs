//! Train the FFHQ-64 DDPM on the GPU.
//!
//!     cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 2000
//!
//! One step = sample a batch of images, pick one timestep for the batch, noise it,
//! predict the noise with the UNet (tensor-core path), MSE loss, backward, AdamW, EMA.
//! Checkpoints (`<out>/last.bin`) hold weights + AdamW moments + EMA shadow.

use std::fs;
use std::path::Path;
use std::time::Instant;

use ffhq_diffusion_rs::cli;
use ffhq_diffusion_rs::data::Dataset;
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas, q_sample};
use ffhq_diffusion_rs::gpu::{Buffer, Gpu};
use ffhq_diffusion_rs::progress::Progress;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

struct Args {
    data: String,
    out: String,
    steps: usize,
    batch: usize,
    lr: f32,
    warmup: usize,
    tc: bool,
    wino: u8,
    f16: u8,
    db: u8,
    autotune: bool,
    wd: f32,
    ema: f32,
    log_every: usize,
    save_every: usize,
    sample_every: usize,
    sample_steps: usize,
    sample_count: usize,
    seed: u64,
    resume: bool,
}

fn default_args() -> Args {
    Args {
        data: "data/ffhq64.bin".to_string(),
        out: "runs/ffhq64".to_string(),
        steps: 1000,
        batch: 8,
        lr: 2e-4,
        warmup: 500,
        tc: true,
        wino: 255,
        f16: 255,
        db: 255,
        autotune: false,
        wd: 0.0,
        ema: 0.9999,
        log_every: 10,
        save_every: 500,
        sample_every: 0,
        sample_steps: 50,
        sample_count: 16,
        seed: 0,
        resume: false,
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = default_args();
    let mut sc = cli::Scanner::new();
    while let Some((key, val)) = sc.next(&[
        "--resume",
        "--help",
        "-h",
        "--tc",
        "--no-tc",
        "--f16",
        "--no-f16",
        "--db",
        "--no-db",
        "--autotune",
        "--wino",
        "--wino2",
        "--no-wino",
    ])? {
        match key.as_str() {
            "--data" => a.data = val,
            "--out" => a.out = val,
            "--steps" => a.steps = cli::usize_arg(&val, "--steps")?,
            "--batch" => a.batch = cli::usize_arg(&val, "--batch")?,
            "--log-every" => a.log_every = cli::usize_arg(&val, "--log-every")?,
            "--save-every" => a.save_every = cli::usize_arg(&val, "--save-every")?,
            "--sample-every" => a.sample_every = cli::usize_arg(&val, "--sample-every")?,
            "--sample-steps" => a.sample_steps = cli::usize_arg(&val, "--sample-steps")?,
            "--sample-count" => a.sample_count = cli::usize_arg(&val, "--sample-count")?,
            "--seed" => a.seed = cli::u64_arg(&val, "--seed")?,
            "--lr" => a.lr = cli::f32_arg(&val, "--lr")?,
            "--warmup" => a.warmup = cli::usize_arg(&val, "--warmup")?,
            "--tc" => a.tc = true,
            "--no-tc" => a.tc = false,
            "--autotune" => a.autotune = true,
            "--db" => a.db = 1,
            "--no-db" => a.db = 0,
            "--f16" => a.f16 = 1,
            "--no-f16" => a.f16 = 0,
            "--wino" => a.wino = 1,
            "--wino2" => a.wino = 2,
            "--no-wino" => a.wino = 0,
            "--wd" => a.wd = cli::f32_arg(&val, "--wd")?,
            "--ema" => a.ema = cli::f32_arg(&val, "--ema")?,
            "--resume" => a.resume = true,
            "--help" | "-h" => {
                println!(
                    "train --data <file.bin> --out <dir> [--steps N] [--batch N] [--lr F] [--wd F]\n\
                     \x20     [--ema F] [--log-every N] [--save-every N] [--sample-every N]\n\
                     \x20     [--sample-steps N] [--sample-count N] [--seed N] [--resume]\n\
                     \x20     [--warmup N] [--no-tc] [--f16|--no-f16] [--db|--no-db] [--autotune] [--wino|--wino2|--no-wino]\n\
                     \x20     (tensor cores on by default; f16: m16n8k16 convs; wino: Winograd)"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

/// Write a grid of [-1, 1] CHW images as a PPM (P6).
fn write_grid(path: &str, imgs: &[f32], count: usize, size: usize) -> Result<(), String> {
    let cols = ((count as f64).sqrt().ceil() as usize).max(1);
    let rows = (count + cols - 1) / cols;
    let (w, h) = (cols * size, rows * size);
    let mut out: Vec<u8> = Vec::with_capacity(w * h * 3 + 32);
    out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
    let hw = size * size;
    for r in 0..rows {
        for y in 0..size {
            for c in 0..cols {
                let idx = r * cols + c;
                for x in 0..size {
                    for ch in 0..3 {
                        let v = if idx < count {
                            imgs[idx * 3 * hw + ch * hw + y * size + x]
                        } else {
                            -1.0
                        };
                        out.push(((v.clamp(-1.0, 1.0) + 1.0) * 127.5) as u8);
                    }
                }
            }
        }
    }
    fs::write(path, &out).map_err(|e| format!("write {path}: {e}"))
}

/// DDIM sample `count` images from the model and save a PPM grid.
fn sample_grid(
    gpu: &Gpu,
    model: &unet::Unet,
    ab: &[f64],
    steps: usize,
    count: usize,
    seed: u64,
    path: &str,
) -> Result<(), String> {
    let size = model.cfg.image_size;
    let per = model.cfg.in_ch * size * size;
    let mut rng = unet::Rng::new(seed);
    let mut x = vec![0f32; count * per];
    for v in x.iter_mut() {
        *v = rng.normal();
    }
    let last = (ab.len() - 1) as f64;
    let seq: Vec<usize> = (0..steps)
        .map(|i| ((1.0 - i as f64 / (steps.max(2) as f64 - 1.0)) * last).round() as usize)
        .collect();

    for i in 0..seq.len() {
        let t = seq[i];
        let eps = unet::forward(gpu, model, &x, t as f32, true)?;
        if i + 1 == seq.len() {
            let a_t = ab[t] as f32;
            let s1 = (1.0 - a_t).sqrt();
            let s2 = 1.0 / a_t.sqrt();
            for j in 0..x.len() {
                x[j] = ((x[j] - s1 * eps[j]) * s2).clamp(-1.0, 1.0);
            }
        } else {
            x = kernels::ddim_step(gpu, &x, &eps, ab[t] as f32, ab[seq[i + 1]] as f32, true)?;
        }
    }
    write_grid(path, &x, count, size)
}

fn run() -> Result<(), String> {
    ffhq_diffusion_rs::print_version();
    let a = parse_args()?;
    // The kernel plan is a value read once here, at the edge (F11): the environment
    // supplies the defaults (FFHQ_WINO / FFHQ_F16 / FFHQ_DB) and the flags override them.
    // Nothing below this point reads the environment or a process-global switch.
    let mut plan = unet::KernelPlan::from_env();
    if a.wino != 255 {
        plan = plan.with_wino(a.wino);
    }
    if a.f16 != 255 {
        plan = plan.with_f16(a.f16 == 1);
    }
    if a.db != 255 {
        plan = plan.with_db(a.db == 1);
    }
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name);

    let cfg = unet::ffhq64_config();
    let mut model = unet::random_unet(cfg.clone(), a.seed);
    let mut weights = unet::flatten_weights(&mut model);
    let n_tensors = weights.len();
    let n_params: usize = weights.iter().map(|t| t.len()).sum();
    let mut m: Vec<Vec<f32>> = weights.iter().map(|t| vec![0f32; t.len()]).collect();
    let mut v: Vec<Vec<f32>> = weights.iter().map(|t| vec![0f32; t.len()]).collect();
    let mut ema: Vec<Vec<f32>> = weights.clone();

    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;
    let ckpt = format!("{}/last.bin", a.out);
    let mut start_step = 0usize;
    let mut resume_rng: Option<u64> = None;
    if a.resume {
        // --resume must not silently start over: a missing or mismatched checkpoint is an
        // error, because the next save would overwrite the work
        if !Path::new(&ckpt).exists() {
            return Err(format!("--resume: {ckpt} does not exist"));
        }
        let (s, rng_state, w, mm, vv, ee) = ffhq_diffusion_rs::ckpt::load(&ckpt)?;
        if w.len() != n_tensors {
            return Err(format!(
                "--resume: checkpoint has {} tensors, model has {n_tensors}",
                w.len()
            ));
        }
        start_step = s;
        weights = w;
        m = mm;
        v = vv;
        ema = ee;
        if rng_state != 0 {
            resume_rng = Some(rng_state);
        }
        unet::set_weights(&mut model, &weights)?;
        println!("resumed from {ckpt} at step {s} (weights, m, v, ema, rng)");
    }
    println!(
        "params: {n_params} in {n_tensors} tensors; steps {start_step}..{}; tc={} wino={} f16={} db={}",
        a.steps,
        a.tc,
        if a.tc { plan.wino_name() } else { "off" },
        a.tc && plan.f16_enabled(),
        a.tc && plan.db_enabled()
    );

    if a.autotune {
        let shapes = unet::conv3_shapes(&model);
        let t0 = Instant::now();
        let tuned = unet::autotune_conv3(&gpu, &shapes)?;
        let parts: Vec<String> = shapes
            .iter()
            .filter_map(|&(cin, cout)| {
                tuned
                    .variant(cin, cout)
                    .map(|v| format!("{cin}->{cout}:{}", v.name()))
            })
            .collect();
        println!(
            "autotune ({:.1} s): {}",
            t0.elapsed().as_secs_f64(),
            parts.join("  ")
        );
        for &(cin, cout) in &shapes {
            if let Some(v) = tuned.variant(cin, cout) {
                plan = plan.with_variant(cin, cout, v);
            }
        }
    }

    // device-resident optimiser state: weights, AdamW moments, EMA shadow, grad staging
    let mut w_dev: Vec<Buffer> = Vec::with_capacity(n_tensors);
    let mut m_dev: Vec<Buffer> = Vec::with_capacity(n_tensors);
    let mut v_dev: Vec<Buffer> = Vec::with_capacity(n_tensors);
    let mut ema_dev: Vec<Buffer> = Vec::with_capacity(n_tensors);
    let mut g_dev: Vec<Buffer> = Vec::with_capacity(n_tensors);
    for i in 0..n_tensors {
        let len = weights[i].len();
        if len == 0 {
            w_dev.push(gpu.alloc(1)?);
            m_dev.push(gpu.alloc(1)?);
            v_dev.push(gpu.alloc(1)?);
            ema_dev.push(gpu.alloc(1)?);
            g_dev.push(gpu.alloc(1)?);
            continue;
        }
        w_dev.push(Buffer::from_slice(&gpu, &weights[i])?);
        m_dev.push(Buffer::from_slice(&gpu, &m[i])?);
        v_dev.push(Buffer::from_slice(&gpu, &v[i])?);
        ema_dev.push(Buffer::from_slice(&gpu, &ema[i])?);
        g_dev.push(Buffer::zeros(&gpu, len)?);
    }
    // Descriptor arrays for the fused AdamW+EMA launch (one block per tensor): the five
    // device pointers of each tensor as two f32 words (u64, little endian) plus its length.
    let pack_ptrs = |ptrs: &[Buffer]| -> Vec<f32> {
        let mut v = Vec::with_capacity(ptrs.len() * 2);
        for b in ptrs {
            let p = b.ptr();
            v.push(f32::from_bits((p & 0xFFFF_FFFF) as u32));
            v.push(f32::from_bits((p >> 32) as u32));
        }
        v
    };
    let d_wp = Buffer::from_slice(&gpu, &pack_ptrs(&w_dev))?;
    let d_gp = Buffer::from_slice(&gpu, &pack_ptrs(&g_dev))?;
    let d_mp = Buffer::from_slice(&gpu, &pack_ptrs(&m_dev))?;
    let d_vp = Buffer::from_slice(&gpu, &pack_ptrs(&v_dev))?;
    let d_ep = Buffer::from_slice(&gpu, &pack_ptrs(&ema_dev))?;
    let lens_bits: Vec<f32> = weights.iter().map(|w| f32::from_bits(w.len() as u32)).collect();
    let d_lp = Buffer::from_slice(&gpu, &lens_bits)?;

    let mut wc = unet::WeightCache::new();
    // The weights live on the device: point each model tensor at its device buffer so the
    // WeightCache builds the transposed layouts there instead of copying through the host.
    // Winograd still transforms weights on the host, so it keeps the old per-step sync.
    let dev_weights = !(a.tc && plan.wino_enabled());
    // tensors the cached forward/backward still reads on the host (time embedding and the
    // per-resblock time projection): only these host copies are refreshed each step
    let host_flags = unet::host_read_flags(&mut model);
    let host_idx: Vec<usize> = (0..n_tensors)
        .filter(|&i| host_flags.get(i).copied().unwrap_or(false))
        .collect();
    if dev_weights {
        let addrs = unet::weight_addrs(&mut model);
        for i in 0..n_tensors.min(addrs.len()) {
            if weights[i].is_empty() {
                continue;
            }
            wc.bind_addr(addrs[i], weights[i].len(), w_dev[i].ptr());
        }
        println!(
            "weights: device-bound (no per-step host sync; {} host-read tensors refreshed)",
            host_idx.len()
        );
    } else {
        println!("weights: per-step host sync (Winograd mode)");
    }

    let mut ds = Dataset::open(&a.data)?;
    if ds.h != cfg.image_size || ds.w != cfg.image_size {
        return Err(format!(
            "dataset images are {}x{}, model wants {}x{}",
            ds.h, ds.w, cfg.image_size, cfg.image_size
        ));
    }
    println!("dataset: {} images {}x{}", ds.count, ds.h, ds.w);

    let ab = alphas_cumprod(&cosine_betas(1000, 0.008));
    let timesteps = ab.len();
    let per = cfg.in_ch * cfg.image_size * cfg.image_size;
    let mut rng = match resume_rng {
        Some(r) => unet::Rng(r),
        None => unet::Rng::new(a.seed ^ 0x9e37_79b9_7f4a_7c15),
    };

    let mut ema_model = unet::random_unet(cfg.clone(), a.seed);
    let mut step = start_step;
    let t0 = Instant::now();
    let mut loss_acc = 0f64;
    let mut loss_n = 0usize;
    // per-sample loss split by noise level, so the per-image t schedule can be checked
    let mut t_bins = [0f64; 3];
    let mut t_bin_n = [0usize; 3];

    let mut bar = Progress::new(a.steps.saturating_sub(start_step), "train").with_unit("steps");
    while step < a.steps {
        // the batch (images, noise, x_t) is built on the host: time it under the profile
        let (ts, noise, xt) = ffhq_diffusion_rs::prof::timed(&gpu, "host_batch", || -> Result<_, String> {
            let mut x0 = Vec::with_capacity(a.batch * per);
            for _ in 0..a.batch {
                let idx = rng.below(ds.count);
                x0.extend_from_slice(&ds.get(idx)?);
            }
            // one timestep per image, as the PyTorch reference does
            let ts: Vec<usize> = (0..a.batch).map(|_| rng.below(timesteps)).collect();
            let mut noise = vec![0f32; x0.len()];
            for z in noise.iter_mut() {
                *z = rng.normal();
            }
            let mut xt = vec![0f32; x0.len()];
            for i in 0..x0.len() {
                let ab_t = ab[ts[i / per]];
                xt[i] = q_sample(x0[i] as f64, noise[i] as f64, ab_t) as f32;
            }
            Ok((ts, noise, xt))
        })?;

        wc.clear(); // the weights changed last step
        let ts_f: Vec<f32> = ts.iter().map(|&t| t as f32).collect();
        let t_fwd = Instant::now();
        let (pred, cache) =
            unet::forward_with_cache_ts_plan(&gpu, &model, &xt, &ts_f, a.tc, &plan, &mut wc)?;
        let ms_fwd = t_fwd.elapsed().as_secs_f64() * 1000.0;
        let n_el = pred.len() as f32;
        let loss: f32 =
            pred.iter().zip(&noise).map(|(p, q)| (p - q) * (p - q)).sum::<f32>() / n_el;
        for s in 0..a.batch {
            let lo = s * per;
            let sl: f32 = pred[lo..lo + per]
                .iter()
                .zip(&noise[lo..lo + per])
                .map(|(p, q)| (p - q) * (p - q))
                .sum::<f32>()
                / per as f32;
            let b = (ts[s] * 3 / timesteps).min(2);
            t_bins[b] += sl as f64;
            t_bin_n[b] += 1;
        }
        let d_pred: Vec<f32> =
            pred.iter().zip(&noise).map(|(p, q)| 2.0 * (p - q) / n_el).collect();
        let t_bwd = Instant::now();
        // gradients are captured straight into the device buffers (g_dev) with a
        // device-to-device copy: only the host-computed tensors come back as host values
        let grads = {
            let sink = unet::GradSink { bufs: &g_dev };
            unet::backward_into_plan(&gpu, &model, &cache, &d_pred, a.tc, &plan, &mut wc, &sink)?
                .flatten()
        };
        let ms_bwd = t_bwd.elapsed().as_secs_f64() * 1000.0;

        if !loss.is_finite() {
            let bad_pred = pred.iter().filter(|v| !v.is_finite()).count();
            let mut bad_grad: usize = grads.iter().flatten().filter(|v| !v.is_finite()).count();
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                bad_grad += g_dev[i].to_vec()?.iter().filter(|v| !v.is_finite()).count();
            }
            let mut bad_w = 0usize;
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                bad_w += w_dev[i].to_vec()?.iter().filter(|v| !v.is_finite()).count();
            }
            return Err(format!(
                "step {step}: non-finite loss {loss} at t={ts:?} (tc={}): pred {bad_pred}/{} non-finite, grads {bad_grad}, weights {bad_w}",
                a.tc,
                pred.len()
            ));
        }

        step += 1;
        // linear LR warmup (same idea as the Python trainer's --warmup-steps)
        let lr_now = if a.warmup > 0 && step < a.warmup {
            a.lr * (step as f32 / a.warmup as f32)
        } else {
            a.lr
        };
        let t_opt = Instant::now();
        for i in 0..n_tensors {
            // only the host-computed gradients still need an upload (the time MLP); the
            // tp_w / tp_b gradients are device-computed and already in g_dev via the sink,
            // so their host vector is empty
            if host_flags.get(i).copied().unwrap_or(false)
                && !weights[i].is_empty()
                && grads[i].len() == weights[i].len()
            {
                g_dev[i].copy_from(&grads[i])?;
            }
        }
        kernels::adamw_ema_multi_raw(
            &gpu,
            d_wp.ptr(),
            d_gp.ptr(),
            d_mp.ptr(),
            d_vp.ptr(),
            d_ep.ptr(),
            d_lp.ptr(),
            n_tensors,
            lr_now,
            0.9,
            0.999,
            1e-8,
            a.wd,
            1.0 - 0.9f32.powi(step as i32),
            1.0 - 0.999f32.powi(step as i32),
            a.ema,
        )?;
        let ms_opt = t_opt.elapsed().as_secs_f64() * 1000.0;
        // No per-step weight sync: the WeightCache reads the device weights directly
        // (wt_conv3_dev / wt_dx3_dev / wt_1x1_dev), so the host copy is only refreshed
        // when a checkpoint or a sample is written.
        let ms_sync = if dev_weights {
            let t_sync = Instant::now();
            for &i in &host_idx {
                weights[i] = w_dev[i].to_vec()?;
            }
            unet::refresh_host_tensors(&mut model, &weights)?;
            t_sync.elapsed().as_secs_f64() * 1000.0
        } else {
            let t_sync = Instant::now();
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                weights[i] = w_dev[i].to_vec()?;
            }
            unet::set_weights(&mut model, &weights)?;
            t_sync.elapsed().as_secs_f64() * 1000.0
        };

        loss_acc += loss as f64;
        loss_n += 1;
        let ms_step = t0.elapsed().as_secs_f64() * 1000.0 / (step - start_step) as f64;
        bar.set_postfix(&format!("loss {loss:.4}  {ms_step:.0} ms/step"));
        if step % a.log_every.max(1) == 0 || step == a.steps {
            let ms = ms_step;
            let t_lo = *ts.iter().min().unwrap_or(&0);
            let t_hi = *ts.iter().max().unwrap_or(&0);
            // gradient / weight RMS of a few tensors: if the conv weights stop moving
            // while the loss is flat, the gradients are not reaching them
            let rms = |v: &[f32]| -> f64 {
                if v.is_empty() {
                    return 0.0;
                }
                (v.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / v.len() as f64).sqrt()
            };
            // is the prediction actually correlated with the target? corr ~ 0 with
            // loss = 1 + rms^2 means the model output is a constant (collapse)
            let (mut pn, mut pp, mut nn) = (0f64, 0f64, 0f64);
            for (p, q) in pred.iter().zip(&noise) {
                let (p, q) = (*p as f64, *q as f64);
                pn += p * q;
                pp += p * p;
                nn += q * q;
            }
            let corr = if pp > 0.0 && nn > 0.0 { pn / (pp * nn).sqrt() } else { 0.0 };
            let p_rms = (pp / pred.len().max(1) as f64).sqrt();
            let mut g_rms = Vec::new();
            let mut w_rms = Vec::new();
            for i in [6usize, 8, 20, 100] {
                if i >= n_tensors || weights[i].is_empty() {
                    continue;
                }
                g_rms.push(rms(&g_dev[i].to_vec()?));
                w_rms.push(rms(&w_dev[i].to_vec()?));
            }
            bar.println(&format!(
                "step {step:>6}  loss {:8.4}  {ms:7.1} ms/step  t={t_lo}..{t_hi} (per image)  \
                 by t: low {:7.3} | mid {:7.3} | high {:7.3}  \
                 [fwd {ms_fwd:6.1} bwd {ms_bwd:6.1} opt {ms_opt:5.1} sync {ms_sync:5.1}]  \
                 corr {corr:6.3} p_rms {p_rms:5.2}  g {} | w {}",
                loss_acc / loss_n as f64,
                t_bins[0] / t_bin_n[0].max(1) as f64,
                t_bins[1] / t_bin_n[1].max(1) as f64,
                t_bins[2] / t_bin_n[2].max(1) as f64,
                g_rms.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(","),
                w_rms.iter().map(|v| format!("{v:.2e}")).collect::<Vec<_>>().join(","),
            ));
            loss_acc = 0.0;
            loss_n = 0;
            t_bins = [0f64; 3];
            t_bin_n = [0usize; 3];
        }
        bar.inc(1);
        if a.save_every > 0 && step % a.save_every == 0 {
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                weights[i] = w_dev[i].to_vec()?;
                m[i] = m_dev[i].to_vec()?;
                v[i] = v_dev[i].to_vec()?;
                ema[i] = ema_dev[i].to_vec()?;
            }
            ffhq_diffusion_rs::ckpt::save(&ckpt, step, rng.0, &weights, &m, &v, &ema)?;
            bar.println(&format!("  checkpoint -> {ckpt}"));
        }
        if a.sample_every > 0 && step % a.sample_every == 0 {
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                ema[i] = ema_dev[i].to_vec()?;
            }
            unet::set_weights(&mut ema_model, &ema)?;
            let path = format!("{}/sample_{:06}.ppm", a.out, step);
            sample_grid(&gpu, &ema_model, &ab, a.sample_steps, a.sample_count, a.seed, &path)?;
            bar.println(&format!("  sample -> {path}"));
        }
    }

    bar.finish();
    for i in 0..n_tensors {
        if weights[i].is_empty() {
            continue;
        }
        weights[i] = w_dev[i].to_vec()?;
        m[i] = m_dev[i].to_vec()?;
        v[i] = v_dev[i].to_vec()?;
        ema[i] = ema_dev[i].to_vec()?;
    }
    ffhq_diffusion_rs::ckpt::save(&ckpt, step, rng.0, &weights, &m, &v, &ema)?;
    println!("done: {step} steps, checkpoint at {ckpt}");
    if ffhq_diffusion_rs::prof::enabled() {
        ffhq_diffusion_rs::prof::report("training");
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
