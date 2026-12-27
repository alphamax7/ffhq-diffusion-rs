//! Train the FFHQ-64 DDPM on the GPU.
//!
//!     cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 2000
//!
//! One step = sample a batch of images, pick one timestep for the batch, noise it,
//! predict the noise with the UNet (tensor-core path), MSE loss, backward, AdamW, EMA.
//! Checkpoints (`<out>/last.bin`) hold weights + AdamW moments + EMA shadow.

use std::fs;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use ffhq_diffusion_rs::data::Dataset;
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas, q_sample};
use ffhq_diffusion_rs::gpu::{Buffer, Gpu};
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
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let key = argv[i].clone();
        let flag = matches!(key.as_str(), "--resume" | "--help" | "-h");
        let val: String = if flag {
            String::new()
        } else {
            i += 1;
            match argv.get(i) {
                Some(v) => v.clone(),
                None => return Err(format!("{key} needs a value")),
            }
        };
        let num = |v: &str, what: &str| -> Result<usize, String> {
            v.parse::<usize>().map_err(|_| format!("bad {what}: {v}"))
        };
        match key.as_str() {
            "--data" => a.data = val,
            "--out" => a.out = val,
            "--steps" => a.steps = num(&val, "--steps")?,
            "--batch" => a.batch = num(&val, "--batch")?,
            "--log-every" => a.log_every = num(&val, "--log-every")?,
            "--save-every" => a.save_every = num(&val, "--save-every")?,
            "--sample-every" => a.sample_every = num(&val, "--sample-every")?,
            "--sample-steps" => a.sample_steps = num(&val, "--sample-steps")?,
            "--sample-count" => a.sample_count = num(&val, "--sample-count")?,
            "--seed" => a.seed = val.parse::<u64>().map_err(|_| "bad --seed".to_string())?,
            "--lr" => a.lr = val.parse::<f32>().map_err(|_| "bad --lr".to_string())?,
            "--warmup" => a.warmup = num(&val, "--warmup")?,
            "--tc" => a.tc = true,
            "--no-tc" => a.tc = false,
            "--wd" => a.wd = val.parse::<f32>().map_err(|_| "bad --wd".to_string())?,
            "--ema" => a.ema = val.parse::<f32>().map_err(|_| "bad --ema".to_string())?,
            "--resume" => a.resume = true,
            "--help" | "-h" => {
                println!(
                    "train --data <file.bin> --out <dir> [--steps N] [--batch N] [--lr F] [--wd F]\n\
                     \x20     [--ema F] [--log-every N] [--save-every N] [--sample-every N]\n\
                     \x20     [--sample-steps N] [--sample-count N] [--seed N] [--resume]\n\
                     \x20     [--warmup N] [--no-tc]  (tensor cores are on by default)"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }
    Ok(a)
}

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn save_checkpoint(
    path: &str,
    step: usize,
    weights: &[Vec<f32>],
    m: &[Vec<f32>],
    v: &[Vec<f32>],
    ema: &[Vec<f32>],
) -> Result<(), String> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"FFHQCHK1");
    write_u32(&mut buf, step as u32);
    write_u32(&mut buf, weights.len() as u32);
    for set in [weights, m, v, ema] {
        for t in set {
            write_u32(&mut buf, t.len() as u32);
            for x in t {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    fs::write(path, &buf).map_err(|e| format!("write {path}: {e}"))
}

fn read_u32(buf: &[u8], p: &mut usize) -> Result<u32, String> {
    if *p + 4 > buf.len() {
        return Err("checkpoint is truncated".to_string());
    }
    let v = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]);
    *p += 4;
    Ok(v)
}

fn read_tensor(buf: &[u8], p: &mut usize) -> Result<Vec<f32>, String> {
    let n = read_u32(buf, p)? as usize;
    if *p + n * 4 > buf.len() {
        return Err("checkpoint is truncated".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = &buf[*p + i * 4..*p + i * 4 + 4];
        out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    *p += n * 4;
    Ok(out)
}

fn load_checkpoint(
    path: &str,
) -> Result<(usize, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>, Vec<Vec<f32>>), String> {
    let mut buf = Vec::new();
    fs::File::open(path)
        .map_err(|e| format!("open {path}: {e}"))?
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {path}: {e}"))?;
    if buf.len() < 16 || &buf[0..8] != b"FFHQCHK1" {
        return Err(format!("{path}: not a checkpoint"));
    }
    let mut p = 8usize;
    let step = read_u32(&buf, &mut p)? as usize;
    let n_tensors = read_u32(&buf, &mut p)? as usize;
    let mut sets = Vec::new();
    for _ in 0..4 {
        let mut set = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            set.push(read_tensor(&buf, &mut p)?);
        }
        sets.push(set);
    }
    let mut it = sets.into_iter();
    let weights = it.next().unwrap();
    let m = it.next().unwrap();
    let v = it.next().unwrap();
    let ema = it.next().unwrap();
    Ok((step, weights, m, v, ema))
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
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name);

    let cfg = unet::ffhq64_config();
    let mut model = unet::random_unet(cfg.clone(), a.seed);
    let mut weights = unet::flatten_weights(&model);
    let n_tensors = weights.len();
    let n_params: usize = weights.iter().map(|t| t.len()).sum();
    let mut m: Vec<Vec<f32>> = weights.iter().map(|t| vec![0f32; t.len()]).collect();
    let mut v: Vec<Vec<f32>> = weights.iter().map(|t| vec![0f32; t.len()]).collect();
    let mut ema: Vec<Vec<f32>> = weights.clone();

    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;
    let ckpt = format!("{}/last.bin", a.out);
    let mut start_step = 0usize;
    if a.resume && Path::new(&ckpt).exists() {
        let (s, w, mm, vv, ee) = load_checkpoint(&ckpt)?;
        if w.len() != n_tensors {
            return Err(format!(
                "checkpoint has {} tensors, model has {n_tensors}",
                w.len()
            ));
        }
        start_step = s;
        weights = w;
        m = mm;
        v = vv;
        ema = ee;
        unet::set_weights(&mut model, &weights)?;
        println!("resumed from {ckpt} at step {s}");
    }
    println!(
        "params: {n_params} in {n_tensors} tensors; steps {start_step}..{}; tc={}",
        a.steps, a.tc
    );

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
    let mut wc = unet::WeightCache::new();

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
    let mut rng = unet::Rng::new(a.seed ^ 0x9e37_79b9_7f4a_7c15);

    let mut ema_model = unet::random_unet(cfg.clone(), a.seed);
    let mut step = start_step;
    let t0 = Instant::now();
    let mut loss_acc = 0f64;
    let mut loss_n = 0usize;
    // per-sample loss split by noise level, so the per-image t schedule can be checked
    let mut t_bins = [0f64; 3];
    let mut t_bin_n = [0usize; 3];

    while step < a.steps {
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

        wc.clear(); // the weights changed last step
        let ts_f: Vec<f32> = ts.iter().map(|&t| t as f32).collect();
        let (pred, cache) =
            unet::forward_with_cache_ts(&gpu, &model, &xt, &ts_f, a.tc, &mut wc)?;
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
        let grads = unet::backward(&gpu, &model, &cache, &d_pred, a.tc, &mut wc)?.flatten();

        if !loss.is_finite() {
            let bad_pred = pred.iter().filter(|v| !v.is_finite()).count();
            let bad_grad: usize = grads.iter().flatten().filter(|v| !v.is_finite()).count();
            let bad_w: usize = weights.iter().flatten().filter(|v| !v.is_finite()).count();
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
        for i in 0..n_tensors {
            let len = weights[i].len();
            if len == 0 {
                continue;
            }
            g_dev[i].copy_from(&grads[i])?;
            kernels::adamw_step_raw(
                &gpu,
                w_dev[i].ptr(),
                g_dev[i].ptr(),
                m_dev[i].ptr(),
                v_dev[i].ptr(),
                len,
                lr_now,
                0.9,
                0.999,
                1e-8,
                a.wd,
                step,
            )?;
            kernels::ema_update_raw(&gpu, ema_dev[i].ptr(), w_dev[i].ptr(), len, a.ema)?;
        }
        for i in 0..n_tensors {
            if weights[i].is_empty() {
                continue;
            }
            weights[i] = w_dev[i].to_vec()?;
        }
        unet::set_weights(&mut model, &weights)?;

        loss_acc += loss as f64;
        loss_n += 1;
        if step % a.log_every.max(1) == 0 || step == a.steps {
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / (step - start_step) as f64;
            let t_lo = *ts.iter().min().unwrap_or(&0);
            let t_hi = *ts.iter().max().unwrap_or(&0);
            println!(
                "step {step:>6}  loss {:8.4}  {ms:7.1} ms/step  t={t_lo}..{t_hi} (per image)  \
                 by t: low {:7.3} | mid {:7.3} | high {:7.3}",
                loss_acc / loss_n as f64,
                t_bins[0] / t_bin_n[0].max(1) as f64,
                t_bins[1] / t_bin_n[1].max(1) as f64,
                t_bins[2] / t_bin_n[2].max(1) as f64,
            );
            loss_acc = 0.0;
            loss_n = 0;
            t_bins = [0f64; 3];
            t_bin_n = [0usize; 3];
        }
        if a.save_every > 0 && step % a.save_every == 0 {
            for i in 0..n_tensors {
                if weights[i].is_empty() {
                    continue;
                }
                m[i] = m_dev[i].to_vec()?;
                v[i] = v_dev[i].to_vec()?;
                ema[i] = ema_dev[i].to_vec()?;
            }
            save_checkpoint(&ckpt, step, &weights, &m, &v, &ema)?;
            println!("  checkpoint -> {ckpt}");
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
            println!("  sample -> {path}");
        }
    }

    for i in 0..n_tensors {
        if weights[i].is_empty() {
            continue;
        }
        m[i] = m_dev[i].to_vec()?;
        v[i] = v_dev[i].to_vec()?;
        ema[i] = ema_dev[i].to_vec()?;
    }
    save_checkpoint(&ckpt, step, &weights, &m, &v, &ema)?;
    println!("done: {step} steps, checkpoint at {ckpt}");
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
