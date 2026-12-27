//! Sample images from a trained checkpoint.
//!
//!     cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples
//!
//! Loads `last.bin` (weights, AdamW moments, EMA shadow), picks the EMA weights (or the
//! raw ones with `--weights raw`), runs DDIM from pure noise and writes one PPM per image
//! plus a grid.

use std::fs;

use ffhq_diffusion_rs::ckpt;
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas};
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

struct Args {
    ckpt: String,
    out: String,
    count: usize,
    steps: usize,
    seed: u64,
    use_ema: bool,
    tc: bool,
}

fn default_args() -> Args {
    Args {
        ckpt: "runs/ffhq64/last.bin".to_string(),
        out: "runs/ffhq64/samples".to_string(),
        count: 16,
        steps: 50,
        seed: 0,
        use_ema: true,
        tc: true,
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = default_args();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let arg = argv[i].as_str();
        let mut val = String::new();
        if let Some(v) = arg.strip_prefix("--") {
            if let Some((_, rhs)) = v.split_once('=') {
                val = rhs.to_string();
            }
        }
        let take = |i: &mut usize| -> Result<String, String> {
            if !val.is_empty() {
                return Ok(val.clone());
            }
            *i += 1;
            argv.get(*i).cloned().ok_or_else(|| format!("{arg}: missing value"))
        };
        match arg.split('=').next().unwrap_or(arg) {
            "--ckpt" => a.ckpt = take(&mut i)?,
            "--out" => a.out = take(&mut i)?,
            "--count" => a.count = take(&mut i)?.parse().map_err(|_| "bad --count".to_string())?,
            "--steps" => a.steps = take(&mut i)?.parse().map_err(|_| "bad --steps".to_string())?,
            "--seed" => a.seed = take(&mut i)?.parse().map_err(|_| "bad --seed".to_string())?,
            "--weights" => {
                a.use_ema = match take(&mut i)?.as_str() {
                    "ema" => true,
                    "raw" => false,
                    other => return Err(format!("--weights must be ema or raw, got {other}")),
                }
            }
            "--no-tc" => a.tc = false,
            "--tc" => a.tc = true,
            "--help" | "-h" => {
                println!(
                    "sample --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples\n\
                     \x20     [--count 16] [--steps 50] [--seed 0] [--weights ema|raw] [--no-tc]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
        i += 1;
    }
    Ok(a)
}

/// Write one [-1, 1] CHW image as a PPM (P6).
fn write_image(path: &str, img: &[f32], size: usize) -> Result<(), String> {
    let hw = size * size;
    let mut out: Vec<u8> = Vec::with_capacity(size * size * 3 + 32);
    out.extend_from_slice(format!("P6\n{size} {size}\n255\n").as_bytes());
    for y in 0..size {
        for x in 0..size {
            for ch in 0..3 {
                let v = img[ch * hw + y * size + x];
                out.push(((v.clamp(-1.0, 1.0) + 1.0) * 127.5) as u8);
            }
        }
    }
    fs::write(path, &out).map_err(|e| format!("write {path}: {e}"))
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

fn run() -> Result<(), String> {
    ffhq_diffusion_rs::print_version();
    let a = parse_args()?;
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name);

    let (step, weights, _m, _v, ema) = ckpt::load(&a.ckpt)?;
    let chosen = if a.use_ema { ema } else { weights };

    let mut model = unet::random_unet(unet::ffhq64_config(), 0);
    unet::set_weights(&mut model, &chosen)?;
    let size = model.cfg.image_size;
    let per = model.cfg.in_ch * size * size;
    println!(
        "checkpoint {} at step {step}: {} weights, {} images, {} DDIM steps, seed {}",
        a.ckpt,
        if a.use_ema { "EMA" } else { "raw" },
        a.count,
        a.steps,
        a.seed
    );

    let ab: Vec<f64> = alphas_cumprod(&cosine_betas(1000, 0.008));
    let last = (ab.len() - 1) as f64;
    let seq: Vec<usize> = (0..a.steps)
        .map(|i| ((1.0 - i as f64 / (a.steps.max(2) as f64 - 1.0)) * last).round() as usize)
        .collect();

    let mut rng = unet::Rng::new(a.seed);
    let mut x = vec![0f32; a.count * per];
    for v in x.iter_mut() {
        *v = rng.normal();
    }

    for i in 0..seq.len() {
        let t = seq[i];
        let eps = unet::forward(&gpu, &model, &x, t as f32, a.tc)?;
        if i + 1 == seq.len() {
            let a_t = ab[t] as f32;
            let s1 = (1.0 - a_t).sqrt();
            let s2 = 1.0 / a_t.sqrt();
            for j in 0..x.len() {
                x[j] = ((x[j] - s1 * eps[j]) * s2).clamp(-1.0, 1.0);
            }
        } else {
            x = kernels::ddim_step(&gpu, &x, &eps, ab[t] as f32, ab[seq[i + 1]] as f32, a.tc)?;
        }
        if (i + 1) % 10 == 0 || i + 1 == seq.len() {
            println!("  ddim {}/{}  t={t}", i + 1, seq.len());
        }
    }

    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;
    for i in 0..a.count {
        let path = format!("{}/sample_{:03}.ppm", a.out, i);
        write_image(&path, &x[i * per..(i + 1) * per], size)?;
    }
    let grid = format!("{}/grid.ppm", a.out);
    write_grid(&grid, &x, a.count, size)?;
    println!("wrote {} images + {grid}", a.count);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
