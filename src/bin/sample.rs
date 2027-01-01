//! Sample images from a trained checkpoint.
//!
//!     cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples
//!
//! Loads `last.bin` (weights, AdamW moments, EMA shadow), picks the EMA weights (or the
//! raw ones with `--weights raw`), runs DDIM from pure noise and writes one PNG per image
//! plus a grid (`--ppm` writes P6 PPM instead). The PNG encoder is ~40 lines of std only
//! (stored deflate blocks), so the crate stays dependency-free.

use std::fs;

use std::time::Instant;

use ffhq_diffusion_rs::cli;
use ffhq_diffusion_rs::ckpt;
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas};
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::progress::Progress;
use ffhq_diffusion_rs::unet;

struct Args {
    ckpt: String,
    out: String,
    count: usize,
    steps: usize,
    seed: u64,
    use_ema: bool,
    tc: bool,
    ppm: bool,
    autotune: bool,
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
        ppm: false,
        autotune: false,
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = default_args();
    let mut sc = cli::Scanner::new();
    while let Some((key, val)) = sc.next(&["--no-tc", "--tc", "--ppm", "--autotune", "--help", "-h"])? {
        match key.as_str() {
            "--ckpt" => a.ckpt = val,
            "--out" => a.out = val,
            "--count" => a.count = cli::usize_arg(&val, "--count")?,
            "--steps" => a.steps = cli::usize_arg(&val, "--steps")?,
            "--seed" => a.seed = cli::u64_arg(&val, "--seed")?,
            "--weights" => {
                a.use_ema = match val.as_str() {
                    "ema" => true,
                    "raw" => false,
                    other => return Err(format!("--weights must be ema or raw, got {other}")),
                }
            }
            "--no-tc" => a.tc = false,
            "--tc" => a.tc = true,
            "--ppm" => a.ppm = true,
            "--autotune" => a.autotune = true,
            "--help" | "-h" => {
                println!(
                    "sample --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples\n\
                     \x20     [--count 16] [--steps 50] [--seed 0] [--weights ema|raw]\n\
                     \x20     [--no-tc] [--autotune] [--ppm]   (PNG is the default output)"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(a)
}

/// One [-1, 1] CHW image -> RGB8 rows (size*size*3 bytes).
fn image_rgb(img: &[f32], size: usize) -> Vec<u8> {
    let hw = size * size;
    let mut out = Vec::with_capacity(hw * 3);
    for y in 0..size {
        for x in 0..size {
            for ch in 0..3 {
                let v = img[ch * hw + y * size + x];
                out.push(((v.clamp(-1.0, 1.0) + 1.0) * 127.5) as u8);
            }
        }
    }
    out
}

/// Tile `count` images into a grid; returns (rgb, width, height).
fn grid_rgb(imgs: &[f32], count: usize, size: usize) -> (Vec<u8>, usize, usize) {
    let cols = ((count as f64).sqrt().ceil() as usize).max(1);
    let rows = (count + cols - 1) / cols;
    let (w, h) = (cols * size, rows * size);
    let hw = size * size;
    let mut out = vec![0u8; w * h * 3];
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
                        let o = ((r * size + y) * w + (c * size + x)) * 3 + ch;
                        out[o] = ((v.clamp(-1.0, 1.0) + 1.0) * 127.5) as u8;
                    }
                }
            }
        }
    }
    (out, w, h)
}

/// Write raw RGB8 as a binary PPM (P6).
fn write_ppm(path: &str, rgb: &[u8], w: usize, h: usize) -> Result<(), String> {
    let mut out: Vec<u8> = Vec::with_capacity(rgb.len() + 32);
    out.extend_from_slice(format!("P6\n{w} {h}\n255\n").as_bytes());
    out.extend_from_slice(rgb);
    fs::write(path, &out).map_err(|e| format!("write {path}: {e}"))
}

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn adler32(data: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for &x in data {
        a = (a + x as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn png_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_in = Vec::with_capacity(4 + data.len());
    crc_in.extend_from_slice(kind);
    crc_in.extend_from_slice(data);
    out.extend_from_slice(&crc32(&crc_in).to_be_bytes());
}

/// Write RGB8 as a PNG: 8-bit truecolour, filter 0 per row, zlib stream made of stored
/// (uncompressed) deflate blocks. Valid PNG, no compressor needed.
fn write_png(path: &str, rgb: &[u8], w: usize, h: usize) -> Result<(), String> {
    let mut raw = Vec::with_capacity((w * 3 + 1) * h);
    for y in 0..h {
        raw.push(0u8);
        raw.extend_from_slice(&rgb[y * w * 3..(y + 1) * w * 3]);
    }
    let mut z: Vec<u8> = vec![0x78, 0x01];
    let mut off = 0usize;
    loop {
        let n = (raw.len() - off).min(65535);
        let last = off + n >= raw.len();
        z.push(if last { 1 } else { 0 });
        z.extend_from_slice(&(n as u16).to_le_bytes());
        z.extend_from_slice(&(!(n as u16)).to_le_bytes());
        z.extend_from_slice(&raw[off..off + n]);
        off += n;
        if last {
            break;
        }
    }
    z.extend_from_slice(&adler32(&raw).to_be_bytes());

    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&(w as u32).to_be_bytes());
    ihdr.extend_from_slice(&(h as u32).to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    png_chunk(&mut out, b"IHDR", &ihdr);
    png_chunk(&mut out, b"IDAT", &z);
    png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, &out).map_err(|e| format!("write {path}: {e}"))
}

fn run() -> Result<(), String> {
    ffhq_diffusion_rs::print_version();
    let a = parse_args()?;
    // The kernel plan is a value read once here, at the edge (F11); sample has no
    // kernel-mode flags, so the environment (FFHQ_WINO / FFHQ_F16 / FFHQ_DB) decides.
    let mut plan = unet::KernelPlan::from_env();
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name);

    let (step, _rng, weights, _m, _v, ema) = ckpt::load(&a.ckpt)?;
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
        println!("autotune ({:.1}s): {}", t0.elapsed().as_secs_f64(), parts.join("  "));
        for &(cin, cout) in &shapes {
            if let Some(v) = tuned.variant(cin, cout) {
                plan = plan.with_variant(cin, cout, v);
            }
        }
    }

    // the device NHWC path with a weight cache: ~2.4x the host NCHW path per DDIM step
    let mut wc = unet::WeightCache::new();

    let mut rng = unet::Rng::new(a.seed);
    let mut x = vec![0f32; a.count * per];
    for v in x.iter_mut() {
        *v = rng.normal();
    }

    let t_start = Instant::now();
    let mut bar = Progress::new(seq.len(), "ddim").with_unit("steps");
    for i in 0..seq.len() {
        let t = seq[i];
        let ts = vec![t as f32; a.count];
        let (eps, _cache) =
            unet::forward_with_cache_ts_plan(&gpu, &model, &x, &ts, a.tc, &plan, &mut wc)?;
        if i + 1 == seq.len() {
            let a_t = ab[t] as f32;
            let s1 = (1.0 - a_t).sqrt();
            let s2 = 1.0 / a_t.sqrt();
            for j in 0..x.len() {
                x[j] = ((x[j] - s1 * eps[j]) * s2).clamp(-1.0, 1.0);
            }
        } else {
            x = kernels::ddim_step(&gpu, &x, &eps, ab[t] as f32, ab[seq[i + 1]] as f32, true)?;
        }
        bar.set_postfix(&format!("t={t}"));
        bar.inc(1);
    }
    bar.finish();
    let ms = t_start.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{:.1} ms/step  ({:.1} s for {} steps, {} images)",
        ms / seq.len() as f64,
        ms / 1000.0,
        seq.len(),
        a.count
    );

    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;
    let ext = if a.ppm { "ppm" } else { "png" };
    let mut wbar = Progress::new(a.count, "write").with_unit("img");
    for i in 0..a.count {
        let rgb = image_rgb(&x[i * per..(i + 1) * per], size);
        let path = format!("{}/sample_{:03}.{ext}", a.out, i);
        if a.ppm {
            write_ppm(&path, &rgb, size, size)?;
        } else {
            write_png(&path, &rgb, size, size)?;
        }
        wbar.inc(1);
    }
    wbar.finish();
    let (grgb, gw, gh) = grid_rgb(&x, a.count, size);
    let grid = format!("{}/grid.{ext}", a.out);
    if a.ppm {
        write_ppm(&grid, &grgb, gw, gh)?;
    } else {
        write_png(&grid, &grgb, gw, gh)?;
    }
    println!("wrote {} images + {grid}", a.count);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
