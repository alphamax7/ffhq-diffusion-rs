//! Trainer for the tiny decoder-only LLM in `ffhq_diffusion_rs::llm_model`.
//!
//! Reads a byte-level token file (`data/text.bin`, one byte per token, vocab 256) produced
//! by `tools/fetch_text.py`, trains on random windows of `--seq` tokens and saves a
//! checkpoint to `<out>/last.bin`.

use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::llm_model::{adamw_step, backward, forward, LlmConfig, LlmWeights};
use ffhq_diffusion_rs::print_version;
use std::fs;
use std::io::Write;
use std::time::Instant;

struct Args {
    data: String,
    out: String,
    steps: usize,
    batch: usize,
    seq: usize,
    lr: f32,
    wd: f32,
    log_every: usize,
    save_every: usize,
    seed: u64,
    resume: bool,
    layers: usize,
    d_model: usize,
    heads: usize,
    d_ff: usize,
}

fn default_args() -> Args {
    Args {
        data: "data/text.bin".to_string(),
        out: "runs/llm".to_string(),
        steps: 2000,
        batch: 8,
        seq: 128,
        lr: 3e-4,
        wd: 0.01,
        log_every: 20,
        save_every: 200,
        seed: 1,
        resume: false,
        layers: 4,
        d_model: 192,
        heads: 6,
        d_ff: 512,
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
            "--seq" => a.seq = num(&val, "--seq")?,
            "--layers" => a.layers = num(&val, "--layers")?,
            "--d-model" => a.d_model = num(&val, "--d-model")?,
            "--heads" => a.heads = num(&val, "--heads")?,
            "--d-ff" => a.d_ff = num(&val, "--d-ff")?,
            "--log-every" => a.log_every = num(&val, "--log-every")?,
            "--save-every" => a.save_every = num(&val, "--save-every")?,
            "--seed" => a.seed = val.parse::<u64>().map_err(|_| "bad --seed".to_string())?,
            "--lr" => a.lr = val.parse::<f32>().map_err(|_| "bad --lr".to_string())?,
            "--wd" => a.wd = val.parse::<f32>().map_err(|_| "bad --wd".to_string())?,
            "--resume" => a.resume = true,
            "--help" | "-h" => {
                println!(
                    "llmtrain --data data/text.bin --out runs/llm [--steps N] [--batch N]\n\
                     \x20     [--seq N] [--lr F] [--wd F] [--layers N] [--d-model N] [--heads N]\n\
                     \x20     [--d-ff N] [--log-every N] [--save-every N] [--seed N] [--resume]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }
    Ok(a)
}

fn save_ckpt(path: &str, step: usize, flat: &[f32]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(16 + flat.len() * 4);
    buf.extend_from_slice(b"LLMCKPT1");
    buf.extend_from_slice(&(step as u32).to_le_bytes());
    buf.extend_from_slice(&(flat.len() as u32).to_le_bytes());
    for v in flat {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, &buf).map_err(|e| format!("save {path}: {e}"))
}

fn load_ckpt(path: &str) -> Result<(usize, Vec<f32>), String> {
    let buf = fs::read(path).map_err(|e| format!("load {path}: {e}"))?;
    if buf.len() < 16 || &buf[0..8] != b"LLMCKPT1" {
        return Err("bad checkpoint magic".to_string());
    }
    let step = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    let n = u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]) as usize;
    if buf.len() < 16 + n * 4 {
        return Err("checkpoint truncated".to_string());
    }
    let mut flat = Vec::with_capacity(n);
    for i in 0..n {
        let b = &buf[16 + i * 4..20 + i * 4];
        flat.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    Ok((step, flat))
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        self.0 >> 17
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    print_version();
    let a = parse_args()?;
    let gpu = Gpu::new()?;
    println!("device: {}", gpu.name);

    let cfg = LlmConfig {
        vocab: 256,
        d_model: a.d_model,
        n_layers: a.layers,
        n_heads: a.heads,
        d_ff: a.d_ff,
        seq: a.seq,
    };
    if cfg.d_model % cfg.n_heads != 0 {
        return Err("d-model must be divisible by heads".to_string());
    }

    let data = fs::read(&a.data).map_err(|e| format!("read {}: {e}", a.data))?;
    if data.len() < a.seq + 2 {
        return Err(format!(
            "{} is too small for --seq {} (need at least {} bytes)",
            a.data,
            a.seq,
            a.seq + 2
        ));
    }
    println!(
        "model: {} params, vocab {} d {} layers {} heads {} ff {}; seq {}",
        cfg.n_params(),
        cfg.vocab,
        cfg.d_model,
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_ff,
        cfg.seq
    );
    println!(
        "dataset: {} bytes ({} tokens, byte-level), batch {} -> {} tokens/step",
        data.len(),
        data.len(),
        a.batch,
        a.batch * a.seq
    );

    let mut w = LlmWeights::init(&cfg, a.seed);
    let mut flat = w.to_flat(&cfg);
    let mut m = vec![0f32; flat.len()];
    let mut v = vec![0f32; flat.len()];
    let mut start_step = 0usize;
    let ckpt = format!("{}/last.bin", a.out);
    if a.resume {
        if let Ok((s, f)) = load_ckpt(&ckpt) {
            if f.len() == flat.len() {
                flat = f;
                start_step = s;
                println!("resumed from {ckpt} at step {start_step}");
            } else {
                println!("checkpoint size mismatch, starting fresh");
            }
        }
    }
    w = LlmWeights::from_flat(&cfg, &flat);
    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;

    let mut rng = Rng(a.seed.wrapping_add(0x9e3779b97f4a7c15));
    let t0 = Instant::now();
    let mut acc = vec![0f32; flat.len()];
    let mut run_loss = 0f32;
    let mut run_n = 0usize;

    for step in start_step..a.steps {
        for g in acc.iter_mut() {
            *g = 0.0;
        }
        let mut loss_sum = 0f32;
        for _ in 0..a.batch {
            let pos = rng.below(data.len() - a.seq - 1);
            let tokens: Vec<u32> = data[pos..pos + a.seq].iter().map(|&b| b as u32).collect();
            let targets: Vec<u32> = data[pos + 1..pos + 1 + a.seq]
                .iter()
                .map(|&b| b as u32)
                .collect();
            let out = forward(&gpu, &cfg, &w, &tokens, &targets);
            let g = backward(&gpu, &cfg, &w, &out.cache, &targets);
            for (a, b) in acc.iter_mut().zip(&g) {
                *a += b;
            }
            loss_sum += out.loss;
        }
        let scale = 1.0 / a.batch as f32;
        for g in acc.iter_mut() {
            *g *= scale;
        }
        adamw_step(
            &mut flat, &acc, &mut m, &mut v, step + 1, a.lr, 0.9, 0.999, 1e-8, a.wd,
        );
        w = LlmWeights::from_flat(&cfg, &flat);

        let loss = loss_sum * scale;
        run_loss += loss;
        run_n += 1;
        if step % a.log_every == 0 || step + 1 == a.steps {
            let el = t0.elapsed().as_secs_f64();
            println!(
                "step {step:6}  loss {loss:8.4}  avg {:.4}  lr {:.2e}  {:.1} ms/step",
                run_loss / run_n as f32,
                a.lr,
                el * 1000.0 / (step + 1 - start_step) as f64
            );
            run_loss = 0.0;
            run_n = 0;
        }
        if (step + 1) % a.save_every == 0 || step + 1 == a.steps {
            save_ckpt(&ckpt, step + 1, &flat)?;
            let mut f = fs::File::create(format!("{}/last.txt", a.out))
                .map_err(|e| format!("write step file: {e}"))?;
            writeln!(f, "{}", step + 1).ok();
        }
    }
    println!("done: {} steps in {:.1} s", a.steps, t0.elapsed().as_secs_f64());
    Ok(())
}
