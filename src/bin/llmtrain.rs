//! Trainer for the tiny decoder-only LLM in `ffhq_diffusion_rs::llm_model`.
//!
//! Reads a byte-level token file (`data/text.bin`, one byte per token, vocab 256) produced
//! by `tools/fetch_text.py`, trains on random windows of `--seq` tokens and saves a
//! checkpoint to `<out>/last.bin`.

use ffhq_diffusion_rs::cli;
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::llm_model::{
    adamw_step, backward_dev, forward_dev, generate, load_ckpt, save_ckpt, LlmConfig, LlmDev,
    LlmDevGrads, LlmWeights,
};
use ffhq_diffusion_rs::print_version;
use ffhq_diffusion_rs::progress::Progress;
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
    warmup: usize,
    val_every: usize,
    sample_every: usize,
    layers: usize,
    d_model: usize,
    heads: usize,
    d_ff: usize,
    size: String,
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
        warmup: 100,
        val_every: 100,
        sample_every: 0,
        layers: 4,
        d_model: 192,
        heads: 6,
        d_ff: 512,
        size: "tiny".to_string(),
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = default_args();
    let mut sc = cli::Scanner::new();
    while let Some((key, val)) = sc.next(&["--resume", "--help", "-h"])? {
        match key.as_str() {
            "--data" => a.data = val,
            "--out" => a.out = val,
            "--steps" => a.steps = cli::usize_arg(&val, "--steps")?,
            "--batch" => a.batch = cli::usize_arg(&val, "--batch")?,
            "--seq" => a.seq = cli::usize_arg(&val, "--seq")?,
            "--layers" => a.layers = cli::usize_arg(&val, "--layers")?,
            "--d-model" => a.d_model = cli::usize_arg(&val, "--d-model")?,
            "--heads" => a.heads = cli::usize_arg(&val, "--heads")?,
            "--d-ff" => a.d_ff = cli::usize_arg(&val, "--d-ff")?,
            "--size" => {
                let p = LlmConfig::preset(&val).ok_or_else(|| {
                    format!("--size must be tiny, small, medium or large, got {val}")
                })?;
                a.size = val;
                a.layers = p.n_layers;
                a.d_model = p.d_model;
                a.heads = p.n_heads;
                a.d_ff = p.d_ff;
            }
            "--log-every" => a.log_every = cli::usize_arg(&val, "--log-every")?,
            "--save-every" => a.save_every = cli::usize_arg(&val, "--save-every")?,
            "--warmup" => a.warmup = cli::usize_arg(&val, "--warmup")?,
            "--val-every" => a.val_every = cli::usize_arg(&val, "--val-every")?,
            "--sample-every" => a.sample_every = cli::usize_arg(&val, "--sample-every")?,
            "--seed" => a.seed = cli::u64_arg(&val, "--seed")?,
            "--lr" => a.lr = cli::f32_arg(&val, "--lr")?,
            "--wd" => a.wd = cli::f32_arg(&val, "--wd")?,
            "--resume" => a.resume = true,
            "--help" | "-h" => {
                println!(
                    "llmtrain --data data/text.bin --out runs/llm [--steps N] [--batch N]\n\
                     \x20     [--seq N] [--lr F] [--wd F] [--size tiny|small|medium|large]\n\
                     \x20     [--layers N] [--d-model N] [--heads N]\n\
                     \x20     [--d-ff N] [--log-every N] [--save-every N] [--seed N] [--resume]\n\
                     \x20     [--warmup N] [--val-every N] [--sample-every N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(a)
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

/// Random-access window reader over the byte-level corpus. The file is not loaded into
/// memory, so a 1.8 GB corpus costs no RAM (the windows are 128 bytes each).
struct Corpus {
    file: fs::File,
    len: usize,
}

impl Corpus {
    fn open(path: &str) -> Result<Corpus, String> {
        let file = fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let len = file
            .metadata()
            .map_err(|e| format!("stat {path}: {e}"))?
            .len() as usize;
        Ok(Corpus { file, len })
    }

    /// (tokens, targets) for the window starting at `pos`; targets are shifted by one.
    fn window(&mut self, pos: usize, seq: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        use std::io::{Read, Seek, SeekFrom};
        let mut buf = vec![0u8; seq + 1];
        self.file
            .seek(SeekFrom::Start(pos as u64))
            .map_err(|e| format!("seek {pos}: {e}"))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read {pos}: {e}"))?;
        let tokens: Vec<u32> = buf[..seq].iter().map(|&b| b as u32).collect();
        let targets: Vec<u32> = buf[1..].iter().map(|&b| b as u32).collect();
        Ok((tokens, targets))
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

    let mut corpus = Corpus::open(&a.data)?;
    let data_len = corpus.len;
    if data_len < a.seq + 2 {
        return Err(format!(
            "{} is too small for --seq {} (need at least {} bytes)",
            a.data,
            a.seq,
            a.seq + 2
        ));
    }
    println!(
        "model ({}): {} params, vocab {} d {} layers {} heads {} ff {}; seq {}",
        a.size,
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
        data_len,
        data_len,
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
        match load_ckpt(&ckpt) {
            Ok((c2, st, f)) => {
                if f.len() == flat.len()
                    && c2.d_model == cfg.d_model
                    && c2.n_layers == cfg.n_layers
                {
                    flat = f;
                    start_step = st;
                    println!("resumed from {ckpt} at step {start_step}");
                } else {
                    println!("checkpoint config/size mismatch, starting fresh");
                }
            }
            Err(e) => println!("no usable checkpoint ({e}), starting fresh"),
        }
    }
    w = LlmWeights::from_flat(&cfg, &flat);
    fs::create_dir_all(&a.out).map_err(|e| format!("mkdir {}: {e}", a.out))?;

    // hold out the last 2% (at least 64 KB) of the corpus for validation
    let val_bytes = ((data_len / 50).max(64 * 1024)).min(data_len / 4);
    let train_len = data_len - val_bytes;
    let val_start = train_len;
    println!(
        "split: train {} bytes, val {} bytes ({}..{})",
        train_len,
        val_bytes,
        val_start,
        data_len
    );

    // A fixed validation set: `val_windows` windows spread evenly over the held-out tail.
    // The old code drew one window that moved with the step, so consecutive val losses were
    // not comparable (1.01 at step 1100 then 1.82 at step 1300 for the same weights' run).
    const VAL_WINDOWS: usize = 16;
    let mut val_windows: Vec<(Vec<u32>, Vec<u32>)> = Vec::with_capacity(VAL_WINDOWS);
    if a.val_every > 0 {
        let span = val_bytes.saturating_sub(a.seq + 1).max(1);
        for i in 0..VAL_WINDOWS {
            let off = val_start + (i * span) / VAL_WINDOWS;
            let off = off.min(data_len - a.seq - 1);
            val_windows.push(corpus.window(off, a.seq)?);
        }
        println!("val: {} fixed windows of {} tokens", val_windows.len(), a.seq);
    }

    let lr_at = |step: usize| -> f32 {
        let warm = a.warmup.max(1);
        if step < warm {
            a.lr * (step as f32 + 1.0) / warm as f32
        } else {
            let total = (a.steps.saturating_sub(warm)).max(1);
            let prog = ((step - warm) as f32 / total as f32).min(1.0);
            a.lr * (0.05 + 0.95 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()))
        }
    };

    let mut rng = Rng(a.seed.wrapping_add(0x9e3779b97f4a7c15));
    let t0 = Instant::now();
    let mut acc = vec![0f32; flat.len()];
    let mut run_loss = 0f32;
    let mut run_n = 0usize;

    let mut bar = Progress::new(a.steps.saturating_sub(start_step), "llm").with_unit("steps");
    for step in start_step..a.steps {
        // device-resident path: weights uploaded once per step, gradients accumulated in
        // device buffers across the batch and downloaded once
        let dev = LlmDev::upload(&gpu, &cfg, &w)?;
        let mut dgrads = LlmDevGrads::zeros(&gpu, &cfg)?;
        let mut loss_sum = 0f32;
        for _ in 0..a.batch {
            let pos = rng.below(train_len - a.seq - 1);
            let (tokens, targets) = corpus.window(pos, a.seq)?;
            let (loss, cache) = forward_dev(&gpu, &cfg, &dev, &tokens, &targets)?;
            backward_dev(&gpu, &cfg, &dev, &cache, &mut dgrads)?;
            loss_sum += loss;
        }
        let g = dgrads.download()?;
        if g.len() != acc.len() {
            return Err(format!("gradient length {} != params {}", g.len(), acc.len()));
        }
        acc.copy_from_slice(&g);
        let scale = 1.0 / a.batch as f32;
        for g in acc.iter_mut() {
            *g *= scale;
        }
        // global gradient-norm clip at 1.0
        let norm = acc.iter().map(|g| g * g).sum::<f32>().sqrt();
        if norm > 1.0 {
            let k = 1.0 / norm;
            for g in acc.iter_mut() {
                *g *= k;
            }
        }
        let lr = lr_at(step);
        adamw_step(
            &mut flat, &acc, &mut m, &mut v, step + 1, lr, 0.9, 0.999, 1e-8, a.wd,
        );
        w = LlmWeights::from_flat(&cfg, &flat);

        let loss = loss_sum * scale;
        run_loss += loss;
        run_n += 1;
        let ms_step = t0.elapsed().as_secs_f64() * 1000.0 / (step + 1 - start_step) as f64;
        bar.set_postfix(&format!("loss {loss:.4}  lr {lr:.1e}  {ms_step:.0} ms/step"));
        if step % a.log_every == 0 || step + 1 == a.steps {
            let el = t0.elapsed().as_secs_f64();
            bar.println(&format!(
                "step {step:6}  loss {loss:8.4}  avg {:.4}  lr {:.2e}  |g| {norm:.2}  {:.1} ms/step",
                run_loss / run_n as f32,
                lr,
                el * 1000.0 / (step + 1 - start_step) as f64
            ));
            run_loss = 0.0;
            run_n = 0;
        }
        if a.val_every > 0 && !val_windows.is_empty() && (step % a.val_every == 0 || step + 1 == a.steps) {
            // the weights changed this step: upload once, then run the fixed windows
            let vdev = LlmDev::upload(&gpu, &cfg, &w)?;
            let mut vsum = 0f32;
            for (vt, vtar) in &val_windows {
                let (l, _c) = forward_dev(&gpu, &cfg, &vdev, vt, vtar)?;
                vsum += l;
            }
            let vloss = vsum / val_windows.len() as f32;
            bar.println(&format!(
                "        val loss {:.4}  (ppl {:.1})  over {} fixed windows",
                vloss,
                vloss.exp(),
                val_windows.len()
            ));
        }
        if a.sample_every > 0 && step % a.sample_every == 0 {
            let prompt: Vec<u32> = b"Once upon a time".iter().map(|&b| b as u32).collect();
            let out = generate(&gpu, &cfg, &w, &prompt, 60, 0.8, 40, step as u64);
            let text: Vec<u8> = out.iter().map(|&t| t as u8).collect();
            bar.println(&format!(
                "        sample: {}",
                String::from_utf8_lossy(&text).replace('\n', " ")
            ));
        }
        bar.inc(1);
        if (step + 1) % a.save_every == 0 || step + 1 == a.steps {
            save_ckpt(&ckpt, &cfg, step + 1, &flat)?;
            let mut f = fs::File::create(format!("{}/last.txt", a.out))
                .map_err(|e| format!("write step file: {e}"))?;
            writeln!(f, "{}", step + 1).ok();
        }
    }
    bar.finish();
    println!("done: {} steps in {:.1} s", a.steps, t0.elapsed().as_secs_f64());
    Ok(())
}
