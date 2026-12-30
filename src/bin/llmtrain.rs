//! Trainer for the tiny decoder-only LLM in `ffhq_diffusion_rs::llm_model`.
//!
//! Reads a byte-level token file (`data/text.bin`, one byte per token, vocab 256) produced
//! by `tools/fetch_text.py`, trains on random windows of `--seq` tokens and saves a
//! checkpoint to `<out>/last.bin`.

use ffhq_diffusion_rs::cli;
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::jepa::{self, JepaConfig, JepaDev, JepaDevGrads, JepaPredictor};
use ffhq_diffusion_rs::gpu::Buffer;
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::llm_model::{
    adamw_step, backward_dev_batch_with, forward_dev, forward_dev_batch, generate, load_ckpt,
    save_ckpt, LlmCkpt, LlmConfig, LlmDev, LlmDevGrads, LlmWeights,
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
    jepa_lambda: f32,
    jepa_horizon: usize,
    jepa_hidden: usize,
    /// vocabulary size: 256 = byte-level (the corpus is a byte file), > 256 = BPE (the
    /// corpus is a u32 token file from `tools/bpe.py encode`)
    vocab: usize,
    /// directory with vocab.bin / merges.bin (for the sample prompt), optional
    bpe: String,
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
        jepa_lambda: 0.0,
        jepa_horizon: 8,
        jepa_hidden: 256,
        vocab: 256,
        bpe: String::new(),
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
            "--jepa-lambda" => a.jepa_lambda = cli::f32_arg(&val, "--jepa-lambda")?,
            "--jepa-horizon" => a.jepa_horizon = cli::usize_arg(&val, "--jepa-horizon")?,
            "--jepa-hidden" => a.jepa_hidden = cli::usize_arg(&val, "--jepa-hidden")?,
            "--vocab" => a.vocab = cli::usize_arg(&val, "--vocab")?,
            "--bpe" => a.bpe = val,
            "--size" => {
                let p = LlmConfig::preset(&val).ok_or_else(|| {
                    format!("--size must be tiny, small, medium, large or xl, got {val}")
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
                     \x20     [--seq N] [--lr F] [--wd F] [--size tiny|small|medium|large|xl]\n\
                     \x20     [--layers N] [--d-model N] [--heads N]\n\
                     \x20     [--d-ff N] [--log-every N] [--save-every N] [--seed N] [--resume]\n\
                     \x20     [--warmup N] [--val-every N] [--sample-every N]\n\
                     \x20     [--jepa-lambda F] [--jepa-horizon N] [--jepa-hidden N]"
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

/// Random-access window reader over the corpus. The file is not loaded into memory, so a
/// 1.8 GB corpus costs no RAM (the windows are 128 tokens each).
///
/// `width` is the bytes per token: 1 for the byte-level file (`data/text.bin`), 4 for a
/// pre-tokenized BPE file of u32 LE ids (`tools/bpe.py encode`).
struct Corpus {
    file: fs::File,
    len: usize,
    width: usize,
}

impl Corpus {
    fn open(path: &str, width: usize) -> Result<Corpus, String> {
        let file = fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let bytes = file
            .metadata()
            .map_err(|e| format!("stat {path}: {e}"))?
            .len() as usize;
        Ok(Corpus {
            file,
            len: bytes / width,
            width,
        })
    }

    /// (tokens, targets) for the window starting at `pos`; targets are shifted by one.
    fn window(&mut self, pos: usize, seq: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        use std::io::{Read, Seek, SeekFrom};
        let n = seq + 1;
        let mut buf = vec![0u8; n * self.width];
        self.file
            .seek(SeekFrom::Start((pos * self.width) as u64))
            .map_err(|e| format!("seek {pos}: {e}"))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read {pos}: {e}"))?;
        let id = |i: usize| -> u32 {
            if self.width == 1 {
                buf[i] as u32
            } else {
                let o = i * 4;
                u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
            }
        };
        let tokens: Vec<u32> = (0..seq).map(id).collect();
        let targets: Vec<u32> = (1..n).map(id).collect();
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
        vocab: a.vocab,
        d_model: a.d_model,
        n_layers: a.layers,
        n_heads: a.heads,
        d_ff: a.d_ff,
        seq: a.seq,
    };
    if cfg.d_model % cfg.n_heads != 0 {
        return Err("d-model must be divisible by heads".to_string());
    }

    // a vocab above 256 means a BPE corpus: the file is u32 token ids, not bytes
    let width = if a.vocab > 256 { 4 } else { 1 };
    let bpe = if a.bpe.is_empty() {
        None
    } else {
        let b = ffhq_diffusion_rs::bpe::Bpe::load(&a.bpe)?;
        println!("bpe: {} tokens from {}", b.len(), a.bpe);
        Some(b)
    };
    let mut corpus = Corpus::open(&a.data, width)?;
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
        "dataset: {} tokens ({}, vocab {}), batch {} -> {} tokens/step",
        data_len,
        if width == 1 {
            "byte-level"
        } else {
            "u32 token file"
        },
        a.vocab,
        a.batch,
        a.batch * a.seq
    );

    let mut w = LlmWeights::init(&cfg, a.seed);
    let mut flat = w.to_flat(&cfg);
    let mut start_step = 0usize;
    let mut resume_m: Option<Vec<f32>> = None;
    let mut resume_v: Option<Vec<f32>> = None;
    let mut resume_rng: Option<u64> = None;
    let ckpt = format!("{}/last.bin", a.out);
    if a.resume {
        // --resume must never silently start over: a missing or mismatched checkpoint is
        // an error, because the next save would overwrite the work
        let ck = load_ckpt(&ckpt).map_err(|e| format!("--resume: {e}"))?;
        if let Some(why) = ck.config_mismatch(&cfg) {
            return Err(format!("--resume: {why}"));
        }
        if ck.flat.len() != flat.len() {
            return Err(format!(
                "--resume: checkpoint has {} parameters, this model has {}",
                ck.flat.len(),
                flat.len()
            ));
        }
        if ck.steps != 0 && ck.steps != a.steps {
            println!(
                "warning: checkpoint was run with --steps {} (now {}); the LR schedule will differ",
                ck.steps, a.steps
            );
        }
        if ck.warmup != 0 && ck.warmup != a.warmup {
            println!("warning: checkpoint --warmup {} (now {})", ck.warmup, a.warmup);
        }
        if ck.lr != 0.0 && (ck.lr - a.lr).abs() > 1e-9 {
            println!("warning: checkpoint --lr {} (now {})", ck.lr, a.lr);
        }
        flat = ck.flat;
        start_step = ck.step;
        resume_m = Some(ck.m);
        resume_v = Some(ck.v);
        resume_rng = Some(ck.rng);
        println!("resumed from {ckpt} at step {start_step} (weights, m, v, rng)");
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

    // JEPA side loss (off unless --jepa-lambda > 0): a small predictor MLP guesses the
    // hidden state `horizon` positions ahead, cosine loss with a stop-grad target.
    let jcfg = JepaConfig {
        horizon: a.jepa_horizon,
        lambda: a.jepa_lambda,
        hidden: a.jepa_hidden,
    };
    let jpath = format!("{}/jepa.bin", a.out);
    let mut jpred: Option<JepaPredictor> = None;
    let mut jm: Vec<f32> = Vec::new();
    let mut jv: Vec<f32> = Vec::new();
    if a.jepa_lambda > 0.0 {
        jcfg.check(a.seq)?;
        let loaded = if a.resume {
            load_jepa(&jpath, cfg.d_model, a.jepa_hidden)
        } else {
            None
        };
        match loaded {
            Some((p, m, v)) => {
                println!("jepa predictor resumed from {jpath} (weights, m, v)");
                jpred = Some(p);
                jm = m;
                jv = v;
            }
            None => {
                if a.resume {
                    println!("warning: no JEPA predictor in {jpath}; starting a fresh one");
                }
                jpred = Some(JepaPredictor::init(cfg.d_model, a.jepa_hidden, a.seed ^ 0x4a45_5041));
            }
        }
        let p = jpred.as_ref().unwrap();
        println!(
            "jepa: lambda {} horizon {} hidden {} ({} predictor params)",
            jcfg.lambda,
            jcfg.horizon,
            jcfg.hidden,
            p.n_params()
        );
    }
    let mut jflat: Vec<f32> = jpred.as_ref().map(|p| p.to_flat()).unwrap_or_default();
    if jm.len() != jflat.len() {
        jm = vec![0f32; jflat.len()];
        jv = vec![0f32; jflat.len()];
    }
    let mut jgrad = vec![0f32; jflat.len()];
    // device copy of the predictor + its device gradient buffers (re-uploaded each step)
    let mut jdev: Option<JepaDev> = None;
    let mut jgrads: Option<JepaDevGrads> = None;

    // Device-resident training state: weights, gradients and the AdamW moments live on
    // the GPU for the whole run. Per step nothing crosses PCIe except one float (the
    // gradient norm) and one float (the loss); the host `flat`/`w` are refreshed only
    // when a checkpoint or a sample needs them.
    let dev = LlmDev::upload(&gpu, &cfg, &w)?;
    let mut dgrads = LlmDevGrads::zeros(&gpu, &cfg)?;
    let mdev = match resume_m.as_ref() {
        Some(m) => LlmDevGrads::from_flat(&gpu, &cfg, m)?,
        None => LlmDevGrads::zeros(&gpu, &cfg)?,
    };
    let vdev = match resume_v.as_ref() {
        Some(v) => LlmDevGrads::from_flat(&gpu, &cfg, v)?,
        None => LlmDevGrads::zeros(&gpu, &cfg)?,
    };
    let norm_acc = Buffer::zeros(&gpu, 1)?;
    let loss_acc = Buffer::zeros(&gpu, 1)?;

    let mut rng = match resume_rng {
        Some(r) => Rng(r),
        None => Rng(a.seed.wrapping_add(0x9e3779b97f4a7c15)),
    };
    let t0 = Instant::now();
    let mut run_loss = 0f32;
    let mut run_n = 0usize;

    let mut bar = Progress::new(a.steps.saturating_sub(start_step), "llm").with_unit("steps");
    for step in start_step..a.steps {
        // zero the gradient buffers on the device (a fill kernel, no host vector)
        for b in dgrads.each() {
            kernels::fill_f32_raw(&gpu, b.ptr(), b.len, 0.0)?;
        }
        kernels::fill_f32_raw(&gpu, loss_acc.ptr(), 1, 0.0)?;
        if let Some(p) = jpred.as_ref() {
            jdev = Some(JepaDev::upload(&gpu, p)?);
            jgrads = Some(JepaDevGrads::zeros(&gpu, cfg.d_model, a.jepa_hidden)?);
        }
        let mut jloss_sum = 0f32;
        // one batched pass over the whole batch: `batch` sequences of `seq` tokens, so the
        // linear layers see batch*seq rows and attention runs batch*heads blocks
        let mut tokens: Vec<u32> = Vec::with_capacity(a.batch * a.seq);
        let mut targets: Vec<u32> = Vec::with_capacity(a.batch * a.seq);
        for _ in 0..a.batch {
            let pos = rng.below(train_len - a.seq - 1);
            let (tk, tg) = corpus.window(pos, a.seq)?;
            tokens.extend_from_slice(&tk);
            targets.extend_from_slice(&tg);
        }
        let cache =
            forward_dev_batch(&gpu, &cfg, &dev, &tokens, &targets, a.batch, a.seq, &loss_acc)?;
        // the JEPA term is per sequence: its target must stay inside one sequence
        let dh_extra = if let (Some(jd), Some(jg)) = (jdev.as_ref(), jgrads.as_mut()) {
            let per = a.seq * cfg.d_model;
            let dh_all = Buffer::zeros(&gpu, a.batch * per)?;
            for bi in 0..a.batch {
                let off = bi * per;
                let hptr = cache.hf.ptr() + (off * 4) as u64;
                let (jl, dh) = jepa::jepa_term_dev_ptr(
                    &gpu, jd, hptr, a.seq, cfg.d_model, &jcfg, jg,
                )?;
                jloss_sum += jl;
                dh.copy_slice_to(0, &dh_all, off, per)?;
            }
            Some(dh_all)
        } else {
            None
        };
        backward_dev_batch_with(&gpu, &cfg, &dev, &cache, &mut dgrads, dh_extra.as_ref())?;
        // gradient scale and global-norm clip on the device
        kernels::fill_f32_raw(&gpu, norm_acc.ptr(), 1, 0.0)?;
        for b in dgrads.each() {
            kernels::sumsq_f32_raw(&gpu, b.ptr(), norm_acc.ptr(), b.len)?;
        }
        // the batched cross-entropy divides by rows = batch*seq, so the gradient is
        // already a batch mean: no extra 1/batch
        let norm = norm_acc.to_vec()?[0].max(0.0).sqrt();
        let mut factor = 1.0f32;
        if norm > 1.0 {
            factor = 1.0 / norm;
        }
        if factor != 1.0 {
            for b in dgrads.each() {
                kernels::scale_f32_raw(&gpu, b.ptr(), b.ptr(), b.len, factor)?;
            }
        }
        let lr = lr_at(step);
        {
            let wb = dev.each();
            let gb = dgrads.each();
            let mb = mdev.each();
            let vb = vdev.each();
            for i in 0..wb.len() {
                kernels::adamw_step_raw(
                    &gpu,
                    wb[i].ptr(),
                    gb[i].ptr(),
                    mb[i].ptr(),
                    vb[i].ptr(),
                    wb[i].len,
                    lr,
                    0.9,
                    0.999,
                    1e-8,
                    a.wd,
                    step + 1,
                )?;
            }
        }
        // the lm head reads the embedding, so its transpose must follow the update
        dev.refresh_embed_t(&gpu, &cfg)?;

        if let (Some(p), Some(jg)) = (jpred.as_mut(), jgrads.as_ref()) {
            // lambda is already in dpred (jepa_term_dev scales by lambda / n), so only the
            // batch mean is left; the grads were accumulated in device buffers
            let gd = jg.download()?;
            if gd.len() != jgrad.len() {
                return Err(format!(
                    "jepa gradient length {} != predictor params {}",
                    gd.len(),
                    jgrad.len()
                ));
            }
            jgrad.copy_from_slice(&gd);
            let js = 1.0 / a.batch as f32;
            for g in jgrad.iter_mut() {
                *g *= js;
            }
            let jn = jgrad.iter().map(|g| g * g).sum::<f32>().sqrt();
            if jn > 1.0 {
                let k = 1.0 / jn;
                for g in jgrad.iter_mut() {
                    *g *= k;
                }
            }
            adamw_step(&mut jflat, &jgrad, &mut jm, &mut jv, step + 1, lr, 0.9, 0.999, 1e-8, 0.0);
            *p = JepaPredictor::from_flat(cfg.d_model, a.jepa_hidden, &jflat)?;
            for g in jgrad.iter_mut() {
                *g = 0.0;
            }
        }

        let loss = loss_acc.to_vec()?[0];
        run_loss += loss;
        run_n += 1;
        let ms_step = t0.elapsed().as_secs_f64() * 1000.0 / (step + 1 - start_step) as f64;
        bar.set_postfix(&format!("loss {loss:.4}  lr {lr:.1e}  {ms_step:.0} ms/step"));
        if step % a.log_every == 0 || step + 1 == a.steps {
            let el = t0.elapsed().as_secs_f64();
            let jtxt = if jpred.is_some() {
                format!("  j {:.4}", jloss_sum / a.batch as f32)
            } else {
                String::new()
            };
            bar.println(&format!(
                "step {step:6}  loss {loss:8.4}  avg {:.4}  lr {:.2e}  |g| {norm:.2}  {:.1} ms/step{jtxt}",
                run_loss / run_n as f32,
                lr,
                el * 1000.0 / (step + 1 - start_step) as f64
            ));
            run_loss = 0.0;
            run_n = 0;
        }
        if a.val_every > 0 && !val_windows.is_empty() && (step % a.val_every == 0 || step + 1 == a.steps) {
            // the weights changed this step: upload once, then run the fixed windows
            let vdev = &dev;
            let mut vsum = 0f32;
            let mut h_diag: Option<Vec<f32>> = None;
            for (i, (vt, vtar)) in val_windows.iter().enumerate() {
                let (l, c) = forward_dev(&gpu, &cfg, vdev, vt, vtar)?;
                vsum += l;
                // JEPA diagnostics on the first val window: the no-predictor baseline
                // cosine and the per-dim std of h (collapse check)
                if i == 0 && jpred.is_some() {
                    h_diag = Some(c.hf.to_vec()?);
                }
            }
            let vloss = vsum / val_windows.len() as f32;
            let diag = match h_diag {
                Some(h) => {
                    let bc = jepa::baseline_cosine(&h, a.seq, cfg.d_model, jcfg.horizon);
                    let (m, mn) = jepa::collapse_stats(&h, a.seq, cfg.d_model);
                    format!("  base cos {bc:.3}  std {m:.3}/{mn:.3}")
                }
                None => String::new(),
            };
            bar.println(&format!(
                "        val loss {:.4}  (ppl {:.1})  over {} fixed windows{diag}",
                vloss,
                vloss.exp(),
                val_windows.len()
            ));
        }
        if a.sample_every > 0 && step % a.sample_every == 0 {
            refresh_host(&gpu, &cfg, &dev, &mut flat, &mut w)?;
            let prompt: Vec<u32> = match &bpe {
                Some(b) => b.encode("Once upon a time"),
                None => b"Once upon a time".iter().map(|&b| b as u32).collect(),
            };
            let out = generate(&gpu, &cfg, &w, &prompt, 60, 0.8, 40, step as u64);
            let text: Vec<u8> = match &bpe {
                Some(b) => b.decode(&out),
                None => out.iter().map(|&t| t as u8).collect(),
            };
            bar.println(&format!(
                "        sample: {}",
                String::from_utf8_lossy(&text).replace('\n', " ")
            ));
        }
        bar.inc(1);
        if (step + 1) % a.save_every == 0 || step + 1 == a.steps {
            refresh_host(&gpu, &cfg, &dev, &mut flat, &mut w)?;
            let ck = LlmCkpt {
                cfg,
                step: step + 1,
                steps: a.steps,
                warmup: a.warmup,
                lr: a.lr,
                rng: rng.0,
                flat: flat.clone(),
                m: mdev.download()?,
                v: vdev.download()?,
            };
            save_ckpt(&ckpt, &ck)?;
            if let Some(p) = jpred.as_ref() {
                save_jepa(&jpath, cfg.d_model, a.jepa_hidden, &p.to_flat(), &jm, &jv)?;
            }
            let mut f = fs::File::create(format!("{}/last.txt", a.out))
                .map_err(|e| format!("write step file: {e}"))?;
            writeln!(f, "{}", step + 1).ok();
        }
    }
    bar.finish();
    println!("done: {} steps in {:.1} s", a.steps, t0.elapsed().as_secs_f64());
    Ok(())
}

/// `JEPA2` + d + hidden + n + n weights + n m + n v (f32 LE). Written to `<path>.tmp`
/// and renamed.
fn save_jepa(
    path: &str,
    d: usize,
    hidden: usize,
    flat: &[f32],
    m: &[f32],
    v: &[f32],
) -> Result<(), String> {
    let n = flat.len();
    if m.len() != n || v.len() != n {
        return Err(format!("save_jepa: {n} weights, {} m, {} v", m.len(), v.len()));
    }
    let mut buf = Vec::with_capacity(24 + n * 12);
    buf.extend_from_slice(b"JEPA2\0\0\0");
    buf.extend_from_slice(&(d as u32).to_le_bytes());
    buf.extend_from_slice(&(hidden as u32).to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    for set in [flat, m, v] {
        for x in set {
            buf.extend_from_slice(&x.to_le_bytes());
        }
    }
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, &buf).map_err(|e| format!("save {tmp}: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {tmp} -> {path}: {e}"))
}

/// Read a `JEPA2` predictor: `(predictor, m, v)`.
fn load_jepa(path: &str, d: usize, hidden: usize) -> Option<(JepaPredictor, Vec<f32>, Vec<f32>)> {
    let buf = fs::read(path).ok()?;
    if buf.len() < 24 || &buf[0..5] != b"JEPA2" {
        return None;
    }
    let u = |i: usize| -> usize {
        u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) as usize
    };
    if u(8) != d || u(12) != hidden {
        return None;
    }
    let n = u(16);
    if buf.len() < 24 + n * 12 {
        return None;
    }
    let take = |off: usize| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let o = off + i * 4;
                f32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]])
            })
            .collect()
    };
    let flat = take(24);
    let m = take(24 + n * 4);
    let v = take(24 + n * 8);
    let p = JepaPredictor::from_flat(d, hidden, &flat).ok()?;
    Some((p, m, v))
}

/// Pull the device weights back into the host mirror (`flat` / `w`). Only needed when a
/// checkpoint or a sample is written; the training loop never reads them.
fn refresh_host(
    _gpu: &Gpu,
    cfg: &LlmConfig,
    dev: &LlmDev,
    flat: &mut Vec<f32>,
    w: &mut LlmWeights,
) -> Result<(), String> {
    let f = dev.download()?;
    if f.len() != flat.len() {
        return Err(format!(
            "weight download {} != params {}",
            f.len(),
            flat.len()
        ));
    }
    flat.copy_from_slice(&f);
    *w = LlmWeights::from_flat(cfg, flat);
    Ok(())
}
