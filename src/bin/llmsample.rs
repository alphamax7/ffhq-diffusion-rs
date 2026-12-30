//! Text generation from a checkpoint written by `llmtrain` (`runs/llm/last.bin`).
//!
//! The model is rebuilt from the config stored in the checkpoint; generation uses a
//! per-layer KV cache, so each new token is one incremental step.
//!
//!     cargo run --release --bin llmsample -- --ckpt runs/llm/last.bin --prompt "Once upon a time" --tokens 200

use ffhq_diffusion_rs::cli;
use ffhq_diffusion_rs::gpu::Gpu;
use ffhq_diffusion_rs::llm_model::{generate_with, load_ckpt, LlmWeights};
use ffhq_diffusion_rs::print_version;
use ffhq_diffusion_rs::progress::Progress;

struct Args {
    ckpt: String,
    prompt: String,
    tokens: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
    /// BPE vocabulary directory (vocab.bin + merges.bin); without it the model is byte-level
    bpe: String,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        ckpt: "runs/llm/last.bin".to_string(),
        prompt: "Once upon a time".to_string(),
        tokens: 200,
        temp: 0.8,
        top_k: 40,
        seed: 0,
        bpe: String::new(),
    };
    let mut sc = cli::Scanner::new();
    while let Some((key, val)) = sc.next(&["--help", "-h"])? {
        match key.as_str() {
            "--ckpt" => a.ckpt = val,
            "--prompt" => a.prompt = val,
            "--tokens" => a.tokens = cli::usize_arg(&val, "--tokens")?,
            "--temp" => a.temp = cli::f32_arg(&val, "--temp")?,
            "--top-k" => a.top_k = cli::usize_arg(&val, "--top-k")?,
            "--seed" => a.seed = cli::u64_arg(&val, "--seed")?,
            "--bpe" => a.bpe = val,
            "--help" | "-h" => {
                println!(
                    "llmsample [--ckpt runs/llm/last.bin] [--prompt TEXT] [--tokens N]\n\
                     \x20         [--temp F] [--top-k N] [--seed N] [--bpe DIR]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
    }
    Ok(a)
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

    let ck = load_ckpt(&a.ckpt)?;
    let cfg = ck.cfg;
    let w = LlmWeights::from_flat(&cfg, &ck.flat);
    println!(
        "checkpoint {} (step {}): vocab {} d {} layers {} heads {} ff {}",
        a.ckpt, ck.step, cfg.vocab, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff
    );

    let bpe = if a.bpe.is_empty() {
        None
    } else {
        Some(ffhq_diffusion_rs::bpe::Bpe::load(&a.bpe)?)
    };
    let prompt: Vec<u32> = match &bpe {
        Some(b) => b.encode(&a.prompt),
        None => a.prompt.bytes().map(|b| b as u32).collect(),
    };
    if prompt.is_empty() {
        return Err("empty prompt".to_string());
    }
    let mut bar = Progress::new(a.tokens, "generate").with_unit("tok");
    let out = generate_with(
        &gpu, &cfg, &w, &prompt, a.tokens, a.temp, a.top_k, a.seed, |n| bar.inc(n),
    );
    bar.finish();
    let text: Vec<u8> = match &bpe {
        Some(b) => b.decode(&out),
        None => out.iter().map(|&t| t as u8).collect(),
    };
    println!("---");
    println!("{}", String::from_utf8_lossy(&text));
    println!("---");
    println!(
        "{} tokens, temp {:.2}, top-k {}",
        out.len(),
        a.temp,
        a.top_k
    );
    Ok(())
}
