//! Text generation from a checkpoint written by `llmtrain` (`runs/llm/last.bin`).
//!
//! The model is rebuilt from the config stored in the checkpoint; generation uses a
//! per-layer KV cache, so each new token is one incremental step.
//!
//!     cargo run --release --bin llmsample -- --ckpt runs/llm/last.bin --prompt "Once upon a time" --tokens 200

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
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        ckpt: "runs/llm/last.bin".to_string(),
        prompt: "Once upon a time".to_string(),
        tokens: 200,
        temp: 0.8,
        top_k: 40,
        seed: 0,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < argv.len() {
        let key = argv[i].clone();
        let flag = matches!(key.as_str(), "--help" | "-h");
        let val: String = if flag {
            String::new()
        } else {
            i += 1;
            match argv.get(i) {
                Some(v) => v.clone(),
                None => return Err(format!("{key} needs a value")),
            }
        };
        match key.as_str() {
            "--ckpt" => a.ckpt = val,
            "--prompt" => a.prompt = val,
            "--tokens" => a.tokens = val.parse().map_err(|_| "bad --tokens".to_string())?,
            "--temp" => a.temp = val.parse().map_err(|_| "bad --temp".to_string())?,
            "--top-k" => a.top_k = val.parse().map_err(|_| "bad --top-k".to_string())?,
            "--seed" => a.seed = val.parse().map_err(|_| "bad --seed".to_string())?,
            "--help" | "-h" => {
                println!(
                    "llmsample [--ckpt runs/llm/last.bin] [--prompt TEXT] [--tokens N]\n\
                     \x20         [--temp F] [--top-k N] [--seed N]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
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

    let (cfg, step, flat) = load_ckpt(&a.ckpt)?;
    let w = LlmWeights::from_flat(&cfg, &flat);
    println!(
        "checkpoint {} (step {}): vocab {} d {} layers {} heads {} ff {}",
        a.ckpt, step, cfg.vocab, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff
    );

    let prompt: Vec<u32> = a.prompt.bytes().map(|b| b as u32).collect();
    if prompt.is_empty() {
        return Err("empty prompt".to_string());
    }
    let mut bar = Progress::new(a.tokens, "generate").with_unit("tok");
    let out = generate_with(
        &gpu, &cfg, &w, &prompt, a.tokens, a.temp, a.top_k, a.seed, |n| bar.inc(n),
    );
    bar.finish();
    let text: Vec<u8> = out.iter().map(|&t| t as u8).collect();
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
