//! Byte-level BPE trainer and tokenizer (the Rust replacement for `tools/bpe.py`).
//!
//!     cargo run --release --bin bpetool -- train  --text data/TinyStories-train.txt --out data/bpe --vocab 4096 --mb 40
//!     cargo run --release --bin bpetool -- encode --text data/TinyStories-train.txt --bpe data/bpe --out data/tokens.u32 --jobs 8
//!
//! `train` learns `vocab - 256` merges on a prefix of the text and writes `vocab.bin` /
//! `merges.bin` (the same formats `tools/bpe.py` writes, and `llmtrain --bpe` reads).
//! `encode` turns a text file into a u32 LE token file the trainer reads with `--vocab N`
//! (N > 256): the file is split at newlines into 16 MB ranges and encoded by `--jobs`
//! threads, each with its own word cache.

use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use ffhq_diffusion_rs::bpe::Bpe;
use ffhq_diffusion_rs::print_version;

fn arg(argv: &[String], i: &mut usize, name: &str) -> Result<String, String> {
    if *i >= argv.len() {
        return Err(format!("{name} needs a value"));
    }
    let v = argv[*i].clone();
    *i += 1;
    Ok(v)
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn usage() -> String {
    "bpetool train  --text FILE --out DIR --vocab N [--mb M]\n\
     bpetool encode --text FILE --bpe DIR --out FILE [--mb M] [--jobs N]"
        .to_string()
}

fn run() -> Result<(), String> {
    print_version();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    let mut text = String::new();
    let mut out = String::new();
    let mut bpe_dir = String::new();
    let mut vocab = 4096usize;
    let mut mb = 0usize;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut i = 1usize;
    while i < argv.len() {
        match argv[i].as_str() {
            "--text" => {
                i += 1;
                text = arg(&argv, &mut i, "--text")?;
            }
            "--out" => {
                i += 1;
                out = arg(&argv, &mut i, "--out")?;
            }
            "--bpe" => {
                i += 1;
                bpe_dir = arg(&argv, &mut i, "--bpe")?;
            }
            "--vocab" => {
                i += 1;
                vocab = arg(&argv, &mut i, "--vocab")?.parse().map_err(|_| "bad --vocab".to_string())?;
            }
            "--mb" => {
                i += 1;
                mb = arg(&argv, &mut i, "--mb")?.parse().map_err(|_| "bad --mb".to_string())?;
            }
            "--jobs" => {
                i += 1;
                jobs = arg(&argv, &mut i, "--jobs")?.parse().map_err(|_| "bad --jobs".to_string())?;
            }
            "--help" | "-h" => {
                println!("{}", usage());
                return Ok(());
            }
            other => return Err(format!("unknown flag: {other}\n{}", usage())),
        }
        i += 1;
    }

    match cmd.as_str() {
        "train" => {
            if text.is_empty() || out.is_empty() {
                return Err(format!("train needs --text and --out\n{}", usage()));
            }
            train(&text, &out, vocab, mb)
        }
        "encode" => {
            if text.is_empty() || bpe_dir.is_empty() || out.is_empty() {
                return Err(format!("encode needs --text, --bpe and --out\n{}", usage()));
            }
            encode(&text, &bpe_dir, &out, mb, jobs.max(1))
        }
        other => Err(format!("unknown command: {other}\n{}", usage())),
    }
}

fn train(text_path: &str, out_dir: &str, vocab: usize, mb: usize) -> Result<(), String> {
    if vocab <= 256 {
        return Err("--vocab must be > 256".to_string());
    }
    let t0 = Instant::now();
    let mut buf = Vec::new();
    {
        let mut f = fs::File::open(text_path).map_err(|e| format!("open {text_path}: {e}"))?;
        if mb > 0 {
            let n = (mb * (1 << 20)) as u64;
            let mut take = f.take(n);
            take.read_to_end(&mut buf).map_err(|e| format!("read {text_path}: {e}"))?;
        } else {
            f.read_to_end(&mut buf).map_err(|e| format!("read {text_path}: {e}"))?;
        }
    }
    println!("training on {:.1} MB of text", buf.len() as f64 / (1 << 20) as f64);
    let (v, merges) = Bpe::train_bpe(&buf, vocab);
    let bpe = Bpe::from_parts(v, &merges);
    bpe.save(out_dir)?;
    println!(
        "wrote {} tokens, {} merges to {out_dir} in {:.1} s",
        bpe.len(),
        merges.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

/// Split [0, limit) at newline boundaries into ~chunk-byte ranges.
fn ranges(path: &str, chunk: usize, limit: usize) -> Result<Vec<(u64, u64)>, String> {
    let mut f = fs::File::open(path).map_err(|e| format!("open {path}: {e}"))?;
    let size = f.metadata().map_err(|e| format!("stat {path}: {e}"))?.len() as usize;
    let end_all = if limit == 0 { size } else { size.min(limit) };
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut buf = vec![0u8; 4096];
    while start < end_all {
        let mut end = (start + chunk).min(end_all);
        if end < end_all {
            f.seek(SeekFrom::Start(end as u64))
                .map_err(|e| format!("seek {path}: {e}"))?;
            let n = f.read(&mut buf).map_err(|e| format!("read {path}: {e}"))?;
            match buf[..n].iter().position(|&b| b == b'\n') {
                Some(p) => end += p + 1,
                None => end = (end + n).min(end_all),
            }
            end = end.min(end_all);
        }
        if end <= start {
            break;
        }
        out.push((start as u64, end as u64));
        start = end;
    }
    Ok(out)
}

fn encode(text_path: &str, bpe_dir: &str, out_path: &str, mb: usize, jobs: usize) -> Result<(), String> {
    let t0 = Instant::now();
    let bpe = Bpe::load(bpe_dir)?;
    println!("bpe: {} tokens from {bpe_dir}", bpe.len());
    let limit = mb * (1 << 20);
    let rs = ranges(text_path, 16 << 20, limit)?;
    let total: u64 = rs.iter().map(|&(a, b)| b - a).sum();
    println!(
        "encoding {:.1} MB in {} ranges with {jobs} threads",
        total as f64 / (1 << 20) as f64,
        rs.len()
    );

    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Vec<u8>>> = Mutex::new(vec![Vec::new(); rs.len()]);
    let err: Mutex<Option<String>> = Mutex::new(None);

    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| {
                let mut cache: std::collections::HashMap<Vec<u8>, u32> = std::collections::HashMap::new();
                let mut table: Vec<Vec<u32>> = Vec::new();
                let mut ids: Vec<u32> = Vec::new();
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= rs.len() {
                        break;
                    }
                    if err.lock().unwrap().is_some() {
                        break;
                    }
                    let (a, b) = rs[i];
                    let mut data = vec![0u8; (b - a) as usize];
                    let res: Result<Vec<u8>, String> = (|| {
                        let mut f = fs::File::open(text_path)
                            .map_err(|e| format!("open {text_path}: {e}"))?;
                        f.seek(SeekFrom::Start(a)).map_err(|e| format!("seek {a}: {e}"))?;
                        f.read_exact(&mut data).map_err(|e| format!("read {a}: {e}"))?;
                        ids.clear();
                        bpe.encode_bytes(&data, &mut cache, &mut table, &mut ids);
                        let mut bytes = Vec::with_capacity(ids.len() * 4);
                        for id in ids.iter() {
                            bytes.extend_from_slice(&id.to_le_bytes());
                        }
                        Ok(bytes)
                    })();
                    match res {
                        Ok(bytes) => results.lock().unwrap()[i] = bytes,
                        Err(e) => {
                            let mut g = err.lock().unwrap();
                            if g.is_none() {
                                *g = Some(e);
                            }
                        }
                    }
                }
            });
        }
    });

    if let Some(e) = err.into_inner().unwrap() {
        return Err(e);
    }
    let parts = results.into_inner().unwrap();
    let mut out = fs::File::create(out_path).map_err(|e| format!("create {out_path}: {e}"))?;
    let mut written = 0usize;
    for p in parts.iter() {
        std::io::Write::write_all(&mut out, p).map_err(|e| format!("write {out_path}: {e}"))?;
        written += p.len() / 4;
    }
    println!(
        "wrote {written} tokens ({:.1} MB) to {out_path} in {:.1} s",
        written as f64 * 4.0 / (1 << 20) as f64,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
