//! k2 — the MicroMind experiment (see `k2/README.md`).
//!
//!     cargo run --release --bin k2 -- gen   --out k2data --seed 1
//!     cargo run --release --bin k2 -- stats --data k2data/test.bin
//!
//! `gen` writes the frozen split files (primary graph-size slices, path-length
//! extrapolation, combined stress) with the BFS oracle and the degree-matched negatives
//! from `ffhq_diffusion_rs::k2::graph`.

use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::k2::graph::{self, Sample, SplitSpec};
use ffhq_diffusion_rs::print_version;
use ffhq_diffusion_rs::unet::Rng;

fn arg(argv: &[String], i: &mut usize, name: &str) -> Result<String, String> {
    if *i >= argv.len() {
        return Err(format!("{name} needs a value"));
    }
    let v = argv[*i].clone();
    *i += 1;
    Ok(v)
}

fn usage() -> String {
    "k2 gen   --out DIR [--seed N] [--train N] [--val N] [--test N] [--len N] [--stress N]\n\
     k2 stats --data FILE"
        .to_string()
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    print_version();
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let cmd = argv.first().cloned().unwrap_or_default();
    let mut out = String::from("k2data");
    let mut data_file = String::new();
    let mut seed = 1u64;
    let mut n_train = 10_000usize;
    let mut n_val = 2_000usize;
    let mut n_test = 2_000usize;
    let mut n_len = 2_000usize;
    let mut n_stress = 2_000usize;
    let mut i = 1usize;
    while i < argv.len() {
        match argv[i].as_str() {
            "--out" => {
                i += 1;
                out = arg(&argv, &mut i, "--out")?;
            }
            "--data" => {
                i += 1;
                data_file = arg(&argv, &mut i, "--data")?;
            }
            "--seed" => {
                i += 1;
                seed = arg(&argv, &mut i, "--seed")?.parse().map_err(|_| "bad --seed".to_string())?;
            }
            "--train" => {
                i += 1;
                n_train = arg(&argv, &mut i, "--train")?.parse().map_err(|_| "bad --train".to_string())?;
            }
            "--val" => {
                i += 1;
                n_val = arg(&argv, &mut i, "--val")?.parse().map_err(|_| "bad --val".to_string())?;
            }
            "--test" => {
                i += 1;
                n_test = arg(&argv, &mut i, "--test")?.parse().map_err(|_| "bad --test".to_string())?;
            }
            "--len" => {
                i += 1;
                n_len = arg(&argv, &mut i, "--len")?.parse().map_err(|_| "bad --len".to_string())?;
            }
            "--stress" => {
                i += 1;
                n_stress = arg(&argv, &mut i, "--stress")?.parse().map_err(|_| "bad --stress".to_string())?;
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
        "gen" => gen(&out, seed, n_train, n_val, n_test, n_len, n_stress),
        "stats" => {
            if data_file.is_empty() {
                return Err(format!("stats needs --data\n{}", usage()));
            }
            stats(&data_file)
        }
        other => Err(format!("unknown command: {other}\n{}", usage())),
    }
}

fn gen(
    out: &str,
    seed: u64,
    n_train: usize,
    n_val: usize,
    n_test: usize,
    n_len: usize,
    n_stress: usize,
) -> Result<(), String> {
    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {out}: {e}"))?;
    let mut rng = Rng::new(seed);
    let slices: [(&str, SplitSpec, usize); 6] = [
        ("train", graph::TRAIN, n_train),
        ("val", graph::VAL, n_val),
        ("test", graph::TEST, n_test),
        ("val_len", graph::VAL_LEN, n_len),
        ("test_len", graph::TEST_LEN, n_len),
        ("stress", graph::STRESS, n_stress),
    ];
    for (name, spec, n) in slices {
        let (samples, rejected) = graph::gen_split(&mut rng, &spec, n);
        let path = format!("{out}/{name}.bin");
        data::save(&path, &samples)?;
        let pos = samples.iter().filter(|s| s.label).count();
        let mean_n: f64 = samples.iter().map(|s| s.n as f64).sum::<f64>() / samples.len().max(1) as f64;
        let mean_e: f64 = samples.iter().map(|s| s.edges() as f64).sum::<f64>() / samples.len().max(1) as f64;
        println!(
            "{name:8} {path}: {} samples ({} reachable, {} unreachable), mean n {mean_n:.1}, mean edges {mean_e:.1}, {rejected} candidates rejected",
            samples.len(),
            pos,
            samples.len() - pos,
        );
    }
    Ok(())
}

fn stats(path: &str) -> Result<(), String> {
    let s: Vec<Sample> = data::load(path)?;
    let pos = s.iter().filter(|x| x.label).count();
    let mut by_n = std::collections::BTreeMap::<usize, (usize, usize)>::new();
    for x in &s {
        let e = by_n.entry(x.n).or_insert((0, 0));
        if x.label {
            e.0 += 1;
        } else {
            e.1 += 1;
        }
    }
    println!(
        "{path}: {} samples, {} reachable / {} unreachable",
        s.len(),
        pos,
        s.len() - pos
    );
    for (n, (p, q)) in &by_n {
        println!("  n={n:2}: {p} reachable, {q} unreachable");
    }
    let mean_deg: f64 = s
        .iter()
        .map(|x| x.edges() as f64 / x.n as f64)
        .sum::<f64>()
        / s.len().max(1) as f64;
    println!("  mean out-degree {mean_deg:.2}");
    // degree-sequence check: a negative must have the same in/out degrees as its positive
    let mut mismatches = 0usize;
    for pair in s.chunks(2) {
        if pair.len() == 2 && pair[0].label && !pair[1].label {
            if pair[0].out_deg() != pair[1].out_deg() || pair[0].in_deg() != pair[1].in_deg() {
                mismatches += 1;
            }
        }
    }
    println!("  degree-mismatched positive/negative pairs: {mismatches}");
    Ok(())
}
