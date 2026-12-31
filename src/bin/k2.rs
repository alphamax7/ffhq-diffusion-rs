//! k2 — the MicroMind experiment (see `k2/README.md`).
//!
//!     cargo run --release --bin k2 -- gen   --out k2data --seed 1
//!     cargo run --release --bin k2 -- stats --data k2data/test.bin
//!
//! `gen` writes the frozen split files (primary graph-size slices, path-length
//! extrapolation, combined stress) with the BFS oracle and the degree-matched negatives
//! from `ffhq_diffusion_rs::k2::graph`.

use ffhq_diffusion_rs::k2::audit;
use ffhq_diffusion_rs::k2::cost;
use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::k2::graph::{self, Sample, SplitSpec};
use ffhq_diffusion_rs::k2::manifest;
use ffhq_diffusion_rs::k2::model::{
    bce_grad, bce_with_logits, Cln0, Cln0Config, Deep, DeepConfig, Looped, LoopedConfig,
};
use ffhq_diffusion_rs::print_version;
use ffhq_diffusion_rs::unet::Rng;

/// The value that follows a flag. `i` points at the value; the caller's loop advances
/// past it (so this must not also increment `i`).
fn arg(argv: &[String], i: &usize, name: &str) -> Result<String, String> {
    if *i >= argv.len() {
        return Err(format!("{name} needs a value"));
    }
    Ok(argv[*i].clone())
}

fn usage() -> String {
    "k2 gen   --out DIR [--seed N] [--train N] [--val N] [--test N] [--len N] [--stress N]\n\
     k2 stats --data FILE\n\
     k2 cost  --model cln0|looped|deep [--d N --heads N --cycles N --layers N --k N --ff N --hops N]\n\
              [--edges N --nzflags N] [--nodes N]\n\
     k2 match [--tol 0.02] [--out FILE]\n\
     k2 train --data DIR --out DIR [--model cln0] [--steps N] [--batch N] [--lr F] [--seed N]\n\
     \x20        [--d N] [--k N] [--heads N] [--cycles N] [--layers N] [--ff N] [--hops N]\n\
     \x20        [--eval-every N] [--no-test]\n\
     k2 audit --data DIR [--seed N] [--regen] [--out FILE]\n\
     k2 manifest [--out FILE] [--validate FILE]"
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
    let mut out_set = false;
    let mut data_file = String::new();
    let mut seed = 1u64;
    let mut n_train = 10_000usize;
    let mut n_val = 2_000usize;
    let mut n_test = 2_000usize;
    let mut n_len = 2_000usize;
    let mut n_stress = 2_000usize;
    let mut model_name = String::from("cln0");
    let mut steps = 2000usize;
    let mut batch = 32usize;
    let mut lr = 1e-3f32;
    let mut d = 64usize;
    let mut k_lat = 8usize;
    let mut heads = 4usize;
    let mut cycles = 8usize;
    let mut d_ff = 256usize;
    let mut eval_every = 200usize;
    let mut layers = 4usize;
    let mut hops = 4usize;
    let mut tol = 0.02f64;
    let mut edges = 0usize;
    let mut nzflags = 18usize;
    let mut nodes = 0usize;
    let mut regen = false;
    let mut validate_file = String::new();
    let mut no_test = false;
    let mut seed_set = false;
    let mut i = 1usize;
    while i < argv.len() {
        match argv[i].as_str() {
            "--out" => {
                i += 1;
                out = arg(&argv, &i, "--out")?;
                out_set = true;
            }
            "--data" => {
                i += 1;
                data_file = arg(&argv, &i, "--data")?;
            }
            "--seed" => {
                i += 1;
                seed = arg(&argv, &i, "--seed")?.parse().map_err(|_| "bad --seed".to_string())?;
                seed_set = true;
            }
            "--train" => {
                i += 1;
                n_train = arg(&argv, &i, "--train")?.parse().map_err(|_| "bad --train".to_string())?;
            }
            "--val" => {
                i += 1;
                n_val = arg(&argv, &i, "--val")?.parse().map_err(|_| "bad --val".to_string())?;
            }
            "--test" => {
                i += 1;
                n_test = arg(&argv, &i, "--test")?.parse().map_err(|_| "bad --test".to_string())?;
            }
            "--len" => {
                i += 1;
                n_len = arg(&argv, &i, "--len")?.parse().map_err(|_| "bad --len".to_string())?;
            }
            "--stress" => {
                i += 1;
                n_stress = arg(&argv, &i, "--stress")?.parse().map_err(|_| "bad --stress".to_string())?;
            }
            "--model" => {
                i += 1;
                model_name = arg(&argv, &i, "--model")?;
            }
            "--steps" => {
                i += 1;
                steps = arg(&argv, &i, "--steps")?.parse().map_err(|_| "bad --steps".to_string())?;
            }
            "--batch" => {
                i += 1;
                batch = arg(&argv, &i, "--batch")?.parse().map_err(|_| "bad --batch".to_string())?;
            }
            "--lr" => {
                i += 1;
                lr = arg(&argv, &i, "--lr")?.parse().map_err(|_| "bad --lr".to_string())?;
            }
            "--d" => {
                i += 1;
                d = arg(&argv, &i, "--d")?.parse().map_err(|_| "bad --d".to_string())?;
            }
            "--k" => {
                i += 1;
                k_lat = arg(&argv, &i, "--k")?.parse().map_err(|_| "bad --k".to_string())?;
            }
            "--heads" => {
                i += 1;
                heads = arg(&argv, &i, "--heads")?.parse().map_err(|_| "bad --heads".to_string())?;
            }
            "--cycles" => {
                i += 1;
                cycles = arg(&argv, &i, "--cycles")?.parse().map_err(|_| "bad --cycles".to_string())?;
            }
            "--ff" => {
                i += 1;
                d_ff = arg(&argv, &i, "--ff")?.parse().map_err(|_| "bad --ff".to_string())?;
            }
            "--layers" => {
                i += 1;
                layers = arg(&argv, &i, "--layers")?.parse().map_err(|_| "bad --layers".to_string())?;
            }
            "--hops" => {
                i += 1;
                hops = arg(&argv, &i, "--hops")?.parse().map_err(|_| "bad --hops".to_string())?;
            }
            "--edges" => {
                i += 1;
                edges = arg(&argv, &i, "--edges")?.parse().map_err(|_| "bad --edges".to_string())?;
            }
            "--nzflags" => {
                i += 1;
                nzflags = arg(&argv, &i, "--nzflags")?.parse().map_err(|_| "bad --nzflags".to_string())?;
            }
            "--nodes" => {
                i += 1;
                nodes = arg(&argv, &i, "--nodes")?.parse().map_err(|_| "bad --nodes".to_string())?;
            }
            "--tol" => {
                i += 1;
                tol = arg(&argv, &i, "--tol")?.parse().map_err(|_| "bad --tol".to_string())?;
            }
            "--eval-every" => {
                i += 1;
                eval_every = arg(&argv, &i, "--eval-every")?.parse().map_err(|_| "bad --eval-every".to_string())?;
            }
            "--regen" => {
                regen = true;
            }
            "--validate" => {
                i += 1;
                validate_file = arg(&argv, &i, "--validate")?;
            }
            "--no-test" => {
                no_test = true;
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
        "train" => {
            if data_file.is_empty() {
                return Err(format!("train needs --data (a directory of split files)\n{}", usage()));
            }
            match model_name.as_str() {
                "cln0" => {
                    let cfg = Cln0Config {
                        slots: 32,
                        d,
                        k: k_lat,
                        heads,
                        cycles,
                        d_ff,
                        enc_hops: hops,
                    };
                    train_cln0(&data_file, &out, cfg, steps, batch, lr, seed, eval_every, !no_test)
                }
                "looped" => {
                    let cfg = LoopedConfig {
                        slots: 32,
                        d,
                        heads,
                        cycles,
                        d_ff,
                        enc_hops: hops,
                    };
                    train_looped(&data_file, &out, cfg, steps, batch, lr, seed, eval_every, !no_test)
                }
                "deep" => {
                    let cfg = DeepConfig {
                        slots: 32,
                        d,
                        heads,
                        layers,
                        d_ff,
                        enc_hops: hops,
                    };
                    train_deep(&data_file, &out, cfg, steps, batch, lr, seed, eval_every, !no_test)
                }
                other => Err(format!("--model must be cln0, looped or deep, got {other}")),
            }
        }
        "cost" => {
            // a graph with `nodes` active nodes has `nodes + 2` nonzero flag entries
            let nz = if nodes > 0 { nodes + 2 } else { nzflags };
            cost_cmd(&model_name, d, k_lat, heads, cycles, layers, d_ff, hops, edges, nz, nodes)
        }
        "match" => match_cmd(tol, if out_set { Some(out.as_str()) } else { None }),
        "audit" => {
            if data_file.is_empty() {
                return Err(format!("audit needs --data (a directory of split files)\n{}", usage()));
            }
            audit_cmd(
                &data_file,
                if seed_set { Some(seed) } else { None },
                regen,
                if out_set { Some(out.as_str()) } else { None },
            )
        }
        "manifest" => manifest_cmd(
            if out_set { Some(out.as_str()) } else { None },
            &validate_file,
        ),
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
        let (samples, st) = graph::gen_split_stats(&mut rng, &spec, n);
        let path = format!("{out}/{name}.bin");
        data::save(&path, &samples)?;
        let pos = samples.iter().filter(|s| s.label).count();
        let mean_n: f64 = samples.iter().map(|s| s.n as f64).sum::<f64>() / samples.len().max(1) as f64;
        let mean_e: f64 = samples.iter().map(|s| s.edges() as f64).sum::<f64>() / samples.len().max(1) as f64;
        println!(
            "{name:8} {path}: {} samples ({} reachable, {} unreachable), mean n {mean_n:.1}, mean edges {mean_e:.1}, {} candidates rejected ({} infeasible bucket, {} positive, {} negative)",
            samples.len(),
            pos,
            samples.len() - pos,
            st.rejected_total(),
            st.rejected_infeasible,
            st.rejected_positive,
            st.rejected_negative,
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

/// One encoded sample: the graph input (flags, adjacency, mask) and its label.
type Ex = (data::GraphInput, f32);

/// Load a split and encode every sample with a reproducible random node -> slot map
/// drawn from `rng` (the 67-feature contract; the map is part of the encoding, not the
/// graph, so the on-disk `K2D1` file is unchanged).
fn load_split(path: &str, rng: &mut Rng) -> Result<Vec<Ex>, String> {
    let s = data::load(path)?;
    let mut out = Vec::with_capacity(s.len());
    for x in &s {
        let map = data::random_slot_map(rng, x.n);
        out.push((data::encode_graph(x, &map)?, x.label as u8 as f32));
    }
    Ok(out)
}

fn accuracy(m: &Cln0, set: &[Ex]) -> f32 {
    let mut ok = 0usize;
    for (g, y) in set {
        let (logit, _) = m.forward(g, *y);
        let pred = if logit > 0.0 { 1.0 } else { 0.0 };
        if (pred - *y).abs() < 0.5 {
            ok += 1;
        }
    }
    ok as f32 / set.len().max(1) as f32
}

#[allow(clippy::too_many_arguments)]
fn train_cln0(
    data_dir: &str,
    out: &str,
    cfg: Cln0Config,
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    eval_every: usize,
    eval_test: bool,
) -> Result<(), String> {
    let mut enc_rng = Rng::new(seed ^ 0x5eed);
    let train = load_split(&format!("{data_dir}/train.bin"), &mut enc_rng)?;
    let val = load_split(&format!("{data_dir}/val.bin"), &mut enc_rng)?;
    let test = load_split(&format!("{data_dir}/test.bin"), &mut enc_rng)?;
    println!(
        "cln0: d {} k {} heads {} cycles {} ff {} — {} params; train {} val {} test {}",
        cfg.d,
        cfg.k,
        cfg.heads,
        cfg.cycles,
        cfg.d_ff,
        Cln0::init(cfg, seed).n_params(),
        train.len(),
        val.len(),
        test.len()
    );
    let mut m = Cln0::init(cfg, seed);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut rng = Rng::new(seed ^ 0x9e3779b97f4a7c15);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut cursor = order.len();
    let mut acc = vec![0f32; flat.len()];
    let t0 = std::time::Instant::now();

    for step in 1..=steps {
        for a in acc.iter_mut() {
            *a = 0f32;
        }
        let mut loss = 0f32;
        for _ in 0..batch {
            if cursor >= order.len() {
                // shuffle
                for i in (1..order.len()).rev() {
                    let j = rng.below(i + 1);
                    order.swap(i, j);
                }
                cursor = 0;
            }
            let idx = order[cursor];
            cursor += 1;
            let (g, y) = &train[idx];
            let (logit, cache) = m.forward(g, *y);
            loss += bce_with_logits(logit, *y);
            let g = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += g[i];
            }
        }
        let n = batch as f32;
        for a in acc.iter_mut() {
            *a /= n;
        }
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, lr, 0.9, 0.999, 1e-8, 0.01,
        );
        m = Cln0::from_flat(cfg, &flat);
        if step % eval_every == 0 || step == steps {
            let tr = accuracy(&m, &train[..train.len().min(2000)]);
            let va = accuracy(&m, &val);
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    if eval_test {
        let te = accuracy(&m, &test);
        println!("test acc {te:.3} ({} samples)", test.len());
    } else {
        println!("test split not evaluated (--no-test): {} samples held back", test.len());
    }
    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {out}: {e}"))?;
    let path = format!("{out}/cln0.bin");
    let mut buf = Vec::with_capacity(24 + flat.len() * 4);
    buf.extend_from_slice(b"K2W1");
    for v in [cfg.slots, data::FLAGS, cfg.d, cfg.k, cfg.heads, cfg.cycles, cfg.d_ff] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for v in &flat {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, &buf).map_err(|e| format!("write {path}: {e}"))?;
    println!("wrote {path}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn train_looped(
    data_dir: &str,
    out: &str,
    cfg: LoopedConfig,
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    eval_every: usize,
    eval_test: bool,
) -> Result<(), String> {
    let mut enc_rng = Rng::new(seed ^ 0x5eed);
    let train = load_split(&format!("{data_dir}/train.bin"), &mut enc_rng)?;
    let val = load_split(&format!("{data_dir}/val.bin"), &mut enc_rng)?;
    let test = load_split(&format!("{data_dir}/test.bin"), &mut enc_rng)?;
    println!(
        "looped: d {} heads {} cycles {} ff {} — {} params; train {} val {} test {}",
        cfg.d,
        cfg.heads,
        cfg.cycles,
        cfg.d_ff,
        Looped::init(cfg, seed).n_params(),
        train.len(),
        val.len(),
        test.len()
    );
    let mut m = Looped::init(cfg, seed);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut rng = Rng::new(seed ^ 0x9e3779b97f4a7c15);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut cursor = order.len();
    let mut acc = vec![0f32; flat.len()];
    let t0 = std::time::Instant::now();

    let acc_of = |m: &Looped, set: &[Ex]| -> f32 {
        let mut ok = 0usize;
        for (g, y) in set {
            let (logit, _) = m.forward(g);
            let pred = if logit > 0.0 { 1.0 } else { 0.0 };
            if (pred - *y).abs() < 0.5 {
                ok += 1;
            }
        }
        ok as f32 / set.len().max(1) as f32
    };

    for step in 1..=steps {
        for a in acc.iter_mut() {
            *a = 0f32;
        }
        let mut loss = 0f32;
        for _ in 0..batch {
            if cursor >= order.len() {
                for i in (1..order.len()).rev() {
                    let j = rng.below(i + 1);
                    order.swap(i, j);
                }
                cursor = 0;
            }
            let idx = order[cursor];
            cursor += 1;
            let (g, y) = &train[idx];
            let (logit, cache) = m.forward(g);
            loss += bce_with_logits(logit, *y);
            let g = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += g[i];
            }
        }
        let n = batch as f32;
        for a in acc.iter_mut() {
            *a /= n;
        }
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, lr, 0.9, 0.999, 1e-8, 0.01,
        );
        m = Looped::from_flat(cfg, &flat);
        if step % eval_every == 0 || step == steps {
            let tr = acc_of(&m, &train[..train.len().min(2000)]);
            let va = acc_of(&m, &val);
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    if eval_test {
        let te = acc_of(&m, &test);
        println!("test acc {te:.3} ({} samples)", test.len());
    } else {
        println!("test split not evaluated (--no-test): {} samples held back", test.len());
    }
    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {out}: {e}"))?;
    let path = format!("{out}/looped.bin");
    let mut buf = Vec::with_capacity(24 + flat.len() * 4);
    buf.extend_from_slice(b"K2W1");
    for v in [cfg.slots, data::FLAGS, cfg.d, 0, cfg.heads, cfg.cycles, cfg.d_ff] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for v in &flat {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, &buf).map_err(|e| format!("write {path}: {e}"))?;
    println!("wrote {path}");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn train_deep(
    data_dir: &str,
    out: &str,
    cfg: DeepConfig,
    steps: usize,
    batch: usize,
    lr: f32,
    seed: u64,
    eval_every: usize,
    eval_test: bool,
) -> Result<(), String> {
    let mut enc_rng = Rng::new(seed ^ 0x5eed);
    let train = load_split(&format!("{data_dir}/train.bin"), &mut enc_rng)?;
    let val = load_split(&format!("{data_dir}/val.bin"), &mut enc_rng)?;
    let test = load_split(&format!("{data_dir}/test.bin"), &mut enc_rng)?;
    println!(
        "deep: d {} heads {} layers {} ff {} — {} params; train {} val {} test {}",
        cfg.d,
        cfg.heads,
        cfg.layers,
        cfg.d_ff,
        Deep::init(cfg, seed).n_params(),
        train.len(),
        val.len(),
        test.len()
    );
    let mut m = Deep::init(cfg, seed);
    let mut flat = m.to_flat();
    let mut mm = vec![0f32; flat.len()];
    let mut vv = vec![0f32; flat.len()];
    let mut rng = Rng::new(seed ^ 0x9e3779b97f4a7c15);
    let mut order: Vec<usize> = (0..train.len()).collect();
    let mut cursor = order.len();
    let mut acc = vec![0f32; flat.len()];
    let t0 = std::time::Instant::now();

    let acc_of = |m: &Deep, set: &[Ex]| -> f32 {
        let mut ok = 0usize;
        for (g, y) in set {
            let (logit, _) = m.forward(g);
            let pred = if logit > 0.0 { 1.0 } else { 0.0 };
            if (pred - *y).abs() < 0.5 {
                ok += 1;
            }
        }
        ok as f32 / set.len().max(1) as f32
    };

    for step in 1..=steps {
        for a in acc.iter_mut() {
            *a = 0f32;
        }
        let mut loss = 0f32;
        for _ in 0..batch {
            if cursor >= order.len() {
                for i in (1..order.len()).rev() {
                    let j = rng.below(i + 1);
                    order.swap(i, j);
                }
                cursor = 0;
            }
            let idx = order[cursor];
            cursor += 1;
            let (g, y) = &train[idx];
            let (logit, cache) = m.forward(g);
            loss += bce_with_logits(logit, *y);
            let gr = m.backward(&cache, bce_grad(logit, *y)).to_flat();
            for i in 0..acc.len() {
                acc[i] += gr[i];
            }
        }
        let n = batch as f32;
        for a in acc.iter_mut() {
            *a /= n;
        }
        ffhq_diffusion_rs::llm_model::adamw_step(
            &mut flat, &acc, &mut mm, &mut vv, step, lr, 0.9, 0.999, 1e-8, 0.01,
        );
        m = Deep::from_flat(cfg, &flat);
        if step % eval_every == 0 || step == steps {
            let tr = acc_of(&m, &train[..train.len().min(2000)]);
            let va = acc_of(&m, &val);
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    if eval_test {
        let te = acc_of(&m, &test);
        println!("test acc {te:.3} ({} samples)", test.len());
    } else {
        println!("test split not evaluated (--no-test): {} samples held back", test.len());
    }
    std::fs::create_dir_all(out).map_err(|e| format!("mkdir {out}: {e}"))?;
    let path = format!("{out}/deep.bin");
    let mut buf = Vec::with_capacity(24 + flat.len() * 4);
    buf.extend_from_slice(b"K2W1");
    for v in [cfg.slots, data::FLAGS, cfg.d, cfg.layers, cfg.heads, 0, cfg.d_ff] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    for v in &flat {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&path, &buf).map_err(|e| format!("write {path}: {e}"))?;
    println!("wrote {path}");
    Ok(())
}

/// `k2 cost` — the inference cost breakdown for one configuration of one model.
#[allow(clippy::too_many_arguments)]
fn cost_cmd(
    model: &str,
    d: usize,
    k: usize,
    heads: usize,
    cycles: usize,
    layers: usize,
    d_ff: usize,
    hops: usize,
    edges: usize,
    nzflags: usize,
    nodes: usize,
) -> Result<(), String> {
    let (name, cfg_text, c, params) = match model {
        "cln0" => {
            let cfg = Cln0Config {
                slots: 32,
                d,
                k,
                heads,
                cycles,
                d_ff,
                enc_hops: hops,
            };
            (
                "cln0",
                format!("slots 32 d {d} k {k} heads {heads} cycles {cycles} ff {d_ff} hops {hops}"),
                cost::cln0_cost(&cfg),
                Cln0::init(cfg, 0).n_params(),
            )
        }
        "looped" => {
            let cfg = LoopedConfig {
                slots: 32,
                d,
                heads,
                cycles,
                d_ff,
                enc_hops: hops,
            };
            (
                "looped",
                format!("slots 32 d {d} heads {heads} cycles {cycles} ff {d_ff} hops {hops}"),
                cost::looped_cost(&cfg),
                Looped::init(cfg, 0).n_params(),
            )
        }
        "deep" => {
            let cfg = DeepConfig {
                slots: 32,
                d,
                heads,
                layers,
                d_ff,
                enc_hops: hops,
            };
            (
                "deep",
                format!("slots 32 d {d} heads {heads} layers {layers} ff {d_ff} hops {hops}"),
                cost::deep_cost(&cfg),
                Deep::init(cfg, 0).n_params(),
            )
        }
        other => return Err(format!("--model must be cln0, looped or deep, got {other}")),
    };
    let gc = cost::graph_cost(c, 32, d, hops, edges, nzflags);
    println!("{name}: {cfg_text}");
    println!("  parameters {params}");
    println!("  mode A — dense-equivalent upper bound (encoder aggregation charged at L^2*d):");
    println!("    encoder MACs         {}", c.encoder);
    println!("    architecture MACs    {}", c.arch);
    println!("    readout/head MACs    {}", c.head);
    println!("    total MACs / example {}", c.total);
    println!("    total FLOPs / example {}", c.flops);
    println!("  mode B — graph-dependent executed work (active nodes {nodes}, edges {edges}, nonzero flags {nzflags}):");
    println!("    encoder MACs         {}", gc.encoder_macs);
    println!("    encoder adds         {} (neighbour aggregation, not MACs)", gc.encoder_adds);
    println!("    architecture MACs    {}", gc.arch);
    println!("    readout/head MACs    {}", gc.head);
    println!("    total MACs / example {}", gc.total_macs);
    println!("    total adds           {}", gc.total_adds);
    println!("    total FLOPs / example {}", gc.flops);
    println!("  convention: 1 MAC = 2 FLOPs; excluded: bias/residual adds, LayerNorm, SiLU, softmax,");
    println!("  key mask, masked mean readout, memory movement");
    Ok(())
}

/// `k2 match` — find a (CLN-0, Looped, Deep) triple within `tol` of a common FLOP budget.
/// With `out` the full deterministic JSON report (grid, bounds, candidate counts, every
/// feasible triple, the selected one) is written there.
fn match_cmd(tol: f64, out: Option<&str>) -> Result<(), String> {
    let all = cost::enumerate_matched(tol);
    let (nc, nl, nd) = cost::candidate_counts();
    println!(
        "grid: slots 32, d {{16,24,32,48,64}}, ff {{2d,4d}}, heads {{2,4}}, hops {{2,4}}, k {{4,8,16}}"
    );
    println!(
        "bounds: cln0 cycles 1..={}, looped cycles 1..={}, deep layers 1..={}",
        cost::MAX_CYCLES,
        cost::MAX_CYCLES,
        cost::MAX_LAYERS
    );
    println!("candidates: cln0 {nc}, looped {nl}, deep {nd}");
    println!(
        "cost mode: dense-equivalent (encoder aggregation at L^2*d), 1 MAC = 2 FLOPs"
    );
    println!("feasible triples within {:.1}%: {}", tol * 100.0, all.len());
    match cost::find_matched_triple(tol) {
        Some(m) => {
            println!(
                "selected (smallest max relative deviation, then smallest budget): budget {} MACs / example ({} FLOPs)",
                m.budget,
                m.budget * 2
            );
            println!(
                "  cln0   d {} k {} heads {} cycles {} ff {} hops {} — {} MACs, {} params",
                m.cln0.d, m.cln0.k, m.cln0.heads, m.cln0.cycles, m.cln0.d_ff, m.cln0.enc_hops,
                m.cln0_cost.total, Cln0::init(m.cln0, 0).n_params()
            );
            println!(
                "  looped d {} heads {} cycles {} ff {} hops {} — {} MACs, {} params",
                m.looped.d, m.looped.heads, m.looped.cycles, m.looped.d_ff, m.looped.enc_hops,
                m.looped_cost.total, Looped::init(m.looped, 0).n_params()
            );
            println!(
                "  deep   d {} heads {} layers {} ff {} hops {} — {} MACs, {} params",
                m.deep.d, m.deep.heads, m.deep.layers, m.deep.d_ff, m.deep.enc_hops,
                m.deep_cost.total, Deep::init(m.deep, 0).n_params()
            );
            println!("  worst relative deviation {:.4}%", m.worst_rel * 100.0);
            if let Some(path) = out {
                let report = cost::search_report(tol);
                std::fs::write(path, report).map_err(|e| format!("write {path}: {e}"))?;
                println!("wrote {path} ({} feasible triples, JSON)", all.len());
            }
            Ok(())
        }
        None => Err(format!(
            "no triple within {:.1}% of a common budget exists on the grid",
            tol * 100.0
        )),
    }
}

/// `k2 audit` — audit the frozen split files (labels, pairs, duplicates, leakage, the
/// degree-only shortcut baseline) and optionally re-derive them from a seed.
fn audit_cmd(dir: &str, seed: Option<u64>, regen: bool, out: Option<&str>) -> Result<(), String> {
    let rep = audit::audit_dir(dir, seed, regen)?;
    print!("{}", rep.summary_text());
    if let Some(path) = out {
        std::fs::write(path, rep.to_json().to_string_pretty())
            .map_err(|e| format!("write {path}: {e}"))?;
        println!("wrote {path}");
    }
    Ok(())
}

/// `k2 manifest` — print (or write) the Cycle 009 experiment manifest, and/or validate a
/// manifest file.
fn manifest_cmd(out: Option<&str>, validate_file: &str) -> Result<(), String> {
    if !validate_file.is_empty() {
        let text = std::fs::read_to_string(validate_file)
            .map_err(|e| format!("read {validate_file}: {e}"))?;
        let m = ffhq_diffusion_rs::k2::json::parse(&text)
            .map_err(|e| format!("{validate_file}: {e}"))?;
        let errs = manifest::validate(&m);
        if errs.is_empty() {
            println!("{validate_file}: valid Cycle 009 manifest");
        } else {
            for e in &errs {
                println!("  - {e}");
            }
            return Err(format!("{validate_file}: {} problems", errs.len()));
        }
    }
    let m = manifest::manifest();
    let text = m.to_string_pretty();
    match out {
        Some(path) => {
            std::fs::write(path, &text).map_err(|e| format!("write {path}: {e}"))?;
            println!("wrote {path}");
        }
        None => print!("{text}"),
    }
    Ok(())
}
