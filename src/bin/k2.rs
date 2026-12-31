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
    "k2 gen   --out DIR [--seed N] [--train N] [--val N] [--test N] [--len N] [--stress N] [--adv N]\n\
     k2 stats --data FILE\n\
     k2 cost  --model cln0|looped|deep [--d N --heads N --cycles N --layers N --k N --ff N --hops N]\n\
              [--edges N --nzflags N] [--nodes N]\n\
     k2 match [--tol 0.02] [--out FILE]\n\
     k2 train --data DIR --out DIR [--model cln0] [--steps N] [--batch N] [--lr F] [--seed N]\n\
     \x20        [--d N] [--k N] [--heads N] [--cycles N] [--layers N] [--ff N] [--hops N]\n\
     \x20        [--eval-every N] [--no-test]\n\
     k2 audit --data DIR [--seed N] [--regen] [--out FILE] [--commit SHA]\n\
     k2 eval  --data DIR --ckpt FILE --split NAME --out FILE [--seed N] [--allow-test]\n\
     k2 manifest [--out FILE] [--validate FILE] [--final] [--fill AUDIT.json] [--hash]"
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
    let mut n_adv = 2000usize;
    let mut final_manifest = false;
    let mut fill_file = String::new();
    let mut print_hash = false;
    let mut ckpt_file = String::new();
    let mut split_name = String::new();
    let mut allow_test = false;
    let mut commit = String::new();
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
            "--adv" => {
                i += 1;
                n_adv = arg(&argv, &i, "--adv")?.parse().map_err(|_| "bad --adv".to_string())?;
            }
            "--final" => {
                final_manifest = true;
            }
            "--fill" => {
                i += 1;
                fill_file = arg(&argv, &i, "--fill")?;
            }
            "--hash" => {
                print_hash = true;
            }
            "--ckpt" => {
                i += 1;
                ckpt_file = arg(&argv, &i, "--ckpt")?;
            }
            "--split" => {
                i += 1;
                split_name = arg(&argv, &i, "--split")?;
            }
            "--allow-test" => {
                allow_test = true;
            }
            "--commit" => {
                i += 1;
                commit = arg(&argv, &i, "--commit")?;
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
        "gen" => gen(&out, seed, n_train, n_val, n_test, n_len, n_stress, n_adv),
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
            let cmd: Vec<String> = std::env::args().collect();
            audit_cmd(
                &data_file,
                if seed_set { Some(seed) } else { None },
                regen,
                if out_set { Some(out.as_str()) } else { None },
                &cmd.join(" "),
                if commit.is_empty() { None } else { Some(commit.as_str()) },
            )
        }
        "eval" => {
            if data_file.is_empty() || ckpt_file.is_empty() || split_name.is_empty() {
                return Err(format!("eval needs --data DIR --ckpt FILE --split NAME\n{}", usage()));
            }
            eval_cmd(
                &data_file,
                &ckpt_file,
                &split_name,
                if out_set { Some(out.as_str()) } else { None },
                seed,
                allow_test,
            )
        }
        "manifest" => manifest_cmd(
            if out_set { Some(out.as_str()) } else { None },
            &validate_file,
            final_manifest,
            &fill_file,
            print_hash,
        ),
        other => Err(format!("unknown command: {other}\n{}", usage())),
    }
}

#[allow(clippy::too_many_arguments)]
fn gen(
    out: &str,
    seed: u64,
    n_train: usize,
    n_val: usize,
    n_test: usize,
    n_len: usize,
    n_stress: usize,
    n_adv: usize,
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
    // adversarial holdout slices, after the six primary splits (the primary RNG stream
    // is therefore unchanged)
    for name in graph::ADV_NAMES {
        let Some(kind) = graph::adv_kind(name) else {
            continue;
        };
        let (samples, st) = graph::gen_adv_split(&mut rng, kind, n_adv);
        let path = format!("{out}/{name}.bin");
        data::save(&path, &samples)?;
        let pos = samples.iter().filter(|s| s.label).count();
        let (positives, hits) = audit::adv_property_hits(kind, &samples);
        println!(
            "{name:12} {path}: {} samples ({} reachable, {} unreachable), {hits}/{positives} positives carry the slice property, {} candidates rejected",
            samples.len(),
            pos,
            samples.len() - pos,
            st.rejected_total(),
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
    // validation-based checkpoint selection: best val accuracy, earliest step on ties
    let mut best_va = -1.0f32;
    let mut best_step = 0usize;
    let mut best_flat = flat.clone();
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
            if va > best_va {
                best_va = va;
                best_step = step;
                best_flat = flat.clone();
            }
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "selected checkpoint: step {best_step} (val acc {best_va:.3}); rule: best validation accuracy, earliest step on ties"
    );
    let flat = best_flat;
    let m = Cln0::from_flat(cfg, &flat);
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
    // validation-based checkpoint selection: best val accuracy, earliest step on ties
    let mut best_va = -1.0f32;
    let mut best_step = 0usize;
    let mut best_flat = flat.clone();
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
            if va > best_va {
                best_va = va;
                best_step = step;
                best_flat = flat.clone();
            }
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "selected checkpoint: step {best_step} (val acc {best_va:.3}); rule: best validation accuracy, earliest step on ties"
    );
    let flat = best_flat;
    let m = Looped::from_flat(cfg, &flat);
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
    // validation-based checkpoint selection: best val accuracy, earliest step on ties
    let mut best_va = -1.0f32;
    let mut best_step = 0usize;
    let mut best_flat = flat.clone();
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
            if va > best_va {
                best_va = va;
                best_step = step;
                best_flat = flat.clone();
            }
            println!(
                "step {step:5}  loss {:.4}  train acc {:.3}  val acc {:.3}  {:.1} s",
                loss / n,
                tr,
                va,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    println!(
        "selected checkpoint: step {best_step} (val acc {best_va:.3}); rule: best validation accuracy, earliest step on ties"
    );
    let flat = best_flat;
    let m = Deep::from_flat(cfg, &flat);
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
#[allow(clippy::too_many_arguments)]
fn audit_cmd(
    dir: &str,
    seed: Option<u64>,
    regen: bool,
    out: Option<&str>,
    command: &str,
    commit: Option<&str>,
) -> Result<(), String> {
    let rep = audit::audit_dir(dir, seed, regen, command, commit)?;
    print!("{}", rep.summary_text());
    if let Some(path) = out {
        std::fs::write(path, rep.to_json().to_string_pretty())
            .map_err(|e| format!("write {path}: {e}"))?;
        println!("wrote {path}");
    }
    Ok(())
}

/// `k2 manifest` — print (or write) the experiment manifest, validate a manifest file,
/// fill the measured fields from an audit report, and print its SHA-256.
fn manifest_cmd(
    out: Option<&str>,
    validate_file: &str,
    final_manifest: bool,
    fill_file: &str,
    print_hash: bool,
) -> Result<(), String> {
    if !validate_file.is_empty() {
        let text = std::fs::read_to_string(validate_file)
            .map_err(|e| format!("read {validate_file}: {e}"))?;
        let m = ffhq_diffusion_rs::k2::json::parse(&text)
            .map_err(|e| format!("{validate_file}: {e}"))?;
        let errs = manifest::validate(&m);
        if errs.is_empty() {
            println!("{validate_file}: valid manifest");
        } else {
            for e in &errs {
                println!("  - {e}");
            }
            return Err(format!("{validate_file}: {} problems", errs.len()));
        }
    }
    let mut m = if final_manifest {
        manifest::final_manifest()
    } else {
        manifest::manifest()
    };
    if !fill_file.is_empty() {
        let text = std::fs::read_to_string(fill_file)
            .map_err(|e| format!("read {fill_file}: {e}"))?;
        let audit_json = ffhq_diffusion_rs::k2::json::parse(&text)
            .map_err(|e| format!("{fill_file}: {e}"))?;
        let sha = ffhq_diffusion_rs::k2::sha256::sha256_hex(text.as_bytes());
        let filled = manifest::fill_measured(&mut m, &audit_json, &sha);
        println!(
            "filled {} measured fields from {fill_file} (audit sha256 {sha})",
            filled.len()
        );
    }
    let text = m.to_string_pretty();
    match out {
        Some(path) => {
            std::fs::write(path, &text).map_err(|e| format!("write {path}: {e}"))?;
            println!("wrote {path}");
        }
        None => print!("{text}"),
    }
    if print_hash {
        println!(
            "sha256 {}",
            ffhq_diffusion_rs::k2::sha256::sha256_hex(text.as_bytes())
        );
    }
    Ok(())
}

/// `k2 eval` — score one `K2W1` checkpoint on one frozen split and write per-example
/// predictions (`schema k2-pred-v1`). Refuses the test splits unless `--allow-test` is
/// passed: the test data is read once, after the protocol freeze.
fn eval_cmd(
    data_dir: &str,
    ckpt: &str,
    split: &str,
    out: Option<&str>,
    seed: u64,
    allow_test: bool,
) -> Result<(), String> {
    // every split except train and val is held out for the frozen evaluation: the
    // primary test slice, the extrapolation and stress slices, and the adversarial slices
    let held_out = split != "train" && split != "val";
    if held_out && !allow_test {
        return Err(format!(
            "refusing to read the held-out {split} split without --allow-test (train and val are the only unguarded splits)"
        ));
    }
    let bytes = std::fs::read(ckpt).map_err(|e| format!("read {ckpt}: {e}"))?;
    if bytes.len() < 32 || &bytes[0..4] != b"K2W1" {
        return Err(format!("{ckpt}: not a K2W1 checkpoint"));
    }
    let mut hdr = [0u32; 7];
    for (i, h) in hdr.iter_mut().enumerate() {
        let o = 4 + 4 * i;
        *h = u32::from_le_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
    }
    let flat: Vec<f32> = bytes[32..]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let slots = hdr[0] as usize;
    let d = hdr[2] as usize;
    let f3 = hdr[3] as usize;
    let heads = hdr[4] as usize;
    let f5 = hdr[5] as usize;
    let d_ff = hdr[6] as usize;
    // family: looped stores k = 0, deep stores cycles = 0, cln0 stores both
    let family = if f3 == 0 {
        "looped"
    } else if f5 == 0 {
        "deep"
    } else {
        "cln0"
    };
    // the K2W1 header does not store enc_hops: recover it from the parameter count
    let mut hops_used = 0usize;
    let mut cln0: Option<Cln0> = None;
    let mut looped: Option<Looped> = None;
    let mut deep: Option<Deep> = None;
    for hops in 1..=8usize {
        let n = match family {
            "cln0" => {
                let cfg = Cln0Config {
                    slots,
                    d,
                    k: f3,
                    heads,
                    cycles: f5,
                    d_ff,
                    enc_hops: hops,
                };
                let n = Cln0::init(cfg, 0).n_params();
                if n == flat.len() {
                    cln0 = Some(Cln0::from_flat(cfg, &flat));
                }
                n
            }
            "looped" => {
                let cfg = LoopedConfig {
                    slots,
                    d,
                    heads,
                    cycles: f5,
                    d_ff,
                    enc_hops: hops,
                };
                let n = Looped::init(cfg, 0).n_params();
                if n == flat.len() {
                    looped = Some(Looped::from_flat(cfg, &flat));
                }
                n
            }
            _ => {
                let cfg = DeepConfig {
                    slots,
                    d,
                    heads,
                    layers: f3,
                    d_ff,
                    enc_hops: hops,
                };
                let n = Deep::init(cfg, 0).n_params();
                if n == flat.len() {
                    deep = Some(Deep::from_flat(cfg, &flat));
                }
                n
            }
        };
        if n == flat.len() {
            hops_used = hops;
            break;
        }
    }
    if hops_used == 0 {
        return Err(format!(
            "{ckpt}: {} floats do not match any {family} config (slots {slots}, d {d}, heads {heads}, ff {d_ff}) with 1..=8 encoder hops",
            flat.len()
        ));
    }
    let path = format!("{data_dir}/{split}.bin");
    let samples = data::load(&path)?;
    let mut rng = Rng::new(seed ^ 0x5eed);
    let mut preds: Vec<(usize, f32, f32, bool)> = Vec::with_capacity(samples.len());
    let mut correct = 0usize;
    let mut reach_ok = 0usize;
    let mut reach_n = 0usize;
    let mut unreach_ok = 0usize;
    let mut unreach_n = 0usize;
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut tn = 0usize;
    let mut fn_ = 0usize;
    let mut per_n: std::collections::BTreeMap<usize, (usize, usize)> = std::collections::BTreeMap::new();
    let mut per_path: std::collections::BTreeMap<usize, (usize, usize)> = std::collections::BTreeMap::new();
    for (i, x) in samples.iter().enumerate() {
        let map = data::random_slot_map(&mut rng, x.n);
        let g = data::encode_graph(x, &map)?;
        let logit = match family {
            "cln0" => cln0.as_ref().unwrap().forward(&g, 0.0).0,
            "looped" => looped.as_ref().unwrap().forward(&g).0,
            _ => deep.as_ref().unwrap().forward(&g).0,
        };
        let prob = 1.0 / (1.0 + (-logit).exp());
        let pred = logit > 0.0;
        let ok = pred == x.label;
        if ok {
            correct += 1;
        }
        match (pred, x.label) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, false) => tn += 1,
            (false, true) => fn_ += 1,
        }
        if x.label {
            reach_n += 1;
            if ok {
                reach_ok += 1;
            }
            if let Some(p) = x.dist {
                let e = per_path.entry(p).or_insert((0, 0));
                e.1 += 1;
                if ok {
                    e.0 += 1;
                }
            }
        } else {
            unreach_n += 1;
            if ok {
                unreach_ok += 1;
            }
        }
        let e = per_n.entry(x.n).or_insert((0, 0));
        e.1 += 1;
        if ok {
            e.0 += 1;
        }
        preds.push((i, logit, prob, pred));
    }
    let acc = correct as f64 / samples.len().max(1) as f64;
    println!(
        "eval {family} on {split}: {} samples, accuracy {acc:.4}, reachable {:.4} ({}), unreachable {:.4} ({}), tp {tp} fp {fp} tn {tn} fn {fn_}",
        samples.len(),
        reach_ok as f64 / reach_n.max(1) as f64,
        reach_n,
        unreach_ok as f64 / unreach_n.max(1) as f64,
        unreach_n,
    );
    println!("  checkpoint {ckpt} ({family}, d {d}, heads {heads}, ff {d_ff}, hops {hops_used}, {} params)", flat.len());
    println!("  held-out access: {}", if held_out { "YES (--allow-test)" } else { "no" });
    if let Some(path) = out {
        let mut j = ffhq_diffusion_rs::k2::json::Json::obj();
        j.set("schema", ffhq_diffusion_rs::k2::json::Json::str("k2-pred-v1"));
        j.set("split", ffhq_diffusion_rs::k2::json::Json::str(split));
        j.set("family", ffhq_diffusion_rs::k2::json::Json::str(family));
        j.set("checkpoint", ffhq_diffusion_rs::k2::json::Json::str(ckpt));
        j.set(
            "checkpoint_sha256",
            ffhq_diffusion_rs::k2::json::Json::str(&ffhq_diffusion_rs::k2::sha256::sha256_hex(&bytes)),
        );
        j.set("seed", ffhq_diffusion_rs::k2::json::Json::uint(seed));
        j.set("held_out_access", ffhq_diffusion_rs::k2::json::Json::bool(held_out));
        j.set("samples", ffhq_diffusion_rs::k2::json::Json::uint(samples.len() as u64));
        let mut sm = ffhq_diffusion_rs::k2::json::Json::obj();
        sm.set("accuracy", ffhq_diffusion_rs::k2::json::Json::num(acc));
        sm.set(
            "reachable_accuracy",
            ffhq_diffusion_rs::k2::json::Json::num(reach_ok as f64 / reach_n.max(1) as f64),
        );
        sm.set(
            "unreachable_accuracy",
            ffhq_diffusion_rs::k2::json::Json::num(unreach_ok as f64 / unreach_n.max(1) as f64),
        );
        let mut cf = ffhq_diffusion_rs::k2::json::Json::obj();
        cf.set("tp", ffhq_diffusion_rs::k2::json::Json::uint(tp as u64));
        cf.set("fp", ffhq_diffusion_rs::k2::json::Json::uint(fp as u64));
        cf.set("tn", ffhq_diffusion_rs::k2::json::Json::uint(tn as u64));
        cf.set("fn", ffhq_diffusion_rs::k2::json::Json::uint(fn_ as u64));
        sm.set("confusion", cf);
        let mut pn = ffhq_diffusion_rs::k2::json::Json::obj();
        for (n, (ok, tot)) in &per_n {
            pn.set(&n.to_string(), ffhq_diffusion_rs::k2::json::Json::num(*ok as f64 / (*tot).max(1) as f64));
        }
        sm.set("per_n_accuracy", pn);
        let mut pp = ffhq_diffusion_rs::k2::json::Json::obj();
        for (p, (ok, tot)) in &per_path {
            pp.set(&p.to_string(), ffhq_diffusion_rs::k2::json::Json::num(*ok as f64 / (*tot).max(1) as f64));
        }
        sm.set("per_path_accuracy", pp);
        j.set("summary", sm);
        let mut arr = ffhq_diffusion_rs::k2::json::Json::arr();
        for (i, logit, prob, pred) in &preds {
            let mut e = ffhq_diffusion_rs::k2::json::Json::obj();
            e.set("i", ffhq_diffusion_rs::k2::json::Json::uint(*i as u64));
            e.set(
                "label",
                ffhq_diffusion_rs::k2::json::Json::uint(samples[*i].label as u64),
            );
            e.set("logit", ffhq_diffusion_rs::k2::json::Json::num(*logit as f64));
            e.set("prob", ffhq_diffusion_rs::k2::json::Json::num(*prob as f64));
            e.set("pred", ffhq_diffusion_rs::k2::json::Json::uint(*pred as u64));
            arr.push(e);
        }
        j.set("predictions", arr);
        std::fs::write(path, j.to_string_pretty()).map_err(|e| format!("write {path}: {e}"))?;
        println!("wrote {path}");
    }
    Ok(())
}
