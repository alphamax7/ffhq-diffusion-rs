//! R2 speed test — times the expensive deterministic stages of the R2 suites and checks
//! that their digests are unchanged.
//!
//! ```text
//! cargo run --release --bin r2_speed                # uses every core (at most 8 workers)
//! cargo run --release --bin r2_speed -- 1           # one worker: the old sequential path
//! cargo run --release --bin r2_speed -- 8           # a fixed worker count
//! cargo run --release --bin r2_speed -- 1 proof     # only the proof manifest stage
//! cargo run --release --bin r2_speed -- 8 algebra   # only the algebra manifest stage
//! ```
//!
//! Stages: `proof`, `algebra`, `rep`, `ics`, `train`, `uncert`, `meta`, `continual`,
//! `transfer` (no third argument runs them all).
//!
//! The worker count is also read from `R2_THREADS` when no argument is given. Every stage
//! prints its wall time and the digest it produced; a digest that does not match the value
//! frozen in `research/R2_XX/results.json` is reported as `MISMATCH`. Run it with `1` and
//! with the default and compare the two columns: the times should scale with the worker
//! count and every digest must stay `ok`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ffhq_diffusion_rs::progress::Progress;

use ffhq_diffusion_rs::r2::{continual, expr_d_gen, ics_gen, ics_learn, meta, proof_gen, rep_gen, transfer, transfer_gen, uncert};

/// A frozen digest: (label, expected, actual).
fn check(label: &str, expected: &str, actual: String) -> bool {
    let ok = expected == actual;
    println!(
        "  {:<44} {} {}",
        label,
        if ok { "ok      " } else { "MISMATCH" },
        actual
    );
    if !ok {
        println!("  {:<44} expected {}", label, expected);
    }
    ok
}

/// Run one stage with a progress bar on stderr. The bar is fed by the generators' counter
/// (`r2::par::progress_done`); a stage that does not count its items fills the bar when it
/// returns.
fn run_with_bar<T>(label: &str, total: usize, f: impl FnOnce() -> T) -> T {
    let total = total.max(1);
    ffhq_diffusion_rs::r2::par::progress_reset(total);
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = Arc::clone(&stop);
    let label = label.to_string();
    let handle = std::thread::spawn(move || {
        let mut pb = Progress::new(total, &label);
        while !stop2.load(Ordering::Relaxed) {
            let stage = ffhq_diffusion_rs::r2::par::progress_stage();
            if !stage.is_empty() {
                pb.set_postfix(&stage);
            }
            pb.set(ffhq_diffusion_rs::r2::par::progress_done().min(total));
            std::thread::sleep(Duration::from_millis(120));
        }
        pb.set(ffhq_diffusion_rs::r2::par::progress_done().min(total));
        pb.finish();
    });
    let out = f();
    let done = ffhq_diffusion_rs::r2::par::progress_done();
    ffhq_diffusion_rs::r2::par::progress_add(total.saturating_sub(done));
    stop.store(true, Ordering::Relaxed);
    let _ = handle.join();
    out
}

/// A digest with no frozen expectation yet: printed so it can be compared by hand.
fn info(label: &str, actual: String) {
    println!("  {:<44} info     {}", label, actual);
}

fn main() {
    let arg = std::env::args().nth(1);
    if let Some(a) = arg.as_ref() {
        std::env::set_var("R2_THREADS", a);
    }
    let only: Option<String> = std::env::args().nth(2);
    let want = |name: &str| match only.as_deref() {
        None => true,
        Some(x) => x == "all" || x == name,
    };
    let par = std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1);
    println!("R2 speed test");
    println!(
        "  machine parallelism = {}, R2_THREADS = {} -> {} worker(s)",
        par,
        std::env::var("R2_THREADS").unwrap_or_else(|_| "(unset)".to_string()),
        ffhq_diffusion_rs::r2::par::worker_threads(64)
    );
    println!();
    let t_all = Instant::now();
    let mut bad = 0usize;

    // ---- R2-04 proof manifest -----------------------------------------------------
    if want("proof") {
    println!("R2-04 proof manifest (860 instances, 8 splits)");
    let t = Instant::now();
    let pm = run_with_bar("R2-04 proof manifest", proof_gen::SIZES_P.iter().sum(), proof_gen::generate_manifest);
    println!("  time {:.1} s", t.elapsed().as_secs_f64());
    let want_proof = [
        ("train", "bf01ff8d51fb7ece212bbd0107c28d6ede98d251408c83befee912a4134891c6"),
        ("val", "e5ef1d39ce525da5da31d42e1f4956d655c009042c6172efdce515fba0009627"),
        ("formula_composition_holdout", "ca68e786f3c290a469d26c958b6f085802a61aabd527b3f34abcd5048792fe70"),
        ("proof_depth_holdout", "18879710dbd8c91a1dfc7424e265106d971f4ca016049a0b5da6b3a0d81e6872"),
        ("premise_count_holdout", "c3e6d03851e9aada000729d9fa500a8a9b93729d9275bbc30f366015514a69cf"),
        ("connective_combination_holdout", "562a88b07bfcede2a2c09b5d5a8e8f9325c428c2a9265254ec2c57494d7c2e15"),
        ("paired", "a656d82e6b3e72a3e27f1d6969b47bb3b44b14b3f4307a5e07516432d011150e"),
        ("invalid", "c828e4243c596274e8bc31d08b3bbbb3bee94e0934d5384504e9e08137bf47c2"),
    ];
    for (s, want) in want_proof.iter() {
        let v: Vec<_> = pm.iter().filter(|i| i.split == *s).cloned().collect();
        if !check(&format!("proof/{s}"), want, proof_gen::split_digest(&v)) {
            bad += 1;
        }
    }
    println!();
    }

    // ---- R2-03 algebra manifest ----------------------------------------------------
    if want("algebra") {
    println!("R2-03 algebra manifest (the slowest stage: one exact oracle per candidate)");
    let t = Instant::now();
    let am = run_with_bar("R2-03 algebra manifest", expr_d_gen::SIZES_D.iter().sum(), || {
        expr_d_gen::generate_manifest().expect("algebra manifest")
    });
    println!("  time {:.1} s", t.elapsed().as_secs_f64());
    for s in expr_d_gen::SPLITS_D.iter() {
        let v: Vec<_> = am.iter().filter(|i| i.split == *s).cloned().collect();
        info(&format!("algebra/{s}"), expr_d_gen::split_digest(&v));
    }
    println!();
    }

    // ---- R2-06 repair manifest -----------------------------------------------------
    if want("rep") {
    println!("R2-06 repair manifest");
    let t = Instant::now();
    let rm = run_with_bar("R2-06 repair manifest", 0, rep_gen::generate_manifest);
    println!("  time {:.1} s ({} instances)", t.elapsed().as_secs_f64(), rm.len());
    for s in rep_gen::SPLITS.iter() {
        info(&format!("rep/{s}"), rep_gen::split_digest(&rm, s));
    }
    println!();
    }

    // ---- the shared pool (needed by the ics, train and uncert stages) --------------
    let pool = if want("ics") || want("train") || want("uncert") {
        let t = Instant::now();
        let p = run_with_bar("R2-10 pool", 860 + 2350, ics_gen::Pool::build);
        println!("  pool time {:.1} s", t.elapsed().as_secs_f64());
        Some(p)
    } else {
        None
    };

    // ---- R2-10 pool + suite --------------------------------------------------------
    if want("ics") {
    println!("R2-10 integrated suite (the pool rebuilds the proof, algebra and repair manifests)");
    let t = Instant::now();
    let pool = pool.as_ref().expect("pool");
    let suite = run_with_bar("R2-10 suite", 0, || ics_gen::generate_all(pool));
    println!("  suite time {:.1} s ({} tasks)", t.elapsed().as_secs_f64(), suite.len());
    if !check(
        "ics/test (R2-11 clean reference)",
        "0b7ece8d0552c0aa",
        ics_gen::split_digest(&suite, "test"),
    ) {
        bad += 1;
    }
    println!();
    }

    // ---- R2-11 training cost -------------------------------------------------------
    if want("train") {
    println!("R2-11 r209 training (60 epochs, lr 0.05, seed 1)");
    let t = Instant::now();
    let net = run_with_bar("R2-11 r209 training", 0, || {
        ics_learn::train_r209(pool.as_ref().expect("pool"), 60, 0.05, 1)
    });
    println!("  time {:.1} s ({} parameters)", t.elapsed().as_secs_f64(), net.parameters());
    println!();
    }

    // ---- R2-12 uncertainty suite ---------------------------------------------------
    if want("uncert") {
    println!("R2-12 uncertainty suite");
    let t = Instant::now();
    let u = run_with_bar("R2-12 uncertainty suite", 0, || {
        uncert::generate_all(pool.as_ref().expect("pool"))
    });
    println!("  time {:.1} s ({} tasks)", t.elapsed().as_secs_f64(), u.len());
    for (s, want) in [
        ("train", "490213768faa67d5"),
        ("val", "48ed3fd53705867c"),
        ("test", "9abbaf19d5f957cb"),
    ] {
        if !check(&format!("uncert/{s}"), want, uncert::split_digest(&u, s)) {
            bad += 1;
        }
    }
    println!();
    }

    // ---- R2-13 metareasoning suite -------------------------------------------------
    if want("meta") {
    println!("R2-13 metareasoning suite");
    let t = Instant::now();
    let m = run_with_bar("R2-13 metareasoning suite", 0, meta::generate_all);
    println!("  time {:.1} s ({} instances)", t.elapsed().as_secs_f64(), m.len());
    for (s, want) in [
        ("train", "225d3c5d7f25ecea"),
        ("test", "ff0d3b4faf921a8d"),
        ("depth_holdout", "82dc5f099e2db219"),
        ("composition_holdout", "1ff8f352d532cd16"),
        ("budget_holdout", "284f747104cc51ea"),
    ] {
        if !check(&format!("meta/{s}"), want, meta::split_digest(&m, s)) {
            bad += 1;
        }
    }
    println!();
    }

    // ---- R2-14 continual suite -----------------------------------------------------
    let su = if want("continual") || want("train") {
        let t = Instant::now();
        let s0 = run_with_bar("R2-14 continual suite", 860 + 2350, continual::build_suite);
        println!("  continual suite time {:.1} s", t.elapsed().as_secs_f64());
        Some(s0)
    } else {
        None
    };
    if want("continual") {
    println!("R2-14 continual suite (the three training-sample digests)");
    let su = su.as_ref().expect("suite");
    for (d, name, want) in [
        (0usize, "algo", "bf8fe4148d4cc771"),
        (1, "proof", "047fc7ff26f44d39"),
        (2, "algebra", "063879db3f65358f"),
    ] {
        if !check(&format!("continual/{name}"), want, su.digests[d].clone()) {
            bad += 1;
        }
    }
    println!();
    }

    // ---- R2-14 training cost -------------------------------------------------------
    if want("train") {
    println!("R2-14 sequential training (20 epochs x 3 domains, seed 1)");
    let t = Instant::now();
    let run = run_with_bar("R2-14 sequential training", 0, || {
        continual::sequential(1, su.as_ref().expect("suite"), 20, 0.05)
    });
    println!(
        "  time {:.1} s ({} sample updates, acc {:.3})",
        t.elapsed().as_secs_f64(),
        run.updates,
        continual::acc(&run.matrix)
    );
    println!();
    }

    // ---- R2-09 transfer manifest ---------------------------------------------------
    if want("transfer") {
    println!("R2-09 transfer manifest");
    let t = Instant::now();
    let tm = run_with_bar("R2-09 transfer algebra", 2350, transfer_gen::algebra_manifest);
    println!("  time {:.1} s", t.elapsed().as_secs_f64());
    if !check(
        "transfer/algebra/test",
        "74137190d68e6c1f",
        transfer_gen::algebra_digest(&tm.test),
    ) {
        bad += 1;
    }
    let _ = transfer::D_IN;
    println!();
    }

    println!(
        "total {:.1} s, {} digest mismatch(es)",
        t_all.elapsed().as_secs_f64(),
        bad
    );
    if bad > 0 {
        std::process::exit(1);
    }
}
