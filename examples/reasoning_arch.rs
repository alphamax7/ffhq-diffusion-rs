//! F14 — the end-to-end experiment: train the baseline and the hybrid candidate on the
//! F13 verified corpus, checkpoint the trained model, and run the ablation suite.
//!
//! ```text
//! cargo run --release --example reasoning_arch
//! ```
//!
//! Two evaluation settings are reported, because they answer two different questions:
//!
//! * **in-distribution arithmetic** — one template family (`arith.sum`, operands `1..9`),
//!   one generation call split by index into 75 train / 25 test problems, with any test
//!   problem whose near-duplicate key occurs in train dropped. This measures whether the
//!   model learns the task at all.
//! * **F13 strict partition** — `reasoning::corpus::generate`: validation and test use
//!   template families that never occur in train. This measures template generalisation,
//!   and for a small model trained on three templates it is expected to be near zero.
//!
//! Everything is host (CPU) and deterministic: the same seed gives the same corpus, the
//! same model and the same numbers. The measured numbers printed here are the ones
//! recorded in `docs/REASONING_ARCH_CONTRACT.md` §7.

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::data::dataset::Split;
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::reasoning::corpus;
use ffhq_diffusion_rs::reasoning::generators::arithmetic::ArithmeticGenerator;
use ffhq_diffusion_rs::reasoning::generators::Generator;
use ffhq_diffusion_rs::reasoning::schema::{Op, ReasoningRecord, Template};
use ffhq_diffusion_rs::reasoning::split::{SplitProfile, ValueRange};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::reasoning_arch::{
    estimate, examples_from_records, measure_forward_millis, run_ablation, run_variant,
    ArchConfig, EncodedExample, EvalReport, Preset, ReasoningNet, ReasoningTask,
};

fn print_eval(label: &str, r: &EvalReport) {
    println!(
        "  {label:<10} n={:<4} exact={:.3} well_formed={:.3} slot_acc={:.3} steps={:.2}",
        r.n, r.exact_match, r.well_formed, r.slot_accuracy, r.mean_steps
    );
    for g in &r.by_domain {
        println!(
            "    domain {:<12} n={:<4} exact={:.3} slot_acc={:.3}",
            g.name, g.n, g.exact_match, g.slot_accuracy
        );
    }
    for g in &r.by_template {
        println!(
            "    template {:<18} n={:<4} exact={:.3} slot_acc={:.3}",
            g.name, g.n, g.exact_match, g.slot_accuracy
        );
    }
}

/// The in-distribution split: every `arith.sum` problem with operands in `1..9`
/// (81 ordered pairs, 45 distinct value multisets), grouped by the near-duplicate key
/// and split by key — the first two thirds of the sorted keys train, the rest test.
/// Train and test therefore share no problem and no value multiset.
fn in_distribution_split(seed: u64) -> Result<(Vec<ReasoningRecord>, Vec<ReasoningRecord>)> {
    let profile = SplitProfile {
        split: Split::Train,
        seed,
        templates: vec![Template::ArithSum],
        operators: vec![Op::Add, Op::Sub, Op::Mul],
        range: ValueRange::new(1, 9)?,
        max_depth: 1,
    };
    let all = ArithmeticGenerator::new()
        .generate(&profile, Template::ArithSum, 81)?
        .records;
    let mut keys: Vec<String> = Vec::new();
    for r in &all {
        let k = r.near_duplicate_key();
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys.sort();
    let cut = keys.len() * 2 / 3;
    let train_keys = &keys[..cut];
    let mut train = Vec::new();
    let mut test = Vec::new();
    for r in all {
        if train_keys.contains(&r.near_duplicate_key()) {
            train.push(r);
        } else {
            test.push(r);
        }
    }
    Ok((train, test))
}

fn forward_logits(model: &ReasoningNet, ex: &EncodedExample) -> Result<Vec<f32>> {
    let mut g = Graph::new();
    let out = model.forward_problem(&mut ForwardCtx::new(&mut g), &ex.problem)?;
    Ok(out.logits.host_data()?.to_vec())
}

fn main() -> Result<()> {
    let seed = 7u64;
    let epochs = 300usize;
    let batch = 16usize;
    let lr = 0.01f32;

    // 1. the presets and the resource estimator
    println!("== presets and resource estimator ==");
    for p in Preset::all() {
        let cfg = ArchConfig::preset(p, seed);
        let e = estimate(&cfg, 16)?;
        println!(
            "preset {:<7} d={} params={} macs/example={} activation_bytes={}",
            p.name(),
            cfg.d_model,
            e.params,
            e.macs_per_example,
            e.activation_bytes_per_example
        );
    }

    // 2. the in-distribution arithmetic task
    println!("\n== in-distribution arithmetic (arith.sum, operands 1..9) ==");
    let (train_recs, test_recs) = in_distribution_split(0xA11C_E000_0000_0007)?;
    // The same two keys F13's leakage check uses: the canonical form and the
    // near-duplicate key (template + value multiset).
    let train_canonical: Vec<String> = train_recs.iter().map(|r| r.canonical()).collect();
    let train_near: Vec<String> = train_recs.iter().map(|r| r.near_duplicate_key()).collect();
    let canonical_overlap = test_recs
        .iter()
        .filter(|r| train_canonical.contains(&r.canonical()))
        .count();
    let near_overlap = test_recs
        .iter()
        .filter(|r| train_near.contains(&r.near_duplicate_key()))
        .count();
    println!(
        "records: train={} test={} canonical_overlap={} near_duplicate_overlap={}",
        train_recs.len(),
        test_recs.len(),
        canonical_overlap,
        near_overlap
    );
    assert_eq!(canonical_overlap, 0, "the test set must not repeat a training problem");
    assert_eq!(near_overlap, 0, "the test set must not repeat a training value multiset");
    let hybrid_cfg = ArchConfig::hybrid(seed);
    let base_cfg = ArchConfig::baseline(seed);
    let train = examples_from_records(&train_recs, &hybrid_cfg)?;
    let test = examples_from_records(&test_recs, &hybrid_cfg)?;

    for (name, cfg) in [("baseline", &base_cfg), ("hybrid", &hybrid_cfg)] {
        let r = run_variant(name, cfg, &train, &test, epochs, batch, seed, lr)?;
        println!(
            "{name}: params={} macs/example={} epochs={} train_seconds={:.2} train_exact={:.3}",
            r.params, r.macs_per_example, r.epochs, r.train_seconds, r.train_exact_match
        );
        print_eval("test", &r.eval);
    }

    // 3. a reproducible checkpoint: train the hybrid, save it, reload into a fresh model
    println!("\n== checkpoint round trip ==");
    let mut task = ReasoningTask::new(
        ReasoningNet::new(hybrid_cfg.clone())?,
        train.clone(),
        test.clone(),
        batch,
        seed,
    )?;
    let mut optim = ffhq_diffusion_rs::optim::AdamW::new(ffhq_diffusion_rs::optim::AdamWConfig {
        weight_decay: 0.0,
        missing_grad: ffhq_diffusion_rs::optim::MissingGradPolicy::Skip,
        ..ffhq_diffusion_rs::optim::AdamWConfig::new(lr)
    })?;
    let sched = ffhq_diffusion_rs::optim::ConstantLr::new(lr)?;
    let mut trainer =
        ffhq_diffusion_rs::train::Trainer::new(ffhq_diffusion_rs::train::TrainerConfig::new(
            epochs, seed,
        ))?;
    trainer.run(&mut task, &mut optim, &sched)?;
    let trained = task.net();
    let mut ck = Checkpoint::from_module(trained)?;
    for (k, v) in trained.config_pairs() {
        ck.set_config(&k, &v);
    }
    ck.set_metadata("run.seed", &seed.to_string());
    let path = std::env::temp_dir()
        .join("micromind_reasoning_arch.chk")
        .to_string_lossy()
        .to_string();
    ck.write_to(&path)?;
    let back = Checkpoint::read_from(&path)?;
    let restored_cfg = ArchConfig::from_pairs(&back.config)?;
    let fresh = ReasoningNet::new(restored_cfg)?;
    let loaded = back.load_state_into(&fresh, &LoadOptions::strict())?;
    let before = forward_logits(trained, &test[0])?;
    let after = forward_logits(&fresh, &test[0])?;
    println!(
        "checkpoint: {} tensors, restored {}; forward bit-identical: {}",
        ck.state.len(),
        loaded.loaded.len(),
        before == after
    );
    assert_eq!(before, after, "the restored model must reproduce the forward");

    let ms = measure_forward_millis(trained, &test, 5)?;
    println!("measured forward time: {ms:.4} ms/example (this host)");

    // 4. the ablation suite: matched steps, then matched compute
    println!("\n== ablation suite ==");
    for matched in [false, true] {
        let report = run_ablation(&train, &test, seed, epochs, batch, matched, lr)?;
        println!(
            "\nablation (matched_compute={matched}, seq_len={}):",
            report.seq_len
        );
        println!(
            "  {:<20} {:>7} {:>10} {:>6} {:>8} {:>8} {:>8} {:>8} {:>8}",
            "variant", "params", "macs/ex", "epochs", "train_ex", "test_ex", "slot_acc", "steps", "seconds"
        );
        for r in &report.results {
            println!(
                "  {:<20} {:>7} {:>10} {:>6} {:>8.3} {:>8.3} {:>8.3} {:>8.2} {:>8.2}",
                r.name,
                r.params,
                r.macs_per_example,
                r.epochs,
                r.train_exact_match,
                r.eval.exact_match,
                r.eval.slot_accuracy,
                r.eval.mean_steps,
                r.train_seconds
            );
        }
    }

    // 5. the F13 strict partition: held-out template families
    println!("\n== F13 strict partition (held-out template families) ==");
    let c = corpus::generate(60)?;
    println!(
        "corpus: train={} validation={} test={} isolation_clean={}",
        c.train.len(),
        c.validation.len(),
        c.test.len(),
        c.isolation.is_clean()
    );
    let strict_train = examples_from_records(&c.train, &hybrid_cfg)?;
    let strict_test = examples_from_records(&c.test, &hybrid_cfg)?;
    for (name, cfg) in [("baseline", &base_cfg), ("hybrid", &hybrid_cfg)] {
        let r = run_variant(name, cfg, &strict_train, &strict_test, 60, batch, seed, lr)?;
        println!(
            "{name}: train_exact={:.3} test_exact={:.3} test_slot_acc={:.3}",
            r.train_exact_match, r.eval.exact_match, r.eval.slot_accuracy
        );
        print_eval("test", &r.eval);
    }

    Ok(())
}
