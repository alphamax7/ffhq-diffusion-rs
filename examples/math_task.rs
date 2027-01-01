//! F16 — a mathematics reasoning task: verified data, exact oracle, trained model.
//!
//! ```text
//! cargo run --example math_task
//! ```
//!
//! It shows the whole reasoning path on one small arithmetic task:
//!
//! 1. generate `a + b` problems with the F13 generator (`reasoning::generators`);
//! 2. check every target against the exact oracle (`reasoning::oracle`) — no model, no
//!    floating point, no guessing;
//! 3. split train / test by the near-duplicate key so no problem or value multiset
//!    appears on both sides (`reasoning::split`);
//! 4. encode each problem into byte tokens and the structured answer alphabet
//!    (`reasoning_arch::encode_problem` / `encode_answer`);
//! 5. train the small baseline `ReasoningNet` with the F09 `Trainer`;
//! 6. score the held-out split with exact match (`reasoning_arch::evaluate`).
//!
//! The numbers printed here are this run's, on this host, with the seed below. They are
//! an illustration of the API, not a claim about reasoning: the recorded F14 results are
//! in `docs/REASONING_ARCH_CONTRACT.md` §7.
//!
//! **CPU only** and deterministic.

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::data::dataset::Split;
use ffhq_diffusion_rs::reasoning::generators::arithmetic::ArithmeticGenerator;
use ffhq_diffusion_rs::reasoning::generators::Generator;
use ffhq_diffusion_rs::reasoning::oracle::{self, OracleAnswer};
use ffhq_diffusion_rs::reasoning::schema::{Op, ReasoningRecord, Template};
use ffhq_diffusion_rs::reasoning::split::{SplitProfile, ValueRange};
use ffhq_diffusion_rs::reasoning_arch::{
    encode_answer, encode_problem, evaluate, examples_from_records, ArchConfig, ReasoningNet,
    ReasoningTask,
};
use ffhq_diffusion_rs::train::{Trainer, TrainerConfig};

fn main() -> Result<()> {
    let seed = 7u64;

    // ---------------------------------------------------------------------------------
    // 1. verified data: the generator, then the oracle on every record
    // ---------------------------------------------------------------------------------
    let profile = SplitProfile {
        split: Split::Train,
        seed,
        templates: vec![Template::ArithSum],
        operators: vec![Op::Add],
        range: ValueRange::new(1, 9)?,
        max_depth: 1,
    };
    let all: Vec<ReasoningRecord> = ArithmeticGenerator::new()
        .generate(&profile, Template::ArithSum, 81)?
        .records;
    println!("generated {} arithmetic problems", all.len());

    for r in &all {
        // the target is recomputed from the problem by the oracle, never trusted
        let answer = oracle::answer_of(&r.problem)?;
        let checked = oracle::verify_record_parts(&r.problem, &r.target)?;
        assert_eq!(answer, checked, "the record's target must equal the oracle's answer");
        if let OracleAnswer::Int(v) = answer {
            let stored = r.target.clone();
            let _ = (v, stored);
        }
    }
    println!("every target agrees with the oracle ({} records checked)", all.len());
    let first = all[0].clone();
    println!(
        "example: id={} template={:?} canonical=\"{}\" surface=\"{}\" answer={:?}",
        first.id,
        first.template,
        first.problem.canonical(),
        first.surface,
        first.target
    );

    // ---------------------------------------------------------------------------------
    // 2. a leak-free split by the near-duplicate key
    // ---------------------------------------------------------------------------------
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
    let (train_recs, test_recs): (Vec<ReasoningRecord>, Vec<ReasoningRecord>) =
        all.into_iter().partition(|r| train_keys.contains(&r.near_duplicate_key()));
    println!("train {} / test {}", train_recs.len(), test_recs.len());
    assert!(
        test_recs
            .iter()
            .all(|t| !train_recs.iter().any(|r| r.near_duplicate_key() == t.near_duplicate_key())),
        "train and test must share no near-duplicate key"
    );

    // ---------------------------------------------------------------------------------
    // 3. encode: byte tokens in, structured answer slots out
    // ---------------------------------------------------------------------------------
    let cfg = ArchConfig::baseline(seed);
    let train = examples_from_records(&train_recs, &cfg)?;
    let test = examples_from_records(&test_recs, &cfg)?;
    let ex = &train[0];
    // encoding the canonical text again gives exactly the tokens the example holds
    let tokens = encode_problem(&first.problem.canonical(), cfg.max_seq)?;
    let answer = encode_answer(&ex.answer, cfg.answer_slots)?;
    println!(
        "encoded example: problem_tokens={} answer_slots={} target={:?} answer=\"{}\"",
        ex.problem.tokens.len(),
        answer.len(),
        ex.target,
        ex.answer
    );
    println!(
        "re-encoded \"{}\" -> {} tokens {:?}",
        first.problem.canonical(),
        tokens.len(),
        tokens
    );
    assert_eq!(encode_answer(&ex.answer, cfg.answer_slots)?, ex.target, "answer encoding is exact");

    // ---------------------------------------------------------------------------------
    // 4. train the baseline with the framework trainer
    // ---------------------------------------------------------------------------------
    let epochs = 300usize;
    let batch = 16usize;
    let lr = 0.01f32;
    let net = ReasoningNet::new(cfg.clone())?;
    println!("model: {} parameters", net.n_params()?);
    let mut task = ReasoningTask::new(net, train.clone(), test.clone(), batch, seed)?;
    let mut optim = ffhq_diffusion_rs::optim::AdamW::new(ffhq_diffusion_rs::optim::AdamWConfig {
        weight_decay: 0.0,
        missing_grad: ffhq_diffusion_rs::optim::MissingGradPolicy::Skip,
        ..ffhq_diffusion_rs::optim::AdamWConfig::new(lr)
    })?;
    let sched = ffhq_diffusion_rs::optim::ConstantLr::new(lr)?;
    let mut trainer = Trainer::new(TrainerConfig::new(epochs, seed).with_validate_every(50))?;
    let report = trainer.run(&mut task, &mut optim, &sched)?;
    println!(
        "trained {} epochs, {} optimizer steps",
        report.epochs_run, report.global_steps
    );
    for r in &report.records {
        if r.validation.is_some() || r.epoch + 1 == epochs {
            println!(
                "  epoch {:>2}  train_loss {:>8.4}  val_exact {}",
                r.epoch,
                r.loss.unwrap_or(f64::NAN),
                r.validation
                    .as_ref()
                    .and_then(|v| v.metric("exact_match"))
                    .map(|v| format!("{v:.3}"))
                    .unwrap_or_else(|| "-".to_string())
            );
        }
    }

    // ---------------------------------------------------------------------------------
    // 5. score the held-out problems with exact match
    // ---------------------------------------------------------------------------------
    let trained = task.net();
    let eval = evaluate(trained, &test)?;
    let train_eval = evaluate(trained, &train)?;
    println!(
        "\ntrain: n={} exact_match={:.3} slot_accuracy={:.3}",
        train_eval.n, train_eval.exact_match, train_eval.slot_accuracy
    );
    println!(
        "test : n={} exact_match={:.3} well_formed={:.3} slot_accuracy={:.3} mean_steps={:.2}",
        eval.n, eval.exact_match, eval.well_formed, eval.slot_accuracy, eval.mean_steps
    );
    for g in &eval.by_template {
        println!("  template {:<12} n={:<3} exact={:.3}", g.name, g.n, g.exact_match);
    }
    println!(
        "\nnote: this is one small run on one template family, not a claim about reasoning.\n\
         The recorded F14 measurement for this baseline on this task is train exact 0.604 /\n\
         test exact 0.000 (docs/REASONING_ARCH_CONTRACT.md §7.1): the model fits part of the\n\
         training set and does not generalise to unseen operand pairs."
    );
    println!("ok: math_task ran on the CPU");
    Ok(())
}
