//! F14 — tests for the modular reasoning architecture.
//!
//! Everything here is host (CPU): every framework parameter is a host tensor (F04) and
//! every layer is host-only (F06), so there is no GPU path to exercise. The GPU checks
//! of F14 are SKIPPED in the scheduled environment (they need the user's RTX 3050);
//! `docs/REASONING_ARCH_CONTRACT.md` §8 lists the commands the user can run.
//!
//! The training tests are deliberately tiny (a dozen examples, a few dozen epochs) so
//! the whole file runs in seconds in the debug profile the test command uses.

use std::fs;
use std::path::PathBuf;

use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};
use ffhq_diffusion_rs::core::error::{Error, Result};
use ffhq_diffusion_rs::data::dataset::Split;
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode};
use ffhq_diffusion_rs::nn::{named_parameters, set_mode};
use ffhq_diffusion_rs::train::Task;
use ffhq_diffusion_rs::reasoning::generators::arithmetic::ArithmeticGenerator;
use ffhq_diffusion_rs::reasoning::generators::Generator;
use ffhq_diffusion_rs::reasoning::schema::{Domain, Op, ReasoningRecord, Template};
use ffhq_diffusion_rs::reasoning::split::{SplitProfile, ValueRange};
use ffhq_diffusion_rs::reasoning_arch::ablation::{matched_epochs, mean_seq_len};
use ffhq_diffusion_rs::reasoning_arch::{
    answer_loss, answer_text, decode_answer, encode_answer, encode_problem, estimate, evaluate,
    examples_from_records, head_index, measure_forward_millis, normalize_answer, run_ablation,
    variants, ArchConfig, EncodedExample, Preset, ReasoningNet, ReasoningTask,
    ANSWER_CLASSES, PAD_CLASS,
};

// ---------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------

/// `count` verified `arith.sum` records with operands in `1..=max`.
fn sum_records(seed: u64, count: usize, max: i64) -> Vec<ReasoningRecord> {
    let profile = SplitProfile {
        split: Split::Train,
        seed,
        templates: vec![Template::ArithSum],
        operators: vec![Op::Add, Op::Sub, Op::Mul],
        range: ValueRange::new(1, max).expect("value range"),
        max_depth: 1,
    };
    ArithmeticGenerator::new()
        .generate(&profile, Template::ArithSum, count)
        .expect("generation")
        .records
}

fn logits_of(model: &ReasoningNet, ex: &EncodedExample) -> Result<Vec<f32>> {
    let mut g = Graph::new();
    let out = model.forward_problem(&mut ForwardCtx::new(&mut g), &ex.problem)?;
    Ok(out.logits.host_data()?.to_vec())
}

fn mean_loss(model: &ReasoningNet, examples: &[EncodedExample]) -> Result<f32> {
    let mut g = Graph::new();
    let mut total = 0f32;
    for ex in examples {
        let out = model.forward_problem(&mut ForwardCtx::new(&mut g), &ex.problem)?;
        let l = answer_loss(&mut g, &out.logits, &ex.target)?;
        total += l.host_data()?[0];
    }
    Ok(total / examples.len() as f32)
}

// ---------------------------------------------------------------------------------------
// encoding
// ---------------------------------------------------------------------------------------

#[test]
fn answer_normalisation_is_exact() {
    assert_eq!(normalize_answer(" 42 ").expect("int"), "42");
    assert_eq!(normalize_answer("+7").expect("plus"), "7");
    assert_eq!(normalize_answer("007").expect("zeros"), "7");
    assert_eq!(normalize_answer("-0").expect("neg zero"), "0");
    assert_eq!(normalize_answer("6/4").expect("fraction"), "3/2");
    assert_eq!(normalize_answer("4/2").expect("integer fraction"), "2");
    assert_eq!(normalize_answer("-6/4").expect("negative fraction"), "-3/2");
    assert_eq!(normalize_answer(" 3 / 2 ").expect("spaces"), "3/2");
    // malformed answers are an error, never a silent pass
    assert!(normalize_answer("").is_err());
    assert!(normalize_answer("abc").is_err());
    assert!(normalize_answer("1/0").is_err());
    assert!(normalize_answer("1/2/3").is_err());
}

#[test]
fn problem_encoding_is_lossless_and_bounded() {
    let text = "arith:(3+4)";
    let tokens = encode_problem(text, 24).expect("encode");
    let back: String = tokens.iter().map(|&t| t as u8 as char).collect();
    assert_eq!(back, text);
    assert!(encode_problem("", 24).is_err(), "an empty problem is refused");
    assert!(
        encode_problem("arith:(1111111111111111111111111+1)", 24).is_err(),
        "a problem longer than max_seq is refused, never truncated"
    );
}

#[test]
fn answer_encoding_round_trips() {
    let slots = encode_answer("3/2", 6).expect("encode");
    assert_eq!(slots.len(), 6);
    assert_eq!(decode_answer(&slots).expect("decode"), "3/2");
    assert_eq!(slots[3], PAD_CLASS);
    assert_eq!(ANSWER_CLASSES, 13);

    // a padded answer, then a non-pad class after a pad class: refused
    assert!(decode_answer(&[PAD_CLASS, 1]).is_err());
    // a class outside the alphabet: refused
    assert!(decode_answer(&[ANSWER_CLASSES + 4]).is_err());
    // an answer longer than the slots: refused, not truncated
    assert!(encode_answer("1234567", 6).is_err());
    // a character outside the alphabet: refused
    assert!(encode_answer("2+3", 6).is_err());
}

#[test]
fn examples_carry_the_oracle_answer() {
    let records = sum_records(11, 4, 9);
    let cfg = ArchConfig::small(3);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    assert_eq!(examples.len(), records.len());
    for (ex, r) in examples.iter().zip(records.iter()) {
        let oracle = answer_text(&r.problem).expect("oracle answer");
        assert_eq!(ex.answer, oracle);
        assert_eq!(decode_answer(&ex.target).expect("decode"), oracle);
        assert_eq!(ex.problem.domain, r.domain);
        assert_eq!(ex.template, r.template.name());
        assert_eq!(ex.problem.tokens.len(), r.canonical().len());
    }
}

// ---------------------------------------------------------------------------------------
// configuration and estimator
// ---------------------------------------------------------------------------------------

#[test]
fn config_validation_rejects_impossible_architectures() {
    let good = ArchConfig::small(1);
    assert!(good.validate().is_ok());

    let mut bad = good.clone();
    bad.d_model = 0;
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.n_heads = 5; // does not divide 24
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.vocab = 100;
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.answer_classes = 7;
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.memory_slots = 4;
    bad.recurrence_steps = 0; // memory is read and written inside a step
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.halt_threshold = Some(0.0);
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.halt_threshold = Some(1.5);
    assert!(bad.validate().is_err());

    let mut bad = good.clone();
    bad.max_seq = 0;
    assert!(bad.validate().is_err());

    // a config the model cannot be built from is refused by the constructor too
    let mut bad = good.clone();
    bad.d_model = 3;
    bad.n_heads = 1;
    assert!(bad.validate().is_err());
    assert!(ReasoningNet::new(bad).is_err());
}

#[test]
fn config_pairs_round_trip() {
    for cfg in [
        ArchConfig::baseline(5),
        ArchConfig::small(5),
        ArchConfig::medium(5),
        ArchConfig::hybrid(5),
    ] {
        let pairs = cfg.to_pairs();
        let back = ArchConfig::from_pairs(&pairs).expect("from pairs");
        assert_eq!(back, cfg);
    }
    // a halt threshold survives the round trip
    let mut cfg = ArchConfig::hybrid(9);
    cfg.halt_threshold = Some(0.75);
    let back = ArchConfig::from_pairs(&cfg.to_pairs()).expect("from pairs");
    assert_eq!(back.halt_threshold, Some(0.75));
    // a missing key is an error, not a default
    let mut pairs = cfg.to_pairs();
    pairs.retain(|(k, _)| k != "d_model");
    assert!(ArchConfig::from_pairs(&pairs).is_err());
}

#[test]
fn the_estimator_matches_the_built_model() {
    for preset in Preset::all() {
        let cfg = ArchConfig::preset(preset, 4);
        let e = estimate(&cfg, 16).expect("estimate");
        let model = ReasoningNet::new(cfg.clone()).expect("model");
        assert_eq!(e.params, model.n_params().expect("params"), "{}", preset.name());
        assert!(e.macs_per_example > 0);
        assert!(e.activation_bytes_per_example > 0);
        assert_eq!(e.seq_len, 16);
    }
    // a hybrid costs more compute than the baseline of the same width
    let base = estimate(&ArchConfig::baseline(1), 16).expect("base");
    let hybrid = estimate(&ArchConfig::hybrid(1), 16).expect("hybrid");
    assert!(hybrid.macs_per_example > base.macs_per_example);
    assert!(hybrid.params > base.params);
    // a sequence length outside the model is refused
    assert!(estimate(&ArchConfig::small(1), 0).is_err());
    assert!(estimate(&ArchConfig::small(1), 1000).is_err());
    // the estimate grows with the sequence length
    let short = estimate(&ArchConfig::small(1), 4).expect("short");
    let long = estimate(&ArchConfig::small(1), 16).expect("long");
    assert!(long.macs_per_example > short.macs_per_example);
}

// ---------------------------------------------------------------------------------------
// the model
// ---------------------------------------------------------------------------------------

#[test]
fn the_baseline_has_the_documented_shape_and_is_deterministic() {
    let records = sum_records(2, 2, 9);
    let cfg = ArchConfig::baseline(13);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg.clone()).expect("model");
    let mut g = Graph::new();
    let out = model
        .forward_problem(&mut ForwardCtx::new(&mut g), &examples[0].problem)
        .expect("forward");
    assert_eq!(out.logits.shape().dims(), &[cfg.answer_slots, cfg.answer_classes]);
    assert_eq!(out.steps_used, 0, "the baseline has no refinement step");

    // the same config always builds the same model
    let other = ReasoningNet::new(cfg.clone()).expect("model");
    let a = logits_of(&model, &examples[0]).expect("logits");
    let b = logits_of(&other, &examples[0]).expect("logits");
    assert_eq!(a, b, "the same seed must give the same model");

    // a different seed gives a different model
    let different = ReasoningNet::new(ArchConfig::baseline(14)).expect("model");
    let c = logits_of(&different, &examples[0]).expect("logits");
    assert_ne!(a, c);
}

#[test]
fn the_model_uses_its_input() {
    let records = sum_records(2, 3, 9);
    let cfg = ArchConfig::hybrid(21);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg).expect("model");
    let a = logits_of(&model, &examples[0]).expect("logits");
    let b = logits_of(&model, &examples[1]).expect("logits");
    assert_ne!(a, b, "two different problems must not give the same logits");
}

#[test]
fn the_components_change_the_forward() {
    let records = sum_records(2, 1, 9);
    let base_cfg = ArchConfig::baseline(31);
    let examples = examples_from_records(&records, &base_cfg).expect("examples");
    let base = ReasoningNet::new(base_cfg.clone()).expect("model");
    let base_logits = logits_of(&base, &examples[0]).expect("logits");

    let mut with_attention = base_cfg.clone();
    with_attention.use_attention = true;
    let a = ReasoningNet::new(with_attention).expect("model");
    assert_ne!(logits_of(&a, &examples[0]).expect("logits"), base_logits);

    let mut with_recurrence = base_cfg.clone();
    with_recurrence.recurrence_steps = 2;
    let r = ReasoningNet::new(with_recurrence).expect("model");
    assert_ne!(logits_of(&r, &examples[0]).expect("logits"), base_logits);

    let mut with_memory = base_cfg.clone();
    with_memory.recurrence_steps = 2;
    with_memory.memory_slots = 4;
    let m = ReasoningNet::new(with_memory).expect("model");
    let m_logits = logits_of(&m, &examples[0]).expect("logits");
    assert_ne!(m_logits, base_logits);
    // the memory is trainable state, reported by the traversal
    let names: Vec<String> = named_parameters(&m)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(names.iter().any(|n| n == "memory.slots"));
    assert!(names.iter().any(|n| n.starts_with("memory.wk.")));

    let mut with_heads = base_cfg.clone();
    with_heads.per_domain_heads = true;
    let h = ReasoningNet::new(with_heads).expect("model");
    let names: Vec<String> = named_parameters(&h)
        .expect("parameters")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(names.iter().any(|n| n.starts_with("head.domain_0.")));
    assert!(names.iter().any(|n| n.starts_with("head.domain_1.")));
}

#[test]
fn the_attention_block_bounds_the_sequence_length() {
    let cfg = ArchConfig::small(3);
    let model = ReasoningNet::new(cfg.clone()).expect("model");
    // a problem longer than max_seq is refused by the encoder and by the model
    let long = "arith:".to_string() + &"1".repeat(cfg.max_seq + 1);
    let tokens = encode_problem(&long, cfg.max_seq * 4).expect("encode with a bigger bound");
    let problem = ffhq_diffusion_rs::reasoning_arch::EncodedProblem {
        tokens,
        domain: Domain::Arithmetic,
    };
    let mut g = Graph::new();
    let err = model
        .forward_problem(&mut ForwardCtx::new(&mut g), &problem)
        .err()
        .expect("a sequence longer than max_seq must be refused");
    assert!(matches!(err, Error::Shape(_)), "got {err:?}");
}

#[test]
fn only_the_domains_with_data_have_a_head() {
    assert_eq!(head_index(Domain::Arithmetic).expect("arith"), 0);
    assert_eq!(head_index(Domain::Algebra).expect("algebra"), 1);
    for d in [
        Domain::Logic,
        Domain::GraphAlgorithms,
        Domain::Geometry,
        Domain::Sequences,
        Domain::NumberTheory,
        Domain::ConstraintSatisfaction,
        Domain::Compositional,
    ] {
        assert!(head_index(d).is_err(), "{} has no F13 data and no head", d.name());
    }
    // the per-domain model refuses a problem in a domain without a head
    let cfg = ArchConfig::hybrid(4);
    let model = ReasoningNet::new(cfg).expect("model");
    let problem = ffhq_diffusion_rs::reasoning_arch::EncodedProblem {
        tokens: b"logic:p".iter().map(|&b| b as usize).collect(),
        domain: Domain::Logic,
    };
    let mut g = Graph::new();
    assert!(model.forward_problem(&mut ForwardCtx::new(&mut g), &problem).is_err());
}

#[test]
fn the_early_exit_stops_no_later_than_the_fixed_compute() {
    let records = sum_records(5, 1, 9);
    let mut cfg = ArchConfig::hybrid(17);
    let examples = examples_from_records(&records, &cfg).expect("examples");

    // fixed compute: every pass uses all the refinement steps
    let fixed = ReasoningNet::new(cfg.clone()).expect("model");
    let mut g = Graph::new();
    let out = fixed
        .forward_problem(&mut ForwardCtx::new(&mut g), &examples[0].problem)
        .expect("forward");
    assert_eq!(out.steps_used, cfg.recurrence_steps);

    // an unreachable threshold never exits early
    cfg.halt_threshold = Some(1.0);
    let never = ReasoningNet::new(cfg.clone()).expect("model");
    let mut g = Graph::new();
    let out = never
        .forward_problem(&mut ForwardCtx::new(&mut g), &examples[0].problem)
        .expect("forward");
    assert_eq!(out.steps_used, cfg.recurrence_steps);

    // a tiny threshold exits after the first step
    cfg.halt_threshold = Some(1e-6);
    let early = ReasoningNet::new(cfg).expect("model");
    let mut g = Graph::new();
    let out = early
        .forward_problem(&mut ForwardCtx::new(&mut g), &examples[0].problem)
        .expect("forward");
    assert_eq!(out.steps_used, 1);
}

// ---------------------------------------------------------------------------------------
// the loss and the task
// ---------------------------------------------------------------------------------------

#[test]
fn the_loss_is_bounded_and_zero_for_a_confident_correct_prediction() {
    let target = vec![0usize, 3, PAD_CLASS, PAD_CLASS, PAD_CLASS, PAD_CLASS];
    let slots = target.len();
    let classes = ANSWER_CLASSES;

    // a huge logit on the target class of every slot: the loss is ~0
    let mut good = vec![0f32; slots * classes];
    for (s, &t) in target.iter().enumerate() {
        good[s * classes + t] = 60.0;
    }
    let mut g = Graph::new();
    let logits = g.leaf(
        ffhq_diffusion_rs::tensor::Tensor::from_vec(
            ffhq_diffusion_rs::core::shape::Shape::new(vec![slots, classes]),
            good,
        )
        .expect("tensor"),
        true,
    );
    let loss = answer_loss(&mut g, &logits, &target).expect("loss");
    let v = loss.host_data().expect("value")[0];
    assert!(v >= 0.0 && v < 1e-3, "a correct confident prediction must have ~0 loss, got {v}");

    // all-zero logits: uniform probabilities, the loss is the uniform MSE
    let mut g = Graph::new();
    let logits = g.leaf(
        ffhq_diffusion_rs::tensor::Tensor::from_vec(
            ffhq_diffusion_rs::core::shape::Shape::new(vec![slots, classes]),
            vec![0f32; slots * classes],
        )
        .expect("tensor"),
        true,
    );
    let loss = answer_loss(&mut g, &logits, &target).expect("loss");
    let v = loss.host_data().expect("value")[0];
    let p = 1.0 / classes as f32;
    // mean over the S slots and C classes of (p - y)^2, with y one-hot
    let want = ((1.0 - p) * (1.0 - p) + (classes - 1) as f32 * p * p) / classes as f32;
    assert!((v - want).abs() < 1e-5, "uniform loss {v} vs {want}");
    assert!(v > 0.0 && v < 2.0);

    // the gradient reaches the logits and is not zero
    g.backward(&loss).expect("backward");
    let grad = g.grad(&logits).expect("grad").expect("a gradient");
    let gd = grad.host_data().expect("grad data");
    assert!(gd.iter().any(|v| v.abs() > 1e-6), "the loss must have a gradient");
}

#[test]
fn the_task_batches_are_deterministic_in_split_epoch_and_index() {
    let records = sum_records(6, 12, 9);
    let cfg = ArchConfig::baseline(23);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg).expect("model");
    let mut a = ReasoningTask::new(model, examples.clone(), examples[..4].to_vec(), 5, 99)
        .expect("task");
    let mut b = ReasoningTask::new(
        ReasoningNet::new(ArchConfig::baseline(23)).expect("model"),
        examples.clone(),
        examples[..4].to_vec(),
        5,
        99,
    )
    .expect("task");

    assert_eq!(a.batches_per_epoch(Split::Train), 3);
    assert_eq!(a.batches_per_epoch(Split::Validation), 1);
    assert_eq!(a.batches_per_epoch(Split::Test), 0);

    let first = a.batch(Split::Train, 0, 0).expect("batch");
    let again = b.batch(Split::Train, 0, 0).expect("batch");
    let first_ids: Vec<&str> = first.examples.iter().map(|e| e.answer.as_str()).collect();
    let again_ids: Vec<&str> = again.examples.iter().map(|e| e.answer.as_str()).collect();
    assert_eq!(first_ids, again_ids, "the same (split, epoch, index) must give the same batch");

    // the epoch changes the order (a shuffle derived from the seed), the content stays
    let epoch1 = a.batch(Split::Train, 1, 0).expect("batch");
    let epoch1_ids: Vec<&str> = epoch1.examples.iter().map(|e| e.answer.as_str()).collect();
    assert_eq!(epoch1_ids.len(), first_ids.len());
    assert_ne!(epoch1_ids, first_ids, "a new epoch must reshuffle the order");

    // an out-of-range batch is an error
    assert!(a.batch(Split::Train, 0, 3).is_err());
    // the test split belongs to `eval`, not to the trainer
    assert!(a.batch(Split::Test, 0, 0).is_err());
}

#[test]
fn the_task_reports_the_three_metrics() {
    let records = sum_records(7, 4, 9);
    let cfg = ArchConfig::baseline(29);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg).expect("model");
    let mut task = ReasoningTask::new(model, examples.clone(), examples.clone(), 4, 1)
        .expect("task");
    let batch = task.batch(Split::Train, 0, 0).expect("batch");
    let mut g = Graph::new();
    let output = task.forward(&mut g, &batch, Mode::Train).expect("forward");
    let loss = task.loss(&mut g, &batch, &output).expect("loss");
    let v = loss.host_data().expect("value")[0];
    assert!(v.is_finite() && v >= 0.0 && v <= 2.0, "loss {v}");
    let metrics = task.metrics(&batch, &output, v).expect("metrics");
    let names: Vec<&str> = metrics.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(names, vec!["exact_match", "well_formed", "slot_accuracy"]);
    for m in &metrics {
        assert!(m.value >= 0.0 && m.value <= 1.0, "{} = {}", m.name, m.value);
        assert_eq!(m.weight, 4.0);
    }
    // a fresh model is not exactly right on four problems
    assert!(metrics[0].value < 1.0);
    assert_eq!(task.loss_weight(&batch).expect("weight"), 4.0);
}

// ---------------------------------------------------------------------------------------
// evaluation
// ---------------------------------------------------------------------------------------

#[test]
fn evaluate_reports_domain_and_template_metrics() {
    let records = sum_records(8, 6, 9);
    let cfg = ArchConfig::hybrid(37);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg).expect("model");
    let r = evaluate(&model, &examples).expect("evaluate");
    assert_eq!(r.n, 6);
    assert!(r.exact_match >= 0.0 && r.exact_match <= 1.0);
    assert!(r.well_formed >= 0.0 && r.well_formed <= 1.0);
    assert!(r.slot_accuracy >= 0.0 && r.slot_accuracy <= 1.0);
    assert!((r.mean_steps - 2.0).abs() < 1e-9, "the hybrid uses 2 steps");
    assert_eq!(r.by_domain.len(), 1);
    assert_eq!(r.by_domain[0].name, "arithmetic");
    assert_eq!(r.by_domain[0].n, 6);
    assert_eq!(r.by_template.len(), 1);
    assert_eq!(r.by_template[0].name, "arith.sum");

    // an empty example set is an error, not an empty report
    assert!(evaluate(&model, &[]).is_err());
}

#[test]
fn the_measured_forward_time_is_positive() {
    let records = sum_records(8, 3, 9);
    let cfg = ArchConfig::baseline(41);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let model = ReasoningNet::new(cfg).expect("model");
    let ms = measure_forward_millis(&model, &examples, 2).expect("measure");
    assert!(ms.is_finite() && ms > 0.0, "measured {ms} ms per example");
    assert!(measure_forward_millis(&model, &examples, 0).is_err());
    assert!(measure_forward_millis(&model, &[], 1).is_err());
}

// ---------------------------------------------------------------------------------------
// training, checkpoint, ablation
// ---------------------------------------------------------------------------------------

#[test]
fn training_reduces_the_loss_and_raises_the_training_accuracy() {
    let records = sum_records(12, 12, 5);
    let cfg = ArchConfig::baseline(43);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let (train, test) = examples.split_at(9);

    let model = ReasoningNet::new(cfg.clone()).expect("model");
    let loss_before = mean_loss(&model, train).expect("loss");
    let acc_before = evaluate(&model, train).expect("evaluate").exact_match;

    let mut task = ReasoningTask::new(model, train.to_vec(), test.to_vec(), 9, 7).expect("task");
    let mut optim = ffhq_diffusion_rs::optim::AdamW::new(ffhq_diffusion_rs::optim::AdamWConfig {
        weight_decay: 0.0,
        missing_grad: ffhq_diffusion_rs::optim::MissingGradPolicy::Skip,
        ..ffhq_diffusion_rs::optim::AdamWConfig::new(0.02)
    })
    .expect("optimizer");
    let sched = ffhq_diffusion_rs::optim::ConstantLr::new(0.02).expect("schedule");
    let mut trainer =
        ffhq_diffusion_rs::train::Trainer::new(ffhq_diffusion_rs::train::TrainerConfig::new(60, 7))
            .expect("trainer");
    let report = trainer.run(&mut task, &mut optim, &sched).expect("run");
    assert_eq!(report.records.len(), 60);
    assert!(report.records.iter().all(|e| e.loss.map(|l| l.is_finite()).unwrap_or(false)));

    let trained = task.net();
    let loss_after = mean_loss(trained, train).expect("loss");
    let acc_after = evaluate(trained, train).expect("evaluate").exact_match;
    assert!(
        loss_after < loss_before,
        "training must reduce the training loss: {loss_before} -> {loss_after}"
    );
    assert!(
        acc_after >= acc_before,
        "training must not lower the training accuracy: {acc_before} -> {acc_after}"
    );
    assert!(
        acc_after > 0.0,
        "the model must learn something on nine problems: {acc_after}"
    );
}

#[test]
fn a_trained_model_checkpoints_and_restores_bit_for_bit() {
    let records = sum_records(13, 6, 5);
    let cfg = ArchConfig::hybrid(47);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let (train, test) = examples.split_at(4);

    let model = ReasoningNet::new(cfg.clone()).expect("model");
    let mut task = ReasoningTask::new(model, train.to_vec(), test.to_vec(), 4, 3).expect("task");
    let named = named_parameters(task.net()).expect("parameters");
    assert!(!named.is_empty());
    let mut optim = ffhq_diffusion_rs::optim::AdamW::new(ffhq_diffusion_rs::optim::AdamWConfig {
        weight_decay: 0.0,
        missing_grad: ffhq_diffusion_rs::optim::MissingGradPolicy::Skip,
        ..ffhq_diffusion_rs::optim::AdamWConfig::new(0.01)
    })
    .expect("optimizer");
    let sched = ffhq_diffusion_rs::optim::ConstantLr::new(0.01).expect("schedule");
    let mut trainer =
        ffhq_diffusion_rs::train::Trainer::new(ffhq_diffusion_rs::train::TrainerConfig::new(3, 1))
            .expect("trainer");
    trainer.run(&mut task, &mut optim, &sched).expect("run");

    let trained = task.net();
    let mut ck = Checkpoint::from_module(trained).expect("checkpoint");
    for (k, v) in trained.config_pairs() {
        ck.set_config(&k, &v);
    }
    let bytes = ck.to_bytes().expect("bytes");
    let back = Checkpoint::from_bytes(&bytes).expect("decode");
    let restored_cfg = ArchConfig::from_pairs(&back.config).expect("config");
    assert_eq!(restored_cfg, cfg);
    let fresh = ReasoningNet::new(restored_cfg).expect("model");
    let report = back.load_state_into(&fresh, &LoadOptions::strict()).expect("load");
    assert_eq!(report.loaded.len(), ck.state.len());

    for ex in &examples {
        let a = logits_of(trained, ex).expect("logits");
        let b = logits_of(&fresh, ex).expect("logits");
        assert_eq!(a, b, "the restored model must reproduce the forward bit for bit");
    }
}

#[test]
fn the_ablation_variants_cover_the_components() {
    let v = variants(5);
    let names: Vec<&str> = v.iter().map(|x| x.name.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "baseline",
            "attention",
            "recurrence",
            "memory",
            "per_domain_heads",
            "hybrid",
            "hybrid_early_exit"
        ]
    );
    // the baseline is the bare encoder + shared head
    assert!(!v[0].config.use_attention);
    assert_eq!(v[0].config.recurrence_steps, 0);
    assert_eq!(v[0].config.memory_slots, 0);
    assert!(!v[0].config.per_domain_heads);
    // every other variant differs from the baseline in exactly the named component
    assert!(v[1].config.use_attention);
    assert_eq!(v[2].config.recurrence_steps, 2);
    assert_eq!(v[3].config.memory_slots, 4);
    assert!(v[4].config.per_domain_heads);
    // the hybrid enables all four, and its early-exit twin only adds the threshold
    assert!(v[5].config.use_attention);
    assert_eq!(v[5].config.recurrence_steps, 2);
    assert_eq!(v[5].config.memory_slots, 4);
    assert!(v[5].config.per_domain_heads);
    assert_eq!(v[5].config.halt_threshold, None);
    assert!(v[6].config.halt_threshold.is_some());
    // every variant is a valid configuration
    for x in &v {
        x.config.validate().expect("valid config");
    }
}

#[test]
fn matched_epochs_scales_inversely_with_the_cost() {
    assert_eq!(matched_epochs(1000, 10, 100), 1);
    assert_eq!(matched_epochs(10000, 10, 100), 10);
    assert_eq!(matched_epochs(10000, 10, 200), 5);
    // a zero cost or an empty split never yields 0 epochs
    assert_eq!(matched_epochs(1000, 0, 100), 1);
    assert_eq!(matched_epochs(1000, 10, 0), 1);
    // the mean sequence length is at least 1
    let records = sum_records(1, 3, 9);
    let examples = examples_from_records(&records, &ArchConfig::small(1)).expect("examples");
    assert!(mean_seq_len(&examples) >= 1);
    assert_eq!(mean_seq_len(&[]), 1);
}

#[test]
fn the_ablation_report_is_deterministic_and_complete() {
    let records = sum_records(14, 6, 5);
    let cfg = ArchConfig::small(53);
    let examples = examples_from_records(&records, &cfg).expect("examples");
    let (train, test) = examples.split_at(4);
    let a = run_ablation(train, test, 3, 1, 4, false, 0.01).expect("ablation");
    let b = run_ablation(train, test, 3, 1, 4, false, 0.01).expect("ablation");
    assert_eq!(a.results.len(), 7);
    assert_eq!(a.results.len(), b.results.len());
    for (x, y) in a.results.iter().zip(b.results.iter()) {
        assert_eq!(x.name, y.name);
        assert_eq!(x.params, y.params);
        assert_eq!(x.epochs, y.epochs);
        assert_eq!(x.train_exact_match, y.train_exact_match, "{} is not deterministic", x.name);
        assert_eq!(x.eval.exact_match, y.eval.exact_match);
        assert_eq!(x.eval.slot_accuracy, y.eval.slot_accuracy);
        assert!(x.train_seconds >= 0.0 && x.train_seconds.is_finite());
    }
    // matched compute gives every variant the epochs that fit the baseline's budget
    let m = run_ablation(train, test, 3, 1, 4, true, 0.01).expect("ablation");
    assert!(m.matched_compute);
    assert_eq!(m.results[0].epochs, 1, "the baseline keeps its epochs");
    for r in &m.results {
        assert!(r.epochs >= 1, "{} got no epoch", r.name);
        if r.macs_per_example > m.results[0].macs_per_example {
            assert!(r.epochs <= m.results[0].epochs, "{} is over budget", r.name);
        }
    }
}

// ---------------------------------------------------------------------------------------
// source rules
// ---------------------------------------------------------------------------------------

fn code_only(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    let mut depth = 0usize;
    while i < chars.len() {
        let c = chars[i];
        let next = if i + 1 < chars.len() { Some(chars[i + 1]) } else { None };
        if depth > 0 {
            if c == '*' && next == Some('/') {
                depth -= 1;
                i += 2;
                continue;
            }
            if c == '/' && next == Some('*') {
                depth += 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if c == '/' && next == Some('/') {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            depth += 1;
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

#[test]
fn reasoning_arch_source_rules() {
    fn walk(dir: &str, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files: Vec<PathBuf> = Vec::new();
    walk("src/reasoning_arch", &mut files);
    files.sort();
    assert!(
        files.len() >= 6,
        "expected the reasoning_arch modules, found {files:?}"
    );
    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let raw = fs::read_to_string(p).expect("read");
        let text = code_only(&raw);
        // Layering: the layer may use the framework, the reasoning data and itself only.
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                [
                    "core", "tensor", "autograd", "nn", "optim", "train", "data", "reasoning",
                    "reasoning_arch",
                ]
                    .contains(&name.as_str()),
                "{path} refers to crate::{name}; reasoning_arch may only use the framework, \
                 the reasoning data and itself"
            );
            rest = after;
        }
        for forbidden in [
            "unsafe",
            "std::env",
            "static mut",
            "thread_local",
            "panic!(",
            ".unwrap(",
            ".expect(",
        ] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in [
            "CUdeviceptr",
            "CUcontext",
            "CUmodule",
            "CUfunction",
            "CUresult",
            "crate::gpu",
            "crate::backend",
        ] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }
    // the module is exported from the crate root
    let lib = fs::read_to_string("src/lib.rs").expect("read src/lib.rs");
    assert!(lib.contains("pub mod reasoning_arch;"));
}

#[test]
fn setting_the_eval_mode_is_harmless() {
    let cfg = ArchConfig::hybrid(59);
    let model = ReasoningNet::new(cfg).expect("model");
    set_mode(&model, Mode::Eval).expect("eval mode");
    set_mode(&model, Mode::Train).expect("train mode");
    let records = sum_records(2, 1, 9);
    let examples = examples_from_records(&records, &ArchConfig::hybrid(59)).expect("examples");
    let a = logits_of(&model, &examples[0]).expect("logits");
    assert!(a.iter().all(|v| v.is_finite()));
}
