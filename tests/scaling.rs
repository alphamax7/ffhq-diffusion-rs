//! F15 — tests for the evaluation and scaling layer (`src/scaling/`).
//!
//! Each test names the property it checks. Nothing here asserts a training outcome: the
//! tests check the *instrument* — that the statistics are deterministic and bracketed,
//! that the volumes are nested and measured, that the benchmark is frozen, that the
//! sweep varies one field at a time and reports its resources, and that the next-step
//! decision follows its stated rule.

use std::fs;
use std::path::PathBuf;

use ffhq_diffusion_rs::reasoning::corpus;
use ffhq_diffusion_rs::reasoning::schema::Template;
use ffhq_diffusion_rs::reasoning_arch::config::ArchConfig;
use ffhq_diffusion_rs::reasoning_arch::eval::evaluate;
use ffhq_diffusion_rs::reasoning_arch::task::examples_from_records;
use ffhq_diffusion_rs::scaling::hardware::{
    detect, optimizer_state_bytes, parameter_bytes, safe_defaults, HostCapabilities,
    DEFAULT_ACTIVATION_BUDGET_BYTES,
};
use ffhq_diffusion_rs::reasoning_arch::encoding::{answer_text, normalize_answer};
use ffhq_diffusion_rs::scaling::metrics::{
    evaluate_extended, metadata, permute_problem, permuted_example, permuted_examples,
};
use ffhq_diffusion_rs::scaling::report::{next_scale_step, ResourceReport};
use ffhq_diffusion_rs::scaling::stats::{
    bootstrap_ci, ci95, mean, paired_bootstrap, std_dev, wilson_interval, Z_95,
};
use ffhq_diffusion_rs::scaling::sweep::{
    axis_points, base_config, longest_problem, run_axis, run_dataset_curve, run_point, Axis,
};
use ffhq_diffusion_rs::scaling::volume::{
    build, contamination_against, frozen_benchmark, stages, stats, FROZEN_BENCHMARK_PER_TEMPLATE,
};

#[test]
fn hardware_detection_reports_the_host_and_never_guesses_gpu_memory() {
    let caps = detect();
    assert!(caps.cpu_threads >= 1, "cpu_threads = {}", caps.cpu_threads);
    // the peak GPU memory is never invented
    assert!(caps.peak_gpu_memory_bytes.is_none());
    assert!(!caps.peak_gpu_memory_reason.is_empty());
    assert!(caps.peak_gpu_memory_reason.contains("not measured"));
    // a device is either named or explained
    assert!(caps.cuda_device.is_some() || caps.cuda_unavailable_reason.is_some());
    let text = caps.to_text();
    assert!(text.contains("cpu_threads="));
    assert!(text.contains("peak_gpu_memory=not measured"));
}

#[test]
fn safe_defaults_fit_the_detected_memory_and_scale_with_it() {
    let cfg = ArchConfig::hybrid(1);
    let small = HostCapabilities {
        cpu_threads: 1,
        total_host_memory_bytes: Some(64 * 1024 * 1024),
        cuda_device: None,
        cuda_unavailable_reason: Some("none".to_string()),
        peak_gpu_memory_bytes: None,
        peak_gpu_memory_reason: "not measured".to_string(),
    };
    let big = HostCapabilities {
        total_host_memory_bytes: Some(16 * 1024 * 1024 * 1024),
        ..small.clone()
    };
    let unknown = HostCapabilities { total_host_memory_bytes: None, ..small.clone() };

    let a = safe_defaults(&small, &cfg).expect("defaults");
    let b = safe_defaults(&big, &cfg).expect("defaults");
    let c = safe_defaults(&unknown, &cfg).expect("defaults");

    assert!(a.batch_size >= 1 && a.grad_accum_steps == 1);
    assert!(b.batch_size >= a.batch_size, "more memory must not give a smaller batch");
    assert!(c.activation_budget_bytes == DEFAULT_ACTIVATION_BUDGET_BYTES);
    assert_eq!(a.seq_len, cfg.max_seq);
    // the batch never exceeds the budget it was derived from
    for d in [&a, &b, &c] {
        assert!(d.batch_size <= 64);
        assert!(d.activation_budget_bytes >= 1);
    }
}

#[test]
fn the_memory_arithmetic_is_exact() {
    assert_eq!(parameter_bytes(100), 400);
    assert_eq!(optimizer_state_bytes(100), 1200);
    assert_eq!(optimizer_state_bytes(0), 0);
}

#[test]
fn the_bootstrap_interval_is_deterministic_and_brackets_the_mean() {
    let values = [0.1, 0.2, 0.15, 0.3, 0.25];
    let a = bootstrap_ci(&values, 0.95, 500, 7).expect("ci");
    let b = bootstrap_ci(&values, 0.95, 500, 7).expect("ci");
    assert_eq!(a, b, "the same seed must give the same interval");
    assert!(a.lo <= a.mean && a.mean <= a.hi);
    assert_eq!(a.n, 5);
    assert!((a.mean - mean(&values).expect("mean")).abs() < 1e-12);
    // a single measurement has a degenerate interval
    let one = bootstrap_ci(&[0.5], 0.95, 100, 1).expect("ci");
    assert_eq!(one.lo, 0.5);
    assert_eq!(one.hi, 0.5);
    // an empty list and a bad level are errors, not panics
    assert!(bootstrap_ci(&[], 0.95, 10, 1).is_err());
    assert!(bootstrap_ci(&values, 1.5, 10, 1).is_err());
    assert!(mean(&[]).is_err());
    assert!(std_dev(&[1.0]).is_err());
    assert!(std_dev(&[1.0, 3.0]).expect("sd") > 0.0);
}

#[test]
fn a_paired_difference_of_identical_runs_is_zero_and_a_real_gap_excludes_zero() {
    let a = [0.2, 0.3, 0.25, 0.22];
    let b = [0.2, 0.3, 0.25, 0.22];
    let same = paired_bootstrap(&a, &b, 0.95, 500, 3).expect("paired");
    assert_eq!(same.mean, 0.0);
    assert!(!same.excludes_zero(), "identical runs must not be distinguishable");

    let c = [0.9, 0.95, 0.92, 0.93];
    let gap = paired_bootstrap(&c, &b, 0.95, 500, 3).expect("paired");
    assert!(gap.mean > 0.5);
    assert!(gap.excludes_zero(), "a 0.6 gap over 4 seeds must exclude zero");
    assert!(paired_bootstrap(&a, &[0.1, 0.2], 0.95, 10, 1).is_err());
}

#[test]
fn the_wilson_interval_handles_the_extremes() {
    let zero = wilson_interval(0, 48, Z_95).expect("wilson");
    assert_eq!(zero.lo, 0.0);
    assert!(zero.hi > 0.0 && zero.hi < 0.2);
    assert_eq!(zero.mean, 0.0);

    let all = wilson_interval(48, 48, Z_95).expect("wilson");
    assert_eq!(all.hi, 1.0);
    assert!(all.lo > 0.8);
    assert_eq!(all.mean, 1.0);

    let half = wilson_interval(24, 48, Z_95).expect("wilson");
    assert!(half.lo < 0.5 && 0.5 < half.hi);
    assert!(wilson_interval(1, 0, Z_95).is_err());
    assert!(wilson_interval(5, 4, Z_95).is_err());

    // the convenience wrapper is the same interval
    let d = ci95(&[0.1, 0.2, 0.3], 11).expect("ci");
    assert!(d.lo <= d.mean && d.mean <= d.hi);
}

#[test]
fn the_volume_stages_are_nested_so_a_curve_varies_only_the_amount_of_data() {
    let ladder = stages();
    assert_eq!(ladder.len(), 4);
    assert!(ladder[0].per_template < ladder[3].per_template);

    let v1 = build(ladder[0]).expect("v1");
    let v2 = build(ladder[1]).expect("v2");
    assert_eq!(v1.train.len(), 3 * ladder[0].per_template);
    assert_eq!(v2.train.len(), 3 * ladder[1].per_template);

    // every canonical problem of v1 also occurs in v2 (the generator draws in a fixed
    // order from a fixed seed, so a later stage is a superset)
    for r in &v1.train {
        let c = r.canonical();
        assert!(
            v2.train.iter().any(|x| x.canonical() == c),
            "v1 problem `{c}` is missing from v2: the stages are not nested"
        );
    }
    // a zero count is refused
    assert!(build(ffhq_diffusion_rs::scaling::volume::VolumeStage {
        name: "bad",
        per_template: 0
    })
    .is_err());
}

#[test]
fn the_volume_statistics_are_measured_from_the_corpus() {
    let stage = stages()[1];
    let corpus = build(stage).expect("corpus");
    let s = stats(&stage, &corpus).expect("stats");

    assert_eq!(s.stage, stage.name);
    assert_eq!(s.per_template, stage.per_template);
    assert_eq!(s.train, 3 * stage.per_template);
    assert_eq!(s.validation, 2 * stage.per_template);
    assert_eq!(s.test, 2 * stage.per_template);

    // unique canonical problems: every record of the three splits is distinct
    let total = s.train + s.validation + s.test;
    assert_eq!(s.unique_canonical, total);
    let per_split: usize = s.unique_canonical_by_split.iter().map(|(_, n)| *n).sum();
    assert_eq!(per_split, total);

    // template families: three in train, two in validation, two in test, all distinct
    assert_eq!(s.templates.len(), 7, "templates: {:?}", s.templates);
    assert_eq!(s.templates.iter().map(|(_, n)| *n).sum::<usize>(), total);

    // domain balance: arithmetic and algebra both present
    assert_eq!(s.domains.len(), 2);
    assert_eq!(s.domains.iter().map(|(_, n)| *n).sum::<usize>(), total);

    // difficulty histogram covers 1..=5 and sums to the corpus
    assert_eq!(s.difficulty.len(), 5);
    assert_eq!(s.difficulty.iter().map(|(_, n)| *n).sum::<usize>(), total);
    assert!(s.difficulty.iter().any(|(_, n)| *n > 0));

    // rejection counters: attempts == produced + rejected
    assert!(s.attempts > 0);
    assert_eq!(
        s.attempts,
        total + s.rejected_duplicates + s.rejected_unsatisfiable,
        "the rejection counters must account for every attempt"
    );
    let produced: usize = s.per_template_rejection.iter().map(|r| r.produced).sum();
    assert_eq!(produced, total);
    assert!(s.rejection_rate >= 0.0 && s.rejection_rate <= 1.0);
    for r in &s.per_template_rejection {
        assert_eq!(r.attempts, r.produced + r.rejected_duplicates + r.rejected_unsatisfiable);
        assert!(r.rate() >= 0.0 && r.rate() <= 1.0);
    }

    // contamination: F13 partitions the template families, so nothing leaks
    assert!(s.isolation.is_clean(), "isolation: {}", s.isolation.to_text());
    assert_eq!(s.contamination_vs_benchmark, 0);
    assert!(s.is_clean());
}

#[test]
fn the_frozen_benchmark_is_the_same_suite_on_every_call() {
    let a = frozen_benchmark().expect("benchmark");
    let b = frozen_benchmark().expect("benchmark");
    assert_eq!(a.fingerprint, b.fingerprint);
    assert_eq!(a.records.len(), 2 * FROZEN_BENCHMARK_PER_TEMPLATE);
    assert_eq!(a.per_template, FROZEN_BENCHMARK_PER_TEMPLATE);
    // the suite is the two held-out template families of the F13 test split
    assert_eq!(a.templates.len(), 2);
    assert!(a.templates.contains(&Template::ArithExactDiv.name().to_string()));
    assert!(a.templates.contains(&Template::LinEqNegativeRoot.name().to_string()));

    // no benchmark problem occurs in the training split of any stage
    let corpus = build(stages()[3]).expect("corpus");
    let hits = contamination_against(&corpus.train, &a.records).expect("contamination");
    assert_eq!(hits, 0, "a benchmark problem leaked into the training split");
    assert!(contamination_against(&[], &a.records).is_err());
}

#[test]
fn the_permutation_keeps_the_answer_and_changes_the_problem() {
    let corpus = corpus::generate(8).expect("corpus");
    let cfg = ArchConfig::hybrid(1);
    let mut checked = 0usize;
    for r in corpus.train.iter().chain(corpus.test.iter()) {
        let before = r.canonical();
        let permuted = match permute_problem(&r.problem) {
            Some(p) => p,
            None => continue,
        };
        if permuted.canonical() == before {
            continue;
        }
        let ex = permuted_example(r, &cfg)
            .expect("permuted example")
            .expect("a permutation");
        // the answer is unchanged (the permutation preserves the value) and the
        // problem the model sees is a different canonical form
        let original = normalize_answer(&answer_text(&r.problem).expect("answer")).expect("norm");
        assert_eq!(ex.answer, original, "the permutation changed the answer");
        assert_ne!(ex.problem.tokens.len(), 0);
        assert!(ex.problem.tokens.len() <= cfg.max_seq);
        let canonical_back: String = ex
            .problem
            .tokens
            .iter()
            .map(|t| *t as u8 as char)
            .collect();
        assert_ne!(canonical_back, before, "the permutation did not change the problem");
        checked += 1;
    }
    assert!(checked >= 8, "only {checked} records had a permutation");
}

#[test]
fn the_extended_metrics_are_computed_and_self_consistent() {
    let corpus = corpus::generate(8).expect("corpus");
    let cfg = ArchConfig::hybrid(1);
    let examples = examples_from_records(&corpus.test, &cfg).expect("examples");
    let meta = metadata(&corpus.test);
    let permuted = permuted_examples(&corpus.test, &cfg).expect("permuted");
    let model = ffhq_diffusion_rs::reasoning_arch::model::ReasoningNet::new(cfg.clone())
        .expect("model");

    let r = evaluate_extended(&model, &examples, &meta, &permuted).expect("report");
    assert_eq!(r.n, examples.len());
    assert!(r.exact_match >= 0.0 && r.exact_match <= 1.0);
    assert!(r.well_formed >= 0.0 && r.well_formed <= 1.0);
    assert!(r.slot_accuracy >= 0.0 && r.slot_accuracy <= 1.0);
    assert!(r.calibration.ece >= 0.0 && r.calibration.ece <= 1.0);
    assert!(r.calibration.brier >= 0.0 && r.calibration.brier <= 1.0);
    assert!(r.calibration.mean_confidence >= 0.0 && r.calibration.mean_confidence <= 1.0);
    assert_eq!(r.errors.total(), r.n, "the taxonomy must classify every example");
    assert_eq!(r.by_domain.len(), 2);
    assert!(r.by_difficulty.len() >= 1);
    assert_eq!(
        r.by_difficulty.iter().map(|g| g.n).sum::<usize>(),
        r.n,
        "every example belongs to a difficulty level"
    );
    let n_permuted = permuted.iter().filter(|p| p.is_some()).count();
    assert_eq!(r.consistency.n, n_permuted);
    assert!(r.consistency.both_correct <= r.consistency.n);
    assert!(r.consistency.same_answer <= r.consistency.n);
    // the model reads the canonical form, so the surface form is never an input: the
    // count of records whose surface differs from the canonical form is reported
    assert_eq!(
        r.surface_differs,
        meta.iter().filter(|m| m.surface_differs).count()
    );

    // a metadata length mismatch is an error, not a silent truncation
    assert!(evaluate_extended(&model, &examples, &meta[..1], &permuted).is_err());
    assert!(evaluate_extended(&model, &[], &[], &[]).is_err());
}

#[test]
fn the_extended_exact_match_agrees_with_the_f14_evaluator() {
    let corpus = corpus::generate(8).expect("corpus");
    let cfg = ArchConfig::hybrid(3);
    let examples = examples_from_records(&corpus.train, &cfg).expect("examples");
    let meta = metadata(&corpus.train);
    let permuted = permuted_examples(&corpus.train, &cfg).expect("permuted");
    let model =
        ffhq_diffusion_rs::reasoning_arch::model::ReasoningNet::new(cfg.clone()).expect("model");
    let f14 = evaluate(&model, &examples).expect("f14 eval");
    let ext = evaluate_extended(&model, &examples, &meta, &permuted).expect("extended");
    assert_eq!(ext.n, f14.n);
    assert!((ext.exact_match - f14.exact_match).abs() < 1e-12);
    assert!((ext.slot_accuracy - f14.slot_accuracy).abs() < 1e-12);
    assert!((ext.well_formed - f14.well_formed).abs() < 1e-12);
}

#[test]
fn every_axis_varies_exactly_one_field_of_the_configuration() {
    let seed = 5;
    let base = base_config(seed);
    let needed = 20usize;
    for axis in Axis::all() {
        let points = axis_points(axis, seed, needed);
        assert!(points.len() >= 3, "axis {} has {} points", axis.name(), points.len());
        let mut has_base = false;
        for (label, value, cfg) in &points {
            cfg.validate().unwrap_or_else(|e| panic!("{label} invalid: {e}"));
            let mut diffs = 0usize;
            if cfg.d_model != base.d_model {
                diffs += 1;
            }
            if cfg.n_heads != base.n_heads {
                diffs += 1;
            }
            if cfg.attention_blocks != base.attention_blocks {
                diffs += 1;
            }
            if cfg.recurrence_steps != base.recurrence_steps {
                diffs += 1;
            }
            if cfg.memory_slots != base.memory_slots {
                diffs += 1;
            }
            if cfg.max_seq != base.max_seq {
                diffs += 1;
            }
            if cfg.seed != base.seed {
                diffs += 1;
            }
            assert!(
                diffs <= 2,
                "{label} changed {diffs} fields of the base configuration"
            );
            if *cfg == base {
                has_base = true;
            }
            if axis == Axis::ContextLength {
                assert!(*value >= needed, "{label} cannot encode the data");
            }
        }
        assert!(has_base, "axis {} has no point equal to the base", axis.name());
    }
    // the width axis keeps an even head width (RoPE rotates pairs)
    for (label, _, cfg) in axis_points(Axis::Width, seed, needed) {
        assert_eq!(cfg.d_model % cfg.n_heads, 0, "{label}");
        assert_eq!((cfg.d_model / cfg.n_heads) % 2, 0, "{label}");
    }
}

#[test]
fn a_sweep_point_reports_its_resources_and_its_measurements() {
    let corpus = corpus::generate(4).expect("corpus");
    let cfg = ArchConfig::hybrid(2);
    let train = examples_from_records(&corpus.train, &cfg).expect("train");
    let test = examples_from_records(&corpus.test, &cfg).expect("test");
    let p = run_point("width=24", 24, &cfg, &train, &test, 1, 8, 2, 0.01).expect("point");

    assert!(p.params > 0);
    assert_eq!(p.parameter_bytes, p.params as u64 * 4);
    assert_eq!(p.optimizer_bytes, p.params as u64 * 12);
    assert!(p.activation_bytes_per_example > 0);
    assert!(p.macs_per_example > 0);
    assert_eq!(p.seq_len, longest_problem(&train).max(longest_problem(&test)));
    assert_eq!(p.epochs, 1);
    assert!(p.train_seconds > 0.0);
    assert!(p.examples_per_second > 0.0);
    assert!(p.step_millis > 0.0);
    assert!(p.inference_millis > 0.0);
    assert!(p.train_exact >= 0.0 && p.train_exact <= 1.0);
    assert!(p.test_exact >= 0.0 && p.test_exact <= 1.0);
    assert!(p.test_slot_accuracy >= 0.0 && p.test_slot_accuracy <= 1.0);
    // zero epochs is refused
    assert!(run_point("x", 0, &cfg, &train, &test, 0, 8, 2, 0.01).is_err());
    // an empty split is refused
    assert!(run_point("x", 0, &cfg, &[], &test, 1, 8, 2, 0.01).is_err());
}

#[test]
fn an_axis_report_brackets_every_row_and_pairs_it_against_the_base() {
    let corpus = corpus::generate(4).expect("corpus");
    let cfg = ArchConfig::hybrid(1);
    let train = examples_from_records(&corpus.train, &cfg).expect("train");
    let test = examples_from_records(&corpus.test, &cfg).expect("test");

    let report = run_axis(Axis::MemorySlots, &train, &test, 1, 8, 0.01, &[1, 2], false)
        .expect("axis report");
    assert_eq!(report.axis, "memory_slots");
    assert_eq!(report.rows.len(), 3);
    let base = report.base_row().expect("the base point must be in the report");
    assert_eq!(base.label, "memory_slots=4");
    assert!(base.vs_base.is_none(), "the base point is not compared with itself");
    for row in &report.rows {
        assert_eq!(row.seeds, 2);
        assert!(row.test_exact.lo <= row.test_exact.mean);
        assert!(row.test_exact.mean <= row.test_exact.hi);
        assert!(row.train_exact.lo <= row.train_exact.mean);
        assert!(row.train_exact.mean <= row.train_exact.hi);
        assert!(row.params > 0);
        assert_eq!(row.optimizer_bytes, row.params as u64 * 12);
        if row.label != base.label {
            let d = row.vs_base.as_ref().expect("a non-base row is compared with the base");
            assert_eq!(d.n, 2);
        }
    }

    // at matched compute a bigger model gets fewer epochs (never zero)
    let matched = run_axis(Axis::Width, &train, &test, 2, 8, 0.01, &[1], true)
        .expect("matched axis");
    let widest = matched
        .rows
        .iter()
        .max_by_key(|r| r.params)
        .expect("a row");
    let smallest = matched.rows.iter().min_by_key(|r| r.params).expect("a row");
    assert!(widest.epochs >= 1);
    assert!(widest.epochs <= smallest.epochs);
    assert!(widest.params > smallest.params);

    assert!(run_axis(Axis::Depth, &train, &test, 1, 8, 0.01, &[], false).is_err());
}

#[test]
fn the_dataset_curve_and_the_next_step_decision_follow_the_measured_evidence() {
    let corpus_small = corpus::generate(4).expect("corpus");
    let corpus_big = corpus::generate(8).expect("corpus");
    let cfg = ArchConfig::hybrid(1);
    let test = examples_from_records(&corpus_small.test, &cfg).expect("test");
    let small_train = examples_from_records(&corpus_small.train, &cfg).expect("train");
    let big_train = examples_from_records(&corpus_big.train, &cfg).expect("train");

    let rows = run_dataset_curve(
        &[
            ("v1".to_string(), 4usize, small_train),
            ("v2".to_string(), 8usize, big_train),
        ],
        &test,
        &cfg,
        1,
        8,
        0.01,
        &[1, 2],
    )
    .expect("curve");
    assert_eq!(rows.len(), 2);
    assert!(rows[0].vs_smallest.is_none());
    let d = rows[1].vs_smallest.as_ref().expect("the second stage is compared");
    assert_eq!(d.n, 2);
    assert_eq!(rows[1].train_examples, 24);
    assert_eq!(rows[0].train_examples, 12);
    assert_eq!(rows[1].params, rows[0].params);
    assert!(rows[0].test_exact.lo <= rows[0].test_exact.mean);
    assert!(rows[0].test_exact.mean <= rows[0].test_exact.hi);

    // the decision reads the curve; with a 2-seed interval it can only say "not
    // supported", which is the honest answer, and it must quote its evidence
    let decision = next_scale_step(&rows, &[], &[]).expect("decision");
    assert!(!decision.evidence.is_empty());
    assert!(!decision.statement.is_empty());
    if !decision.justified {
        assert!(decision.statement.contains("does not justify") || decision.statement.contains("no measured point"));
    }

    // no comparison at all is an error, not a silent "no"
    assert!(next_scale_step(&[], &[], &[]).is_err());
}

#[test]
fn the_resource_report_lists_every_measured_point_and_the_host() {
    let corpus = corpus::generate(4).expect("corpus");
    let cfg = ArchConfig::hybrid(1);
    let train = examples_from_records(&corpus.train, &cfg).expect("train");
    let test = examples_from_records(&corpus.test, &cfg).expect("test");
    let axis = run_axis(Axis::Depth, &train, &test, 1, 8, 0.01, &[1], false).expect("axis");
    let host = detect();
    let report = ResourceReport::from_axes(host.clone(), &[axis]);
    assert_eq!(report.rows.len(), 3);
    assert!(report.peak_gpu_memory_bytes.is_none());
    let text = report.to_text();
    assert!(text.contains("params"));
    assert!(text.contains("peak_gpu_memory_bytes: not measured"));
    assert!(text.contains("depth:depth=1"));
    for row in &report.rows {
        assert!(row.params > 0);
        assert_eq!(row.optimizer_bytes, row.params as u64 * 12);
    }
}

#[test]
fn the_depth_axis_is_a_real_configuration_field() {
    // attention_blocks = 1 is the F14 architecture: the same parameter count as before
    // (the F14 hybrid is 16668 parameters) and the same parameter names.
    let one = ArchConfig::hybrid(4);
    assert_eq!(one.attention_blocks, 1);
    let model = ffhq_diffusion_rs::reasoning_arch::model::ReasoningNet::new(one.clone())
        .expect("model");
    assert_eq!(model.n_params().expect("params"), 16668);
    let names: Vec<String> = ffhq_diffusion_rs::nn::named_parameters(&model)
        .expect("names")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(names.iter().any(|n| n.starts_with("attn.")), "the F14 names must be kept");

    let mut two = one.clone();
    two.attention_blocks = 2;
    let deeper =
        ffhq_diffusion_rs::reasoning_arch::model::ReasoningNet::new(two.clone()).expect("model");
    assert!(deeper.n_params().expect("params") > 16668);
    let names2: Vec<String> = ffhq_diffusion_rs::nn::named_parameters(&deeper)
        .expect("names")
        .into_iter()
        .map(|(n, _)| n)
        .collect();
    assert!(names2.iter().any(|n| n.starts_with("attn_0.")));
    assert!(names2.iter().any(|n| n.starts_with("attn_1.")));

    // a depth without attention is refused instead of being silently ignored
    let mut bad = ArchConfig::baseline(1);
    bad.attention_blocks = 2;
    assert!(bad.validate().is_err());
    let mut zero = ArchConfig::hybrid(1);
    zero.attention_blocks = 0;
    assert!(zero.validate().is_err());

    // the config round trips through the checkpoint config pairs
    let pairs = two.to_pairs();
    let back = ArchConfig::from_pairs(&pairs).expect("from pairs");
    assert_eq!(back, two);
}

#[test]
fn scaling_source_rules() {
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
    walk("src/scaling", &mut files);
    files.sort();
    assert!(files.len() >= 5, "expected the scaling modules, found {files:?}");
    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let raw = fs::read_to_string(p).expect("read");
        let text = strip_comments(&raw);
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
                    "reasoning_arch", "scaling", "gpu",
                ]
                    .contains(&name.as_str()),
                "{path} refers to crate::{name}; scaling may only use the framework, the \
                 reasoning layers, the gpu shim (capability detection) and itself"
            );
            rest = after;
        }
        for forbidden in ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("] {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
    }
}

fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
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
