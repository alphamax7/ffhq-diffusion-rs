//! F15 — the scaling experiment: measured numbers, printed as tables.
//!
//! Run it with one part name, or with no argument for everything:
//!
//! ```text
//! cargo run --release --example scaling_report            # everything
//! cargo run --release --example scaling_report -- datasets
//! cargo run --release --example scaling_report -- sweeps
//! cargo run --release --example scaling_report -- metrics
//! ```
//!
//! What it prints:
//!
//! 1. the detected host capabilities and the safe defaults derived from them;
//! 2. the staged dataset volumes and their statistics (unique canonical problems,
//!    template families, domain balance, difficulty distribution, generator rejection
//!    rates, contamination) — the frozen benchmark suite's fingerprint;
//! 3. the **dataset-scaling curve**: one fixed model, the four volumes, the frozen
//!    benchmark, several seeds, 95 % bootstrap intervals and a paired comparison;
//! 4. the **model-scaling sweeps**: width, depth, latent iterations, context length and
//!    memory slots, at matched steps and at matched compute, with parameter count,
//!    activation memory, optimizer memory, examples/second, step time and inference
//!    latency;
//! 5. the **extended reasoning metrics** of the base configuration at the largest volume:
//!    exact match, slot accuracy, calibration, permutation consistency, per-domain and
//!    per-difficulty accuracy, and the error taxonomy;
//! 6. the **resource report** and the **evidence-based next-scale-step decision**.
//!
//! Every number is a measurement on the machine that ran it. The run is deterministic:
//! the seeds, the data and the initial weights are fixed, so two runs on the same
//! machine print the same accuracies (only the timings move).

use ffhq_diffusion_rs::reasoning::corpus;
use ffhq_diffusion_rs::reasoning_arch::task::examples_from_records;
use ffhq_diffusion_rs::scaling::hardware::{detect, safe_defaults};
use ffhq_diffusion_rs::scaling::metrics::{metadata, permuted_examples};
use ffhq_diffusion_rs::scaling::report::{next_scale_step, ResourceReport};
use ffhq_diffusion_rs::scaling::sweep::{
    base_config, run_axis, run_dataset_curve, train_and_evaluate_extended, Axis, AxisReport,
    VolumeRow,
};
use ffhq_diffusion_rs::scaling::volume::{build, frozen_benchmark, stats, stages};

/// The seeds every measured row is over.
const SEEDS: [u64; 3] = [1, 2, 3];
/// The training budget, in epochs, of every matched-steps point.
const EPOCHS: usize = 30;
/// The batch size of every run.
const BATCH: usize = 16;
/// The constant learning rate of every run.
const LR: f32 = 0.01;

fn print_dataset_table() -> (Vec<ffhq_diffusion_rs::reasoning::schema::ReasoningRecord>,
                             Vec<(String, usize, Vec<ffhq_diffusion_rs::reasoning_arch::encoding::EncodedExample>)>) {
    let cfg = base_config(SEEDS[0]);
    let bench = frozen_benchmark().expect("frozen benchmark");
    println!("## Frozen benchmark");
    println!(
        "suite={} per_template={} records={} templates={:?}",
        bench.name,
        bench.per_template,
        bench.records.len(),
        bench.templates
    );
    println!("fingerprint={}", bench.fingerprint);
    println!();

    println!("## Dataset volumes");
    println!("stage\tper_tmpl\ttrain\tvalid\ttest\tunique_canon\ttemplates\tdomains\tattempts\trejected_dup\trejected_unsat\trejection_rate\tisolation_clean\tcontamination_vs_benchmark");
    let mut stage_sets = Vec::new();
    for stage in stages() {
        let corpus = build(stage).expect("volume");
        let s = stats(&stage, &corpus).expect("stats");
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.4}\t{}\t{}",
            s.stage,
            s.per_template,
            s.train,
            s.validation,
            s.test,
            s.unique_canonical,
            s.templates.len(),
            s.domains.len(),
            s.attempts,
            s.rejected_duplicates,
            s.rejected_unsatisfiable,
            s.rejection_rate,
            s.isolation.is_clean(),
            s.contamination_vs_benchmark
        );
        println!("  templates: {:?}", s.templates);
        println!("  domains:   {:?}", s.domains);
        println!("  difficulty:{:?}", s.difficulty);
        for r in &s.per_template_rejection {
            println!(
                "  rejection {} {}: attempts={} dup={} unsat={} produced={} rate={:.4}",
                r.split,
                r.template,
                r.attempts,
                r.rejected_duplicates,
                r.rejected_unsatisfiable,
                r.produced,
                r.rate()
            );
        }
        let train = examples_from_records(&corpus.train, &cfg).expect("train examples");
        stage_sets.push((s.stage.clone(), s.per_template, train));
    }
    println!();
    (bench.records, stage_sets)
}

fn print_dataset_curve(
    bench: &[ffhq_diffusion_rs::reasoning::schema::ReasoningRecord],
    stage_sets: &[(String, usize, Vec<ffhq_diffusion_rs::reasoning_arch::encoding::EncodedExample>)],
) -> Vec<VolumeRow> {
    let cfg = base_config(SEEDS[0]);
    let test = examples_from_records(bench, &cfg).expect("benchmark examples");
    println!("## Dataset-scaling curve (one fixed model, {} epochs, {} seeds)", EPOCHS, SEEDS.len());
    println!("stage\ttrain_examples\tparams\tmacs/ex\ttrain_exact\ttest_exact\tvs_smallest\tdistinguishable");
    let rows = run_dataset_curve(stage_sets, &test, &cfg, EPOCHS, BATCH, LR, &SEEDS)
        .expect("dataset curve");
    for r in &rows {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            r.stage,
            r.train_examples,
            r.params,
            r.macs_per_example,
            r.train_exact.to_text(),
            r.test_exact.to_text(),
            r.vs_smallest.as_ref().map(|d| d.to_text()).unwrap_or_else(|| "-".to_string()),
            r.distinguishable_from_smallest
        );
    }
    println!();
    rows
}

fn print_axis(report: &AxisReport, title: &str) {
    println!("### {title}");
    println!("point\tparams\tparam_B\toptimizer_B\tactivation_B\tmacs/ex\tepochs\ttrain_s\tex/s\tstep_ms\tinfer_ms\ttrain_exact\ttest_exact\tvs_base\tdistinguishable");
    for r in &report.rows {
        println!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.1}\t{:.4}\t{:.4}\t{}\t{}\t{}\t{}",
            r.label,
            r.params,
            r.parameter_bytes,
            r.optimizer_bytes,
            r.activation_bytes_per_example,
            r.macs_per_example,
            r.epochs,
            r.train_seconds,
            r.examples_per_second,
            r.step_millis,
            r.inference_millis,
            r.train_exact.to_text(),
            r.test_exact.to_text(),
            r.vs_base.as_ref().map(|d| d.to_text()).unwrap_or_else(|| "-".to_string()),
            r.distinguishable_from_base
        );
    }
    println!();
}

fn print_sweeps(
    bench: &[ffhq_diffusion_rs::reasoning::schema::ReasoningRecord],
    train: &[ffhq_diffusion_rs::reasoning_arch::encoding::EncodedExample],
) -> (Vec<AxisReport>, Vec<AxisReport>) {
    let cfg = base_config(SEEDS[0]);
    let test = examples_from_records(bench, &cfg).expect("benchmark examples");
    let mut matched_steps = Vec::new();
    let mut matched_compute = Vec::new();
    for axis in Axis::all() {
        println!("## Model-scaling sweep: axis `{}`", axis.name());
        let a = run_axis(axis, train, &test, EPOCHS, BATCH, LR, &SEEDS, false)
            .expect("matched-steps sweep");
        print_axis(&a, &format!("matched steps ({} epochs each)", EPOCHS));
        matched_steps.push(a);
        let b = run_axis(axis, train, &test, EPOCHS, BATCH, LR, &SEEDS, true)
            .expect("matched-compute sweep");
        print_axis(&b, "matched compute (epochs set by the base point's total MACs)");
        matched_compute.push(b);
    }
    (matched_steps, matched_compute)
}

fn print_extended_metrics(
    bench: &[ffhq_diffusion_rs::reasoning::schema::ReasoningRecord],
    train: &[ffhq_diffusion_rs::reasoning_arch::encoding::EncodedExample],
) {
    let cfg = base_config(SEEDS[0]);
    let test = examples_from_records(bench, &cfg).expect("benchmark examples");
    let meta = metadata(bench);
    let permuted = permuted_examples(bench, &cfg).expect("permuted benchmark");
    let (point, ext) = train_and_evaluate_extended(
        &cfg, train, &test, &meta, &permuted, EPOCHS, BATCH, SEEDS[0], LR,
    )
    .expect("extended metrics");

    println!("## Extended reasoning metrics (base config, largest volume, seed {})", SEEDS[0]);
    println!("config: {}", point.config.to_pairs().iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(" "));
    println!("params={} macs/ex={} activation_B={} optimizer_B={}", point.params, point.macs_per_example, point.activation_bytes_per_example, point.optimizer_bytes);
    println!("train_exact={:.3} test_exact={:.3} test_slot_accuracy={:.3} well_formed={:.3}", point.train_exact, ext.exact_match, ext.slot_accuracy, ext.well_formed);
    println!(
        "calibration: ece={:.4} brier={:.4} mean_confidence={:.4} accuracy={:.4} bins={}",
        ext.calibration.ece, ext.calibration.brier, ext.calibration.mean_confidence,
        ext.calibration.accuracy, ffhq_diffusion_rs::scaling::metrics::CALIBRATION_BINS
    );
    println!(
        "permutation consistency: n={} both_correct={} original_correct={} permuted_correct={} same_answer={} agreement_rate={:.3} both_correct_rate={:.3}",
        ext.consistency.n, ext.consistency.both_correct, ext.consistency.original_correct,
        ext.consistency.permuted_correct, ext.consistency.same_answer,
        ext.consistency.agreement_rate(), ext.consistency.both_correct_rate()
    );
    println!("paraphrase: {} of {} records have a surface form that differs from the canonical input (the model never reads the surface form)", ext.surface_differs, ext.n);
    println!("per-domain:");
    for g in &ext.by_domain {
        println!("  {} n={} exact={:.3} slot={:.3} mean_conf={:.3}", g.name, g.n, g.exact_match, g.slot_accuracy, g.mean_confidence);
    }
    println!("per-template:");
    for g in &ext.by_template {
        println!("  {} n={} exact={:.3} slot={:.3} mean_conf={:.3}", g.name, g.n, g.exact_match, g.slot_accuracy, g.mean_confidence);
    }
    println!("per-difficulty (difficulty extrapolation):");
    for g in &ext.by_difficulty {
        println!("  difficulty={} n={} exact={:.3} slot={:.3} mean_conf={:.3}", g.name, g.n, g.exact_match, g.slot_accuracy, g.mean_confidence);
    }
    println!("error taxonomy:");
    for (name, n) in ext.errors.rows() {
        println!("  {name}: {n}");
    }
    println!();
}

fn main() {
    let part = std::env::args().nth(1).unwrap_or_else(|| "all".to_string());
    let run_all = part == "all";
    let cfg = base_config(SEEDS[0]);

    println!("== F15 evaluation and scaling report ==");
    println!("part: {part}");
    println!("seeds: {:?}, epochs: {}, batch: {}, lr: {}", SEEDS, EPOCHS, BATCH, LR);
    println!();

    println!("## Host capabilities");
    let caps = detect();
    println!("{}", caps.to_text());
    let defaults = safe_defaults(&caps, &cfg).expect("safe defaults");
    println!(
        "safe defaults for the base config: batch_size={} seq_len={} grad_accum_steps={} activation_budget_bytes={}",
        defaults.batch_size, defaults.seq_len, defaults.grad_accum_steps, defaults.activation_budget_bytes
    );
    println!();

    let (bench, stage_sets) = print_dataset_table();
    let largest_train = stage_sets.last().map(|(_, _, t)| t.clone()).unwrap_or_default();

    let curve = if run_all || part == "datasets" {
        print_dataset_curve(&bench, &stage_sets)
    } else {
        Vec::new()
    };

    let (matched_steps, matched_compute) = if run_all || part == "sweeps" {
        print_sweeps(&bench, &largest_train)
    } else {
        (Vec::new(), Vec::new())
    };

    if run_all || part == "metrics" {
        print_extended_metrics(&bench, &largest_train);
    }

    if !matched_steps.is_empty() {
        println!("## Resource report");
        let report = ResourceReport::from_axes(caps.clone(), &matched_steps);
        print!("{}", report.to_text());
        println!();

        println!("## Next scale step");
        match next_scale_step(&curve, &matched_steps, &matched_compute) {
            Ok(d) => {
                println!("justified: {}", d.justified);
                println!("axis: {}", d.axis.clone().unwrap_or_else(|| "-".to_string()));
                println!("point: {}", d.point.clone().unwrap_or_else(|| "-".to_string()));
                println!("statement: {}", d.statement);
                println!("evidence:");
                for e in &d.evidence {
                    println!("  {e}");
                }
            }
            Err(e) => println!("next_scale_step: {e}"),
        }
    }

    // the corpus is also built directly once, so the run fails loudly if the F13
    // generators change under it
    let _ = corpus::generate(4).expect("F13 corpus");
}
