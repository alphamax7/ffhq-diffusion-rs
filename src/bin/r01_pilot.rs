//! R01 minimal pilot — linear equation transformation (see `reasoning/R01_MINIMAL_PILOT.md`
//! in the research repository).
//!
//! ```text
//! cargo run --release --bin r01_pilot -- [out.json]
//! ```
//!
//! The binary is the whole first run:
//!
//! 1. generate the frozen splits (5,000 train / 500 validation / 500 test) and print
//!    their sizes, rejection counts and SHA-256 digests;
//! 2. verify every reference trace with the independent verifier (replay + substitution)
//!    and report the longest trace against the 24-action budget;
//! 3. evaluate the baselines on the frozen test set (reference solver, handwritten
//!    balancing policy, random legal policy);
//! 4. train the two small learned policies (order-sensitive MLP and permutation-aware set
//!    encoder) for three seeds each and evaluate them on the same frozen test set;
//! 5. print the metrics and write them as JSON (`r01_results.json` by default).
//!
//! CPU only, deterministic, no test tuning.

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r01::equation::{signature, State};
use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r01::generator::{generate_dataset, PRESENTATIONS};
use ffhq_diffusion_rs::r01::policy::{make_optimizer, EncoderKind, Policy};
use ffhq_diffusion_rs::r01::run::{
    eval_split, eval_test, handwritten_policy, reference_policy, teacher_pairs, tf_accuracy,
    train_policy, Eval, RandomLegal, TrainPair,
};
use ffhq_diffusion_rs::r01::solver::{reference_trace, verify_trace};

/// Learning rate of AdamW.
const LR: f32 = 0.003;
/// Single-example AdamW steps per (model, seed).
const TRAIN_STEPS: usize = 40_000;
/// Training seeds.
const SEEDS: [u64; 3] = [1, 2, 3];

fn check_traces(name: &str, equations: &[State]) -> Result<(usize, usize, usize, usize)> {
    let mut verified = 0usize;
    let mut failed = 0usize;
    let mut max_len = 0usize;
    let mut total = 0usize;
    for eq in equations {
        match reference_trace(eq) {
            Some(trace) => {
                if trace.len() > max_len {
                    max_len = trace.len();
                }
                total += trace.len();
                match verify_trace(eq, &trace) {
                    Ok(()) => verified += 1,
                    Err(e) => {
                        failed += 1;
                        if failed <= 3 {
                            println!("  VERIFY FAILURE in {name}: {e}");
                        }
                    }
                }
            }
            None => {
                failed += 1;
            }
        }
    }
    let mean = if verified == 0 { 0.0 } else { total as f64 / verified as f64 };
    println!(
        "  {name}: {verified} reference traces verified, {failed} failed, longest {max_len} actions \
         (budget 24), mean {mean:.2}"
    );
    Ok((verified, failed, max_len, total))
}

fn eval_line(label: &str, ev: &Eval) {
    println!(
        "  {label:<22} solved {}/{} equations ({:.1}%), presentations {}/{}, invalid actions {:.3}%, \
         premature stop {:.3}%, budget-out {}, mean steps {:.2}, permutation-consistent {:.3}",
        ev.solved_equations,
        ev.equations,
        ev.solved_pct(),
        ev.solved_presentations,
        ev.presentations,
        ev.invalid_action_rate() * 100.0,
        ev.premature_stop_rate() * 100.0,
        ev.budget_outs,
        ev.mean_steps(),
        ev.permutation_consistency()
    );
}

fn eval_json(ev: &Eval) -> String {
    format!(
        "{{\"equations\":{},\"presentations\":{},\"solved_equations\":{},\"solved_presentations\":{},\
\"invalid_presentations\":{},\"premature_stops\":{},\"budget_outs\":{},\"actions_emitted\":{},\
\"invalid_actions\":{},\"invalid_by_kind\":{{\"combine\":{},\"move\":{},\"scale\":{},\"stop\":{}}},\
\"mean_steps\":{:.4},\"solved_pct\":{:.2},\"invalid_action_rate\":{:.4},\
\"premature_stop_rate\":{:.4},\"permutation_consistency\":{:.4}}}",
        ev.equations,
        ev.presentations,
        ev.solved_equations,
        ev.solved_presentations,
        ev.invalid_presentations,
        ev.premature_stops,
        ev.budget_outs,
        ev.actions_emitted,
        ev.invalid_actions,
        ev.invalid_by_kind[1],
        ev.invalid_by_kind[2],
        ev.invalid_by_kind[3],
        ev.invalid_by_kind[4],
        ev.mean_steps(),
        ev.solved_pct(),
        ev.invalid_action_rate(),
        ev.premature_stop_rate(),
        ev.permutation_consistency()
    )
}

/// The 100-state teacher-set fit diagnostic (`--fit`).
///
/// A fixed subset of the first 100 teacher states of the train split, trained to
/// convergence with both encoders: can the model fit its teacher targets at all? This is
/// a diagnostic, not a benchmark.
fn fit_diagnostic(out_path: &str) -> Result<()> {
    ffhq_diffusion_rs::print_version();
    let ds = generate_dataset()?;
    let pairs = teacher_pairs(&ds.train.equations)?;
    let subset: Vec<TrainPair> = pairs.iter().take(100).cloned().collect();
    let mut sigs: Vec<Vec<(u8, u8, i64, i64)>> =
        subset.iter().map(|p| signature(&p.state)).collect();
    sigs.sort();
    sigs.dedup();
    let mut multi = 0usize;
    let mut targets_total = 0usize;
    for p in &subset {
        let n = p.acceptable.iter().filter(|m| **m > 0.0).count();
        targets_total += n;
        if n > 1 {
            multi += 1;
        }
    }
    println!(
        "fit diagnostic: {} teacher examples, {} unique states, {multi} with >1 acceptable target, mean target set {:.2}",
        subset.len(),
        sigs.len(),
        targets_total as f64 / subset.len() as f64
    );

    const FIT_STEPS: usize = 3000;
    const FIT_LR: f32 = 0.01;
    const FIT_SEED: u64 = 7;
    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"fit\": {{\"examples\": {}, \"unique_states\": {}, \"multi_target_states\": {}, \"mean_target_set\": {:.4}, \"steps\": {FIT_STEPS}, \"lr\": {FIT_LR}, \"seed\": {FIT_SEED}}},\n",
        subset.len(), sigs.len(), multi, targets_total as f64 / subset.len() as f64
    ));
    json.push_str("\"models\": [\n");
    let mut first = true;
    for kind in [EncoderKind::Ordered, EncoderKind::Set] {
        let policy = Policy::new(kind, FIT_SEED)?;
        let params = policy.params();
        let n_params = policy.n_params()?;
        let mut opt = make_optimizer(FIT_LR)?;
        let mut rng = SplitMix64::new(FIT_SEED ^ 0x9E37_79B9_7F4A_7C15);
        let mut curve: Vec<(usize, f32)> = Vec::new();
        let mut tail = 0f32;
        let mut tail_n = 0usize;
        for step in 1..=FIT_STEPS {
            let p = &subset[rng.below(subset.len())];
            let loss = policy.train_step(&mut opt, &params, &p.state, p.remaining, &p.acceptable)?;
            if step % 100 == 0 {
                curve.push((step, loss));
            }
            if step + 500 >= FIT_STEPS {
                tail += loss;
                tail_n += 1;
            }
        }
        let tf = tf_accuracy(&policy, &subset)?;
        println!(
            "  {:<11} params {n_params}: teacher-set accuracy {}/{} ({:.3}), last-500 mean loss {:.4}",
            kind.name(), tf.correct, tf.n, tf.accuracy(), tail / tail_n.max(1) as f32
        );
        let pts: Vec<String> = curve.iter().map(|(s, l)| format!("[{s},{l:.4}]")).collect();
        if !first {
            json.push_str(",\n");
        }
        first = false;
        json.push_str(&format!(
            "  {{\"model\": \"{}\", \"params\": {n_params}, \"steps\": {FIT_STEPS}, \"lr\": {FIT_LR}, \"seed\": {FIT_SEED}, \"correct\": {}, \"n\": {}, \"accuracy\": {:.4}, \"loss_curve\": [{}]}}",
            kind.name(), tf.correct, tf.n, tf.accuracy(), pts.join(",")
        ));
    }
    json.push_str("\n]\n}\n");
    std::fs::write(out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("fit results written to {out_path}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|a| a.as_str()) == Some("--fit") {
        let out = args.get(2).cloned().unwrap_or_else(|| "r01_fit.json".to_string());
        return fit_diagnostic(&out);
    }
    let out_path = args.get(1).cloned().unwrap_or_else(|| "r01_results.json".to_string());
    ffhq_diffusion_rs::print_version();

    // ---- 1. the frozen dataset ------------------------------------------------------
    println!("\n== dataset (seed 20270101) ==");
    let ds = generate_dataset()?;
    for (name, s) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        println!(
            "  {name:<5} n={} attempts={} rejected_net_zero={} rejected_aggregate={} rate={:.4} digest={}",
            s.equations.len(),
            s.attempts,
            s.rejected_net_zero,
            s.rejected_aggregate,
            s.rejection_rate(),
            s.digest
        );
    }
    println!("  test presentations per equation: {PRESENTATIONS}");
    for (name, s) in [("train", &ds.train), ("val", &ds.val), ("test", &ds.test)] {
        println!("  {name:<5} coeff raw  {:?}", s.coeff_raw);
        println!("  {name:<5} coeff kept {:?}", s.coeff_kept);
        println!(
            "  {name:<5} net-A raw {:?} kept {:?} | distinct aggregates raw {} kept {}",
            s.net_raw, s.net_kept, s.aggregates_raw, s.aggregates_kept
        );
    }

    // ---- 2. reference traces through the independent verifier ------------------------
    println!("\n== reference traces (independent verifier) ==");
    let tr = check_traces("train", &ds.train.equations)?;
    let va = check_traces("val", &ds.val.equations)?;
    let te = check_traces("test", &ds.test.equations)?;

    // ---- 3. baselines on the frozen test set -----------------------------------------
    println!("\n== baselines on the frozen test set (4 presentations per equation) ==");
    let ref_eval = eval_test(&ds, |s, r| reference_policy(s, r))?;
    eval_line("reference solver", &ref_eval);
    let hw_eval = eval_test(&ds, |s, r| handwritten_policy(s, r))?;
    eval_line("handwritten", &hw_eval);
    let mut rnd = RandomLegal::new(0x5241_4E44_0001);
    let rnd_eval = eval_test(&ds, |s, r| rnd.next(s, r))?;
    eval_line("random legal", &rnd_eval);

    // ---- 4. learned policies ---------------------------------------------------------
    println!("\n== learned policies ==");
    let train_pairs = teacher_pairs(&ds.train.equations)?;
    let val_pairs = teacher_pairs(&ds.val.equations)?;
    println!(
        "  teacher-forced pairs: train {} ({} equations), val {} ({} equations)",
        train_pairs.len(),
        ds.train.equations.len(),
        val_pairs.len(),
        ds.val.equations.len()
    );

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("\"generator_seed\": {}, \"presentations\": {},\n", 20_270_101u64, PRESENTATIONS));
    json.push_str(&format!(
        "\"dataset\": {{\"train\": {{\"n\": {}, \"attempts\": {}, \"rejected_net_zero\": {}, \"rejected_aggregate\": {}, \"digest\": \"{}\"}}, \
\"val\": {{\"n\": {}, \"attempts\": {}, \"rejected_net_zero\": {}, \"rejected_aggregate\": {}, \"digest\": \"{}\"}}, \
\"test\": {{\"n\": {}, \"attempts\": {}, \"rejected_net_zero\": {}, \"rejected_aggregate\": {}, \"digest\": \"{}\"}}}},\n",
        ds.train.equations.len(), ds.train.attempts, ds.train.rejected_net_zero, ds.train.rejected_aggregate, ds.train.digest,
        ds.val.equations.len(), ds.val.attempts, ds.val.rejected_net_zero, ds.val.rejected_aggregate, ds.val.digest,
        ds.test.equations.len(), ds.test.attempts, ds.test.rejected_net_zero, ds.test.rejected_aggregate, ds.test.digest
    ));
    json.push_str(&format!(
        "\"histograms\": {{\"train\": {{\"coeff_raw\": {:?}, \"coeff_kept\": {:?}, \"aggregates_raw\": {}, \"aggregates_kept\": {}}}, \
\"val\": {{\"coeff_raw\": {:?}, \"coeff_kept\": {:?}, \"aggregates_raw\": {}, \"aggregates_kept\": {}}}, \
\"test\": {{\"coeff_raw\": {:?}, \"coeff_kept\": {:?}, \"aggregates_raw\": {}, \"aggregates_kept\": {}}}}},\n",
        ds.train.coeff_raw, ds.train.coeff_kept, ds.train.aggregates_raw, ds.train.aggregates_kept,
        ds.val.coeff_raw, ds.val.coeff_kept, ds.val.aggregates_raw, ds.val.aggregates_kept,
        ds.test.coeff_raw, ds.test.coeff_kept, ds.test.aggregates_raw, ds.test.aggregates_kept
    ));
    json.push_str(&format!(
        "\"net_a_histograms\": {{\"train\": {{\"raw\": {:?}, \"kept\": {:?}}}, \"val\": {{\"raw\": {:?}, \"kept\": {:?}}}, \"test\": {{\"raw\": {:?}, \"kept\": {:?}}}}},\n",
        map_json(&ds.train.net_raw), map_json(&ds.train.net_kept),
        map_json(&ds.val.net_raw), map_json(&ds.val.net_kept),
        map_json(&ds.test.net_raw), map_json(&ds.test.net_kept)
    ));
    json.push_str(&format!(
        "\"reference\": {{\"train_verified\": {}, \"train_failed\": {}, \"train_max_len\": {}, \
\"val_verified\": {}, \"val_failed\": {}, \"val_max_len\": {}, \
\"test_verified\": {}, \"test_failed\": {}, \"test_max_len\": {}}},\n",
        tr.0, tr.1, tr.2, va.0, va.1, va.2, te.0, te.1, te.2
    ));
    json.push_str(&format!("\"baselines\": {{\"reference\": {}, \"handwritten\": {}, \"random_legal\": {}}},\n",
        eval_json(&ref_eval), eval_json(&hw_eval), eval_json(&rnd_eval)));

    json.push_str("\"learned\": [\n");
    let mut first = true;
    for kind in [EncoderKind::Ordered, EncoderKind::Set] {
        for seed in SEEDS {
            let (policy, loss) = train_policy(kind, seed, &train_pairs, TRAIN_STEPS, LR)?;
            let n_params = policy.n_params()?;
            // full-split evaluation: every teacher pair, every train / val equation
            let train_tf = tf_accuracy(&policy, &train_pairs)?;
            let val_tf = tf_accuracy(&policy, &val_pairs)?;
            let train_eval = eval_split(&ds.train.equations, |s, r| policy.greedy(s, r).ok());
            let val_eval = eval_split(&ds.val.equations, |s, r| policy.greedy(s, r).ok());
            let test_eval = eval_test(&ds, |s, r| policy.greedy(s, r).ok())?;

            println!(
                "  {:<11} seed {seed}: params {n_params}, last loss {loss:.4}, \
tf train {}/{} ({:.3}) val {}/{} ({:.3})",
                kind.name(),
                train_tf.correct, train_tf.n, train_tf.accuracy(),
                val_tf.correct, val_tf.n, val_tf.accuracy()
            );
            eval_line("  train rollout", &train_eval);
            eval_line("  val rollout", &val_eval);
            eval_line("  test", &test_eval);

            if !first {
                json.push_str(",\n");
            }
            first = false;
            json.push_str(&format!(
                "  {{\"model\": \"{}\", \"seed\": {seed}, \"params\": {n_params}, \"steps\": {TRAIN_STEPS}, \
\"lr\": {LR}, \"last_loss\": {loss:.4}, \
\"train_tf\": {{\"n\": {}, \"correct\": {}, \"accuracy\": {:.4}}}, \
\"val_tf\": {{\"n\": {}, \"correct\": {}, \"accuracy\": {:.4}}}, \
\"train_rollout\": {}, \"val_rollout\": {}, \"test\": {}}}",
                kind.name(),
                train_tf.n, train_tf.correct, train_tf.accuracy(),
                val_tf.n, val_tf.correct, val_tf.accuracy(),
                eval_json(&train_eval),
                eval_json(&val_eval),
                eval_json(&test_eval)
            ));
        }
    }
    json.push_str("\n]\n}\n");

    std::fs::write(&out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("\nresults written to {out_path}");
    Ok(())
}

/// A `BTreeMap<i64, u64>` as a JSON object with string keys.
fn map_json(m: &std::collections::BTreeMap<i64, u64>) -> String {
    let body: Vec<String> = m.iter().map(|(k, v)| format!("\"{k}\":{v}")).collect();
    format!("{{{}}}", body.join(","))
}
