//! R2-01 — the smoke evaluation: manifest, audit, baselines, learned policy, JSON.
//!
//! ```text
//! cargo run --release --bin r2_01 -- [out.json]
//! ```
//!
//! CPU only, deterministic given the seeds. Everything the learned policy does is scored
//! by the independent checker; the hidden answer and trace are never model inputs.

use std::time::Instant;

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r2::expr_gen::{
    depth_histogram, distinct_shapes, generate_manifest, leakage_audit, operator_histogram,
    split_counts, split_digest, BUDGET, GENERATOR_VERSION, SEED, SIZES, SPLITS,
};
use ffhq_diffusion_rs::r2::expr_learn::{
    best_action, evaluate, heuristic_policy, reference_policy, teacher_forced_accuracy, train,
    Metrics, RandomLegal, D,
};

/// Epochs of each learned run.
const EPOCHS: usize = 6;
/// Learning rate.
const LR: f64 = 0.05;
/// The exploratory seeds.
const SEEDS: [u64; 3] = [1, 2, 3];

fn peak_memory_kib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let n: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(n);
        }
    }
    None
}

fn row(split: &str, policy: &str, m: &Metrics) -> String {
    format!(
        "{{\"split\": \"{split}\", \"policy\": \"{policy}\", \"examples\": {}, \"solved\": {}, \"solved_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}, \"rejected\": {}, \"mean_steps\": {:.3}}}",
        m.examples, m.solved, m.solved_pct(), m.actions, m.invalid, m.budget_out, m.rejected, m.mean_steps()
    )
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_01_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest()?;
    let gen_seconds = t0.elapsed().as_secs_f64();
    println!("\n== manifest (generated in {:.2} s) ==", gen_seconds);
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let ex: Vec<_> = m.examples.iter().filter(|e| e.split == name).cloned().collect();
        let d = split_digest(&ex);
        println!("  expr/{name:<22} n={n:<6} shapes={:<5} digest {d}", distinct_shapes(&m, &name));
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"distinct_shapes\": {}, \"digest\": \"{d}\"}}",
            distinct_shapes(&m, &name)
        ));
    }
    let l = leakage_audit(&m);
    println!(
        "\n== leakage audit ==\n  duplicate_ids={} canonical_cross_split={} canonical_duplicates={} structural_holdout_overlap={} compositional_overlap={} depth_overlap={} visible_answer_leaks={} visible_trace_leaks={}",
        l.duplicate_ids, l.canonical_cross_split, l.canonical_duplicates,
        l.structural_holdout_overlap, l.compositional_overlap, l.depth_overlap,
        l.visible_answer_leaks, l.visible_trace_leaks
    );
    println!("\n== split histograms ==");
    let mut hist_json: Vec<String> = Vec::new();
    for s in SPLITS {
        let d = depth_histogram(&m, s);
        let o = operator_histogram(&m, s);
        let ds: Vec<String> = d.iter().map(|(k, v)| format!("[{k},{v}]")).collect();
        let os: Vec<String> = o.iter().map(|(k, v)| format!("[\"{k}\",{v}]")).collect();
        println!("  {s:<22} depth {:?}", d);
        println!("  {:<22} ops   {:?}", "", o);
        hist_json.push(format!(
            "{{\"split\": \"{s}\", \"depth\": [{}], \"operators\": [{}]}}",
            ds.join(", "),
            os.join(", ")
        ));
    }

    // ---- baselines -------------------------------------------------------------------
    println!("\n== baselines (budget {BUDGET}) ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS {
        let ex: Vec<_> = m.examples.iter().filter(|e| e.split == s).cloned().collect();
        let r = evaluate(&ex, reference_policy, BUDGET);
        let h = evaluate(&ex, heuristic_policy, BUDGET);
        let mut rnd = RandomLegal::new(0x5231_0000 ^ (s.len() as u64));
        let q = evaluate(&ex, |st| rnd.next(st), BUDGET);
        println!(
            "  expr/{s:<22} reference {}/{}  heuristic {}/{}  random-legal {}/{}",
            r.solved, r.examples, h.solved, h.examples, q.solved, q.examples
        );
        base_rows.push(row(s, "reference", &r));
        base_rows.push(row(s, "heuristic", &h));
        base_rows.push(row(s, "random_legal", &q));
    }

    // ---- learned policy ---------------------------------------------------------------
    println!("\n== learned tree-encoder policy (spec 4) ==");
    let train_ex: Vec<_> = m.examples.iter().filter(|e| e.split == "train").cloned().collect();
    let val_ex: Vec<_> = m.examples.iter().filter(|e| e.split == "val").cloned().collect();
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train(&train_ex, EPOCHS, LR, seed, D)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut rows: Vec<String> = Vec::new();
        for s in SPLITS {
            let ex: Vec<_> = m.examples.iter().filter(|e| e.split == s).cloned().collect();
            let lm = evaluate(&ex, |st| best_action(&model, st), BUDGET);
            println!(
                "  seed {seed} expr/{s:<22} learned {}/{} ({:.1}%) invalid {} rejected {}",
                lm.solved, lm.examples, lm.solved_pct(), lm.invalid, lm.rejected
            );
            rows.push(row(s, "learned", &lm));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        let (hit, total) = teacher_forced_accuracy(&model, &val_ex);
        println!(
            "  seed {seed}: {} parameters ({} bytes), {} states, loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s, teacher-forced val accuracy {}/{} ({:.1}%)",
            stats.parameters, model.bytes(), stats.states, stats.initial_loss, stats.final_loss,
            train_seconds, eval_seconds, hit, total, 100.0 * hit as f64 / total.max(1) as f64
        );
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {}, \"lr\": {}, \"states\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"teacher_forced_hit\": {hit}, \"teacher_forced_total\": {total}, \"rows\": [{}]}}",
            stats.parameters, model.bytes(), stats.epochs, LR, stats.states, stats.initial_loss,
            stats.final_loss, train_seconds, eval_seconds, rows.join(", ")
        ));
    }
    let peak = peak_memory_kib();

    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"generator_version\": {GENERATOR_VERSION}, \"seed\": {SEED}, \"schema_version\": {}, \"budget\": {BUDGET}, \"sizes\": {:?},\n",
        ffhq_diffusion_rs::r2::expr::SCHEMA_VERSION,
        SIZES
    ));
    json.push_str(&format!("\"generate_seconds\": {gen_seconds:.3},\n"));
    json.push_str(&format!("\"splits\": [{}],\n", split_json.join(", ")));
    json.push_str(&format!("\"histograms\": [{}],\n", hist_json.join(", ")));
    json.push_str(&format!(
        "\"leakage\": {{\"duplicate_ids\": {}, \"canonical_cross_split\": {}, \"canonical_duplicates\": {}, \"structural_holdout_overlap\": {}, \"compositional_overlap\": {}, \"depth_overlap\": {}, \"visible_answer_leaks\": {}, \"visible_trace_leaks\": {}}},\n",
        l.duplicate_ids, l.canonical_cross_split, l.canonical_duplicates,
        l.structural_holdout_overlap, l.compositional_overlap, l.depth_overlap,
        l.visible_answer_leaks, l.visible_trace_leaks
    ));
    json.push_str(&format!("\"baselines\": [{}],\n", base_rows.join(", ")));
    json.push_str(&format!(
        "\"learned\": {{\"model\": \"tree_encoder_candidate_scorer\", \"width\": {D}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"seeds\": {:?}, \"runs\": [{}]}},\n",
        SEEDS,
        run_json.join(", ")
    ));
    json.push_str(&format!(
        "\"peak_memory_kib\": {},\n",
        peak.map(|p| p.to_string()).unwrap_or_else(|| "null".to_string())
    ));
    json.push_str(&format!("\"total_seconds\": {:.3}\n", t0.elapsed().as_secs_f64()));
    json.push_str("}\n");
    std::fs::write(&out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("\nresults written to {out_path}");
    Ok(())
}
