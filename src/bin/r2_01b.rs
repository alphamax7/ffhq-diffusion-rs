//! R2-01B — the smoke evaluation of the non-saturated task: manifest, audit, baselines,
//! set-valued training, JSON.
//!
//! ```text
//! cargo run --release --bin r2_01b -- [out.json]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r2::expr_gen::{depth_histogram, operator_histogram};
use ffhq_diffusion_rs::r2::expr_gen_b::{
    generate_manifest_b, leakage_audit_b, mean_budget, split_counts_b, split_digest_b,
    GENERATOR_VERSION_B, SEED_B, SLACK,
};
use ffhq_diffusion_rs::r2::expr_learn::D;
use ffhq_diffusion_rs::r2::expr_learn_b::{
    best_action_b, eval_setvalued, evaluate_b, heuristic_policy_b, reference_policy_b, train_b,
    MetricsB, RandomLegalB,
};

const EPOCHS: usize = 6;
const LR: f64 = 0.05;
const SEEDS: [u64; 3] = [1, 2, 3];
const SPLITS: [&str; 6] = [
    "train",
    "val",
    "structural_holdout",
    "compositional_holdout",
    "depth_holdout",
    "adversarial",
];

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

fn row(split: &str, policy: &str, m: &MetricsB) -> String {
    format!(
        "{{\"split\": \"{split}\", \"policy\": \"{policy}\", \"examples\": {}, \"solved\": {}, \"solved_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}, \"rejected\": {}, \"nonprogress\": {}, \"decisions\": {}, \"target_hits\": {}, \"target_accuracy\": {:.4}, \"nonprogress_fraction\": {:.4}, \"mean_steps\": {:.3}, \"valid_rate\": {:.4}}}",
        m.examples, m.solved, m.solved_pct(), m.actions, m.invalid, m.budget_out, m.rejected,
        m.nonprogress, m.decisions, m.target_hits, m.target_accuracy(), m.nonprogress_fraction(),
        m.mean_steps(), m.valid_rate()
    )
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_01b_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest_b()?;
    println!("\n== manifest (generator version {GENERATOR_VERSION_B}, slack {SLACK}) ==");
    println!("  dropped (no swap opportunity): {}", m.dropped);
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts_b(&m) {
        let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == name).cloned().collect();
        let d = split_digest_b(&tasks);
        println!(
            "  expr-b/{name:<22} n={n:<6} mean_budget={:.2} digest {d}",
            mean_budget(&m, &name)
        );
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"mean_budget\": {:.2}, \"digest\": \"{d}\"}}",
            mean_budget(&m, &name)
        ));
    }
    let l = leakage_audit_b(&m);
    println!(
        "\n== leakage audit ==\n  duplicate_ids={} canonical_cross_split={} canonical_duplicates={} structural_holdout_overlap={} compositional_overlap={} depth_overlap={} visible_answer_leaks={} visible_trace_leaks={}",
        l.duplicate_ids, l.canonical_cross_split, l.canonical_duplicates,
        l.structural_holdout_overlap, l.compositional_overlap, l.depth_overlap,
        l.visible_answer_leaks, l.visible_trace_leaks
    );
    // histograms over the R2-01B examples
    let mut hist_json: Vec<String> = Vec::new();
    for s in SPLITS {
        let ex: Vec<_> = m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.example.clone()).collect();
        let plain = ffhq_diffusion_rs::r2::expr_gen::Manifest { examples: ex };
        let d = depth_histogram(&plain, s);
        let o = operator_histogram(&plain, s);
        let ds: Vec<String> = d.iter().map(|(k, v)| format!("[{k},{v}]")).collect();
        let os: Vec<String> = o.iter().map(|(k, v)| format!("[\"{k}\",{v}]")).collect();
        hist_json.push(format!(
            "{{\"split\": \"{s}\", \"depth\": [{}], \"operators\": [{}]}}",
            ds.join(", "),
            os.join(", ")
        ));
    }

    // ---- baselines -------------------------------------------------------------------
    println!("\n== baselines (per-example budget = operators + 1 + {SLACK}) ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS {
        let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == s).cloned().collect();
        let ex: Vec<_> = tasks.iter().map(|t| t.example.clone()).collect();
        let budgets: Vec<usize> = tasks.iter().map(|t| t.budget).collect();
        let r = evaluate_b(&ex, &budgets, reference_policy_b);
        let h = evaluate_b(&ex, &budgets, heuristic_policy_b);
        let mut rnd = RandomLegalB::new(0x5231_0000 ^ (s.len() as u64));
        let q = evaluate_b(&ex, &budgets, |st| rnd.next(st));
        println!(
            "  expr-b/{s:<22} reference {}/{}  heuristic {}/{}  random-legal {}/{} ({:.1}%)  non-progress {:.1}%  budget-out {}/{}",
            r.solved, r.examples, h.solved, h.examples, q.solved, q.examples, q.solved_pct(),
            100.0 * q.nonprogress_fraction(), q.budget_out, q.examples
        );
        base_rows.push(row(s, "reference", &r));
        base_rows.push(row(s, "heuristic", &h));
        base_rows.push(row(s, "random_legal", &q));
    }

    // ---- learned policy ---------------------------------------------------------------
    println!("\n== learned tree-encoder policy (set-valued objective) ==");
    let train_tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == "train").cloned().collect();
    let train_ex: Vec<_> = train_tasks.iter().map(|t| t.example.clone()).collect();
    let val_ex: Vec<_> = m.tasks.iter().filter(|t| t.example.split == "val").map(|t| t.example.clone()).collect();
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train_b(&train_ex, EPOCHS, LR, seed, D)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut rows: Vec<String> = Vec::new();
        for s in SPLITS {
            let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == s).cloned().collect();
            let ex: Vec<_> = tasks.iter().map(|t| t.example.clone()).collect();
            let budgets: Vec<usize> = tasks.iter().map(|t| t.budget).collect();
            let lm = evaluate_b(&ex, &budgets, |st| best_action_b(&model, st));
            println!(
                "  seed {seed} expr-b/{s:<22} learned {}/{} ({:.1}%)  target-acc {:.3}  non-progress {:.2}%  invalid {} rejected {} budget-out {}",
                lm.solved, lm.examples, lm.solved_pct(), lm.target_accuracy(),
                100.0 * lm.nonprogress_fraction(), lm.invalid, lm.rejected, lm.budget_out
            );
            rows.push(row(s, "learned", &lm));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        let (loss_v, mass_v, n_v) = eval_setvalued(&model, &val_ex)?;
        println!(
            "  seed {seed}: {} parameters ({} bytes), {} states, set-valued loss {:.4} -> {:.4}, val loss {:.4} target mass {:.4} over {} states, train {:.2} s, eval {:.2} s",
            stats.parameters, model.bytes(), stats.states, stats.initial_loss, stats.final_loss,
            loss_v, mass_v, n_v, train_seconds, eval_seconds
        );
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {}, \"lr\": {}, \"states\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"val_loss\": {:.4}, \"val_target_mass\": {:.4}, \"val_states\": {n_v}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"rows\": [{}]}}",
            stats.parameters, model.bytes(), stats.epochs, LR, stats.states, stats.initial_loss,
            stats.final_loss, loss_v, mass_v, train_seconds, eval_seconds, rows.join(", ")
        ));
    }
    let peak = peak_memory_kib();

    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"generator_version\": {GENERATOR_VERSION_B}, \"schema_version\": {}, \"seed\": {SEED_B}, \"slack\": {SLACK}, \"dropped\": {},\n",
        ffhq_diffusion_rs::r2::expr_b::SCHEMA_VERSION_B,
        m.dropped
    ));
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
        "\"learned\": {{\"model\": \"tree_encoder_set_valued\", \"width\": {D}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"seeds\": {:?}, \"runs\": [{}]}},\n",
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
