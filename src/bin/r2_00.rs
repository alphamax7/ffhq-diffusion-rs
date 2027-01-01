//! R2-00 — the smoke-manifest evaluation: dataset, leakage audit, baselines, JSON.
//!
//! ```text
//! cargo run --release --bin r2_00 -- [out.json]
//! ```
//!
//! CPU only, deterministic. No learned model is evaluated here (the learned baseline is
//! not part of this build): the baselines are the reference solver / truth table, the
//! independently written rule-based policy and the random legal-action policy.

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r2::baseline::{
    self, eval_entail_random, eval_entail_reference, eval_math, eval_proof, RandomLegal,
};
use ffhq_diffusion_rs::r2::generator::{
    entail_balance, entail_split_digest, generate_manifest, leakage_audit, math_split_digest,
    split_counts, ENTAIL_SPLITS, MATH_SPLITS,
};

/// Action budget of a math rollout.
const MATH_BUDGET: usize = 24;
/// Action budget of a proof rollout.
const PROOF_BUDGET: usize = 8;

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_00_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let m = generate_manifest()?;

    println!("\n== manifest ==");
    for (name, n) in split_counts(&m) {
        println!("  {name:<28} n={n}");
    }
    let mut math_digests: Vec<(String, String)> = Vec::new();
    for s in MATH_SPLITS {
        let ex: Vec<_> = m.math.iter().filter(|e| e.split == s).cloned().collect();
        math_digests.push((s.to_string(), math_split_digest(&ex)));
    }
    let mut entail_digests: Vec<(String, String)> = Vec::new();
    for s in ENTAIL_SPLITS {
        let ex: Vec<_> = m.entail.iter().filter(|e| e.split == s).cloned().collect();
        entail_digests.push((s.to_string(), entail_split_digest(&ex)));
    }
    for (s, d) in math_digests.iter() {
        println!("  math/{s:<24} digest {d}");
    }
    for (s, d) in entail_digests.iter() {
        println!("  entail/{s:<22} digest {d}");
    }

    let l = leakage_audit(&m);
    println!("\n== leakage audit ==");
    println!(
        "  duplicate_ids={} semantic_cross_split={} semantic_duplicates={} structural_holdout_overlap={} visible_root_leaks={} visible_trace_leaks={}",
        l.duplicate_ids,
        l.semantic_cross_split,
        l.semantic_duplicates,
        l.structural_holdout_overlap,
        l.visible_root_leaks,
        l.visible_trace_leaks
    );
    println!("\n== entailment label balance ==");
    for (s, yes, no) in entail_balance(&m) {
        println!("  {s:<22} entailed={yes} not_entailed={no}");
    }

    println!("\n== math baselines (budget {MATH_BUDGET}) ==");
    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"generator_version\": {}, \"seed\": {}, \"math_budget\": {MATH_BUDGET}, \"proof_budget\": {PROOF_BUDGET},\n",
        ffhq_diffusion_rs::r2::generator::GENERATOR_VERSION,
        ffhq_diffusion_rs::r2::generator::SEED
    ));
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        split_json.push(format!("{{\"split\": \"{name}\", \"n\": {n}}}"));
    }
    json.push_str(&format!("\"splits\": [{}],\n", split_json.join(", ")));
    json.push_str(&format!(
        "\"leakage\": {{\"duplicate_ids\": {}, \"semantic_cross_split\": {}, \"semantic_duplicates\": {}, \"structural_holdout_overlap\": {}, \"visible_root_leaks\": {}, \"visible_trace_leaks\": {}}},\n",
        l.duplicate_ids, l.semantic_cross_split, l.semantic_duplicates,
        l.structural_holdout_overlap, l.visible_root_leaks, l.visible_trace_leaks
    ));
    let mut bal: Vec<String> = Vec::new();
    for (s, yes, no) in entail_balance(&m) {
        bal.push(format!("{{\"split\": \"{s}\", \"entailed\": {yes}, \"not_entailed\": {no}}}"));
    }
    json.push_str(&format!("\"entail_balance\": [{}],\n", bal.join(", ")));

    let mut math_rows: Vec<String> = Vec::new();
    for s in MATH_SPLITS {
        let ex: Vec<_> = m.math.iter().filter(|e| e.split == s).cloned().collect();
        let r = eval_math(&ex, |st, rem| baseline::reference_math(st, rem), MATH_BUDGET);
        let rb = eval_math(&ex, |st, rem| baseline::rule_based_math(st, rem), MATH_BUDGET);
        let mut rnd = RandomLegal::new(0x5241_4E44_0001);
        let rl = eval_math(&ex, |st, _rem| rnd.math_next(st), MATH_BUDGET);
        println!(
            "  math/{s:<24} reference {}/{} ({:.1}%)  rule-based {}/{} ({:.1}%)  random {}/{} ({:.1}%)",
            r.solved, r.equations, r.solved_pct(),
            rb.solved, rb.equations, rb.solved_pct(),
            rl.solved, rl.equations, rl.solved_pct()
        );
        for (name, mm) in [("reference", &r), ("rule_based", &rb), ("random_legal", &rl)] {
            math_rows.push(format!(
                "{{\"split\": \"{s}\", \"baseline\": \"{name}\", \"equations\": {}, \"solved\": {}, \"solved_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}, \"mean_steps\": {:.3}}}",
                mm.equations, mm.solved, mm.solved_pct(), mm.actions, mm.invalid, mm.budget_out, mm.mean_steps()
            ));
        }
    }
    json.push_str(&format!("\"math\": [{}],\n", math_rows.join(", ")));

    println!("\n== entailment baselines ==");
    let mut entail_rows: Vec<String> = Vec::new();
    for s in ENTAIL_SPLITS {
        let ex: Vec<_> = m.entail.iter().filter(|e| e.split == s).cloned().collect();
        let r = eval_entail_reference(&ex);
        let rnd = eval_entail_random(&ex, 0x454E54_0001);
        let yes = ex.iter().filter(|e| e.label).count();
        let no = ex.len() - yes;
        let maj_correct = yes.max(no);
        let maj_acc = if ex.is_empty() { 0.0 } else { maj_correct as f64 / ex.len() as f64 };
        println!(
            "  entail/{s:<22} truth-table {}/{} ({:.1}%)  random {}/{} ({:.1}%)  majority-class {}/{} ({:.1}%)",
            r.correct, r.tasks, r.accuracy() * 100.0,
            rnd.correct, rnd.tasks, rnd.accuracy() * 100.0,
            maj_correct, ex.len(), maj_acc * 100.0
        );
        for (name, mm) in [("truth_table", &r), ("random", &rnd)] {
            entail_rows.push(format!(
                "{{\"split\": \"{s}\", \"baseline\": \"{name}\", \"tasks\": {}, \"correct\": {}, \"accuracy\": {:.4}, \"entailed\": {}}}",
                mm.tasks, mm.correct, mm.accuracy(), mm.entailed
            ));
        }
        entail_rows.push(format!(
            "{{\"split\": \"{s}\", \"baseline\": \"majority_class\", \"tasks\": {}, \"correct\": {maj_correct}, \"accuracy\": {maj_acc:.4}, \"entailed\": {yes}}}",
            ex.len()
        ));
    }
    json.push_str(&format!("\"entail\": [{}],\n", entail_rows.join(", ")));

    println!("\n== proof baselines (budget {PROOF_BUDGET}) ==");
    let pr = eval_proof(&m.proof, |st| baseline::reference_proof_next(st), PROOF_BUDGET);
    let prb = eval_proof(&m.proof, |st| baseline::rule_based_proof_next(st), PROOF_BUDGET);
    let mut rnd = RandomLegal::new(0x5052_4F4F_0001);
    let prl = eval_proof(&m.proof, |st| rnd.proof_next(st), PROOF_BUDGET);
    println!(
        "  proof reference {}/{} ({:.1}%)  rule-based {}/{} ({:.1}%)  random {}/{} ({:.1}%)",
        pr.proved, pr.tasks, pr.proved_pct(),
        prb.proved, prb.tasks, prb.proved_pct(),
        prl.proved, prl.tasks, prl.proved_pct()
    );
    let mut proof_rows: Vec<String> = Vec::new();
    for (name, mm) in [("reference", &pr), ("rule_based", &prb), ("random_legal", &prl)] {
        proof_rows.push(format!(
            "{{\"baseline\": \"{name}\", \"tasks\": {}, \"proved\": {}, \"proved_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}}}",
            mm.tasks, mm.proved, mm.proved_pct(), mm.actions, mm.invalid, mm.budget_out
        ));
    }
    json.push_str(&format!("\"proof\": [{}]\n", proof_rows.join(", ")));
    json.push_str("}\n");

    std::fs::write(&out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("\nresults written to {out_path}");
    Ok(())
}
