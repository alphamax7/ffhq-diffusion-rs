//! R2-01C — the constrained-task run: manifest, baselines, learned encoder vs bias-only.
//!
//! ```text
//! cargo run --release --bin r2_01c -- [out.json]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r2::expr_gen_c::{
    generate_manifest_c, mean_optimal, split_counts_c, split_digest_c, TaskC, SPLITS_C,
};
use ffhq_diffusion_rs::r2::expr_learn::D;
use ffhq_diffusion_rs::r2::expr_learn_c::{
    best_action_c, bias_only_c, evaluate_c, first_legal_policy_c, heuristic_policy_c,
    prefer_reduce_policy_c, reference_policy_c, train_c, MetricsC, RandomLegalC,
};

const EPOCHS: usize = 6;
const LR: f64 = 0.05;
const SEEDS: [u64; 3] = [1, 2, 3];

fn row(split: &str, policy: &str, m: &MetricsC) -> String {
    format!(
        "{{\"split\": \"{split}\", \"policy\": \"{policy}\", \"tasks\": {}, \"success\": {}, \"success_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}, \"rejected\": {}, \"swaps\": {}, \"decisions\": {}, \"target_hits\": {}, \"target_accuracy\": {:.4}, \"mean_steps\": {:.3}, \"spent\": {}}}",
        m.tasks, m.success, m.success_pct(), m.actions, m.invalid, m.budget_out, m.rejected,
        m.swaps, m.decisions, m.target_hits, m.target_accuracy(), m.mean_steps(), m.spent
    )
}

fn tasks_of(m: &ffhq_diffusion_rs::r2::expr_gen_c::ManifestC, s: &str) -> Vec<TaskC> {
    m.tasks.iter().filter(|t| t.example.split == s).cloned().collect()
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_01c_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest_c()?;
    println!("\n== manifest (generator version 3, budget = optimal + slack) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts_c(&m) {
        let ts = tasks_of(&m, &name);
        let d = split_digest_c(&ts);
        let slack = ts.first().map(|t| t.slack).unwrap_or(0);
        println!("  {name:<22} n={n:<5} mean_optimal={:.2} slack={slack} digest {d}", mean_optimal(&m, &name));
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"mean_optimal\": {:.2}, \"slack\": {slack}, \"digest\": \"{d}\"}}",
            mean_optimal(&m, &name)
        ));
    }

    println!("\n== baselines ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS_C {
        let ts = tasks_of(&m, s);
        let r = evaluate_c(&ts, reference_policy_c);
        let h = evaluate_c(&ts, heuristic_policy_c);
        let f = evaluate_c(&ts, first_legal_policy_c);
        let p = evaluate_c(&ts, prefer_reduce_policy_c);
        let mut rnd = RandomLegalC::new(0x5231_0000 ^ (s.len() as u64));
        let q = evaluate_c(&ts, |st| rnd.next(st));
        println!(
            "  {s:<22} reference {:.1}%  greedy {:.1}%  first-legal {:.1}%  prefer-reduce {:.1}%  random {:.1}%",
            r.success_pct(), h.success_pct(), f.success_pct(), p.success_pct(), q.success_pct()
        );
        base_rows.push(row(s, "reference", &r));
        base_rows.push(row(s, "heuristic", &h));
        base_rows.push(row(s, "first_legal", &f));
        base_rows.push(row(s, "prefer_reduce", &p));
        base_rows.push(row(s, "random_legal", &q));
    }

    println!("\n== learned policies (set-valued target) ==");
    let train = tasks_of(&m, "train");
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train_c(&train, EPOCHS, LR, seed, D, true)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut enc_rows: Vec<String> = Vec::new();
        let mut bias_rows: Vec<String> = Vec::new();
        for s in SPLITS_C {
            let ts = tasks_of(&m, s);
            let e = evaluate_c(&ts, |st| best_action_c(&model, st));
            let b = evaluate_c(&ts, |st| bias_only_c(&model, st));
            println!(
                "  seed {seed} {s:<22} encoder {:.1}%  bias-only {:.1}%  paired diff {:+.1} pts",
                e.success_pct(), b.success_pct(), e.success_pct() - b.success_pct()
            );
            enc_rows.push(row(s, "encoder", &e));
            bias_rows.push(row(s, "bias_only", &b));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        // frozen-encoder ablation: the biases train, the encoder stays at initialisation
        let (frozen, _) = train_c(&train, EPOCHS, LR, seed, D, false)?;
        let fb = evaluate_c(&tasks_of(&m, "val"), |st| bias_only_c(&frozen, st));
        println!(
            "  seed {seed}: {} parameters ({} bytes), loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s, frozen-encoder bias-only val {:.1}%",
            stats.parameters, model.bytes(), stats.initial_loss, stats.final_loss,
            train_seconds, eval_seconds, fb.success_pct()
        );
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {}, \"lr\": {}, \"states\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"encoder\": [{}], \"bias_only\": [{}], \"frozen_encoder_bias_only_val_pct\": {:.2}}}",
            stats.parameters, model.bytes(), stats.epochs, LR, stats.states, stats.initial_loss,
            stats.final_loss, train_seconds, eval_seconds,
            enc_rows.join(", "), bias_rows.join(", "), fb.success_pct()
        ));
    }

    let mut json = String::from("{\n");
    json.push_str(&format!("\"generator_version\": 3, \"schema_version\": 3, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"seeds\": {:?},\n", SEEDS));
    json.push_str(&format!("\"splits\": [{}],\n", split_json.join(", ")));
    json.push_str(&format!("\"baselines\": [{}],\n", base_rows.join(", ")));
    json.push_str(&format!("\"runs\": [{}],\n", run_json.join(", ")));
    json.push_str(&format!("\"total_seconds\": {:.3}\n", t0.elapsed().as_secs_f64()));
    json.push_str("}\n");
    std::fs::write(&out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("\nresults written to {out_path}");
    Ok(())
}
