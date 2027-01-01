//! R2-04 — the constructive-proof experiment: manifest, baselines, learned policy, JSON.
//!
//! ```text
//! cargo run --release --bin r2_04 -- [out.json]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::r2::proof::BOUND_P;
use ffhq_diffusion_rs::r2::proof_gen::{
    generate_manifest, mean_dist, split_counts, split_digest, InstanceP, SPLITS_P,
};
use ffhq_diffusion_rs::r2::proof_learn::{
    best_rule, evaluate, fixed_preference, goal_matching, oracle_policy, train, Metrics,
    RandomLegal,
};

const EPOCHS: usize = 8;
const LR: f64 = 0.1;
const SEEDS: [u64; 3] = [1, 2, 3];

fn row(split: &str, policy: &str, m: &Metrics) -> String {
    format!(
        "{{\"split\": \"{split}\", \"policy\": \"{policy}\", \"instances\": {}, \"completed\": {}, \"completed_pct\": {:.2}, \"checker_accepted\": {}, \"checker_accepted_pct\": {:.2}, \"steps_checked\": {}, \"invalid_steps\": {}, \"invalid_step_pct\": {:.3}, \"mean_proof_len\": {:.3}, \"mean_optimal\": {:.3}, \"mean_gap\": {:.3}, \"shortest\": {}, \"shortest_pct\": {:.2}, \"stuck\": {}, \"bound_out\": {}, \"invalid_instances\": {}, \"correctly_not_proved\": {}}}",
        m.instances,
        m.completed,
        m.completed_pct(),
        m.checker_accepted,
        m.checker_pct(),
        m.steps_checked,
        m.invalid_steps,
        m.invalid_step_pct(),
        m.mean_proof_len(),
        m.mean_optimal(),
        m.mean_gap(),
        m.shortest,
        m.shortest_pct(),
        m.stuck,
        m.bound_out,
        m.invalid_instances,
        m.correctly_not_proved
    )
}

fn list_of(m: &[InstanceP], s: &str) -> Vec<InstanceP> {
    m.iter().filter(|i| i.split == s).cloned().collect()
}

fn main() -> Result<(), String> {
    let out_path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "r2_04_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest();
    println!("\n== manifest (constructive propositional proofs, generator version 1) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let list = list_of(&m, &name);
        let d = split_digest(&list);
        let opt = mean_dist(&m, &name);
        let branching = list.iter().filter(|i| i.branching).count();
        let discharge = list.iter().filter(|i| i.discharge).count();
        let invalid = list.iter().filter(|i| i.dist.is_none()).count();
        println!(
            "  {name:<30} n={n:<4} mean_optimal={:.2} branching={branching} discharge={discharge} no_proof={invalid} digest {d}",
            opt
        );
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"mean_optimal\": {:.3}, \"branching\": {branching}, \"discharge\": {discharge}, \"no_proof\": {invalid}, \"digest\": \"{d}\"}}",
            opt
        ));
    }
    println!("  manifest built in {:.1} s", t0.elapsed().as_secs_f64());

    println!("\n== baselines ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS_P {
        let list = list_of(&m, s);
        let mut rnd = RandomLegal::new(0x5234_0000 ^ (s.len() as u64));
        let r = evaluate(&list, |q| rnd.next(q), BOUND_P);
        let fp = evaluate(&list, fixed_preference, BOUND_P);
        let gm = evaluate(&list, goal_matching, BOUND_P);
        let or = evaluate(&list, oracle_policy, BOUND_P);
        println!(
            "  {s:<30} random {:.1}%  fixed-pref {:.1}%  goal-match {:.1}%  oracle {:.1}%   (checker ok: {:.1}/{:.1}/{:.1}/{:.1}%)",
            r.completed_pct(),
            fp.completed_pct(),
            gm.completed_pct(),
            or.completed_pct(),
            r.checker_pct(),
            fp.checker_pct(),
            gm.checker_pct(),
            or.checker_pct()
        );
        base_rows.push(row(s, "random_legal", &r));
        base_rows.push(row(s, "fixed_preference", &fp));
        base_rows.push(row(s, "goal_matching", &gm));
        base_rows.push(row(s, "bounded_proof_search", &or));
    }

    println!("\n== learned policy (set-valued optimal-rule target) ==");
    let train_set = list_of(&m, "train");
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train(&train_set, EPOCHS, LR, seed)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut rows: Vec<String> = Vec::new();
        for s in SPLITS_P {
            let list = list_of(&m, s);
            let lm = evaluate(&list, |q| best_rule(&model, q), BOUND_P);
            println!(
                "  seed {seed} {s:<30} completed {:.1}%  checker {:.1}%  mean len {:.2} (optimal {:.2}, gap {:.2})  shortest {:.1}%  stuck {} bound-out {}",
                lm.completed_pct(),
                lm.checker_pct(),
                lm.mean_proof_len(),
                lm.mean_optimal(),
                lm.mean_gap(),
                lm.shortest_pct(),
                lm.stuck,
                lm.bound_out
            );
            rows.push(row(s, "learned", &lm));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        println!(
            "  seed {seed}: {} parameters ({} bytes), {} training sequents, loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s",
            stats.parameters,
            model.bytes(),
            stats.states,
            stats.initial_loss,
            stats.final_loss,
            train_seconds,
            eval_seconds
        );
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"states\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"rows\": [{}]}}",
            stats.parameters,
            model.bytes(),
            stats.states,
            stats.initial_loss,
            stats.final_loss,
            train_seconds,
            eval_seconds,
            rows.join(", ")
        ));
    }

    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"generator_version\": 1, \"bound\": {BOUND_P}, \"seeds\": {:?},\n",
        SEEDS
    ));
    json.push_str(&format!("\"splits\": [{}],\n", split_json.join(", ")));
    json.push_str(&format!("\"baselines\": [{}],\n", base_rows.join(", ")));
    json.push_str(&format!("\"runs\": [{}],\n", run_json.join(", ")));
    json.push_str(&format!(
        "\"total_seconds\": {:.3}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");
    std::fs::write(&out_path, &json).map_err(|e| format!("{out_path}: {e}"))?;
    println!("\nresults written to {out_path}");
    Ok(())
}
