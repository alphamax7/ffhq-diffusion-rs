//! R2-02 — the planning experiment: manifest, baselines, learned policy, JSON.
//!
//! ```text
//! cargo run --release --bin r2_02 -- [out.json]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::r2::plan_gen::{
    generate_manifest, mean_optimal, split_counts, split_digest, Instance, SPLITS,
};
use ffhq_diffusion_rs::r2::plan_learn::{
    best_action, evaluate, greedy, kind_preference, train, Metrics, RandomLegal,
};

const EPOCHS: usize = 8;
const LR: f64 = 0.1;
const SEEDS: [u64; 3] = [1, 2, 3];
const BOUND: usize = 16;

fn row(split: &str, policy: &str, m: &Metrics, opt: f64) -> String {
    format!(
        "{{\"split\": \"{split}\", \"policy\": \"{policy}\", \"instances\": {}, \"success\": {}, \"success_pct\": {:.2}, \"first_optimal\": {}, \"first_pct\": {:.2}, \"mean_success_steps\": {:.3}, \"optimal_len\": {:.3}, \"gap\": {:.3}, \"stuck\": {}, \"bound_out\": {}}}",
        m.instances, m.success, m.success_pct(), m.first_optimal, m.first_pct(),
        m.mean_success_steps(), opt,
        if m.success == 0 { 0.0 } else { m.mean_success_steps() - opt },
        m.stuck, m.bound_out
    )
}

fn list_of(m: &[Instance], s: &str) -> Vec<Instance> {
    m.iter().filter(|i| i.split == s).cloned().collect()
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_02_results.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest()?;
    println!("\n== manifest (blocks world, generator version 4) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let list = list_of(&m, &name);
        let d = split_digest(&list);
        println!("  {name:<24} n={n:<5} mean_optimal={:.2} digest {d}", mean_optimal(&m, &name));
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"mean_optimal\": {:.2}, \"digest\": \"{d}\"}}",
            mean_optimal(&m, &name)
        ));
    }

    println!("\n== baselines ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS {
        let list = list_of(&m, s);
        let opt = mean_optimal(&m, s);
        let mut rnd = RandomLegal::new(0x5232_0000 ^ (s.len() as u64));
        let r = evaluate(&list, |st, g| rnd.next(st, g), BOUND);
        let k = evaluate(&list, kind_preference, BOUND);
        let gr = evaluate(&list, greedy, BOUND);
        println!(
            "  {s:<24} random {:.1}%  kind-preference {:.1}%  greedy {:.1}%  | first-optimal: random {:.1}%  kind {:.1}%  greedy {:.1}%",
            r.success_pct(), k.success_pct(), gr.success_pct(), r.first_pct(), k.first_pct(), gr.first_pct()
        );
        base_rows.push(row(s, "random_legal", &r, opt));
        base_rows.push(row(s, "kind_preference", &k, opt));
        base_rows.push(row(s, "greedy", &gr, opt));
        // the BFS oracle: optimal by construction
        base_rows.push(format!(
            "{{\"split\": \"{s}\", \"policy\": \"bfs_oracle\", \"instances\": {}, \"success\": {}, \"success_pct\": 100.0, \"first_optimal\": {}, \"first_pct\": 100.0, \"mean_success_steps\": {:.3}, \"optimal_len\": {:.3}, \"gap\": 0.000, \"stuck\": 0, \"bound_out\": 0}}",
            list.len(), list.len(), list.len(), opt, opt
        ));
    }

    println!("\n== learned policy (set-valued optimal-first-action target) ==");
    let train_set = list_of(&m, "train");
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train(&train_set, EPOCHS, LR, seed)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut rows: Vec<String> = Vec::new();
        for s in SPLITS {
            let list = list_of(&m, s);
            let opt = mean_optimal(&m, s);
            let lm = evaluate(&list, |st, g| best_action(&model, st, g), BOUND);
            println!(
                "  seed {seed} {s:<24} success {:.1}%  first-optimal {:.1}%  mean steps {:.2} (optimal {:.2})  stuck {} bound-out {}",
                lm.success_pct(), lm.first_pct(), lm.mean_success_steps(), opt, lm.stuck, lm.bound_out
            );
            rows.push(row(s, "learned", &lm, opt));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        println!(
            "  seed {seed}: {} parameters ({} bytes), {} states, loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s",
            stats.parameters, model.bytes(), stats.states, stats.initial_loss, stats.final_loss,
            train_seconds, eval_seconds
        );
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"states\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"rows\": [{}]}}",
            stats.parameters, model.bytes(), stats.states, stats.initial_loss, stats.final_loss,
            train_seconds, eval_seconds, rows.join(", ")
        ));
    }

    let mut json = String::from("{\n");
    json.push_str(&format!("\"generator_version\": 4, \"bound\": {BOUND}, \"seeds\": {:?},\n", SEEDS));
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
