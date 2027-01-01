//! R2-06 — the error detection, diagnosis and repair experiment: manifest, baselines,
//! learned systems, JSON results.
//!
//! ```text
//! cargo run --release --bin r2_06 -- [out.json] [epochs] [lr] [budget] [seeds]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r2::rep_gen::{
    class_counts, generate_manifest, mean_len, split_counts, split_digest, Instance, SPLITS,
};
use ffhq_diffusion_rs::r2::rep_learn::{
    category_breakdown, evaluate, exact_outcome, exact_repair_outcome, learned_outcome,
    random_outcome, shallow_outcome, train_diag, train_policy, wilson, Metrics,
};
use ffhq_diffusion_rs::r2::rep::ALL_CATS;

const EPOCHS_DEFAULT: usize = 12;
const LR_DEFAULT: f64 = 0.05;
const BUDGET_DEFAULT: usize = 10;

fn metrics_json(m: &Metrics) -> String {
    let (pl, ph) = wilson(m.tp, m.tp + m.fp);
    let (rl, rh) = wilson(m.tp, m.tp + m.fn_);
    let (al, ah) = wilson(m.accepted, m.n);
    let (fl, fh) = wilson(m.full, m.n);
    format!(
        "\"n\": {}, \"n_valid\": {}, \"n_invalid\": {}, \"tp\": {}, \"fp\": {}, \"tn\": {}, \"fn\": {}, \
         \"precision\": {:.4}, \"precision_ci\": [{:.4}, {:.4}], \"recall\": {:.4}, \"recall_ci\": [{:.4}, {:.4}], \
         \"false_alarm_rate\": {:.4}, \"localization_accuracy\": {:.4}, \"category_accuracy\": {:.4}, \
         \"accepted\": {}, \"accepted_rate\": {:.4}, \"accepted_ci\": [{:.4}, {:.4}], \
         \"full_repair\": {}, \"full_repair_rate\": {:.4}, \"full_repair_ci\": [{:.4}, {:.4}], \
         \"unrepairable\": {}, \"unrepairable_correct\": {}",
        m.n,
        m.n_valid,
        m.n_invalid,
        m.tp,
        m.fp,
        m.tn,
        m.fn_,
        m.precision(),
        pl,
        ph,
        m.recall(),
        rl,
        rh,
        m.false_alarm(),
        m.loc_rate(),
        m.cat_rate(),
        m.accepted,
        m.accepted_rate(),
        al,
        ah,
        m.full,
        m.full_rate(),
        fl,
        fh,
        m.unrepairable,
        m.unrepairable_correct
    )
}

fn cat_json(b: &[(usize, usize, usize)]) -> String {
    let rows: Vec<String> = ALL_CATS
        .iter()
        .enumerate()
        .map(|(k, c)| {
            format!(
                "{{\"category\": \"{}\", \"n\": {}, \"flagged\": {}, \"localised\": {}}}",
                c.name(),
                b[k].0,
                b[k].1,
                b[k].2
            )
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

fn list_of(m: &[Instance], s: &str) -> Vec<Instance> {
    m.iter().filter(|i| i.split == s).cloned().collect()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_06_results.json".to_string());
    let epochs: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(EPOCHS_DEFAULT);
    let lr: f64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(LR_DEFAULT);
    let budget: usize = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(BUDGET_DEFAULT);
    let seeds: Vec<u64> = match args.get(5) {
        Some(s) => s
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect::<Vec<u64>>(),
        None => vec![1, 2, 3],
    };
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest();
    println!("\n== manifest (derivation traces with injected faults, generator version 1) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let list = list_of(&m, &name);
        let d = split_digest(&m, &name);
        let valid = list.iter().filter(|i| i.valid).count();
        let hard = list.iter().filter(|i| i.hard).count();
        let raa = list.iter().filter(|i| i.family == "raa").count();
        let rep = list.iter().filter(|i| i.repairable).count();
        let combo = list.iter().filter(|i| i.faults.len() > 1).count();
        let classes = class_counts(&m, &name);
        let cls: Vec<String> = classes
            .iter()
            .filter(|(_, c)| *c > 0)
            .map(|(k, c)| format!("\"{k}\": {c}"))
            .collect();
        println!(
            "  {name:<22} n={n:<5} valid={valid:<4} invalid={:<4} raa={raa:<4} hard={hard:<4} multi={combo:<4} repairable={rep:<4} mean_len={:.1} digest {d}",
            n - valid,
            mean_len(&m, &name)
        );
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"n\": {n}, \"valid\": {valid}, \"invalid\": {}, \"raa\": {raa}, \"hard_negatives\": {hard}, \"multi_fault\": {combo}, \"repairable\": {rep}, \"mean_len\": {:.2}, \"digest\": \"{d}\", \"classes\": {{{}}}}}",
            n - valid,
            mean_len(&m, &name),
            cls.join(", ")
        ));
    }
    println!("  manifest built in {:.1} s", t0.elapsed().as_secs_f64());

    // ------------------------------------------------------------------ baselines
    println!("\n== baselines (detection / localisation / category / repair) ==");
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS {
        let list = list_of(&m, s);
        let mut rng = SplitMix64::new(0x5236_1000 ^ (s.len() as u64));
        let rows: Vec<(&str, Metrics)> = vec![
            (
                "random_localization",
                evaluate(&list, |i| random_outcome(&mut rng, i)),
            ),
            ("syntax_only", evaluate(&list, shallow_outcome)),
            ("exact_checker_no_repair", evaluate(&list, exact_outcome)),
            ("exact_checker_exact_repair", evaluate(&list, exact_repair_outcome)),
        ];
        let breaks: Vec<String> = vec![
            cat_json(&category_breakdown(&list, |i| {
                let mut r2 = SplitMix64::new(0x5236_2000 ^ (i.n_steps as u64));
                random_outcome(&mut r2, i).pred
            })),
            cat_json(&category_breakdown(&list, |i| shallow_outcome(i).pred)),
            cat_json(&category_breakdown(&list, |i| exact_outcome(i).pred)),
            cat_json(&category_breakdown(&list, |i| exact_outcome(i).pred)),
        ];
        for (bi, (name, met)) in rows.iter().enumerate() {
            println!(
                "  {s:<22} {name:<28} prec={:.3} rec={:.3} loc={:.3} cat={:.3} accept={:.3} full={:.3}",
                met.precision(),
                met.recall(),
                met.loc_rate(),
                met.cat_rate(),
                met.accepted_rate(),
                met.full_rate()
            );
            base_rows.push(format!(
                "{{\"split\": \"{s}\", \"system\": \"{name}\", {}, \"by_category\": {}}}",
                metrics_json(met),
                breaks[bi]
            ));
        }
    }

    // ------------------------------------------------------------------ learned
    let train: Vec<Instance> = list_of(&m, "train");
    println!("\n== learned systems (three seeds, train split only) ==");
    let mut learned_rows: Vec<String> = Vec::new();
    let mut seed_json: Vec<String> = Vec::new();
    for &seed in seeds.iter() {
        let ts = Instant::now();
        let (diag, dhist) = train_diag(&train, epochs, lr, seed);
        let (pol, phist) = train_policy(&train, epochs, lr, seed);
        println!(
            "  seed {seed}: diag loss {:.3} -> {:.3}, policy loss {:.3} -> {:.3}, {} + {} parameters, {:.1} s",
            dhist.first().copied().unwrap_or(0.0),
            dhist.last().copied().unwrap_or(0.0),
            phist.first().copied().unwrap_or(0.0),
            phist.last().copied().unwrap_or(0.0),
            diag.parameters(),
            pol.parameters(),
            ts.elapsed().as_secs_f64()
        );
        seed_json.push(format!(
            "{{\"seed\": {seed}, \"diag_loss_first\": {:.4}, \"diag_loss_last\": {:.4}, \"policy_loss_first\": {:.4}, \"policy_loss_last\": {:.4}, \"diag_parameters\": {}, \"policy_parameters\": {}}}",
            dhist.first().copied().unwrap_or(0.0),
            dhist.last().copied().unwrap_or(0.0),
            phist.first().copied().unwrap_or(0.0),
            phist.last().copied().unwrap_or(0.0),
            diag.parameters(),
            pol.parameters()
        ));
        for s in SPLITS {
            let list = list_of(&m, s);
            let met = evaluate(&list, |i| learned_outcome(&diag, &pol, i, budget));
            println!(
                "  {s:<22} seed {seed} prec={:.3} rec={:.3} loc={:.3} cat={:.3} accept={:.3} full={:.3} false_alarm={:.3}",
                met.precision(),
                met.recall(),
                met.loc_rate(),
                met.cat_rate(),
                met.accepted_rate(),
                met.full_rate(),
                met.false_alarm()
            );
            let br = cat_json(&category_breakdown(&list, |i| {
                ffhq_diffusion_rs::r2::rep_learn::predict(&diag, &i.problem, &i.trace)
            }));
            learned_rows.push(format!(
                "{{\"split\": \"{s}\", \"system\": \"learned\", \"seed\": {seed}, {}, \"by_category\": {}}}",
                metrics_json(&met),
                br
            ));
        }
    }

    let json = format!(
        "{{\n  \"task\": \"R2-06\",\n  \"generator_version\": 1,\n  \"config\": {{\"epochs\": {epochs}, \"lr\": {lr}, \"budget\": {budget}, \"seeds\": [{}], \"n_splits\": {}, \"n_instances\": {}}},\n  \"splits\": [{}],\n  \"baselines\": [{}],\n  \"learned\": [{}],\n  \"training\": [{}]\n}}\n",
        seeds
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<String>>()
            .join(", "),
        SPLITS.len(),
        m.len(),
        split_json.join(",\n    "),
        base_rows.join(",\n    "),
        learned_rows.join(",\n    "),
        seed_json.join(",\n    ")
    );
    std::fs::write(&out_path, json).map_err(|e| format!("write {out_path}: {e}"))?;
    println!(
        "\nwrote {out_path} in {:.1} s ({} instances)",
        t0.elapsed().as_secs_f64(),
        m.len()
    );
    Ok(())
}
