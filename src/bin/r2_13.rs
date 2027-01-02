//! R2-13 — resource-bounded reasoning and metareasoning: the experiment driver.
//!
//! ```text
//! cargo run --release --bin r2_13 -- [out.json] [epochs] [lr] [seeds] [prefixes]
//! ```
//!
//! Systems on the frozen 660-instance suite: the exact dynamic programme, a random
//! choice, a fixed operation preference, a greedy immediate-progress heuristic, a
//! non-adaptive fixed-budget strategy (always pay for the decisive check) and the learned
//! policy (three seeds). Every episode is scored by the independent budget-accounting
//! checker of `r2::meta_check`.

use std::time::Instant;

use ffhq_diffusion_rs::r2::meta::{self, Act, Instance, MState};
use ffhq_diffusion_rs::r2::meta_learn::{self as ml, Agg, Episode, Net};
use ffhq_diffusion_rs::r2::meta_check::End;

const EPOCHS_DEFAULT: usize = 150;
const LR_DEFAULT: f64 = 0.03;
const PREFIXES_DEFAULT: usize = 2;
/// The slack values of the performance-versus-budget curve.
const SLACKS: [i32; 8] = [-2, -1, 0, 1, 2, 4, 8, 16];

fn agg_json(a: &Agg) -> String {
    let (lo, hi) = ml::wilson(a.success, a.n);
    format!(
        "{{\"n\": {}, \"success\": {}, \"success_rate\": {:.4}, \"success_ci\": [{:.4}, {:.4}], \
         \"answered_ok\": {}, \"compute_used\": {:.4}, \"spent\": {}, \"budget\": {}, \"optimal\": {}, \
         \"wasted_mean\": {:.4}, \"verifier_rate\": {:.4}, \"over_budget_rate\": {:.4}, \
         \"abstained\": {}, \"abstain_justified\": {}, \"need_abstain\": {}, \
         \"correct_abstention_rate\": {:.4}}}",
        a.n,
        a.success,
        a.success_rate(),
        lo,
        hi,
        a.answered_ok,
        a.compute_used(),
        a.spent,
        a.budget,
        a.optimal,
        a.wasted_mean(),
        a.verifier_rate(),
        a.over_budget_rate(),
        a.abstained,
        a.abstain_justified,
        a.need_abstain,
        a.correct_abstention_rate()
    )
}

fn by_key(eps: &[Episode], insts: &[Instance], key: &str) -> String {
    let mut names: Vec<String> = Vec::new();
    for i in insts.iter() {
        let v = if key == "split" {
            i.split.clone()
        } else {
            i.family.clone()
        };
        if !names.contains(&v) {
            names.push(v);
        }
    }
    let mut s = String::from("{");
    for (k, n) in names.iter().enumerate() {
        if k > 0 {
            s.push_str(", ");
        }
        let sel: Vec<Episode> = eps
            .iter()
            .zip(insts.iter())
            .filter(|(_, i)| {
                let v = if key == "split" {
                    i.split.clone()
                } else {
                    i.family.clone()
                };
                v == *n
            })
            .map(|(e, _)| e.clone())
            .collect();
        s.push_str(&format!("\"{}\": {}", n, agg_json(&ml::aggregate(&sel))));
    }
    s.push('}');
    s
}

fn system_json(eps: &[Episode], insts: &[Instance]) -> String {
    format!(
        "{{\"overall\": {}, \"by_split\": {}, \"by_family\": {}}}",
        agg_json(&ml::aggregate(eps)),
        by_key(eps, insts, "split"),
        by_key(eps, insts, "family")
    )
}

fn run<F: FnMut(&Instance, &MState, &[Act], usize) -> usize>(
    insts: &[Instance],
    mut pol: F,
) -> Vec<Episode> {
    insts.iter().map(|i| ml::rollout(i, &mut pol)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args.get(1).cloned().unwrap_or_else(|| "r2_13_results.json".to_string());
    let epochs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(EPOCHS_DEFAULT);
    let lr: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(LR_DEFAULT);
    let seeds: Vec<u64> = args
        .get(4)
        .map(|s| s.split(',').filter_map(|x| x.trim().parse::<u64>().ok()).collect())
        .unwrap_or_else(|| vec![1, 2, 3]);
    let prefixes: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(PREFIXES_DEFAULT);

    let t0 = Instant::now();
    eprintln!("r2_13: generating the suite ...");
    let suite = meta::generate_all();
    let test: Vec<Instance> = suite.iter().filter(|i| i.split == "test").cloned().collect();
    let train: Vec<Instance> = suite.iter().filter(|i| i.split == "train").cloned().collect();
    eprintln!(
        "r2_13: {} instances (train {}, test {}) in {:.1} s",
        suite.len(),
        train.len(),
        test.len(),
        t0.elapsed().as_secs_f64()
    );

    let mut splits = String::from("{");
    for (k, (s, n)) in meta::split_counts(&suite).iter().enumerate() {
        if k > 0 {
            splits.push_str(", ");
        }
        splits.push_str(&format!("\"{}\": {}", s, n));
    }
    splits.push('}');
    let mut families = String::from("{");
    for (k, (s, n)) in meta::family_counts(&suite).iter().enumerate() {
        if k > 0 {
            families.push_str(", ");
        }
        families.push_str(&format!("\"{}\": {}", s, n));
    }
    families.push('}');
    let mut digests = String::from("{");
    for (k, s) in meta::SPLITS.iter().enumerate() {
        if k > 0 {
            digests.push_str(", ");
        }
        digests.push_str(&format!("\"{}\": \"{}\"", s, meta::split_digest(&suite, s)));
    }
    digests.push('}');

    // ---- fixed systems -----------------------------------------------------------
    let mut sys_json = String::from("{\n");
    eprintln!("r2_13: exact ...");
    let exact_eps: Vec<Episode> = ml::run_exact(&suite);
    sys_json.push_str(&format!("    \"exact\": {},\n", system_json(&exact_eps, &suite)));

    eprintln!("r2_13: random ...");
    let rand_eps = run(&suite, ml::random_policy);
    sys_json.push_str(&format!("    \"random\": {},\n", system_json(&rand_eps, &suite)));

    eprintln!("r2_13: fixed_pref ...");
    let pref_eps = run(&suite, ml::fixed_pref_policy);
    sys_json.push_str(&format!(
        "    \"fixed_pref\": {},\n",
        system_json(&pref_eps, &suite)
    ));

    eprintln!("r2_13: greedy ...");
    let greedy_eps = run(&suite, ml::greedy_policy);
    sys_json.push_str(&format!("    \"greedy\": {},\n", system_json(&greedy_eps, &suite)));

    eprintln!("r2_13: fixed_check_first ...");
    let chk_eps = run(&suite, ml::fixed_check_first_policy);
    sys_json.push_str(&format!(
        "    \"fixed_check_first\": {},\n",
        system_json(&chk_eps, &suite)
    ));

    // ---- budget curve -------------------------------------------------------------
    eprintln!("r2_13: budget curve ...");
    let mut curve = String::new();
    for (si, slack) in SLACKS.iter().enumerate() {
        let at: Vec<Instance> = test
            .iter()
            .map(|i| {
                let mut j = i.clone();
                let opt = meta::Instance::value(i)[i.initial().known as usize] as i32;
                j.budget = (opt + slack).max(0) as u16;
                j
            })
            .collect();
        let mut row = String::from("{");
        let e = ml::run_exact(&at);
        row.push_str(&format!("\"exact\": {}", agg_json(&ml::aggregate(&e))));
        for (name, f) in [
            ("random", ml::random_policy as fn(&Instance, &MState, &[Act], usize) -> usize),
            ("fixed_pref", ml::fixed_pref_policy),
            ("greedy", ml::greedy_policy),
            ("fixed_check_first", ml::fixed_check_first_policy),
        ] {
            let eps = run(&at, f);
            row.push_str(&format!(", \"{}\": {}", name, agg_json(&ml::aggregate(&eps))));
        }
        row.push('}');
        if si > 0 {
            curve.push_str(",\n");
        }
        curve.push_str(&format!("    \"{}\": {}", slack, row));
    }

    // ---- learned policy -----------------------------------------------------------
    eprintln!("r2_13: imitation samples ...");
    let samples = ml::samples_of(&train, prefixes, 0x5231_3300);
    eprintln!("r2_13: {} samples", samples.len());
    let mut seed_records: Vec<String> = Vec::new();
    let mut curve_learned: Vec<String> = Vec::new();
    let mut params = 0usize;
    for &seed in seeds.iter() {
        let t = Instant::now();
        let mut net = Net::init(seed);
        params = net.parameters();
        let hist = ml::train(&mut net, &samples, epochs, lr, seed);
        let mut pol = ml::net_policy(&net);
        let eps: Vec<Episode> = suite.iter().map(|i| ml::rollout(i, &mut pol)).collect();
        // the learned policy on the budget curve
        let mut row = String::new();
        for (si, slack) in SLACKS.iter().enumerate() {
            let at: Vec<Instance> = test
                .iter()
                .map(|i| {
                    let mut j = i.clone();
                    let opt = meta::Instance::value(i)[i.initial().known as usize] as i32;
                    j.budget = (opt + slack).max(0) as u16;
                    j
                })
                .collect();
            let e: Vec<Episode> = at.iter().map(|i| ml::rollout(i, &mut pol)).collect();
            if si > 0 {
                row.push_str(", ");
            }
            row.push_str(&format!("\"{}\": {}", slack, agg_json(&ml::aggregate(&e))));
        }
        curve_learned.push(format!("    \"{}\": {{{}}}", seed, row));
        seed_records.push(format!(
            "      {{\"seed\": {}, \"final_loss\": {:.4}, \"eval\": {}}}",
            seed,
            hist.last().copied().unwrap_or(f64::NAN),
            system_json(&eps, &suite)
        ));
        eprintln!(
            "r2_13: seed {} done ({:.1} s) success {:.3}",
            seed,
            t.elapsed().as_secs_f64(),
            ml::aggregate(&eps).success_rate()
        );
    }
    sys_json.push_str(&format!(
        "    \"learned\": {{\"parameters\": {}, \"epochs\": {}, \"lr\": {}, \"train_samples\": {}, \
         \"features\": {}, \"hidden\": {}, \"seeds\": [\n{}\n    ]}}\n  }}",
        params,
        epochs,
        lr,
        samples.len(),
        ml::D_FEAT,
        ml::H,
        seed_records.join(",\n")
    ));

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"task\": \"R2-13\",\n");
    json.push_str(&format!("  \"generator_version\": {},\n", meta::M_VERSION));
    json.push_str(&format!("  \"generator_seed\": {},\n", meta::M_SEED));
    json.push_str(&format!("  \"instances\": {},\n", suite.len()));
    json.push_str(&format!("  \"splits\": {},\n", splits));
    json.push_str(&format!("  \"families\": {},\n", families));
    json.push_str(&format!("  \"split_digests\": {},\n", digests));
    json.push_str(&format!(
        "  \"costs\": {{\"check\": {}, \"decide\": {}, \"max_steps\": {}}},\n",
        meta::CHECK_COST,
        meta::DECIDE_COST,
        meta::MAX_STEPS
    ));
    json.push_str(&format!(
        "  \"test_instances\": {},\n  \"train_instances\": {},\n",
        test.len(),
        train.len()
    ));
    json.push_str(&format!("  \"systems\": {},\n", sys_json));
    json.push_str(&format!("  \"budget_curve\": {{\n{}\n  }},\n", curve));
    json.push_str(&format!(
        "  \"budget_curve_learned\": {{\n{}\n  }},\n",
        curve_learned.join(",\n")
    ));
    json.push_str(&format!(
        "  \"runtime_s\": {:.1}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");
    std::fs::write(&out_path, json).expect("write the results file");
    eprintln!("r2_13: wrote {} ({:.1} s)", out_path, t0.elapsed().as_secs_f64());
}

/// Unused-import guard.
pub fn _anchors(_: End) {}
