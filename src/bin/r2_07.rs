//! R2-07 — the causal and counterfactual experiment: manifest, baselines, learned models,
//! JSON results.
//!
//! ```text
//! cargo run --release --bin r2_07 -- [out.json] [epochs] [lr] [seeds]
//! ```
//!
//! Two learned variants are trained on the same split and with the same architecture:
//! **direct** (answer head only) and **aux** (answer head plus the auxiliary head that
//! predicts `P(X_i = 1 | context)` for every variable — the explicit intermediate
//! reasoning quantity).

use std::time::Instant;

use ffhq_diffusion_rs::r2::cf::KINDS;
use ffhq_diffusion_rs::r2::cf_gen::{
    class_counts, generate_manifest, kind_counts, majority_class, split_counts, split_digest,
    Instance, MATCHED, SPLITS,
};
use ffhq_diffusion_rs::r2::cf_learn::{
    ece, encode, evaluate, expected_class, local_heuristic, marginal_baseline, train_aux, wilson,
    Gnn, Score,
};

const EPOCHS_DEFAULT: usize = 120;
const LR_DEFAULT: f64 = 0.02;
const AUX_WEIGHT: f64 = 1.0;

fn score_json(s: &Score) -> String {
    let (lo, hi) = wilson(s.exact, s.n);
    let (vlo, vhi) = wilson(s.value_ok, s.value_n);
    format!(
        "\"n\": {}, \"exact\": {}, \"exact_rate\": {:.4}, \"exact_ci\": [{:.4}, {:.4}], \
         \"value_ok\": {}, \"value_n\": {}, \"value_rate\": {:.4}, \"value_ci\": [{:.4}, {:.4}], \
         \"brier\": {:.5}",
        s.n,
        s.exact,
        s.exact_rate(),
        lo,
        hi,
        s.value_ok,
        s.value_n,
        s.value_rate(),
        vlo,
        vhi,
        s.brier()
    )
}

fn of_split<'a>(m: &'a [Instance], split: &str) -> Vec<&'a Instance> {
    m.iter().filter(|i| i.split == split).collect()
}

fn refs(v: &[&Instance]) -> Vec<Instance> {
    v.iter().map(|x| (*x).clone()).collect()
}

fn by_kind<F: Fn(&Instance) -> (usize, f64)>(
    m: &[Instance],
    split: &str,
    f: &F,
) -> Vec<(String, Score)> {
    KINDS
        .iter()
        .map(|k| {
            let sel: Vec<Instance> = m
                .iter()
                .filter(|i| i.split == split && i.query.kind == *k)
                .cloned()
                .collect();
            (k.name().to_string(), evaluate(&sel, |i| f(i)))
        })
        .collect()
}

fn kind_rate_json(v: &[(String, Score)]) -> String {
    let rows: Vec<String> = v
        .iter()
        .filter(|(_, s)| s.n > 0)
        .map(|(k, s)| {
            format!(
                "\"{}\": {{\"n\": {}, \"exact\": {}, \"exact_rate\": {:.4}, \"value_rate\": {:.4}}}",
                k,
                s.n,
                s.exact,
                s.exact_rate(),
                s.value_rate()
            )
        })
        .collect();
    format!("{{{}}}", rows.join(", "))
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_07_results.json".to_string());
    let epochs: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(EPOCHS_DEFAULT);
    let lr: f64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(LR_DEFAULT);
    let seeds: Vec<u64> = match args.get(4) {
        Some(s) => s.split(',').filter_map(|x| x.parse().ok()).collect(),
        None => vec![1, 2, 3],
    };
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m = generate_manifest();
    let mut all_splits: Vec<String> = SPLITS.iter().map(|s| s.to_string()).collect();
    all_splits.push(MATCHED.to_string());

    println!("\n== manifest (causal models and queries, generator version 1) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let list = of_split(&m, &name);
        let digest = split_digest(&m, &name);
        let kinds = kind_counts(&m, &name);
        let hist = class_counts(&m, &name);
        let mean_n = list.iter().map(|i| i.n() as f64).sum::<f64>() / n.max(1) as f64;
        let mean_e = list.iter().map(|i| i.edges() as f64).sum::<f64>() / n.max(1) as f64;
        let max_d = list.iter().map(|i| i.depth()).max().unwrap_or(0);
        println!(
            "  {:18} n={:5} digest={} mean_vars={:.2} mean_edges={:.2} max_depth={} kinds={:?}",
            name,
            n,
            digest,
            mean_n,
            mean_e,
            max_d,
            kinds
                .iter()
                .map(|(k, c)| format!("{}:{}", k, c))
                .collect::<Vec<_>>()
        );
        split_json.push(format!(
            "{{\"name\": \"{}\", \"n\": {}, \"digest\": \"{}\", \"mean_vars\": {:.3}, \
             \"mean_edges\": {:.3}, \"max_depth\": {}, \"kinds\": {{{}}}, \"answer_classes\": [{}]}}",
            name,
            n,
            digest,
            mean_n,
            mean_e,
            max_d,
            kinds
                .iter()
                .map(|(k, c)| format!("\"{}\": {}", k, c))
                .collect::<Vec<_>>()
                .join(", "),
            hist.iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    let prior = majority_class(&m, "train");
    println!(
        "\n  majority answer class on train: {} (P = {:.4})",
        prior,
        prior as f64 / 16.0
    );

    // ---- baselines
    let f_prior = |_: &Instance| (prior, prior as f64 / 16.0);
    let f_marginal = |i: &Instance| marginal_baseline(&i.scm, &i.query);
    let f_local = |i: &Instance| local_heuristic(&i.scm, &i.query);
    let f_oracle = |i: &Instance| (i.class, i.answer.p());

    println!("\n== baselines (exact answer-class accuracy) ==");
    let mut base_json: Vec<String> = Vec::new();
    let mut kind_json: Vec<String> = Vec::new();
    for sp in &all_splits {
        let list = refs(&of_split(&m, sp));
        if list.is_empty() {
            continue;
        }
        let s_prior = evaluate(&list, f_prior);
        let s_marg = evaluate(&list, f_marginal);
        let s_loc = evaluate(&list, f_local);
        let s_orc = evaluate(&list, f_oracle);
        println!(
            "  {:18} prior {:.3}  marginal {:.3}  local {:.3}  oracle {:.3}",
            sp,
            s_prior.exact_rate(),
            s_marg.exact_rate(),
            s_loc.exact_rate(),
            s_orc.exact_rate()
        );
        base_json.push(format!(
            "\"{}\": {{\"prior\": {{{}}}, \"marginal_only\": {{{}}}, \"local_heuristic\": {{{}}}, \"oracle\": {{{}}}}}",
            sp,
            score_json(&s_prior),
            score_json(&s_marg),
            score_json(&s_loc),
            score_json(&s_orc)
        ));
        kind_json.push(format!(
            "\"{}\": {{\"local_heuristic\": {}, \"marginal_only\": {}, \"prior\": {}, \"oracle\": {}}}",
            sp,
            kind_rate_json(&by_kind(&m, sp, &f_local)),
            kind_rate_json(&by_kind(&m, sp, &f_marginal)),
            kind_rate_json(&by_kind(&m, sp, &f_prior)),
            kind_rate_json(&by_kind(&m, sp, &f_oracle)),
        ));
    }

    // ---- learned models
    let train_insts: Vec<Instance> = m.iter().filter(|i| i.split == "train").cloned().collect();
    println!(
        "\n== learned model: message-passing encoder, {} train instances, {} epochs, lr {}, seeds {:?} ==",
        train_insts.len(),
        epochs,
        lr,
        seeds
    );
    let variants: [(&str, f64); 2] = [("direct", 0.0), ("aux", AUX_WEIGHT)];
    let mut variants_json: Vec<String> = Vec::new();
    for (vname, w_aux) in variants {
        println!("\n  -- variant {} (aux weight {})", vname, w_aux);
        let mut learned_json: Vec<String> = Vec::new();
        let mut calib_json: Vec<String> = Vec::new();
        let mut per_seed_rates: Vec<Vec<(String, f64)>> = Vec::new();
        let mut per_seed_kind: Vec<Vec<(String, Vec<(String, f64)>)>> = Vec::new();
        let mut models: Vec<Gnn> = Vec::new();
        for &seed in &seeds {
            let (model, hist) = train_aux(&train_insts, epochs, lr, seed, w_aux);
            println!(
                "    seed {}: parameters {}, loss {:.4} -> {:.4}",
                seed,
                model.parameters(),
                hist.first().cloned().unwrap_or(0.0),
                hist.last().cloned().unwrap_or(0.0)
            );
            let mut splits_json: Vec<String> = Vec::new();
            let mut kinds_json: Vec<String> = Vec::new();
            let mut rates: Vec<(String, f64)> = Vec::new();
            let mut kinds_rates: Vec<(String, Vec<(String, f64)>)> = Vec::new();
            for sp in &all_splits {
                let list = refs(&of_split(&m, sp));
                if list.is_empty() {
                    continue;
                }
                let s = evaluate(&list, |i| {
                    let e = encode(&i.scm, &i.query);
                    let (c, p) = model.predict(&e);
                    (c, expected_class(&p))
                });
                println!(
                    "      {:18} exact {:.3}  value {:.3}  brier {:.4}",
                    sp,
                    s.exact_rate(),
                    s.value_rate(),
                    s.brier()
                );
                rates.push((sp.clone(), s.exact_rate()));
                splits_json.push(format!("\"{}\": {{{}}}", sp, score_json(&s)));
                let bk = by_kind(&m, sp, &|i: &Instance| {
                    let e = encode(&i.scm, &i.query);
                    let (c, p) = model.predict(&e);
                    (c, expected_class(&p))
                });
                kinds_rates.push((
                    sp.clone(),
                    bk.iter().map(|(k, sc)| (k.clone(), sc.exact_rate())).collect(),
                ));
                kinds_json.push(format!("\"{}\": {}", sp, kind_rate_json(&bk)));
                let pairs: Vec<(f64, f64)> = list
                    .iter()
                    .map(|i| {
                        let e = encode(&i.scm, &i.query);
                        let (_, p) = model.predict(&e);
                        (expected_class(&p), i.answer.p())
                    })
                    .collect();
                let e = ece(&pairs, 10);
                calib_json.push(format!(
                    "{{\"seed\": {}, \"split\": \"{}\", \"ece_10\": {:.4}, \"brier\": {:.4}}}",
                    seed,
                    sp,
                    e,
                    s.brier()
                ));
            }
            // auxiliary head diagnostic: mean absolute error of P(X_i = 1 | context)
            let mut mae = 0.0;
            let mut cnt = 0usize;
            for sp in ["val", "test"].iter() {
                for i in of_split(&m, sp) {
                    let e = encode(&i.scm, &i.query);
                    let (_, h1, h2) = model.forward(&e);
                    let _ = h1;
                    let q = model.node_probs(&h2);
                    for v in 0..i.n() {
                        mae += (q[v] - i.node_p[v]).abs();
                        cnt += 1;
                    }
                }
            }
            let mae = if cnt > 0 { mae / cnt as f64 } else { 0.0 };
            per_seed_rates.push(rates);
            per_seed_kind.push(kinds_rates);
            models.push(model.clone());
            learned_json.push(format!(
                "{{\"seed\": {}, \"epochs\": {}, \"lr\": {}, \"parameters\": {}, \"loss_first\": {:.5}, \
                 \"loss_last\": {:.5}, \"node_marginal_mae\": {:.4}, \"splits\": {{{}}}, \"by_kind\": {{{}}}}}",
                seed,
                epochs,
                lr,
                model.parameters(),
                hist.first().cloned().unwrap_or(0.0),
                hist.last().cloned().unwrap_or(0.0),
                mae,
                splits_json.join(", "),
                kinds_json.join(", ")
            ));
        }
        let mut summary_json: Vec<String> = Vec::new();
        for (si, sp) in all_splits.iter().enumerate() {
            let vals: Vec<f64> = per_seed_rates.iter().map(|r| r[si].1).collect();
            if vals.is_empty() {
                continue;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            summary_json.push(format!(
                "\"{}\": {{\"exact_rate_mean\": {:.4}, \"min\": {:.4}, \"max\": {:.4}}}",
                sp, mean, lo, hi
            ));
            println!("    summary {:18} mean {:.3} range [{:.3}, {:.3}]", sp, mean, lo, hi);
        }
        let mut kind_summary: Vec<String> = Vec::new();
        for sp in &all_splits {
            let mut rows: Vec<String> = Vec::new();
            for (ki, k) in KINDS.iter().enumerate() {
                let mut vals: Vec<f64> = Vec::new();
                for s in &per_seed_kind {
                    if let Some(entry) = s.iter().find(|(n, _)| n == sp) {
                        vals.push(entry.1[ki].1);
                    }
                }
                if vals.is_empty() {
                    continue;
                }
                let mean = vals.iter().sum::<f64>() / vals.len() as f64;
                rows.push(format!(
                    "\"{}\": {{\"mean\": {:.4}, \"min\": {:.4}, \"max\": {:.4}}}",
                    k.name(),
                    mean,
                    vals.iter().cloned().fold(f64::INFINITY, f64::min),
                    vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
                ));
            }
            if !rows.is_empty() {
                kind_summary.push(format!("\"{}\": {{{}}}", sp, rows.join(", ")));
            }
        }
        // strata on val and test, averaged over seeds
        let mut strata_json: Vec<String> = Vec::new();
        for sp in ["val", "test"].iter() {
            let list = refs(&of_split(&m, sp));
            let axes: [(&str, fn(&Instance) -> usize); 3] = [
                ("vars", |i: &Instance| i.n()),
                ("edges", |i: &Instance| i.edges()),
                ("depth", |i: &Instance| i.depth()),
            ];
            for (label, f) in axes {
                let mut keys: Vec<usize> = list.iter().map(f).collect();
                keys.sort_unstable();
                keys.dedup();
                for k in keys {
                    let sub: Vec<Instance> = list.iter().filter(|i| f(i) == k).cloned().collect();
                    let loc = evaluate(&sub, f_local);
                    let marg = evaluate(&sub, f_marginal);
                    let mut acc = 0.0;
                    for model in &models {
                        let s = evaluate(&sub, |i| {
                            let e = encode(&i.scm, &i.query);
                            let (c, p) = model.predict(&e);
                            (c, expected_class(&p))
                        });
                        acc += s.exact_rate();
                    }
                    let learned = acc / models.len().max(1) as f64;
                    strata_json.push(format!(
                        "{{\"split\": \"{}\", \"axis\": \"{}\", \"value\": {}, \"n\": {}, \
                         \"local_heuristic\": {:.4}, \"marginal_only\": {:.4}, \"learned\": {:.4}}}",
                        sp,
                        label,
                        k,
                        sub.len(),
                        loc.exact_rate(),
                        marg.exact_rate(),
                        learned
                    ));
                }
            }
        }
        variants_json.push(format!(
            "\"{}\": {{\"aux_weight\": {}, \"per_seed\": [{}], \"summary\": {{{}}}, \
             \"by_kind_summary\": {{{}}}, \"calibration\": [{}], \"strata\": [{}]}}",
            vname,
            w_aux,
            learned_json.join(", "),
            summary_json.join(", "),
            kind_summary.join(", "),
            calib_json.join(", "),
            strata_json.join(", ")
        ));
    }

    let json = format!(
        "{{\n  \"task\": \"R2-07\",\n  \"generator_version\": 1,\n  \"seeds\": {:?},\n  \
         \"epochs\": {},\n  \"lr\": {},\n  \"train_majority_class\": {},\n  \
         \"splits\": [{}],\n  \"baselines\": {{{}}},\n  \"by_kind_baselines\": {{{}}},\n  \
         \"learned\": {{{}}}\n}}\n",
        seeds,
        epochs,
        lr,
        prior,
        split_json.join(", "),
        base_json.join(", "),
        kind_json.join(", "),
        variants_json.join(", ")
    );
    std::fs::write(&out_path, json).map_err(|e| format!("write {}: {}", out_path, e))?;
    println!(
        "\nwrote {} ({:.1} s elapsed)",
        out_path,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
