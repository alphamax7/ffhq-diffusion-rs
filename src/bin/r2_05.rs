//! R2-05 — the working-memory experiment: manifest, baselines, learned systems, ablations,
//! JSON results.
//!
//! ```text
//! cargo run --release --bin r2_05 -- [out.json]
//! ```

use std::time::Instant;

use ffhq_diffusion_rs::r2::wm::ans_text;
use ffhq_diffusion_rs::r2::wm_gen::{
    generate_manifest, mean, none_rate, relation_sets, split_counts, split_digest, Stream,
    SPLITS_W,
};
use ffhq_diffusion_rs::r2::wm_learn::{
    evaluate, rnn_policy, rule_tracker, train_rnn, train_window, window_policy, window_rule,
    Metrics,
};

const EPOCHS_DEFAULT: usize = 12;
const LR_DEFAULT: f64 = 0.01;
const SEEDS: [u64; 3] = [1, 2, 3];
const RNN_H_DEFAULT: usize = 64;
const WIN_W_DEFAULT: usize = 4;
const WIN_H_DEFAULT: usize = 64;

fn metrics_json(m: &Metrics) -> String {
    let ci = m.ci();
    let buckets = |b: &[ffhq_diffusion_rs::r2::wm_learn::Bucket]| -> String {
        b.iter()
            .map(|x| {
                format!(
                    "{{\"bucket\": \"{}\", \"n\": {}, \"correct\": {}, \"accuracy\": {:.4}}}",
                    x.label,
                    x.n,
                    x.correct,
                    if x.n == 0 {
                        0.0
                    } else {
                        x.correct as f64 / x.n as f64
                    }
                )
            })
            .collect::<Vec<String>>()
            .join(", ")
    };
    format!(
        "\"streams\": {}, \"queries\": {}, \"correct\": {}, \"accuracy\": {:.4}, \"ci_low\": {:.4}, \"ci_high\": {:.4}, \"sequence_accuracy\": {:.4}, \"streams_exact\": {}, \"by_delay\": [{}], \"by_depth\": [{}], \"by_type\": [{}], \"conflict\": {}, \"rename\": {}",
        m.streams,
        m.queries,
        m.correct,
        m.accuracy(),
        ci.0,
        ci.1,
        m.sequence_accuracy(),
        m.streams_exact,
        buckets(&m.by_delay),
        buckets(&m.by_depth),
        buckets(&m.by_type),
        format!(
            "{{\"n\": {}, \"correct\": {}, \"accuracy\": {:.4}}}",
            m.conflict.n,
            m.conflict.correct,
            if m.conflict.n == 0 {
                0.0
            } else {
                m.conflict.correct as f64 / m.conflict.n as f64
            }
        ),
        format!(
            "{{\"n\": {}, \"correct\": {}, \"accuracy\": {:.4}}}",
            m.rename.n,
            m.rename.correct,
            if m.rename.n == 0 {
                0.0
            } else {
                m.rename.correct as f64 / m.rename.n as f64
            }
        )
    )
}

fn list_of(m: &[Stream], s: &str) -> Vec<Stream> {
    m.iter().filter(|x| x.split == s).cloned().collect()
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_05_results.json".to_string());
    // optional overrides, for a learning-curve or sensitivity sweep: out epochs lr rnn_h win_w win_h
    let EPOCHS: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(EPOCHS_DEFAULT);
    let LR: f64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(LR_DEFAULT);
    let RNN_H: usize = args
        .get(4)
        .and_then(|s| s.parse().ok())
        .unwrap_or(RNN_H_DEFAULT);
    let WIN_W: usize = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(WIN_W_DEFAULT);
    let WIN_H: usize = args
        .get(6)
        .and_then(|s| s.parse().ok())
        .unwrap_or(WIN_H_DEFAULT);
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();

    let m = generate_manifest();
    println!("\n== manifest (explicit working memory, generator version 1) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let list = list_of(&m, &name);
        let d = split_digest(&list);
        let lens: Vec<usize> = list.iter().map(|s| s.events.len()).collect();
        let delays: Vec<usize> = list.iter().flat_map(|s| s.delays.clone()).collect();
        let depths: Vec<usize> = list.iter().flat_map(|s| s.depths.clone()).collect();
        let queries: usize = list.iter().map(|s| s.queries.len()).sum();
        let ren = list.iter().filter(|s| s.has_rename).count();
        let conf = list.iter().filter(|s| s.has_conflict).count();
        let none = none_rate(&list);
        let rsets = relation_sets(&list);
        let rs: Vec<String> = rsets
            .iter()
            .map(|v| {
                format!(
                    "[{}]",
                    v.iter()
                        .map(|x| x.to_string())
                        .collect::<Vec<String>>()
                        .join(",")
                )
            })
            .collect();
        println!(
            "  {name:<30} streams={n:<4} queries={queries:<5} len={:.1} delay={:.2} depth={:.2} rename={ren} conflict={conf} none={:.3} digest {d}",
            mean(&lens),
            mean(&delays),
            mean(&depths),
            none
        );
        split_json.push(format!(
            "{{\"split\": \"{name}\", \"streams\": {n}, \"queries\": {queries}, \"mean_len\": {:.3}, \"mean_delay\": {:.3}, \"mean_depth\": {:.3}, \"none_rate\": {:.4}, \"rename_streams\": {ren}, \"conflict_streams\": {conf}, \"relation_sets\": [{}], \"digest\": \"{d}\"}}",
            mean(&lens),
            mean(&delays),
            mean(&depths),
            none,
            rs.join(", ")
        ));
    }
    println!("  manifest built in {:.1} s", t0.elapsed().as_secs_f64());

    // a few hand-checkable streams
    println!("\n== sample streams ==");
    for s in m
        .iter()
        .filter(|s| s.split == "train")
        .take(2)
        .chain(m.iter().filter(|s| s.split == "paired").take(2))
    {
        println!("  {} :: {}", s.id, s.to_text_with_answers());
    }
    let mut sample_json: Vec<String> = Vec::new();
    for s in m
        .iter()
        .filter(|s| s.split == "train")
        .take(3)
        .chain(m.iter().filter(|s| s.split == "paired").take(2))
        .chain(m.iter().filter(|s| s.split == "delay_holdout").take(1))
    {
        sample_json.push(format!(
            "{{\"id\": \"{}\", \"split\": \"{}\", \"text\": \"{}\", \"answers\": [{}]}}",
            s.id,
            s.split,
            s.to_text_with_answers().replace('"', "'"),
            s.answers
                .iter()
                .map(|a| format!("\"{}\"", ans_text(*a)))
                .collect::<Vec<String>>()
                .join(", ")
        ));
    }

    // ------------------------------------------------------------ baselines ----
    println!("\n== baselines (rule based, no learning) ==");
    // the majority answer per query type, estimated on the train split only
    let mut counts = [[0usize; ffhq_diffusion_rs::r2::wm::N_ANS]; 2];
    for s in m.iter().filter(|x| x.split == "train") {
        for (k, &t) in s.queries.iter().enumerate() {
            let ty = if matches!(s.events[t], ffhq_diffusion_rs::r2::wm::Ev::QueryAttr { .. }) {
                0
            } else {
                1
            };
            counts[ty][s.answers[k]] += 1;
        }
    }
    let mut maj = [0usize; 2];
    for ty in 0..2 {
        for a in 0..ffhq_diffusion_rs::r2::wm::N_ANS {
            if counts[ty][a] > counts[ty][maj[ty]] {
                maj[ty] = a;
            }
        }
    }
    println!(
        "  majority answer (train): attr -> {}, rel -> {}",
        ans_text(maj[0]),
        ans_text(maj[1])
    );
    let mut base_rows: Vec<String> = Vec::new();
    for s in SPLITS_W {
        let list = list_of(&m, s);
        let rule = evaluate(&list, &|x: &Stream, t: usize| rule_tracker(x, t));
        let w1 = evaluate(&list, &|x: &Stream, t: usize| window_rule(x, t, 1));
        let w4 = evaluate(&list, &|x: &Stream, t: usize| window_rule(x, t, 4));
        let mj = evaluate(&list, &|x: &Stream, t: usize| {
            if matches!(x.events[t], ffhq_diffusion_rs::r2::wm::Ev::QueryAttr { .. }) {
                maj[0]
            } else {
                maj[1]
            }
        });
        println!(
            "  {s:<30} rule_tracker {:.1}%  window_rule(1) {:.1}%  window_rule(4) {:.1}%  majority {:.1}%",
            rule.accuracy() * 100.0,
            w1.accuracy() * 100.0,
            w4.accuracy() * 100.0,
            mj.accuracy() * 100.0
        );
        base_rows.push(format!(
            "{{\"policy\": \"majority_answer\", \"split\": \"{s}\", {}}}",
            metrics_json(&mj)
        ));
        base_rows.push(format!(
            "{{\"policy\": \"rule_based_state_tracker\", \"split\": \"{s}\", {}}}",
            metrics_json(&rule)
        ));
        base_rows.push(format!(
            "{{\"policy\": \"last_observation\", \"split\": \"{s}\", {}}}",
            metrics_json(&w1)
        ));
        base_rows.push(format!(
            "{{\"policy\": \"window_rule_w4\", \"split\": \"{s}\", {}}}",
            metrics_json(&w4)
        ));
    }

    // ------------------------------------------------------- learned systems ----
    let train_set = list_of(&m, "train");
    println!("\n== learned systems ==");
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        // recurrent
        let t = Instant::now();
        let (model, stats) = train_rnn(&train_set, RNN_H, EPOCHS, LR, seed);
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut rows: Vec<String> = Vec::new();
        for s in SPLITS_W {
            let list = list_of(&m, s);
            let pol = |x: &Stream, tt: usize| rnn_policy(&model, x, tt);
            let mm = evaluate(&list, &pol);
            println!(
                "  rnn seed {seed} {s:<30} acc {:.1}%  seq {:.1}%  ci [{:.1}, {:.1}]%",
                mm.accuracy() * 100.0,
                mm.sequence_accuracy() * 100.0,
                mm.ci().0 * 100.0,
                mm.ci().1 * 100.0
            );
            rows.push(format!(
                "{{\"split\": \"{s}\", {}}}",
                metrics_json(&mm)
            ));
        }
        let eval_seconds = te.elapsed().as_secs_f64();
        println!(
            "  rnn seed {seed}: H={RNN_H}, {} parameters ({} bytes), loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s",
            stats.parameters, model.bytes(), stats.initial_loss, stats.final_loss, train_seconds, eval_seconds
        );
        run_json.push(format!(
            "{{\"model\": \"rnn\", \"seed\": {seed}, \"hidden\": {RNN_H}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"train_queries\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"rows\": [{}]}}",
            stats.parameters, model.bytes(), stats.queries, stats.initial_loss, stats.final_loss, train_seconds, eval_seconds, rows.join(", ")
        ));

        // bounded window
        let t = Instant::now();
        let (wm, wstats) = train_window(&train_set, WIN_W, WIN_H, EPOCHS, LR, seed);
        let w_train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let mut wrows: Vec<String> = Vec::new();
        for s in SPLITS_W {
            let list = list_of(&m, s);
            let pol = |x: &Stream, tt: usize| window_policy(&wm, x, tt);
            let mm = evaluate(&list, &pol);
            println!(
                "  win seed {seed} {s:<30} acc {:.1}%  seq {:.1}%",
                mm.accuracy() * 100.0,
                mm.sequence_accuracy() * 100.0
            );
            wrows.push(format!(
                "{{\"split\": \"{s}\", {}}}",
                metrics_json(&mm)
            ));
        }
        let w_eval_seconds = te.elapsed().as_secs_f64();
        println!(
            "  win seed {seed}: W={WIN_W}, H={WIN_H}, {} parameters, loss {:.4} -> {:.4}, train {:.2} s, eval {:.2} s",
            wstats.parameters, wstats.initial_loss, wstats.final_loss, w_train_seconds, w_eval_seconds
        );
        run_json.push(format!(
            "{{\"model\": \"window\", \"seed\": {seed}, \"window\": {WIN_W}, \"hidden\": {WIN_H}, \"parameters\": {}, \"bytes\": {}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"train_queries\": {}, \"initial_loss\": {:.4}, \"final_loss\": {:.4}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"rows\": [{}]}}",
            wstats.parameters, wm.bytes(), wstats.queries, wstats.initial_loss, wstats.final_loss, w_train_seconds, w_eval_seconds, wrows.join(", ")
        ));
    }

    // ----------------------------------------------------------- ablations ----
    println!("\n== memory ablations (seed 1; split = val, delay_holdout, long_sequence_holdout) ==");
    let abl_splits = ["val", "delay_holdout", "long_sequence_holdout"];
    let mut abl_json: Vec<String> = Vec::new();
    for &h in [8usize, 24, 64].iter() {
        for seed in SEEDS {
            let (model, _) = train_rnn(&train_set, h, EPOCHS, LR, seed);
            let mut accs: Vec<String> = Vec::new();
            let mut acc_sum = 0.0;
            for s in abl_splits.iter() {
                let list = list_of(&m, s);
                let pol = |x: &Stream, tt: usize| rnn_policy(&model, x, tt);
                let mm = evaluate(&list, &pol);
                acc_sum += mm.accuracy();
                accs.push(format!(
                    "{{\"split\": \"{s}\", \"accuracy\": {:.4}, \"sequence_accuracy\": {:.4}}}",
                    mm.accuracy(),
                    mm.sequence_accuracy()
                ));
            }
            println!(
                "  rnn H={h:<3} seed {seed}  mean over the three splits {:.1}%",
                acc_sum / 3.0 * 100.0
            );
            abl_json.push(format!(
                "{{\"model\": \"rnn\", \"hidden\": {h}, \"seed\": {seed}, \"results\": [{}]}}",
                accs.join(", ")
            ));
        }
    }
    for &w in [1usize, 2, 4, 8].iter() {
        for seed in SEEDS {
            let (model, _) = train_window(&train_set, w, WIN_H, EPOCHS, LR, seed);
            let mut accs: Vec<String> = Vec::new();
            let mut acc_sum = 0.0;
            for s in abl_splits.iter() {
                let list = list_of(&m, s);
                let pol = |x: &Stream, tt: usize| window_policy(&model, x, tt);
                let mm = evaluate(&list, &pol);
                acc_sum += mm.accuracy();
                accs.push(format!(
                    "{{\"split\": \"{s}\", \"accuracy\": {:.4}, \"sequence_accuracy\": {:.4}}}",
                    mm.accuracy(),
                    mm.sequence_accuracy()
                ));
            }
            println!(
                "  window W={w:<3} seed {seed}  mean over the three splits {:.1}%",
                acc_sum / 3.0 * 100.0
            );
            abl_json.push(format!(
                "{{\"model\": \"window\", \"window\": {w}, \"seed\": {seed}, \"results\": [{}]}}",
                accs.join(", ")
            ));
        }
    }

    let mut json = String::from("{\n");
    json.push_str(&format!(
        "\"generator_version\": 1, \"seeds\": {:?}, \"epochs\": {EPOCHS}, \"lr\": {LR}, \"rnn_hidden\": {RNN_H}, \"window\": {WIN_W}, \"window_hidden\": {WIN_H},\n",
        SEEDS
    ));
    json.push_str(&format!("\"splits\": [{}],\n", split_json.join(", ")));
    json.push_str(&format!("\"samples\": [{}],\n", sample_json.join(", ")));
    json.push_str(&format!("\"baselines\": [{}],\n", base_rows.join(", ")));
    json.push_str(&format!("\"runs\": [{}],\n", run_json.join(", ")));
    json.push_str(&format!("\"ablations\": [{}],\n", abl_json.join(", ")));
    json.push_str(&format!(
        "\"total_seconds\": {:.3}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");
    std::fs::write(&out_path, &json).map_err(|e| format!("{out_path}: {e}"))?;
    println!("\nresults written to {out_path}");
    Ok(())
}
