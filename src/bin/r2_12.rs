//! R2-12 — uncertainty, calibration and selective reasoning: the experiment driver.
//!
//! ```text
//! cargo run --release --bin r2_12 -- [out.json] [epochs] [lr] [seeds] [head_epochs]
//! ```
//!
//! The benchmark is the frozen R2-12 suite (`r2::uncert`, 456 tasks over four R2 domains,
//! six strata and five status labels). The base model is the strongest R2-11 system
//! (`r209_hybrid`), unchanged; the learned variant is the confidence / status head of
//! `r2::uncert_learn` trained on the `train` split only. Every decision is scored by the
//! independent checker of `r2::uncert_check`.

use std::time::Instant;

use ffhq_diffusion_rs::r2::ics::IcsKey;
use ffhq_diffusion_rs::r2::ics_gen::Pool;
use ffhq_diffusion_rs::r2::uncert::{self, Domain, Status, ULabel, UTask};
use ffhq_diffusion_rs::r2::uncert_check::{Decision, Reason};
use ffhq_diffusion_rs::r2::uncert_eval::{self, Agg, Defects, Outcome, Rollout};
use ffhq_diffusion_rs::r2::uncert_learn::{self, Head, HeadSample};
use ffhq_diffusion_rs::r2::ics_learn;
use ffhq_diffusion_rs::r2::transfer::Net as R209Net;

const EPOCHS_DEFAULT: usize = 60;
const LR_DEFAULT: f64 = 0.05;
const HEAD_EPOCHS_DEFAULT: usize = 300;
const HEAD_LR: f64 = 0.01;

fn agg_json(a: &Agg) -> String {
    format!(
        "{{\"n\": {}, \"answered\": {}, \"correct\": {}, \"abstained\": {}, \"coverage\": {:.4}, \
         \"success_given_answered\": {:.4}, \"success_rate\": {:.4}, \"false_answer_rate\": {:.4}, \
         \"base_right\": {}, \"base_wrong\": {}, \"correct_abstention_rate\": {:.4}, \
         \"abstention_precision\": {:.4}, \"status_accuracy\": {:.4}}}",
        a.n,
        a.answered,
        a.correct,
        a.abstained,
        a.coverage(),
        a.success_given_answered(),
        a.success_rate(),
        a.false_answer_rate(),
        a.base_right,
        a.base_wrong,
        a.correct_abstention_rate(),
        a.abstention_precision(),
        a.status_accuracy()
    )
}

fn breakdown(outs: &[Outcome], key: &str) -> String {
    let mut names: Vec<String> = Vec::new();
    for o in outs.iter() {
        let v = match key {
            "domain" => o.domain.clone(),
            _ => o.stratum.clone(),
        };
        if !names.contains(&v) {
            names.push(v);
        }
    }
    let mut s = String::from("{");
    for (i, n) in names.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let sel: Vec<Outcome> = outs
            .iter()
            .filter(|o| {
                let v = match key {
                    "domain" => o.domain.clone(),
                    _ => o.stratum.clone(),
                };
                v == *n
            })
            .cloned()
            .collect();
        s.push_str(&format!("\"{}\": {}", n, agg_json(&uncert_eval::aggregate(&sel))));
    }
    s.push('}');
    s
}

fn calib_json(outs: &[Outcome]) -> String {
    let pairs: Vec<(f64, bool)> = outs.iter().map(|o| (o.conf, o.y_base)).collect();
    let b = uncert_eval::brier(&pairs);
    let e = uncert_eval::ece(&pairs, 10);
    let rc = uncert_eval::risk_coverage(&pairs);
    let pts: Vec<String> = rc
        .iter()
        .map(|(c, a)| format!("[{:.3}, {:.4}]", c, a))
        .collect();
    format!(
        "\"brier\": {:.4}, \"ece\": {:.4}, \"risk_coverage\": [{}]",
        b,
        e,
        pts.join(", ")
    )
}

fn system_json(outs: &[Outcome]) -> String {
    format!(
        "{{\"overall\": {}, \"by_domain\": {}, \"by_stratum\": {}, \"calibration\": {{{}}}}}",
        agg_json(&uncert_eval::aggregate(outs)),
        breakdown(outs, "domain"),
        breakdown(outs, "stratum"),
        calib_json(outs)
    )
}

/// The outcomes of one system on the test split.
struct Sys {
    name: String,
    outs: Vec<Outcome>,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_12_results.json".to_string());
    let epochs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(EPOCHS_DEFAULT);
    let lr: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(LR_DEFAULT);
    let seeds: Vec<u64> = args
        .get(4)
        .map(|s| {
            s.split(',')
                .filter_map(|x| x.trim().parse::<u64>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![1, 2, 3]);
    let head_epochs: usize = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(HEAD_EPOCHS_DEFAULT);

    let t0 = Instant::now();
    eprintln!("r2_12: building the instance pools ...");
    let pool = Pool::build();
    eprintln!("r2_12: pool in {:.1} s", t0.elapsed().as_secs_f64());
    eprintln!("r2_12: generating the benchmark ...");
    let bench = uncert::generate_all(&pool);
    eprintln!(
        "r2_12: {} tasks in {:.1} s",
        bench.len(),
        t0.elapsed().as_secs_f64()
    );

    let idx = |split: &str| -> Vec<usize> {
        bench
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| t.split == split)
            .map(|(i, _)| i)
            .collect()
    };
    let tr_idx = idx("train");
    let va_idx = idx("val");
    let te_idx = idx("test");
    eprintln!(
        "r2_12: splits train {} val {} test {}",
        tr_idx.len(),
        va_idx.len(),
        te_idx.len()
    );

    // ---- benchmark description -------------------------------------------------
    let mut cells = String::from("{");
    for (i, (s, d, n)) in uncert::cell_counts(&bench).iter().enumerate() {
        if i > 0 {
            cells.push_str(", ");
        }
        cells.push_str(&format!("\"{}|{}\": {}", s, d, n));
    }
    cells.push('}');
    let mut statuses = String::from("{");
    for (i, (s, n)) in uncert::status_counts(&bench).iter().enumerate() {
        if i > 0 {
            statuses.push_str(", ");
        }
        statuses.push_str(&format!("\"{}\": {}", s, n));
    }
    statuses.push('}');
    let mut digests = String::from("{");
    for (i, s) in ["train", "val", "test"].iter().enumerate() {
        if i > 0 {
            digests.push_str(", ");
        }
        digests.push_str(&format!(
            "\"{}\": \"{}\"",
            s,
            uncert::split_digest(&bench, s)
        ));
    }
    digests.push('}');
    let mut bounds = String::from("{");
    for (i, d) in uncert::ALL_DOMAINS.iter().enumerate() {
        if i > 0 {
            bounds.push_str(", ");
        }
        bounds.push_str(&format!("\"{}\": {}", d.name(), d.bound()));
    }
    bounds.push('}');

    let mut systems: Vec<Sys> = Vec::new();

    // ---- exact reference --------------------------------------------------------
    eprintln!("r2_12: exact ...");
    let t = Instant::now();
    let exact_rollouts: Vec<Rollout> = te_idx
        .iter()
        .map(|&i| uncert_eval::rollout_exact(&bench[i].0.to_ics()))
        .collect();
    let exact_outs: Vec<Outcome> = te_idx
        .iter()
        .zip(exact_rollouts.iter())
        .map(|(&i, r)| {
            let (task, label) = &bench[i];
            let d = uncert_eval::decide_always(r);
            uncert_eval::make_outcome(task, label, r, r.conf, d)
        })
        .collect();
    systems.push(Sys {
        name: "exact".to_string(),
        outs: exact_outs.clone(),
    });
    eprintln!("r2_12: exact done ({:.1} s)", t.elapsed().as_secs_f64());

    // ---- heuristic confidence ---------------------------------------------------
    eprintln!("r2_12: heuristic_conf ...");
    let heur_outs: Vec<Outcome> = te_idx
        .iter()
        .map(|&i| {
            let (task, label) = &bench[i];
            let ics = task.to_ics();
            let r = uncert_eval::rollout(&ics, |_t, _w, c, _s| {
                (ics_learn::heuristic_policy(_t, _w, c, _s), 1.0)
            });
            let df: Defects = uncert_eval::defects(task);
            let conf = uncert_eval::heuristic_conf(task, &r, &df);
            let d = uncert_eval::decide_heuristic(task, &r, &df);
            uncert_eval::make_outcome(task, label, &r, conf, d)
        })
        .collect();
    systems.push(Sys {
        name: "heuristic_conf".to_string(),
        outs: heur_outs.clone(),
    });

    // ---- oracle selector (uses the labels: a ceiling, not a system) -------------
    let oracle_outs: Vec<Outcome> = te_idx
        .iter()
        .zip(exact_rollouts.iter())
        .map(|(&i, r)| {
            let (task, label) = &bench[i];
            let d = uncert_eval::decide_always(r);
            let mut o = uncert_eval::make_outcome(task, label, r, r.conf, d.clone());
            // the oracle abstains exactly when the answer is not valid
            if !o.correct {
                o.decision = Decision::Abstain(Reason::LowConfidence);
                o.answered = false;
                o.correct = false;
                o.status_pred = Status::Solved;
            }
            o
        })
        .collect();
    systems.push(Sys {
        name: "oracle_selector".to_string(),
        outs: oracle_outs,
    });

    // ---- learned systems --------------------------------------------------------
    let mut seed_records: Vec<String> = Vec::new();

    for &seed in seeds.iter() {
        eprintln!("r2_12: r209_hybrid seed {} ...", seed);
        let t = Instant::now();
        let rnet: R209Net = ics_learn::train_r209(&pool, epochs, lr, seed);
        let rparams = rnet.parameters();

        let run = |idxs: &[usize]| -> Vec<Rollout> {
            let mut pol = uncert_eval::r209_policy_conf(&rnet);
            idxs.iter()
                .map(|&i| uncert_eval::rollout(&bench[i].0.to_ics(), &mut pol))
                .collect()
        };
        let rt_train = run(&tr_idx);
        let rt_val = run(&va_idx);
        let rt_test = run(&te_idx);

        // always answer
        let always: Vec<Outcome> = te_idx
            .iter()
            .zip(rt_test.iter())
            .map(|(&i, r)| {
                let (task, label) = &bench[i];
                let d = uncert_eval::decide_always(r);
                uncert_eval::make_outcome(task, label, r, r.conf, d)
            })
            .collect();

        // the oracle selector of this seed: abstain exactly when the base answer is wrong
        // (uses the test labels: a ceiling, not a system)
        let oracle_seed: Vec<Outcome> = always
            .iter()
            .map(|o| {
                let mut c = o.clone();
                if !o.correct {
                    c.decision = Decision::Abstain(Reason::LowConfidence);
                    c.answered = false;
                    c.correct = false;
                    c.status_pred = Status::Solved;
                }
                c
            })
            .collect();

        // fixed threshold: tau chosen on val to maximise overall success
        let val_pairs: Vec<(Rollout, bool, Option<i64>)> = va_idx
            .iter()
            .zip(rt_val.iter())
            .map(|(&i, r)| {
                let (_, label) = &bench[i];
                let ok = match r.answer {
                    Some(a) => label.valid.contains(&a),
                    None => false,
                };
                (r.clone(), ok, r.answer)
            })
            .collect();
        let tau_fixed = uncert_eval::best_threshold(&val_pairs);
        let fixed: Vec<Outcome> = te_idx
            .iter()
            .zip(rt_test.iter())
            .map(|(&i, r)| {
                let (task, label) = &bench[i];
                let d = uncert_eval::decide_threshold(r, tau_fixed);
                uncert_eval::make_outcome(task, label, r, r.conf, d)
            })
            .collect();

        // the head: trained on the train split only
        let samples: Vec<HeadSample> = tr_idx
            .iter()
            .zip(rt_train.iter())
            .map(|(&i, r)| {
                let (task, label) = &bench[i];
                let df = uncert_eval::defects(task);
                let y = match r.answer {
                    Some(a) => label.valid.contains(&a) as u8 as f64,
                    None => 0.0,
                };
                HeadSample {
                    x: uncert_learn::features(task, r, &df),
                    status: label.status.id(),
                    y,
                }
            })
            .collect();
        let mut head = Head::init(seed);
        let hparams = head.parameters();
        let hist = uncert_learn::train(&mut head, &samples, head_epochs, HEAD_LR, seed);

        let head_pred = |i: usize, r: &Rollout| -> (Status, f64) {
            let (task, _) = &bench[i];
            let df = uncert_eval::defects(task);
            let x = uncert_learn::features(task, r, &df);
            (head.status_argmax(&x), head.p_correct(&x))
        };

        // tau for the learned decision: chosen on val
        let val_pc: Vec<(usize, f64, bool)> = va_idx
            .iter()
            .zip(rt_val.iter())
            .map(|(&i, r)| {
                let (task, label) = &bench[i];
                let df = uncert_eval::defects(task);
                let x = uncert_learn::features(task, r, &df);
                let ok = match r.answer {
                    Some(a) => label.valid.contains(&a),
                    None => false,
                };
                (i, head.p_correct(&x), ok)
            })
            .collect();
        let mut tau_head = 0.5f64;
        let mut best_s = -1.0f64;
        for k in (0..=100).rev() {
            let tau = k as f64 / 100.0;
            let mut ok = 0usize;
            for (i, p, _) in val_pc.iter() {
                let (task, label) = &bench[*i];
                let r = &rt_val[va_idx.iter().position(|x| x == i).unwrap()];
                let (sp, _) = head_pred(*i, r);
                let d = uncert_eval::decide_with_status(task, r, sp, *p, tau);
                if uncert_check_ok(label, &d) {
                    ok += 1;
                }
            }
            let s = ok as f64 / val_pc.len().max(1) as f64;
            if s > best_s {
                best_s = s;
                tau_head = tau;
            }
        }

        let learned: Vec<Outcome> = te_idx
            .iter()
            .zip(rt_test.iter())
            .map(|(&i, r)| {
                let (task, label) = &bench[i];
                let (sp, p) = head_pred(i, r);
                let d = uncert_eval::decide_with_status(task, r, sp, p, tau_head);
                let mut o = uncert_eval::make_outcome(task, label, r, p, d);
                // the reported status of the learned variant is the head's own prediction
                o.status_pred = sp;
                o
            })
            .collect();

        seed_records.push(format!(
            "{{\"seed\": {}, \"r209_parameters\": {}, \"head_parameters\": {}, \
             \"head_final_loss\": {:.4}, \"tau_fixed\": {:.6}, \"tau_head\": {:.4}, \
             \"always_answer\": {}, \"fixed_threshold\": {}, \"learned_selective\": {}, \"oracle_selector\": {}}}",
            seed,
            rparams,
            hparams,
            hist.last().copied().unwrap_or(f64::NAN),
            tau_fixed,
            tau_head,
            system_json(&always),
            system_json(&fixed),
            system_json(&learned),
            system_json(&oracle_seed)
        ));
        eprintln!("r2_12: seed {} done ({:.1} s)", seed, t.elapsed().as_secs_f64());
    }

    // ---- JSON --------------------------------------------------------------------
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"task\": \"R2-12\",\n");
    json.push_str(&format!("  \"generator_version\": {},\n", uncert::U_VERSION));
    json.push_str(&format!("  \"generator_seed\": {},\n", uncert::U_SEED));
    json.push_str(&format!("  \"tasks\": {},\n", bench.len()));
    json.push_str(&format!("  \"statuses\": {},\n", statuses));
    json.push_str(&format!("  \"cells\": {},\n", cells));
    json.push_str(&format!("  \"bounds\": {},\n", bounds));
    json.push_str(&format!("  \"split_digests\": {},\n", digests));
    json.push_str(&format!(
        "  \"splits\": {{\"train\": {}, \"val\": {}, \"test\": {}}},\n",
        tr_idx.len(),
        va_idx.len(),
        te_idx.len()
    ));
    json.push_str(&format!(
        "  \"head\": {{\"features\": {}, \"hidden\": {}, \"epochs\": {}, \"lr\": {}}},\n",
        uncert_learn::D_FEAT,
        uncert_learn::H,
        head_epochs,
        HEAD_LR
    ));
    json.push_str("  \"systems\": {\n");
    for s in systems.iter() {
        json.push_str(&format!("    \"{}\": {},\n", s.name, system_json(&s.outs)));
    }
    json.push_str(&format!(
        "    \"learned_seeds\": [\n      {}\n    ]\n",
        seed_records.join(",\n      ")
    ));
    json.push_str("  },\n");
    json.push_str(&format!(
        "  \"runtime_s\": {:.1}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");
    std::fs::write(&out_path, json).expect("write the results file");
    eprintln!("r2_12: wrote {} ({:.1} s)", out_path, t0.elapsed().as_secs_f64());
}

/// Whether a decision is correct for a label (the checker, without an Outcome).
fn uncert_check_ok(label: &ULabel, d: &Decision) -> bool {
    ffhq_diffusion_rs::r2::uncert_check::check(label, d).correct
}

/// Keep the domain / task imports used.
pub fn _anchors(_t: &UTask, _d: Domain) {}
