//! R2-10 — the integrated composition suite experiment.
//!
//! ```text
//! cargo run --release --bin r2_10 -- [out.json] [epochs] [lr] [seeds]
//! ```
//!
//! Systems, all evaluated on the same frozen suite and the same step budget:
//!
//! | system | what it is |
//! | --- | --- |
//! | `exact` | the exact reference solver (ceiling) |
//! | `heuristic` | the hand-written per-kind rule |
//! | `random` | a uniform choice over the first ready stage's candidates |
//! | `r209_hybrid` | the R2-09 shared network on `algo`/`proof`/`algebra` stages, the heuristic elsewhere |
//! | `ics_net` | the integrated model, trained by imitation on the `train` split |
//!
//! Every submission is scored by the independent composite checker
//! (`r2::ics_check::check`): an accepted submission means every operation was legal,
//! every stage trace was accepted by that domain's own checker and the final answer
//! equals the reference's.

use std::time::Instant;

use ffhq_diffusion_rs::r2::ics::{IcsKey, IcsTask};
use ffhq_diffusion_rs::r2::ics_gen;
use ffhq_diffusion_rs::r2::ics_learn::{self, Metrics, Net};
use ffhq_diffusion_rs::r2::transfer::Net as R209Net;

const EPOCHS_DEFAULT: usize = 60;
const LR_DEFAULT: f64 = 0.05;

fn metrics_json(m: &Metrics) -> String {
    let (lo, hi) = ics_learn::wilson(m.success, m.n);
    format!(
        "{{\"n\": {}, \"success\": {}, \"success_rate\": {:.4}, \"success_ci\": [{:.4}, {:.4}], \
         \"finished\": {}, \"answer_ok\": {}, \"stages_ok\": {}, \"stages_total\": {}, \
         \"stage_rate\": {:.4}, \"steps\": {}, \"legal_steps\": {}, \"validity\": {:.4}}}",
        m.n,
        m.success,
        m.success_rate(),
        lo,
        hi,
        m.finished,
        m.answer_ok,
        m.stages_ok,
        m.stages_total,
        m.stage_rate(),
        m.steps,
        m.legal_steps,
        m.validity()
    )
}

fn slice<'a>(suite: &'a [(IcsTask, IcsKey)], split: &str) -> Vec<(IcsTask, IcsKey)> {
    suite
        .iter()
        .filter(|(t, _)| t.split == split)
        .map(|(t, k)| (t.clone(), k.clone()))
        .collect()
}

fn family_slice<'a>(suite: &'a [(IcsTask, IcsKey)], family: &str) -> Vec<(IcsTask, IcsKey)> {
    suite
        .iter()
        .filter(|(t, _)| t.family == family)
        .map(|(t, k)| (t.clone(), k.clone()))
        .collect()
}

fn combine(ms: &[Metrics]) -> Metrics {
    let mut out = Metrics::default();
    for m in ms.iter() {
        out.n += m.n;
        out.success += m.success;
        out.finished += m.finished;
        out.answer_ok += m.answer_ok;
        out.stages_ok += m.stages_ok;
        out.stages_total += m.stages_total;
        out.steps += m.steps;
        out.legal_steps += m.legal_steps;
    }
    out
}

/// Evaluate a policy on every split and every family of the suite.
fn eval_suite<F: FnMut(&IcsTask, &ffhq_diffusion_rs::r2::ics::World, &[ffhq_diffusion_rs::r2::ics::Cand], usize) -> usize>(
    suite: &[(IcsTask, IcsKey)],
    mut policy: F,
) -> String {
    let mut overall = Metrics::default();
    let mut by_split = String::from("{");
    for (i, s) in ics_gen::SPLITS.iter().enumerate() {
        let part = slice(suite, s);
        if part.is_empty() {
            continue;
        }
        let m = ics_learn::evaluate(&part, &mut policy);
        overall = combine(&[overall, m]);
        if i > 0 && !by_split.ends_with('{') {
            by_split.push(',');
        }
        by_split.push_str(&format!("\"{}\": {}", s, metrics_json(&m)));
    }
    by_split.push('}');
    let mut by_family = String::from("{");
    for (i, f) in ics_gen::FAMILIES.iter().enumerate() {
        let part = family_slice(suite, f);
        if part.is_empty() {
            continue;
        }
        let m = ics_learn::evaluate(&part, &mut policy);
        if i > 0 && !by_family.ends_with('{') {
            by_family.push(',');
        }
        by_family.push_str(&format!("\"{}\": {}", f, metrics_json(&m)));
    }
    by_family.push('}');
    format!(
        "{{\"overall\": {}, \"by_split\": {}, \"by_family\": {}}}",
        metrics_json(&overall),
        by_split,
        by_family
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_10_results.json".to_string());
    let epochs: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(EPOCHS_DEFAULT);
    let lr: f64 = args
        .get(3)
        .and_then(|s| s.parse().ok())
        .unwrap_or(LR_DEFAULT);
    let seeds: Vec<u64> = args
        .get(4)
        .map(|s| {
            s.split(',')
                .filter_map(|x| x.trim().parse::<u64>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![1, 2, 3]);

    let t0 = Instant::now();
    eprintln!("r2_10: building the instance pools ...");
    let pool = ics_gen::Pool::build();
    eprintln!(
        "r2_10: pools proof={} alg={} rep={} ({:.1} s)",
        pool.proof.len(),
        pool.alg.len(),
        pool.rep.len(),
        t0.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    let suite = ics_gen::generate_all(&pool);
    eprintln!(
        "r2_10: suite {} tasks ({:.1} s)",
        suite.len(),
        t1.elapsed().as_secs_f64()
    );
    let counts = ics_gen::split_counts(&suite);
    let cells = ics_gen::cell_counts(&suite);

    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"generator_version\": {},\n", ics_gen::GENERATOR_VERSION));
    json.push_str(&format!("  \"seed\": {},\n", ics_gen::SEED));
    json.push_str(&format!("  \"tasks\": {},\n", suite.len()));
    json.push_str("  \"split_counts\": {");
    for (i, (s, n)) in counts.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!("\"{}\": {}", s, n));
    }
    json.push_str("},\n");
    json.push_str("  \"split_digests\": {");
    for (i, s) in ics_gen::SPLITS.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!(
            "\"{}\": \"{}\"",
            s,
            ics_gen::split_digest(&suite, s)
        ));
    }
    json.push_str("},\n");
    json.push_str("  \"cells\": [");
    for (i, (s, f, n)) in cells.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        json.push_str(&format!(
            "{{\"split\": \"{}\", \"family\": \"{}\", \"n\": {}}}",
            s, f, n
        ));
    }
    json.push_str("],\n");

    // ---- non-learned systems -------------------------------------------------
    eprintln!("r2_10: exact reference ...");
    let t = Instant::now();
    let exact = eval_suite(&suite, ics_learn::exact_policy);
    eprintln!("r2_10: exact done ({:.1} s)", t.elapsed().as_secs_f64());
    eprintln!("r2_10: heuristic ...");
    let t = Instant::now();
    let heur = eval_suite(&suite, ics_learn::heuristic_policy);
    eprintln!("r2_10: heuristic done ({:.1} s)", t.elapsed().as_secs_f64());
    let rand = eval_suite(&suite, ics_learn::random_policy);

    // ---- the learned systems ------------------------------------------------
    let train: Vec<(IcsTask, IcsKey)> = slice(&suite, "train");
    eprintln!("r2_10: building imitation samples ...");
    let t = Instant::now();
    let samples = ics_learn::samples_of(&train, 3, 0x5231_3000);
    eprintln!(
        "r2_10: {} samples ({:.1} s)",
        samples.len(),
        t.elapsed().as_secs_f64()
    );

    let mut ics_runs: Vec<String> = Vec::new();
    let mut r209_runs: Vec<String> = Vec::new();
    let mut params = 0usize;
    let mut final_hist: Vec<f64> = Vec::new();
    for &seed in seeds.iter() {
        eprintln!("r2_10: ics_net seed {} ...", seed);
        let t = Instant::now();
        let mut net = Net::init(seed);
        params = net.parameters();
        let hist = ics_learn::train(&mut net, &samples, epochs, lr, seed);
        final_hist = hist.clone();
        let j = eval_suite(&suite, ics_learn::net_policy(&net));
        eprintln!(
            "r2_10: ics_net seed {} done ({:.1} s), final loss {:.4}",
            seed,
            t.elapsed().as_secs_f64(),
            hist.last().copied().unwrap_or(f64::NAN)
        );
        ics_runs.push(format!("{{\"seed\": {}, \"loss\": {:.4}, \"eval\": {}}}", seed, hist.last().copied().unwrap_or(0.0), j));

        eprintln!("r2_10: r209_hybrid seed {} ...", seed);
        let t = Instant::now();
        let rnet: R209Net = ics_learn::train_r209(&pool, epochs, lr, seed);
        let rparams = rnet.parameters();
        let j = eval_suite(&suite, |task, w, cands, step| {
            ics_learn::r209_policy(&rnet, task, w, cands, step)
        });
        eprintln!(
            "r2_10: r209_hybrid seed {} done ({:.1} s), {} parameters",
            seed,
            t.elapsed().as_secs_f64(),
            rparams
        );
        r209_runs.push(format!(
            "{{\"seed\": {}, \"parameters\": {}, \"eval\": {}}}",
            seed, rparams, j
        ));
    }

    json.push_str("  \"systems\": {\n");
    json.push_str(&format!("    \"exact\": {},\n", exact));
    json.push_str(&format!("    \"heuristic\": {},\n", heur));
    json.push_str(&format!("    \"random\": {},\n", rand));
    json.push_str("    \"ics_net\": {\"parameters\": ");
    json.push_str(&params.to_string());
    json.push_str(&format!(
        ", \"epochs\": {}, \"lr\": {}, \"train_samples\": {}, \"runs\": [{}]}},\n",
        epochs,
        lr,
        samples.len(),
        ics_runs.join(", ")
    ));
    json.push_str(&format!(
        "    \"r209_hybrid\": {{\"epochs\": {}, \"lr\": {}, \"runs\": [{}]}}\n",
        epochs,
        lr,
        r209_runs.join(", ")
    ));
    json.push_str("  },\n");
    json.push_str(&format!(
        "  \"loss_history_last\": [{}],\n",
        final_hist
            .iter()
            .map(|x| format!("{:.4}", x))
            .collect::<Vec<String>>()
            .join(", ")
    ));
    json.push_str(&format!(
        "  \"runtime_s\": {:.1}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");

    std::fs::write(&out, json).expect("write the results file");
    eprintln!("r2_10: wrote {} ({:.1} s)", out, t0.elapsed().as_secs_f64());
}
