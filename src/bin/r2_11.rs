//! R2-11 — robustness and adversarial generalization experiment.
//!
//! ```text
//! cargo run --release --bin r2_11 -- [out.json] [epochs] [lr] [seeds]
//! ```
//!
//! The clean reference is the frozen R2-10 `test` split (80 tasks). For every clean task
//! we build the five perturbation families of `r2::robust` (rename / reorder / distractor /
//! serialize are semantics-preserving; semantic changes the correct answer). Every system
//! is evaluated on the clean reference and on every perturbation family, always scored by
//! the independent composite checker. Systems: `exact` (reference), `heuristic`, `random`,
//! `ics_net` (the strongest R2-10 model, 3457 parameters, retrained on the clean `train`
//! split only) and `r209_hybrid` (the R2-09 shared network, 2881 parameters, hybrid with
//! the heuristic). No model is retrained on any test perturbation.

use std::time::Instant;

use ffhq_diffusion_rs::r2::ics::{Cand, IcsKey, IcsTask, World};
use ffhq_diffusion_rs::r2::ics_gen;
use ffhq_diffusion_rs::r2::ics_learn::{self, Metrics, Net};
use ffhq_diffusion_rs::r2::robust::{self, PerturbMeta};
use ffhq_diffusion_rs::r2::robust_eval::{self, Outcome, PairStats};
use ffhq_diffusion_rs::r2::transfer::Net as R209Net;

const EPOCHS_DEFAULT: usize = 60;
const LR_DEFAULT: f64 = 0.05;
const PERTURB_SEED: u64 = 0x5231_3011;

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

fn paired_json(s: &PairStats) -> String {
    format!(
        "{{\"n\": {}, \"prediction_preserved\": {}, \"prediction_changed\": {}, \
         \"preserved_rate\": {:.4}, \"changed_rate\": {:.4}, \"correct_new\": {}, \
         \"changed_to_correct\": {}, \"changed_to_correct_rate\": {:.4},          \"clean_correct\": {}, \"clean_correct_changed\": {},          \"clean_correct_changed_rate\": {:.4}, \"clean_correct_changed_correct\": {},          \"clean_correct_changed_correct_rate\": {:.4}}}",
        s.n,
        s.prediction_preserved,
        s.prediction_changed,
        s.preserved_rate(),
        s.changed_rate(),
        s.correct_new,
        s.changed_to_correct,
        s.changed_to_correct_rate(),
        s.clean_correct,
        s.clean_correct_changed,
        s.clean_correct_changed_rate(),
        s.clean_correct_changed_correct,
        s.clean_correct_changed_correct_rate()
    )
}

fn test_families(clean: &[(IcsTask, IcsKey)]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (t, _) in clean.iter() {
        if !out.contains(&t.family) {
            out.push(t.family.clone());
        }
    }
    out
}

fn eval_condition(
    tasks: &[(IcsTask, IcsKey)],
    policy: &mut dyn FnMut(&IcsTask, &World, &[Cand], usize) -> usize,
) -> Vec<Outcome> {
    tasks
        .iter()
        .map(|(t, k)| robust_eval::run_task(t, k, &mut *policy))
        .collect()
}

/// Evaluate one system on the clean reference and on every perturbation family.
fn eval_system(
    policy: &mut dyn FnMut(&IcsTask, &World, &[Cand], usize) -> usize,
    clean: &[(IcsTask, IcsKey)],
    perts: &[(String, Vec<Option<(IcsTask, IcsKey, PerturbMeta)>>)],
    fams: &[String],
) -> String {
    let clean_out = eval_condition(clean, policy);
    let clean_m = robust_eval::aggregate(&clean_out);

    let mut pert_json = String::from("{");
    for (fi, (fam, suite)) in perts.iter().enumerate() {
        // build the aligned perturbed task list
        let mut idxs: Vec<usize> = Vec::new();
        let mut tasks: Vec<(IcsTask, IcsKey)> = Vec::new();
        for (i, o) in suite.iter().enumerate() {
            if let Some((t, k, _)) = o {
                idxs.push(i);
                tasks.push((t.clone(), k.clone()));
            }
        }
        let outs = eval_condition(&tasks, policy);
        let m = robust_eval::aggregate(&outs);
        let mut aligned: Vec<Option<Outcome>> = vec![None; clean.len()];
        for (j, &i) in idxs.iter().enumerate() {
            aligned[i] = Some(outs[j].clone());
        }
        let ps = robust_eval::pair_stats(&clean_out, &aligned);
        if fi > 0 {
            pert_json.push(',');
        }
        pert_json.push_str(&format!(
            "\"{}\": {{\"metrics\": {}, \"paired\": {}}}",
            fam,
            metrics_json(&m),
            paired_json(&ps)
        ));
    }
    pert_json.push('}');

    // per-family breakdown
    let mut by_family = String::from("{");
    for (fi, fam) in fams.iter().enumerate() {
        if fi > 0 {
            by_family.push(',');
        }
        by_family.push_str(&format!("\"{}\": {{", fam));
        let idxs: Vec<usize> = clean
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| t.family == *fam)
            .map(|(i, _)| i)
            .collect();
        let cl: Vec<Outcome> = idxs.iter().map(|&i| clean_out[i].clone()).collect();
        by_family.push_str(&format!("\"clean\": {}", metrics_json(&robust_eval::aggregate(&cl))));
        for (pname, suite) in perts.iter() {
            let mut po: Vec<Outcome> = Vec::new();
            for &i in idxs.iter() {
                if let Some((t, k, _)) = &suite[i] {
                    po.push(robust_eval::run_task(t, k, &mut *policy));
                }
            }
            by_family.push_str(&format!(
                ", \"{}\": {}",
                pname,
                metrics_json(&robust_eval::aggregate(&po))
            ));
        }
        by_family.push('}');
    }
    by_family.push('}');

    format!(
        "{{\"clean\": {}, \"perturbations\": {}, \"by_family\": {}}}",
        metrics_json(&clean_m),
        pert_json,
        by_family
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_11_results.json".to_string());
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
    eprintln!("r2_11: building the instance pools ...");
    let pool = ics_gen::Pool::build();
    let suite = ics_gen::generate_all(&pool);
    let clean: Vec<(IcsTask, IcsKey)> = suite
        .iter()
        .filter(|(t, _)| t.split == "test")
        .cloned()
        .collect();
    eprintln!(
        "r2_11: suite {} tasks, clean reference (test) {} tasks ({:.1} s)",
        suite.len(),
        clean.len(),
        t0.elapsed().as_secs_f64()
    );

    // ---- perturbation suites ---------------------------------------------------
    let mut perts: Vec<(String, Vec<Option<(IcsTask, IcsKey, PerturbMeta)>>)> = Vec::new();
    let mut pert_json = String::from("{");
    for (fi, fam) in robust::FAMILIES.iter().enumerate() {
        let t = Instant::now();
        let suite_f = robust::perturb_suite(&clean, fam, PERTURB_SEED);
        let n_ok = suite_f.iter().filter(|o| o.is_some()).count();
        let mut by_fam = String::from("{");
        let mut first = true;
        for tf in test_families(&clean) {
            let tot = clean.iter().filter(|(t, _)| t.family == tf).count();
            let ok = clean
                .iter()
                .zip(suite_f.iter())
                .filter(|((t, _), o)| t.family == tf && o.is_some())
                .count();
            if !first {
                by_fam.push(',');
            }
            first = false;
            by_fam.push_str(&format!("\"{}\": [{}, {}]", tf, ok, tot));
        }
        by_fam.push('}');
        // semantics verification summary
        let mut sem_ok = 0usize;
        for (i, o) in suite_f.iter().enumerate() {
            if let Some((pt, pk, _)) = o {
                let ok = if robust::is_invariant(fam) {
                    pk.answers == clean[i].1.answers
                } else {
                    pk.answers.last() != clean[i].1.answers.last()
                };
                if ok {
                    sem_ok += 1;
                }
            }
        }
        eprintln!(
            "r2_11: perturbation {} {}/{} in {:.1} s",
            fam,
            n_ok,
            clean.len(),
            t.elapsed().as_secs_f64()
        );
        if fi > 0 {
            pert_json.push(',');
        }
        pert_json.push_str(&format!(
            "\"{}\": {{\"tasks_perturbed\": {}, \"coverage\": {:.4}, \"semantics_verified\": {}, \
             \"by_family\": {}}}",
            fam,
            n_ok,
            n_ok as f64 / clean.len().max(1) as f64,
            sem_ok,
            by_fam
        ));
        perts.push((fam.to_string(), suite_f));
    }
    pert_json.push('}');

    let fams = test_families(&clean);

    // ---- systems -----------------------------------------------------------------
    let mut sys_json = String::from("{\n");

    eprintln!("r2_11: exact ...");
    let t = Instant::now();
    let mut p_exact = ics_learn::exact_policy;
    let j = eval_system(&mut p_exact, &clean, &perts, &fams);
    eprintln!("r2_11: exact done ({:.1} s)", t.elapsed().as_secs_f64());
    sys_json.push_str(&format!("    \"exact\": {},\n", j));

    eprintln!("r2_11: heuristic ...");
    let t = Instant::now();
    let mut p_heur = ics_learn::heuristic_policy;
    let j = eval_system(&mut p_heur, &clean, &perts, &fams);
    eprintln!("r2_11: heuristic done ({:.1} s)", t.elapsed().as_secs_f64());
    sys_json.push_str(&format!("    \"heuristic\": {},\n", j));

    eprintln!("r2_11: random ...");
    let t = Instant::now();
    let mut p_rand = ics_learn::random_policy;
    let j = eval_system(&mut p_rand, &clean, &perts, &fams);
    eprintln!("r2_11: random done ({:.1} s)", t.elapsed().as_secs_f64());
    sys_json.push_str(&format!("    \"random\": {},\n", j));

    // ---- learned systems (trained on the clean train split only) -----------------
    let train: Vec<(IcsTask, IcsKey)> = suite
        .iter()
        .filter(|(t, _)| t.split == "train")
        .cloned()
        .collect();
    eprintln!("r2_11: building imitation samples ...");
    let samples = ics_learn::samples_of(&train, 3, 0x5231_3000);
    eprintln!("r2_11: {} samples", samples.len());

    let mut ics_runs: Vec<String> = Vec::new();
    let mut r209_runs: Vec<String> = Vec::new();
    let mut params = 0usize;
    for &seed in seeds.iter() {
        eprintln!("r2_11: ics_net seed {} ...", seed);
        let t = Instant::now();
        let mut net = Net::init(seed);
        params = net.parameters();
        let hist = ics_learn::train(&mut net, &samples, epochs, lr, seed);
        let mut pol = ics_learn::net_policy(&net);
        let j = eval_system(&mut pol, &clean, &perts, &fams);
        eprintln!(
            "r2_11: ics_net seed {} done ({:.1} s)",
            seed,
            t.elapsed().as_secs_f64()
        );
        ics_runs.push(format!(
            "{{\"seed\": {}, \"loss\": {:.4}, \"eval\": {}}}",
            seed,
            hist.last().copied().unwrap_or(f64::NAN),
            j
        ));

        eprintln!("r2_11: r209_hybrid seed {} ...", seed);
        let t = Instant::now();
        let rnet: R209Net = ics_learn::train_r209(&pool, epochs, lr, seed);
        let rparams = rnet.parameters();
        let mut pol = |task: &IcsTask, w: &World, cands: &[Cand], step: usize| {
            ics_learn::r209_policy(&rnet, task, w, cands, step)
        };
        let j = eval_system(&mut pol, &clean, &perts, &fams);
        eprintln!(
            "r2_11: r209_hybrid seed {} done ({:.1} s), {} parameters",
            seed,
            t.elapsed().as_secs_f64(),
            rparams
        );
        r209_runs.push(format!(
            "{{\"seed\": {}, \"parameters\": {}, \"eval\": {}}}",
            seed, rparams, j
        ));
    }
    sys_json.push_str(&format!(
        "    \"ics_net\": {{\"parameters\": {}, \"epochs\": {}, \"lr\": {}, \"train_samples\": {}, \"runs\": [{}]}},\n",
        params,
        epochs,
        lr,
        samples.len(),
        ics_runs.join(", ")
    ));
    sys_json.push_str(&format!(
        "    \"r209_hybrid\": {{\"epochs\": {}, \"lr\": {}, \"runs\": [{}]}}\n",
        epochs,
        lr,
        r209_runs.join(", ")
    ));
    sys_json.push_str("  }");

    // ---- JSON --------------------------------------------------------------------
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str(&format!("  \"perturbation_version\": {},\n", robust::PERTURB_VERSION));
    json.push_str(&format!("  \"perturbation_seed\": {},\n", PERTURB_SEED));
    json.push_str(&format!("  \"generator_version\": {},\n", ics_gen::GENERATOR_VERSION));
    json.push_str(&format!("  \"generator_seed\": {},\n", ics_gen::SEED));
    json.push_str(&format!("  \"tasks\": {},\n", suite.len()));
    json.push_str(&format!("  \"clean_reference\": {{\"split\": \"test\", \"tasks\": {}, \"digest\": \"{}\", \"families\": {{", clean.len(), ics_gen::split_digest(&suite, "test")));
    for (i, f) in fams.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        let n = clean.iter().filter(|(t, _)| t.family == *f).count();
        json.push_str(&format!("\"{}\": {}", f, n));
    }
    json.push_str("}},\n");
    json.push_str(&format!("  \"perturbations\": {},\n", pert_json));
    json.push_str("  \"systems\": ");
    json.push_str(&sys_json);
    json.push_str(",\n");
    json.push_str(&format!(
        "  \"runtime_s\": {:.1}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");

    std::fs::write(&out, json).expect("write the results file");
    eprintln!("r2_11: wrote {} ({:.1} s)", out, t0.elapsed().as_secs_f64());
}
