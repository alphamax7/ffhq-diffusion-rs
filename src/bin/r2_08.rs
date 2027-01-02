//! R2-08 — the algorithmic-reasoning experiment: manifest, independent checker, the
//! baselines and the shared learned policy.
//!
//! ```text
//! cargo run --release --bin r2_08 -- [out.json] [epochs] [lr] [seeds]
//! ```

use std::collections::HashMap;
use std::time::Instant;

use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r2::alg::{
    fnv1a, serialise_instance, size_of, trace_text, Instance, Oracle, Task,
};
use ffhq_diffusion_rs::r2::alg_check;
use ffhq_diffusion_rs::r2::alg_gen::{
    cell_counts, generate_manifest, mean_size, split_counts, split_digest, SPLITS,
};
use ffhq_diffusion_rs::r2::alg_learn::{
    collect_samples, greedy_action, learned_action, random_legal_action, random_vocab_action,
    rollout, train, wilson, Mlp, Rollout, Score, D_H, D_IN,
};

const EPOCHS_DEFAULT: usize = 40;
const LR_DEFAULT: f64 = 0.05;
const PREFIXES: usize = 2;

fn score_json(s: &Score) -> String {
    let (lo, hi) = wilson(s.success, s.n);
    format!(
        "\"n\": {}, \"success\": {}, \"success_rate\": {:.4}, \"success_ci\": [{:.4}, {:.4}], \
         \"final_correct\": {}, \"final_rate\": {:.4}, \"steps\": {}, \"valid_ops\": {}, \
         \"validity\": {:.4}, \"mean_steps\": {:.3}",
        s.n,
        s.success,
        s.success_rate(),
        lo,
        hi,
        s.final_correct,
        s.final_rate(),
        s.steps,
        s.valid,
        s.validity(),
        s.mean_steps()
    )
}

fn sel<'a>(m: &'a [Instance], split: &str, task: Task) -> Vec<&'a Instance> {
    m.iter()
        .filter(|i| i.split == split && i.task == task)
        .collect()
}

fn run_policy<F: FnMut(&Instance) -> Rollout>(insts: &[&Instance], mut f: F) -> Score {
    let mut s = Score::default();
    for i in insts {
        s.add(&f(i));
    }
    s
}

fn vm_hwm_kib() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest.trim().split_whitespace().next().and_then(|x| x.parse().ok());
        }
    }
    None
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_08_results.json".to_string());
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
    println!("\n== manifest (algorithmic tasks, generator version 1) ==");
    let mut split_json: Vec<String> = Vec::new();
    for (name, n) in split_counts(&m) {
        let cells = cell_counts(&m)
            .into_iter()
            .filter(|(s, _, _)| *s == name)
            .map(|(_, t, c)| format!("\"{}\": {}", t, c))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  {:20} n={:5} digest={} mean_size={:.2} cells={{{}}}",
            name,
            n,
            split_digest(&m, &name),
            mean_size(&m, &name),
            cells
        );
        split_json.push(format!(
            "{{\"name\": \"{}\", \"n\": {}, \"digest\": \"{}\", \"mean_size\": {:.3}, \"cells\": {{{}}}}}",
            name,
            n,
            split_digest(&m, &name),
            mean_size(&m, &name),
            cells
        ));
    }
    println!("  total {}", m.len());

    // ---- independent checker on the reference trace of every instance, plus the
    // reference rollout (the non-learned exact algorithm baseline)
    let tc = Instant::now();
    let mut checked = 0usize;
    let mut accepted = 0usize;
    let mut check_steps = 0usize;
    let mut oracle_score = Score::default();
    let mut oracle_cell: HashMap<(String, String), Score> = HashMap::new();
    let mut replay_err = 0usize;
    for inst in &m {
        let orc = Oracle::build(inst);
        let trace = match orc.trace() {
            Some(t) => t,
            None => {
                println!("  !! no reference trace for {} {}", inst.split, inst.key);
                continue;
            }
        };
        let itext = serialise_instance(inst);
        let ttext = trace_text(&trace);
        let rep = alg_check::check(&itext, &ttext)?;
        checked += 1;
        check_steps += rep.steps;
        if rep.accepted() {
            accepted += 1;
        }
        // replay the reference trace through the same rollout harness
        let mut k = 0usize;
        let r = rollout(inst, &mut |_, _, _| {
            let a = trace[k.min(trace.len() - 1)];
            k += 1;
            a
        });
        if !r.success {
            replay_err += 1;
        }
        oracle_score.add(&r);
        oracle_cell
            .entry((inst.split.clone(), inst.task.name().to_string()))
            .or_default()
            .add(&r);
    }
    println!(
        "\n== independent trace checker ==\n  instances {}  accepted {}  steps {}  \
         reference replay failures {}  ({:.1} s)",
        checked,
        accepted,
        check_steps,
        replay_err,
        tc.elapsed().as_secs_f64()
    );
    println!(
        "  reference rollout: success {:.4}  validity {:.4}",
        oracle_score.success_rate(),
        oracle_score.validity()
    );

    // ---- baselines
    println!("\n== baselines (complete-rollout success) ==");
    let mut base_json: Vec<String> = Vec::new();
    for sp in SPLITS.iter() {
        let mut rows: Vec<String> = Vec::new();
        for task in Task::ALL.iter() {
            let list = sel(&m, sp, *task);
            if list.is_empty() {
                continue;
            }
            let s_legal = run_policy(&list, |i| {
                let mut rng = SplitMix64::new(fnv1a(&i.key) ^ 0x1e6a_1000);
                rollout(i, &mut |inst, st, _| random_legal_action(inst, st, &mut rng))
            });
            let s_vocab = run_policy(&list, |i| {
                let mut rng = SplitMix64::new(fnv1a(&i.key) ^ 0x51ce_2000);
                rollout(i, &mut |inst, st, _| random_vocab_action(inst, st, &mut rng))
            });
            let s_greedy =
                run_policy(&list, |i| rollout(i, &mut |inst, st, _| greedy_action(inst, st)));
            let s_orc = oracle_cell
                .get(&(sp.to_string(), task.name().to_string()))
                .cloned()
                .unwrap_or_default();
            println!(
                "  {:20} {:9} n={:4}  random_legal {:.3}  random_vocab {:.3}  greedy {:.3}  oracle {:.3}",
                sp,
                task.name(),
                list.len(),
                s_legal.success_rate(),
                s_vocab.success_rate(),
                s_greedy.success_rate(),
                s_orc.success_rate()
            );
            rows.push(format!(
                "\"{}\": {{\"random_legal\": {{{}}}, \"random_vocab\": {{{}}}, \"greedy\": {{{}}}, \"oracle\": {{{}}}}}",
                task.name(),
                score_json(&s_legal),
                score_json(&s_vocab),
                score_json(&s_greedy),
                score_json(&s_orc)
            ));
        }
        if !rows.is_empty() {
            base_json.push(format!("\"{}\": {{{}}}", sp, rows.join(", ")));
        }
    }

    // ---- learned policy
    let train_insts: Vec<Instance> = m.iter().filter(|i| i.split == "train").cloned().collect();
    let td = Instant::now();
    let samples = collect_samples(&train_insts, 7, PREFIXES);
    let n_feats: usize = samples.iter().map(|s| s.feats.len()).sum();
    println!(
        "\n== learned policy ==\n  training instances {}  samples {}  candidate rows {}  (data {:.1} s)",
        train_insts.len(),
        samples.len(),
        n_feats,
        td.elapsed().as_secs_f64()
    );

    let mut per_seed_json: Vec<String> = Vec::new();
    let mut seed_scores: Vec<HashMap<(String, String), Score>> = Vec::new();
    let mut models: Vec<Mlp> = Vec::new();
    for &seed in &seeds {
        let tt = Instant::now();
        let (model, hist) = train(&samples, epochs, lr, seed);
        println!(
            "  seed {}: parameters {}  loss {:.4} -> {:.4}  ({:.1} s)",
            seed,
            model.parameters(),
            hist.first().cloned().unwrap_or(0.0),
            hist.last().cloned().unwrap_or(0.0),
            tt.elapsed().as_secs_f64()
        );
        let mut cells: Vec<String> = Vec::new();
        let mut map: HashMap<(String, String), Score> = HashMap::new();
        for sp in SPLITS.iter() {
            for task in Task::ALL.iter() {
                let list = sel(&m, sp, *task);
                if list.is_empty() {
                    continue;
                }
                let s = run_policy(&list, |i| {
                    rollout(i, &mut |inst, st, step| learned_action(&model, inst, st, step))
                });
                println!(
                    "    {:20} {:9} n={:4}  success {:.3}  final {:.3}  validity {:.3}  steps {:.2}",
                    sp,
                    task.name(),
                    s.n,
                    s.success_rate(),
                    s.final_rate(),
                    s.validity(),
                    s.mean_steps()
                );
                cells.push(format!(
                    "\"{}/{}\": {{{}}}",
                    sp,
                    task.name(),
                    score_json(&s)
                ));
                map.insert((sp.to_string(), task.name().to_string()), s);
            }
        }
        seed_scores.push(map);
        models.push(model.clone());
        per_seed_json.push(format!(
            "{{\"seed\": {}, \"epochs\": {}, \"lr\": {}, \"parameters\": {}, \"loss_first\": {:.5}, \
             \"loss_last\": {:.5}, \"cells\": {{{}}}}}",
            seed,
            epochs,
            lr,
            model.parameters(),
            hist.first().cloned().unwrap_or(0.0),
            hist.last().cloned().unwrap_or(0.0),
            cells.join(", ")
        ));
    }

    // summary over seeds
    let mut summary_json: Vec<String> = Vec::new();
    for sp in SPLITS.iter() {
        let mut rows: Vec<String> = Vec::new();
        for task in Task::ALL.iter() {
            let key = (sp.to_string(), task.name().to_string());
            let vals: Vec<f64> = seed_scores
                .iter()
                .filter_map(|m| m.get(&key).map(|s| s.success_rate()))
                .collect();
            if vals.is_empty() {
                continue;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let lo = vals.iter().cloned().fold(f64::INFINITY, f64::min);
            let hi = vals.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let val: Vec<f64> = seed_scores
                .iter()
                .filter_map(|m| m.get(&key).map(|s| s.validity()))
                .collect();
            let vmean = val.iter().sum::<f64>() / val.len().max(1) as f64;
            rows.push(format!(
                "\"{}\": {{\"success_mean\": {:.4}, \"min\": {:.4}, \"max\": {:.4}, \"validity_mean\": {:.4}}}",
                task.name(),
                mean,
                lo,
                hi,
                vmean
            ));
        }
        if !rows.is_empty() {
            summary_json.push(format!("\"{}\": {{{}}}", sp, rows.join(", ")));
        }
    }

    // ---- scaling curves over the input size (all splits pooled, models reused)
    println!("\n== scaling curves ==");
    let mut scaling_json: Vec<String> = Vec::new();
    for task in Task::ALL.iter() {
        let mut sizes: Vec<usize> = m
            .iter()
            .filter(|i| i.task == *task)
            .map(size_of)
            .collect();
        sizes.sort_unstable();
        sizes.dedup();
        for sz in sizes {
            let list: Vec<&Instance> = m
                .iter()
                .filter(|i| i.task == *task && size_of(i) == sz)
                .collect();
            let n_train = list.iter().filter(|i| i.split == "train").count();
            let greedy =
                run_policy(&list, |i| rollout(i, &mut |inst, st, _| greedy_action(inst, st)));
            let mut learned = 0.0f64;
            let mut learned_v = 0.0f64;
            for model in &models {
                let s = run_policy(&list, |i| {
                    rollout(i, &mut |inst, st, step| learned_action(model, inst, st, step))
                });
                learned += s.success_rate();
                learned_v += s.validity();
            }
            let cnt = models.len().max(1) as f64;
            let learned = learned / cnt;
            let learned_v = learned_v / cnt;
            println!(
                "  {:9} size {:3} n={:4} (train {})  greedy {:.3}  learned {:.3}  validity {:.3}",
                task.name(),
                sz,
                list.len(),
                n_train,
                greedy.success_rate(),
                learned,
                learned_v
            );
            scaling_json.push(format!(
                "{{\"task\": \"{}\", \"size\": {}, \"n\": {}, \"n_train\": {}, \"greedy_success\": {:.4}, \
                 \"learned_success\": {:.4}, \"learned_validity\": {:.4}}}",
                task.name(),
                sz,
                list.len(),
                n_train,
                greedy.success_rate(),
                learned,
                learned_v
            ));
        }
    }

    let mem = vm_hwm_kib()
        .map(|k| format!("{}", k))
        .unwrap_or_else(|| "null".to_string());
    let json = format!(
        "{{\n  \"task\": \"R2-08\",\n  \"generator_version\": 1,\n  \"seeds\": {:?},\n  \
         \"epochs\": {},\n  \"lr\": {},\n  \"hidden_width\": {},\n  \"feature_width\": {},\n  \
         \"parameters\": {},\n  \"train_samples\": {},\n  \"train_candidate_rows\": {},\n  \
         \"vm_hwm_kib\": {},\n  \"splits\": [{}],\n  \"checker\": {{\"instances\": {}, \
         \"accepted\": {}, \"steps\": {}, \"reference_replay_failures\": {}}},\n  \
         \"oracle_rollout\": {{{}}},\n  \"baselines\": {{{}}},\n  \"learned_per_seed\": [{}],\n  \
         \"learned_summary\": {{{}}},\n  \"scaling\": [{}]\n}}\n",
        seeds,
        epochs,
        lr,
        D_H,
        D_IN,
        Mlp::init(1).parameters(),
        samples.len(),
        n_feats,
        mem,
        split_json.join(", "),
        checked,
        accepted,
        check_steps,
        replay_err,
        score_json(&oracle_score),
        base_json.join(", "),
        per_seed_json.join(", "),
        summary_json.join(", "),
        scaling_json.join(", ")
    );
    std::fs::write(&out_path, json).map_err(|e| format!("write {}: {}", out_path, e))?;
    println!(
        "\nwrote {} ({:.1} s elapsed)",
        out_path,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}
