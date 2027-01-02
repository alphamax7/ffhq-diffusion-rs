//! R2-09 — the cross-domain transfer experiment.
//!
//! ```text
//! cargo run --release --bin r2_09 -- [out.json] [epochs] [lr] [seeds]
//! ```
//!
//! Conditions (every one evaluated on each domain's held-out split, three fixed seeds):
//!
//! 1. `specialist/{domain}` — one network trained on that domain's training split only;
//! 2. `shared` — one network trained jointly on all three training splits (one read-out);
//! 3. `shared_heads` — the same shared trunk with a per-domain read-out head;
//! 4. `transfer/{target}` — the shared network pretrained on the other two domains, then
//!    (a) evaluated zero-shot on the target and (b) fine-tuned on a fraction of the
//!    target's training split, compared with a specialist trained from scratch on the
//!    same fraction.

use std::time::Instant;

use ffhq_diffusion_rs::r2::alg::Instance as AlgInstance;
use ffhq_diffusion_rs::r2::expr_d_gen::InstanceD;
use ffhq_diffusion_rs::r2::proof_gen::InstanceP;
use ffhq_diffusion_rs::r2::transfer::{
    algebra_samples, algo_samples, eval_algebra, eval_algebra_policy, eval_algo,
    eval_algo_policy, eval_proof, eval_proof_policy, proof_samples, train, train_into, wilson,
    Domain, DomainMetrics, Net, Sample, ALGEBRA_BOUND, D_H, D_IN, NDOM, PROOF_BOUND,
};
use ffhq_diffusion_rs::r2::transfer_gen::{
    algebra_digest, algebra_hard_subset, algebra_keys, algebra_manifest, algo_manifest, algo_split,
    proof_manifest, proof_split,
};

const EPOCHS_DEFAULT: usize = 20;
const LR_DEFAULT: f64 = 0.05;
const ALGO_SAMPLE_CAP: usize = 3000;
const PROOF_SAMPLE_CAP: usize = 1200;
const ALGEBRA_SAMPLE_CAP: usize = 1500;
const PROOF_INSTANCE_CAP: usize = 120;

fn metrics_json(m: &DomainMetrics) -> String {
    let (lo, hi) = wilson(m.success, m.n);
    format!(
        "{{\"n\": {}, \"success\": {}, \"success_rate\": {:.4}, \"success_ci\": [{:.4}, {:.4}], \
         \"checker_accepted\": {}, \"checker_rate\": {:.4}, \"steps\": {}, \"valid_ops\": {}, \
         \"validity\": {:.4}}}",
        m.n,
        m.success,
        m.success_rate(),
        lo,
        hi,
        m.checker_ok,
        if m.n == 0 { 0.0 } else { m.checker_ok as f64 / m.n as f64 },
        m.steps,
        m.valid_ops,
        m.validity()
    )
}

struct TestSets<'a> {
    algo: Vec<&'a AlgInstance>,
    proof: Vec<&'a InstanceP>,
    algebra: Vec<&'a InstanceD>,
    /// Secondary, harder within-domain split of each domain.
    algo_hard: Vec<&'a AlgInstance>,
    proof_hard: Vec<&'a InstanceP>,
    algebra_hard: Vec<&'a InstanceD>,
}

fn eval_all(net: &Net, t: &TestSets) -> [DomainMetrics; NDOM] {
    [
        eval_algo(net, &t.algo),
        eval_proof(net, &t.proof),
        eval_algebra(net, &t.algebra),
    ]
}

fn eval_hard(net: &Net, t: &TestSets) -> [DomainMetrics; NDOM] {
    [
        eval_algo(net, &t.algo_hard),
        eval_proof(net, &t.proof_hard),
        eval_algebra(net, &t.algebra_hard),
    ]
}

fn eval_json(ms: &[DomainMetrics; NDOM]) -> String {
    format!(
        "{{\"algo\": {}, \"proof\": {}, \"algebra\": {}}}",
        metrics_json(&ms[0]),
        metrics_json(&ms[1]),
        metrics_json(&ms[2])
    )
}

fn macro_success(ms: &[DomainMetrics; NDOM]) -> f64 {
    let mut s = 0.0;
    let mut n = 0usize;
    for m in ms.iter() {
        if m.n > 0 {
            s += m.success_rate();
            n += 1;
        }
    }
    if n == 0 {
        0.0
    } else {
        s / n as f64
    }
}

fn subset(samples: &[Sample], dom: Domain) -> Vec<Sample> {
    samples
        .iter()
        .filter(|s| s.domain == dom)
        .cloned()
        .collect()
}

fn union_of(samples: &[Sample], doms: &[Domain]) -> Vec<Sample> {
    samples
        .iter()
        .filter(|s| doms.contains(&s.domain))
        .cloned()
        .collect()
}

fn take_frac(samples: &[Sample], frac: f64) -> Vec<Sample> {
    let k = ((samples.len() as f64) * frac).round() as usize;
    samples[..k.min(samples.len())].to_vec()
}

fn vm_hwm_kib() -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            return rest
                .trim()
                .split_whitespace()
                .next()
                .and_then(|x| x.parse().ok());
        }
    }
    None
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_09_results.json".to_string());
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

    // ---------------------------------------------------------------- manifests --
    println!("\n== R2-09 manifests ==");
    let algo_m = algo_manifest();
    let proof_m = proof_manifest();
    let alg_m = algebra_manifest();
    println!(
        "  algo    total={} train={} test={}",
        algo_m.len(),
        algo_split(&algo_m, "train").len(),
        algo_split(&algo_m, "test").len()
    );
    println!(
        "  proof   total={} train={} val={}",
        proof_m.len(),
        proof_split(&proof_m, "train").len(),
        proof_split(&proof_m, "val").len()
    );
    println!(
        "  algebra total={} train={} test={} digest={}",
        alg_m.train.len() + alg_m.test.len(),
        alg_m.train.len(),
        alg_m.test.len(),
        algebra_digest(&alg_m.test)
    );
    // leakage: no algebra fingerprint in both splits
    let ktr = algebra_keys(&alg_m.train);
    let kte = algebra_keys(&alg_m.test);
    let overlap = ktr.intersection(&kte).count();
    println!("  algebra train/test fingerprint overlap = {overlap}");
    if overlap != 0 {
        return Err("algebra manifest leaks".to_string());
    }

    let algo_hard: Vec<&AlgInstance> = {
        let mut v = algo_split(&algo_m, "size_holdout");
        v.extend(algo_split(&algo_m, "topology_holdout"));
        v
    };
    let proof_hard: Vec<&InstanceP> = {
        let mut v = proof_split(&proof_m, "proof_depth_holdout");
        v.extend(proof_split(&proof_m, "formula_composition_holdout"));
        v
    };
    let alg_hard_owned = algebra_hard_subset(&alg_m.test);
    println!(
        "  hard splits: algo={} proof={} algebra={}",
        algo_hard.len(),
        proof_hard.len(),
        alg_hard_owned.len()
    );
    let tests = TestSets {
        algo: algo_split(&algo_m, "test"),
        proof: proof_split(&proof_m, "val"),
        algebra: alg_m.test.iter().collect(),
        algo_hard,
        proof_hard,
        algebra_hard: alg_hard_owned.iter().collect(),
    };

    // ---------------------------------------------------------------- samples ----
    let t = Instant::now();
    let algo_train_inst: Vec<AlgInstance> = algo_split(&algo_m, "train")
        .into_iter()
        .cloned()
        .collect();
    let s_algo = {
        let mut s = algo_samples(&algo_train_inst, 1, 0x5239_0001);
        s.truncate(ALGO_SAMPLE_CAP);
        s
    };
    println!(
        "  algo samples    = {} ({:?})",
        s_algo.len(),
        t.elapsed()
    );
    let t = Instant::now();
    let proof_train_inst: Vec<InstanceP> = proof_split(&proof_m, "train")
        .into_iter()
        .take(PROOF_INSTANCE_CAP)
        .cloned()
        .collect();
    let s_proof = proof_samples(&proof_train_inst, PROOF_SAMPLE_CAP);
    println!(
        "  proof samples   = {} from {} instances ({:?})",
        s_proof.len(),
        proof_train_inst.len(),
        t.elapsed()
    );
    let t = Instant::now();
    let s_alg = algebra_samples(&alg_m.train, ALGEBRA_SAMPLE_CAP);
    println!("  algebra samples = {} ({:?})", s_alg.len(), t.elapsed());

    let mut all: Vec<Sample> = Vec::new();
    all.extend(s_algo.iter().cloned());
    all.extend(s_proof.iter().cloned());
    all.extend(s_alg.iter().cloned());
    println!("  total samples   = {}", all.len());

    let per_domain: [Vec<Sample>; NDOM] = [
        subset(&all, Domain::Algo),
        subset(&all, Domain::Proof),
        subset(&all, Domain::Algebra),
    ];

    println!("\n== parameter budgets ==");
    let p_shared = Net::init(1, true).parameters();
    let p_heads = Net::init(1, false).parameters();
    println!("  shared (one read-out)   {p_shared}");
    println!("  shared + domain heads   {p_heads}");
    println!("  D_IN={D_IN} D_H={D_H}");

    let mut cond_json: Vec<String> = Vec::new();
    let checkpoint = |path: &str, conds: &[String]| {
        let txt = format!(
            "{{\"task\": \"R2-09\", \"partial\": true, \"conditions\": {{{}}}}}",
            conds.join(", ")
        );
        let _ = std::fs::write(path, txt);
    };

    // --------------------------------------------------- 0. non-neural baselines
    // the simple baselines of the three source tasks, on the same held-out splits
    let t = Instant::now();
    let rnd_algo = {
        let mut rng = ffhq_diffusion_rs::data::sampler::SplitMix64::new(0x5239_B001);
        let m = eval_algo_policy(&tests.algo, |inst, st, _| {
            ffhq_diffusion_rs::r2::alg_learn::random_legal_action(inst, st, &mut rng)
        });
        m
    };
    let greedy_algo = eval_algo_policy(&tests.algo, |inst, st, _| {
        ffhq_diffusion_rs::r2::alg_learn::greedy_action(inst, st)
    });
    let mut rp = ffhq_diffusion_rs::r2::proof_learn::RandomLegal::new(0x5239_B002);
    let rnd_proof = eval_proof_policy(&tests.proof, |seq| rp.next(seq));
    let pref_proof =
        eval_proof_policy(&tests.proof, |seq| ffhq_diffusion_rs::r2::proof_learn::fixed_preference(seq));
    let gm_proof =
        eval_proof_policy(&tests.proof, |seq| ffhq_diffusion_rs::r2::proof_learn::goal_matching(seq));
    let mut rg = ffhq_diffusion_rs::r2::expr_d_learn::RandomLegal::new(0x5239_B003);
    let rnd_alg = eval_algebra_policy(&tests.algebra, |s| rg.next(s));
    let pref_alg =
        eval_algebra_policy(&tests.algebra, |s| ffhq_diffusion_rs::r2::expr_d_learn::kind_preference(s));
    let greedy_alg =
        eval_algebra_policy(&tests.algebra, |s| ffhq_diffusion_rs::r2::expr_d_learn::greedy(s));
    println!(
        "  baselines: algo random {:.3} greedy {:.3} | proof random {:.3} pref {:.3} goal-match {:.3} | algebra random {:.3} pref {:.3} greedy {:.3} ({:?})",
        rnd_algo.success_rate(),
        greedy_algo.success_rate(),
        rnd_proof.success_rate(),
        pref_proof.success_rate(),
        gm_proof.success_rate(),
        rnd_alg.success_rate(),
        pref_alg.success_rate(),
        greedy_alg.success_rate(),
        t.elapsed()
    );
    let baselines_json = format!(
        "{{\"algo\": {{\"random_legal\": {}, \"greedy\": {}}},          \"proof\": {{\"random_legal\": {}, \"fixed_preference\": {}, \"goal_matching\": {}}},          \"algebra\": {{\"random_legal\": {}, \"kind_preference\": {}, \"greedy\": {}}}}}",
        metrics_json(&rnd_algo),
        metrics_json(&greedy_algo),
        metrics_json(&rnd_proof),
        metrics_json(&pref_proof),
        metrics_json(&gm_proof),
        metrics_json(&rnd_alg),
        metrics_json(&pref_alg),
        metrics_json(&greedy_alg)
    );

    // --------------------------------------------------- 1. specialists ---------
    let t = Instant::now();
    let mut spec_json: Vec<String> = Vec::new();
    let mut spec_metrics: Vec<[DomainMetrics; NDOM]> = Vec::new();
    for seed in &seeds {
        let mut row = Vec::new();
        let mut own: [DomainMetrics; NDOM] = [DomainMetrics::default(); NDOM];
        for d in [Domain::Algo, Domain::Proof, Domain::Algebra] {
            let (net, hist) = train(&per_domain[d.id()], epochs, lr, *seed, true);
            let ms = eval_all(&net, &tests);
            let hm = eval_hard(&net, &tests);
            own[d.id()] = ms[d.id()];
            println!(
                "  specialist/{:<8} seed={} loss={:.4} -> {} {:.3} (hard {:.3})",
                d.name(),
                seed,
                hist.last().cloned().unwrap_or(0.0),
                d.name(),
                ms[d.id()].success_rate(),
                hm[d.id()].success_rate()
            );
            row.push(format!(
                "{{\"domain\": \"{}\", \"success_rate\": {:.4}, \"checker_accepted\": {}, \"final_loss\": {:.4}, \"hard_success_rate\": {:.4}}}",
                d.name(),
                ms[d.id()].success_rate(),
                ms[d.id()].checker_ok,
                hist.last().cloned().unwrap_or(0.0),
                hm[d.id()].success_rate()
            ));
        }
        spec_metrics.push(own);
        spec_json.push(format!("{{\"seed\": {}, \"cells\": [{}]}}", seed, row.join(", ")));
    }
    println!("  specialists done in {:?}", t.elapsed());
    checkpoint(&out_path, &cond_json);
    cond_json.push(format!(
        "\"specialist\": {{\"train_examples\": [{}, {}, {}], \"seeds\": [{}]}}",
        per_domain[0].len(),
        per_domain[1].len(),
        per_domain[2].len(),
        spec_json.join(", ")
    ));

    // --------------------------------------------------- 2. shared -------------
    let t = Instant::now();
    let mut shared_json: Vec<String> = Vec::new();
    let mut shared_nets: Vec<Net> = Vec::new();
    let mut shared_metrics: Vec<[DomainMetrics; NDOM]> = Vec::new();
    for seed in &seeds {
        let (net, hist) = train(&all, epochs, lr, *seed, true);
        let ms = eval_all(&net, &tests);
        let hm = eval_hard(&net, &tests);
        println!(
            "  shared              seed={} loss={:.4} -> algo {:.3} proof {:.3} algebra {:.3} macro {:.3} | hard {:.3} {:.3} {:.3}",
            seed,
            hist.last().cloned().unwrap_or(0.0),
            ms[0].success_rate(),
            ms[1].success_rate(),
            ms[2].success_rate(),
            macro_success(&ms),
            hm[0].success_rate(),
            hm[1].success_rate(),
            hm[2].success_rate()
        );
        shared_json.push(format!(
            "{{\"seed\": {}, \"eval\": {}, \"hard\": {}, \"macro_success\": {:.4}, \"final_loss\": {:.4}}}",
            seed,
            eval_json(&ms),
            eval_json(&hm),
            macro_success(&ms),
            hist.last().cloned().unwrap_or(0.0)
        ));
        shared_nets.push(net);
        shared_metrics.push(ms);
    }
    println!("  shared done in {:?}", t.elapsed());
    checkpoint(&out_path, &cond_json);
    cond_json.push(format!(
        "\"shared\": {{\"train_examples\": {}, \"seeds\": [{}]}}",
        all.len(),
        shared_json.join(", ")
    ));

    // --------------------------------------------------- 3. shared + heads ------
    let t = Instant::now();
    let mut heads_json: Vec<String> = Vec::new();
    let mut heads_metrics: Vec<[DomainMetrics; NDOM]> = Vec::new();
    for seed in &seeds {
        let (net, hist) = train(&all, epochs, lr, *seed, false);
        let ms = eval_all(&net, &tests);
        let hm = eval_hard(&net, &tests);
        println!(
            "  shared+heads        seed={} loss={:.4} -> algo {:.3} proof {:.3} algebra {:.3} macro {:.3} | hard {:.3} {:.3} {:.3}",
            seed,
            hist.last().cloned().unwrap_or(0.0),
            ms[0].success_rate(),
            ms[1].success_rate(),
            ms[2].success_rate(),
            macro_success(&ms),
            hm[0].success_rate(),
            hm[1].success_rate(),
            hm[2].success_rate()
        );
        heads_json.push(format!(
            "{{\"seed\": {}, \"eval\": {}, \"hard\": {}, \"macro_success\": {:.4}, \"final_loss\": {:.4}}}",
            seed,
            eval_json(&ms),
            eval_json(&hm),
            macro_success(&ms),
            hist.last().cloned().unwrap_or(0.0)
        ));
        heads_metrics.push(ms);
    }
    println!("  shared+heads done in {:?}", t.elapsed());
    checkpoint(&out_path, &cond_json);
    cond_json.push(format!(
        "\"shared_heads\": {{\"train_examples\": {}, \"seeds\": [{}]}}",
        all.len(),
        heads_json.join(", ")
    ));

    // --------------------------------------------------- 4. transfer ------------
    let t = Instant::now();
    let mut transfer_json: Vec<String> = Vec::new();
    for (ti, target) in [Domain::Algo, Domain::Proof, Domain::Algebra]
        .iter()
        .enumerate()
    {
        let sources: Vec<Domain> = [Domain::Algo, Domain::Proof, Domain::Algebra]
            .iter()
            .copied()
            .filter(|d| d != target)
            .collect();
        let src_samples = union_of(&all, &sources);
        let tgt_samples = &per_domain[target.id()];
        let mut rows: Vec<String> = Vec::new();
        let mut zero_shot: Vec<[DomainMetrics; NDOM]> = Vec::new();
        let mut ft_full: Vec<[DomainMetrics; NDOM]> = Vec::new();
        let mut ft_quarter: Vec<[DomainMetrics; NDOM]> = Vec::new();
        let mut scratch_quarter: Vec<[DomainMetrics; NDOM]> = Vec::new();
        let quarter = take_frac(tgt_samples, 0.25);
        for (si, seed) in seeds.iter().enumerate() {
            let (net, hist) = train(&src_samples, epochs, lr, *seed, true);
            let zs = eval_all(&net, &tests);
            let zsh = eval_hard(&net, &tests);
            zero_shot.push(zs.clone());
            // fine-tune on the full target training split
            let mut n_full = net.clone();
            let hf = train_into(&mut n_full, tgt_samples, epochs, lr, *seed);
            let mf = eval_all(&n_full, &tests);
            let mfh = eval_hard(&n_full, &tests);
            ft_full.push(mf.clone());
            // fine-tune on a quarter of it
            let mut n_q = net.clone();
            let hq = train_into(&mut n_q, &quarter, epochs, lr, *seed);
            let mq = eval_all(&n_q, &tests);
            ft_quarter.push(mq.clone());
            let _ = eval_hard(&n_q, &tests);
            // a specialist from scratch on the same quarter
            let (n_s, hs) = train(&quarter, epochs, lr, *seed, true);
            let ms = eval_all(&n_s, &tests);
            scratch_quarter.push(ms.clone());
            println!(
                "  transfer->{:<8} seed={} pretrain_loss={:.4} zero_shot={:.3} ft_full={:.3} ft_quarter={:.3} scratch_quarter={:.3}",
                target.name(),
                seed,
                hist.last().cloned().unwrap_or(0.0),
                zs[target.id()].success_rate(),
                mf[target.id()].success_rate(),
                mq[target.id()].success_rate(),
                ms[target.id()].success_rate()
            );
            let _ = (si, hf.last(), hq.last(), hs.last());
            rows.push(format!(
                "{{\"seed\": {}, \"zero_shot\": {:.4}, \"ft_full\": {:.4}, \"ft_quarter\": {:.4}, \
                 \"scratch_quarter\": {:.4}, \"zero_shot_checker\": {}, \"ft_full_checker\": {}, \
                 \"zero_shot_hard\": {:.4}, \"ft_full_hard\": {:.4}}}",
                seed,
                zs[target.id()].success_rate(),
                mf[target.id()].success_rate(),
                mq[target.id()].success_rate(),
                ms[target.id()].success_rate(),
                zs[target.id()].checker_ok,
                mf[target.id()].checker_ok,
                zsh[target.id()].success_rate(),
                mfh[target.id()].success_rate()
            ));
        }
        let mean = |v: &[[DomainMetrics; NDOM]], d: usize| -> f64 {
            if v.is_empty() {
                0.0
            } else {
                v.iter().map(|m| m[d].success_rate()).sum::<f64>() / v.len() as f64
            }
        };
        println!(
            "  transfer->{:<8} mean zero_shot={:.3} ft_full={:.3} ft_quarter={:.3} scratch_quarter={:.3}",
            target.name(),
            mean(&zero_shot, target.id()),
            mean(&ft_full, target.id()),
            mean(&ft_quarter, target.id()),
            mean(&scratch_quarter, target.id())
        );
        transfer_json.push(format!(
            "{{\"target\": \"{}\", \"sources\": [{}], \"source_train_examples\": {}, \
             \"target_train_examples\": {}, \"quarter_train_examples\": {}, \"seeds\": [{}], \
             \"mean\": {{\"zero_shot\": {:.4}, \"ft_full\": {:.4}, \"ft_quarter\": {:.4}, \"scratch_quarter\": {:.4}}}}}",
            target.name(),
            sources
                .iter()
                .map(|d| format!("\"{}\"", d.name()))
                .collect::<Vec<_>>()
                .join(", "),
            src_samples.len(),
            tgt_samples.len(),
            quarter.len(),
            rows.join(", "),
            mean(&zero_shot, target.id()),
            mean(&ft_full, target.id()),
            mean(&ft_quarter, target.id()),
            mean(&scratch_quarter, target.id())
        ));
        let _ = ti;
    }
    println!("  transfer done in {:?}", t.elapsed());
    cond_json.push(format!("\"transfer\": [{}]", transfer_json.join(", ")));

    // --------------------------------------------------- summary ----------------
    let mean_over = |v: &Vec<[DomainMetrics; NDOM]>, d: usize| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().map(|m| m[d].success_rate()).sum::<f64>() / v.len() as f64
        }
    };
    let mean_macro = |v: &Vec<[DomainMetrics; NDOM]>| -> f64 {
        if v.is_empty() {
            0.0
        } else {
            v.iter().map(|m| macro_success(m)).sum::<f64>() / v.len() as f64
        }
    };
    let spec_mean: [f64; NDOM] = [
        mean_over(&spec_metrics, 0),
        mean_over(&spec_metrics, 1),
        mean_over(&spec_metrics, 2),
    ];
    let shared_mean: [f64; NDOM] = [
        mean_over(&shared_metrics, 0),
        mean_over(&shared_metrics, 1),
        mean_over(&shared_metrics, 2),
    ];
    let heads_mean: [f64; NDOM] = [
        mean_over(&heads_metrics, 0),
        mean_over(&heads_metrics, 1),
        mean_over(&heads_metrics, 2),
    ];
    println!("\n== summary (mean over {} seeds) ==", seeds.len());
    println!(
        "  specialist   algo {:.3} proof {:.3} algebra {:.3} macro {:.3}",
        spec_mean[0],
        spec_mean[1],
        spec_mean[2],
        (spec_mean[0] + spec_mean[1] + spec_mean[2]) / 3.0
    );
    println!(
        "  shared       algo {:.3} proof {:.3} algebra {:.3} macro {:.3}",
        shared_mean[0],
        shared_mean[1],
        shared_mean[2],
        mean_macro(&shared_metrics)
    );
    println!(
        "  shared+heads algo {:.3} proof {:.3} algebra {:.3} macro {:.3}",
        heads_mean[0],
        heads_mean[1],
        heads_mean[2],
        mean_macro(&heads_metrics)
    );
    println!("  negative transfer (shared - specialist):");
    for d in [Domain::Algo, Domain::Proof, Domain::Algebra] {
        println!(
            "    {:<8} {:+.3}",
            d.name(),
            shared_mean[d.id()] - spec_mean[d.id()]
        );
    }

    let json = format!(
        "{{\n  \"task\": \"R2-09\",\n  \"generated_at\": \"{}\",\n  \"config\": {{\"epochs\": {}, \
         \"lr\": {}, \"seeds\": {:?}, \"d_in\": {}, \"d_h\": {}, \"proof_bound\": {}, \
         \"algebra_bound\": {}}},\n  \
         \"manifests\": {{\"algo\": {{\"total\": {}, \"train\": {}, \"test\": {}}}, \
         \"proof\": {{\"total\": {}, \"train\": {}, \"eval_split\": \"val\", \"eval\": {}}}, \
         \"algebra\": {{\"train\": {}, \"test\": {}, \"test_digest\": \"{}\"}}}},\n  \
         \"samples\": {{\"algo\": {}, \"proof\": {}, \"algebra\": {}, \"total\": {}}},\n  \
         \"parameters\": {{\"shared\": {}, \"shared_heads\": {}, \"specialist\": {}}},\n  \
         \"baselines\": {},\n  \
         \"conditions\": {{{}}},\n  \
         \"summary\": {{\"specialist_mean\": [{:.4}, {:.4}, {:.4}], \
         \"shared_mean\": [{:.4}, {:.4}, {:.4}], \"shared_macro\": {:.4}, \
         \"shared_heads_mean\": [{:.4}, {:.4}, {:.4}], \"shared_heads_macro\": {:.4}, \
         \"negative_transfer\": [{:.4}, {:.4}, {:.4}], \"heads_negative_transfer\": [{:.4}, {:.4}, {:.4}]}}\n}}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        epochs,
        lr,
        seeds,
        D_IN,
        D_H,
        PROOF_BOUND,
        ALGEBRA_BOUND,
        algo_m.len(),
        algo_split(&algo_m, "train").len(),
        tests.algo.len(),
        proof_m.len(),
        proof_split(&proof_m, "train").len(),
        tests.proof.len(),
        alg_m.train.len(),
        alg_m.test.len(),
        algebra_digest(&alg_m.test),
        per_domain[0].len(),
        per_domain[1].len(),
        per_domain[2].len(),
        all.len(),
        p_shared,
        p_heads,
        p_shared,
        baselines_json,
        cond_json.join(", "),
        spec_mean[0],
        spec_mean[1],
        spec_mean[2],
        shared_mean[0],
        shared_mean[1],
        shared_mean[2],
        mean_macro(&shared_metrics),
        heads_mean[0],
        heads_mean[1],
        heads_mean[2],
        mean_macro(&heads_metrics),
        shared_mean[0] - spec_mean[0],
        shared_mean[1] - spec_mean[1],
        shared_mean[2] - spec_mean[2],
        heads_mean[0] - spec_mean[0],
        heads_mean[1] - spec_mean[1],
        heads_mean[2] - spec_mean[2]
    );
    std::fs::write(&out_path, &json).map_err(|e| format!("write {out_path}: {e}"))?;
    println!("\nwrote {out_path}");
    println!("elapsed {:?}", t0.elapsed());
    if let Some(k) = vm_hwm_kib() {
        println!("peak RSS {:.1} MiB", k as f64 / 1024.0);
    }
    Ok(())
}
