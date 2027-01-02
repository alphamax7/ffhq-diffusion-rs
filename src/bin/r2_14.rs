//! R2-14 — continual learning and catastrophic forgetting: the experiment driver.
//!
//! ```text
//! cargo run --release --bin r2_14 -- [out.json] [epochs] [lr] [seeds] [replay]
//! ```
//!
//! One shared R2-09 model (2979 parameters, one read-out head per domain) is trained on
//! three established R2 domains in the fixed order algo -> proof -> algebra, and the
//! accuracy on every domain is measured before training and after every step. The
//! conditions are: sequential fine-tuning, joint training on the union with the same
//! number of sample updates, one specialist per domain, and sequential training with a
//! replay buffer.

use std::time::Instant;

use ffhq_diffusion_rs::r2::continual::{self as cl, Matrix, Run, Suite};
use ffhq_diffusion_rs::r2::transfer::{self, Net};

fn matrix_json(m: &Matrix) -> String {
    let rows: Vec<String> = m
        .iter()
        .map(|r| format!("[{:.4}, {:.4}, {:.4}]", r[0], r[1], r[2]))
        .collect();
    format!("[{}]", rows.join(", "))
}

fn run_json(r: &Run) -> String {
    let m = &r.matrix;
    let log: Vec<String> = r
        .log
        .iter()
        .map(|l| {
            format!(
                "{{\"step\": {}, \"domain\": {}, \"updates\": {}, \"samples\": {}, \"replay\": {}, \
                 \"domains_seen\": {:?}}}",
                l.step, l.domain, l.updates, l.samples, l.replay, l.domains_seen
            )
        })
        .collect();
    format!(
        "\"matrix\": {}, \"acc\": {:.4}, \"bwt\": {:.4}, \"fwt\": {:.4}, \"forgetting\": {:.4}, \
         \"diagonal\": [{:.4}, {:.4}, {:.4}], \"updates\": {}, \"replay_used\": {}, \
         \"replay_bytes\": {}, \"log\": [{}]",
        matrix_json(m),
        cl::acc(m),
        cl::bwt(m),
        cl::fwt(m),
        cl::forgetting(m),
        cl::diagonal(m)[0],
        cl::diagonal(m)[1],
        cl::diagonal(m)[2],
        r.updates,
        r.replay_used,
        r.replay_bytes,
        log.join(", ")
    )
}

fn mean_matrix(ms: &[Matrix]) -> Matrix {
    let mut out = [[0.0f64; cl::NDOM]; cl::NDOM + 1];
    for m in ms {
        for i in 0..=cl::NDOM {
            for j in 0..cl::NDOM {
                out[i][j] += m[i][j];
            }
        }
    }
    let n = ms.len().max(1) as f64;
    for i in 0..=cl::NDOM {
        for j in 0..cl::NDOM {
            out[i][j] /= n;
        }
    }
    out
}

fn summary_json(ms: &[Matrix]) -> String {
    let mm = mean_matrix(ms);
    format!(
        "\"mean_matrix\": {}, \"acc\": {:.4}, \"bwt\": {:.4}, \"fwt\": {:.4}, \"forgetting\": {:.4}, \
         \"diagonal\": [{:.4}, {:.4}, {:.4}], \"final\": [{:.4}, {:.4}, {:.4}]",
        matrix_json(&mm),
        cl::acc(&mm),
        cl::bwt(&mm),
        cl::fwt(&mm),
        cl::forgetting(&mm),
        cl::diagonal(&mm)[0],
        cl::diagonal(&mm)[1],
        cl::diagonal(&mm)[2],
        mm[cl::NDOM][0],
        mm[cl::NDOM][1],
        mm[cl::NDOM][2]
    )
}

fn hard_json(h: &[[f64; 3]]) -> String {
    let n = h.len().max(1) as f64;
    let mut mean = [0.0f64; 3];
    for x in h {
        for j in 0..3 {
            mean[j] += x[j] / n;
        }
    }
    format!(
        "[{:.4}, {:.4}, {:.4}]",
        mean[0], mean[1], mean[2]
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "r2_14_results.json".to_string());
    let epochs: usize = args
        .get(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(cl::EPOCHS);
    let lr: f64 = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(cl::LR);
    let seeds: Vec<u64> = args
        .get(4)
        .map(|s| {
            s.split(',')
                .filter_map(|x| x.trim().parse::<u64>().ok())
                .collect()
        })
        .unwrap_or_else(|| vec![1, 2, 3]);
    let replay_n: usize = args
        .get(5)
        .and_then(|s| s.parse().ok())
        .unwrap_or(cl::REPLAY_PER_DOMAIN);

    let t0 = Instant::now();
    eprintln!("r2_14: building the manifests and the imitation samples ...");
    let suite: Suite = cl::build_suite();
    eprintln!(
        "r2_14: suite built in {:.1} s",
        t0.elapsed().as_secs_f64()
    );
    let sizes = suite.test.sizes();
    eprintln!(
        "r2_14: train samples algo {} proof {} algebra {}",
        suite.train[0].len(),
        suite.train[1].len(),
        suite.train[2].len()
    );
    eprintln!(
        "r2_14: test sizes algo {} proof {} algebra {} | hard {} {} {}",
        sizes[0], sizes[1], sizes[2], sizes[3], sizes[4], sizes[5]
    );

    let params_heads = Net::init(1, false).parameters();
    let params_tied = Net::init(1, true).parameters();

    // ---- the conditions -----------------------------------------------------------
    let mut seq_runs: Vec<Run> = Vec::new();
    let mut rep_runs: Vec<Run> = Vec::new();
    let mut joint_runs: Vec<Run> = Vec::new();
    let mut spec_runs: Vec<Vec<Run>> = Vec::new();
    let mut seq_hard: Vec<[f64; 3]> = Vec::new();
    let mut rep_hard: Vec<[f64; 3]> = Vec::new();
    let mut joint_hard: Vec<[f64; 3]> = Vec::new();
    let mut spec_hard: Vec<Vec<[f64; 3]>> = Vec::new();

    for &seed in seeds.iter() {
        let t = Instant::now();
        let seq = cl::sequential(seed, &suite, epochs, lr);
        let rep = cl::replay(seed, &suite, epochs, lr, replay_n);
        let joi = cl::joint(seed, &suite, epochs, lr);
        let mut specs: Vec<Run> = Vec::new();
        for d in 0..cl::NDOM {
            specs.push(cl::specialist(seed, &suite, d, epochs, lr));
        }
        seq_hard.push(suite.test.eval(&seq.net, true));
        rep_hard.push(suite.test.eval(&rep.net, true));
        joint_hard.push(suite.test.eval(&joi.net, true));
        spec_hard.push(
            (0..cl::NDOM)
                .map(|d| suite.test.eval(&specs[d].net, true))
                .collect(),
        );
        eprintln!(
            "r2_14: seed {} done ({:.1} s) sequential acc {:.3} bwt {:.3} | replay acc {:.3} \
             bwt {:.3} | joint acc {:.3}",
            seed,
            t.elapsed().as_secs_f64(),
            cl::acc(&seq.matrix),
            cl::bwt(&seq.matrix),
            cl::acc(&rep.matrix),
            cl::bwt(&rep.matrix),
            cl::acc(&joi.matrix)
        );
        seq_runs.push(seq);
        rep_runs.push(rep);
        joint_runs.push(joi);
        spec_runs.push(specs);
    }

    // ---- JSON ---------------------------------------------------------------------
    let mut json = String::new();
    json.push_str("{\n");
    json.push_str("  \"task\": \"R2-14\",\n");
    json.push_str(&format!("  \"epochs\": {},\n  \"lr\": {},\n", epochs, lr));
    json.push_str(&format!("  \"replay_per_domain\": {},\n", replay_n));
    json.push_str("  \"order\": [\"algo\", \"proof\", \"algebra\"],\n");
    json.push_str(&format!(
        "  \"parameters\": {{\"shared_heads\": {}, \"tied\": {}, \"trunk\": {}, \"heads\": {}, \
         \"candidate_width\": {}, \"hidden\": {}}},\n",
        params_heads,
        params_tied,
        transfer::D_H * transfer::D_IN + transfer::D_H,
        params_heads - (transfer::D_H * transfer::D_IN + transfer::D_H),
        transfer::D_IN,
        transfer::D_H
    ));
    json.push_str(&format!(
        "  \"data\": {{\"train_samples\": [{}, {}, {}], \"test_sizes\": [{}, {}, {}], \
         \"hard_sizes\": [{}, {}, {}], \"digests\": [\"{}\", \"{}\", \"{}\"]}},\n",
        suite.train[0].len(),
        suite.train[1].len(),
        suite.train[2].len(),
        sizes[0],
        sizes[1],
        sizes[2],
        sizes[3],
        sizes[4],
        sizes[5],
        suite.digests[0],
        suite.digests[1],
        suite.digests[2]
    ));

    json.push_str("  \"conditions\": {\n");
    // sequential
    let seq_seeds: Vec<String> = seeds
        .iter()
        .zip(seq_runs.iter())
        .map(|(s, r)| format!("      {{\"seed\": {}, {}}}", s, run_json(r)))
        .collect();
    json.push_str(&format!(
        "    \"sequential\": {{\"summary\": {{{}}}, \"seeds\": [\n{}\n    ]}},\n",
        summary_json(&seq_runs.iter().map(|r| r.matrix).collect::<Vec<_>>()),
        seq_seeds.join(",\n")
    ));
    // joint
    let joint_seeds: Vec<String> = seeds
        .iter()
        .zip(joint_runs.iter())
        .map(|(s, r)| format!("      {{\"seed\": {}, {}}}", s, run_json(r)))
        .collect();
    json.push_str(&format!(
        "    \"joint\": {{\"summary\": {{{}}}, \"seeds\": [\n{}\n    ]}},\n",
        summary_json(&joint_runs.iter().map(|r| r.matrix).collect::<Vec<_>>()),
        joint_seeds.join(",\n")
    ));
    // replay
    let rep_seeds: Vec<String> = seeds
        .iter()
        .zip(rep_runs.iter())
        .map(|(s, r)| format!("      {{\"seed\": {}, {}}}", s, run_json(r)))
        .collect();
    json.push_str(&format!(
        "    \"replay\": {{\"summary\": {{{}}}, \"seeds\": [\n{}\n    ]}},\n",
        summary_json(&rep_runs.iter().map(|r| r.matrix).collect::<Vec<_>>()),
        rep_seeds.join(",\n")
    ));
    // specialists: one model per domain
    let mut spec_own: Vec<Vec<f64>> = vec![Vec::new(); cl::NDOM];
    let mut spec_all: Vec<Vec<[f64; 3]>> = vec![Vec::new(); cl::NDOM];
    for specs in spec_runs.iter() {
        for d in 0..cl::NDOM {
            spec_own[d].push(specs[d].matrix[1][d]);
            spec_all[d].push(specs[d].matrix[1]);
        }
    }
    let spec_json: Vec<String> = (0..cl::NDOM)
        .map(|d| {
            let mean = spec_own[d].iter().sum::<f64>() / spec_own[d].len().max(1) as f64;
            let upd = spec_runs[0][d].updates;
            format!(
                "\"{}\": {{\"own_success\": {:.4}, \"success_per_seed\": {:?}, \"updates\": {}, \
                 \"full_vector\": {}}}",
                transfer::DOMAINS[d].name(),
                mean,
                spec_own[d],
                upd,
                hard_json(&spec_all[d])
            )
        })
        .collect();
    json.push_str(&format!(
        "    \"specialist\": {{{}}},\n",
        spec_json.join(", ")
    ));
    // untrained baseline
    json.push_str(&format!(
        "    \"untrained\": {{\"mean_matrix_row0\": {}}}\n",
        format!(
            "[{:.4}, {:.4}, {:.4}]",
            mean_matrix(&seq_runs.iter().map(|r| r.matrix).collect::<Vec<_>>())[0][0],
            mean_matrix(&seq_runs.iter().map(|r| r.matrix).collect::<Vec<_>>())[0][1],
            mean_matrix(&seq_runs.iter().map(|r| r.matrix).collect::<Vec<_>>())[0][2]
        )
    ));
    json.push_str("  },\n");

    // ---- held-out compositions -----------------------------------------------------
    json.push_str(&format!(
        "  \"hard\": {{\"sequential\": {}, \"joint\": {}, \"replay\": {}, \
         \"specialist_algo\": {}, \"specialist_proof\": {}, \"specialist_algebra\": {}}},\n",
        hard_json(&seq_hard),
        hard_json(&joint_hard),
        hard_json(&rep_hard),
        hard_json(&spec_hard.iter().map(|v| v[0]).collect::<Vec<_>>()),
        hard_json(&spec_hard.iter().map(|v| v[1]).collect::<Vec<_>>()),
        hard_json(&spec_hard.iter().map(|v| v[2]).collect::<Vec<_>>())
    ));
    json.push_str(&format!(
        "  \"runtime_s\": {:.1}\n",
        t0.elapsed().as_secs_f64()
    ));
    json.push_str("}\n");
    std::fs::write(&out_path, json).expect("write the results file");
    eprintln!("r2_14: wrote {} ({:.1} s)", out_path, t0.elapsed().as_secs_f64());
}
