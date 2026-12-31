//! Cycle 009: the frozen experiment manifest (machine-readable, versioned).
//!
//! The manifest records the pre-registered choices for the K2 experiment: the nominal
//! matched-compute candidates, the cost convention, the search bounds and tolerance, the
//! six split definitions, the seed policy, the training/evaluation protocol, the metrics,
//! the success criterion, the unresolved blockers and the gate status.
//!
//! It never invents a measured value: dataset hashes, the generation seed and the audit
//! report stay `null` until `k2 audit` fills them.

use super::cost;
use super::json::Json;
use super::model::{Cln0, Cln0Config, Deep, DeepConfig, Looped, LoopedConfig};

/// Manifest schema version.
pub const SCHEMA_VERSION: u32 = 1;
/// The cycle that produced this manifest.
pub const CYCLE: u32 = 9;
/// The FFHQ `main` head this cycle was written against (Cycle 008 head).
pub const FFHQ_BASE_COMMIT: &str = "e44e81855910a09a8287a2cac36d2d752de8ffad";
/// The `ai_research` instruction commit this cycle implements.
pub const RESEARCH_INSTRUCTION_SHA: &str = "befa48e3f7f60220884efb408ec0db333ca2801c";
/// The matching tolerance the candidates were selected under.
pub const MATCH_TOLERANCE: f64 = 0.02;

/// Manifest schema version of the Cycle 010 final (frozen) manifest.
pub const SCHEMA_VERSION_FINAL: u32 = 2;
/// The Cycle 010 (final) cycle number.
pub const CYCLE_FINAL: u32 = 10;
/// The FFHQ `main` head Cycle 010 was written against (Cycle 009 head).
pub const FFHQ_CYCLE009_COMMIT: &str = "c1605315d7caf9f013843d0bc3f725e9b9c5af33";
/// The `ai_research` instruction commit of Cycle 010 (the final cycle).
pub const RESEARCH_INSTRUCTION_SHA_010: &str = "7a555fed16e43f5312ef88c1484cbc3f237177a5";

/// The nominal matched-compute CLN-0 candidate (d 16, k 8, heads 2, cycles 14, ff 32,
/// enc_hops 2): 6,593 parameters, 755,216 dense-equivalent MACs per example.
pub fn nominal_cln0() -> Cln0Config {
    Cln0Config {
        slots: 32,
        d: 16,
        k: 8,
        heads: 2,
        cycles: 14,
        d_ff: 32,
        enc_hops: 2,
    }
}

/// The nominal matched-compute looped Transformer candidate (d 16, heads 2, cycles 7,
/// ff 32, enc_hops 2): 3,329 parameters, 755,216 dense-equivalent MACs per example.
pub fn nominal_looped() -> LoopedConfig {
    LoopedConfig {
        slots: 32,
        d: 16,
        heads: 2,
        cycles: 7,
        d_ff: 32,
        enc_hops: 2,
    }
}

/// The nominal matched-compute deep Transformer candidate (d 16, heads 2, layers 7,
/// ff 32, enc_hops 2): 16,257 parameters, 755,216 dense-equivalent MACs per example.
pub fn nominal_deep() -> DeepConfig {
    DeepConfig {
        slots: 32,
        d: 16,
        heads: 2,
        layers: 7,
        d_ff: 32,
        enc_hops: 2,
    }
}

fn cln0_json(c: &Cln0Config) -> Json {
    let mut o = Json::obj();
    o.set("slots", Json::uint(c.slots as u64));
    o.set("d", Json::uint(c.d as u64));
    o.set("k", Json::uint(c.k as u64));
    o.set("heads", Json::uint(c.heads as u64));
    o.set("cycles", Json::uint(c.cycles as u64));
    o.set("d_ff", Json::uint(c.d_ff as u64));
    o.set("enc_hops", Json::uint(c.enc_hops as u64));
    o
}

fn looped_json(c: &LoopedConfig) -> Json {
    let mut o = Json::obj();
    o.set("slots", Json::uint(c.slots as u64));
    o.set("d", Json::uint(c.d as u64));
    o.set("heads", Json::uint(c.heads as u64));
    o.set("cycles", Json::uint(c.cycles as u64));
    o.set("d_ff", Json::uint(c.d_ff as u64));
    o.set("enc_hops", Json::uint(c.enc_hops as u64));
    o
}

fn deep_json(c: &DeepConfig) -> Json {
    let mut o = Json::obj();
    o.set("slots", Json::uint(c.slots as u64));
    o.set("d", Json::uint(c.d as u64));
    o.set("heads", Json::uint(c.heads as u64));
    o.set("layers", Json::uint(c.layers as u64));
    o.set("d_ff", Json::uint(c.d_ff as u64));
    o.set("enc_hops", Json::uint(c.enc_hops as u64));
    o
}

fn candidate(family: &str, config: Json, params: usize, macs: u64) -> Json {
    let mut o = Json::obj();
    o.set("family", Json::str(family));
    o.set("config", config);
    o.set("params", Json::uint(params as u64));
    o.set("dense_equiv_macs_per_example", Json::uint(macs));
    o.set("nominal_flops_per_example", Json::uint(macs * 2));
    o
}

fn split_json(name: &str, spec: &super::graph::SplitSpec) -> Json {
    let mut o = Json::obj();
    o.set("name", Json::str(name));
    o.set("n_min", Json::uint(spec.n_min as u64));
    o.set("n_max", Json::uint(spec.n_max as u64));
    let mut p = Json::arr();
    for x in spec.paths {
        p.push(Json::uint(*x as u64));
    }
    o.set("paths", p);
    // f32 0.8 prints as 0.800000011920929; round so the manifest carries 0.8
    let epn = (spec.extra_per_node as f64 * 1e6).round() / 1e6;
    o.set("extra_per_node", Json::num(epn));
    o
}

fn str_arr(items: &[&str]) -> Json {
    let mut a = Json::arr();
    for s in items {
        a.push(Json::str(s));
    }
    a
}

/// The six frozen split definitions, in generation order.
pub fn splits_json() -> Json {
    use super::graph::{STRESS, TEST, TEST_LEN, TRAIN, VAL, VAL_LEN};
    let mut a = Json::arr();
    a.push(split_json("train", &TRAIN));
    a.push(split_json("val", &VAL));
    a.push(split_json("test", &TEST));
    a.push(split_json("val_len", &VAL_LEN));
    a.push(split_json("test_len", &TEST_LEN));
    a.push(split_json("stress", &STRESS));
    a
}

fn obj_mut<'a>(j: &'a mut Json, key: &str) -> Option<&'a mut Json> {
    match j {
        Json::Obj(o) => o.iter_mut().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// Build the Cycle 009 manifest.
pub fn manifest() -> Json {
    let c0 = nominal_cln0();
    let lp = nominal_looped();
    let dp = nominal_deep();
    let macs0 = cost::cln0_cost(&c0).total;
    let macsl = cost::looped_cost(&lp).total;
    let macsd = cost::deep_cost(&dp).total;
    let (nc, nl, nd) = cost::candidate_counts();

    let mut m = Json::obj();
    m.set("schema_version", Json::uint(SCHEMA_VERSION as u64));
    m.set("cycle", Json::uint(CYCLE as u64));
    m.set("status", Json::str("frozen_pending_cycle_010_authorization"));
    m.set("ffhq_base_commit", Json::str(FFHQ_BASE_COMMIT));
    m.set("research_instruction_sha", Json::str(RESEARCH_INSTRUCTION_SHA));

    let mut g = Json::obj();
    g.set("version", Json::str(super::graph::GENERATOR_VERSION));
    g.set("dataset_format", Json::str("K2D1"));
    g.set("split_file_order", str_arr(&super::audit::SPLIT_NAMES));
    g.set("seed", Json::Null);
    g.set(
        "seed_note",
        Json::str("the seed is a `k2 gen --seed N` argument; K2D1 files do not store it"),
    );
    m.set("generator", g);

    let mut cands = Json::arr();
    cands.push(candidate("cln0", cln0_json(&c0), Cln0::init(c0, 0).n_params(), macs0));
    cands.push(candidate("looped", looped_json(&lp), Looped::init(lp, 0).n_params(), macsl));
    cands.push(candidate("deep", deep_json(&dp), Deep::init(dp, 0).n_params(), macsd));
    m.set("candidates", cands);

    let mut c = Json::obj();
    c.set("mode", Json::str("dense_equivalent_matrix_product_macs"));
    c.set("convention", Json::str("1 MAC = 2 nominal FLOPs"));
    c.set(
        "encoder_aggregation_charge",
        Json::str("L*L*d per hop: a dense upper bound, not the executed work"),
    );
    c.set(
        "graph_dependent_mode",
        Json::str("reported separately (k2 cost --edges N --nzflags N); adjacency additions stay out of the MAC total"),
    );
    c.set(
        "excluded",
        str_arr(&[
            "bias and residual additions",
            "LayerNorm",
            "SiLU",
            "softmax",
            "key mask",
            "masked mean readout",
            "memory movement",
        ]),
    );
    m.set("cost", c);

    let mut mt = Json::obj();
    mt.set("tolerance", Json::num(MATCH_TOLERANCE));
    mt.set(
        "tie_break",
        Json::str("smallest max relative deviation, then smallest budget, then enumeration order"),
    );
    let mut grid = Json::obj();
    grid.set("slots", Json::uint(32));
    let mut gd = Json::arr();
    for x in cost::GRID_D {
        gd.push(Json::uint(*x as u64));
    }
    grid.set("d", gd);
    let mut gff = Json::arr();
    for x in cost::GRID_FF_MULT {
        gff.push(Json::uint(*x as u64));
    }
    grid.set("ff_mult", gff);
    let mut gh = Json::arr();
    for x in cost::GRID_HEADS {
        gh.push(Json::uint(*x as u64));
    }
    grid.set("heads", gh);
    let mut ghop = Json::arr();
    for x in cost::GRID_HOPS {
        ghop.push(Json::uint(*x as u64));
    }
    grid.set("hops", ghop);
    let mut gk = Json::arr();
    for x in cost::GRID_K {
        gk.push(Json::uint(*x as u64));
    }
    grid.set("k", gk);
    mt.set("grid", grid);
    let mut b = Json::obj();
    b.set("cln0_cycles", Json::uint(cost::MAX_CYCLES as u64));
    b.set("looped_cycles", Json::uint(cost::MAX_CYCLES as u64));
    b.set("deep_layers", Json::uint(cost::MAX_LAYERS as u64));
    mt.set("bounds", b);
    let mut cc = Json::obj();
    cc.set("cln0", Json::uint(nc as u64));
    cc.set("looped", Json::uint(nl as u64));
    cc.set("deep", Json::uint(nd as u64));
    mt.set("candidate_counts", cc);
    mt.set("feasible_triples", Json::uint(cost::enumerate_matched(MATCH_TOLERANCE).len() as u64));
    mt.set("selected_worst_relative_deviation", Json::num(0.0));
    mt.set(
        "report_command",
        Json::str("cargo run --release --bin k2 -- match --tol 0.02 --out k2match.json"),
    );
    m.set("matching", mt);

    m.set("splits", splits_json());

    let mut meas = Json::obj();
    meas.set("dataset_seed", Json::Null);
    let mut sh = Json::obj();
    for name in super::audit::SPLIT_NAMES {
        sh.set(name, Json::Null);
    }
    meas.set("split_hashes_fnv1a64", sh);
    meas.set("audit_report", Json::Null);
    meas.set(
        "note",
        Json::str("null until `k2 audit --data k2data --out k2/audit_report.json` is run on generated data"),
    );
    m.set("measured", meas);

    let mut sp = Json::obj();
    let mut seeds = Json::arr();
    for s in 1..=5u64 {
        seeds.push(Json::uint(s));
    }
    sp.set("training_seeds", seeds);
    sp.set(
        "init_seed",
        Json::str("the --seed value, passed to Cln0/Looped/Deep::init"),
    );
    sp.set(
        "slot_map_rng_seed",
        Json::str("seed ^ 0x5eed (k2 train: node -> slot map for every split)"),
    );
    sp.set(
        "data_order_rng_seed",
        Json::str("seed ^ 0x9e3779b97f4a7c15 (k2 train: shuffle per epoch)"),
    );
    sp.set("data_generation_seed", Json::Null);
    m.set("seed_policy", sp);

    let mut tr = Json::obj();
    tr.set(
        "optimizer",
        Json::str("AdamW (adamw_step: beta1 0.9, beta2 0.999, eps 1e-8, weight_decay 0.01)"),
    );
    tr.set("learning_rate", Json::num(0.001));
    tr.set("lr_schedule", Json::str("constant: no warmup, no decay"));
    tr.set("batch_size", Json::uint(32));
    tr.set("steps", Json::uint(2000));
    tr.set("eval_every", Json::uint(200));
    tr.set("gradient_clipping", Json::Null);
    tr.set(
        "checkpoint_selection",
        Json::str("final step (no validation-based selection is implemented)"),
    );
    tr.set("early_stopping", Json::Null);
    tr.set(
        "test_access_during_training",
        Json::str("off: pass --no-test to k2 train (added in Cycle 009)"),
    );
    tr.set(
        "budget_matching",
        Json::str("matched by steps, batch size and data order; NOT matched by training compute"),
    );
    tr.set(
        "provisional_fields",
        str_arr(&["learning_rate", "batch_size", "steps", "eval_every"]),
    );
    let mut proto = Json::obj();
    proto.set("training", tr);

    let mut ev = Json::obj();
    ev.set(
        "primary_metric",
        Json::str("binary accuracy on the graph-size test slice (24-32 active nodes, path lengths 2,4,6,8)"),
    );
    ev.set(
        "secondary_metrics",
        str_arr(&[
            "reachable_accuracy",
            "unreachable_accuracy",
            "per_size_bucket_accuracy",
            "per_path_bucket_accuracy",
            "path_length_extrapolation_accuracy",
            "combined_stress_accuracy",
            "adversarial_holdout_accuracy",
            "accuracy_vs_compute",
        ]),
    );
    ev.set("decision_rule", Json::str("logit > 0 means reachable"));
    ev.set(
        "aggregation",
        Json::str("per-seed accuracy on the same frozen examples, then mean over seeds; per-example predictions kept"),
    );
    ev.set(
        "test_access",
        Json::str("only after the protocol is frozen and every seed is trained with --no-test"),
    );
    ev.set("clrs30", Json::str("excluded from this cycle"));
    proto.set("evaluation", ev);

    let mut st = Json::obj();
    st.set(
        "resampling_unit",
        Json::str("seed (cluster), then example within seed"),
    );
    st.set(
        "interval",
        Json::str("95% percentile interval over 10000 hierarchical bootstrap resamples"),
    );
    st.set(
        "independence",
        Json::str("seeds are the independent unit; seed-example predictions are not independent"),
    );
    proto.set("statistics", st);
    m.set("protocol", proto);

    let mut cr = Json::obj();
    cr.set("min_mean_paired_gain", Json::num(0.05));
    cr.set(
        "comparison",
        Json::str("CLN-0 minus each neural baseline, paired on the same frozen examples and seeds"),
    );
    cr.set("interval", Json::str("95% interval for each paired difference entirely above zero"));
    cr.set("min_seeds", Json::uint(5));
    cr.set(
        "preconditions",
        str_arr(&[
            "generator/oracle audit clean",
            "no cross-split leakage",
            "no degree-only shortcut",
        ]),
    );
    m.set("success_criterion", cr);

    m.set(
        "unresolved",
        str_arr(&[
            "k2 train evaluates the test split at the end of every run unless --no-test is passed; the pilot must pass it",
            "no gradient clipping, LR schedule, early stopping or validation-based checkpoint selection in k2 train",
            "training budgets are matched by steps only; parameter counts differ (6,593 / 3,329 / 16,257)",
            "dataset seed and split hashes are not stored in K2D1 files: fill measured.* from k2 audit --data k2data",
            "no adversarial holdout slice (cycles, distractor branches, high-degree endpoints) in the generator",
            "per-seed and per-example prediction artifacts are not saved by k2 train yet",
            "the audit has not been run in this cycle: the sandbox has no Rust toolchain; the user runs it on Windows",
            "split sample counts are not frozen in this manifest: k2 gen defaults are 10000/2000/2000/2000/2000/2000",
        ]),
    );

    let mut gate = Json::obj();
    gate.set("pilot_authorized", Json::bool(false));
    gate.set(
        "reason",
        Json::str("Cycle 010 review, after user-run Rust test output for this commit"),
    );
    m.set("gate", gate);

    m
}

/// Build the Cycle 010 final (frozen) manifest: the Cycle 009 manifest plus the
/// adversarial slices, the implemented pipeline fields, the changes since Cycle 009, the
/// frozen-artifact record and the terminal outcome (null until reported).
pub fn final_manifest() -> Json {
    let mut m = manifest();
    m.set("schema_version", Json::uint(SCHEMA_VERSION_FINAL as u64));
    m.set("cycle", Json::uint(CYCLE_FINAL as u64));
    m.set("status", Json::str("frozen_final"));
    m.set("ffhq_base_commit", Json::str(FFHQ_CYCLE009_COMMIT));
    m.set("research_instruction_sha", Json::str(RESEARCH_INSTRUCTION_SHA_010));

    if let Some(g) = obj_mut(&mut m, "generator") {
        let mut adv = Json::arr();
        for name in super::graph::ADV_NAMES {
            adv.push(Json::str(name));
        }
        g.set("adversarial_slices", adv);
    }

    let mut adv = Json::arr();
    for (name, prop) in [
        ("adv_cycles", "positives contain a directed cycle"),
        ("adv_branch", "positives have a dead-end branch reachable from the source"),
        ("adv_highdeg", "positives have source out-degree and target in-degree >= 4"),
        ("adv_degmatch", "degree-preserving reachable/unreachable pairs at test size"),
    ] {
        let mut o = Json::obj();
        o.set("name", Json::str(name));
        o.set("n_min", Json::uint(24));
        o.set("n_max", Json::uint(32));
        let mut p = Json::arr();
        for x in [2u64, 4, 6, 8] {
            p.push(Json::uint(x));
        }
        o.set("paths", p);
        o.set("property", Json::str(prop));
        o.set("evaluation_only", Json::bool(true));
        adv.push(o);
    }
    m.set("adversarial_slices", adv);

    if let Some(p) = obj_mut(&mut m, "protocol") {
        if let Some(tr) = obj_mut(p, "training") {
            tr.set(
                "checkpoint_selection",
                Json::str("best validation accuracy, earliest step on ties (implemented in Cycle 010)"),
            );
            tr.set(
                "test_access_during_training",
                Json::str("off: k2 train --no-test; k2 eval refuses every held-out split (all but train and val) without --allow-test"),
            );
            tr.set(
                "prediction_export",
                Json::str("k2 eval --data DIR --ckpt FILE --split NAME --out FILE"),
            );
        }
        if let Some(st) = obj_mut(p, "statistics") {
            st.set("bootstrap_reps", Json::uint(10000));
            st.set("rng_seed", Json::uint(0x5eed_0101));
        }
    }

    m.set(
        "changes_from_cycle_009",
        str_arr(&[
            "exact directed colour-preserving isomorphism decides every 1-WL relabelled-duplicate candidate",
            "audit report records provenance: command, environment, generation seed, per-split RNG start states, commit",
            "four adversarial holdout slices added (cycles, distractor branch, high-degree endpoints, degree-matched)",
            "shortcut baseline reports fit split, deterministic fit, and a 1000-rep example-bootstrap 95% interval",
            "k2 train selects the checkpoint by validation accuracy (earliest step on ties) instead of the final step",
            "k2 eval exports per-example predictions and per-slice metrics; refuses every held-out split without --allow-test",
            "k2 gen writes the adversarial slices after the six primary splits (the primary RNG stream is unchanged)",
            "k2 manifest --final --fill fills measured hashes and seed from the audit report; k2 manifest --hash prints the SHA-256",
        ]),
    );

    let mut frozen = Json::obj();
    frozen.set("cycle", Json::uint(CYCLE_FINAL as u64));
    frozen.set("manifest_file", Json::str("k2/CYCLE010_MANIFEST.json"));
    frozen.set("manifest_sha256_file", Json::str("k2/CYCLE010_MANIFEST.sha256"));
    frozen.set("protocol_file", Json::str("k2/PROTOCOL.md"));
    frozen.set("data_dir", Json::str("k2data"));
    frozen.set("artifacts_dir", Json::str("runs"));
    frozen.set("note", Json::str("hashes of the manifest and the protocol are recorded in k2/CYCLE010_MANIFEST.sha256; dataset hashes come from k2 audit (measured.*)"));
    m.set("frozen", frozen);

    m.set("outcome", Json::Null);

    m.set(
        "unresolved",
        str_arr(&[
            "training budgets are matched by steps only; parameter counts differ (6,593 / 3,329 / 16,257)",
            "dataset seed and split hashes are not stored in K2D1 files: fill measured.* with k2 manifest --final --fill",
            "split sample counts are not frozen in this manifest: k2 gen defaults are 10000/2000/2000/2000/2000/2000 and 2000 adversarial",
            "the audit and the training runs are executed by the user on Windows: the sandbox has no Rust toolchain or GPU",
            "outcome is null until the user-run evidence is reported (A completed experiment or B inconclusive closeout)",
            "CLRS-30 is out of scope for this cycle",
        ]),
    );

    if let Some(meas) = obj_mut(&mut m, "measured") {
        let mut ah = Json::obj();
        for name in super::graph::ADV_NAMES {
            ah.set(name, Json::Null);
        }
        meas.set("adversarial_hashes_fnv1a64", ah);
        meas.set("audit_report_sha256", Json::Null);
    }

    if let Some(g) = obj_mut(&mut m, "gate") {
        g.set("pilot_authorized", Json::bool(true));
        g.set(
            "reason",
            Json::str("Cycle 010 confirmatory run: training and evaluation are authorized behind Gate A and Gate B"),
        );
    }
    m
}

/// Fill the `measured` section of a manifest from an audit report (`k2 audit --out`).
/// Only measured values are written; a missing value stays null. Returns the fields set.
pub fn fill_measured(m: &mut Json, audit: &Json, audit_sha256: &str) -> Vec<String> {
    let mut filled = Vec::new();
    let Some(meas) = obj_mut(m, "measured") else {
        return filled;
    };
    let seed = audit
        .get("provenance")
        .and_then(|p| p.get("generation_seed"))
        .and_then(|v| v.as_u64());
    if let Some(sd) = seed {
        meas.set("dataset_seed", Json::uint(sd));
        filled.push("measured.dataset_seed".to_string());
    }
    let mut hashes: Vec<(String, String)> = Vec::new();
    if let Some(splits) = audit.get("splits").and_then(|v| v.as_arr()) {
        for sp in splits {
            if let (Some(name), Some(h)) = (
                sp.get("name").and_then(|v| v.as_str()),
                sp.get("hash_fnv1a64").and_then(|v| v.as_str()),
            ) {
                hashes.push((name.to_string(), h.to_string()));
            }
        }
    }
    if !hashes.is_empty() {
        if let Some(sh) = obj_mut(meas, "split_hashes_fnv1a64") {
            for (name, h) in &hashes {
                sh.set(name, Json::str(h));
                filled.push(format!("measured.split_hashes_fnv1a64.{name}"));
            }
        }
    }
    let mut adv_hashes: Vec<(String, String)> = Vec::new();
    if let Some(splits) = audit.get("adversarial").and_then(|v| v.as_arr()) {
        for sp in splits {
            if let (Some(name), Some(h)) = (
                sp.get("name").and_then(|v| v.as_str()),
                sp.get("hash_fnv1a64").and_then(|v| v.as_str()),
            ) {
                adv_hashes.push((name.to_string(), h.to_string()));
            }
        }
    }
    if !adv_hashes.is_empty() {
        let mut ah = Json::obj();
        for (name, h) in &adv_hashes {
            ah.set(name, Json::str(h));
            filled.push(format!("measured.adversarial_hashes_fnv1a64.{name}"));
        }
        meas.set("adversarial_hashes_fnv1a64", ah);
    }
    meas.set("audit_report_sha256", Json::str(audit_sha256));
    filled.push("measured.audit_report_sha256".to_string());
    filled
}

// ---------------------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------------------

fn cfg_u(cfg: &Json, key: &str, errs: &mut Vec<String>) -> Option<usize> {
    match cfg.get(key).and_then(|v| v.as_u64()) {
        Some(x) => Some(x as usize),
        None => {
            errs.push(format!("candidate.config.{key} must be a non-negative integer"));
            None
        }
    }
}

fn is_sha(v: Option<&Json>) -> bool {
    match v.and_then(|x| x.as_str()) {
        Some(s) => s.len() == 40 && s.chars().all(|c| c.is_ascii_hexdigit()),
        None => false,
    }
}

fn check_candidate(c: &Json, errs: &mut Vec<String>) {
    let fam = match c.get("family").and_then(|v| v.as_str()) {
        Some(f) => f.to_string(),
        None => {
            errs.push("candidate.family must be a string".to_string());
            return;
        }
    };
    let cfg = match c.get("config") {
        Some(v) => v,
        None => {
            errs.push(format!("candidate {fam}: missing config"));
            return;
        }
    };
    let params = c.get("params").and_then(|v| v.as_u64());
    let macs = c.get("dense_equiv_macs_per_example").and_then(|v| v.as_u64());
    let flops = c.get("nominal_flops_per_example").and_then(|v| v.as_u64());
    let slots = match cfg_u(cfg, "slots", errs) {
        Some(x) => x,
        None => return,
    };
    let d = match cfg_u(cfg, "d", errs) {
        Some(x) => x,
        None => return,
    };
    let heads = match cfg_u(cfg, "heads", errs) {
        Some(x) => x,
        None => return,
    };
    let d_ff = match cfg_u(cfg, "d_ff", errs) {
        Some(x) => x,
        None => return,
    };
    let enc_hops = match cfg_u(cfg, "enc_hops", errs) {
        Some(x) => x,
        None => return,
    };
    if slots != 32 {
        errs.push(format!("candidate {fam}: slots must be 32"));
    }
    if heads == 0 || d % heads != 0 {
        errs.push(format!("candidate {fam}: heads must divide d"));
    }
    if enc_hops == 0 {
        errs.push(format!("candidate {fam}: enc_hops must be >= 1"));
    }
    let (want_params, want_macs) = match fam.as_str() {
        "cln0" => {
            let k = match cfg_u(cfg, "k", errs) {
                Some(x) => x,
                None => return,
            };
            let cycles = match cfg_u(cfg, "cycles", errs) {
                Some(x) => x,
                None => return,
            };
            if cycles == 0 || cycles > cost::MAX_CYCLES {
                errs.push(format!("candidate {fam}: cycles out of 1..={}", cost::MAX_CYCLES));
            }
            let c = Cln0Config {
                slots,
                d,
                k,
                heads,
                cycles,
                d_ff,
                enc_hops,
            };
            (Cln0::init(c, 0).n_params() as u64, cost::cln0_cost(&c).total)
        }
        "looped" => {
            let cycles = match cfg_u(cfg, "cycles", errs) {
                Some(x) => x,
                None => return,
            };
            if cycles == 0 || cycles > cost::MAX_CYCLES {
                errs.push(format!("candidate {fam}: cycles out of 1..={}", cost::MAX_CYCLES));
            }
            let c = LoopedConfig {
                slots,
                d,
                heads,
                cycles,
                d_ff,
                enc_hops,
            };
            (Looped::init(c, 0).n_params() as u64, cost::looped_cost(&c).total)
        }
        "deep" => {
            let layers = match cfg_u(cfg, "layers", errs) {
                Some(x) => x,
                None => return,
            };
            if layers == 0 || layers > cost::MAX_LAYERS {
                errs.push(format!("candidate {fam}: layers out of 1..={}", cost::MAX_LAYERS));
            }
            let c = DeepConfig {
                slots,
                d,
                heads,
                layers,
                d_ff,
                enc_hops,
            };
            (Deep::init(c, 0).n_params() as u64, cost::deep_cost(&c).total)
        }
        other => {
            errs.push(format!("unknown candidate family {other}"));
            return;
        }
    };
    if params != Some(want_params) {
        errs.push(format!(
            "candidate {fam}: params {params:?} != measured {want_params}"
        ));
    }
    if macs != Some(want_macs) {
        errs.push(format!(
            "candidate {fam}: dense_equiv_macs_per_example {macs:?} != measured {want_macs}"
        ));
    }
    if let Some(m) = macs {
        if flops != Some(m * 2) {
            errs.push(format!(
                "candidate {fam}: nominal_flops_per_example must be 2 x the MACs"
            ));
        }
    }
}

/// Check a parsed manifest. Returns a list of problems (empty = valid).
pub fn validate(m: &Json) -> Vec<String> {
    let mut errs: Vec<String> = Vec::new();
    if m.as_obj().is_none() {
        errs.push("manifest is not a JSON object".to_string());
        return errs;
    }
    let sv = m.get("schema_version").and_then(|v| v.as_u64());
    let cy = m.get("cycle").and_then(|v| v.as_u64());
    let final_schema = sv == Some(SCHEMA_VERSION_FINAL as u64);
    match (sv, cy) {
        (Some(a), Some(b))
            if (a == SCHEMA_VERSION as u64 && b == CYCLE as u64)
                || (a == SCHEMA_VERSION_FINAL as u64 && b == CYCLE_FINAL as u64) => {}
        _ => errs.push(format!(
            "schema_version/cycle must be ({SCHEMA_VERSION}, {CYCLE}) or ({SCHEMA_VERSION_FINAL}, {CYCLE_FINAL})"
        )),
    }
    if final_schema {
        if m.get("ffhq_base_commit").and_then(|v| v.as_str()) != Some(FFHQ_CYCLE009_COMMIT) {
            errs.push(format!("ffhq_base_commit must be {FFHQ_CYCLE009_COMMIT}"));
        }
        if m.get("research_instruction_sha").and_then(|v| v.as_str())
            != Some(RESEARCH_INSTRUCTION_SHA_010)
        {
            errs.push(format!(
                "research_instruction_sha must be {RESEARCH_INSTRUCTION_SHA_010}"
            ));
        }
        match m.get("changes_from_cycle_009").and_then(|v| v.as_arr()) {
            Some(a) if !a.is_empty() => {}
            _ => errs.push("changes_from_cycle_009 must be a non-empty array".to_string()),
        }
        match m.get("frozen") {
            Some(f) => {
                if f.get("manifest_file").and_then(|v| v.as_str()).is_none() {
                    errs.push("frozen.manifest_file must be a string".to_string());
                }
            }
            None => errs.push("missing frozen".to_string()),
        }
        match m.get("outcome") {
            Some(v) if v.is_null() => {}
            Some(v) if matches!(v.as_str(), Some("A") | Some("B")) => {}
            _ => errs.push("outcome must be null, \"A\" or \"B\"".to_string()),
        }
        match m.get("adversarial_slices").and_then(|v| v.as_arr()) {
            Some(a) if a.len() == 4 => {}
            _ => errs.push("adversarial_slices must list the 4 holdout slices".to_string()),
        }
    }
    if !is_sha(m.get("ffhq_base_commit")) {
        errs.push("ffhq_base_commit must be a 40-character hex SHA".to_string());
    }
    if !is_sha(m.get("research_instruction_sha")) {
        errs.push("research_instruction_sha must be a 40-character hex SHA".to_string());
    }

    match m.get("generator") {
        Some(g) => {
            if g.get("version").and_then(|v| v.as_str()) != Some(super::graph::GENERATOR_VERSION) {
                errs.push(format!(
                    "generator.version must be {}",
                    super::graph::GENERATOR_VERSION
                ));
            }
            if g.get("dataset_format").and_then(|v| v.as_str()) != Some("K2D1") {
                errs.push("generator.dataset_format must be K2D1".to_string());
            }
            match g.get("seed") {
                Some(v) if v.is_null() || v.as_u64().is_some() => {}
                _ => errs.push("generator.seed must be null or an integer".to_string()),
            }
        }
        None => errs.push("missing generator".to_string()),
    }

    match m.get("candidates").and_then(|v| v.as_arr()) {
        Some(a) if a.len() == 3 => {
            for c in a {
                check_candidate(c, &mut errs);
            }
            // the three candidates must be matched within the tolerance
            let macs: Vec<u64> = a
                .iter()
                .map(|c| c.get("dense_equiv_macs_per_example").and_then(|v| v.as_u64()).unwrap_or(0))
                .collect();
            if let (Some(lo), Some(hi)) = (macs.iter().min(), macs.iter().max()) {
                if *lo > 0 && (*hi - *lo) as f64 / (*lo as f64) > MATCH_TOLERANCE {
                    errs.push("candidates are not matched within the tolerance".to_string());
                }
            }
        }
        _ => errs.push("candidates must be an array of 3 objects".to_string()),
    }

    match m.get("cost") {
        Some(c) => {
            if c.get("mode").and_then(|v| v.as_str()) != Some("dense_equivalent_matrix_product_macs") {
                errs.push("cost.mode must be dense_equivalent_matrix_product_macs".to_string());
            }
            if c.get("convention").and_then(|v| v.as_str()) != Some("1 MAC = 2 nominal FLOPs") {
                errs.push("cost.convention must be \"1 MAC = 2 nominal FLOPs\"".to_string());
            }
        }
        None => errs.push("missing cost".to_string()),
    }

    match m.get("matching") {
        Some(mt) => {
            if mt.get("tolerance").and_then(|v| v.as_f64()) != Some(MATCH_TOLERANCE) {
                errs.push(format!("matching.tolerance must be {MATCH_TOLERANCE}"));
            }
            match mt.get("bounds") {
                Some(b) => {
                    if b.get("cln0_cycles").and_then(|v| v.as_u64()) != Some(cost::MAX_CYCLES as u64) {
                        errs.push("matching.bounds.cln0_cycles mismatch".to_string());
                    }
                    if b.get("looped_cycles").and_then(|v| v.as_u64()) != Some(cost::MAX_CYCLES as u64) {
                        errs.push("matching.bounds.looped_cycles mismatch".to_string());
                    }
                    if b.get("deep_layers").and_then(|v| v.as_u64()) != Some(cost::MAX_LAYERS as u64) {
                        errs.push("matching.bounds.deep_layers mismatch".to_string());
                    }
                }
                None => errs.push("matching.bounds missing".to_string()),
            }
            let (nc, nl, nd) = cost::candidate_counts();
            match mt.get("candidate_counts") {
                Some(c) => {
                    if c.get("cln0").and_then(|v| v.as_u64()) != Some(nc as u64)
                        || c.get("looped").and_then(|v| v.as_u64()) != Some(nl as u64)
                        || c.get("deep").and_then(|v| v.as_u64()) != Some(nd as u64)
                    {
                        errs.push(format!(
                            "matching.candidate_counts must be cln0 {nc}, looped {nl}, deep {nd}"
                        ));
                    }
                }
                None => errs.push("matching.candidate_counts missing".to_string()),
            }
        }
        None => errs.push("missing matching".to_string()),
    }

    match m.get("splits").and_then(|v| v.as_arr()) {
        Some(a) => {
            let want = splits_json();
            let want = want.as_arr().unwrap_or(&[]);
            if a.len() != want.len() {
                errs.push(format!("splits must have {} entries", want.len()));
            } else {
                for (got, w) in a.iter().zip(want.iter()) {
                    if got != w {
                        errs.push(format!(
                            "split {} does not match the frozen SplitSpec",
                            w.get("name").and_then(|v| v.as_str()).unwrap_or("?")
                        ));
                    }
                }
            }
        }
        None => errs.push("missing splits".to_string()),
    }

    match m.get("measured") {
        Some(me) => {
            match me.get("split_hashes_fnv1a64") {
                Some(h) => {
                    for name in super::audit::SPLIT_NAMES {
                        match h.get(name) {
                            Some(v) if v.is_null() => {}
                            Some(v) if v.as_str().is_some() => {}
                            _ => errs.push(format!(
                                "measured.split_hashes_fnv1a64.{name} must be null or a hex string"
                            )),
                        }
                    }
                }
                None => errs.push("measured.split_hashes_fnv1a64 missing".to_string()),
            }
            match me.get("dataset_seed") {
                Some(v) if v.is_null() || v.as_u64().is_some() => {}
                _ => errs.push("measured.dataset_seed must be null or an integer".to_string()),
            }
        }
        None => errs.push("missing measured".to_string()),
    }

    match m.get("seed_policy") {
        Some(s) => match s.get("training_seeds").and_then(|v| v.as_arr()) {
            Some(a) if a.len() >= 5 => {
                if a.iter().any(|x| x.as_u64().is_none()) {
                    errs.push("seed_policy.training_seeds must be integers".to_string());
                }
            }
            _ => errs.push("seed_policy.training_seeds must list at least 5 seeds".to_string()),
        },
        None => errs.push("missing seed_policy".to_string()),
    }

    match m.get("protocol") {
        Some(p) => {
            let tr = p.get("training");
            if tr.is_none() {
                errs.push("protocol.training missing".to_string());
            } else if let Some(tr) = tr {
                if tr.get("optimizer").and_then(|v| v.as_str()).is_none() {
                    errs.push("protocol.training.optimizer must be a string".to_string());
                }
                if tr.get("learning_rate").and_then(|v| v.as_f64()).is_none() {
                    errs.push("protocol.training.learning_rate must be a number".to_string());
                }
                if tr.get("batch_size").and_then(|v| v.as_u64()).is_none() {
                    errs.push("protocol.training.batch_size must be an integer".to_string());
                }
                if tr.get("steps").and_then(|v| v.as_u64()).is_none() {
                    errs.push("protocol.training.steps must be an integer".to_string());
                }
                if tr.get("test_access_during_training").and_then(|v| v.as_str()).is_none() {
                    errs.push("protocol.training.test_access_during_training must be a string".to_string());
                }
            }
            let ev = p.get("evaluation");
            if ev.is_none() {
                errs.push("protocol.evaluation missing".to_string());
            } else if let Some(ev) = ev {
                if ev.get("primary_metric").and_then(|v| v.as_str()).is_none() {
                    errs.push("protocol.evaluation.primary_metric must be a string".to_string());
                }
                if ev.get("secondary_metrics").and_then(|v| v.as_arr()).is_none() {
                    errs.push("protocol.evaluation.secondary_metrics must be an array".to_string());
                }
            }
            if p.get("statistics").and_then(|v| v.as_obj()).is_none() {
                errs.push("protocol.statistics missing".to_string());
            }
        }
        None => errs.push("missing protocol".to_string()),
    }

    match m.get("success_criterion") {
        Some(s) => {
            if s.get("min_mean_paired_gain").and_then(|v| v.as_f64()) != Some(0.05) {
                errs.push("success_criterion.min_mean_paired_gain must be 0.05".to_string());
            }
            if s.get("min_seeds").and_then(|v| v.as_u64()) != Some(5) {
                errs.push("success_criterion.min_seeds must be 5".to_string());
            }
        }
        None => errs.push("missing success_criterion".to_string()),
    }

    match m.get("unresolved").and_then(|v| v.as_arr()) {
        Some(a) if !a.is_empty() => {
            if a.iter().any(|x| x.as_str().is_none()) {
                errs.push("unresolved must be an array of strings".to_string());
            }
        }
        _ => errs.push("unresolved must be a non-empty array of strings".to_string()),
    }

    match m.get("gate") {
        Some(g) => {
            if final_schema {
                if g.get("pilot_authorized").and_then(|v| v.as_bool()).is_none() {
                    errs.push("gate.pilot_authorized must be a boolean".to_string());
                }
            } else if g.get("pilot_authorized").and_then(|v| v.as_bool()) != Some(false) {
                errs.push("gate.pilot_authorized must be false in Cycle 009".to_string());
            }
        }
        None => errs.push("missing gate".to_string()),
    }

    errs
}

/// Parse a manifest text and validate it.
pub fn parse_and_validate(text: &str) -> Result<Json, String> {
    let m = super::json::parse(text)?;
    let errs = validate(&m);
    if errs.is_empty() {
        Ok(m)
    } else {
        Err(errs.join("; "))
    }
}
