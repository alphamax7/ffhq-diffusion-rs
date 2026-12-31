//! Cycle 009: the experiment manifest — schema, validation, and consistency with the
//! cost module and the checked-in `k2/EXPERIMENT_MANIFEST.json`.

use ffhq_diffusion_rs::k2::cost;
use ffhq_diffusion_rs::k2::json::{self, Json};
use ffhq_diffusion_rs::k2::manifest;
use ffhq_diffusion_rs::k2::model::{Cln0Config, DeepConfig, LoopedConfig};

fn candidates(m: &Json) -> &[Json] {
    m.get("candidates").and_then(|v| v.as_arr()).unwrap_or(&[])
}

/// Replace the `candidates` array with a mutated copy.
fn with_candidate_edit(m: &mut Json, idx: usize, key: &str, value: Json) {
    if let Json::Obj(o) = m {
        for (k, v) in o.iter_mut() {
            if k == "candidates" {
                if let Json::Arr(a) = v {
                    a[idx].set(key, value.clone());
                }
            }
        }
    }
}

#[test]
fn manifest_is_valid() {
    let m = manifest::manifest();
    let errs = manifest::validate(&m);
    assert!(errs.is_empty(), "manifest must validate: {errs:?}");
}

#[test]
fn manifest_round_trips_through_json() {
    let m = manifest::manifest();
    let text = m.to_string_pretty();
    let back = json::parse(&text).expect("the manifest serializes to valid JSON");
    assert_eq!(m, back, "serialization must be lossless");
    assert!(manifest::validate(&back).is_empty());
}

#[test]
fn manifest_matches_the_selected_triple() {
    let m = manifest::manifest();
    let c = candidates(&m);
    assert_eq!(c.len(), 3);
    let selected = cost::find_matched_triple(0.02).expect("a matched triple exists");
    // the manifest records the same three configs the search selects
    assert_eq!(selected.cln0, manifest::nominal_cln0());
    assert_eq!(selected.looped, manifest::nominal_looped());
    assert_eq!(selected.deep, manifest::nominal_deep());
    // and the recorded costs are the cost module's values
    assert_eq!(selected.cln0_cost.total, 755_216);
    assert_eq!(selected.looped_cost.total, 755_216);
    assert_eq!(selected.deep_cost.total, 755_216);
    for (i, want) in [
        selected.cln0_cost.total,
        selected.looped_cost.total,
        selected.deep_cost.total,
    ]
    .iter()
    .enumerate()
    {
        assert_eq!(
            c[i].get("dense_equiv_macs_per_example").and_then(|v| v.as_u64()),
            Some(*want),
            "candidate {i} MACs"
        );
        assert_eq!(
            c[i].get("nominal_flops_per_example").and_then(|v| v.as_u64()),
            Some(want * 2),
            "candidate {i} FLOPs"
        );
    }
    // parameter counts
    assert_eq!(
        c[0].get("params").and_then(|v| v.as_u64()),
        Some(6593),
        "CLN-0 parameters"
    );
    assert_eq!(
        c[1].get("params").and_then(|v| v.as_u64()),
        Some(3329),
        "Looped parameters"
    );
    assert_eq!(
        c[2].get("params").and_then(|v| v.as_u64()),
        Some(16257),
        "Deep parameters"
    );
}

#[test]
fn manifest_configs_are_lossless() {
    let m = manifest::manifest();
    let c = candidates(&m);
    let cfg0 = c[0].get("config").expect("cln0 config");
    let cln0 = Cln0Config {
        slots: cfg0.get("slots").and_then(|v| v.as_u64()).unwrap() as usize,
        d: cfg0.get("d").and_then(|v| v.as_u64()).unwrap() as usize,
        k: cfg0.get("k").and_then(|v| v.as_u64()).unwrap() as usize,
        heads: cfg0.get("heads").and_then(|v| v.as_u64()).unwrap() as usize,
        cycles: cfg0.get("cycles").and_then(|v| v.as_u64()).unwrap() as usize,
        d_ff: cfg0.get("d_ff").and_then(|v| v.as_u64()).unwrap() as usize,
        enc_hops: cfg0.get("enc_hops").and_then(|v| v.as_u64()).unwrap() as usize,
    };
    assert_eq!(cln0, manifest::nominal_cln0());

    let cfg1 = c[1].get("config").expect("looped config");
    let looped = LoopedConfig {
        slots: cfg1.get("slots").and_then(|v| v.as_u64()).unwrap() as usize,
        d: cfg1.get("d").and_then(|v| v.as_u64()).unwrap() as usize,
        heads: cfg1.get("heads").and_then(|v| v.as_u64()).unwrap() as usize,
        cycles: cfg1.get("cycles").and_then(|v| v.as_u64()).unwrap() as usize,
        d_ff: cfg1.get("d_ff").and_then(|v| v.as_u64()).unwrap() as usize,
        enc_hops: cfg1.get("enc_hops").and_then(|v| v.as_u64()).unwrap() as usize,
    };
    assert_eq!(looped, manifest::nominal_looped());

    let cfg2 = c[2].get("config").expect("deep config");
    let deep = DeepConfig {
        slots: cfg2.get("slots").and_then(|v| v.as_u64()).unwrap() as usize,
        d: cfg2.get("d").and_then(|v| v.as_u64()).unwrap() as usize,
        heads: cfg2.get("heads").and_then(|v| v.as_u64()).unwrap() as usize,
        layers: cfg2.get("layers").and_then(|v| v.as_u64()).unwrap() as usize,
        d_ff: cfg2.get("d_ff").and_then(|v| v.as_u64()).unwrap() as usize,
        enc_hops: cfg2.get("enc_hops").and_then(|v| v.as_u64()).unwrap() as usize,
    };
    assert_eq!(deep, manifest::nominal_deep());
}

#[test]
fn manifest_rejects_a_wrong_cycle_and_a_wrong_sha() {
    let mut m = manifest::manifest();
    m.set("cycle", Json::uint(8));
    assert!(!manifest::validate(&m).is_empty());

    let mut m = manifest::manifest();
    m.set("ffhq_base_commit", Json::str("not-a-sha"));
    assert!(!manifest::validate(&m).is_empty());

    let mut m = manifest::manifest();
    m.set("research_instruction_sha", Json::Null);
    assert!(!manifest::validate(&m).is_empty());
}

#[test]
fn manifest_rejects_a_wrong_parameter_count_and_a_wrong_cost() {
    let mut m = manifest::manifest();
    with_candidate_edit(&mut m, 0, "params", Json::uint(1));
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("params")), "{errs:?}");

    let mut m = manifest::manifest();
    with_candidate_edit(&mut m, 1, "dense_equiv_macs_per_example", Json::uint(1));
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("dense_equiv_macs")), "{errs:?}");

    // a candidate outside the declared deep layers bound
    let mut m = manifest::manifest();
    if let Json::Obj(o) = &mut m {
        for (k, v) in o.iter_mut() {
            if k == "candidates" {
                if let Json::Arr(a) = v {
                    if let Json::Obj(cfg) = &mut a[2] {
                        for (ck, cv) in cfg.iter_mut() {
                            if ck == "config" {
                                cv.set("layers", Json::uint(17));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(!manifest::validate(&m).is_empty());
}

#[test]
fn manifest_rejects_a_missing_section_and_an_open_gate() {
    let mut m = manifest::manifest();
    if let Json::Obj(o) = &mut m {
        o.retain(|(k, _)| k != "gate");
    }
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("gate")), "{errs:?}");

    let mut m = manifest::manifest();
    if let Json::Obj(o) = &mut m {
        for (k, v) in o.iter_mut() {
            if k == "gate" {
                v.set("pilot_authorized", Json::bool(true));
            }
        }
    }
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("pilot_authorized")), "{errs:?}");
}

#[test]
fn measured_fields_stay_explicitly_null() {
    let m = manifest::manifest();
    let meas = m.get("measured").expect("measured section");
    assert!(
        meas.get("dataset_seed").map(|v| v.is_null()).unwrap_or(false),
        "dataset_seed must be null, never invented"
    );
    let hashes = meas.get("split_hashes_fnv1a64").expect("split hashes");
    for name in ["train", "val", "test", "val_len", "test_len", "stress"] {
        assert!(
            hashes.get(name).map(|v| v.is_null()).unwrap_or(false),
            "{name} hash must be null until the audit runs"
        );
    }
    // a null is accepted by the validator, a number is not
    assert!(manifest::validate(&m).is_empty());
    let mut bad = m.clone();
    if let Json::Obj(o) = &mut bad {
        for (k, v) in o.iter_mut() {
            if k == "measured" {
                v.set(
                    "split_hashes_fnv1a64",
                    {
                        let mut h = Json::obj();
                        h.set("train", Json::uint(7));
                        h.set("val", Json::Null);
                        h.set("test", Json::Null);
                        h.set("val_len", Json::Null);
                        h.set("test_len", Json::Null);
                        h.set("stress", Json::Null);
                        h
                    },
                );
            }
        }
    }
    let errs = manifest::validate(&bad);
    assert!(errs.iter().any(|e| e.contains("split_hashes")), "{errs:?}");
}

#[test]
fn checked_in_manifest_is_valid_and_matches_the_builder() {
    let text = std::fs::read_to_string("k2/EXPERIMENT_MANIFEST.json")
        .expect("k2/EXPERIMENT_MANIFEST.json must be checked in");
    let parsed = manifest::parse_and_validate(&text).expect("checked-in manifest must validate");
    let built = manifest::manifest();
    assert_eq!(
        parsed.get("candidates"),
        built.get("candidates"),
        "the checked-in candidates must match the builder"
    );
    assert_eq!(parsed.get("splits"), built.get("splits"));
    assert_eq!(parsed.get("cycle"), built.get("cycle"));
    assert_eq!(parsed.get("ffhq_base_commit"), built.get("ffhq_base_commit"));
}

#[test]
fn json_round_trip_and_parse_errors() {
    let mut v = Json::obj();
    v.set("a", Json::uint(1));
    v.set("b", Json::num(0.5));
    v.set("c", Json::str("he said \"hi\"\n"));
    v.set("d", Json::bool(true));
    v.set("e", Json::Null);
    let mut a = Json::arr();
    a.push(Json::uint(1));
    a.push(Json::str("x"));
    v.set("f", a);
    let text = v.to_string_pretty();
    let back = json::parse(&text).expect("round trip");
    assert_eq!(v, back);

    assert!(json::parse("{").is_err());
    assert!(json::parse("[1, 2").is_err());
    assert!(json::parse("{\"a\": 1} trailing").is_err());
    assert!(json::parse("nul").is_err());
    assert_eq!(json::parse("null").unwrap(), Json::Null);
    assert_eq!(json::parse("  [1, 2.5, -3e2]  ").unwrap().as_arr().map(|a| a.len()), Some(3));
}
