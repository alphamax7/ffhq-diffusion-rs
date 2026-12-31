//! Cycle 009: the dataset audit, the leakage checks and the shortcut baseline.

use ffhq_diffusion_rs::k2::audit::{
    audit_dir, audit_split, cross_split_leaks, graph_key, shortcut_baseline, shortcut_features,
    wl_fingerprint, SPLIT_NAMES,
};
use ffhq_diffusion_rs::k2::data;
use ffhq_diffusion_rs::k2::graph::{gen_split, gen_split_stats, Sample, TEST, TRAIN, VAL};
use ffhq_diffusion_rs::unet::Rng;

/// A 4-node chain 0 -> 1 -> 2 -> 3 (reachable, distance 3).
fn chain() -> Sample {
    Sample {
        n: 4,
        adj: vec![0b0010, 0b0100, 0b1000, 0],
        src: 0,
        dst: 3,
        label: true,
        dist: Some(3),
    }
}

/// The same chain with node ids 0 and 1 swapped: src 1, path 1 -> 0 -> 2 -> 3.
fn chain_relabelled() -> Sample {
    Sample {
        n: 4,
        adj: vec![0b0100, 0b0001, 0b1000, 0],
        src: 1,
        dst: 3,
        label: true,
        dist: Some(3),
    }
}

#[test]
fn audit_accepts_a_clean_pair() {
    // one generated (positive, negative) pair: the generator's own invariant
    let mut rng = Rng::new(11);
    let (s, _) = gen_split(&mut rng, &TRAIN, 2);
    assert_eq!(s.len(), 2);
    assert!(s[0].label && !s[1].label);
    assert_eq!(s[0].out_deg(), s[1].out_deg());
    assert_eq!(s[0].in_deg(), s[1].in_deg());
    let a = audit_split("t", &s);
    assert_eq!(a.samples, 2);
    assert_eq!(a.reachable, 1);
    assert_eq!(a.unreachable, 1);
    assert_eq!(a.invalid, 0);
    assert_eq!(a.label_mismatch, 0);
    assert_eq!(a.dist_mismatch, 0);
    assert_eq!(a.pair_degree_mismatch, 0);
    assert_eq!(a.unpaired, 0);
    assert_eq!(a.duplicate_graphs, 0);
    assert_eq!(a.duplicate_queries, 0);
    assert_eq!(a.relabelled_duplicates, 0);
    assert!(a.problems().is_empty(), "clean pair must report no problems");
    assert_eq!(a.per_path.len(), 1);
}

#[test]
fn audit_detects_a_duplicate_graph_and_query() {
    let s = chain();
    let a = audit_split("t", &[s.clone(), s.clone()]);
    assert_eq!(a.duplicate_graphs, 1);
    assert_eq!(a.duplicate_queries, 1);
    assert_eq!(a.relabelled_duplicates, 0);
    assert!(a.problems().iter().any(|p| p.contains("duplicate graph")));
}

#[test]
fn audit_detects_a_relabelled_duplicate() {
    let s = chain();
    let r = chain_relabelled();
    assert_ne!(graph_key(&s), graph_key(&r), "the two graphs differ as adjacency");
    assert_eq!(
        wl_fingerprint(&s),
        wl_fingerprint(&r),
        "the 1-WL fingerprint is relabel-invariant"
    );
    let a = audit_split("t", &[s, r]);
    assert_eq!(a.duplicate_graphs, 0);
    assert_eq!(a.duplicate_queries, 0);
    assert_eq!(a.relabelled_duplicates, 1);
    assert!(a.problems().iter().any(|p| p.contains("relabelled")));
}

#[test]
fn audit_detects_a_wrong_distance_and_a_wrong_label() {
    let mut wrong_dist = chain();
    wrong_dist.dist = Some(2);
    let a = audit_split("t", &[wrong_dist]);
    assert_eq!(a.dist_mismatch, 1);
    assert_eq!(a.label_mismatch, 0);

    // a reachable graph labelled unreachable
    let mut wrong_label = chain();
    wrong_label.label = false;
    wrong_label.dist = None;
    let b = audit_split("t", &[wrong_label]);
    assert_eq!(b.label_mismatch, 1);

    // an unreachable graph labelled reachable
    let wrong_pos = Sample {
        n: 4,
        adj: vec![0b0100, 0, 0b0010, 0],
        src: 0,
        dst: 3,
        label: true,
        dist: Some(2),
    };
    let c = audit_split("t", &[wrong_pos]);
    assert_eq!(c.label_mismatch, 1);
}

#[test]
fn audit_detects_a_degree_mismatched_pair() {
    let pos = chain();
    let neg = Sample {
        n: 4,
        adj: vec![0b0100, 0, 0b0010, 0],
        src: 0,
        dst: 3,
        label: false,
        dist: None,
    };
    assert_ne!(pos.out_deg(), neg.out_deg());
    let a = audit_split("t", &[pos, neg]);
    assert_eq!(a.pair_degree_mismatch, 1);
    assert!(a.problems().iter().any(|p| p.contains("degree-mismatched")));
}

#[test]
fn audit_detects_an_invalid_sample() {
    let bad = Sample {
        n: 4,
        adj: vec![0b0001, 0, 0, 0], // self-loop on node 0
        src: 0,
        dst: 3,
        label: false,
        dist: None,
    };
    let a = audit_split("t", &[bad]);
    assert_eq!(a.invalid, 1);
}

#[test]
fn audit_reports_balance_and_path_buckets() {
    let mut rng = Rng::new(11);
    let (s, _) = gen_split(&mut rng, &TRAIN, 40);
    let a = audit_split("train", &s);
    assert_eq!(a.samples, 40);
    assert_eq!(a.reachable, 20);
    assert_eq!(a.unreachable, 20);
    assert_eq!(a.invalid, 0);
    assert_eq!(a.label_mismatch, 0);
    assert_eq!(a.dist_mismatch, 0);
    assert_eq!(a.pair_degree_mismatch, 0);
    assert_eq!(a.unpaired, 0);
    // every positive has a bucket, and only the TRAIN path lengths appear
    let total: usize = a.per_path.values().sum();
    assert_eq!(total, 20);
    for p in a.per_path.keys() {
        assert!(TRAIN.paths.contains(p), "unexpected path bucket {p}");
    }
    let by_n: usize = a.per_n.values().map(|(p, q)| p + q).sum();
    assert_eq!(by_n, 40);
    for (n, _) in &a.per_n {
        assert!(*n >= TRAIN.n_min && *n <= TRAIN.n_max);
    }
}

#[test]
fn cross_split_leak_is_detected() {
    let s = chain();
    let splits = vec![
        ("train".to_string(), vec![s.clone()]),
        ("val".to_string(), vec![s.clone()]),
        ("test".to_string(), vec![chain_relabelled()]),
    ];
    let c = cross_split_leaks(&splits);
    assert_eq!(c.duplicate_graphs, 1);
    assert_eq!(c.duplicate_queries, 1);
    assert_eq!(c.relabelled_duplicates, 1);
    assert!(!c.examples.is_empty());
}

#[test]
fn audit_is_reproducible_for_the_same_seed() {
    let mut r1 = Rng::new(5);
    let (a, _) = gen_split(&mut r1, &TRAIN, 20);
    let mut r2 = Rng::new(5);
    let (b, _) = gen_split(&mut r2, &TRAIN, 20);
    assert_eq!(a, b, "generation is deterministic for a fixed seed");
    let x = audit_split("train", &a);
    let y = audit_split("train", &b);
    assert_eq!(x.samples, y.samples);
    assert_eq!(x.per_path, y.per_path);
    assert_eq!(x.per_n, y.per_n);
    assert_eq!(x.duplicate_graphs, y.duplicate_graphs);
    assert_eq!(x.mean_edges, y.mean_edges);
}

#[test]
fn generator_records_rejections_separately() {
    let mut r1 = Rng::new(3);
    let (s, st) = gen_split_stats(&mut r1, &TEST, 24);
    let mut r2 = Rng::new(3);
    let (t, rejected) = gen_split(&mut r2, &TEST, 24);
    assert_eq!(s, t, "gen_split_stats and gen_split draw the same samples");
    assert_eq!(st.rejected_total(), rejected);
    assert_eq!(st.pairs, 12);
    assert_eq!(s.len(), 24);
}

#[test]
fn shortcut_features_are_finite_and_label_free() {
    let s = chain();
    let f = shortcut_features(&s);
    assert_eq!(f.len(), 8);
    assert!(f.iter().all(|x| x.is_finite()));
    // the feature vector does not depend on the label
    let mut t = s.clone();
    t.label = false;
    t.dist = None;
    assert_eq!(f, shortcut_features(&t));
}

#[test]
fn shortcut_baseline_is_deterministic() {
    let mut rng = Rng::new(17);
    let (train, _) = gen_split(&mut rng, &TRAIN, 120);
    let (val, _) = gen_split(&mut rng, &VAL, 60);
    let evals: Vec<(String, &[Sample])> = vec![
        ("train".to_string(), train.as_slice()),
        ("val".to_string(), val.as_slice()),
    ];
    let a = shortcut_baseline(&train, &evals);
    let b = shortcut_baseline(&train, &evals);
    assert_eq!(a.train_accuracy, b.train_accuracy);
    assert_eq!(a.evals.len(), 2);
    for (e1, e2) in a.evals.iter().zip(b.evals.iter()) {
        assert_eq!(e1.split, e2.split);
        assert_eq!(e1.accuracy, e2.accuracy);
        assert_eq!(e1.majority, e2.majority);
        assert_eq!(e1.ci_lo, e2.ci_lo);
        assert_eq!(e1.ci_hi, e2.ci_hi);
        assert!(e1.accuracy >= 0.0 && e1.accuracy <= 1.0);
        assert!(e1.ci_lo <= e1.accuracy + 1e-12);
        assert!(e1.ci_hi >= e1.accuracy - 1e-12);
    }
    assert!(a.train_accuracy >= 0.0 && a.train_accuracy <= 1.0);
    assert_eq!(a.features.len(), 8);
}

#[test]
fn audit_dir_writes_a_report_and_regen_matches() {
    let dir = std::env::temp_dir().join("ffhq_k2_audit_test_dir");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let d = dir.to_string_lossy().to_string();

    // generate train then val from one Rng, exactly as k2 gen does
    let mut rng = Rng::new(23);
    let (train, _) = gen_split(&mut rng, &TRAIN, 16);
    let (val, _) = gen_split(&mut rng, &VAL, 16);
    data::save(&format!("{d}/train.bin"), &train).unwrap();
    data::save(&format!("{d}/val.bin"), &val).unwrap();

    let rep = audit_dir(&d, Some(23), true, "cargo test", None).expect("audit the written splits");
    assert_eq!(rep.splits.len(), 2);
    assert_eq!(rep.splits[0].name, "train");
    assert_eq!(rep.splits[1].name, "val");
    assert!(rep.splits[0].problems().is_empty());
    let regen = rep.regen.as_ref().expect("regen check requested");
    assert_eq!(regen.len(), 2);
    for (name, n, bad) in regen.iter() {
        assert_eq!(*bad, 0, "{name}: regeneration must reproduce the file");
        assert_eq!(*n, 16);
    }
    assert_eq!(SPLIT_NAMES.len(), 6);
    let j = rep.to_json();
    assert_eq!(j.get("schema").and_then(|v| v.as_str()), Some("k2-audit-v2"));
    assert!(j.get("provenance").is_some());
    assert!(j.get("adversarial").is_some());
    assert!(j.get("splits").and_then(|v| v.as_arr()).is_some());
    assert!(rep.summary_text().contains("shortcut baseline"));

    let _ = std::fs::remove_dir_all(&dir);
}
