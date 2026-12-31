//! Cycle 010: exact isomorphism, adversarial holdouts, the final manifest, SHA-256.

use ffhq_diffusion_rs::k2::audit::{
    adv_property_hits, audit_split, isomorphic, relabel_verdict, wl_colours, RelabelVerdict,
};
use ffhq_diffusion_rs::k2::graph::{
    adv_kind, gen_adv_split, AdvKind, Sample, ADV_NAMES, HIGH_DEG_MIN,
};
use ffhq_diffusion_rs::k2::json::{self, Json};
use ffhq_diffusion_rs::k2::manifest;
use ffhq_diffusion_rs::k2::sha256::sha256_hex;
use ffhq_diffusion_rs::unet::Rng;

/// 0 -> 1 -> 2 -> 3 (reachable, distance 3).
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

/// The same chain with node ids 0 and 1 swapped.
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
fn sha256_known_vectors() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    // one full block of padding (55 bytes) and one that needs a second block (56 bytes)
    assert_eq!(
        sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
    assert_eq!(
        sha256_hex(b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu"),
        "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"
    );
}

#[test]
fn exact_isomorphism_decides_the_relabel_candidates() {
    let a = chain();
    let b = chain_relabelled();
    assert!(isomorphic(&a, &b, true));
    assert!(isomorphic(&a, &b, false));
    assert_eq!(relabel_verdict(&a, &b), RelabelVerdict::SameQuery);

    // a different graph with the same node count is not isomorphic
    let c = Sample {
        n: 4,
        adj: vec![0b0100, 0, 0b0010, 0],
        src: 0,
        dst: 3,
        label: false,
        dist: None,
    };
    assert!(!isomorphic(&a, &c, false));
    assert_eq!(relabel_verdict(&a, &c), RelabelVerdict::NotIsomorphic);
    assert_ne!(relabel_verdict(&a, &c).as_str(), "same_query");
}

#[test]
fn a_1wl_collision_is_not_proof_of_isomorphism() {
    // a directed 6-cycle and two directed 3-cycles: every node has in/out degree 1, so
    // the unmarked 1-WL colours are the same multiset, yet the graphs are not isomorphic
    let six = Sample {
        n: 6,
        adj: vec![1 << 1, 1 << 2, 1 << 3, 1 << 4, 1 << 5, 1],
        src: 0,
        dst: 3,
        label: true,
        dist: Some(3),
    };
    let two3 = Sample {
        n: 6,
        adj: vec![1 << 1, 1 << 2, 1, 1 << 4, 1 << 5, 1 << 3],
        src: 0,
        dst: 3,
        label: false,
        dist: None,
    };
    let mut ca = wl_colours(&six, false);
    let mut cb = wl_colours(&two3, false);
    ca.sort_unstable();
    cb.sort_unstable();
    assert_eq!(ca, cb, "the unmarked 1-WL colours collide");
    assert!(
        !isomorphic(&six, &two3, false),
        "the exact check must reject the collision"
    );
    assert_eq!(relabel_verdict(&six, &two3), RelabelVerdict::NotIsomorphic);
}

#[test]
fn audit_classifies_relabelled_candidates_exactly() {
    let a = chain();
    let b = chain_relabelled();
    let r = audit_split("t", &[a, b]);
    assert_eq!(r.relabelled_duplicates, 1, "an exact relabelled duplicate query");
    assert_eq!(r.wl_false_positives, 0);
    assert_eq!(r.relabel_candidates.len(), 1);
    assert_eq!(r.relabel_candidates[0].2, "same_query");
}

#[test]
fn adversarial_slices_carry_their_property() {
    let mut rng = Rng::new(31);
    for kind in [
        AdvKind::Cycles,
        AdvKind::Branch,
        AdvKind::HighDegree,
        AdvKind::DegreeMatched,
    ] {
        let (s, _st) = gen_adv_split(&mut rng, kind, 8);
        assert_eq!(s.len(), 8, "{}", ffhq_diffusion_rs::k2::graph::adv_name(kind));
        let a = audit_split("adv", &s);
        assert_eq!(a.label_mismatch, 0, "BFS labels must agree");
        assert_eq!(a.dist_mismatch, 0, "path lengths must agree");
        assert_eq!(a.pair_degree_mismatch, 0, "pairs must be degree-matched");
        assert_eq!(a.invalid, 0);
        let (pos, hits) = adv_property_hits(kind, &s);
        assert_eq!(pos, 4);
        assert_eq!(hits, pos, "every positive must carry the slice property");
    }
}

#[test]
fn high_degree_slice_respects_its_threshold() {
    let mut rng = Rng::new(41);
    let (s, _) = gen_adv_split(&mut rng, AdvKind::HighDegree, 6);
    for x in s.iter().filter(|x| x.label) {
        let od = x.out_deg();
        let id = x.in_deg();
        assert!(od[x.src] >= HIGH_DEG_MIN);
        assert!(id[x.dst] >= HIGH_DEG_MIN);
    }
}

#[test]
fn adversarial_slice_names_resolve() {
    for name in ADV_NAMES {
        assert!(adv_kind(name).is_some(), "{name}");
    }
    assert!(adv_kind("adv_cycles") == Some(AdvKind::Cycles));
    assert!(adv_kind("train").is_none());
}

#[test]
fn final_manifest_validates() {
    let m = manifest::final_manifest();
    let errs = manifest::validate(&m);
    assert!(errs.is_empty(), "final manifest must validate: {errs:?}");
    assert_eq!(m.get("schema_version").and_then(|v| v.as_u64()), Some(2));
    assert_eq!(m.get("cycle").and_then(|v| v.as_u64()), Some(10));
    assert!(m.get("outcome").map(|v| v.is_null()).unwrap_or(false));
    // the Cycle 009 manifest still validates
    let old = manifest::manifest();
    assert!(manifest::validate(&old).is_empty());
}

#[test]
fn final_manifest_round_trips() {
    let m = manifest::final_manifest();
    let text = m.to_string_pretty();
    let back = json::parse(&text).expect("valid JSON");
    assert_eq!(m, back);
    assert!(manifest::validate(&back).is_empty());
}

#[test]
fn final_manifest_rejects_a_bad_outcome_and_a_missing_change_list() {
    let mut m = manifest::final_manifest();
    m.set("outcome", Json::str("C"));
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("outcome")), "{errs:?}");

    let mut m = manifest::final_manifest();
    if let Json::Obj(o) = &mut m {
        o.retain(|(k, _)| k != "changes_from_cycle_009");
    }
    let errs = manifest::validate(&m);
    assert!(errs.iter().any(|e| e.contains("changes_from_cycle_009")), "{errs:?}");
}

#[test]
fn fill_measured_only_writes_measured_values() {
    // a synthetic audit report: one split hash, a seed, one adversarial hash
    let mut audit = Json::obj();
    let mut prov = Json::obj();
    prov.set("generation_seed", Json::uint(7));
    audit.set("provenance", prov);
    let mut splits = Json::arr();
    let mut sp = Json::obj();
    sp.set("name", Json::str("train"));
    sp.set("hash_fnv1a64", Json::str("0011223344556677"));
    splits.push(sp);
    audit.set("splits", splits);
    let mut adv = Json::arr();
    let mut av = Json::obj();
    av.set("name", Json::str("adv_cycles"));
    av.set("hash_fnv1a64", Json::str("8899aabbccddeeff"));
    adv.push(av);
    audit.set("adversarial", adv);

    let mut m = manifest::final_manifest();
    let filled = manifest::fill_measured(&mut m, &audit, "deadbeef");
    assert!(!filled.is_empty());
    let meas = m.get("measured").expect("measured");
    assert_eq!(meas.get("dataset_seed").and_then(|v| v.as_u64()), Some(7));
    assert_eq!(
        meas.get("audit_report_sha256").and_then(|v| v.as_str()),
        Some("deadbeef")
    );
    let h = meas.get("split_hashes_fnv1a64").expect("hashes");
    assert_eq!(
        h.get("train").and_then(|v| v.as_str()),
        Some("0011223344556677")
    );
    // a hash that was not in the audit stays null
    assert!(h.get("test").map(|v| v.is_null()).unwrap_or(false));
    // the filled manifest still validates
    assert!(manifest::validate(&m).is_empty());
}

#[test]
fn checked_in_final_manifest_and_its_sha256() {
    let text = std::fs::read_to_string("k2/CYCLE010_MANIFEST.json")
        .expect("k2/CYCLE010_MANIFEST.json must be checked in");
    let parsed = manifest::parse_and_validate(&text).expect("the final manifest must validate");
    let built = manifest::final_manifest();
    // the checked-in manifest is exactly what final_manifest() builds (values and key order)
    assert!(
        parsed == built,
        "the checked-in manifest must equal final_manifest() (file {} bytes, {} lines); \
         re-generate it with `k2 manifest --final --out k2/CYCLE010_MANIFEST.json`",
        text.len(),
        text.lines().count()
    );
    // the recorded hash is the SHA-256 of the builder's canonical text, so a checkout's
    // line endings (LF or CRLF) cannot change it
    let canonical = built.to_string_pretty();
    let recorded = std::fs::read_to_string("k2/CYCLE010_MANIFEST.sha256")
        .expect("k2/CYCLE010_MANIFEST.sha256 must be checked in");
    let want = recorded.trim().split_whitespace().next().unwrap_or("");
    assert_eq!(want.len(), 64, "sha256 file must hold a 64-hex digest");
    assert_eq!(
        sha256_hex(canonical.as_bytes()),
        want,
        "the recorded SHA-256 must be the hash of the canonical manifest text"
    );
    // and the checked-in file, with its line endings normalised, is that same text
    assert_eq!(
        text.replace("\r\n", "\n"),
        canonical,
        "the checked-in manifest must be the canonical text"
    );
}
