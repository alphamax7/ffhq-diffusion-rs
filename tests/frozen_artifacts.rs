//! F02 — frozen-artifact guard (FRAMEWORK_ARCHITECTURE.md §10.3).
//!
//! CPU-only. Verifies the recorded SHA-256 digests of the Cycle 010 manifest files with
//! the crate's own `k2::sha256`, and checks that the other frozen research artifacts
//! are still present. A task that edits frozen evidence fails this test.

use std::fs;
use std::path::Path;

use ffhq_diffusion_rs::k2::sha256;

#[test]
fn cycle010_manifest_digests_match() {
    let listed = fs::read_to_string("k2/CYCLE010_MANIFEST.sha256")
        .expect("k2/CYCLE010_MANIFEST.sha256 must exist");
    let mut checked = 0usize;
    let mut seen_paths: Vec<String> = Vec::new();

    for line in listed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (hex, path) = line
            .split_once("  ")
            .unwrap_or_else(|| panic!("malformed sha256 line: {line:?}"));
        let bytes = fs::read(path).unwrap_or_else(|e| panic!("cannot read {path}: {e}"));
        // The recorded digests are of the LF text, so normalise the line endings: a Windows
        // checkout (core.autocrlf) writes CRLF and would otherwise hash differently. The
        // same rule as tests/k2_final.rs.
        let text = String::from_utf8_lossy(&bytes).replace("\r\n", "\n");
        let got = sha256::sha256_hex(text.as_bytes());
        assert_eq!(got, hex, "frozen artifact {path} changed (digest mismatch)");
        seen_paths.push(path.to_string());
        checked += 1;
    }

    assert_eq!(checked, 2, "k2/CYCLE010_MANIFEST.sha256 lists two entries");
    assert!(seen_paths.iter().any(|p| p == "k2/CYCLE010_MANIFEST.json"));
    assert!(seen_paths.iter().any(|p| p == "k2/PROTOCOL.md"));
}

#[test]
fn frozen_research_artifacts_exist() {
    // The .sha256 file above is the only recorded digest set; EXPERIMENT_MANIFEST.json
    // has no recorded digest, so for the remaining artifacts presence is what is
    // checked (as agreed in FRAMEWORK_ARCHITECTURE.md §10.3).
    let required = [
        "k2/CYCLE010_MANIFEST.json",
        "k2/CYCLE010_MANIFEST.sha256",
        "k2/CYCLE010_REPORT.md",
        "k2/PROTOCOL.md",
        "k2/EXPERIMENT_MANIFEST.json",
        "k2/EVALUATION_REPORT_TEMPLATE.md",
        "k2/TRAINING_REPORT_TEMPLATE.md",
        "k2/README.md",
        "k2/REPRODUCE.md",
        "tests/data/unet_parity.bin",
        "tests/data/train_step.bin",
        "research/framework/PROGRESS.md",
        "research/framework/QUALITY_GATE.md",
    ];
    for p in required {
        assert!(Path::new(p).is_file(), "frozen artifact missing: {p}");
    }
}
