//! F02 — static dependency-rule and safety checks over the `src/` tree.
//!
//! These are source-text checks (no compilation of other crates, no GPU): they enforce
//! the layer rules of `FRAMEWORK_ARCHITECTURE.md` §3.1 and the invariants §11.2/§11.7
//! for the modules that exist so far (`core`, `tensor`).

use std::fs;
use std::path::{Path, PathBuf};

/// Every `.rs` file under `src/`, sorted, as (path relative to the repo root, text).
fn source_files() -> Vec<(String, String)> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        let entries = fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()));
        for entry in entries {
            let p = entry.expect("dir entry").path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(Path::new("src"), &mut files);
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let text = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            (p.to_string_lossy().replace('\\', "/"), strip_comments(&text))
        })
        .collect()
}

/// Drop `//` line comments and `/* */` block comments, so the rules below are checked
/// against code and doc-free text only (documentation may name other layers).
fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    let bytes: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i];
        let next = if i + 1 < bytes.len() { Some(bytes[i + 1]) } else { None };
        if depth > 0 {
            if c == '*' && next == Some('/') {
                depth -= 1;
                i += 2;
                continue;
            }
            if c == '/' && next == Some('*') {
                depth += 1;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }
        if c == '/' && next == Some('/') {
            while i < bytes.len() && bytes[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && next == Some('*') {
            depth += 1;
            i += 2;
            continue;
        }
        out.push(c);
        i += 1;
    }
    out
}

/// The `crate::...` module paths a file refers to (`crate::core::shape` -> "core").
fn crate_refs(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(i) = rest.find("crate::") {
        let after = &rest[i + "crate::".len()..];
        let name: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        if !name.is_empty() {
            out.push(name);
        }
        rest = after;
    }
    out
}

#[test]
fn core_is_a_leaf_layer() {
    let mut seen = 0;
    for (path, text) in source_files() {
        if !path.starts_with("src/core/") {
            continue;
        }
        seen += 1;
        for m in crate_refs(&text) {
            assert_eq!(
                m, "core",
                "{path} refers to crate::{m}; the core layer may only use itself and std"
            );
        }
        assert!(
            !text.contains("crate::gpu"),
            "{path} must not reach the CUDA shim directly"
        );
    }
    assert!(seen >= 4, "expected the core modules to exist, found {seen} files");
}

#[test]
fn tensor_may_only_use_core_and_the_gpu_shim() {
    let allowed = ["core", "tensor", "gpu"];
    let mut seen = 0;
    for (path, text) in source_files() {
        if !path.starts_with("src/tensor/") {
            continue;
        }
        seen += 1;
        for m in crate_refs(&text) {
            assert!(
                allowed.contains(&m.as_str()),
                "{path} refers to crate::{m}; the tensor layer may only use core, tensor and the gpu shim"
            );
        }
        // nothing above the backend may name CUDA types
        for forbidden in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult"] {
            assert!(
                !text.contains(forbidden),
                "{path} names the CUDA type/symbol `{forbidden}`"
            );
        }
    }
    assert!(seen >= 3, "expected the tensor modules to exist, found {seen} files");
}

#[test]
fn framework_layers_have_no_unsafe_and_no_globals() {
    for (path, text) in source_files() {
        if !(path.starts_with("src/core/") || path.starts_with("src/tensor/")) {
            continue;
        }
        // `unsafe` is confined to the backend (today: the grandfathered src/gpu.rs)
        let has_unsafe = text
            .lines()
            .filter(|l| !l.trim_start().starts_with("//"))
            .any(|l| l.contains("unsafe"));
        assert!(!has_unsafe, "{path} contains `unsafe`; only the backend may");
        // no process-global switches, no environment reads in library code
        assert!(!text.contains("std::env"), "{path} reads the environment");
        assert!(!text.contains("static mut"), "{path} declares a `static mut`");
        // no panics on fallible paths in the new framework modules
        assert!(!text.contains(".unwrap("), "{path} calls unwrap()");
        assert!(!text.contains(".expect("), "{path} calls expect()");
        assert!(!text.contains("panic!("), "{path} calls panic!()");
    }
}

#[test]
fn tensor_public_api_does_not_leak_raw_pointers() {
    for (path, text) in source_files() {
        if !path.starts_with("src/tensor/") {
            continue;
        }
        for line in text.lines() {
            let l = line.trim_start();
            if !l.starts_with("pub fn") && !l.starts_with("pub const fn") {
                continue;
            }
            for leaked in ["*mut ", "*const ", "CUdeviceptr", "CUcontext", "CUmodule", "CUfunction"] {
                assert!(
                    !l.contains(leaked),
                    "{path}: public function exposes `{leaked}`: {l}"
                );
            }
        }
    }
}

#[test]
fn tensor_is_not_clone() {
    // Duplicating a buffer must be spelled `Tensor::copy()`, never a `Clone` derive.
    let text = strip_comments(&fs::read_to_string("src/tensor/mod.rs").expect("read src/tensor/mod.rs"));
    assert!(!text.contains("impl Clone for Tensor"), "Tensor must not implement Clone");
    assert!(
        !text.contains("derive(Clone)"),
        "Tensor must not derive Clone (duplicates large buffers silently)"
    );
    assert!(text.contains("pub fn copy(&self)"), "Tensor::copy() must exist");
    // the storage enum must not be Clone either
    let storage = strip_comments(&fs::read_to_string("src/tensor/storage.rs").expect("read src/tensor/storage.rs"));
    assert!(!storage.contains("impl Clone for Storage"));
}
