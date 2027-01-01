//! Static checks over every PTX kernel in the crate — header, entry name, `.maxntid`,
//! branch targets and register bounds. These are exactly the mistakes that otherwise
//! surface as a `ptxas` error only on a machine with a GPU.

fn is_ident(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Labels defined in one kernel entry.
fn labels(entry: &str) -> Vec<String> {
    entry
        .lines()
        .filter_map(|l| {
            let t = l.trim();
            if let Some(name) = t.strip_suffix(':') {
                if is_ident(name) {
                    return Some(name.to_string());
                }
            }
            None
        })
        .collect()
}

/// Branch targets in one kernel entry.
fn branches(entry: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = entry;
    while let Some(i) = rest.find("bra ") {
        rest = &rest[i + 4..];
        if let Some(semi) = rest.find(';') {
            let t = rest[..semi].trim();
            if is_ident(t) {
                out.push(t.to_string());
            }
            rest = &rest[semi..];
        }
    }
    out
}

/// `.reg .<type> %<prefix><n>;` declarations: (prefix, count).
fn reg_decls(entry: &str) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut rest = entry;
    while let Some(i) = rest.find(".reg .") {
        rest = &rest[i + 6..];
        let Some(p) = rest.find('%') else { break };
        let after = &rest[p + 1..];
        let prefix: String = after.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        let tail = &after[prefix.len()..];
        let tail = tail.strip_prefix('<').unwrap_or(tail);
        let digits: String = tail.chars().take_while(|c| c.is_ascii_digit()).collect();
        if let Ok(n) = digits.parse::<usize>() {
            out.push((prefix, n));
        }
        rest = after;
    }
    out
}

/// Highest index used for `%<prefix><digits>` in the text.
fn max_reg_used(entry: &str, prefix: &str) -> Option<usize> {
    let needle = format!("%{prefix}");
    let mut best: Option<usize> = None;
    let mut rest = entry;
    while let Some(i) = rest.find(&needle) {
        let after = &rest[i + needle.len()..];
        let digits: String = after.chars().take_while(|c| c.is_ascii_digit()).collect();
        if !digits.is_empty() {
            if let Ok(n) = digits.parse::<usize>() {
                best = Some(best.map_or(n, |b: usize| b.max(n)));
            }
        }
        rest = after;
    }
    best
}

/// Every `include_str!("../ptx/NAME.ptx")` referenced from a Rust source file.
fn ptx_files_from(src: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = src;
    // `../ptx/NAME.ptx` (a module directly under src/) or `../../ptx/NAME.ptx`
    // (src/kernels/*.rs, F11); the file name is what the lint needs.
    while let Some(i) = rest.find("include_str!(\"") {
        rest = &rest[i + "include_str!(\"".len()..];
        let Some(end) = rest.find('"') else { break };
        let path = &rest[..end];
        rest = &rest[end..];
        if let Some(name) = path.strip_prefix("../ptx/").or_else(|| path.strip_prefix("../../ptx/")) {
            out.push(name.to_string());
        }
    }
    out
}

/// Every `.rs` file under `src/`, so a kernel source included from a new module is
/// linted without anyone having to remember to list it here (F11: `src/kernels.rs` was
/// split into `src/kernels/*.rs`, and the PTX `include_str!`s moved to
/// `src/kernels/ptx.rs`).
fn rust_sources(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).expect("read src dir") {
        let p = entry.expect("dir entry").path();
        if p.is_dir() {
            rust_sources(&p, out);
        } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
            out.push(p);
        }
    }
}

#[test]
fn every_ptx_kernel_is_well_formed() {
    let root = env!("CARGO_MANIFEST_DIR");
    let mut files: Vec<String> = Vec::new();
    let mut sources = Vec::new();
    rust_sources(&std::path::Path::new(root).join("src"), &mut sources);
    sources.sort();
    assert!(
        sources.iter().any(|p| p.ends_with("kernels/ptx.rs")),
        "expected the PTX constants module src/kernels/ptx.rs to exist"
    );
    for src in &sources {
        let text = std::fs::read_to_string(src).expect("read source");
        files.extend(ptx_files_from(&text));
    }
    files.sort();
    files.dedup();
    let mut n_entries = 0usize;
    let mut errors: Vec<String> = Vec::new();
    for f in &files {
        let body = std::fs::read_to_string(format!("{root}/ptx/{f}")).expect("read ptx");
        for need in [".version", ".target", ".address_size"] {
            if !body.contains(need) {
                errors.push(format!("{f}: missing {need}"));
            }
        }
        let parts: Vec<&str> = body.split(".visible .entry").skip(1).collect();
        if parts.is_empty() {
            errors.push(format!("{f}: no .visible .entry"));
        }
        for part in parts {
            n_entries += 1;
            let entry_name: String =
                part.trim_start().chars().take_while(|c| !c.is_whitespace() && *c != '(').collect();
            if !part.contains(".maxntid") {
                errors.push(format!("{f}/{entry_name}: missing .maxntid"));
            }
            let defs = labels(part);
            for b in branches(part) {
                if !defs.contains(&b) {
                    errors.push(format!("{f}/{entry_name}: branch to undefined label {b}"));
                }
            }
            for (prefix, count) in reg_decls(part) {
                if let Some(used) = max_reg_used(part, &prefix) {
                    if used >= count {
                        errors.push(format!(
                            "{f}/{entry_name}: %{prefix}{used} used but only %{prefix}<{count}> declared"
                        ));
                    }
                }
            }
        }
    }
    println!("ptx lint: {} files, {n_entries} kernel entries checked", files.len());
    assert!(files.len() >= 80, "expected the ptx files to be found, got {}", files.len());
    assert!(errors.is_empty(), "ptx lint failures:\n{}", errors.join("\n"));
}
