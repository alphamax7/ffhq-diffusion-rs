//! Static checks over every PTX kernel in the crate — header, entry name, `.maxntid`,
//! branch targets and register bounds. These are exactly the mistakes that otherwise
//! surface as a `ptxas` error only on a machine with a GPU.

fn ptx_consts(src: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find("_PTX: &str = r#\"") {
        let at = pos + rel;
        let start = src[..at].rfind("pub const ").unwrap_or(0);
        let name = src[start + "pub const ".len()..at].trim().to_string();
        let body_start = at + "_PTX: &str = r#\"".len();
        let body_end = match src[body_start..].find("\"#;") {
            Some(e) => body_start + e,
            None => break,
        };
        out.push((name, src[body_start..body_end].to_string()));
        pos = body_end;
    }
    out
}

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

#[test]
fn every_ptx_kernel_is_well_formed() {
    let sources = [
        ("kernels.rs", include_str!("../src/kernels.rs")),
        ("llm.rs", include_str!("../src/llm.rs")),
    ];
    let mut n_consts = 0usize;
    let mut n_entries = 0usize;
    let mut errors: Vec<String> = Vec::new();
    for (file, src) in sources {
        for (name, body) in ptx_consts(src) {
            n_consts += 1;
            for need in [".version", ".target", ".address_size"] {
                if !body.contains(need) {
                    errors.push(format!("{file}:{name}: missing {need}"));
                }
            }
            let parts: Vec<&str> = body.split(".visible .entry").skip(1).collect();
            if parts.is_empty() {
                errors.push(format!("{file}:{name}: no .visible .entry"));
            }
            for part in parts {
                n_entries += 1;
                let entry_name: String =
                    part.trim_start().chars().take_while(|c| !c.is_whitespace() && *c != '(').collect();
                if !part.contains(".maxntid") {
                    errors.push(format!("{file}:{name}/{entry_name}: missing .maxntid"));
                }
                let defs = labels(part);
                for b in branches(part) {
                    if !defs.contains(&b) {
                        errors.push(format!("{file}:{name}/{entry_name}: branch to undefined label {b}"));
                    }
                }
                for (prefix, count) in reg_decls(part) {
                    if let Some(used) = max_reg_used(part, &prefix) {
                        if used >= count {
                            errors.push(format!(
                                "{file}:{name}/{entry_name}: %{prefix}{used} used but only %{prefix}<{count}> declared"
                            ));
                        }
                    }
                }
            }
        }
    }
    println!("ptx lint: {n_consts} consts, {n_entries} kernel entries checked");
    assert!(n_consts >= 80, "expected the PTX consts to be found, got {n_consts}");
    assert!(errors.is_empty(), "ptx lint failures:\n{}", errors.join("\n"));
}
