//! Cycle 009: dataset audit, leakage checks and the degree-only shortcut baseline.
//!
//! Everything here reads a frozen `K2D1` split and recomputes the labels with the BFS
//! oracle. Nothing is regenerated or changed: the audit is read-only evidence.
//!
//! Checks per split:
//! - structural validity: `1 <= n <= 32`, `src != dst`, no self-loop, no edge to an
//!   inactive slot;
//! - labels: `label == (BFS(src, dst) is Some)` and, for positives, the stored `dist`
//!   equals the BFS shortest path;
//! - pairing: samples come in `(positive, negative)` pairs at indices `2i, 2i+1`; the
//!   negative must have the positive's in/out degree sequence (degree-preserving rewire);
//! - duplicates: the same graph, the same query `(graph, src, dst)`, and relabelled
//!   duplicates (same 1-WL colour fingerprint, different adjacency);
//! - statistics: class balance, per-`n` and per-path buckets, edge/density/degree means.
//!
//! Across splits: duplicate graphs, duplicate queries and relabelled duplicates that
//! appear in two different splits (leakage).
//!
//! Shortcut baseline: logistic regression on degree/statistics features only
//! ([`SHORTCUT_FEATURES`]), trained on `train` and scored on every split. The features are
//! label-free graph statistics; if they separate the classes, the generator leaks.

use super::data;
use super::graph::{
    adv_kind, bfs, gen_split_stats, has_cycle, AdvKind, Sample, SplitSpec, ADV_NAMES, HIGH_DEG_MIN,
    MAX_NODES, STRESS, TEST, TEST_LEN, TRAIN, VAL, VAL_LEN,
};
use super::json::Json;
use crate::unet::Rng;
use std::collections::BTreeMap;
use std::collections::HashMap;

/// The six frozen split files, in generation order.
pub const SPLIT_NAMES: [&str; 6] = ["train", "val", "test", "val_len", "test_len", "stress"];

/// The split spec of a named split.
pub fn split_spec(name: &str) -> Option<SplitSpec> {
    match name {
        "train" => Some(TRAIN),
        "val" => Some(VAL),
        "test" => Some(TEST),
        "val_len" => Some(VAL_LEN),
        "test_len" => Some(TEST_LEN),
        "stress" => Some(STRESS),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------
// Hashing
// ---------------------------------------------------------------------------------------

/// FNV-1a 64-bit.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn mix(h: &mut u64, x: u64) {
    *h ^= x;
    *h = h.wrapping_mul(0x0000_0100_0000_01b3);
}

/// Canonical byte key of a graph: `n` then the `n` adjacency rows (little-endian u32).
pub fn graph_key(s: &Sample) -> Vec<u8> {
    let mut v = Vec::with_capacity(1 + 4 * s.adj.len());
    v.push(s.n as u8);
    for m in &s.adj {
        v.extend_from_slice(&m.to_le_bytes());
    }
    v
}

/// Per-node 1-WL colours of a graph: seeded with the in/out degree (and, when `marks`,
/// the source and target flags), then refined for three rounds by the sorted multisets
/// of out- and in-neighbour colours. Two isomorphic graphs produce the same colour for
/// corresponding nodes; the colour multiset is the relabel-invariant fingerprint.
pub fn wl_colours(s: &Sample, marks: bool) -> Vec<u64> {
    let n = s.n;
    if n == 0 || s.adj.len() != n {
        return Vec::new();
    }
    let out_deg = s.out_deg();
    let in_deg = s.in_deg();
    let mut col: Vec<u64> = (0..n)
        .map(|v| {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            if marks {
                mix(&mut h, (v == s.src) as u64);
                mix(&mut h, (v == s.dst) as u64);
            }
            mix(&mut h, out_deg[v] as u64);
            mix(&mut h, in_deg[v] as u64);
            h
        })
        .collect();
    for _ in 0..3 {
        let mut next = vec![0u64; n];
        for v in 0..n {
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            mix(&mut h, col[v]);
            let mut oc: Vec<u64> = Vec::new();
            let mut m = s.adj[v];
            while m != 0 {
                let j = m.trailing_zeros() as usize;
                m &= m - 1;
                if j < n {
                    oc.push(col[j]);
                }
            }
            oc.sort_unstable();
            for c in &oc {
                mix(&mut h, *c);
            }
            mix(&mut h, 0xffff_ffff_ffff_ffff);
            let mut ic: Vec<u64> = Vec::new();
            for u in 0..n {
                if (s.adj[u] >> v) & 1 == 1 {
                    ic.push(col[u]);
                }
            }
            ic.sort_unstable();
            for c in &ic {
                mix(&mut h, *c);
            }
            next[v] = h;
        }
        col = next;
    }
    col
}

/// A relabel-invariant fingerprint of a graph (the sorted 1-WL colours with the
/// source/target marks). Two isomorphic graphs have the same fingerprint; two graphs
/// with the same fingerprint are *candidate* relabellings (a necessary, not sufficient,
/// condition — see [`isomorphic`] for the exact verdict).
pub fn wl_fingerprint(s: &Sample) -> u64 {
    let mut col = wl_colours(s, true);
    if col.is_empty() {
        return 0;
    }
    col.sort_unstable();
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    mix(&mut h, s.n as u64);
    for c in &col {
        mix(&mut h, *c);
    }
    h
}

/// Exact directed graph isomorphism by colour-class backtracking (Cycle 010).
///
/// `marks = true` requires the bijection to send `src` to `src` and `dst` to `dst` (the
/// query-preserving isomorphism); `marks = false` ignores the source/target flags (same
/// graph, possibly a different query). The 1-WL colours are only a necessary condition
/// and are used to shrink the search; the answer is decided by checking every edge
/// against the candidate bijection.
pub fn isomorphic(a: &Sample, b: &Sample, marks: bool) -> bool {
    if a.n != b.n || a.adj.len() != a.n || b.adj.len() != b.n {
        return false;
    }
    let n = a.n;
    if n == 0 {
        return true;
    }
    let ca = wl_colours(a, marks);
    let cb = wl_colours(b, marks);
    if ca.len() != n || cb.len() != n {
        return false;
    }
    let mut cand: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if ca[i] == cb[j] {
                cand[i].push(j);
            }
        }
        if cand[i].is_empty() {
            return false;
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&i| cand[i].len());
    let mut map = vec![usize::MAX; n];
    let mut used = vec![false; n];
    iso_backtrack(a, b, &cand, &order, 0, &mut map, &mut used)
}

fn iso_backtrack(
    a: &Sample,
    b: &Sample,
    cand: &[Vec<usize>],
    order: &[usize],
    k: usize,
    map: &mut Vec<usize>,
    used: &mut Vec<bool>,
) -> bool {
    if k == order.len() {
        return true;
    }
    let i = order[k];
    for &j in &cand[i] {
        if used[j] {
            continue;
        }
        let mut ok = true;
        for &i2 in &order[..k] {
            let j2 = map[i2];
            let a_out = (a.adj[i] >> i2) & 1;
            let b_out = (b.adj[j] >> j2) & 1;
            let a_in = (a.adj[i2] >> i) & 1;
            let b_in = (b.adj[j2] >> j) & 1;
            if a_out != b_out || a_in != b_in {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        map[i] = j;
        used[j] = true;
        if iso_backtrack(a, b, cand, order, k + 1, map, used) {
            return true;
        }
        used[j] = false;
        map[i] = usize::MAX;
    }
    false
}

/// The exact verdict on a pair of graphs that share a 1-WL fingerprint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelabelVerdict {
    /// isomorphic with the source and target mapped onto each other: a duplicate query
    /// under node relabelling
    SameQuery,
    /// isomorphic as a graph, but the query (source/target) differs
    SameGraphOtherQuery,
    /// the 1-WL fingerprints collide but no bijection exists: a false positive
    NotIsomorphic,
}

impl RelabelVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            RelabelVerdict::SameQuery => "same_query",
            RelabelVerdict::SameGraphOtherQuery => "same_graph_other_query",
            RelabelVerdict::NotIsomorphic => "not_isomorphic",
        }
    }
}

/// Exact verdict for a candidate pair: query-preserving isomorphism first, then plain
/// graph isomorphism, else a 1-WL false positive.
pub fn relabel_verdict(a: &Sample, b: &Sample) -> RelabelVerdict {
    if isomorphic(a, b, true) {
        RelabelVerdict::SameQuery
    } else if isomorphic(a, b, false) {
        RelabelVerdict::SameGraphOtherQuery
    } else {
        RelabelVerdict::NotIsomorphic
    }
}

/// The method string recorded in the audit artifact.
pub const ISOMORPHISM_METHOD: &str = "exact_directed_colour_preserving_backtracking_v1";

// ---------------------------------------------------------------------------------------
// Per-split audit
// ---------------------------------------------------------------------------------------

/// The audit of one split. All counts are measured from the samples, never assumed.
#[derive(Clone, Debug)]
pub struct SplitAudit {
    pub name: String,
    pub samples: usize,
    pub reachable: usize,
    pub unreachable: usize,
    /// `n` -> (reachable, unreachable)
    pub per_n: BTreeMap<usize, (usize, usize)>,
    /// positive shortest-path bucket -> count (from the recomputed BFS)
    pub per_path: BTreeMap<usize, usize>,
    /// structurally invalid samples (bad `n`, `src`/`dst` range, `src == dst`, self-loop,
    /// edge to an inactive slot)
    pub invalid: usize,
    /// `label != (BFS(src, dst) is Some)`
    pub label_mismatch: usize,
    /// stored `dist` differs from the recomputed BFS distance (positives), or a negative
    /// stores a distance
    pub dist_mismatch: usize,
    /// paired positive/negative whose in/out degree sequences differ
    pub pair_degree_mismatch: usize,
    /// samples that are not in a `(positive, negative)` pair
    pub unpaired: usize,
    /// repeated graph inside the split
    pub duplicate_graphs: usize,
    /// repeated `(graph, src, dst)` inside the split
    pub duplicate_queries: usize,
    /// distinct relabellings sharing a 1-WL fingerprint that are an exact duplicate query
    /// under node relabelling (exact isomorphism with src/dst mapped onto each other)
    pub relabelled_duplicates: usize,
    /// isomorphic as a graph but with a different source/target query
    pub same_graph_other_query: usize,
    /// 1-WL fingerprint collisions that are not isomorphic (false positives)
    pub wl_false_positives: usize,
    /// the candidate pairs that were decided exactly: (a, b, verdict)
    pub relabel_candidates: Vec<(usize, usize, &'static str)>,
    pub mean_n: f64,
    pub mean_edges: f64,
    pub mean_density: f64,
    pub mean_src_out: f64,
    pub mean_dst_in: f64,
    pub max_degree: usize,
    pub pos_mean_edges: f64,
    pub neg_mean_edges: f64,
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<f64>() / xs.len() as f64
    }
}

/// Audit one split.
pub fn audit_split(name: &str, s: &[Sample]) -> SplitAudit {
    let mut per_n: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut per_path: BTreeMap<usize, usize> = BTreeMap::new();
    let (mut invalid, mut label_mismatch, mut dist_mismatch) = (0usize, 0usize, 0usize);
    let mut seen_graph: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut seen_query: HashMap<(Vec<u8>, usize, usize), usize> = HashMap::new();
    let mut wl: HashMap<u64, Vec<usize>> = HashMap::new();
    let (mut dup_graphs, mut dup_queries, mut relabelled) = (0usize, 0usize, 0usize);
    let (mut reachable, mut unreachable) = (0usize, 0usize);
    let mut ns: Vec<f64> = Vec::new();
    let mut es: Vec<f64> = Vec::new();
    let mut dens: Vec<f64> = Vec::new();
    let mut src_out: Vec<f64> = Vec::new();
    let mut dst_in: Vec<f64> = Vec::new();
    let mut pos_edges: Vec<f64> = Vec::new();
    let mut neg_edges: Vec<f64> = Vec::new();
    let mut max_degree = 0usize;

    for (i, x) in s.iter().enumerate() {
        // structural validity
        let mut bad = false;
        if x.n == 0 || x.n > MAX_NODES || x.adj.len() != x.n {
            bad = true;
        }
        if x.src >= x.n || x.dst >= x.n || x.src == x.dst {
            bad = true;
        }
        for (r, m) in x.adj.iter().enumerate() {
            if r < 32 && (m >> r) & 1 == 1 {
                bad = true; // self-loop
            }
            if x.n < 32 && (*m >> x.n) != 0 {
                bad = true; // edge to an inactive slot
            }
        }
        if bad {
            invalid += 1;
        }

        // labels recomputed with the BFS oracle
        let bfs_d = bfs(&x.adj, x.src, x.dst);
        let reach = bfs_d.is_some();
        if reach != x.label {
            label_mismatch += 1;
        }
        if x.label {
            reachable += 1;
            match (x.dist, bfs_d) {
                (Some(a), Some(b)) if a == b => {}
                _ => dist_mismatch += 1,
            }
            if let Some(p) = bfs_d {
                *per_path.entry(p).or_insert(0) += 1;
            }
            pos_edges.push(x.edges() as f64);
        } else {
            unreachable += 1;
            if x.dist.is_some() || bfs_d.is_some() {
                dist_mismatch += 1;
            }
            neg_edges.push(x.edges() as f64);
        }

        let e = per_n.entry(x.n).or_insert((0, 0));
        if x.label {
            e.0 += 1;
        } else {
            e.1 += 1;
        }

        // duplicates
        let gk = graph_key(x);
        if seen_graph.insert(gk.clone(), i).is_some() {
            dup_graphs += 1;
        }
        if seen_query.insert((gk, x.src, x.dst), i).is_some() {
            dup_queries += 1;
        }
        wl.entry(wl_fingerprint(x)).or_default().push(i);

        // statistics
        ns.push(x.n as f64);
        let ne = x.edges() as f64;
        es.push(ne);
        let denom = (x.n as f64) * ((x.n as f64) - 1.0);
        dens.push(if denom > 0.0 { ne / denom } else { 0.0 });
        let od = x.out_deg();
        let id = x.in_deg();
        src_out.push(od.get(x.src).copied().unwrap_or(0) as f64);
        dst_in.push(id.get(x.dst).copied().unwrap_or(0) as f64);
        for d in od.iter().chain(id.iter()) {
            if *d > max_degree {
                max_degree = *d;
            }
        }
    }

    // exact verdicts for every 1-WL collision pair (not just the fingerprint count)
    let mut other_query = 0usize;
    let mut wl_false = 0usize;
    let mut candidates: Vec<(usize, usize, &'static str)> = Vec::new();
    let mut buckets: Vec<&Vec<usize>> = wl.values().collect();
    buckets.sort();
    for idxs in buckets {
        if idxs.len() < 2 {
            continue;
        }
        // keep the pair loop bounded if a bucket is huge
        let idxs = if idxs.len() > 64 { &idxs[..64] } else { idxs.as_slice() };
        for a in 0..idxs.len() {
            for b in (a + 1)..idxs.len() {
                let (ia, ib) = (idxs[a], idxs[b]);
                if graph_key(&s[ia]) == graph_key(&s[ib]) {
                    continue; // exact duplicate, counted by duplicate_graphs
                }
                let v = relabel_verdict(&s[ia], &s[ib]);
                match v {
                    RelabelVerdict::SameQuery => relabelled += 1,
                    RelabelVerdict::SameGraphOtherQuery => other_query += 1,
                    RelabelVerdict::NotIsomorphic => wl_false += 1,
                }
                if candidates.len() < 128 {
                    candidates.push((ia, ib, v.as_str()));
                }
            }
        }
    }

    // pairing: samples are emitted as (positive, negative) pairs
    let mut pair_degree_mismatch = 0usize;
    let mut unpaired = 0usize;
    let mut i = 0usize;
    while i + 1 < s.len() {
        let (p, q) = (&s[i], &s[i + 1]);
        if p.label && !q.label {
            if p.out_deg() != q.out_deg() || p.in_deg() != q.in_deg() {
                pair_degree_mismatch += 1;
            }
        } else {
            unpaired += 2;
        }
        i += 2;
    }
    if s.len() % 2 == 1 {
        unpaired += 1;
    }

    SplitAudit {
        name: name.to_string(),
        samples: s.len(),
        reachable,
        unreachable,
        per_n,
        per_path,
        invalid,
        label_mismatch,
        dist_mismatch,
        pair_degree_mismatch,
        unpaired,
        duplicate_graphs: dup_graphs,
        duplicate_queries: dup_queries,
        relabelled_duplicates: relabelled,
        same_graph_other_query: other_query,
        wl_false_positives: wl_false,
        relabel_candidates: candidates,
        mean_n: mean(&ns),
        mean_edges: mean(&es),
        mean_density: mean(&dens),
        mean_src_out: mean(&src_out),
        mean_dst_in: mean(&dst_in),
        max_degree,
        pos_mean_edges: mean(&pos_edges),
        neg_mean_edges: mean(&neg_edges),
    }
}

impl SplitAudit {
    /// Problems the audit found (empty = clean).
    pub fn problems(&self) -> Vec<String> {
        let mut v = Vec::new();
        if self.invalid > 0 {
            v.push(format!("{} invalid samples", self.invalid));
        }
        if self.label_mismatch > 0 {
            v.push(format!("{} label mismatches", self.label_mismatch));
        }
        if self.dist_mismatch > 0 {
            v.push(format!("{} distance mismatches", self.dist_mismatch));
        }
        if self.pair_degree_mismatch > 0 {
            v.push(format!("{} degree-mismatched pairs", self.pair_degree_mismatch));
        }
        if self.unpaired > 0 {
            v.push(format!("{} unpaired samples", self.unpaired));
        }
        if self.duplicate_graphs > 0 {
            v.push(format!("{} duplicate graphs", self.duplicate_graphs));
        }
        if self.duplicate_queries > 0 {
            v.push(format!("{} duplicate queries", self.duplicate_queries));
        }
        if self.relabelled_duplicates > 0 {
            v.push(format!("{} relabelled duplicates", self.relabelled_duplicates));
        }
        v
    }

    pub fn to_json(&self, hash: Option<u64>) -> Json {
        let mut o = Json::obj();
        o.set("name", Json::str(&self.name));
        o.set("samples", Json::uint(self.samples as u64));
        o.set("reachable", Json::uint(self.reachable as u64));
        o.set("unreachable", Json::uint(self.unreachable as u64));
        let mut pn = Json::obj();
        for (n, (p, q)) in &self.per_n {
            let mut a = Json::arr();
            a.push(Json::uint(*p as u64));
            a.push(Json::uint(*q as u64));
            pn.set(&n.to_string(), a);
        }
        o.set("per_n", pn);
        let mut pp = Json::obj();
        for (p, c) in &self.per_path {
            pp.set(&p.to_string(), Json::uint(*c as u64));
        }
        o.set("per_path", pp);
        o.set("invalid", Json::uint(self.invalid as u64));
        o.set("label_mismatch", Json::uint(self.label_mismatch as u64));
        o.set("dist_mismatch", Json::uint(self.dist_mismatch as u64));
        o.set("pair_degree_mismatch", Json::uint(self.pair_degree_mismatch as u64));
        o.set("unpaired", Json::uint(self.unpaired as u64));
        o.set("duplicate_graphs", Json::uint(self.duplicate_graphs as u64));
        o.set("duplicate_queries", Json::uint(self.duplicate_queries as u64));
        o.set("relabelled_duplicates", Json::uint(self.relabelled_duplicates as u64));
        o.set("same_graph_other_query", Json::uint(self.same_graph_other_query as u64));
        o.set("wl_false_positives", Json::uint(self.wl_false_positives as u64));
        o.set("isomorphism_method", Json::str(ISOMORPHISM_METHOD));
        let mut rc = Json::arr();
        for (a, b, v) in &self.relabel_candidates {
            let mut e = Json::obj();
            e.set("a", Json::uint(*a as u64));
            e.set("b", Json::uint(*b as u64));
            e.set("verdict", Json::str(v));
            rc.push(e);
        }
        o.set("relabel_candidates", rc);
        o.set("mean_n", Json::num(round6(self.mean_n)));
        o.set("mean_edges", Json::num(round6(self.mean_edges)));
        o.set("mean_density", Json::num(round6(self.mean_density)));
        o.set("mean_src_out", Json::num(round6(self.mean_src_out)));
        o.set("mean_dst_in", Json::num(round6(self.mean_dst_in)));
        o.set("max_degree", Json::uint(self.max_degree as u64));
        o.set("pos_mean_edges", Json::num(round6(self.pos_mean_edges)));
        o.set("neg_mean_edges", Json::num(round6(self.neg_mean_edges)));
        match hash {
            Some(h) => o.set("hash_fnv1a64", Json::str(&format!("{h:016x}"))),
            None => o.set("hash_fnv1a64", Json::Null),
        };
        o
    }
}

fn round6(x: f64) -> f64 {
    (x * 1e6).round() / 1e6
}

// ---------------------------------------------------------------------------------------
// Cross-split leakage
// ---------------------------------------------------------------------------------------

/// Graphs or queries that appear in more than one split.
#[derive(Clone, Debug, Default)]
pub struct CrossLeaks {
    pub duplicate_graphs: usize,
    pub duplicate_queries: usize,
    pub relabelled_duplicates: usize,
    pub examples: Vec<String>,
}

impl CrossLeaks {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("duplicate_graphs", Json::uint(self.duplicate_graphs as u64));
        o.set("duplicate_queries", Json::uint(self.duplicate_queries as u64));
        o.set("relabelled_duplicates", Json::uint(self.relabelled_duplicates as u64));
        o.set("same_graph_other_query", Json::uint(self.same_graph_other_query as u64));
        o.set("wl_false_positives", Json::uint(self.wl_false_positives as u64));
        o.set("isomorphism_method", Json::str(ISOMORPHISM_METHOD));
        let mut rc = Json::arr();
        for (a, b, v) in &self.relabel_candidates {
            let mut e = Json::obj();
            e.set("a", Json::uint(*a as u64));
            e.set("b", Json::uint(*b as u64));
            e.set("verdict", Json::str(v));
            rc.push(e);
        }
        o.set("relabel_candidates", rc);
        let mut a = Json::arr();
        for e in &self.examples {
            a.push(Json::str(e));
        }
        o.set("examples", a);
        o
    }
}

fn push_example(v: &mut Vec<String>, s: String) {
    if v.len() < 8 {
        v.push(s);
    }
}

/// Compare every split against every other one.
pub fn cross_split_leaks(splits: &[(String, Vec<Sample>)]) -> CrossLeaks {
    let mut out = CrossLeaks::default();
    let mut graph_owner: HashMap<Vec<u8>, String> = HashMap::new();
    let mut query_owner: HashMap<(Vec<u8>, usize, usize), String> = HashMap::new();
    let mut wl_owner: HashMap<u64, (String, Vec<u8>)> = HashMap::new();
    for (name, samples) in splits {
        for x in samples {
            let gk = graph_key(x);
            let g_owner = graph_owner.get(&gk).cloned();
            match g_owner {
                Some(o) => {
                    if &o != name {
                        out.duplicate_graphs += 1;
                        push_example(
                            &mut out.examples,
                            format!("graph in {o} and {name} (n={})", x.n),
                        );
                    }
                }
                None => {
                    graph_owner.insert(gk.clone(), name.clone());
                }
            }
            let qk = (gk.clone(), x.src, x.dst);
            let q_owner = query_owner.get(&qk).cloned();
            match q_owner {
                Some(o) => {
                    if &o != name {
                        out.duplicate_queries += 1;
                    }
                }
                None => {
                    query_owner.insert(qk, name.clone());
                }
            }
            let wf = wl_fingerprint(x);
            let w_owner = wl_owner.get(&wf).cloned();
            match w_owner {
                Some((o, k)) => {
                    if &o != name && k != gk {
                        out.relabelled_duplicates += 1;
                        push_example(
                            &mut out.examples,
                            format!("relabelled graph in {o} and {name} (n={})", x.n),
                        );
                    }
                }
                None => {
                    wl_owner.insert(wf, (name.clone(), gk));
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Degree-only shortcut baseline
// ---------------------------------------------------------------------------------------

/// The label-free graph statistics the shortcut baseline may use.
pub const SHORTCUT_FEATURES: [&str; 8] = [
    "n",
    "edges",
    "density",
    "src_out_deg",
    "dst_in_deg",
    "mean_degree",
    "max_out_deg",
    "max_in_deg",
];

/// The feature vector of one sample.
pub fn shortcut_features(s: &Sample) -> [f64; 8] {
    let n = s.n.max(1) as f64;
    let e = s.edges() as f64;
    let od = s.out_deg();
    let id = s.in_deg();
    let max_out = od.iter().copied().max().unwrap_or(0) as f64;
    let max_in = id.iter().copied().max().unwrap_or(0) as f64;
    let src_out = od.get(s.src).copied().unwrap_or(0) as f64;
    let dst_in = id.get(s.dst).copied().unwrap_or(0) as f64;
    let denom = (s.n as f64) * ((s.n as f64) - 1.0);
    let density = if denom > 0.0 { e / denom } else { 0.0 };
    [s.n as f64, e, density, src_out, dst_in, e / n, max_out, max_in]
}

/// One scored split: accuracy, the majority-class reference and the bootstrap interval.
#[derive(Clone, Debug)]
pub struct EvalScore {
    pub split: String,
    pub accuracy: f64,
    pub majority: f64,
    /// 2.5 % percentile of the example-bootstrap accuracy
    pub ci_lo: f64,
    /// 97.5 % percentile of the example-bootstrap accuracy
    pub ci_hi: f64,
}

/// The shortcut baseline result: logistic regression on [`SHORTCUT_FEATURES`], fitted on
/// the training split and scored on every split, with an example-level bootstrap interval
/// (a point estimate alone is not evidence that shortcuts are absent).
#[derive(Clone, Debug)]
pub struct ShortcutReport {
    pub features: Vec<String>,
    pub iterations: usize,
    pub learning_rate: f64,
    /// the split the classifier was fitted on
    pub fit_split: String,
    pub bootstrap_reps: usize,
    pub bootstrap_seed: u64,
    pub train_accuracy: f64,
    pub train_majority: f64,
    pub evals: Vec<EvalScore>,
}

/// Number of example-bootstrap resamples for the shortcut accuracy interval.
pub const SHORTCUT_BOOTSTRAP_REPS: usize = 1000;
/// RNG seed of the example bootstrap (fixed, so the report is reproducible).
pub const SHORTCUT_BOOTSTRAP_SEED: u64 = 0x5eed_5eed;

impl ShortcutReport {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("model", Json::str("logistic_regression_on_graph_statistics"));
        o.set("fit_split", Json::str(&self.fit_split));
        let mut f = Json::arr();
        for x in &self.features {
            f.push(Json::str(x));
        }
        o.set("features", f);
        o.set("iterations", Json::uint(self.iterations as u64));
        o.set("learning_rate", Json::num(self.learning_rate));
        o.set("rng_seed", Json::Null);
        o.set(
            "rng_note",
            Json::str("the fit is deterministic (zero init, full-batch GD); no RNG is used"),
        );
        o.set("bootstrap_reps", Json::uint(self.bootstrap_reps as u64));
        o.set("bootstrap_seed", Json::uint(self.bootstrap_seed));
        o.set("train_accuracy", Json::num(round6(self.train_accuracy)));
        o.set("train_majority", Json::num(round6(self.train_majority)));
        let mut a = Json::arr();
        for e in &self.evals {
            let mut x = Json::obj();
            x.set("split", Json::str(&e.split));
            x.set("accuracy", Json::num(round6(e.accuracy)));
            x.set("majority_accuracy", Json::num(round6(e.majority)));
            x.set("ci95_lo", Json::num(round6(e.ci_lo)));
            x.set("ci95_hi", Json::num(round6(e.ci_hi)));
            a.push(x);
        }
        o.set("evals", a);
        o
    }
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// Train the degree-only logistic baseline on `train` and score it on every `(name, set)`.
/// Deterministic: zero initialization, full-batch gradient descent, fixed 2000 steps.
pub fn shortcut_baseline(
    train: &[Sample],
    evals: &[(String, &[Sample])],
) -> ShortcutReport {
    const NF: usize = 8;
    const ITERS: usize = 2000;
    const LR: f64 = 0.5;
    let xs: Vec<[f64; 8]> = train.iter().map(shortcut_features).collect();
    let ys: Vec<f64> = train.iter().map(|s| if s.label { 1.0 } else { 0.0 }).collect();
    let m = xs.len().max(1) as f64;
    let mut mean = [0f64; NF];
    for x in &xs {
        for j in 0..NF {
            mean[j] += x[j];
        }
    }
    for j in 0..NF {
        mean[j] /= m;
    }
    let mut sd = [0f64; NF];
    for x in &xs {
        for j in 0..NF {
            let d = x[j] - mean[j];
            sd[j] += d * d;
        }
    }
    for j in 0..NF {
        sd[j] = (sd[j] / m).sqrt();
        if sd[j] < 1e-9 {
            sd[j] = 1.0;
        }
    }
    let zs: Vec<[f64; 8]> = xs
        .iter()
        .map(|x| {
            let mut z = [0f64; NF];
            for j in 0..NF {
                z[j] = (x[j] - mean[j]) / sd[j];
            }
            z
        })
        .collect();
    let mut w = [0f64; NF];
    let mut b = 0f64;
    for _ in 0..ITERS {
        let mut gw = [0f64; NF];
        let mut gb = 0f64;
        for (z, y) in zs.iter().zip(ys.iter()) {
            let mut s = b;
            for j in 0..NF {
                s += w[j] * z[j];
            }
            let e = sigmoid(s) - y;
            gb += e;
            for j in 0..NF {
                gw[j] += e * z[j];
            }
        }
        b -= LR * gb / m;
        for j in 0..NF {
            w[j] -= LR * gw[j] / m;
        }
    }

    let predict = |s: &Sample| -> bool {
        let x = shortcut_features(s);
        let mut z = b;
        for j in 0..NF {
            z += w[j] * (x[j] - mean[j]) / sd[j];
        }
        z > 0.0
    };
    let accuracy = |set: &[Sample]| -> (f64, f64) {
        if set.is_empty() {
            return (0.0, 0.0);
        }
        let mut ok = 0usize;
        let mut pos = 0usize;
        for s in set {
            if predict(s) == s.label {
                ok += 1;
            }
            if s.label {
                pos += 1;
            }
        }
        let majority = pos.max(set.len() - pos) as f64 / set.len() as f64;
        (ok as f64 / set.len() as f64, majority)
    };
    let (train_accuracy, train_majority) = accuracy(train);
    let mut ev = Vec::new();
    for (name, set) in evals {
        let (a, maj) = accuracy(*set);
        let (ci_lo, ci_hi) =
            bootstrap_ci(*set, &predict, SHORTCUT_BOOTSTRAP_REPS, SHORTCUT_BOOTSTRAP_SEED);
        ev.push(EvalScore {
            split: name.clone(),
            accuracy: a,
            majority: maj,
            ci_lo,
            ci_hi,
        });
    }
    ShortcutReport {
        features: SHORTCUT_FEATURES.iter().map(|s| s.to_string()).collect(),
        iterations: ITERS,
        learning_rate: LR,
        fit_split: "train".to_string(),
        bootstrap_reps: SHORTCUT_BOOTSTRAP_REPS,
        bootstrap_seed: SHORTCUT_BOOTSTRAP_SEED,
        train_accuracy,
        train_majority,
        evals: ev,
    }
}

/// Percentile bootstrap interval of the accuracy of `predict` on `set`, resampling
/// examples with replacement (deterministic for a fixed seed).
fn bootstrap_ci(
    set: &[Sample],
    predict: &dyn Fn(&Sample) -> bool,
    reps: usize,
    seed: u64,
) -> (f64, f64) {
    let n = set.len();
    if n == 0 || reps == 0 {
        return (0.0, 0.0);
    }
    let mut rng = Rng::new(seed);
    let mut accs: Vec<f64> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let mut ok = 0usize;
        for _ in 0..n {
            let i = rng.below(n);
            if predict(&set[i]) == set[i].label {
                ok += 1;
            }
        }
        accs.push(ok as f64 / n as f64);
    }
    accs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let lo = accs[((reps as f64 * 0.025) as usize).min(reps - 1)];
    let hi = accs[((reps as f64 * 0.975) as usize).min(reps - 1)];
    (lo, hi)
}

// ---------------------------------------------------------------------------------------
// Directory audit
// ---------------------------------------------------------------------------------------

/// Everything the audit produced for one data directory.
#[derive(Clone, Debug)]
pub struct AuditReport {
    /// the six primary splits (train, val, test, val_len, test_len, stress)
    pub splits: Vec<SplitAudit>,
    /// the four adversarial holdout slices, kept separate from the primary splits
    pub adversarial: Vec<SplitAudit>,
    /// (slice, positives, positives with the adversarial property): coverage evidence
    pub adv_coverage: Vec<(String, usize, usize)>,
    pub hashes: Vec<(String, Option<u64>)>,
    pub cross: CrossLeaks,
    pub shortcut: Option<ShortcutReport>,
    /// (split, samples, mismatches) when a regeneration check was requested
    pub regen: Option<Vec<(String, usize, usize)>>,
    /// the `k2 gen --seed` value, when known
    pub generation_seed: Option<u64>,
    /// (split, RNG state at the start of that split) from the regeneration check
    pub split_start_states: Vec<(String, u64)>,
    pub environment: String,
    pub command: String,
    pub commit: Option<String>,
    pub notes: Vec<String>,
}

/// Regenerate the splits from `seed` (in the frozen generation order and with the sample
/// counts found on disk) and compare them sample by sample. Also returns the RNG state
/// at the start of every split (the per-split generation seed).
pub fn regen_check(
    seed: u64,
    loaded: &[(String, Vec<Sample>)],
) -> Result<(Vec<(String, usize, usize)>, Vec<(String, u64)>), String> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    let mut states = Vec::new();
    for (name, have) in loaded {
        let Some(spec) = split_spec(name) else {
            continue;
        };
        states.push((name.clone(), rng.0));
        let (again, _st) = gen_split_stats(&mut rng, &spec, have.len());
        let mut bad = 0usize;
        let n = again.len().max(have.len());
        for i in 0..n {
            match (again.get(i), have.get(i)) {
                (Some(a), Some(b)) if a == b => {}
                _ => bad += 1,
            }
        }
        out.push((name.clone(), have.len(), bad));
    }
    Ok((out, states))
}

/// How many positives of an adversarial slice carry its defining property.
pub fn adv_property_hits(kind: AdvKind, s: &[Sample]) -> (usize, usize) {
    let mut pos = 0usize;
    let mut hits = 0usize;
    for x in s.iter().filter(|x| x.label) {
        pos += 1;
        let ok = match kind {
            AdvKind::Cycles => has_cycle(&x.adj),
            AdvKind::Branch => (0..x.n).any(|v| {
                v != x.src
                    && bfs(&x.adj, x.src, v).is_some()
                    && bfs(&x.adj, v, x.dst).is_none()
            }),
            AdvKind::HighDegree => {
                let od = x.out_deg();
                let id = x.in_deg();
                od.get(x.src).copied().unwrap_or(0) >= HIGH_DEG_MIN
                    && id.get(x.dst).copied().unwrap_or(0) >= HIGH_DEG_MIN
            }
            AdvKind::DegreeMatched => true,
        };
        if ok {
            hits += 1;
        }
    }
    (pos, hits)
}

/// Audit every split file present in `dir`: the six primary splits and the four
/// adversarial holdout slices when they exist.
pub fn audit_dir(
    dir: &str,
    seed: Option<u64>,
    regen: bool,
    command: &str,
    commit: Option<&str>,
) -> Result<AuditReport, String> {
    let mut loaded: Vec<(String, Vec<Sample>)> = Vec::new();
    let mut hashes: Vec<(String, Option<u64>)> = Vec::new();
    for name in SPLIT_NAMES {
        let path = format!("{dir}/{name}.bin");
        if !std::path::Path::new(&path).exists() {
            hashes.push((name.to_string(), None));
            continue;
        }
        let samples = data::load(&path)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("read {path}: {e}"))?;
        hashes.push((name.to_string(), Some(fnv1a64(&bytes))));
        loaded.push((name.to_string(), samples));
    }
    if loaded.is_empty() {
        return Err(format!("no split files ({}.bin) found in {dir}", SPLIT_NAMES.join(", ")));
    }
    let splits: Vec<SplitAudit> = loaded
        .iter()
        .map(|(name, s)| audit_split(name, s))
        .collect();
    let cross = cross_split_leaks(&loaded);
    let shortcut = loaded
        .iter()
        .find(|(name, _)| name.as_str() == "train")
        .map(|(_, train)| {
            let evals: Vec<(String, &[Sample])> = loaded
                .iter()
                .map(|(n, s)| (n.clone(), s.as_slice()))
                .collect();
            shortcut_baseline(train, &evals)
        });
    let mut regen_out = None;
    let mut start_states: Vec<(String, u64)> = Vec::new();
    if regen {
        match seed {
            Some(sd) => {
                let (r, st) = regen_check(sd, &loaded)?;
                regen_out = Some(r);
                start_states = st;
            }
            None => return Err("--regen needs --seed N".to_string()),
        }
    }
    // adversarial holdout slices, kept separate
    let mut adversarial: Vec<SplitAudit> = Vec::new();
    let mut adv_coverage: Vec<(String, usize, usize)> = Vec::new();
    for name in ADV_NAMES {
        let path = format!("{dir}/{name}.bin");
        if !std::path::Path::new(&path).exists() {
            continue;
        }
        let samples = data::load(&path)?;
        let bytes = std::fs::read(&path).map_err(|e| format!("read {path}: {e}"))?;
        hashes.push((name.to_string(), Some(fnv1a64(&bytes))));
        if let Some(kind) = adv_kind(name) {
            let (pos, hits) = adv_property_hits(kind, &samples);
            adv_coverage.push((name.to_string(), pos, hits));
        }
        adversarial.push(audit_split(name, &samples));
    }
    let mut notes = Vec::new();
    notes.push("K2D1 files carry no seed, generator version or split label; the seed is a k2 gen argument.".to_string());
    notes.push("Relabelled duplicates are now decided by exact colour-preserving backtracking isomorphism; the 1-WL fingerprint only proposes candidates.".to_string());
    notes.push("Adversarial slices are evaluation-only and never merged into the primary graph-size accuracy.".to_string());
    Ok(AuditReport {
        splits,
        adversarial,
        adv_coverage,
        hashes,
        cross,
        shortcut,
        regen: regen_out,
        generation_seed: seed,
        split_start_states: start_states,
        environment: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        command: command.to_string(),
        commit: commit.map(|c| c.to_string()),
        notes,
    })
}

impl AuditReport {
    pub fn to_json(&self) -> Json {
        let mut o = Json::obj();
        o.set("schema", Json::str("k2-audit-v2"));
        let mut arr = Json::arr();
        for a in self.splits.iter() {
            let h = self
                .hashes
                .iter()
                .find(|(n, _)| *n == a.name)
                .and_then(|(_, h)| *h);
            arr.push(a.to_json(h));
        }
        o.set("splits", arr);
        let mut adv = Json::arr();
        for a in self.adversarial.iter() {
            let h = self
                .hashes
                .iter()
                .find(|(n, _)| *n == a.name)
                .and_then(|(_, h)| *h);
            let mut j = a.to_json(h);
            for (name, pos, hits) in &self.adv_coverage {
                if *name == a.name {
                    j.set("positives", Json::uint(*pos as u64));
                    j.set("property_hits", Json::uint(*hits as u64));
                }
            }
            adv.push(j);
        }
        o.set("adversarial", adv);
        o.set("cross_split", self.cross.to_json());
        match &self.shortcut {
            Some(s) => o.set("shortcut_baseline", s.to_json()),
            None => o.set("shortcut_baseline", Json::Null),
        };
        match &self.regen {
            Some(r) => {
                let mut a = Json::arr();
                for (name, n, bad) in r {
                    let mut e = Json::obj();
                    e.set("split", Json::str(name));
                    e.set("samples", Json::uint(*n as u64));
                    e.set("mismatches", Json::uint(*bad as u64));
                    a.push(e);
                }
                o.set("regen_check", a)
            }
            None => o.set("regen_check", Json::Null),
        };
        let mut prov = Json::obj();
        prov.set("tool", Json::str("k2 audit"));
        prov.set("schema", Json::str("k2-audit-v2"));
        prov.set("command", Json::str(&self.command));
        prov.set("environment", Json::str(&self.environment));
        match &self.commit {
            Some(c) => prov.set("commit", Json::str(c)),
            None => prov.set("commit", Json::Null),
        };
        match self.generation_seed {
            Some(s) => prov.set("generation_seed", Json::uint(s)),
            None => prov.set("generation_seed", Json::Null),
        }
        let mut ss = Json::arr();
        for (name, state) in &self.split_start_states {
            let mut e = Json::obj();
            e.set("split", Json::str(name));
            e.set("rng_state", Json::uint(*state));
            ss.push(e);
        }
        prov.set("split_start_states", ss);
        o.set("provenance", prov);
        let mut notes = Json::arr();
        for n in &self.notes {
            notes.push(Json::str(n));
        }
        o.set("notes", notes);
        o
    }

    /// Human-readable summary for the terminal.
    pub fn summary_text(&self) -> String {
        let mut s = String::new();
        for a in &self.splits {
            s.push_str(&format!(
                "{:8} {} samples ({} reachable / {} unreachable), mean n {:.1}, mean edges {:.1}, density {:.3}\n",
                a.name, a.samples, a.reachable, a.unreachable, a.mean_n, a.mean_edges, a.mean_density
            ));
            let mut buckets = String::new();
            for (p, c) in &a.per_path {
                buckets.push_str(&format!(" p{p}={c}"));
            }
            s.push_str(&format!("         path buckets:{buckets}\n"));
            let probs = a.problems();
            if probs.is_empty() {
                s.push_str("         clean: labels, distances, pairs, duplicates all ok\n");
            } else {
                s.push_str(&format!("         PROBLEMS: {}\n", probs.join(", ")));
            }
            s.push_str(&format!(
                "         shortcut-relevant: src out-deg {:.2}, dst in-deg {:.2}, max degree {}, positive/negative mean edges {:.1}/{:.1}\n",
                a.mean_src_out, a.mean_dst_in, a.max_degree, a.pos_mean_edges, a.neg_mean_edges
            ));
        }
        s.push_str(&format!(
            "cross-split: {} duplicate graphs, {} duplicate queries, {} relabelled duplicates\n",
            self.cross.duplicate_graphs, self.cross.duplicate_queries, self.cross.relabelled_duplicates
        ));
        match &self.shortcut {
            Some(sc) => {
                s.push_str(&format!(
                    "shortcut baseline (degree statistics only, {} features, {} GD steps): train {:.3} (majority {:.3})\n",
                    sc.features.len(),
                    sc.iterations,
                    sc.train_accuracy,
                    sc.train_majority
                ));
                for e in &sc.evals {
                    s.push_str(&format!(
                        "  {:8} accuracy {:.3} (majority {:.3}) 95% CI [{:.3}, {:.3}]\n",
                        e.split, e.accuracy, e.majority, e.ci_lo, e.ci_hi
                    ));
                }
            }
            None => s.push_str("shortcut baseline: skipped (no train.bin)\n"),
        }
        match &self.regen {
            Some(r) => {
                for (name, n, bad) in r {
                    s.push_str(&format!("regen check {name:8}: {n} samples, {bad} mismatches\n"));
                }
            }
            None => s.push_str("regen check: skipped (pass --seed N --regen)\n"),
        }
        for a in &self.adversarial {
            let cov = self
                .adv_coverage
                .iter()
                .find(|(n, _, _)| *n == a.name)
                .map(|(_, p, h)| format!(", {h}/{p} positives carry the property"))
                .unwrap_or_default();
            let probs = a.problems();
            s.push_str(&format!(
                "adv {:12} {} samples ({} reachable / {} unreachable){}; {}\n",
                a.name,
                a.samples,
                a.reachable,
                a.unreachable,
                cov,
                if probs.is_empty() { "clean".to_string() } else { format!("PROBLEMS: {}", probs.join(", ")) }
            ));
        }
        if self.adversarial.is_empty() {
            s.push_str("adversarial slices: none found (run k2 gen)\n");
        }
        s.push_str(&format!(
            "provenance: command {:?}, env {}, commit {}, generation seed {:?}\n",
            self.command, self.environment, self.commit, self.generation_seed
        ));
        for n in &self.notes {
            s.push_str(&format!("note: {n}\n"));
        }
        s
    }
}
