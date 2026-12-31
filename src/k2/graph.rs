//! Directed-graph reachability: the BFS oracle and the procedural generator.
//!
//! A sample is a graph on `n <= 32` active nodes (bitmask adjacency, `adj[i]` bit `j` is
//! the edge i -> j), a source, a target, and a label. Positives plant a simple path of
//! exactly `p` edges and are kept only when BFS confirms the shortest path is `p`;
//! negatives are degree-preserving rewires of a positive until the target is unreachable.

use crate::unet::Rng;

/// 32 node slots in the tensor; `n` of them are active.
pub const MAX_NODES: usize = 32;

/// Version of the generator recipe (split specs, `extra_per_node`, path buckets). Bumped
/// when a change to the recipe would alter the frozen data. Recorded in the Cycle 009
/// experiment manifest.
pub const GENERATOR_VERSION: &str = "k2-graph-v1";

/// One reachability example.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    pub n: usize,
    /// `adj[i]` bit `j` set = edge i -> j (len `n`)
    pub adj: Vec<u32>,
    pub src: usize,
    pub dst: usize,
    pub label: bool,
    /// shortest directed path length when reachable
    pub dist: Option<usize>,
}

impl Sample {
    /// Number of directed edges.
    pub fn edges(&self) -> usize {
        self.adj.iter().map(|m| m.count_ones() as usize).sum()
    }

    /// Out-degree of every node.
    pub fn out_deg(&self) -> Vec<usize> {
        self.adj.iter().map(|m| m.count_ones() as usize).collect()
    }

    /// In-degree of every node.
    pub fn in_deg(&self) -> Vec<usize> {
        let mut d = vec![0usize; self.n];
        for m in &self.adj {
            let mut x = *m;
            while x != 0 {
                let j = x.trailing_zeros() as usize;
                x &= x - 1;
                d[j] += 1;
            }
        }
        d
    }
}

/// Shortest directed path length from `s` to `t` (BFS); `None` when unreachable.
pub fn bfs(adj: &[u32], s: usize, t: usize) -> Option<usize> {
    let n = adj.len();
    if s >= n || t >= n {
        return None;
    }
    let mut dist = vec![usize::MAX; n];
    let mut q = std::collections::VecDeque::new();
    dist[s] = 0;
    q.push_back(s);
    while let Some(u) = q.pop_front() {
        if u == t {
            return Some(dist[u]);
        }
        let mut m = adj[u];
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            if dist[v] == usize::MAX {
                dist[v] = dist[u] + 1;
                q.push_back(v);
            }
        }
    }
    None
}

fn shuffled(rng: &mut Rng, n: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
    v
}

/// Apply a random permutation to the node ids (rows, columns, source and target).
pub fn permute(rng: &mut Rng, s: &Sample) -> Sample {
    let perm = shuffled(rng, s.n); // old id -> new id
    let mut adj = vec![0u32; s.n];
    for (i, m) in s.adj.iter().enumerate() {
        let mut x = *m;
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            x &= x - 1;
            adj[perm[i]] |= 1 << perm[j];
        }
    }
    Sample {
        n: s.n,
        adj,
        src: perm[s.src],
        dst: perm[s.dst],
        label: s.label,
        dist: s.dist,
    }
}

/// Positive: a planted simple path of exactly `p` edges, verified by BFS.
///
/// `extra_per_node` controls the distractor density (extra random edges per node). A
/// planted path can be shortened by a distractor, so every attempt is checked and the
/// sample is rejected when the shortest path is not exactly `p`.
pub fn gen_positive(rng: &mut Rng, n: usize, p: usize, extra_per_node: f32) -> Option<Sample> {
    if p == 0 || p + 1 > n || n > MAX_NODES {
        return None;
    }
    for _attempt in 0..64 {
        let perm = shuffled(rng, n);
        let s = perm[0];
        let t = perm[1];
        let mut path = vec![s];
        for k in 0..p.saturating_sub(1) {
            path.push(perm[2 + k]);
        }
        path.push(t);
        let mut adj = vec![0u32; n];
        for w in path.windows(2) {
            adj[w[0]] |= 1 << w[1];
        }
        let extra = (n as f32 * extra_per_node).round() as usize;
        for _ in 0..extra {
            let a = rng.below(n);
            let b = rng.below(n);
            if a != b {
                adj[a] |= 1 << b;
            }
        }
        if bfs(&adj, s, t) == Some(p) {
            return Some(Sample {
                n,
                adj,
                src: s,
                dst: t,
                label: true,
                dist: Some(p),
            });
        }
    }
    None
}

/// Degree-preserving negative: rewire a positive until the target is unreachable, keeping
/// every node's in-degree and out-degree (two-edge swaps: (a,b),(c,d) -> (a,d),(c,b)).
pub fn gen_negative(rng: &mut Rng, pos: &Sample) -> Option<Sample> {
    let n = pos.n;
    for _attempt in 0..64 {
        let mut adj = pos.adj.clone();
        let swaps = (n / 2).max(2);
        for _ in 0..swaps {
            // pick two existing edges (a,b) and (c,d)
            let mut a = rng.below(n);
            let mut tries = 0;
            while adj[a] == 0 && tries < 16 {
                a = rng.below(n);
                tries += 1;
            }
            if adj[a] == 0 {
                continue;
            }
            let b = pick_bit(rng, adj[a]);
            let mut c = rng.below(n);
            let mut tries = 0;
            while adj[c] == 0 && tries < 16 {
                c = rng.below(n);
                tries += 1;
            }
            if adj[c] == 0 {
                continue;
            }
            let d = pick_bit(rng, adj[c]);
            if a == c && b == d {
                continue; // same edge
            }
            // new edges (a,d) and (c,b): no self-loops, no duplicates
            if a == d || c == b {
                continue;
            }
            if (adj[a] >> d) & 1 == 1 || (adj[c] >> b) & 1 == 1 {
                continue;
            }
            adj[a] &= !(1 << b);
            adj[c] &= !(1 << d);
            adj[a] |= 1 << d;
            adj[c] |= 1 << b;
        }
        if bfs(&adj, pos.src, pos.dst).is_none() {
            return Some(Sample {
                n,
                adj,
                src: pos.src,
                dst: pos.dst,
                label: false,
                dist: None,
            });
        }
    }
    None
}

fn pick_bit(rng: &mut Rng, mask: u32) -> usize {
    let bits: Vec<usize> = (0..32).filter(|&j| (mask >> j) & 1 == 1).collect();
    bits[rng.below(bits.len())]
}

/// A frozen evaluation slice: node-count range and positive path-length buckets.
#[derive(Clone, Copy, Debug)]
pub struct SplitSpec {
    pub n_min: usize,
    pub n_max: usize,
    pub paths: &'static [usize],
    pub extra_per_node: f32,
}

/// The primary graph-size generalization slices (procedure step 7A).
pub const TRAIN: SplitSpec = SplitSpec {
    n_min: 8,
    n_max: 16,
    paths: &[2, 4, 6, 8],
    extra_per_node: 0.8,
};
pub const VAL: SplitSpec = SplitSpec {
    n_min: 17,
    n_max: 23,
    paths: &[2, 4, 6, 8],
    extra_per_node: 0.8,
};
pub const TEST: SplitSpec = SplitSpec {
    n_min: 24,
    n_max: 32,
    paths: &[2, 4, 6, 8],
    extra_per_node: 0.8,
};
/// Path-length extrapolation (step 7B): n fixed at 16, longer paths.
pub const VAL_LEN: SplitSpec = SplitSpec {
    n_min: 16,
    n_max: 16,
    paths: &[10],
    extra_per_node: 0.8,
};
pub const TEST_LEN: SplitSpec = SplitSpec {
    n_min: 16,
    n_max: 16,
    paths: &[12, 14],
    extra_per_node: 0.8,
};
/// Combined stress (step 7C): both axes shift.
pub const STRESS: SplitSpec = SplitSpec {
    n_min: 24,
    n_max: 32,
    paths: &[12, 16, 20],
    extra_per_node: 0.8,
};

/// Counters for one [`gen_split_stats`] call. A candidate is "rejected" when the
/// requested bucket is infeasible, the positive cannot be drawn in 64 attempts, or the
/// degree-preserving negative cannot be built in 64 attempts. None of these is silently
/// turned into a negative: the whole candidate is dropped and the loop tries again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GenStats {
    /// (positive, negative) pairs actually emitted.
    pub pairs: usize,
    /// candidates dropped because the bucket (n, p) is infeasible (p + 1 > n).
    pub rejected_infeasible: usize,
    /// positive draws that failed (64 attempts, BFS shortest path not exactly p).
    pub rejected_positive: usize,
    /// negative rewires that failed (64 attempts, target still reachable).
    pub rejected_negative: usize,
}

impl GenStats {
    pub fn rejected_total(&self) -> usize {
        self.rejected_infeasible + self.rejected_positive + self.rejected_negative
    }
}

/// [`gen_split`] with the rejection counters kept apart.
pub fn gen_split_stats(rng: &mut Rng, spec: &SplitSpec, n_samples: usize) -> (Vec<Sample>, GenStats) {
    let mut out = Vec::with_capacity(n_samples);
    let mut st = GenStats::default();
    let pairs = n_samples / 2;
    while out.len() / 2 < pairs {
        let n = spec.n_min + rng.below(spec.n_max - spec.n_min + 1);
        let p = spec.paths[rng.below(spec.paths.len())];
        if p + 1 > n {
            st.rejected_infeasible += 1;
            continue;
        }
        let Some(pos) = gen_positive(rng, n, p, spec.extra_per_node) else {
            st.rejected_positive += 1;
            continue;
        };
        let pos = permute(rng, &pos);
        let Some(neg) = gen_negative(rng, &pos) else {
            st.rejected_negative += 1;
            continue;
        };
        out.push(pos);
        out.push(neg);
        st.pairs += 1;
    }
    (out, st)
}

/// Generate `n_samples` balanced examples (half positive, each with its degree-matched
/// negative). Returns the samples and the number of rejected candidates (infeasible
/// bucket, failed positive, failed negative — see [`GenStats`] for the split).
pub fn gen_split(rng: &mut Rng, spec: &SplitSpec, n_samples: usize) -> (Vec<Sample>, usize) {
    let (out, st) = gen_split_stats(rng, spec, n_samples);
    (out, st.rejected_total())
}

// ---------------------------------------------------------------------------------------
// Adversarial holdout slices (Cycle 010)
// ---------------------------------------------------------------------------------------

/// The four adversarial holdout slices. Evaluation-only: they are never merged into the
/// primary graph-size test accuracy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdvKind {
    /// positive graphs whose planted path region contains a directed cycle (a back edge
    /// along the path plus a 2-cycle among two off-path nodes)
    Cycles,
    /// positive graphs with a distractor branch: reachable from a path node, dead ends,
    /// cannot reach the target
    Branch,
    /// positive graphs whose source out-degree and target in-degree are both at least
    /// [`HIGH_DEG_MIN`]
    HighDegree,
    /// the standard degree-preserving reachable/unreachable pair at the test graph size
    DegreeMatched,
}

/// Minimum source out-degree and target in-degree of the `HighDegree` slice.
pub const HIGH_DEG_MIN: usize = 4;

/// File-name stems of the four adversarial slices, in generation order.
pub const ADV_NAMES: [&str; 4] = ["adv_cycles", "adv_branch", "adv_highdeg", "adv_degmatch"];

/// The [`AdvKind`] of a slice name.
pub fn adv_kind(name: &str) -> Option<AdvKind> {
    match name {
        "adv_cycles" => Some(AdvKind::Cycles),
        "adv_branch" => Some(AdvKind::Branch),
        "adv_highdeg" => Some(AdvKind::HighDegree),
        "adv_degmatch" => Some(AdvKind::DegreeMatched),
        _ => None,
    }
}

/// The slice name of an [`AdvKind`].
pub fn adv_name(kind: AdvKind) -> &'static str {
    match kind {
        AdvKind::Cycles => "adv_cycles",
        AdvKind::Branch => "adv_branch",
        AdvKind::HighDegree => "adv_highdeg",
        AdvKind::DegreeMatched => "adv_degmatch",
    }
}

/// True when the directed graph contains a directed cycle (Kahn's algorithm).
pub fn has_cycle(adj: &[u32]) -> bool {
    let n = adj.len();
    let mut indeg = vec![0usize; n];
    for m in adj {
        let mut x = *m;
        while x != 0 {
            let j = x.trailing_zeros() as usize;
            x &= x - 1;
            if j < n {
                indeg[j] += 1;
            }
        }
    }
    let mut q: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut seen = 0usize;
    while let Some(u) = q.pop() {
        seen += 1;
        let mut m = adj[u];
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            if v < n {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    q.push(v);
                }
            }
        }
    }
    seen < n
}

/// A planted path `s -> ... -> t` of `p` edges on `n` nodes: returns the path nodes, the
/// source, the target and the adjacency (only the path edges).
fn planted_path(rng: &mut Rng, n: usize, p: usize) -> Option<(Vec<usize>, usize, usize, Vec<u32>)> {
    if p == 0 || p + 1 > n || n > MAX_NODES {
        return None;
    }
    let perm = shuffled(rng, n);
    let s = perm[0];
    let t = perm[1];
    let mut path = vec![s];
    for k in 0..p.saturating_sub(1) {
        path.push(perm[2 + k]);
    }
    path.push(t);
    let mut adj = vec![0u32; n];
    for w in path.windows(2) {
        adj[w[0]] |= 1 << w[1];
    }
    Some((path, s, t, adj))
}

/// One adversarial positive, or `None` when the construction does not fit `n`/`p`.
pub fn gen_adv_positive(rng: &mut Rng, kind: AdvKind, n: usize, p: usize) -> Option<Sample> {
    let (path, s, t, mut adj) = planted_path(rng, n, p)?;
    let on_path: Vec<bool> = {
        let mut v = vec![false; n];
        for x in &path {
            v[*x] = true;
        }
        v
    };
    let off: Vec<usize> = (0..n).filter(|i| !on_path[*i]).collect();
    match kind {
        AdvKind::Cycles => {
            // a back edge along the path: path[j] -> path[j-1] makes a 2-cycle
            let j = 1 + rng.below(path.len().saturating_sub(1).max(1));
            if j < path.len() {
                adj[path[j]] |= 1 << path[j - 1];
            }
            // and a 2-cycle among two off-path nodes
            if off.len() >= 2 {
                let a = off[rng.below(off.len())];
                let mut b = off[rng.below(off.len())];
                if b == a {
                    b = off[(off.iter().position(|&x| x == a).unwrap_or(0) + 1) % off.len()];
                }
                if a != b {
                    adj[a] |= 1 << b;
                    adj[b] |= 1 << a;
                }
            }
        }
        AdvKind::Branch => {
            // a dead-end branch off one path node (not the target)
            let blen = 2 + rng.below(3);
            if off.len() < blen || path.len() < 2 {
                return None;
            }
            let u = path[rng.below(path.len() - 1)];
            let mut pick: Vec<usize> = Vec::new();
            while pick.len() < blen {
                let c = off[rng.below(off.len())];
                if !pick.contains(&c) {
                    pick.push(c);
                }
            }
            adj[u] |= 1 << pick[0];
            for w in pick.windows(2) {
                adj[w[0]] |= 1 << w[1];
            }
            // extra forward edges inside the branch keep it a DAG
            if pick.len() >= 3 {
                adj[pick[0]] |= 1 << pick[2];
            }
        }
        AdvKind::HighDegree => {
            // built by `highdeg_pair` (an explicit degree-matched pair): a random
            // degree-preserving rewire cannot disconnect this degree sequence
            return None;
        }
        AdvKind::DegreeMatched => {
            // the standard positive: distractor edges, then the BFS check below
            let extra = (n as f32 * 0.8).round() as usize;
            for _ in 0..extra {
                let a = rng.below(n);
                let b = rng.below(n);
                if a != b {
                    adj[a] |= 1 << b;
                }
            }
        }
    }
    // the label is the BFS answer, and the planted bucket must survive
    if bfs(&adj, s, t) != Some(p) {
        return None;
    }
    // the adversarial property
    match kind {
        AdvKind::Cycles => {
            if !has_cycle(&adj) {
                return None;
            }
        }
        AdvKind::Branch => {
            // the branch nodes must not reach the target
            for v in 0..n {
                if !on_path[v] && (adj[v] != 0 || (adj.iter().any(|m| (m >> v) & 1 == 1))) {
                    if bfs(&adj, v, t).is_some() {
                        return None;
                    }
                }
            }
        }
        AdvKind::HighDegree => {
            let od = adj[s].count_ones() as usize;
            let id = (0..n).filter(|&u| (adj[u] >> t) & 1 == 1).count();
            if od < HIGH_DEG_MIN || id < HIGH_DEG_MIN {
                return None;
            }
        }
        AdvKind::DegreeMatched => {}
    }
    Some(Sample {
        n,
        adj,
        src: s,
        dst: t,
        label: true,
        dist: Some(p),
    })
}

/// The HighDegree slice is built as an explicit degree-matched pair. A random
/// degree-preserving rewire cannot disconnect a source of out-degree 4 from a target of
/// in-degree 4 with this construction: with three dead-end slots the fourth edge out of
/// the source must enter the path, so every realization keeps the target reachable.
///
/// Node roles (a random permutation of the ids): `s`, `t`, the path interior
/// `v[0..p-1]`, four dead ends `d[0..4]` (in-degree 1, out-degree 0), the feeder `g` and
/// three entry nodes `e[0..3]` (in-degree 0, out-degree 1).
/// Positive: the path `s -> v.. -> t`, `s -> d[0..3]`, `e[..] -> t`, `v[0] -> g -> d[3]`.
/// Negative: the same in/out degrees with `s -> d[0..4]`, `v[0] -> g, t`, `g -> t`,
/// `e[0] -> t`, `e[1] -> t`, `e[2] -> v[0]`, and the remaining `v` nodes in a cycle.
/// `p` is 2, 4, 6 or 8, so the leftover `v` nodes are 0, 2, 4 or 6 (never 1, which would
/// need a self-loop).
pub fn highdeg_pair(rng: &mut Rng, n: usize, p: usize) -> Option<(Sample, Sample)> {
    if p < 2 || p % 2 != 0 || n < p + 9 || n > MAX_NODES {
        return None;
    }
    let perm = shuffled(rng, n);
    let s = perm[0];
    let t = perm[1];
    let mut idx = 2usize;
    let mut v = Vec::with_capacity(p - 1);
    for _ in 0..p - 1 {
        v.push(perm[idx]);
        idx += 1;
    }
    let mut d = Vec::with_capacity(4);
    for _ in 0..4 {
        d.push(perm[idx]);
        idx += 1;
    }
    let g = perm[idx];
    idx += 1;
    let mut e = Vec::with_capacity(3);
    for _ in 0..3 {
        e.push(perm[idx]);
        idx += 1;
    }
    // positive
    let mut ap = vec![0u32; n];
    let mut path = Vec::with_capacity(p + 1);
    path.push(s);
    path.extend_from_slice(&v);
    path.push(t);
    for w in path.windows(2) {
        ap[w[0]] |= 1 << w[1];
    }
    for x in &d[0..3] {
        ap[s] |= 1 << x;
    }
    for x in &e {
        ap[*x] |= 1 << t;
    }
    ap[v[0]] |= 1 << g;
    ap[g] |= 1 << d[3];
    // negative
    let mut an = vec![0u32; n];
    for x in &d {
        an[s] |= 1 << x;
    }
    an[v[0]] |= 1 << g;
    an[v[0]] |= 1 << t;
    an[g] |= 1 << t;
    an[e[0]] |= 1 << t;
    an[e[1]] |= 1 << t;
    an[e[2]] |= 1 << v[0];
    let rest = &v[1..];
    if rest.len() == 1 {
        return None; // would need a self-loop
    }
    if rest.len() >= 2 {
        for i in 0..rest.len() {
            an[rest[i]] |= 1 << rest[(i + 1) % rest.len()];
        }
    }
    if bfs(&ap, s, t) != Some(p) || bfs(&an, s, t).is_some() {
        return None;
    }
    let pos = Sample {
        n,
        adj: ap,
        src: s,
        dst: t,
        label: true,
        dist: Some(p),
    };
    let neg = Sample {
        n,
        adj: an,
        src: s,
        dst: t,
        label: false,
        dist: None,
    };
    if pos.out_deg() != neg.out_deg() || pos.in_deg() != neg.in_deg() {
        return None;
    }
    let od = pos.out_deg();
    let id = pos.in_deg();
    if od[s] < HIGH_DEG_MIN || id[t] < HIGH_DEG_MIN {
        return None;
    }
    Some((pos, neg))
}

/// Generate `n_samples` adversarial pairs (positive, degree-preserving negative) at the
/// test graph size `n` in 24..=32 and path lengths 2, 4, 6, 8.
pub fn gen_adv_split(rng: &mut Rng, kind: AdvKind, n_samples: usize) -> (Vec<Sample>, GenStats) {
    let mut out: Vec<Sample> = Vec::with_capacity(n_samples);
    let mut st = GenStats::default();
    let pairs = n_samples / 2;
    let paths = [2usize, 4, 6, 8];
    while out.len() / 2 < pairs {
        let n = 24 + rng.below(9);
        let p = paths[rng.below(paths.len())];
        if kind == AdvKind::HighDegree {
            // an explicit degree-matched pair: the random rewire cannot disconnect it
            match highdeg_pair(rng, n, p) {
                Some((pos, neg)) => {
                    out.push(pos);
                    out.push(neg);
                    st.pairs += 1;
                }
                None => st.rejected_positive += 1,
            }
            continue;
        }
        let Some(pos) = gen_adv_positive(rng, kind, n, p) else {
            st.rejected_positive += 1;
            continue;
        };
        let pos = permute(rng, &pos);
        let Some(neg) = gen_negative(rng, &pos) else {
            st.rejected_negative += 1;
            continue;
        };
        out.push(pos);
        out.push(neg);
        st.pairs += 1;
    }
    (out, st)
}
