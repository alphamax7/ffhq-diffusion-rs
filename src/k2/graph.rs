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
