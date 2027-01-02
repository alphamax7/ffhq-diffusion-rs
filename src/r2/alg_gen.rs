//! R2-08 — the instance generator and the splits.
//!
//! Every instance is produced deterministically from a seeded `SplitMix64` stream, is
//! checked by the exact reference, and carries a content fingerprint.
//!
//! ## Splits and the axis each one holds out
//!
//! | split | held-out axis |
//! | --- | --- |
//! | `train`, `val`, `test` | none — graph `n` in {4,5,6} and acyclic; at most one waypoint; sequence rules all of `lhs` length 2, start length 3–4, no `via`, no `cc` bigram; colouring graphs are trees on 4–5 variables |
//! | `size_holdout` | **input size**: graph `n` in {9,10,11}; sequence start length 7–8; colouring `n` in {8,9}. Nothing else changes. |
//! | `topology_holdout` | **structure**: graph instances contain a directed cycle (training graphs are acyclic); sequence rule sets contain a `lhs`-length-1 rule (training rules all rewrite pairs); colouring graphs contain cycles (training graphs are trees) |
//! | `pattern_holdout` | **sequence pattern**: the initial string contains the bigram `cc`, which never occurs in a training instance (neither in its initial string nor anywhere along its reference trace) |
//! | `composition_holdout` | **composition of sub-goals**: two waypoints (training has at most one); sequence instances must pass through an intermediate `via` string (training has none) |
//!
//! `pattern_holdout` covers the sequence task only and `composition_holdout` covers the
//! graph and sequence tasks: the colouring task has no sequence pattern and no sub-goal
//! composition in this benchmark. Those empty cells are reported as empty, not filled in.

use std::collections::HashSet;

use crate::data::sampler::SplitMix64;

use super::alg::{
    apply, fnv1a, initial_state, is_goal, serialise_instance, Action, CspInst, GraphInst, Instance,
    Oracle, Payload, SeqInst, Task, MAX_SEQ_LEN,
};

/// The splits, in report order.
pub const SPLITS: [&str; 7] = [
    "train",
    "val",
    "test",
    "size_holdout",
    "topology_holdout",
    "pattern_holdout",
    "composition_holdout",
];

/// The held-out sequence bigram (symbol 2 followed by symbol 2, i.e. `cc`).
pub const HELD_OUT_BIGRAM: (u8, u8) = (2, 2);

/// How many instances of each task each split asks for.
pub const PLAN: [(&str, Task, usize); 24] = [
    ("train", Task::Reach, 150),
    ("train", Task::Shortest, 150),
    ("train", Task::Seq, 150),
    ("train", Task::Csp, 150),
    ("val", Task::Reach, 50),
    ("val", Task::Shortest, 50),
    ("val", Task::Seq, 50),
    ("val", Task::Csp, 50),
    ("test", Task::Reach, 50),
    ("test", Task::Shortest, 50),
    ("test", Task::Seq, 50),
    ("test", Task::Csp, 50),
    ("size_holdout", Task::Reach, 80),
    ("size_holdout", Task::Shortest, 80),
    ("size_holdout", Task::Seq, 80),
    ("size_holdout", Task::Csp, 80),
    ("topology_holdout", Task::Reach, 80),
    ("topology_holdout", Task::Shortest, 80),
    ("topology_holdout", Task::Seq, 80),
    ("topology_holdout", Task::Csp, 80),
    ("pattern_holdout", Task::Seq, 120),
    ("composition_holdout", Task::Reach, 80),
    ("composition_holdout", Task::Shortest, 80),
    ("composition_holdout", Task::Seq, 80),
];

// ---------------------------------------------------------------------------------
// graph instances
// ---------------------------------------------------------------------------------

struct GraphCfg {
    n_choices: &'static [usize],
    cyclic: bool,
    wp_choices: &'static [usize],
}

const N_SMALL: [usize; 3] = [4, 5, 6];
const N_LARGE: [usize; 3] = [9, 10, 11];
const WP_SMALL: [usize; 2] = [0, 1];
const WP_TWO: [usize; 1] = [2];

fn graph_cfg(split: &str) -> GraphCfg {
    match split {
        "size_holdout" => GraphCfg {
            n_choices: &N_LARGE,
            cyclic: false,
            wp_choices: &WP_SMALL,
        },
        "topology_holdout" => GraphCfg {
            n_choices: &N_SMALL,
            cyclic: true,
            wp_choices: &WP_SMALL,
        },
        "composition_holdout" => GraphCfg {
            n_choices: &N_SMALL,
            cyclic: false,
            wp_choices: &WP_TWO,
        },
        _ => GraphCfg {
            n_choices: &N_SMALL,
            cyclic: false,
            wp_choices: &WP_SMALL,
        },
    }
}

fn has_cycle(g: &GraphInst) -> bool {
    // 0 = unvisited, 1 = on the stack, 2 = done
    let mut colour = vec![0u8; g.n];
    fn dfs(v: usize, g: &GraphInst, colour: &mut Vec<u8>) -> bool {
        colour[v] = 1;
        for &u in &g.adj[v] {
            if colour[u] == 1 {
                return true;
            }
            if colour[u] == 0 && dfs(u, g, colour) {
                return true;
            }
        }
        colour[v] = 2;
        false
    }
    (0..g.n).any(|v| colour[v] == 0 && dfs(v, g, &mut colour))
}

fn shuffle(rng: &mut SplitMix64, v: &mut [usize]) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

fn gen_graph(rng: &mut SplitMix64, task: Task, split: &str) -> Option<Instance> {
    let cfg = graph_cfg(split);
    let n = cfg.n_choices[rng.below(cfg.n_choices.len())];
    let mut perm: Vec<usize> = (0..n).collect();
    shuffle(rng, &mut perm);

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let (start, target) = if cfg.cyclic {
        for u in 0..n {
            for v in 0..n {
                if u != v && rng.below(100) < 28 {
                    adj[u].push(v);
                }
            }
        }
        let s = rng.below(n);
        let mut t = rng.below(n);
        if t == s {
            t = (t + 1) % n;
        }
        (s, t)
    } else {
        for i in 0..n {
            for j in i + 1..n {
                if rng.below(100) < 45 {
                    adj[perm[i]].push(perm[j]);
                }
            }
        }
        (perm[0], perm[n - 1])
    };
    for row in adj.iter_mut() {
        row.sort_unstable();
        row.dedup();
    }
    let g = GraphInst {
        n,
        adj,
        start,
        target,
        waypoints: Vec::new(),
    };
    if cfg.cyclic && !has_cycle(&g) {
        return None;
    }
    if (0..n).all(|u| g.adj[u].is_empty()) {
        return None;
    }

    // waypoints
    let wl = cfg.wp_choices[rng.below(cfg.wp_choices.len())];
    let mut pool: Vec<usize> = (0..n).collect();
    shuffle(rng, &mut pool);
    let waypoints: Vec<usize> = pool.into_iter().take(wl).collect();

    let inst = Instance {
        task,
        split: split.to_string(),
        key: String::new(),
        payload: Payload::Graph(GraphInst {
            waypoints,
            ..g.clone()
        }),
        budget: 4 * n + 8,
    };
    let orc = Oracle::build(&inst);
    let d = orc.dist(&initial_state(&inst));
    if d == super::alg::INF || d < 2 || d as usize > inst.budget {
        return None;
    }
    Some(finish(inst))
}

// ---------------------------------------------------------------------------------
// sequence instances
// ---------------------------------------------------------------------------------

struct SeqCfg {
    len_choices: &'static [usize],
    single_lhs: bool,
    via: bool,
    pattern: u8, // 0 = forbid the bigram, 1 = require it
}

const LEN_SMALL: [usize; 2] = [3, 4];
const LEN_LARGE: [usize; 2] = [7, 8];

fn seq_cfg(split: &str) -> SeqCfg {
    match split {
        "size_holdout" => SeqCfg {
            len_choices: &LEN_LARGE,
            single_lhs: false,
            via: false,
            pattern: 0,
        },
        "topology_holdout" => SeqCfg {
            len_choices: &LEN_SMALL,
            single_lhs: true,
            via: false,
            pattern: 0,
        },
        "pattern_holdout" => SeqCfg {
            len_choices: &LEN_SMALL,
            single_lhs: false,
            via: false,
            pattern: 1,
        },
        "composition_holdout" => SeqCfg {
            len_choices: &LEN_SMALL,
            single_lhs: false,
            via: true,
            pattern: 0,
        },
        _ => SeqCfg {
            len_choices: &LEN_SMALL,
            single_lhs: false,
            via: false,
            pattern: 0,
        },
    }
}

fn has_bigram(s: &[u8], b: (u8, u8)) -> bool {
    s.windows(2).any(|w| w[0] == b.0 && w[1] == b.1)
}

fn rand_str(rng: &mut SplitMix64, len: usize) -> Vec<u8> {
    (0..len).map(|_| rng.below(3) as u8).collect()
}

fn gen_seq(rng: &mut SplitMix64, split: &str) -> Option<Instance> {
    let cfg = seq_cfg(split);
    let nrules = 3usize;
    let mut rules: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    for r in 0..nrules {
        let llen = if cfg.single_lhs && r == 0 { 1 } else { 2 };
        let lhs = rand_str(rng, llen);
        let rlen = 1 + rng.below(2);
        let mut rhs = rand_str(rng, rlen);
        if rhs == lhs || rules.iter().any(|(l, _)| *l == lhs) {
            rhs = if rhs == lhs {
                vec![(lhs[0] + 1) % 3]
            } else {
                rhs
            };
            if rules.iter().any(|(l, _)| *l == lhs) {
                return None;
            }
        }
        rules.push((lhs, rhs));
    }

    let slen = cfg.len_choices[rng.below(cfg.len_choices.len())];
    let mut start = rand_str(rng, slen);
    if cfg.pattern == 1 && !has_bigram(&start, HELD_OUT_BIGRAM) {
        // force the bigram into the initial string
        let pos = rng.below(slen - 1);
        start[pos] = HELD_OUT_BIGRAM.0;
        start[pos + 1] = HELD_OUT_BIGRAM.1;
    }
    if cfg.pattern == 0 && has_bigram(&start, HELD_OUT_BIGRAM) {
        return None;
    }

    // a random walk gives a reachable target (and an intermediate `via` when asked for)
    let tmp = SeqInst {
        rules: rules.clone(),
        start: start.clone(),
        target: start.clone(),
        via: None,
    };
    let mut cur = start.clone();
    let d_total = 2 + rng.below(4);
    let d_split = if cfg.via { 1 + rng.below(d_total - 1) } else { 0 };
    let mut via: Option<Vec<u8>> = None;
    for step in 0..d_total {
        let cands = super::alg::seq_rewrites_pub(&tmp, &cur);
        if cands.is_empty() {
            return None;
        }
        let pick = rng.below(cands.len());
        cur = cands[pick].2.clone();
        if cfg.via && step + 1 == d_split {
            if cur == start {
                return None;
            }
            via = Some(cur.clone());
        }
    }
    let target = cur;
    if target == start {
        return None;
    }
    if let Some(v) = &via {
        if *v == target {
            return None;
        }
    }

    let inst = Instance {
        task: Task::Seq,
        split: split.to_string(),
        key: String::new(),
        payload: Payload::Seq(SeqInst {
            rules,
            start,
            target,
            via,
        }),
        budget: 3 * (slen + 6),
    };
    let orc = Oracle::build(&inst);
    if orc.seq_overflow() {
        return None;
    }
    let d = orc.dist(&initial_state(&inst));
    if d == super::alg::INF || d < 2 || d > 6 || d as usize > inst.budget {
        return None;
    }
    // the held-out bigram must not appear anywhere on the reference trace of a training
    // instance (this is what makes `pattern_holdout` a real holdout)
    if cfg.pattern == 0 {
        let tr = orc.trace()?;
        let mut st = initial_state(&inst);
        if let Payload::Seq(q) = &inst.payload {
            if has_bigram(&q.start, HELD_OUT_BIGRAM) {
                return None;
            }
        }
        for a in tr {
            if a == Action::Stop {
                break;
            }
            st = apply(&inst, &st, a).ok()?;
            if let super::alg::State::Seq(s) = &st {
                if has_bigram(&s.s, HELD_OUT_BIGRAM) {
                    return None;
                }
            }
        }
    }
    Some(finish(inst))
}

// ---------------------------------------------------------------------------------
// colouring instances
// ---------------------------------------------------------------------------------

struct CspCfg {
    n_choices: &'static [usize],
    cyclic: bool,
}

const CSP_SMALL: [usize; 3] = [5, 6, 7];
const CSP_LARGE: [usize; 3] = [9, 10, 11];

fn csp_cfg(split: &str) -> CspCfg {
    match split {
        "size_holdout" => CspCfg {
            n_choices: &CSP_LARGE,
            cyclic: false,
        },
        "topology_holdout" => CspCfg {
            n_choices: &CSP_SMALL,
            cyclic: true,
        },
        _ => CspCfg {
            n_choices: &CSP_SMALL,
            cyclic: false,
        },
    }
}

fn gen_csp(rng: &mut SplitMix64, split: &str) -> Option<Instance> {
    let cfg = csp_cfg(split);
    let n = cfg.n_choices[rng.below(cfg.n_choices.len())];
    // 2 or 3 colours: with 2 colours a tree is still solvable but the naive greedy is not
    let k = if rng.below(2) == 0 { 2 } else { 3 };
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for i in 1..n {
        let p = rng.below(i);
        edges.push((p.min(i), p.max(i)));
    }
    if cfg.cyclic {
        let mut extra = 0;
        let mut guard = 0;
        while extra < 2 && guard < 100 {
            guard += 1;
            let a = rng.below(n);
            let b = rng.below(n);
            if a == b {
                continue;
            }
            let e = (a.min(b), a.max(b));
            if edges.contains(&e) {
                continue;
            }
            edges.push(e);
            extra += 1;
        }
        if extra < 2 {
            return None;
        }
    }
    edges.sort_unstable();
    edges.dedup();
    // random relabelling of the variables: the index order carries no information
    let mut perm: Vec<usize> = (0..n).collect();
    shuffle(rng, &mut perm);
    let mut edges: Vec<(usize, usize)> = edges
        .iter()
        .map(|&(u, v)| {
            let (a, b) = (perm[u], perm[v]);
            (a.min(b), a.max(b))
        })
        .collect();
    edges.sort_unstable();
    edges.dedup();
    let c = CspInst { n, k, edges };
    // the constraint graph must be connected: at least n - 1 edges
    if c.edges.len() + 1 < n {
        return None;
    }
    let inst = Instance {
        task: Task::Csp,
        split: split.to_string(),
        key: String::new(),
        payload: Payload::Csp(c),
        budget: n + 1,
    };
    let orc = Oracle::build(&inst);
    if !orc.solvable(&initial_state(&inst)) {
        return None;
    }
    Some(finish(inst))
}

// ---------------------------------------------------------------------------------
// the manifest
// ---------------------------------------------------------------------------------

fn finish(mut inst: Instance) -> Instance {
    let text = serialise_instance(&inst);
    inst.key = format!("{:016x}", fnv1a(&text));
    inst
}

fn split_seed(split: &str, task: Task) -> u64 {
    let mut h = fnv1a(split) ^ (fnv1a(task.name()) << 1);
    h ^= 0x9e37_79b9_7f4a_7c15;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^ (h >> 31)
}

/// Generate the whole manifest deterministically.
///
/// A split/task cell that cannot be filled within its attempt budget simply yields
/// fewer instances; the shortfall is visible in `split_counts` (this is deliberate — the
/// R2-02 generator aborted on an over-full plan, and an honest shortfall is better).
pub fn generate_manifest() -> Vec<Instance> {
    let mut out: Vec<Instance> = Vec::new();
    // one global set of fingerprints: an instance may appear in **one** split only, so
    // no test or holdout instance can also be a training instance
    let mut global: HashSet<String> = HashSet::new();
    for &(split, task, want) in PLAN.iter() {
        let mut rng = SplitMix64::new(split_seed(split, task));
        let mut got = 0usize;
        let mut attempts = 0usize;
        let cap = 400 * want;
        while got < want && attempts < cap {
            attempts += 1;
            let cand = match task {
                Task::Reach | Task::Shortest => gen_graph(&mut rng, task, split),
                Task::Seq => gen_seq(&mut rng, split),
                Task::Csp => gen_csp(&mut rng, split),
            };
            let inst = match cand {
                Some(i) => i,
                None => continue,
            };
            if !global.insert(inst.key.clone()) {
                continue;
            }
            out.push(inst);
            got += 1;
        }
    }
    out
}

/// `(split, count)` over a manifest, in split order.
pub fn split_counts(m: &[Instance]) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// `(split, task, count)` cells that are non-empty.
pub fn cell_counts(m: &[Instance]) -> Vec<(String, String, usize)> {
    let mut out = Vec::new();
    for s in SPLITS.iter() {
        for t in Task::ALL.iter() {
            let n = m
                .iter()
                .filter(|i| i.split == *s && i.task == *t)
                .count();
            out.push((s.to_string(), t.name().to_string(), n));
        }
    }
    out
}

/// A digest of the keys of one split.
pub fn split_digest(m: &[Instance], split: &str) -> String {
    let mut keys: Vec<&str> = m
        .iter()
        .filter(|i| i.split == split)
        .map(|i| i.key.as_str())
        .collect();
    keys.sort_unstable();
    format!("{:016x}", fnv1a(&keys.join(",")))
}

/// Mean input size of one split.
pub fn mean_size(m: &[Instance], split: &str) -> f64 {
    let v: Vec<usize> = m
        .iter()
        .filter(|i| i.split == split)
        .map(super::alg::size_of)
        .collect();
    if v.is_empty() {
        return 0.0;
    }
    v.iter().sum::<usize>() as f64 / v.len() as f64
}

/// The maximum string length is a generator-level constant; re-exported so the tests can
/// assert the checker's limit agrees.
pub const SEQ_LIMIT: usize = MAX_SEQ_LEN;

/// Whether a state is a goal (re-exported for the generator's own checks).
pub fn goal(inst: &Instance, st: &super::alg::State) -> bool {
    is_goal(inst, st)
}
