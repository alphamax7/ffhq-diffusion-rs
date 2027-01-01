//! R2-07 — the causal / counterfactual generator: models, queries, splits.
//!
//! ## What is generated
//!
//! A **model** is a DAG on `n` Boolean variables with at most two parents per variable,
//! one independent noise bit per variable, and a random truth table for every structural
//! equation. Models are kept only when they are non-degenerate (every variable has
//! `0 < P(X = 1) < 1`) and contain at least one edge.
//!
//! A **query** is one of the four semantics of `cf.rs`. The generator computes the answer
//! with the reference evaluator and keeps only instances whose answer class `16 * p` is
//! exact (always true for the observational and interventional queries, because `n <= 5`
//! makes `denom` divide `2^n`).
//!
//! ## Splits (the held-out axes)
//!
//! | split | held-out axis |
//! | --- | --- |
//! | `train`, `val`, `test` | none — `n` in {3,4}, depth <= 3, in-degree <= 2, the intervened variable has at most one child, non-monotone equations, non-held-out skeletons |
//! | `graph_holdout` | graph structure: **DAG isomorphism classes held out of training** (a fixed quarter of the classes, chosen by a hash of the canonical skeleton signature) |
//! | `eqn_holdout` | equation composition: **every equation is monotone** in (parents, noise) — no training model has a monotone equation |
//! | `size_holdout` | variable count: **n = 5**, never in training |
//! | `interv_holdout` | intervention combination: the intervened variable is a **common cause** (>= 2 children), never in training |
//! | `matched_confounding` | pairs of instances that differ only in the semantics (conditioning vs `do`) and have **different answers** |
//!
//! Variable names and the serialisation order of the nodes are randomised per instance,
//! so neither carries information.

use std::collections::HashSet;

use crate::data::sampler::SplitMix64;

use super::cf::{
    canonical_key, consistent_noise, evaluate, evaluate_all, Answer, Kind, Node, Query, Scm,
    KINDS, MAX_VARS,
};

/// The splits, in report order.
pub const SPLITS: [&str; 7] = [
    "train",
    "val",
    "test",
    "graph_holdout",
    "eqn_holdout",
    "size_holdout",
    "interv_holdout",
];

/// The name of the matched-pair split (generated separately: it holds pairs).
pub const MATCHED: &str = "matched_confounding";

/// The pool of display names; a random subset is used per instance.
pub const NAME_POOL: [&str; 8] = ["alpha", "beta", "gamma", "delta", "eps", "zeta", "eta", "theta"];

/// Which intervention combinations a split allows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoRule {
    /// The intervened variable has at most one child (training distribution).
    AtMostOneChild,
    /// The intervened variable has at least two children (a common cause).
    AtLeastTwoChildren,
    /// No restriction.
    Any,
}

/// Which side of the held-out skeleton axis a split uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkeletonRule {
    /// Skeletons whose canonical signature is **not** in the held-out class.
    InClass,
    /// Skeletons in the held-out isomorphism class (never in training).
    HeldOut,
    /// No restriction on the skeleton.
    Any,
}

/// Whether the truth tables must be monotone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonotoneRule {
    /// Every equation must be monotone non-decreasing in (parents, noise).
    Require,
    /// No equation may be monotone non-decreasing.
    Forbid,
    /// No restriction.
    Any,
}

/// The structural constraints of a split.
#[derive(Clone, Copy, Debug)]
pub struct GraphCfg {
    /// Allowed variable counts.
    pub n_choices: &'static [usize],
    /// Largest allowed depth.
    pub max_depth: usize,
    /// Smallest allowed depth.
    pub min_depth: usize,
    /// Largest allowed in-degree.
    pub max_indegree: usize,
    /// Smallest number of nodes with two parents.
    pub min_colliders: usize,
    /// Which interventions are allowed.
    pub do_rule: DoRule,
    /// Which skeleton isomorphism classes are allowed.
    pub skeleton: SkeletonRule,
    /// Whether the equations must be monotone.
    pub monotone: MonotoneRule,
}

const TRAIN_N: [usize; 2] = [3, 4];
const SIZE_N: [usize; 1] = [5];

/// The configuration of the training distribution: `n` in {3,4}, depth <= 3, in-degree
/// <= 2 (so colliders, interactions and mediated chains all occur), the intervened
/// variable has at most one child, non-monotone equations, non-held-out skeletons.
pub const CFG_TRAIN: GraphCfg = GraphCfg {
    n_choices: &TRAIN_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::AtMostOneChild,
    skeleton: SkeletonRule::InClass,
    monotone: MonotoneRule::Forbid,
};
/// Held-out graph structures: skeletons in the held-out isomorphism class.
pub const CFG_GRAPH_HOLDOUT: GraphCfg = GraphCfg {
    n_choices: &TRAIN_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::AtMostOneChild,
    skeleton: SkeletonRule::HeldOut,
    monotone: MonotoneRule::Forbid,
};
/// Held-out equation composition: every equation is monotone in (parents, noise).
pub const CFG_EQN_HOLDOUT: GraphCfg = GraphCfg {
    n_choices: &TRAIN_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::AtMostOneChild,
    skeleton: SkeletonRule::InClass,
    monotone: MonotoneRule::Require,
};
/// Held-out variable count: n = 5.
pub const CFG_SIZE_HOLDOUT: GraphCfg = GraphCfg {
    n_choices: &SIZE_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::AtMostOneChild,
    skeleton: SkeletonRule::InClass,
    monotone: MonotoneRule::Forbid,
};
/// Held-out intervention combination: the intervened variable is a common cause.
pub const CFG_INTERV_HOLDOUT: GraphCfg = GraphCfg {
    n_choices: &TRAIN_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::AtLeastTwoChildren,
    skeleton: SkeletonRule::InClass,
    monotone: MonotoneRule::Forbid,
};
/// The matched split: the training distribution, but the intervention is unrestricted.
pub const CFG_MATCHED: GraphCfg = GraphCfg {
    n_choices: &TRAIN_N,
    max_depth: 3,
    min_depth: 0,
    max_indegree: 2,
    min_colliders: 0,
    do_rule: DoRule::Any,
    skeleton: SkeletonRule::InClass,
    monotone: MonotoneRule::Forbid,
};

/// True when the truth table is monotone non-decreasing in every input bit.
pub fn is_monotone(table: &[u8]) -> bool {
    let m = table.len();
    for i in 0..m {
        for b in 0..32 {
            let bit = 1usize << b;
            if bit >= m {
                break;
            }
            if i & bit == 0 && table[i] > table[i | bit] {
                return false;
            }
        }
    }
    true
}

/// A name-free signature of the DAG skeleton: the smallest serialisation over all node
/// permutations. Two skeletons share a signature exactly when they are isomorphic.
pub fn dag_signature(scm: &Scm) -> String {
    let n = scm.n();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut best: Option<String> = None;
    loop {
        let mut parts: Vec<String> = Vec::new();
        for i in 0..n {
            let nd = &scm.nodes[perm[i]];
            let mut ps: Vec<usize> = nd
                .parents
                .iter()
                .map(|p| perm.iter().position(|x| x == p).unwrap())
                .collect();
            ps.sort_unstable();
            parts.push(format!(
                "{}:{}",
                i,
                ps.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(",")
            ));
        }
        let s = parts.join(";");
        if best.as_ref().map_or(true, |b| s < *b) {
            best = Some(s);
        }
        if !next_permutation(&mut perm) {
            break;
        }
    }
    best.unwrap_or_default()
}

/// The held-out skeleton class: a fixed, deterministic quarter of the isomorphism classes
/// (selected by a hash of the signature).
pub fn skeleton_is_held_out(scm: &Scm) -> bool {
    let sig = dag_signature(scm);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in sig.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h % 4 == 0
}

/// Advance to the next lexicographic permutation; false when the last one was reached.
fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// One generated instance.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Split name.
    pub split: String,
    /// The model.
    pub scm: Scm,
    /// The query.
    pub query: Query,
    /// The exact answer.
    pub answer: Answer,
    /// The answer class `16 * p`.
    pub class: usize,
    /// Canonical text of model + query (with the random names).
    pub fingerprint: String,
    /// Name-free canonical key of model + query.
    pub key: String,
    /// Matched-pair id, when the instance belongs to a matched pair.
    pub pair: Option<usize>,
    /// `P(X_v = 1 | context)` for every variable: the intermediate quantity the auxiliary
    /// head of the learned model is trained to predict.
    pub node_p: Vec<f64>,
}

impl Instance {
    /// Number of variables.
    pub fn n(&self) -> usize {
        self.scm.n()
    }
    /// Number of edges.
    pub fn edges(&self) -> usize {
        self.scm.edges()
    }
    /// Depth of the graph.
    pub fn depth(&self) -> usize {
        self.scm.depths().into_iter().max().unwrap_or(0)
    }
}

fn shuffle(rng: &mut SplitMix64, v: &mut [usize]) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

/// Sample a random DAG that satisfies `cfg` (in topological positional order, then
/// relabelled). Returns `None` after a bounded number of attempts.
fn sample_dag(rng: &mut SplitMix64, n: usize, cfg: &GraphCfg) -> Option<Vec<Vec<usize>>> {
    for _ in 0..200 {
        let mut parents: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut depth = vec![0usize; n];
        for i in 0..n {
            let cap = cfg.max_indegree.min(i);
            // arity: 0, 1 or 2 with weights that favour an edge
            let k = if cap == 0 {
                0
            } else if cap == 1 {
                if rng.below(10) < 4 {
                    0
                } else {
                    1
                }
            } else {
                match rng.below(10) {
                    0..=3 => 0,
                    4..=6 => 1,
                    _ => 2,
                }
            };
            let mut cand: Vec<usize> = (0..i).collect();
            for j in 0..k {
                let pick = j + rng.below(cand.len() - j);
                cand.swap(j, pick);
            }
            parents[i] = cand[..k].to_vec();
            parents[i].sort_unstable();
            let mut d = 0;
            for &p in &parents[i] {
                d = d.max(depth[p] + 1);
            }
            depth[i] = d;
        }
        let maxd = depth.iter().cloned().max().unwrap_or(0);
        let edges: usize = parents.iter().map(|p| p.len()).sum();
        let colliders = parents.iter().filter(|p| p.len() >= 2).count();
        if edges == 0 {
            continue;
        }
        if maxd > cfg.max_depth || maxd < cfg.min_depth {
            continue;
        }
        if colliders < cfg.min_colliders {
            continue;
        }
        return Some(parents);
    }
    None
}

/// Sample a model with `n` variables that satisfies `cfg`.
pub fn sample_scm(rng: &mut SplitMix64, n: usize, cfg: &GraphCfg) -> Option<Scm> {
    for _ in 0..200 {
        let parents = sample_dag(rng, n, cfg)?;
        // random truth tables, filtered by the monotonicity rule
        let mut tables: Vec<Vec<u8>> = Vec::with_capacity(n);
        let mut ok = true;
        for i in 0..n {
            let len = 1usize << (parents[i].len() + 1);
            let mut t: Vec<u8> = (0..len).map(|_| rng.below(2) as u8).collect();
            match cfg.monotone {
                MonotoneRule::Require => {
                    let mut tries = 0;
                    while !is_monotone(&t) && tries < 5000 {
                        t = (0..len).map(|_| rng.below(2) as u8).collect();
                        tries += 1;
                    }
                    if !is_monotone(&t) {
                        ok = false;
                        break;
                    }
                }
                MonotoneRule::Forbid => {
                    if is_monotone(&t) {
                        ok = false;
                        break;
                    }
                }
                MonotoneRule::Any => {}
            }
            tables.push(t);
        }
        if !ok {
            continue;
        }
        // relabelling: perm[topo position] = node id
        let mut perm: Vec<usize> = (0..n).collect();
        shuffle(rng, &mut perm);
        let mut nodes: Vec<Node> = vec![
            Node {
                parents: Vec::new(),
                table: Vec::new()
            };
            n
        ];
        for i in 0..n {
            let ps: Vec<usize> = parents[i].iter().map(|&j| perm[j]).collect();
            nodes[perm[i]] = Node {
                parents: ps,
                table: tables[i].clone(),
            };
        }
        let topo: Vec<usize> = perm.clone();
        let mut name_idx: Vec<usize> = (0..NAME_POOL.len()).collect();
        shuffle(rng, &mut name_idx);
        let names: Vec<String> = (0..n)
            .map(|i| NAME_POOL[name_idx[i]].to_string())
            .collect();
        let scm = Scm { nodes, topo, names };
        if !scm.topo_valid() {
            continue;
        }
        // skeleton class
        match cfg.skeleton {
            SkeletonRule::Any => {}
            SkeletonRule::InClass => {
                if skeleton_is_held_out(&scm) {
                    continue;
                }
            }
            SkeletonRule::HeldOut => {
                if !skeleton_is_held_out(&scm) {
                    continue;
                }
            }
        }
        // non-degeneracy: every variable is a fair-ish coin, never constant
        let mut ok = true;
        for v in 0..n {
            let (c, d) = scm.marginal(v);
            if c == 0 || c == d {
                ok = false;
                break;
            }
        }
        if ok {
            return Some(scm);
        }
    }
    None
}

/// Children counts of every node.
fn child_counts(scm: &Scm) -> Vec<usize> {
    let mut c = vec![0usize; scm.n()];
    for nd in &scm.nodes {
        for &p in &nd.parents {
            c[p] += 1;
        }
    }
    c
}

/// Sample a query of the given kind for `scm`, respecting the split's intervention rule.
pub fn sample_query(rng: &mut SplitMix64, scm: &Scm, kind: Kind, do_rule: DoRule) -> Option<Query> {
    let n = scm.n();
    let cc = child_counts(scm);
    let allowed_do = |v: usize| -> bool {
        match do_rule {
            DoRule::Any => true,
            DoRule::AtMostOneChild => cc[v] <= 1,
            DoRule::AtLeastTwoChildren => cc[v] >= 2,
        }
    };
    for _ in 0..60 {
        match kind {
            Kind::ObsMarginal => {
                let target = rng.below(n);
                return Some(Query {
                    kind,
                    target,
                    evidence: Vec::new(),
                    do_var: None,
                });
            }
            Kind::ObsConditional => {
                let target = rng.below(n);
                let others: Vec<usize> = (0..n).filter(|v| *v != target).collect();
                let m = 1 + rng.below(others.len().min(2));
                let mut pick = others.clone();
                for j in 0..m {
                    let p = j + rng.below(pick.len() - j);
                    pick.swap(j, p);
                }
                let mut ev: Vec<(usize, u8)> = pick[..m]
                    .iter()
                    .map(|v| (*v, rng.below(2) as u8))
                    .collect();
                ev.sort_unstable();
                let q = Query {
                    kind,
                    target,
                    evidence: ev,
                    do_var: None,
                };
                if evaluate(scm, &q).is_some() {
                    return Some(q);
                }
            }
            Kind::Interventional => {
                let target = rng.below(n);
                let cands: Vec<usize> = (0..n).filter(|v| *v != target && allowed_do(*v)).collect();
                if cands.is_empty() {
                    return None;
                }
                let dv = cands[rng.below(cands.len())];
                let q = Query {
                    kind,
                    target,
                    evidence: Vec::new(),
                    do_var: Some((dv, rng.below(2) as u8)),
                };
                if evaluate(scm, &q).is_some() {
                    return Some(q);
                }
            }
            Kind::Counterfactual => {
                let target = rng.below(n);
                let cands: Vec<usize> = (0..n).filter(|v| *v != target && allowed_do(*v)).collect();
                if cands.is_empty() {
                    return None;
                }
                // draw a unit: a noise assignment, then its observed full state
                let u: Vec<u8> = (0..n).map(|_| rng.below(2) as u8).collect();
                let x = scm.eval(&u, None);
                // abduction must be unique: the unit is fully identified by its state
                if consistent_noise(scm, &x).len() != 1 {
                    continue;
                }
                let dv = cands[rng.below(cands.len())];
                let q = Query {
                    kind,
                    target,
                    evidence: (0..n).map(|v| (v, x[v])).collect(),
                    do_var: Some((dv, rng.below(2) as u8)),
                };
                if evaluate(scm, &q).is_some() {
                    return Some(q);
                }
            }
        }
    }
    None
}

fn make_instance(split: &str, scm: Scm, query: Query, pair: Option<usize>) -> Option<Instance> {
    let answer = evaluate(&scm, &query)?;
    let class = answer.class()?;
    if class >= super::cf::N_ANS {
        return None;
    }
    let fingerprint = format!("{}\n{}", scm.to_text(), query.to_text());
    let key = canonical_key(&scm, &query);
    let node_p: Vec<f64> = evaluate_all(&scm, &query)?.iter().map(|a| a.p()).collect();
    Some(Instance {
        split: split.to_string(),
        scm,
        query,
        answer,
        class,
        fingerprint,
        key,
        pair,
        node_p,
    })
}

/// Generate one split of `count` instances.
pub fn make_split(
    name: &str,
    count: usize,
    seed: u64,
    cfg: &GraphCfg,
    kinds: &[Kind],
    seen: &mut HashSet<String>,
) -> Vec<Instance> {
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<Instance> = Vec::new();
    let mut guard = 0usize;
    while out.len() < count && guard < count * 200 {
        guard += 1;
        let n = cfg.n_choices[rng.below(cfg.n_choices.len())];
        let scm = match sample_scm(&mut rng, n, cfg) {
            Some(s) => s,
            None => continue,
        };
        let kind = kinds[rng.below(kinds.len())];
        let q = match sample_query(&mut rng, &scm, kind, cfg.do_rule) {
            Some(q) => q,
            None => continue,
        };
        if let Some(inst) = make_instance(name, scm, q, None) {
            if !seen.insert(inst.key.clone()) {
                continue;
            }
            out.push(inst);
        }
    }
    out
}

/// Generate the matched split: pairs `(P(Y=1|X=x), P(Y=1|do(X=x)))` that differ.
pub fn make_matched(count_pairs: usize, seed: u64, seen: &mut HashSet<String>) -> Vec<Instance> {
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<Instance> = Vec::new();
    let mut pairs = 0usize;
    let mut guard = 0usize;
    while pairs < count_pairs && guard < count_pairs * 400 {
        guard += 1;
        let n = CFG_MATCHED.n_choices[rng.below(CFG_MATCHED.n_choices.len())];
        let scm = match sample_scm(&mut rng, n, &CFG_MATCHED) {
            Some(s) => s,
            None => continue,
        };
        let target = rng.below(n);
        let others: Vec<usize> = (0..n).filter(|v| *v != target).collect();
        if others.is_empty() {
            continue;
        }
        let x = others[rng.below(others.len())];
        let xv = rng.below(2) as u8;
        let q_obs = Query {
            kind: Kind::ObsConditional,
            target,
            evidence: vec![(x, xv)],
            do_var: None,
        };
        let q_do = Query {
            kind: Kind::Interventional,
            target,
            evidence: Vec::new(),
            do_var: Some((x, xv)),
        };
        let (a_obs, a_do) = match (evaluate(&scm, &q_obs), evaluate(&scm, &q_do)) {
            (Some(a), Some(b)) => (a, b),
            _ => continue,
        };
        if a_obs.numer * a_do.denom == a_do.numer * a_obs.denom {
            continue; // the two semantics agree: not a matched case
        }
        let id = pairs;
        let i1 = make_instance(MATCHED, scm.clone(), q_obs, Some(id));
        let i2 = make_instance(MATCHED, scm, q_do, Some(id));
        match (i1, i2) {
            (Some(a), Some(b)) => {
                if seen.contains(&a.key) || seen.contains(&b.key) {
                    continue;
                }
                seen.insert(a.key.clone());
                seen.insert(b.key.clone());
                out.push(a);
                out.push(b);
                pairs += 1;
            }
            _ => continue,
        }
    }
    out
}

/// The full manifest.
pub fn generate_manifest() -> Vec<Instance> {
    let all_kinds: [Kind; 4] = KINDS;
    let cf_kinds: [Kind; 2] = [Kind::Interventional, Kind::Counterfactual];
    let mut out: Vec<Instance> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let plan: [(&str, usize, u64, &GraphCfg, &[Kind]); 6] = [
        ("train", 1600, 0x5237_0001, &CFG_TRAIN, &all_kinds),
        ("val", 400, 0x5237_0002, &CFG_TRAIN, &all_kinds),
        ("test", 400, 0x5237_0003, &CFG_TRAIN, &all_kinds),
        ("graph_holdout", 300, 0x5237_0004, &CFG_GRAPH_HOLDOUT, &all_kinds),
        ("eqn_holdout", 300, 0x5237_0005, &CFG_EQN_HOLDOUT, &all_kinds),
        ("size_holdout", 300, 0x5237_0006, &CFG_SIZE_HOLDOUT, &all_kinds),
    ];
    for (name, n, seed, cfg, kinds) in plan {
        out.extend(make_split(name, n, seed, cfg, kinds, &mut seen));
    }
    out.extend(make_split(
        "interv_holdout",
        300,
        0x5237_0007,
        &CFG_INTERV_HOLDOUT,
        &cf_kinds,
        &mut seen,
    ));
    out.extend(make_matched(200, 0x5237_0008, &mut seen));
    out
}

/// Counts per split.
pub fn split_counts(m: &[Instance]) -> Vec<(String, usize)> {
    let mut names: Vec<&str> = SPLITS.to_vec();
    names.push(MATCHED);
    names
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// A digest of the canonical texts of a split.
pub fn split_digest(m: &[Instance], split: &str) -> String {
    let texts: Vec<String> = m
        .iter()
        .filter(|i| i.split == split)
        .map(|i| i.fingerprint.clone())
        .collect();
    super::rep::digest(&texts)
}

/// Counts of query kinds in a split.
pub fn kind_counts(m: &[Instance], split: &str) -> Vec<(String, usize)> {
    KINDS
        .iter()
        .map(|k| {
            (
                k.name().to_string(),
                m.iter()
                    .filter(|i| i.split == split && i.query.kind == *k)
                    .count(),
            )
        })
        .collect()
}

/// The answer-class histogram of a split.
pub fn class_counts(m: &[Instance], split: &str) -> Vec<usize> {
    let mut c = vec![0usize; super::cf::N_ANS];
    for i in m.iter().filter(|i| i.split == split) {
        c[i.class] += 1;
    }
    c
}

/// The most frequent answer class of a split (the prior baseline).
pub fn majority_class(m: &[Instance], split: &str) -> usize {
    let c = class_counts(m, split);
    let mut best = 0;
    for j in 1..c.len() {
        if c[j] > c[best] {
            best = j;
        }
    }
    best
}

/// Maximum number of variables the manifest uses.
pub fn max_vars(m: &[Instance]) -> usize {
    m.iter().map(|i| i.n()).max().unwrap_or(0).min(MAX_VARS)
}
