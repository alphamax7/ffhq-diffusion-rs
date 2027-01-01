//! R2-02 — deterministic blocks-world instances, splits and the BFS oracle.
//!
//! Splits:
//!
//! | split | construction |
//! | --- | --- |
//! | train / val | 3–4 blocks, one goal tower, optimal length ≤ 6 |
//! | compositional_holdout | the goal is two separate stacks (a goal shape never in train) |
//! | depth_holdout | optimal length ≥ 8 |
//! | object_count_holdout | 5 blocks (train has 3–4) |
//! | state_pair | pairs of instances with the **same state** and different goals whose optimal first actions differ |
//!
//! A fingerprint is `state text | goal text`; fingerprints are deduplicated globally
//! across splits.

use std::collections::BTreeSet;

use crate::core::error::{Error, Result};
use crate::data::sampler::SplitMix64;

use super::plan::{bfs, Act, Goal, State, TABLE};

/// Version of the R2-02 generator.
pub const GENERATOR_VERSION: u32 = 4;
/// Seed of the R2-02 instance draw.
pub const SEED: u64 = 0x5232_3032_3031;
/// Plan-length bound used for every rollout.
pub const BOUND: usize = 16;

/// Split names in a fixed order.
pub const SPLITS: [&str; 6] = [
    "train",
    "val",
    "compositional_holdout",
    "depth_holdout",
    "object_count_holdout",
    "state_pair",
];
/// Split sizes (state_pair is generated in pairs, so its count is even).
pub const SIZES: [usize; 6] = [1500, 300, 300, 300, 300, 300];

/// One planning instance.
#[derive(Clone)]
pub struct Instance {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Initial state.
    pub state: State,
    /// Goal.
    pub goal: Goal,
    /// Shortest plan length (BFS).
    pub optimal_len: usize,
    /// The set of optimal first actions (BFS).
    pub optimal_first: Vec<Act>,
    /// Fingerprint `state|goal`.
    pub fp: String,
}

impl Instance {
    /// The canonical text of the instance.
    pub fn to_text(&self) -> String {
        format!("{}|goal={}|opt={}", self.state.to_text(), goal_text(&self.goal), self.optimal_len)
    }
}

/// The canonical text of a goal.
pub fn goal_text(g: &Goal) -> String {
    let mut ps: Vec<String> = g.pairs.iter().map(|(x, y)| format!("{x}>{y}")).collect();
    ps.sort();
    ps.join(",")
}

/// A random initial configuration: the blocks are split into random stacks.
pub fn random_state(rng: &mut SplitMix64, n: u32) -> State {
    let mut order: Vec<u32> = (0..n).collect();
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    let mut on = vec![TABLE; n as usize];
    // walk the permutation, cutting it into stacks at random
    let mut below: Option<u32> = None;
    for &b in order.iter() {
        if let Some(prev) = below {
            if rng.below(2) == 1 {
                on[b as usize] = prev as i64;
                below = Some(b);
                continue;
            }
        }
        on[b as usize] = TABLE;
        below = Some(b);
    }
    State { n, on, holding: None }
}

/// A goal that is one tower of all blocks, in a random order.
pub fn tower_goal(rng: &mut SplitMix64, n: u32) -> Goal {
    let mut q: Vec<u32> = (0..n).collect();
    for i in (1..q.len()).rev() {
        let j = rng.below(i + 1);
        q.swap(i, j);
    }
    let mut pairs = Vec::new();
    for (i, b) in q.iter().enumerate() {
        let support = if i == 0 { TABLE } else { q[i - 1] as i64 };
        pairs.push((*b, support));
    }
    Goal { pairs }
}

/// A goal that is two separate stacks.
pub fn two_stack_goal(rng: &mut SplitMix64, n: u32) -> Goal {
    let mut q: Vec<u32> = (0..n).collect();
    for i in (1..q.len()).rev() {
        let j = rng.below(i + 1);
        q.swap(i, j);
    }
    let cut = 1 + rng.below((n as usize).saturating_sub(1).max(1));
    let mut pairs = Vec::new();
    for (i, b) in q.iter().enumerate() {
        if i == 0 || i == cut {
            pairs.push((*b, TABLE));
        } else {
            pairs.push((*b, q[i - 1] as i64));
        }
    }
    Goal { pairs }
}

/// Re-label the blocks of a state and a goal by a permutation (opaque names).
pub fn relabel(state: &State, goal: &Goal, perm: &[u32]) -> (State, Goal) {
    let map = |x: u32| perm[x as usize];
    let mut on = vec![TABLE; state.n as usize];
    for (i, s) in state.on.iter().enumerate() {
        on[map(i as u32) as usize] = if *s == TABLE { TABLE } else { map(*s as u32) as i64 };
    }
    let st = State { n: state.n, on, holding: state.holding.map(map) };
    let g = Goal {
        pairs: goal.pairs.iter().map(|(x, y)| (map(*x), if *y == TABLE { TABLE } else { map(*y as u32) as i64 })).collect(),
    };
    (st, g)
}

fn fingerprint(s: &State, g: &Goal) -> String {
    format!("{}|goal={}", s.to_text(), goal_text(g))
}

fn make(rng: &mut SplitMix64, n: u32) -> (State, Goal) {
    let s = random_state(rng, n);
    let g = tower_goal(rng, n);
    // random opaque names
    let mut perm: Vec<u32> = (0..n).collect();
    for i in (1..perm.len()).rev() {
        let j = rng.below(i + 1);
        perm.swap(i, j);
    }
    relabel(&s, &g, &perm)
}

fn build(
    split: &str,
    count: usize,
    rng: &mut SplitMix64,
    used: &mut BTreeSet<String>,
    accept: &dyn Fn(u32, &State, &Goal, usize) -> bool,
) -> Result<Vec<Instance>> {
    let mut out: Vec<Instance> = Vec::new();
    let cap = count * 4000 + 20_000;
    let mut attempts = 0usize;
    while out.len() < count {
        attempts += 1;
        if attempts > cap {
            return Err(Error::State(format!(
                "r2 plan generator: {split} filled {}/{count} within {cap} attempts",
                out.len()
            )));
        }
        let n = if split == "object_count_holdout" {
            5
        } else {
            3 + rng.below(2) as u32 // 3 or 4
        };
        let (s, g) = make(rng, n);
        if !accept(n, &s, &g, 0) {
            continue;
        }
        let (len, first) = match bfs(&s, &g, 12) {
            Some(x) => x,
            None => continue,
        };
        if !accept(n, &s, &g, len) {
            continue;
        }
        let fp = fingerprint(&s, &g);
        if used.contains(&fp) {
            continue;
        }
        used.insert(fp.clone());
        out.push(Instance {
            id: format!("plan/{split}/{:04}", out.len()),
            split: split.to_string(),
            state: s,
            goal: g,
            optimal_len: len,
            optimal_first: first,
            fp,
        });
    }
    Ok(out)
}

/// Build the R2-02 manifest.
pub fn generate_manifest() -> Result<Vec<Instance>> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<Instance> = Vec::new();

    let mut rng = SplitMix64::new(SEED ^ 0x11);
    out.extend(build("train", SIZES[0], &mut rng, &mut used, &|n, _s, _g, len| (3..=4).contains(&n) && len <= 6)?);
    let mut rng = SplitMix64::new(SEED ^ 0x22);
    out.extend(build("val", SIZES[1], &mut rng, &mut used, &|n, _s, _g, len| (3..=4).contains(&n) && len <= 6)?);

    // compositional: a goal of two separate stacks (never a single tower as in train)
    {
        let mut rng = SplitMix64::new(SEED ^ 0x33);
        let mut list: Vec<Instance> = Vec::new();
        let cap = SIZES[2] * 4000 + 20_000;
        let mut attempts = 0;
        while list.len() < SIZES[2] {
            attempts += 1;
            if attempts > cap {
                return Err(Error::State("r2 plan generator: compositional_holdout not filled".into()));
            }
            let n = 4;
            let s = random_state(&mut rng, n);
            let g = two_stack_goal(&mut rng, n);
            let mut perm: Vec<u32> = (0..n).collect();
            for i in (1..perm.len()).rev() {
                let j = rng.below(i + 1);
                perm.swap(i, j);
            }
            let (s, g) = relabel(&s, &g, &perm);
            let (len, first) = match bfs(&s, &g, 12) {
                Some(x) => x,
                None => continue,
            };
            if len == 0 || len > 8 {
                continue;
            }
            let fp = fingerprint(&s, &g);
            if used.contains(&fp) {
                continue;
            }
            used.insert(fp.clone());
            list.push(Instance {
                id: format!("plan/compositional_holdout/{:04}", list.len()),
                split: "compositional_holdout".to_string(),
                state: s,
                goal: g,
                optimal_len: len,
                optimal_first: first,
                fp,
            });
        }
        out.extend(list);
    }

    // depth: longer shortest plans
    let mut rng = SplitMix64::new(SEED ^ 0x44);
    out.extend(build("depth_holdout", SIZES[3], &mut rng, &mut used, &|n, _s, _g, len| (3..=4).contains(&n) && len >= 8)?);
    // object count: five blocks
    let mut rng = SplitMix64::new(SEED ^ 0x55);
    out.extend(build("object_count_holdout", SIZES[4], &mut rng, &mut used, &|n, _s, _g, len| n == 5 && len >= 1)?);

    // state pairs: one state, two goals, different optimal first actions
    {
        let mut rng = SplitMix64::new(SEED ^ 0x66);
        let mut pairs: Vec<Instance> = Vec::new();
        let cap = SIZES[5] * 2000 + 20_000;
        let mut attempts = 0;
        while pairs.len() < SIZES[5] {
            attempts += 1;
            if attempts > cap {
                return Err(Error::State("r2 plan generator: state_pair not filled".into()));
            }
            let n = 4;
            let s = random_state(&mut rng, n);
            let g1 = tower_goal(&mut rng, n);
            let g2 = tower_goal(&mut rng, n);
            if g1 == g2 {
                continue;
            }
            let (l1, f1) = match bfs(&s, &g1, 12) {
                Some(x) => x,
                None => continue,
            };
            let (l2, f2) = match bfs(&s, &g2, 12) {
                Some(x) => x,
                None => continue,
            };
            if l1 == 0 || l2 == 0 || f1 == f2 {
                continue;
            }
            let fp1 = fingerprint(&s, &g1);
            let fp2 = fingerprint(&s, &g2);
            if used.contains(&fp1) || used.contains(&fp2) || fp1 == fp2 {
                continue;
            }
            used.insert(fp1.clone());
            used.insert(fp2.clone());
            pairs.push(Instance {
                id: format!("plan/state_pair/{:04}a", pairs.len() / 2),
                split: "state_pair".to_string(),
                state: s.clone(),
                goal: g1,
                optimal_len: l1,
                optimal_first: f1,
                fp: fp1,
            });
            pairs.push(Instance {
                id: format!("plan/state_pair/{:04}b", pairs.len() / 2),
                split: "state_pair".to_string(),
                state: s,
                goal: g2,
                optimal_len: l2,
                optimal_first: f2,
                fp: fp2,
            });
        }
        out.extend(pairs);
    }
    Ok(out)
}

/// SHA-256 digest of a split.
pub fn split_digest(list: &[Instance]) -> String {
    let mut text = String::new();
    for i in list {
        text.push_str(&format!("{}|{}\n", i.id, i.to_text()));
    }
    crate::k2::sha256::sha256_hex(text.as_bytes())
}

/// Counts of the splits.
pub fn split_counts(m: &[Instance]) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// Mean optimal plan length of a split.
pub fn mean_optimal(m: &[Instance], split: &str) -> f64 {
    let xs: Vec<usize> = m.iter().filter(|i| i.split == split).map(|i| i.optimal_len).collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<usize>() as f64 / xs.len() as f64
    }
}
