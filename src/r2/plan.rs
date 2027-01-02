//! R2-02 — a tiny blocks-world planning environment, exact semantics and a BFS oracle.
//!
//! * **State**: `n` blocks; each block is on the table or on another block; a hand holds at
//!   most one block. Block indices are opaque names — the generator assigns them by a
//!   random permutation, so an index carries no position or goal information.
//! * **Actions**: `PickUp(x)`, `PutDown(x)`, `Stack(x, y)`, `Unstack(x, y)` with the
//!   usual preconditions (a clear block, an empty hand).
//! * **Goal**: a list of required `on(x, y)` pairs (`y = TABLE` for the table).
//! * **Oracle**: breadth-first search over the finite state space gives the shortest plan
//!   length and the set of optimal first actions. It never calls the learned policy and
//!   shares no code with it.

use std::collections::VecDeque;

use super::fast::{FnvMap, FnvSet};

/// The table.
pub const TABLE: i64 = -1;

/// A blocks-world state.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct State {
    /// Number of blocks (block names are `0..n`).
    pub n: u32,
    /// `on[i]` is the block `i` rests on: `TABLE` or a block index.
    pub on: Vec<i64>,
    /// The block in the hand, if any.
    pub holding: Option<u32>,
}

/// A blocks-world action.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Act {
    /// Pick up a clear block from the table.
    PickUp(u32),
    /// Put the held block down on the table.
    PutDown(u32),
    /// Stack the held block on a clear block.
    Stack(u32, u32),
    /// Take a clear block off another block.
    Unstack(u32, u32),
}

impl Act {
    /// The action kind as a small index (0 PickUp, 1 PutDown, 2 Stack, 3 Unstack).
    pub fn kind(&self) -> u8 {
        match self {
            Act::PickUp(_) => 0,
            Act::PutDown(_) => 1,
            Act::Stack(_, _) => 2,
            Act::Unstack(_, _) => 3,
        }
    }
}

impl State {
    /// True when block `x` has nothing on it.
    pub fn clear(&self, x: u32) -> bool {
        !self.on.iter().enumerate().any(|(j, s)| j as u32 != x && *s == x as i64)
    }

    /// The canonical text form (block names are the opaque indices).
    pub fn to_text(&self) -> String {
        let parts: Vec<String> = self.on.iter().enumerate().map(|(i, s)| format!("{i}->{s}")).collect();
        format!(
            "on[{}]|hold={}",
            parts.join(","),
            match self.holding {
                Some(h) => format!("{h}"),
                None => "-".to_string(),
            }
        )
    }
}

/// A goal: every pair `(x, y)` must hold (`y = TABLE` for the table) and the hand must be
/// empty.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Goal {
    /// Required `on(x, y)` pairs.
    pub pairs: Vec<(u32, i64)>,
}

impl Goal {
    /// True when the goal holds in `s`.
    pub fn holds(&self, s: &State) -> bool {
        s.holding.is_none() && self.pairs.iter().all(|(x, y)| s.on[*x as usize] == *y)
    }

    /// Number of goal pairs satisfied in `s` (ignoring the hand).
    pub fn satisfied(&self, s: &State) -> usize {
        self.pairs.iter().filter(|(x, y)| s.on[*x as usize] == *y).count()
    }
}

/// Every legal action of a state, in a fixed scrambled order (hash of the action), so the
/// candidate order carries no information about the goal.
pub fn candidates(s: &State) -> Vec<Act> {
    let mut out: Vec<Act> = Vec::new();
    for x in 0..s.n {
        if s.holding.is_none() && s.on[x as usize] == TABLE && s.clear(x) {
            out.push(Act::PickUp(x));
        }
        if s.on[x as usize] >= 0 && s.clear(x) && s.holding.is_none() {
            out.push(Act::Unstack(x, s.on[x as usize] as u32));
        }
    }
    if let Some(h) = s.holding {
        out.push(Act::PutDown(h));
        for y in 0..s.n {
            if y != h && s.clear(y) {
                out.push(Act::Stack(h, y));
            }
        }
    }
    out.sort_by_key(order_key);
    out
}

fn order_key(a: &Act) -> u64 {
    let (x, y) = match *a {
        Act::PickUp(x) => (x as u64, 0u64),
        Act::PutDown(x) => (x as u64, 1u64),
        Act::Stack(x, y) => ((x as u64) << 8 | y as u64, 2u64),
        Act::Unstack(x, y) => ((x as u64) << 8 | y as u64, 3u64),
    };
    let mut z = x * 8 + y + 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Legality of an action in a state.
pub fn is_legal(s: &State, a: &Act) -> bool {
    match *a {
        Act::PickUp(x) => {
            x < s.n && s.holding.is_none() && s.on[x as usize] == TABLE && s.clear(x)
        }
        Act::PutDown(x) => s.holding == Some(x),
        Act::Stack(x, y) => {
            s.holding == Some(x) && y < s.n && y != x && s.clear(y)
        }
        Act::Unstack(x, y) => {
            x < s.n && s.holding.is_none() && s.on[x as usize] == y as i64 && s.clear(x)
        }
    }
}

/// The deterministic transition function.
pub fn apply(s: &State, a: &Act) -> Option<State> {
    if !is_legal(s, a) {
        return None;
    }
    let mut next = s.clone();
    match *a {
        Act::PickUp(x) => {
            next.on[x as usize] = TABLE;
            next.holding = Some(x);
        }
        Act::PutDown(x) => {
            next.on[x as usize] = TABLE;
            next.holding = None;
        }
        Act::Stack(x, y) => {
            next.on[x as usize] = y as i64;
            next.holding = None;
        }
        Act::Unstack(x, _y) => {
            next.holding = Some(x);
        }
    }
    Some(next)
}

/// Breadth-first search: the shortest plan length and the set of optimal first actions.
/// `None` when the goal is unreachable within `max_len` steps.
pub fn bfs(s: &State, g: &Goal, max_len: usize) -> Option<(usize, Vec<Act>)> {
    if g.holds(s) {
        return Some((0, Vec::new()));
    }
    let mut dist: FnvMap<State, usize> = FnvMap::default();
    let mut firsts: FnvMap<State, Vec<Act>> = FnvMap::default();
    let mut q: VecDeque<State> = VecDeque::new();
    dist.insert(s.clone(), 0);
    firsts.insert(s.clone(), Vec::new());
    q.push_back(s.clone());
    while let Some(cur) = q.pop_front() {
        let d = dist[&cur];
        if d >= max_len {
            continue;
        }
        for a in candidates(&cur) {
            let next = match apply(&cur, &a) {
                Some(n) => n,
                None => continue,
            };
            if dist.contains_key(&next) {
                continue;
            }
            let f = if cur == *s {
                vec![a]
            } else {
                firsts[&cur].clone()
            };
            dist.insert(next.clone(), d + 1);
            firsts.insert(next.clone(), f);
            if g.holds(&next) {
                let mut first_actions = firsts[&next].clone();
                first_actions.sort_by_key(|x| (x.kind(), format!("{x:?}")));
                first_actions.dedup();
                return Some((d + 1, first_actions));
            }
            q.push_back(next);
        }
    }
    None
}

/// The number of states reachable within `max_len` steps (used to bound instance size).
pub fn reachable(s: &State, max_len: usize) -> usize {
    let mut seen: FnvSet<State> = FnvSet::default();
    let mut q: VecDeque<(State, usize)> = VecDeque::new();
    seen.insert(s.clone());
    q.push_back((s.clone(), 0));
    while let Some((cur, d)) = q.pop_front() {
        if d >= max_len {
            continue;
        }
        for a in candidates(&cur) {
            if let Some(n) = apply(&cur, &a) {
                if seen.insert(n.clone()) {
                    q.push_back((n, d + 1));
                }
            }
        }
    }
    seen.len()
}

/// Replay a plan from `s`, returning the final state or `None` when an action is illegal.
pub fn replay(s: &State, plan: &[Act]) -> Option<State> {
    let mut cur = s.clone();
    for a in plan {
        cur = apply(&cur, a)?;
    }
    Some(cur)
}

/// A shortest plan from `s` to `g` (any one), or `None` when the goal is unreachable
/// within `max_len` steps.
pub fn bfs_plan(s: &State, g: &Goal, max_len: usize) -> Option<Vec<Act>> {
    if g.holds(s) {
        return Some(Vec::new());
    }
    let mut parent: FnvMap<State, (State, Act)> = FnvMap::default();
    let mut dist: FnvMap<State, usize> = FnvMap::default();
    let mut q: VecDeque<State> = VecDeque::new();
    dist.insert(s.clone(), 0);
    q.push_back(s.clone());
    while let Some(cur) = q.pop_front() {
        let d = dist[&cur];
        if d >= max_len {
            continue;
        }
        for a in candidates(&cur) {
            let next = match apply(&cur, &a) {
                Some(n) => n,
                None => continue,
            };
            if dist.contains_key(&next) {
                continue;
            }
            dist.insert(next.clone(), d + 1);
            parent.insert(next.clone(), (cur.clone(), a));
            if g.holds(&next) {
                let mut plan = vec![a];
                let mut node = cur.clone();
                while let Some((p, pa)) = parent.get(&node) {
                    plan.push(*pa);
                    node = p.clone();
                }
                plan.reverse();
                return Some(plan);
            }
            q.push_back(next);
        }
    }
    None
}
