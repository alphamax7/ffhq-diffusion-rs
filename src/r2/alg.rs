//! R2-08 — algorithmic reasoning: the task environments.
//!
//! Four deterministic tasks, each with explicit operational semantics and a trace of
//! intermediate state transitions. One state/action vocabulary serves all four, so one
//! policy can be evaluated on all of them with the task identity given explicitly.
//!
//! | task | state | action | goal |
//! | --- | --- | --- | --- |
//! | `reach` | a walk in a directed graph: `path`, `phase` (how many waypoints are done) | `goto(v)` | at `target` with every waypoint visited in order |
//! | `shortest` | the same | `goto(v)` | the same, **and** the walk is a shortest such walk |
//! | `seq` | a string over `{a,b,c}` and a `phase` (whether `via` was reached) | `rewrite(rule, position)` | the string equals `target` (after `via` if one is given) |
//! | `csp` | a partial colouring with propagated domains, `k` colours, `x != y` edges | `assign(x, colour)` | every variable assigned |
//!
//! `stop` is a legal operation in every state: stopping in a goal state is the correct
//! end of a rollout, stopping anywhere else ends the rollout without success. An action
//! that is not legal is an *invalid operation* and ends the rollout.
//!
//! **Reachability vs. shortest path.** `reach` accepts any walk that ends at the target
//! with all waypoints visited; `shortest` accepts only a walk whose length equals the
//! BFS distance. The two tasks share the environment, so they are the cleanest test of
//! whether the task identity is used at all.
//!
//! **Waypoints are the composition axis.** A waypoint list `w_0, ..., w_{m-1}` makes the
//! instance a composition of `m+1` reachability sub-problems: the walk must reach `w_0`,
//! then `w_1`, ..., then the target. Training instances use `m <= 1`; the
//! `composition_holdout` split uses `m = 2`.
//!
//! Everything here is the **reference**: the oracle computes the exact distance by
//! breadth-first search (graph), by breadth-first search over the bounded string space
//! (sequence), or by exhaustive backtracking with propagation (CSP). `alg_check`
//! re-implements every rule independently from the serialised text.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};

/// Number of tasks.
pub const NTASK: usize = 4;
/// Largest string length in the sequence task. The string space is therefore finite and
/// the reference search is exact.
pub const MAX_SEQ_LEN: usize = 9;
/// Largest number of states the sequence reference explores before giving up.
pub const SEQ_CAP: usize = 60_000;
/// Sentinel for "the goal is unreachable".
pub const INF: u32 = u32::MAX;

/// The four tasks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Task {
    /// Any walk from `start` to `target` through the waypoints.
    Reach,
    /// A walk of minimum length.
    Shortest,
    /// Rewrite a string to a target string with a small rule set.
    Seq,
    /// Colour a constraint graph with `k` colours, with propagation.
    Csp,
}

impl Task {
    /// All four tasks, in report order.
    pub const ALL: [Task; 4] = [Task::Reach, Task::Shortest, Task::Seq, Task::Csp];
    /// The report name.
    pub fn name(self) -> &'static str {
        match self {
            Task::Reach => "reach",
            Task::Shortest => "shortest",
            Task::Seq => "seq",
            Task::Csp => "csp",
        }
    }
    /// The index used by the task-identity feature.
    pub fn id(self) -> usize {
        match self {
            Task::Reach => 0,
            Task::Shortest => 1,
            Task::Seq => 2,
            Task::Csp => 3,
        }
    }
    /// Parse the report name.
    pub fn from_name(s: &str) -> Option<Task> {
        Task::ALL.iter().copied().find(|t| t.name() == s)
    }
    /// Whether this task runs on the directed-graph environment.
    pub fn is_graph(self) -> bool {
        matches!(self, Task::Reach | Task::Shortest)
    }
}

// ---------------------------------------------------------------------------------
// the three environments
// ---------------------------------------------------------------------------------

/// A directed graph with a start, a target and an ordered waypoint list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphInst {
    /// Number of nodes.
    pub n: usize,
    /// Out-neighbour lists, sorted.
    pub adj: Vec<Vec<usize>>,
    /// Where the walk starts.
    pub start: usize,
    /// Where the walk must end.
    pub target: usize,
    /// Nodes that must be visited in this order before the walk ends at `target`.
    pub waypoints: Vec<usize>,
}

/// A walk in the graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GraphState {
    /// The nodes visited so far, starting at `start`.
    pub path: Vec<usize>,
    /// How many waypoints have been satisfied.
    pub phase: usize,
}

/// A string-rewriting instance: rules `lhs -> rhs`, a start and a target string.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqInst {
    /// The rewrite rules. `lhs` has length 1 or 2, `rhs` has length 1 or 2.
    pub rules: Vec<(Vec<u8>, Vec<u8>)>,
    /// The initial string.
    pub start: Vec<u8>,
    /// The target string.
    pub target: Vec<u8>,
    /// An optional intermediate string that must be visited on the way (the composition
    /// axis for this task).
    pub via: Option<Vec<u8>>,
}

/// The current string and whether `via` has been visited.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeqState {
    /// The current string, symbols in `0..3`.
    pub s: Vec<u8>,
    /// 1 once `via` has been reached.
    pub phase: usize,
}

/// A graph-colouring instance with propagation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CspInst {
    /// Number of variables.
    pub n: usize,
    /// Number of colours.
    pub k: usize,
    /// Inequality constraints `u != v`, `u < v`, sorted.
    pub edges: Vec<(usize, usize)>,
}

/// A partial colouring plus the propagated domains.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CspState {
    /// `-1` when unassigned, otherwise the colour.
    pub assign: Vec<i32>,
    /// Bitmask of the colours still possible for each variable.
    pub domains: Vec<u32>,
}

/// The task payload.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Payload {
    /// A graph instance (`reach` and `shortest`).
    Graph(GraphInst),
    /// A string-rewriting instance (`seq`).
    Seq(SeqInst),
    /// A colouring instance (`csp`).
    Csp(CspInst),
}

/// One benchmark instance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Instance {
    /// Which task.
    pub task: Task,
    /// Which split it belongs to.
    pub split: String,
    /// A content fingerprint (hex).
    pub key: String,
    /// The task data.
    pub payload: Payload,
    /// The episode step budget.
    pub budget: usize,
}

/// A state of the environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum State {
    /// A walk in the graph.
    Graph(GraphState),
    /// A string.
    Seq(SeqState),
    /// A partial colouring.
    Csp(CspState),
}

/// An operation. The type is part of the operation: `goto` on a graph, `rewrite` on a
/// string, `assign` on a colouring, `stop` anywhere.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Action {
    /// Move the walk to node `v`.
    Goto(usize),
    /// Apply rule `r` at position `i`.
    Rewrite(usize, usize),
    /// Assign colour `c` to variable `x`.
    Assign(usize, usize),
    /// End the rollout.
    Stop,
}

impl Action {
    /// The textual form used by the trace format.
    pub fn text(self) -> String {
        match self {
            Action::Goto(v) => format!("goto {}", v),
            Action::Rewrite(r, i) => format!("rewrite {} {}", r, i),
            Action::Assign(x, c) => format!("assign {} {}", x, c),
            Action::Stop => "stop".to_string(),
        }
    }
}

/// Render a trace in the line-based trace format.
pub fn trace_text(actions: &[Action]) -> String {
    let mut s = String::new();
    for a in actions {
        s.push_str(&a.text());
        s.push('\n');
    }
    s
}

fn syms(v: &[u8]) -> String {
    v.iter().map(|&c| (b'a' + c) as char).collect()
}

/// Render an instance in the line-based instance format (the checker's only input).
pub fn serialise_instance(inst: &Instance) -> String {
    let mut s = String::new();
    s.push_str(&format!("task {}\n", inst.task.name()));
    match &inst.payload {
        Payload::Graph(g) => {
            s.push_str(&format!("n {}\n", g.n));
            s.push_str(&format!("start {}\n", g.start));
            s.push_str(&format!("target {}\n", g.target));
            for w in &g.waypoints {
                s.push_str(&format!("waypoint {}\n", w));
            }
            for (u, row) in g.adj.iter().enumerate() {
                for &v in row {
                    s.push_str(&format!("edge {} {}\n", u, v));
                }
            }
        }
        Payload::Seq(q) => {
            for (l, r) in &q.rules {
                s.push_str(&format!("rule {} -> {}\n", syms(l), syms(r)));
            }
            s.push_str(&format!("start {}\n", syms(&q.start)));
            s.push_str(&format!("target {}\n", syms(&q.target)));
            if let Some(v) = &q.via {
                s.push_str(&format!("via {}\n", syms(v)));
            }
        }
        Payload::Csp(c) => {
            s.push_str(&format!("n {}\n", c.n));
            s.push_str(&format!("k {}\n", c.k));
            for (u, v) in &c.edges {
                s.push_str(&format!("edge {} {}\n", u, v));
            }
        }
    }
    s.push_str(&format!("budget {}\n", inst.budget));
    s
}

/// The input size used for the scaling curves: nodes (graph, CSP) or the length of the
/// initial string (sequence).
pub fn size_of(inst: &Instance) -> usize {
    match &inst.payload {
        Payload::Graph(g) => g.n,
        Payload::Seq(q) => q.start.len(),
        Payload::Csp(c) => c.n,
    }
}

// ---------------------------------------------------------------------------------
// transitions
// ---------------------------------------------------------------------------------

/// The in-neighbour lists of a graph instance.
pub fn in_neighbours(g: &GraphInst) -> Vec<Vec<usize>> {
    let mut r = vec![Vec::new(); g.n];
    for (u, row) in g.adj.iter().enumerate() {
        for &v in row {
            r[v].push(u);
        }
    }
    for row in r.iter_mut() {
        row.sort_unstable();
    }
    r
}

/// The neighbour lists of a CSP instance.
pub fn csp_neighbours(c: &CspInst) -> Vec<Vec<usize>> {
    let mut nb = vec![Vec::new(); c.n];
    for &(u, v) in &c.edges {
        nb[u].push(v);
        nb[v].push(u);
    }
    for row in nb.iter_mut() {
        row.sort_unstable();
    }
    nb
}

/// The initial state of an instance.
pub fn initial_state(inst: &Instance) -> State {
    match &inst.payload {
        Payload::Graph(g) => {
            let mut phase = 0usize;
            while phase < g.waypoints.len() && g.waypoints[phase] == g.start {
                phase += 1;
            }
            State::Graph(GraphState {
                path: vec![g.start],
                phase,
            })
        }
        Payload::Seq(q) => {
            let phase = match &q.via {
                Some(v) if *v == q.start => 1,
                _ => 0,
            };
            State::Seq(SeqState {
                s: q.start.clone(),
                phase,
            })
        }
        Payload::Csp(c) => State::Csp(CspState {
            assign: vec![-1; c.n],
            domains: vec![(1u32 << c.k) - 1; c.n],
        }),
    }
}

/// The goal predicate.
pub fn is_goal(inst: &Instance, st: &State) -> bool {
    match (&inst.payload, st) {
        (Payload::Graph(g), State::Graph(s)) => {
            s.path.last() == Some(&g.target) && s.phase == g.waypoints.len()
        }
        (Payload::Seq(q), State::Seq(s)) => {
            s.s == q.target && (q.via.is_none() || s.phase == 1)
        }
        (Payload::Csp(c), State::Csp(s)) => (0..c.n).all(|x| s.assign[x] >= 0),
        _ => false,
    }
}

/// The typed candidate vocabulary of a state: every operation the task's type admits,
/// legal or not, plus `stop`. The policy scores this whole set, so "the model generates
/// a legal operation" is a measurement, not a construction.
pub fn vocabulary(inst: &Instance, st: &State) -> Vec<Action> {
    let mut v = Vec::new();
    match (&inst.payload, st) {
        (Payload::Graph(g), State::Graph(_)) => {
            for x in 0..g.n {
                v.push(Action::Goto(x));
            }
        }
        (Payload::Seq(q), State::Seq(s)) => {
            for r in 0..q.rules.len() {
                for i in 0..s.s.len() {
                    v.push(Action::Rewrite(r, i));
                }
            }
        }
        (Payload::Csp(c), State::Csp(_)) => {
            for x in 0..c.n {
                for col in 0..c.k {
                    v.push(Action::Assign(x, col));
                }
            }
        }
        _ => {}
    }
    v.push(Action::Stop);
    v
}

/// Whether the operation is legal in the state. `stop` is always legal.
pub fn is_legal(inst: &Instance, st: &State, a: Action) -> bool {
    match (&inst.payload, st, a) {
        (_, _, Action::Stop) => true,
        (Payload::Graph(g), State::Graph(s), Action::Goto(v)) => {
            let cur = match s.path.last() {
                Some(&c) => c,
                None => return false,
            };
            v < g.n && g.adj[cur].contains(&v)
        }
        (Payload::Seq(q), State::Seq(s), Action::Rewrite(r, i)) => {
            if r >= q.rules.len() {
                return false;
            }
            let (l, rhs) = &q.rules[r];
            if i + l.len() > s.s.len() {
                return false;
            }
            if s.s[i..i + l.len()] != l[..] {
                return false;
            }
            s.s.len() - l.len() + rhs.len() <= MAX_SEQ_LEN
        }
        (Payload::Csp(c), State::Csp(s), Action::Assign(x, col)) => {
            if x >= c.n || col >= c.k {
                return false;
            }
            if s.assign[x] >= 0 || (s.domains[x] >> col) & 1 == 0 {
                return false;
            }
            let nb = csp_neighbours(c);
            for &y in &nb[x] {
                if s.assign[y] < 0 && (s.domains[y] & !(1u32 << col)) == 0 {
                    return false;
                }
                if s.assign[y] == col as i32 {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Apply an operation. Returns an error when the operation is not legal in the state.
pub fn apply(inst: &Instance, st: &State, a: Action) -> Result<State, String> {
    if !is_legal(inst, st, a) {
        return Err(format!("illegal operation: {}", a.text()));
    }
    match (&inst.payload, st, a) {
        (_, _, Action::Stop) => Ok(st.clone()),
        (Payload::Graph(g), State::Graph(s), Action::Goto(v)) => {
            let k = g.waypoints.len();
            let phase = s.phase + if s.phase < k && g.waypoints[s.phase] == v { 1 } else { 0 };
            let mut path = s.path.clone();
            path.push(v);
            Ok(State::Graph(GraphState { path, phase }))
        }
        (Payload::Seq(q), State::Seq(s), Action::Rewrite(r, i)) => {
            let (l, rhs) = &q.rules[r];
            let mut ns: Vec<u8> = Vec::with_capacity(s.s.len());
            ns.extend_from_slice(&s.s[..i]);
            ns.extend_from_slice(rhs);
            ns.extend_from_slice(&s.s[i + l.len()..]);
            let phase = match &q.via {
                Some(v) if s.phase == 0 && *v == ns => 1,
                _ => s.phase,
            };
            Ok(State::Seq(SeqState { s: ns, phase }))
        }
        (Payload::Csp(c), State::Csp(s), Action::Assign(x, col)) => {
            let mut assign = s.assign.clone();
            let mut domains = s.domains.clone();
            assign[x] = col as i32;
            domains[x] = 1u32 << col;
            let nb = csp_neighbours(c);
            for &y in &nb[x] {
                if assign[y] < 0 {
                    domains[y] &= !(1u32 << col);
                }
            }
            Ok(State::Csp(CspState { assign, domains }))
        }
        _ => Err("operation does not match the task".to_string()),
    }
}

// ---------------------------------------------------------------------------------
// the exact reference (oracle)
// ---------------------------------------------------------------------------------

/// Distance to the goal over the `(node, phase)` product graph, indexed `[phase][node]`.
fn graph_dist(g: &GraphInst) -> Vec<Vec<u32>> {
    let k = g.waypoints.len();
    let np = k + 1;
    let mut dist = vec![vec![INF; g.n]; np];
    let radj = in_neighbours(g);
    let mut q: VecDeque<(usize, usize)> = VecDeque::new();
    dist[k][g.target] = 0;
    q.push_back((k, g.target));
    while let Some((p2, u)) = q.pop_front() {
        let d = dist[p2][u];
        // predecessors (p, v) with v -> u and phase p such that p + inc(p, u) == p2
        // case p = p2: requires inc(p2, u) == 0
        if !(p2 < k && g.waypoints[p2] == u) {
            for &v in &radj[u] {
                if dist[p2][v] > d + 1 {
                    dist[p2][v] = d + 1;
                    q.push_back((p2, v));
                }
            }
        }
        // case p = p2 - 1: requires inc(p2 - 1, u) == 1
        if p2 >= 1 && p2 - 1 < k && g.waypoints[p2 - 1] == u {
            for &v in &radj[u] {
                if dist[p2 - 1][v] > d + 1 {
                    dist[p2 - 1][v] = d + 1;
                    q.push_back((p2 - 1, v));
                }
            }
        }
    }
    dist
}

/// Every rewrite that is legal in the string `s` under the instance's rule set, as
/// `(rule, position, resulting string)`. Public wrapper over the reference enumerator.
pub fn seq_rewrites_pub(q: &SeqInst, s: &[u8]) -> Vec<(usize, usize, Vec<u8>)> {
    seq_rewrites(q, s)
}

/// The phase reached by moving to `v` from `phase`.
fn next_phase_graph(g: &GraphInst, phase: usize, v: usize) -> usize {
    phase + if phase < g.waypoints.len() && g.waypoints[phase] == v {
        1
    } else {
        0
    }
}

/// The bounded reachable state graph of a sequence instance.
struct SeqTable {
    index: super::fast::FnvMap<(Vec<u8>, usize), usize>,
    succ: Vec<Vec<(usize, usize, usize)>>,
    dist: Vec<u32>,
    overflow: bool,
}

fn seq_rewrites(q: &SeqInst, s: &[u8]) -> Vec<(usize, usize, Vec<u8>)> {
    let mut out = Vec::new();
    for (r, (l, rhs)) in q.rules.iter().enumerate() {
        if l.len() > s.len() {
            continue;
        }
        for i in 0..=s.len() - l.len() {
            if s[i..i + l.len()] != l[..] {
                continue;
            }
            let nl = s.len() - l.len() + rhs.len();
            if nl > MAX_SEQ_LEN {
                continue;
            }
            let mut ns: Vec<u8> = Vec::with_capacity(nl);
            ns.extend_from_slice(&s[..i]);
            ns.extend_from_slice(rhs);
            ns.extend_from_slice(&s[i + l.len()..]);
            out.push((r, i, ns));
        }
    }
    out
}

fn seq_phase(q: &SeqInst, phase: usize, s: &[u8]) -> usize {
    match &q.via {
        Some(v) if phase == 0 && v[..] == *s => 1,
        _ => phase,
    }
}

impl SeqTable {
    fn build(q: &SeqInst) -> SeqTable {
        let p0 = seq_phase(q, 0, &q.start);
        let mut states: Vec<(Vec<u8>, usize)> = vec![(q.start.clone(), p0)];
        let mut index: super::fast::FnvMap<(Vec<u8>, usize), usize> = super::fast::FnvMap::default();
        index.insert((q.start.clone(), p0), 0);
        let mut succ: Vec<Vec<(usize, usize, usize)>> = vec![Vec::new()];
        let mut overflow = false;
        let mut head = 0usize;
        while head < states.len() {
            let (s, p) = states[head].clone();
            let mut edges = Vec::new();
            for (r, i, ns) in seq_rewrites(q, &s) {
                let np = seq_phase(q, p, &ns);
                let j = match index.get(&(ns.clone(), np)) {
                    Some(&j) => j,
                    None => {
                        if states.len() >= SEQ_CAP {
                            overflow = true;
                            break;
                        }
                        let j = states.len();
                        states.push((ns.clone(), np));
                        succ.push(Vec::new());
                        index.insert((ns, np), j);
                        j
                    }
                };
                edges.push((r, i, j));
            }
            succ[head] = edges;
            head += 1;
            if overflow {
                break;
            }
        }
        let m = states.len();
        let mut radj: Vec<Vec<usize>> = vec![Vec::new(); m];
        for (u, row) in succ.iter().enumerate() {
            for &(_, _, v) in row {
                radj[v].push(u);
            }
        }
        let mut dist = vec![INF; m];
        let mut dq: VecDeque<usize> = VecDeque::new();
        for (i, (s, p)) in states.iter().enumerate() {
            let goal = *s == q.target && (q.via.is_none() || *p == 1);
            if goal {
                dist[i] = 0;
                dq.push_back(i);
            }
        }
        while let Some(v) = dq.pop_front() {
            let d = dist[v];
            for &u in &radj[v] {
                if dist[u] > d + 1 {
                    dist[u] = d + 1;
                    dq.push_back(u);
                }
            }
        }
        SeqTable {
            index,
            succ,
            dist,
            overflow,
        }
    }

    fn index_of(&self, s: &[u8], phase: usize) -> Option<usize> {
        self.index.get(&(s.to_vec(), phase)).copied()
    }
}

/// Exhaustive backtracking with propagation on a colouring state.
fn csp_search(c: &CspInst, nb: &[Vec<usize>], assign: &[i32], domains: &[u32]) -> bool {
    let mut pick: Option<usize> = None;
    let mut best = u32::MAX;
    for x in 0..c.n {
        if assign[x] < 0 {
            let pc = domains[x].count_ones();
            if pc == 0 {
                return false;
            }
            if pc < best {
                best = pc;
                pick = Some(x);
            }
        }
    }
    let x = match pick {
        None => return true,
        Some(x) => x,
    };
    for col in 0..c.k {
        if (domains[x] >> col) & 1 == 0 {
            continue;
        }
        let mut a2 = assign.to_vec();
        let mut d2 = domains.to_vec();
        a2[x] = col as i32;
        d2[x] = 1u32 << col;
        let mut ok = true;
        for &y in &nb[x] {
            if a2[y] < 0 {
                d2[y] &= !(1u32 << col);
                if d2[y] == 0 {
                    ok = false;
                    break;
                }
            } else if a2[y] == col as i32 {
                ok = false;
                break;
            }
        }
        if ok && csp_search(c, nb, &a2, &d2) {
            return true;
        }
    }
    false
}

/// The exact reference for one instance.
///
/// * graph tasks — breadth-first search over the `(node, phase)` product;
/// * sequence task — breadth-first search over the bounded string space (all strings
///   reachable from the start without exceeding [`MAX_SEQ_LEN`]), then a reverse BFS
///   from the goal for the distance-to-goal;
/// * colouring task — exhaustive backtracking with propagation and a minimum-remaining-
///   values variable order.
pub struct Oracle {
    /// The instance the oracle belongs to.
    pub inst: Instance,
    gdist: Vec<Vec<u32>>,
    seq: Option<SeqTable>,
    csp_memo: RefCell<super::fast::FnvMap<(Vec<i32>, Vec<u32>), bool>>,
}

impl Oracle {
    /// Build the exact reference for an instance.
    pub fn build(inst: &Instance) -> Oracle {
        let gdist = match &inst.payload {
            Payload::Graph(g) => graph_dist(g),
            _ => Vec::new(),
        };
        let seq = match &inst.payload {
            Payload::Seq(q) => Some(SeqTable::build(q)),
            _ => None,
        };
        Oracle {
            inst: inst.clone(),
            gdist,
            seq,
            csp_memo: RefCell::new(super::fast::FnvMap::default()),
        }
    }

    /// Whether the bounded sequence search hit its state cap.
    pub fn seq_overflow(&self) -> bool {
        self.seq.as_ref().map(|t| t.overflow).unwrap_or(false)
    }

    /// Distance to the goal, or [`INF`] when the goal is unreachable.
    pub fn dist(&self, st: &State) -> u32 {
        match (&self.inst.payload, st) {
            (Payload::Graph(_), State::Graph(s)) => {
                let cur = match s.path.last() {
                    Some(&c) => c,
                    None => return INF,
                };
                self.gdist[s.phase][cur]
            }
            (Payload::Seq(_), State::Seq(s)) => match &self.seq {
                Some(t) => match t.index_of(&s.s, s.phase) {
                    Some(i) => t.dist[i],
                    None => INF,
                },
                None => INF,
            },
            (Payload::Csp(c), State::Csp(s)) => {
                if is_goal(&self.inst, st) {
                    return 0;
                }
                let key = (s.assign.clone(), s.domains.clone());
                if let Some(&b) = self.csp_memo.borrow().get(&key) {
                    return if b { 1 } else { INF };
                }
                let nb = csp_neighbours(c);
                let ok = csp_search(c, &nb, &s.assign, &s.domains);
                self.csp_memo.borrow_mut().insert(key, ok);
                if ok {
                    1
                } else {
                    INF
                }
            }
            _ => INF,
        }
    }

    /// Whether the goal is still reachable from the state.
    pub fn solvable(&self, st: &State) -> bool {
        self.dist(st) < INF
    }

    /// The set of **acceptable** operations in a state — the set-valued target used for
    /// imitation, and the definition of "optimal" for each task.
    ///
    /// * goal state — `[stop]`;
    /// * `shortest` — operations that reduce the BFS distance by one;
    /// * `reach` — operations that keep the goal reachable;
    /// * `seq` — operations that keep the target reachable;
    /// * `csp` — legal assignments that leave the instance solvable.
    pub fn acceptable(&self, st: &State) -> Vec<Action> {
        if is_goal(&self.inst, st) {
            return vec![Action::Stop];
        }
        let mut out = Vec::new();
        match (&self.inst.payload, st) {
            (Payload::Graph(g), State::Graph(s)) => {
                let cur = match s.path.last() {
                    Some(&c) => c,
                    None => return out,
                };
                let d = self.gdist[s.phase][cur];
                for &v in &g.adj[cur] {
                    let p2 = next_phase_graph(g, s.phase, v);
                    let dv = self.gdist[p2][v];
                    let ok = if self.inst.task == Task::Shortest {
                        d < INF && dv + 1 == d
                    } else {
                        dv < INF
                    };
                    if ok {
                        out.push(Action::Goto(v));
                    }
                }
            }
            (Payload::Seq(_), State::Seq(s)) => {
                if let Some(t) = &self.seq {
                    if let Some(i) = t.index_of(&s.s, s.phase) {
                        for &(r, pos, j) in &t.succ[i] {
                            if t.dist[j] < INF {
                                out.push(Action::Rewrite(r, pos));
                            }
                        }
                    }
                }
            }
            (Payload::Csp(c), State::Csp(s)) => {
                let nb = csp_neighbours(c);
                for x in 0..c.n {
                    if s.assign[x] >= 0 {
                        continue;
                    }
                    for col in 0..c.k {
                        let a = Action::Assign(x, col);
                        if !is_legal(&self.inst, st, a) {
                            continue;
                        }
                        let mut a2 = s.assign.clone();
                        let mut d2 = s.domains.clone();
                        a2[x] = col as i32;
                        d2[x] = 1u32 << col;
                        for &y in &nb[x] {
                            if a2[y] < 0 {
                                d2[y] &= !(1u32 << col);
                            }
                        }
                        if csp_search(c, &nb, &a2, &d2) {
                            out.push(a);
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    /// The distance of the successor state after an acceptable operation (used to pick a
    /// deterministic action on an optimal path).
    fn succ_dist(&self, st: &State, a: Action) -> u32 {
        match apply(&self.inst, st, a) {
            Ok(ns) => self.dist(&ns),
            Err(_) => INF,
        }
    }

    /// A deterministic exact policy: at every step the acceptable operation whose
    /// successor is closest to the goal (ties broken by the action order).
    pub fn trace(&self) -> Option<Vec<Action>> {
        let mut st = initial_state(&self.inst);
        let mut out = Vec::new();
        let cap = self.inst.budget + 4;
        for _ in 0..cap {
            let acc = self.acceptable(&st);
            if acc.is_empty() {
                return None;
            }
            let mut best = acc[0];
            let mut bd = self.succ_dist(&st, acc[0]);
            for &a in &acc[1..] {
                let d = self.succ_dist(&st, a);
                if d < bd {
                    bd = d;
                    best = a;
                }
            }
            out.push(best);
            if best == Action::Stop {
                return Some(out);
            }
            st = apply(&self.inst, &st, best).ok()?;
        }
        None
    }
}

// ---------------------------------------------------------------------------------
// a small FNV-1a hash, used for the instance fingerprints
// ---------------------------------------------------------------------------------

/// FNV-1a over a string.
pub fn fnv1a(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
