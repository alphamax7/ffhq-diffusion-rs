//! R2-01 — exact rational expression trees.
//!
//! A versioned typed AST ([`Expr`]), a public state with opaque node handles
//! ([`State`]), the local reduction action set ([`Action`]), the production executor, a
//! deterministic reference order, an independently written heuristic order, and a
//! **separately implemented checker** ([`check`]) with its own fraction arithmetic and
//! its own tree code — it never calls the executor, the candidate enumerator, the
//! reference policy or the evaluator below.
//!
//! Schema (version [`SCHEMA_VERSION`]):
//!
//! * the AST is `Const(Rational) | Neg | Add | Sub | Mul | Div`; every operator is exact
//!   over the reduced rationals of `reasoning::rational`, and a division by zero is an
//!   error, never a value;
//! * a [`State`] is a list of [`Node`]s sorted by id plus a root id; ids are opaque
//!   handles (the generator assigns a random permutation, so an id never encodes a
//!   position, a depth or a value); the node list is exactly the set of nodes reachable
//!   from the root, each visited once (a tree);
//! * actions: [`Action::ReduceNode`] replaces one operator node whose immediate children
//!   are constants by that constant — only that node changes, ancestors and siblings are
//!   left alone — and [`Action::Stop`] is legal only when the root is a constant.

use std::collections::BTreeSet;

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

/// Version of the expression schema (AST, state, actions, serialization).
pub const SCHEMA_VERSION: u32 = 1;

/// The id-free expression AST.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Expr {
    /// A rational constant.
    Const(Rational),
    /// Unary negation.
    Neg(Box<Expr>),
    /// Addition.
    Add(Box<Expr>, Box<Expr>),
    /// Subtraction.
    Sub(Box<Expr>, Box<Expr>),
    /// Multiplication.
    Mul(Box<Expr>, Box<Expr>),
    /// Division (the divisor must be nonzero).
    Div(Box<Expr>, Box<Expr>),
}

impl Expr {
    /// The canonical text form: `(const 1/2)`, `(neg (const 3))`, `(add (const 1) (const 2))`.
    pub fn to_text(&self) -> String {
        match self {
            Expr::Const(c) => format!("(const {})", c.to_text()),
            Expr::Neg(a) => format!("(neg {})", a.to_text()),
            Expr::Add(a, b) => format!("(add {} {})", a.to_text(), b.to_text()),
            Expr::Sub(a, b) => format!("(sub {} {})", a.to_text(), b.to_text()),
            Expr::Mul(a, b) => format!("(mul {} {})", a.to_text(), b.to_text()),
            Expr::Div(a, b) => format!("(div {} {})", a.to_text(), b.to_text()),
        }
    }

    /// Parse the canonical text form. Malformed text is `Error::Format`.
    pub fn parse(text: &str) -> Result<Expr> {
        let toks = tokenize(text)?;
        let mut pos = 0usize;
        let e = parse_expr(&toks, &mut pos)?;
        if pos != toks.len() {
            return Err(Error::Format(format!("expression: trailing input in {text:?}")));
        }
        Ok(e)
    }

    /// The exact value, or an error on a division by zero or an overflow.
    pub fn eval(&self) -> Result<Rational> {
        match self {
            Expr::Const(c) => Ok(*c),
            Expr::Neg(a) => a.eval()?.mul(Rational::from_int(-1)),
            Expr::Add(a, b) => a.eval()?.add(b.eval()?),
            Expr::Sub(a, b) => a.eval()?.sub(b.eval()?),
            Expr::Mul(a, b) => a.eval()?.mul(b.eval()?),
            Expr::Div(a, b) => {
                let d = b.eval()?;
                if d == Rational::from_int(0) {
                    return Err(Error::State("expression: division by zero".into()));
                }
                a.eval()?.div(d)
            }
        }
    }

    /// Tree depth (a constant has depth 0).
    pub fn depth(&self) -> usize {
        match self {
            Expr::Const(_) => 0,
            Expr::Neg(a) => 1 + a.depth(),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                1 + a.depth().max(b.depth())
            }
        }
    }

    /// Number of nodes.
    pub fn size(&self) -> usize {
        match self {
            Expr::Const(_) => 1,
            Expr::Neg(a) => 1 + a.size(),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                1 + a.size() + b.size()
            }
        }
    }

    /// Number of operator nodes (the number of reductions a complete trace takes).
    pub fn operators(&self) -> usize {
        match self {
            Expr::Const(_) => 0,
            Expr::Neg(a) => 1 + a.operators(),
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                1 + a.operators() + b.operators()
            }
        }
    }

    /// The commutative-normal form: the two operands of `add`/`mul` are sorted by their
    /// canonical text, recursively. Two presentations that differ only by the operand
    /// order of `+` and `*` share this text.
    pub fn canonical_text(&self) -> String {
        match self {
            Expr::Const(c) => format!("(const {})", c.to_text()),
            Expr::Neg(a) => format!("(neg {})", a.canonical_text()),
            Expr::Add(a, b) | Expr::Mul(a, b) => {
                let (x, y) = (a.canonical_text(), b.canonical_text());
                let name = if let Expr::Add(_, _) = self { "add" } else { "mul" };
                if x <= y {
                    format!("({name} {x} {y})")
                } else {
                    format!("({name} {y} {x})")
                }
            }
            Expr::Sub(a, b) => format!("(sub {} {})", a.canonical_text(), b.canonical_text()),
            Expr::Div(a, b) => format!("(div {} {})", a.canonical_text(), b.canonical_text()),
        }
    }

    /// The shape fingerprint: the tree shape with operator labels, no constants.
    pub fn structural_fp(&self) -> String {
        match self {
            Expr::Const(_) => "c".to_string(),
            Expr::Neg(a) => format!("neg({})", a.structural_fp()),
            Expr::Add(a, b) => format!("add({},{})", a.structural_fp(), b.structural_fp()),
            Expr::Sub(a, b) => format!("sub({},{})", a.structural_fp(), b.structural_fp()),
            Expr::Mul(a, b) => format!("mul({},{})", a.structural_fp(), b.structural_fp()),
            Expr::Div(a, b) => format!("div({},{})", a.structural_fp(), b.structural_fp()),
        }
    }

    /// Every `(parent operator, child operator)` pair that occurs in the tree.
    pub fn op_pairs(&self) -> BTreeSet<(u8, u8)> {
        let mut out = BTreeSet::new();
        self.collect_pairs(&mut out);
        out
    }

    fn collect_pairs(&self, out: &mut BTreeSet<(u8, u8)>) {
        let tag = |e: &Expr| -> Option<u8> {
            match e {
                Expr::Const(_) => None,
                Expr::Neg(_) => Some(0),
                Expr::Add(_, _) => Some(1),
                Expr::Sub(_, _) => Some(2),
                Expr::Mul(_, _) => Some(3),
                Expr::Div(_, _) => Some(4),
            }
        };
        let me = tag(self);
        match self {
            Expr::Const(_) => {}
            Expr::Neg(a) => {
                if let (Some(p), Some(c)) = (me, tag(a)) {
                    out.insert((p, c));
                }
                a.collect_pairs(out);
            }
            Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
                for ch in [a, b] {
                    if let (Some(p), Some(c)) = (me, tag(ch)) {
                        out.insert((p, c));
                    }
                    ch.collect_pairs(out);
                }
            }
        }
    }
}

fn tokenize(text: &str) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in text.chars() {
        match ch {
            '(' | ')' => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
                out.push(ch.to_string());
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    Ok(out)
}

fn parse_expr(toks: &[String], pos: &mut usize) -> Result<Expr> {
    if *pos >= toks.len() {
        return Err(Error::Format("expression: unexpected end of input".into()));
    }
    if toks[*pos] != "(" {
        return Err(Error::Format(format!(
            "expression: expected '(' at token {}",
            toks[*pos]
        )));
    }
    *pos += 1;
    if *pos >= toks.len() {
        return Err(Error::Format("expression: missing operator".into()));
    }
    let op = toks[*pos].clone();
    *pos += 1;
    let e = match op.as_str() {
        "const" => {
            let tok = toks
                .get(*pos)
                .ok_or_else(|| Error::Format("expression: missing constant".into()))?;
            *pos += 1;
            let v = parse_rational(tok)?;
            Expr::Const(v)
        }
        "neg" => Expr::Neg(Box::new(parse_expr(toks, pos)?)),
        "add" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Expr::Add(Box::new(a), Box::new(b))
        }
        "sub" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Expr::Sub(Box::new(a), Box::new(b))
        }
        "mul" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Expr::Mul(Box::new(a), Box::new(b))
        }
        "div" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Expr::Div(Box::new(a), Box::new(b))
        }
        other => {
            return Err(Error::Format(format!("expression: unknown operator {other:?}")));
        }
    };
    if toks.get(*pos).map(|s| s.as_str()) != Some(")") {
        return Err(Error::Format("expression: expected ')'".into()));
    }
    *pos += 1;
    Ok(e)
}

fn parse_rational(tok: &str) -> Result<Rational> {
    let (n, d) = match tok.split_once('/') {
        Some((a, b)) => (a, b),
        None => (tok, "1"),
    };
    let n: i64 = n
        .parse()
        .map_err(|_| Error::Format(format!("expression: bad constant {tok:?}")))?;
    let d: i64 = d
        .parse()
        .map_err(|_| Error::Format(format!("expression: bad constant {tok:?}")))?;
    Rational::new(n, d)
}

// ---- public state with opaque node handles -------------------------------------------

/// The kind of a node.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum NodeKind {
    /// A rational constant.
    Const(Rational),
    /// Unary negation.
    Neg,
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
}

/// One node of the public tree: opaque id, kind, child ids (0, 1 or 2).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Node {
    /// Opaque handle; the generator assigns a random permutation.
    pub id: u32,
    /// The node kind.
    pub kind: NodeKind,
    /// Child ids in operand order.
    pub args: Vec<u32>,
}

/// The public state: the node list (sorted by id) and the root id.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct State {
    /// Every node reachable from the root, exactly once, sorted by id.
    pub nodes: Vec<Node>,
    /// The root id.
    pub root: u32,
}

/// The typed action set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Reduce the operator node `id` (its immediate children must be constants).
    ReduceNode {
        /// The node handle.
        id: u32,
    },
    /// Stop: legal only when the root is a constant.
    Stop,
}

impl State {
    /// The node with `id`.
    pub fn node(&self, id: u32) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }

    /// True when the root is a single rational constant.
    pub fn is_const_root(&self) -> bool {
        match self.node(self.root) {
            Some(n) => matches!(n.kind, NodeKind::Const(_)),
            None => false,
        }
    }

    /// Structural validation: ids strictly increasing, the root present, every node
    /// reachable from the root exactly once, arity matching the kind.
    pub fn validate(&self) -> Result<()> {
        let mut prev: Option<u32> = None;
        for n in &self.nodes {
            if let Some(p) = prev {
                if n.id <= p {
                    return Err(Error::Format("state: node ids are not strictly increasing".into()));
                }
            }
            prev = Some(n.id);
            let want = match n.kind {
                NodeKind::Const(_) => 0,
                NodeKind::Neg => 1,
                _ => 2,
            };
            if n.args.len() != want {
                return Err(Error::Format(format!(
                    "state: node {} has {} children, expected {want}",
                    n.id,
                    n.args.len()
                )));
            }
        }
        if self.node(self.root).is_none() {
            return Err(Error::Format("state: the root id is not a node".into()));
        }
        let mut seen: BTreeSet<u32> = BTreeSet::new();
        let mut stack = vec![self.root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                return Err(Error::Format(format!("state: node {id} is reached twice")));
            }
            let n = self
                .node(id)
                .ok_or_else(|| Error::Format(format!("state: missing node {id}")))?;
            for a in &n.args {
                stack.push(*a);
            }
        }
        if seen.len() != self.nodes.len() {
            return Err(Error::Format("state: unreachable nodes are stored".into()));
        }
        Ok(())
    }

    /// The exact value of the subtree at `id`.
    pub fn value_at(&self, id: u32) -> Result<Rational> {
        let n = self
            .node(id)
            .ok_or_else(|| Error::State(format!("state: unknown node {id}")))?;
        match n.kind {
            NodeKind::Const(c) => Ok(c),
            NodeKind::Neg => self.value_at(n.args[0])?.mul(Rational::from_int(-1)),
            NodeKind::Add => self.value_at(n.args[0])?.add(self.value_at(n.args[1])?),
            NodeKind::Sub => self.value_at(n.args[0])?.sub(self.value_at(n.args[1])?),
            NodeKind::Mul => self.value_at(n.args[0])?.mul(self.value_at(n.args[1])?),
            NodeKind::Div => {
                let d = self.value_at(n.args[1])?;
                if d == Rational::from_int(0) {
                    return Err(Error::State("state: division by zero".into()));
                }
                self.value_at(n.args[0])?.div(d)
            }
        }
    }

    /// The exact value of the whole expression (the root).
    pub fn value(&self) -> Result<Rational> {
        self.value_at(self.root)
    }

    /// The canonical text form, with the opaque handles shown: `(add@3 (const@1 1/2) ...)`.
    pub fn to_text(&self) -> String {
        fn go(state: &State, id: u32) -> String {
            match state.node(id) {
                None => format!("(missing@{id})"),
                Some(n) => match &n.kind {
                    NodeKind::Const(c) => format!("(const@{id} {})", c.to_text()),
                    NodeKind::Neg => format!("(neg@{id} {})", go(state, n.args[0])),
                    NodeKind::Add => {
                        format!("(add@{id} {} {})", go(state, n.args[0]), go(state, n.args[1]))
                    }
                    NodeKind::Sub => {
                        format!("(sub@{id} {} {})", go(state, n.args[0]), go(state, n.args[1]))
                    }
                    NodeKind::Mul => {
                        format!("(mul@{id} {} {})", go(state, n.args[0]), go(state, n.args[1]))
                    }
                    NodeKind::Div => {
                        format!("(div@{id} {} {})", go(state, n.args[0]), go(state, n.args[1]))
                    }
                },
            }
        }
        go(self, self.root)
    }

    /// The id-free expression of the state (drops the handles).
    pub fn to_expr(&self) -> Result<Expr> {
        fn go(state: &State, id: u32) -> Result<Expr> {
            let n = state
                .node(id)
                .ok_or_else(|| Error::Format(format!("state: missing node {id}")))?;
            Ok(match &n.kind {
                NodeKind::Const(c) => Expr::Const(*c),
                NodeKind::Neg => Expr::Neg(Box::new(go(state, n.args[0])?)),
                NodeKind::Add => Expr::Add(Box::new(go(state, n.args[0])?), Box::new(go(state, n.args[1])?)),
                NodeKind::Sub => Expr::Sub(Box::new(go(state, n.args[0])?), Box::new(go(state, n.args[1])?)),
                NodeKind::Mul => Expr::Mul(Box::new(go(state, n.args[0])?), Box::new(go(state, n.args[1])?)),
                NodeKind::Div => Expr::Div(Box::new(go(state, n.args[0])?), Box::new(go(state, n.args[1])?)),
            })
        }
        go(self, self.root)
    }
}

/// Build a state from an expression, assigning the ids in `ids` in pre-order (the
/// generator passes a random permutation, so an id encodes no position).
pub fn state_from_expr(e: &Expr, ids: &[u32]) -> Result<State> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut next = 0usize;
    fn go(e: &Expr, ids: &[u32], next: &mut usize, nodes: &mut Vec<Node>) -> Result<u32> {
        let id = *ids
            .get(*next)
            .ok_or_else(|| Error::Format("state: not enough ids".into()))?;
        *next += 1;
        let (kind, args) = match e {
            Expr::Const(c) => (NodeKind::Const(*c), Vec::new()),
            Expr::Neg(a) => {
                let c = go(a, ids, next, nodes)?;
                (NodeKind::Neg, vec![c])
            }
            Expr::Add(a, b) => {
                let l = go(a, ids, next, nodes)?;
                let r = go(b, ids, next, nodes)?;
                (NodeKind::Add, vec![l, r])
            }
            Expr::Sub(a, b) => {
                let l = go(a, ids, next, nodes)?;
                let r = go(b, ids, next, nodes)?;
                (NodeKind::Sub, vec![l, r])
            }
            Expr::Mul(a, b) => {
                let l = go(a, ids, next, nodes)?;
                let r = go(b, ids, next, nodes)?;
                (NodeKind::Mul, vec![l, r])
            }
            Expr::Div(a, b) => {
                let l = go(a, ids, next, nodes)?;
                let r = go(b, ids, next, nodes)?;
                (NodeKind::Div, vec![l, r])
            }
        };
        nodes.push(Node { id, kind, args });
        Ok(id)
    }
    let root = go(e, ids, &mut next, &mut nodes)?;
    if next != ids.len() {
        return Err(Error::Format("state: too many ids".into()));
    }
    nodes.sort_unstable_by_key(|n| n.id);
    Ok(State { nodes, root })
}

// ---- candidate enumeration, legality, executor ---------------------------------------

/// Every candidate action of the state in a fixed order: `ReduceNode` for each operator
/// node in id order, then `Stop`. Mechanical: no oracle information.
pub fn candidates(state: &State) -> Vec<Action> {
    let mut out = Vec::new();
    for n in &state.nodes {
        if !matches!(n.kind, NodeKind::Const(_)) {
            out.push(Action::ReduceNode { id: n.id });
        }
    }
    out.push(Action::Stop);
    out
}

/// The constant value of a node, when it is a constant.
fn const_value(state: &State, id: u32) -> Option<Rational> {
    match state.node(id) {
        Some(Node { kind: NodeKind::Const(c), .. }) => Some(*c),
        _ => None,
    }
}

/// The exact value a reduction of `id` produces, or `None` when the node is not
/// reducible (not an operator, a child is not a constant, or the division is by zero).
pub fn reduction_value(state: &State, id: u32) -> Option<Rational> {
    let n = state.node(id)?;
    match &n.kind {
        NodeKind::Const(_) => None,
        NodeKind::Neg => const_value(state, n.args[0])?.mul(Rational::from_int(-1)).ok(),
        NodeKind::Add => {
            let a = const_value(state, n.args[0])?;
            let b = const_value(state, n.args[1])?;
            a.add(b).ok()
        }
        NodeKind::Sub => {
            let a = const_value(state, n.args[0])?;
            let b = const_value(state, n.args[1])?;
            a.sub(b).ok()
        }
        NodeKind::Mul => {
            let a = const_value(state, n.args[0])?;
            let b = const_value(state, n.args[1])?;
            a.mul(b).ok()
        }
        NodeKind::Div => {
            let a = const_value(state, n.args[0])?;
            let b = const_value(state, n.args[1])?;
            if b == Rational::from_int(0) {
                None
            } else {
                a.div(b).ok()
            }
        }
    }
}

/// Legality, from the public state only.
pub fn is_legal(state: &State, action: &Action) -> bool {
    match *action {
        Action::Stop => state.is_const_root(),
        Action::ReduceNode { id } => reduction_value(state, id).is_some(),
    }
}

/// The production executor: one local reduction, `Error::State` when illegal.
pub fn apply(state: &State, action: &Action) -> Result<State> {
    if !is_legal(state, action) {
        return Err(Error::State(format!(
            "r2 expr: illegal action {action:?} in state {}",
            state.to_text()
        )));
    }
    match *action {
        Action::Stop => Ok(state.clone()),
        Action::ReduceNode { id } => {
            let v = reduction_value(state, id)
                .ok_or_else(|| Error::State("r2 expr: not reducible".into()))?;
            let mut out: Vec<Node> = Vec::new();
            let mut stack = vec![state.root];
            let mut seen: BTreeSet<u32> = BTreeSet::new();
            while let Some(nid) = stack.pop() {
                if !seen.insert(nid) {
                    return Err(Error::State("r2 expr: node reached twice".into()));
                }
                if nid == id {
                    out.push(Node { id, kind: NodeKind::Const(v), args: Vec::new() });
                    continue;
                }
                let n = state
                    .node(nid)
                    .ok_or_else(|| Error::State(format!("r2 expr: missing node {nid}")))?;
                out.push(n.clone());
                for a in &n.args {
                    stack.push(*a);
                }
            }
            out.sort_unstable_by_key(|n| n.id);
            Ok(State { nodes: out, root: state.root })
        }
    }
}

/// The full reference trace from `state` (post-order, left to right) within `budget`.
pub fn reference_trace(state: &State, budget: usize) -> Option<Vec<Action>> {
    let mut cur = state.clone();
    let mut trace = Vec::new();
    for _ in 0..budget {
        let a = reference_next(&cur)?;
        trace.push(a);
        if a == Action::Stop {
            return Some(trace);
        }
        cur = apply(&cur, &a).ok()?;
    }
    None
}

/// The deterministic reference policy: reduce the first reducible node in post-order
/// (children before their parent, left operand before the right one), then `Stop`.
pub fn reference_next(state: &State) -> Option<Action> {
    if state.is_const_root() {
        return Some(Action::Stop);
    }
    fn walk(state: &State, id: u32, order: &mut Vec<u32>) {
        if let Some(n) = state.node(id) {
            for a in &n.args {
                walk(state, *a, order);
            }
            order.push(id);
        }
    }
    let mut order = Vec::new();
    walk(state, state.root, &mut order);
    for id in order {
        if reduction_value(state, id).is_some() {
            return Some(Action::ReduceNode { id });
        }
    }
    None
}

/// The independently written heuristic policy: reduce the **deepest** reducible node,
/// the rightmost one on a tie. It is not the reference policy: it has its own traversal
/// (a level-ordered scan from the root) and its own priority.
pub fn heuristic_next(state: &State) -> Option<Action> {
    if state.is_const_root() {
        return Some(Action::Stop);
    }
    // breadth-first scan: depth of every node, then the rightmost reducible at max depth
    let mut level: Vec<u32> = vec![state.root];
    let mut depth = 0usize;
    let mut best: Option<(usize, u32)> = None; // (depth, id) — the id order is the tie-break
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    while !level.is_empty() {
        let mut next: Vec<u32> = Vec::new();
        for id in level.iter() {
            if !seen.insert(*id) {
                continue;
            }
            if reduction_value(state, *id).is_some() {
                // deepest wins; on a tie the larger id wins (ids are opaque, so the
                // tie-break is a deterministic function of the public state only)
                let better = match best {
                    None => true,
                    Some((bd, bid)) => depth > bd || (depth == bd && *id > bid),
                };
                if better {
                    best = Some((depth, *id));
                }
            }
            if let Some(n) = state.node(*id) {
                for a in &n.args {
                    next.push(*a);
                }
            }
        }
        level = next;
        depth += 1;
    }
    best.map(|(_, id)| Action::ReduceNode { id })
}

// ---- the independent checker ---------------------------------------------------------

/// The independent expression checker: its own `i128` fraction arithmetic, its own tree
/// traversal, its own legality rule and its own successor computation. It never calls
/// the executor, the candidate enumerator, the reference policy or the evaluator above.
pub mod check {
    use super::{Action, Node, NodeKind, State};
    use crate::core::error::{Error, Result};
    use crate::reasoning::rational::Rational;

    /// A reduced fraction used only by the checker.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Frac {
        n: i128,
        d: i128,
    }

    fn gcd(mut a: i128, mut b: i128) -> i128 {
        a = a.abs();
        b = b.abs();
        while b != 0 {
            let t = a % b;
            a = b;
            b = t;
        }
        if a == 0 {
            1
        } else {
            a
        }
    }

    impl Frac {
        fn new(n: i128, d: i128) -> Result<Frac> {
            if d == 0 {
                return Err(Error::State("check: zero denominator".into()));
            }
            let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
            let g = gcd(n, d);
            Ok(Frac { n: n / g, d: d / g })
        }
        fn of(r: Rational) -> Frac {
            Frac { n: r.num() as i128, d: r.den() as i128 }
        }
        fn to_rational(self) -> Result<Rational> {
            let n = i64::try_from(self.n)
                .map_err(|_| Error::Shape("check: numerator does not fit in i64".into()))?;
            let d = i64::try_from(self.d)
                .map_err(|_| Error::Shape("check: denominator does not fit in i64".into()))?;
            Rational::new(n, d)
        }
        fn add(self, o: Frac) -> Result<Frac> {
            Frac::new(self.n * o.d + o.n * self.d, self.d * o.d)
        }
        fn sub(self, o: Frac) -> Result<Frac> {
            Frac::new(self.n * o.d - o.n * self.d, self.d * o.d)
        }
        fn mul(self, o: Frac) -> Result<Frac> {
            Frac::new(self.n * o.n, self.d * o.d)
        }
        fn div(self, o: Frac) -> Result<Frac> {
            if o.n == 0 {
                return Err(Error::State("check: division by zero".into()));
            }
            Frac::new(self.n * o.d, self.d * o.n)
        }
    }

    /// One submitted step: the action and the successor state the policy claims.
    #[derive(Clone, Debug)]
    pub struct Step {
        /// The action taken.
        pub action: Action,
        /// The successor the policy submits.
        pub successor: State,
    }

    /// Validate the state structure (own code, no call into the production schema code).
    pub fn validate(state: &State) -> Result<()> {
        if state.nodes.is_empty() {
            return Err(Error::Format("check: empty state".into()));
        }
        let mut ids: Vec<u32> = Vec::new();
        for n in &state.nodes {
            if ids.contains(&n.id) {
                return Err(Error::Format(format!("check: duplicate node id {}", n.id)));
            }
            ids.push(n.id);
            let want = match n.kind {
                NodeKind::Const(_) => 0,
                NodeKind::Neg => 1,
                NodeKind::Add | NodeKind::Sub | NodeKind::Mul | NodeKind::Div => 2,
            };
            if n.args.len() != want {
                return Err(Error::Format(format!(
                    "check: node {} has {} children, expected {want}",
                    n.id,
                    n.args.len()
                )));
            }
            if let NodeKind::Const(c) = n.kind {
                // re-validate the rational invariants from its text
                let back = Rational::new(c.num(), c.den())?;
                if back.num() != c.num() || back.den() != c.den() || c.den() <= 0 {
                    return Err(Error::Format("check: a constant is not a reduced rational".into()));
                }
            }
        }
        // every node is reachable from the root exactly once
        let mut seen: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        while let Some(id) = stack.pop() {
            if seen.contains(&id) {
                return Err(Error::Format(format!("check: node {id} is reached twice")));
            }
            seen.push(id);
            let n = state
                .nodes
                .iter()
                .find(|n| n.id == id)
                .ok_or_else(|| Error::Format(format!("check: missing node {id}")))?;
            for a in &n.args {
                stack.push(*a);
            }
        }
        if seen.len() != state.nodes.len() {
            return Err(Error::Format("check: unreachable nodes are stored".into()));
        }
        Ok(())
    }

    fn node<'a>(state: &'a State, id: u32) -> Result<&'a Node> {
        state
            .nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| Error::Format(format!("check: missing node {id}")))
    }

    /// The exact value of the subtree at `id`, computed by the checker itself.
    fn value_of(state: &State, id: u32) -> Result<Frac> {
        let n = node(state, id)?;
        match &n.kind {
            NodeKind::Const(c) => Ok(Frac::of(*c)),
            NodeKind::Neg => Ok(Frac::new(0, 1)?.sub(value_of(state, n.args[0])?)?),
            NodeKind::Add => value_of(state, n.args[0])?.add(value_of(state, n.args[1])?),
            NodeKind::Sub => value_of(state, n.args[0])?.sub(value_of(state, n.args[1])?),
            NodeKind::Mul => value_of(state, n.args[0])?.mul(value_of(state, n.args[1])?),
            NodeKind::Div => value_of(state, n.args[0])?.div(value_of(state, n.args[1])?),
        }
    }

    /// The exact value of the whole expression.
    pub fn evaluate(state: &State) -> Result<Rational> {
        validate(state)?;
        value_of(state, state.root)?.to_rational()
    }

    /// The constant value of `id`, when `id` is a constant node.
    fn constant(state: &State, id: u32) -> Result<Frac> {
        match &node(state, id)?.kind {
            NodeKind::Const(c) => Ok(Frac::of(*c)),
            _ => Err(Error::State("check: the child is not a constant".into())),
        }
    }

    /// The value a legal reduction of `id` must produce.
    fn reduced_value(state: &State, id: u32) -> Result<Frac> {
        let n = node(state, id)?;
        match &n.kind {
            NodeKind::Const(_) => Err(Error::State("check: a constant is not reducible".into())),
            NodeKind::Neg => Ok(Frac::new(0, 1)?.sub(constant(state, n.args[0])?)?),
            NodeKind::Add => constant(state, n.args[0])?.add(constant(state, n.args[1])?),
            NodeKind::Sub => constant(state, n.args[0])?.sub(constant(state, n.args[1])?),
            NodeKind::Mul => constant(state, n.args[0])?.mul(constant(state, n.args[1])?),
            NodeKind::Div => constant(state, n.args[0])?.div(constant(state, n.args[1])?),
        }
    }

    /// The successor a legal reduction of `id` must have (own reconstruction).
    fn expected_successor(state: &State, id: u32) -> Result<State> {
        let v = reduced_value(state, id)?;
        let mut out: Vec<Node> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        let mut seen: Vec<u32> = Vec::new();
        while let Some(nid) = stack.pop() {
            if seen.contains(&nid) {
                return Err(Error::Format("check: a node is reached twice".into()));
            }
            seen.push(nid);
            if nid == id {
                out.push(Node { id, kind: NodeKind::Const(v.to_rational()?), args: Vec::new() });
                continue;
            }
            let n = node(state, nid)?;
            out.push(n.clone());
            for a in &n.args {
                stack.push(*a);
            }
        }
        out.sort_by_key(|n| n.id);
        Ok(State { nodes: out, root: state.root })
    }

    fn same_state(a: &State, b: &State) -> bool {
        a.root == b.root && a.nodes == b.nodes
    }

    /// Verify a whole submitted trace against the initial state.
    ///
    /// Checks, independently: the initial structure; every action's legality; the
    /// submitted successor equals the checker's own reconstruction (so only the selected
    /// subtree changed); exact value preservation at every step; the action budget; no
    /// action after `Stop`; `Stop` only at a constant root; and the terminal value equals
    /// the value of the original expression.
    pub fn verify_trace(initial: &State, steps: &[Step], budget: usize) -> Result<Rational> {
        validate(initial)?;
        let original = value_of(initial, initial.root)?;
        let mut cur = initial.clone();
        let mut stopped = false;
        for (i, step) in steps.iter().enumerate() {
            if i >= budget {
                return Err(Error::State("check: the trace exceeds the action budget".into()));
            }
            if stopped {
                return Err(Error::State("check: an action follows Stop".into()));
            }
            match step.action {
                Action::Stop => {
                    if !matches!(node(&cur, cur.root)?.kind, NodeKind::Const(_)) {
                        return Err(Error::State("check: Stop before the root is a constant".into()));
                    }
                    if !same_state(&cur, &step.successor) {
                        return Err(Error::State("check: Stop changed the state".into()));
                    }
                    let terminal = value_of(&cur, cur.root)?.to_rational()?;
                    if terminal != original.to_rational()? {
                        return Err(Error::State("check: the terminal value is not the expression's value".into()));
                    }
                    stopped = true;
                }
                Action::ReduceNode { id } => {
                    let expected = expected_successor(&cur, id)?;
                    if !same_state(&expected, &step.successor) {
                        return Err(Error::State(format!(
                            "check: the submitted successor after reducing {id} is not the local reduction"
                        )));
                    }
                    let before = value_of(&cur, cur.root)?;
                    let after = value_of(&expected, expected.root)?;
                    if before != after {
                        return Err(Error::State("check: the reduction changed the value".into()));
                    }
                    cur = expected;
                }
            }
        }
        if !stopped {
            return Err(Error::State("check: the trace does not end with Stop".into()));
        }
        let terminal = value_of(&cur, cur.root)?.to_rational()?;
        if terminal != original.to_rational()? {
            return Err(Error::State("check: the terminal value differs from the original value".into()));
        }
        Ok(terminal)
    }
}
