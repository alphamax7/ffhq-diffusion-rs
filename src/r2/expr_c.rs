//! R2-01C — state-dependent constrained expression reduction (schema version 3).
//!
//! The R2-01B environment made every legal reduction equally good, so a constant
//! preference for `ReduceNode` solved it. R2-01C adds a **resource budget** and a
//! **state-dependent price** for each action, so the useful action depends on the tree
//! and on the budget left.
//!
//! * The tree, its exact evaluation, the candidate order (hash of opaque id and action
//!   kind) and the structural legality rules are the R2-01B ones (`expr_b`).
//! * Every action has a price:
//!   - `ReduceNode(id)`: `op_cost(kind) * (1 + operators in the whole tree)`, where
//!     `op_cost` is Neg 1, Add 2, Sub 3, Mul 5, Div 7. The price grows with how much of
//!     the tree is still unreduced, so the cheap operators must be done first;
//!   - `SwapCommutativeChildren(id)`: 1 (it never helps: it changes neither the value nor
//!     the operator count, it only spends budget);
//!   - `Stop`: 0.
//! * An action is **legal** when it is structurally legal and its price is at most the
//!   budget left. Applying it subtracts the price.
//! * **Goal**: a constant root followed by `Stop` (cost 0) with the budget never negative.
//!
//! Because a reduction of a node with a large sibling subtree is expensive *now* and cheap
//! *after* the sibling has been reduced, the cheapest order depends on the tree, not only
//! on the action kind. `optimal_cost` is the exact minimum total price (memoised search
//! over the reduction states); `target_actions` is the set of legal actions that keep a
//! successful completion within the budget left.
//!
//! The independent checker ([`check_c`]) has its own `i128` fractions, its own traversal,
//! its own price table, its own budget accounting and its own goal test; it never calls
//! the executor, the candidate enumerator, the policies or `optimal_cost`.

use std::collections::HashMap;

use crate::core::error::{Error, Result};

use super::expr::{NodeKind, State};
use super::expr_b::{self, ActionB};

/// Version of the R2-01C schema.
pub const SCHEMA_VERSION_C: u32 = 3;

/// A public state of the constrained task: the tree and the budget left.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct StateC {
    /// The expression tree (R2-01B state).
    pub tree: State,
    /// The budget still available.
    pub left: i64,
}

/// The price of reducing an operator of this kind.
pub fn op_cost(kind: &NodeKind) -> i64 {
    match kind {
        NodeKind::Const(_) => 0,
        NodeKind::Neg => 1,
        NodeKind::Add => 2,
        NodeKind::Sub => 3,
        NodeKind::Mul => 5,
        NodeKind::Div => 7,
    }
}

/// Number of operator nodes in the whole tree.
pub fn ops(state: &State) -> i64 {
    state.nodes.iter().filter(|n| !matches!(n.kind, NodeKind::Const(_))).count() as i64
}

fn parent_of(state: &State, id: u32) -> Option<(u32, usize)> {
    for n in state.nodes.iter() {
        for (i, a) in n.args.iter().enumerate() {
            if *a == id {
                return Some((n.id, i));
            }
        }
    }
    None
}

/// Number of operator nodes in the sibling subtree of `id` (0 for the root or a `Neg`
/// child).
pub fn sibling_ops(state: &State, id: u32) -> i64 {
    let (pid, idx) = match parent_of(state, id) {
        Some(x) => x,
        None => return 0,
    };
    let p = match state.node(pid) {
        Some(p) => p,
        None => return 0,
    };
    if p.args.len() < 2 {
        return 0; // Neg: no sibling
    }
    let sib = p.args[1 - idx];
    fn count(state: &State, id: u32) -> i64 {
        match state.node(id) {
            None => 0,
            Some(n) => {
                let here = if matches!(n.kind, NodeKind::Const(_)) { 0 } else { 1 };
                here + n.args.iter().map(|a| count(state, *a)).sum::<i64>()
            }
        }
    }
    count(state, sib)
}

/// The price of an action in a tree.
pub fn cost_of(state: &State, a: &ActionB) -> i64 {
    match *a {
        ActionB::Stop => 0,
        ActionB::SwapCommutativeChildren { .. } => 1,
        ActionB::ReduceNode { id } => match state.node(id) {
            Some(n) => op_cost(&n.kind) * (1 + ops(state)),
            None => i64::MAX,
        },
    }
}

/// Legality: structurally legal and affordable with the budget left.
pub fn is_legal_c(s: &StateC, a: &ActionB) -> bool {
    expr_b::is_legal_b(&s.tree, a) && cost_of(&s.tree, a) <= s.left
}

/// Every candidate action in the R2-01B order.
pub fn candidates_c(s: &StateC) -> Vec<ActionB> {
    expr_b::candidates_b(&s.tree)
}

/// The executor: checks legality, applies the transition and subtracts the price.
pub fn apply_c(s: &StateC, a: &ActionB) -> Result<StateC> {
    if !is_legal_c(s, a) {
        return Err(Error::State(format!(
            "r2 expr-c: illegal action {a:?} with budget {} in state {}",
            s.left,
            s.tree.to_text()
        )));
    }
    let c = cost_of(&s.tree, a);
    let next = expr_b::apply_b(&s.tree, a)?;
    Ok(StateC { tree: next, left: s.left - c })
}

/// The exact minimum total price to reduce a tree to a constant (swaps never help, so
/// they are not searched). Memoised over the reachable reduction states.
pub fn optimal_cost(tree: &State) -> i64 {
    let mut memo: HashMap<String, i64> = HashMap::new();
    opt(tree, &mut memo)
}

fn opt(tree: &State, memo: &mut HashMap<String, i64>) -> i64 {
    if tree.is_const_root() {
        return 0;
    }
    let key = tree.to_text();
    if let Some(v) = memo.get(&key) {
        return *v;
    }
    let mut best = i64::MAX;
    for a in expr_b::candidates_b(tree) {
        if !matches!(a, ActionB::ReduceNode { .. }) {
            continue;
        }
        if !expr_b::is_legal_b(tree, &a) {
            continue;
        }
        let c = cost_of(tree, &a);
        if let Ok(next) = expr_b::apply_b(tree, &a) {
            let sub = opt(&next, memo);
            if sub < i64::MAX && c + sub < best {
                best = c + sub;
            }
        }
    }
    memo.insert(key, best);
    best
}

/// The set-valued target: every legal action whose price plus the optimal cost of the
/// successor fits in the budget left. At a constant root the target is `{Stop}`.
pub fn target_actions(s: &StateC) -> Vec<ActionB> {
    if s.tree.is_const_root() {
        return vec![ActionB::Stop];
    }
    let mut out = Vec::new();
    for a in candidates_c(s) {
        if !is_legal_c(s, &a) {
            continue;
        }
        // only a reduction can be a target: a swap costs budget and never makes progress
        if !matches!(a, ActionB::ReduceNode { .. }) {
            continue;
        }
        if let Ok(next) = apply_c(s, &a) {
            let rest = optimal_cost(&next.tree);
            if rest < i64::MAX && next.left >= rest {
                out.push(a);
            }
        }
    }
    out
}

/// The reference planner: the first target action in candidate order (an exact-cost
/// planner; the upper bound).
pub fn reference_c(s: &StateC) -> Option<ActionB> {
    target_actions(s).into_iter().next()
}

/// The independent hand-designed heuristic: the cheapest legal action (ties: first in
/// candidate order), `Stop` at a constant root. It ignores the lookahead.
pub fn heuristic_c(s: &StateC) -> Option<ActionB> {
    if s.tree.is_const_root() {
        return Some(ActionB::Stop);
    }
    let mut best: Option<(i64, ActionB)> = None;
    for a in candidates_c(s) {
        if !is_legal_c(s, &a) {
            continue;
        }
        if !matches!(a, ActionB::ReduceNode { .. }) {
            continue; // the heuristic never swaps
        }
        let c = cost_of(&s.tree, &a);
        let better = match best {
            None => true,
            Some((bc, _)) => c < bc,
        };
        if better {
            best = Some((c, a));
        }
    }
    best.map(|(_, a)| a)
}

/// The first legal action in candidate order (the "first-legal" baseline).
pub fn first_legal_c(s: &StateC) -> Option<ActionB> {
    candidates_c(s).into_iter().find(|a| is_legal_c(s, a))
}

/// A constant action-type preference: prefer any reduction, else any swap, else `Stop`
/// (the "prefer-reduce" baseline that solved R2-01B).
pub fn prefer_reduce_c(s: &StateC) -> Option<ActionB> {
    let legal: Vec<ActionB> = candidates_c(s).into_iter().filter(|a| is_legal_c(s, a)).collect();
    if legal.is_empty() {
        return None;
    }
    if let Some(a) = legal.iter().find(|a| matches!(a, ActionB::ReduceNode { .. })) {
        return Some(*a);
    }
    if let Some(a) = legal.iter().find(|a| matches!(a, ActionB::SwapCommutativeChildren { .. })) {
        return Some(*a);
    }
    Some(ActionB::Stop)
}

// ---- the independent checker ----------------------------------------------------------

/// Independent verification for the constrained task.
pub mod check_c {
    use super::ActionB;
    use crate::core::error::{Error, Result};
    use crate::reasoning::rational::Rational;
    use crate::r2::expr::{Node, NodeKind, State};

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
                return Err(Error::State("check-c: zero denominator".into()));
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
                .map_err(|_| Error::Shape("check-c: numerator does not fit in i64".into()))?;
            let d = i64::try_from(self.d)
                .map_err(|_| Error::Shape("check-c: denominator does not fit in i64".into()))?;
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
                return Err(Error::State("check-c: division by zero".into()));
            }
            Frac::new(self.n * o.d, self.d * o.n)
        }
    }

    /// One submitted step: the action, the successor and the budget the policy claims.
    #[derive(Clone, Debug)]
    pub struct Step {
        /// The action taken.
        pub action: ActionB,
        /// The successor tree the policy submits.
        pub successor: State,
        /// The budget the policy claims is left after the action.
        pub left_after: i64,
    }

    fn price(kind: &NodeKind) -> i64 {
        match kind {
            NodeKind::Const(_) => 0,
            NodeKind::Neg => 1,
            NodeKind::Add => 2,
            NodeKind::Sub => 3,
            NodeKind::Mul => 5,
            NodeKind::Div => 7,
        }
    }

    fn validate(state: &State) -> Result<()> {
        if state.nodes.is_empty() {
            return Err(Error::Format("check-c: empty state".into()));
        }
        let mut ids: Vec<u32> = Vec::new();
        for n in &state.nodes {
            if ids.contains(&n.id) {
                return Err(Error::Format(format!("check-c: duplicate node id {}", n.id)));
            }
            ids.push(n.id);
            let want = match n.kind {
                NodeKind::Const(_) => 0,
                NodeKind::Neg => 1,
                _ => 2,
            };
            if n.args.len() != want {
                return Err(Error::Format(format!("check-c: node {} has {} children", n.id, n.args.len())));
            }
        }
        let mut seen: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        while let Some(id) = stack.pop() {
            if seen.contains(&id) {
                return Err(Error::Format(format!("check-c: node {id} reached twice")));
            }
            seen.push(id);
            let n = state
                .nodes
                .iter()
                .find(|n| n.id == id)
                .ok_or_else(|| Error::Format(format!("check-c: missing node {id}")))?;
            for a in &n.args {
                stack.push(*a);
            }
        }
        if seen.len() != state.nodes.len() {
            return Err(Error::Format("check-c: unreachable nodes".into()));
        }
        Ok(())
    }

    fn node<'a>(state: &'a State, id: u32) -> Result<&'a Node> {
        state
            .nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| Error::Format(format!("check-c: missing node {id}")))
    }

    fn value_of(state: &State, id: u32) -> Result<Frac> {
        let n = node(state, id)?;
        match &n.kind {
            NodeKind::Const(c) => Ok(Frac::of(*c)),
            NodeKind::Neg => Frac::new(0, 1)?.sub(value_of(state, n.args[0])?),
            NodeKind::Add => value_of(state, n.args[0])?.add(value_of(state, n.args[1])?),
            NodeKind::Sub => value_of(state, n.args[0])?.sub(value_of(state, n.args[1])?),
            NodeKind::Mul => value_of(state, n.args[0])?.mul(value_of(state, n.args[1])?),
            NodeKind::Div => value_of(state, n.args[0])?.div(value_of(state, n.args[1])?),
        }
    }

    fn ops_in(state: &State, id: u32) -> i64 {
        match node(state, id) {
            Err(_) => 0,
            Ok(n) => {
                let here = if matches!(n.kind, NodeKind::Const(_)) { 0 } else { 1 };
                here + n.args.iter().map(|a| ops_in(state, *a)).sum::<i64>()
            }
        }
    }

    /// The checker's own price of an action.
    pub fn price_of(state: &State, a: &ActionB) -> i64 {
        match *a {
            ActionB::Stop => 0,
            ActionB::SwapCommutativeChildren { .. } => 1,
            ActionB::ReduceNode { id } => {
                let n = match node(state, id) {
                    Ok(n) => n,
                    Err(_) => return i64::MAX,
                };
                let mut total = 0i64;
                for m in state.nodes.iter() {
                    if !matches!(m.kind, NodeKind::Const(_)) {
                        total += 1;
                    }
                }
                price(&n.kind) * (1 + total)
            }
        }
    }

    fn constant(state: &State, id: u32) -> Result<Frac> {
        match &node(state, id)?.kind {
            NodeKind::Const(c) => Ok(Frac::of(*c)),
            _ => Err(Error::State("check-c: the child is not a constant".into())),
        }
    }

    fn reduced_value(state: &State, id: u32) -> Result<Frac> {
        let n = node(state, id)?;
        match &n.kind {
            NodeKind::Const(_) => Err(Error::State("check-c: a constant is not reducible".into())),
            NodeKind::Neg => Frac::new(0, 1)?.sub(constant(state, n.args[0])?),
            NodeKind::Add => constant(state, n.args[0])?.add(constant(state, n.args[1])?),
            NodeKind::Sub => constant(state, n.args[0])?.sub(constant(state, n.args[1])?),
            NodeKind::Mul => constant(state, n.args[0])?.mul(constant(state, n.args[1])?),
            NodeKind::Div => constant(state, n.args[0])?.div(constant(state, n.args[1])?),
        }
    }

    fn expected_reduce(state: &State, id: u32) -> Result<State> {
        let v = reduced_value(state, id)?;
        let mut out: Vec<Node> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        let mut seen: Vec<u32> = Vec::new();
        while let Some(nid) = stack.pop() {
            if seen.contains(&nid) {
                return Err(Error::Format("check-c: a node is reached twice".into()));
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

    fn expected_swap(state: &State, id: u32) -> Result<State> {
        let n = node(state, id)?;
        if !matches!(n.kind, NodeKind::Add | NodeKind::Mul) || n.args.len() != 2 {
            return Err(Error::State("check-c: only an add or mul node can be swapped".into()));
        }
        let mut out = state.clone();
        for m in out.nodes.iter_mut() {
            if m.id == id {
                m.args.reverse();
            }
        }
        Ok(out)
    }

    fn same(a: &State, b: &State) -> bool {
        a.root == b.root && a.nodes == b.nodes
    }

    /// Verify a trace against the initial state and budget.
    ///
    /// Checks: structure; legality of each action (structural and affordable); the
    /// successor equals the checker's own reconstruction; the claimed budget equals the
    /// initial budget minus the sum of the checker's prices and never goes negative;
    /// `Stop` only at a constant root and nothing after it; and — when the trace stops
    /// without `Stop` — that the budget-exhaustion claim is true (no reduction is
    /// affordable any more). Returns the terminal value on success.
    pub fn verify_trace(initial: &State, budget: i64, steps: &[Step]) -> Result<Rational> {
        validate(initial)?;
        let original = value_of(initial, initial.root)?;
        let mut cur = initial.clone();
        let mut left = budget;
        let mut stopped = false;
        for (i, step) in steps.iter().enumerate() {
            if stopped {
                return Err(Error::State("check-c: an action follows Stop".into()));
            }
            if left < 0 {
                return Err(Error::State("check-c: the budget is negative".into()));
            }
            let p = price_of(&cur, &step.action);
            if p == i64::MAX {
                return Err(Error::State("check-c: the action names no node".into()));
            }
            if p > left {
                return Err(Error::State(format!(
                    "check-c: step {i} costs {p} but only {left} is left"
                )));
            }
            match step.action {
                ActionB::Stop => {
                    if !matches!(node(&cur, cur.root)?.kind, NodeKind::Const(_)) {
                        return Err(Error::State("check-c: Stop before the root is a constant".into()));
                    }
                    if !same(&cur, &step.successor) {
                        return Err(Error::State("check-c: Stop changed the state".into()));
                    }
                    if step.left_after != left {
                        return Err(Error::State("check-c: Stop must cost 0".into()));
                    }
                    stopped = true;
                }
                ActionB::ReduceNode { id } => {
                    let expected = expected_reduce(&cur, id)?;
                    if !same(&expected, &step.successor) {
                        return Err(Error::State("check-c: the successor is not the local reduction".into()));
                    }
                    if value_of(&cur, cur.root)? != value_of(&expected, expected.root)? {
                        return Err(Error::State("check-c: the reduction changed the value".into()));
                    }
                    if ops_in(&cur, cur.root) != ops_in(&expected, expected.root) + 1 {
                        return Err(Error::State("check-c: a reduction must remove one operator".into()));
                    }
                    left -= p;
                    if left != step.left_after {
                        return Err(Error::State("check-c: wrong budget accounting".into()));
                    }
                    cur = expected;
                }
                ActionB::SwapCommutativeChildren { id } => {
                    let expected = expected_swap(&cur, id)?;
                    if !same(&expected, &step.successor) {
                        return Err(Error::State("check-c: the successor is not the swap".into()));
                    }
                    if ops_in(&cur, cur.root) != ops_in(&expected, expected.root) {
                        return Err(Error::State("check-c: a swap must not change the operator count".into()));
                    }
                    if value_of(&cur, cur.root)? != value_of(&expected, expected.root)? {
                        return Err(Error::State("check-c: the swap changed the value".into()));
                    }
                    left -= p;
                    if left != step.left_after {
                        return Err(Error::State("check-c: wrong budget accounting".into()));
                    }
                    cur = expected;
                }
            }
        }
        if stopped {
            let terminal = value_of(&cur, cur.root)?.to_rational()?;
            if terminal != original.to_rational()? {
                return Err(Error::State("check-c: the terminal value is not the expression's value".into()));
            }
            return Ok(terminal);
        }
        // a trace that stops without Stop claims that no affordable action remains
        let mut affordable = false;
        for n in cur.nodes.iter() {
            if matches!(n.kind, NodeKind::Const(_)) {
                continue;
            }
            let a = ActionB::ReduceNode { id: n.id };
            if price_of(&cur, &a) <= left && expected_reduce(&cur, n.id).is_ok() {
                affordable = true;
                break;
            }
        }
        if affordable {
            return Err(Error::State("check-c: the trace stops while an affordable reduction remains".into()));
        }
        Err(Error::State("check-c: budget exhausted without reaching the goal".into()))
    }
}
