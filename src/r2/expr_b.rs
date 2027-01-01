//! R2-01B — the non-saturated expression action-selection task (schema version 2).
//!
//! R2-01's action set had no wrong-but-legal action, so every policy scored 100 %. This
//! module adds one semantics-preserving, **non-progressing** action on top of the R2-01
//! state and evaluator (which are unchanged and reused as-is):
//!
//! * `ReduceNode(id)` — legal when `id` is an operator whose immediate children are
//!   constants and the reduction is defined; it replaces that node by the constant.
//!   **Progress action**: it decreases the number of remaining operator nodes by one.
//! * `SwapCommutativeChildren(id)` — legal when `id` is an `Add` or `Mul` node; it swaps
//!   its two children. It preserves the exact value and leaves the operator count
//!   unchanged. **Non-progressing action**: it moves the state but not toward the goal.
//! * `Stop` — legal only when the root is a constant (the goal state).
//!
//! Progress measure: the number of operator nodes of the tree. Goal: a constant root
//! followed by `Stop`. The **set-valued target** at a non-terminal state is every legal
//! action that strictly decreases the progress measure (all legal reductions); at a
//! constant root it is `{Stop}`. A swap is never a target, so the set-valued loss
//! `-log sum_{a in T} p(a)` is strictly positive until a policy separates the two kinds.
//!
//! The independent checker ([`check_b`]) is written separately: its own `i128` fractions,
//! its own tree traversal, its own legality rules, its own successor reconstruction and
//! its own operator count. It never calls the executor, the candidate enumerator, the
//! reference policy or the target-set routine.

use std::collections::BTreeSet;

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

use super::expr::{Node, NodeKind, State};

/// Version of the R2-01B task schema.
pub const SCHEMA_VERSION_B: u32 = 2;

/// The extended action set.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActionB {
    /// Reduce the operator node `id` (progress action).
    ReduceNode {
        /// The node handle.
        id: u32,
    },
    /// Swap the two children of an `Add` or `Mul` node (non-progressing action).
    SwapCommutativeChildren {
        /// The node handle.
        id: u32,
    },
    /// Stop: legal only when the root is a constant.
    Stop,
}

/// The number of operator nodes — the progress measure.
pub fn progress(state: &State) -> usize {
    state.nodes.iter().filter(|n| !matches!(n.kind, NodeKind::Const(_))).count()
}

/// True when the node is an `Add` or `Mul` with two children (a legal swap target).
pub fn is_commutative(state: &State, id: u32) -> bool {
    match state.node(id) {
        Some(n) => matches!(n.kind, NodeKind::Add | NodeKind::Mul) && n.args.len() == 2,
        None => false,
    }
}

/// The value a reduction of `id` produces, or `None` when the node is not reducible.
pub fn reduction_value_b(state: &State, id: u32) -> Option<Rational> {
    let n = state.node(id)?;
    let c = |i: usize| -> Option<Rational> {
        match state.node(*n.args.get(i)?) {
            Some(Node { kind: NodeKind::Const(v), .. }) => Some(*v),
            _ => None,
        }
    };
    match &n.kind {
        NodeKind::Const(_) => None,
        NodeKind::Neg => c(0)?.mul(Rational::from_int(-1)).ok(),
        NodeKind::Add => c(0)?.add(c(1)?).ok(),
        NodeKind::Sub => c(0)?.sub(c(1)?).ok(),
        NodeKind::Mul => c(0)?.mul(c(1)?).ok(),
        NodeKind::Div => {
            let b = c(1)?;
            if b == Rational::from_int(0) {
                None
            } else {
                c(0)?.div(b).ok()
            }
        }
    }
}

/// Legality of an extended action, from the public state only.
pub fn is_legal_b(state: &State, action: &ActionB) -> bool {
    match *action {
        ActionB::Stop => state.is_const_root(),
        ActionB::ReduceNode { id } => reduction_value_b(state, id).is_some(),
        ActionB::SwapCommutativeChildren { id } => is_commutative(state, id),
    }
}

/// A small deterministic hash of a candidate (its opaque node id and its action kind),
/// used only to order the candidates so that the order carries no information about the
/// action kind or the target set.
fn order_key(a: &ActionB) -> u64 {
    let (id, kind) = match *a {
        ActionB::ReduceNode { id } => (id, 0u64),
        ActionB::SwapCommutativeChildren { id } => (id, 1u64),
        ActionB::Stop => (u32::MAX, 2u64),
    };
    let mut z = (id as u64) * 4 + kind + 0x9E37_79B9_7F4A_7C15;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Every candidate action of the state in a fixed order: the `ReduceNode` of each
/// operator node and the `SwapCommutativeChildren` of each Add/Mul node, ordered by a
/// hash of (opaque id, action kind), then `Stop`. Mechanical: the order is a deterministic
/// scramble of the opaque ids and carries no information about the action kind or the
/// target set.
pub fn candidates_b(state: &State) -> Vec<ActionB> {
    let mut out: Vec<ActionB> = Vec::new();
    for n in &state.nodes {
        if !matches!(n.kind, NodeKind::Const(_)) {
            out.push(ActionB::ReduceNode { id: n.id });
        }
        if matches!(n.kind, NodeKind::Add | NodeKind::Mul) {
            out.push(ActionB::SwapCommutativeChildren { id: n.id });
        }
    }
    out.sort_by_key(order_key);
    out.push(ActionB::Stop);
    out
}

/// The set-valued target: every legal action that strictly decreases the progress
/// measure; `{Stop}` at a constant root. Never a swap.
pub fn target_set(state: &State) -> Vec<ActionB> {
    if state.is_const_root() {
        return vec![ActionB::Stop];
    }
    candidates_b(state)
        .into_iter()
        .filter(|a| matches!(a, ActionB::ReduceNode { .. }) && is_legal_b(state, a))
        .collect()
}

/// The production executor for the extended action set.
pub fn apply_b(state: &State, action: &ActionB) -> Result<State> {
    if !is_legal_b(state, action) {
        return Err(Error::State(format!(
            "r2 expr-b: illegal action {action:?} in state {}",
            state.to_text()
        )));
    }
    match *action {
        ActionB::Stop => Ok(state.clone()),
        ActionB::ReduceNode { id } => {
            let v = reduction_value_b(state, id)
                .ok_or_else(|| Error::State("r2 expr-b: not reducible".into()))?;
            let mut out: Vec<Node> = Vec::new();
            let mut stack = vec![state.root];
            let mut seen: BTreeSet<u32> = BTreeSet::new();
            while let Some(nid) = stack.pop() {
                if !seen.insert(nid) {
                    return Err(Error::State("r2 expr-b: node reached twice".into()));
                }
                if nid == id {
                    out.push(Node { id, kind: NodeKind::Const(v), args: Vec::new() });
                    continue;
                }
                let n = state
                    .node(nid)
                    .ok_or_else(|| Error::State(format!("r2 expr-b: missing node {nid}")))?;
                out.push(n.clone());
                for a in &n.args {
                    stack.push(*a);
                }
            }
            out.sort_unstable_by_key(|n| n.id);
            Ok(State { nodes: out, root: state.root })
        }
        ActionB::SwapCommutativeChildren { id } => {
            let mut next = state.clone();
            if let Some(n) = next.nodes.iter_mut().find(|n| n.id == id) {
                n.args.swap(0, 1);
            }
            Ok(next)
        }
    }
}

/// The deterministic reference policy: the first progress action in post-order (children
/// before their parent, left operand before the right one), then `Stop`. It never swaps.
pub fn reference_b(state: &State) -> Option<ActionB> {
    if state.is_const_root() {
        return Some(ActionB::Stop);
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
        if reduction_value_b(state, id).is_some() {
            return Some(ActionB::ReduceNode { id });
        }
    }
    None
}

/// The independently written heuristic policy: the deepest reducible node, the rightmost
/// one on a tie (a different progress action, never a swap).
pub fn heuristic_b(state: &State) -> Option<ActionB> {
    if state.is_const_root() {
        return Some(ActionB::Stop);
    }
    let mut level: Vec<u32> = vec![state.root];
    let mut depth = 0usize;
    let mut best: Option<(usize, u32)> = None;
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    while !level.is_empty() {
        let mut next: Vec<u32> = Vec::new();
        for id in level.iter() {
            if !seen.insert(*id) {
                continue;
            }
            if reduction_value_b(state, *id).is_some() {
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
    best.map(|(_, id)| ActionB::ReduceNode { id })
}

// ---- the independent checker for the extended schema ---------------------------------

/// Independent verification for the R2-01B action set.
pub mod check_b {
    use super::super::expr::{Node, NodeKind, State};
    use super::ActionB;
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
                return Err(Error::State("check-b: zero denominator".into()));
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
                .map_err(|_| Error::Shape("check-b: numerator does not fit in i64".into()))?;
            let d = i64::try_from(self.d)
                .map_err(|_| Error::Shape("check-b: denominator does not fit in i64".into()))?;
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
                return Err(Error::State("check-b: division by zero".into()));
            }
            Frac::new(self.n * o.d, self.d * o.n)
        }
    }

    /// One submitted step: the action and the successor the policy claims.
    #[derive(Clone, Debug)]
    pub struct Step {
        /// The action taken.
        pub action: ActionB,
        /// The successor the policy submits.
        pub successor: State,
    }

    /// Validate the state structure (own code).
    pub fn validate(state: &State) -> Result<()> {
        if state.nodes.is_empty() {
            return Err(Error::Format("check-b: empty state".into()));
        }
        let mut ids: Vec<u32> = Vec::new();
        for n in &state.nodes {
            if ids.contains(&n.id) {
                return Err(Error::Format(format!("check-b: duplicate node id {}", n.id)));
            }
            ids.push(n.id);
            let want = match n.kind {
                NodeKind::Const(_) => 0,
                NodeKind::Neg => 1,
                NodeKind::Add | NodeKind::Sub | NodeKind::Mul | NodeKind::Div => 2,
            };
            if n.args.len() != want {
                return Err(Error::Format(format!(
                    "check-b: node {} has {} children, expected {want}",
                    n.id,
                    n.args.len()
                )));
            }
            if let NodeKind::Const(c) = n.kind {
                let back = Rational::new(c.num(), c.den())?;
                if back.num() != c.num() || back.den() != c.den() || c.den() <= 0 {
                    return Err(Error::Format("check-b: a constant is not a reduced rational".into()));
                }
            }
        }
        let mut seen: Vec<u32> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        while let Some(id) = stack.pop() {
            if seen.contains(&id) {
                return Err(Error::Format(format!("check-b: node {id} is reached twice")));
            }
            seen.push(id);
            let n = state
                .nodes
                .iter()
                .find(|n| n.id == id)
                .ok_or_else(|| Error::Format(format!("check-b: missing node {id}")))?;
            for a in &n.args {
                stack.push(*a);
            }
        }
        if seen.len() != state.nodes.len() {
            return Err(Error::Format("check-b: unreachable nodes are stored".into()));
        }
        Ok(())
    }

    fn node<'a>(state: &'a State, id: u32) -> Result<&'a Node> {
        state
            .nodes
            .iter()
            .find(|n| n.id == id)
            .ok_or_else(|| Error::Format(format!("check-b: missing node {id}")))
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

    /// The exact value of the whole expression.
    pub fn evaluate(state: &State) -> Result<Rational> {
        validate(state)?;
        value_of(state, state.root)?.to_rational()
    }

    /// The checker's own operator count — the progress measure.
    pub fn operators(state: &State) -> usize {
        state
            .nodes
            .iter()
            .filter(|n| !matches!(n.kind, NodeKind::Const(_)))
            .count()
    }

    fn constant(state: &State, id: u32) -> Result<Frac> {
        match &node(state, id)?.kind {
            NodeKind::Const(c) => Ok(Frac::of(*c)),
            _ => Err(Error::State("check-b: the child is not a constant".into())),
        }
    }

    fn reduced_value(state: &State, id: u32) -> Result<Frac> {
        let n = node(state, id)?;
        match &n.kind {
            NodeKind::Const(_) => Err(Error::State("check-b: a constant is not reducible".into())),
            NodeKind::Neg => Frac::new(0, 1)?.sub(constant(state, n.args[0])?),
            NodeKind::Add => constant(state, n.args[0])?.add(constant(state, n.args[1])?),
            NodeKind::Sub => constant(state, n.args[0])?.sub(constant(state, n.args[1])?),
            NodeKind::Mul => constant(state, n.args[0])?.mul(constant(state, n.args[1])?),
            NodeKind::Div => constant(state, n.args[0])?.div(constant(state, n.args[1])?),
        }
    }

    /// The successor a legal reduction of `id` must have (own reconstruction).
    fn expected_reduce(state: &State, id: u32) -> Result<State> {
        let v = reduced_value(state, id)?;
        let mut out: Vec<Node> = Vec::new();
        let mut stack: Vec<u32> = vec![state.root];
        let mut seen: Vec<u32> = Vec::new();
        while let Some(nid) = stack.pop() {
            if seen.contains(&nid) {
                return Err(Error::Format("check-b: a node is reached twice".into()));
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

    /// The successor a legal commutative swap of `id` must have (own reconstruction).
    fn expected_swap(state: &State, id: u32) -> Result<State> {
        let n = node(state, id)?;
        if !matches!(n.kind, NodeKind::Add | NodeKind::Mul) || n.args.len() != 2 {
            return Err(Error::State("check-b: only an add or mul node can be swapped".into()));
        }
        let mut out = state.clone();
        for m in out.nodes.iter_mut() {
            if m.id == id {
                m.args.reverse();
            }
        }
        Ok(out)
    }

    fn same_state(a: &State, b: &State) -> bool {
        a.root == b.root && a.nodes == b.nodes
    }

    /// Verify a whole submitted trace against the initial state.
    ///
    /// Checks independently: structure; legality of every action; the submitted successor
    /// equals the checker's own reconstruction (a reduction changes only the selected
    /// subtree and strictly lowers the operator count; a swap changes only the operand
    /// order and leaves the operator count unchanged); exact value preservation at every
    /// step; the action budget; no action after `Stop`; `Stop` only at a constant root;
    /// and the terminal value equals the value of the original expression.
    pub fn verify_trace(initial: &State, steps: &[Step], budget: usize) -> Result<Rational> {
        validate(initial)?;
        let original = value_of(initial, initial.root)?;
        let mut cur = initial.clone();
        let mut stopped = false;
        for (i, step) in steps.iter().enumerate() {
            if i >= budget {
                return Err(Error::State("check-b: the trace exceeds the action budget".into()));
            }
            if stopped {
                return Err(Error::State("check-b: an action follows Stop".into()));
            }
            match step.action {
                ActionB::Stop => {
                    if !matches!(node(&cur, cur.root)?.kind, NodeKind::Const(_)) {
                        return Err(Error::State("check-b: Stop before the root is a constant".into()));
                    }
                    if !same_state(&cur, &step.successor) {
                        return Err(Error::State("check-b: Stop changed the state".into()));
                    }
                    stopped = true;
                }
                ActionB::ReduceNode { id } => {
                    let expected = expected_reduce(&cur, id)?;
                    if !same_state(&expected, &step.successor) {
                        return Err(Error::State(format!(
                            "check-b: the submitted successor after reducing {id} is not the local reduction"
                        )));
                    }
                    if operators(&expected) + 1 != operators(&cur) {
                        return Err(Error::State("check-b: a reduction must lower the operator count by one".into()));
                    }
                    if value_of(&cur, cur.root)? != value_of(&expected, expected.root)? {
                        return Err(Error::State("check-b: the reduction changed the value".into()));
                    }
                    cur = expected;
                }
                ActionB::SwapCommutativeChildren { id } => {
                    let expected = expected_swap(&cur, id)?;
                    if !same_state(&expected, &step.successor) {
                        return Err(Error::State(format!(
                            "check-b: the submitted successor after swapping {id} is not the swap"
                        )));
                    }
                    if operators(&expected) != operators(&cur) {
                        return Err(Error::State("check-b: a swap must not change the operator count".into()));
                    }
                    if value_of(&cur, cur.root)? != value_of(&expected, expected.root)? {
                        return Err(Error::State("check-b: the swap changed the value".into()));
                    }
                    cur = expected;
                }
            }
        }
        if !stopped {
            return Err(Error::State("check-b: the trace does not end with Stop".into()));
        }
        let terminal = value_of(&cur, cur.root)?.to_rational()?;
        if terminal != original.to_rational()? {
            return Err(Error::State("check-b: the terminal value differs from the original value".into()));
        }
        Ok(terminal)
    }
}
