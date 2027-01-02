//! R2-03 — multi-step algebraic derivation over exact rationals with variables.
//!
//! The R2-01/R2-02 tasks worked on constant-only expressions and on a planning toy. R2-03
//! asks whether a compact learned system can build a **multi-step mathematical
//! derivation**: a chain of sound algebraic transformations from an equation to the form
//! in which a named variable is isolated.
//!
//! ## Expression language
//!
//! [`ExprD`] is a bounded tree over the exact rationals (`crate::reasoning::rational`)
//! and variable ids:
//!
//! * `Const(Rational)` and `Var(u32)` — leaves. A variable id is an opaque handle; the
//!   generator assigns a different id per instance, so an id carries no meaning;
//! * `Add`, `Sub` — addition and subtraction of two subexpressions;
//! * `Mul` — a product with **at least one constant operand** (the other operand may be
//!   any linear expression), so every expression is affine in its variables;
//! * `Div` — a quotient whose divisor is a **nonzero rational constant**.
//!
//! The two structural restrictions (`Mul` needs a constant factor, `Div` needs a nonzero
//! constant divisor) are exactly what makes the language linear and every operation
//! defined: there is no division by zero, no division by a variable, and no product of
//! two variables anywhere in the domain.
//!
//! ## State and goal
//!
//! A [`StateD`] is an equation `lhs = rhs` plus the variable `var` to solve for. The
//! **goal** is the solved form `var = c` with `c` a single rational constant — reached by
//! [`is_solved`].
//!
//! ## Actions
//!
//! Every action is a local, sound rewrite of one side, or an equation-level step:
//!
//! | action | effect |
//! | --- | --- |
//! | `FoldConst` | fold a constant subexpression (`c op c`, `k*(k'*e)`, `(k*e)/k'`, ...) |
//! | `Simplify` | drop a neutral element (`+0`, `-0`, `*1`, `/1`, `0*e`, `0/k`) |
//! | `Expand` | distribute a constant factor/divisor over `+`/`-` |
//! | `Factor` | the inverse of `Expand` |
//! | `Commute` | swap the children of `+` or `*` |
//! | `FoldChain` | fold all constants of an additive chain into one constant term |
//! | `Collect` | combine two like variable terms of an additive chain |
//! | `MoveTerm` | move one additive term of one side across to the other side, negated |
//! | `Scale` | multiply both sides by a nonzero constant |
//! | `SwapSides` | exchange the two sides |
//!
//! `Factor`, `Commute` and `SwapSides` are *distractors*: they are sound but they never
//! shorten a derivation. The set of optimal first actions is therefore usually a set with
//! more than one member (e.g. "move the constant" and "scale by the reciprocal of the
//! coefficient" can both be optimal), and the training target is set-valued.
//!
//! ## Oracle
//!
//! [`oracle`] is a breadth-first search over the exact state space. It returns the
//! shortest derivation length and the distance of every state within that depth, from
//! which [`optimal_actions`] gives the **set** of optimal first actions. The oracle never
//! calls the learned policy and shares no decision logic with it.
//!
//! ## Independent checker
//!
//! [`check_d`] has its own `i128` fractions, its own tree traversal, its own affine
//! arithmetic and its own goal test. It never calls the executor, the candidate
//! enumerator, the policies or the oracle. A derivation is accepted when every step
//! preserves the solution set — formally, when the affine difference `lhs - rhs` after
//! the step is a **nonzero rational multiple** of the affine difference before it — and
//! when the final state is the solved form of a variable that satisfies the original
//! equation.

use std::collections::{HashMap, VecDeque};

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

/// Version of the R2-03 schema (expression language, actions, state, checker).
pub const SCHEMA_VERSION_D: u32 = 4;

/// Maximum number of derivation steps a rollout may take.
pub const BOUND_D: usize = 12;

/// Maximum number of breadth-first expansions of the oracle.
pub const ORACLE_CAP: usize = 200_000;

/// Maximum derivation depth the oracle searches.
pub const ORACLE_DEPTH: usize = 16;

/// Maximum number of distinct states the oracle may hold in its search ball. The
/// expansion cap alone does not bound memory: every expansion can add several new
/// states to the ball, so an unbounded ball of a few million states is reachable and
/// exhausted the 1.6 GB sandbox during the R2-03 manifest run. A state that would push
/// the ball past this limit ends the search with `None` (the instance is then dropped
/// by the generator, exactly like an expansion-cap miss).
pub const ORACLE_STATES: usize = 300_000;

fn zero() -> Rational {
    Rational::from_int(0)
}

fn one() -> Rational {
    Rational::from_int(1)
}

/// The expression tree.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ExprD {
    /// A rational constant.
    Const(Rational),
    /// A variable (an opaque id).
    Var(u32),
    /// Addition.
    Add(Box<ExprD>, Box<ExprD>),
    /// Subtraction.
    Sub(Box<ExprD>, Box<ExprD>),
    /// Multiplication; at least one operand is a constant.
    Mul(Box<ExprD>, Box<ExprD>),
    /// Division by a nonzero constant.
    Div(Box<ExprD>, Box<ExprD>),
}

impl ExprD {
    /// The canonical text form: `(c 1/2)`, `(v 0)`, `(add (v 0) (c 3))`.
    pub fn to_text(&self) -> String {
        match self {
            ExprD::Const(c) => format!("(c {})", c.to_text()),
            ExprD::Var(v) => format!("(v {v})"),
            ExprD::Add(a, b) => format!("(add {} {})", a.to_text(), b.to_text()),
            ExprD::Sub(a, b) => format!("(sub {} {})", a.to_text(), b.to_text()),
            ExprD::Mul(a, b) => format!("(mul {} {})", a.to_text(), b.to_text()),
            ExprD::Div(a, b) => format!("(div {} {})", a.to_text(), b.to_text()),
        }
    }

    /// The number of nodes.
    pub fn size(&self) -> usize {
        match self {
            ExprD::Const(_) | ExprD::Var(_) => 1,
            ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
                1 + a.size() + b.size()
            }
        }
    }

    /// The tree depth (a leaf has depth 0).
    pub fn depth(&self) -> usize {
        match self {
            ExprD::Const(_) | ExprD::Var(_) => 0,
            ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
                1 + a.depth().max(b.depth())
            }
        }
    }

    /// True when the tree contains the variable `v`.
    pub fn contains_var(&self, v: u32) -> bool {
        match self {
            ExprD::Const(_) => false,
            ExprD::Var(x) => *x == v,
            ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
                a.contains_var(v) || b.contains_var(v)
            }
        }
    }

    /// The set of (parent operator, child operator) pairs, as small integers
    /// (`add` 0, `sub` 1, `mul` 2, `div` 3). Used for the compositional split.
    pub fn op_pairs(&self) -> Vec<(u8, u8)> {
        let mut out = Vec::new();
        fn go(e: &ExprD, out: &mut Vec<(u8, u8)>) {
            if let ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) =
                e
            {
                let p = match e {
                    ExprD::Add(..) => 0u8,
                    ExprD::Sub(..) => 1,
                    ExprD::Mul(..) => 2,
                    _ => 3,
                };
                for ch in [&**a, &**b] {
                    if let Some(k) = op_kind(ch) {
                        out.push((p, k));
                    }
                    go(ch, out);
                }
            }
        }
        go(self, &mut out);
        out
    }

    /// A structural skeleton: the operator tree with every constant and variable replaced
    /// by a placeholder.
    pub fn skeleton(&self) -> String {
        match self {
            ExprD::Const(_) => "c".to_string(),
            ExprD::Var(_) => "v".to_string(),
            ExprD::Add(a, b) => format!("(add {} {})", a.skeleton(), b.skeleton()),
            ExprD::Sub(a, b) => format!("(sub {} {})", a.skeleton(), b.skeleton()),
            ExprD::Mul(a, b) => format!("(mul {} {})", a.skeleton(), b.skeleton()),
            ExprD::Div(a, b) => format!("(div {} {})", a.skeleton(), b.skeleton()),
        }
    }
}

/// The operator kind of a node: `add` 0, `sub` 1, `mul` 2, `div` 3, `None` for a leaf.
pub fn op_kind(e: &ExprD) -> Option<u8> {
    match e {
        ExprD::Add(..) => Some(0),
        ExprD::Sub(..) => Some(1),
        ExprD::Mul(..) => Some(2),
        ExprD::Div(..) => Some(3),
        _ => None,
    }
}

/// An equation state: `lhs = rhs`, solving for `var`.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct StateD {
    /// The left-hand side.
    pub lhs: ExprD,
    /// The right-hand side.
    pub rhs: ExprD,
    /// The variable to solve for.
    pub var: u32,
}

impl StateD {
    /// The canonical text form.
    pub fn to_text(&self) -> String {
        format!("{} = {} [v{}]", self.lhs.to_text(), self.rhs.to_text(), self.var)
    }

    /// The total number of nodes of both sides.
    pub fn size(&self) -> usize {
        self.lhs.size() + self.rhs.size()
    }

    /// The tree depth (the larger of the two sides).
    pub fn depth(&self) -> usize {
        self.lhs.depth().max(self.rhs.depth())
    }
}

/// True when the state is the solved form `var = const`.
pub fn is_solved(s: &StateD) -> bool {
    match (&s.lhs, &s.rhs) {
        (ExprD::Var(v), ExprD::Const(_)) => *v == s.var,
        _ => false,
    }
}

// ------------------------------------------------------------------ actions ----

/// One derivation action.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum ActD {
    /// Constant folding at a node.
    FoldConst {
        /// 0 = left side, 1 = right side.
        side: u8,
        /// Path from the side root (0 = left child, 1 = right child).
        path: Vec<u8>,
    },
    /// Neutral-element removal at a node.
    Simplify {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Distribute a constant factor or divisor over `+`/`-`.
    Expand {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Factor a common constant out of an additive node.
    Factor {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Swap the children of an `Add` or `Mul`.
    Commute {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Fold the constants of an additive chain into one constant term.
    FoldChain {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Combine two like variable terms of an additive chain.
    Collect {
        /// 0 = left, 1 = right.
        side: u8,
        /// Path.
        path: Vec<u8>,
    },
    /// Move the `index`-th additive term of one side to the other side, negated.
    MoveTerm {
        /// 0 = move from the left side, 1 = move from the right side.
        side: u8,
        /// Position in the additive term list.
        index: usize,
    },
    /// Multiply both sides by the nonzero constant `k`.
    Scale {
        /// The factor.
        k: Rational,
    },
    /// Exchange the two sides.
    SwapSides,
}

/// Number of action kinds.
pub const KINDS_D: usize = 10;

impl ActD {
    /// The action kind as a small index.
    pub fn kind(&self) -> usize {
        match self {
            ActD::FoldConst { .. } => 0,
            ActD::Simplify { .. } => 1,
            ActD::Expand { .. } => 2,
            ActD::Factor { .. } => 3,
            ActD::Commute { .. } => 4,
            ActD::FoldChain { .. } => 5,
            ActD::Collect { .. } => 6,
            ActD::MoveTerm { .. } => 7,
            ActD::Scale { .. } => 8,
            ActD::SwapSides => 9,
        }
    }

    /// The action kind name.
    pub fn name(&self) -> &'static str {
        match self {
            ActD::FoldConst { .. } => "fold_const",
            ActD::Simplify { .. } => "simplify",
            ActD::Expand { .. } => "expand",
            ActD::Factor { .. } => "factor",
            ActD::Commute { .. } => "commute",
            ActD::FoldChain { .. } => "fold_chain",
            ActD::Collect { .. } => "collect",
            ActD::MoveTerm { .. } => "move_term",
            ActD::Scale { .. } => "scale",
            ActD::SwapSides => "swap_sides",
        }
    }

    /// The side the action works on (0 left, 1 right, 2 both / neither).
    pub fn side(&self) -> u8 {
        match self {
            ActD::FoldConst { side, .. }
            | ActD::Simplify { side, .. }
            | ActD::Expand { side, .. }
            | ActD::Factor { side, .. }
            | ActD::Commute { side, .. }
            | ActD::FoldChain { side, .. }
            | ActD::Collect { side, .. }
            | ActD::MoveTerm { side, .. } => *side,
            ActD::Scale { .. } => 2,
            ActD::SwapSides => 2,
        }
    }

    /// The path of the target node (empty for the equation-level actions).
    pub fn path(&self) -> &[u8] {
        match self {
            ActD::FoldConst { path, .. }
            | ActD::Simplify { path, .. }
            | ActD::Expand { path, .. }
            | ActD::Factor { path, .. }
            | ActD::Commute { path, .. }
            | ActD::FoldChain { path, .. }
            | ActD::Collect { path, .. } => path,
            _ => &[],
        }
    }

    /// A short text form, used in reports and logs.
    pub fn text(&self) -> String {
        match self {
            ActD::FoldConst { side, path }
            | ActD::Simplify { side, path }
            | ActD::Expand { side, path }
            | ActD::Factor { side, path }
            | ActD::Commute { side, path }
            | ActD::FoldChain { side, path }
            | ActD::Collect { side, path } => {
                let ps: String = path.iter().map(|d| if *d == 0 { 'L' } else { 'R' }).collect();
                format!("{}({}{})", self.name(), if *side == 0 { "lhs:" } else { "rhs:" }, ps)
            }
            ActD::MoveTerm { side, index } => {
                format!("move_term({}{})", if *side == 0 { "lhs:" } else { "rhs:" }, index)
            }
            ActD::Scale { k } => format!("scale({})", k.to_text()),
            ActD::SwapSides => "swap_sides".to_string(),
        }
    }
}

// ------------------------------------------------------------- tree helpers ----

fn rneg(c: Rational) -> Option<Rational> {
    c.mul(Rational::from_int(-1)).ok()
}

/// `(k, inner)` for `Mul(Const k, e)` or `Mul(e, Const k)`.
pub fn const_mul(e: &ExprD) -> Option<(Rational, ExprD)> {
    if let ExprD::Mul(a, b) = e {
        if let ExprD::Const(k) = &**a {
            return Some((*k, (**b).clone()));
        }
        if let ExprD::Const(k) = &**b {
            return Some((*k, (**a).clone()));
        }
    }
    None
}

/// `(k, inner)` for `Div(e, Const k)`.
pub fn const_div(e: &ExprD) -> Option<(Rational, ExprD)> {
    if let ExprD::Div(a, b) = e {
        if let ExprD::Const(k) = &**b {
            return Some((*k, (**a).clone()));
        }
    }
    None
}

fn cmul(a: Rational, b: Rational) -> Option<Rational> {
    a.mul(b).ok()
}

/// The negation of an expression, pushed to a constant where possible.
pub fn neg_expr(e: &ExprD) -> ExprD {
    if let ExprD::Const(c) = e {
        if let Some(n) = rneg(*c) {
            return ExprD::Const(n);
        }
        return e.clone();
    }
    if let Some((k, inner)) = const_mul(e) {
        if let Some(n) = rneg(k) {
            return ExprD::Mul(Box::new(ExprD::Const(n)), Box::new(inner));
        }
    }
    ExprD::Mul(
        Box::new(ExprD::Const(Rational::from_int(-1))),
        Box::new(e.clone()),
    )
}

/// The additive terms of an expression: `(sign, term)` in left-to-right order.
pub fn terms(e: &ExprD) -> Vec<(i8, ExprD)> {
    match e {
        ExprD::Add(a, b) => {
            let mut v = terms(a);
            v.extend(terms(b));
            v
        }
        ExprD::Sub(a, b) => {
            let mut v = terms(a);
            for (s, x) in terms(b) {
                v.push((-s, x));
            }
            v
        }
        _ => vec![(1, e.clone())],
    }
}

/// Rebuild a left-nested additive chain from a signed term list.
pub fn build_terms(ts: &[(i8, ExprD)]) -> ExprD {
    if ts.is_empty() {
        return ExprD::Const(zero());
    }
    let (s0, e0) = &ts[0];
    let mut acc = if *s0 > 0 { e0.clone() } else { neg_expr(e0) };
    for (s, x) in ts.iter().skip(1) {
        acc = if *s > 0 {
            ExprD::Add(Box::new(acc), Box::new(x.clone()))
        } else {
            ExprD::Sub(Box::new(acc), Box::new(x.clone()))
        };
    }
    acc
}

/// The subexpression at `path`, or `None` when the path does not exist.
pub fn node_at<'a>(e: &'a ExprD, path: &[u8]) -> Option<&'a ExprD> {
    let mut cur = e;
    for d in path {
        cur = match cur {
            ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
                if *d == 0 {
                    &**a
                } else {
                    &**b
                }
            }
            _ => return None,
        };
    }
    Some(cur)
}

fn rebuild(e: &ExprD, a: ExprD, b: ExprD) -> ExprD {
    match e {
        ExprD::Add(..) => ExprD::Add(Box::new(a), Box::new(b)),
        ExprD::Sub(..) => ExprD::Sub(Box::new(a), Box::new(b)),
        ExprD::Mul(..) => ExprD::Mul(Box::new(a), Box::new(b)),
        ExprD::Div(..) => ExprD::Div(Box::new(a), Box::new(b)),
        _ => e.clone(),
    }
}

/// Replace the subexpression at `path` by `new`.
pub fn replace_at(e: &ExprD, path: &[u8], new: ExprD) -> Option<ExprD> {
    if path.is_empty() {
        return Some(new);
    }
    match e {
        ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
            if path[0] == 0 {
                let na = replace_at(a, &path[1..], new)?;
                Some(rebuild(e, na, (**b).clone()))
            } else {
                let nb = replace_at(b, &path[1..], new)?;
                Some(rebuild(e, (**a).clone(), nb))
            }
        }
        _ => None,
    }
}

/// Every path of the tree, in preorder.
pub fn paths(e: &ExprD) -> Vec<Vec<u8>> {
    fn go(e: &ExprD, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
        out.push(cur.clone());
        if let ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) = e {
            cur.push(0);
            go(a, cur, out);
            cur.pop();
            cur.push(1);
            go(b, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    go(e, &mut Vec::new(), &mut out);
    out
}

// --------------------------------------------------------------- the rules ----

/// Fold a constant subexpression at the node.
pub fn rule_fold_const(e: &ExprD) -> Option<ExprD> {
    match e {
        ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
            if let (ExprD::Const(x), ExprD::Const(y)) = (&**a, &**b) {
                let v = match e {
                    ExprD::Add(..) => x.add(*y).ok()?,
                    ExprD::Sub(..) => x.sub(*y).ok()?,
                    ExprD::Mul(..) => x.mul(*y).ok()?,
                    _ => {
                        if *y == zero() {
                            return None;
                        }
                        x.div(*y).ok()?
                    }
                };
                return Some(ExprD::Const(v));
            }
        }
        _ => {}
    }
    if let Some((k, inner)) = const_mul(e) {
        if let Some((k2, inner2)) = const_mul(&inner) {
            let kk = cmul(k, k2)?;
            return Some(ExprD::Mul(Box::new(ExprD::Const(kk)), Box::new(inner2)));
        }
        if let Some((k2, inner2)) = const_div(&inner) {
            if k2 == zero() {
                return None;
            }
            let kk = k.div(k2).ok()?;
            return Some(ExprD::Mul(Box::new(ExprD::Const(kk)), Box::new(inner2)));
        }
    }
    if let Some((k, inner)) = const_div(e) {
        if k == zero() {
            return None;
        }
        if let Some((k2, inner2)) = const_mul(&inner) {
            let kk = k2.div(k).ok()?;
            return Some(ExprD::Mul(Box::new(ExprD::Const(kk)), Box::new(inner2)));
        }
        if let Some((k2, inner2)) = const_div(&inner) {
            let kk = cmul(k, k2)?;
            return Some(ExprD::Div(Box::new(inner2), Box::new(ExprD::Const(kk))));
        }
    }
    None
}

/// Remove a neutral element at the node.
pub fn rule_simplify(e: &ExprD) -> Option<ExprD> {
    match e {
        ExprD::Add(a, b) => {
            if let ExprD::Const(c) = &**a {
                if *c == zero() {
                    return Some((**b).clone());
                }
            }
            if let ExprD::Const(c) = &**b {
                if *c == zero() {
                    return Some((**a).clone());
                }
            }
        }
        ExprD::Sub(a, b) => {
            if let ExprD::Const(c) = &**b {
                if *c == zero() {
                    return Some((**a).clone());
                }
            }
            if let ExprD::Const(c) = &**a {
                if *c == zero() {
                    return Some(neg_expr(b));
                }
            }
        }
        ExprD::Mul(..) => {
            if let Some((k, inner)) = const_mul(e) {
                if k == zero() {
                    return Some(ExprD::Const(zero()));
                }
                if k == one() {
                    return Some(inner);
                }
            }
        }
        ExprD::Div(..) => {
            if let Some((k, inner)) = const_div(e) {
                if k == one() {
                    return Some(inner);
                }
                if let ExprD::Const(c) = &inner {
                    if *c == zero() {
                        return Some(ExprD::Const(zero()));
                    }
                }
            }
        }
        _ => {}
    }
    None
}

/// Distribute a constant factor or divisor over `+`/`-`.
pub fn rule_expand(e: &ExprD) -> Option<ExprD> {
    if let Some((k, inner)) = const_mul(e) {
        let kc = || Box::new(ExprD::Const(k));
        match inner {
            ExprD::Add(a, b) => {
                return Some(ExprD::Add(
                    Box::new(ExprD::Mul(kc(), a)),
                    Box::new(ExprD::Mul(kc(), b)),
                ))
            }
            ExprD::Sub(a, b) => {
                return Some(ExprD::Sub(
                    Box::new(ExprD::Mul(kc(), a)),
                    Box::new(ExprD::Mul(kc(), b)),
                ))
            }
            _ => {}
        }
    }
    if let Some((k, inner)) = const_div(e) {
        let kc = || Box::new(ExprD::Const(k));
        match inner {
            ExprD::Add(a, b) => {
                return Some(ExprD::Add(
                    Box::new(ExprD::Div(a, kc())),
                    Box::new(ExprD::Div(b, kc())),
                ))
            }
            ExprD::Sub(a, b) => {
                return Some(ExprD::Sub(
                    Box::new(ExprD::Div(a, kc())),
                    Box::new(ExprD::Div(b, kc())),
                ))
            }
            _ => {}
        }
    }
    None
}

/// Factor a common constant out of an additive node (the inverse of `Expand`).
pub fn rule_factor(e: &ExprD) -> Option<ExprD> {
    match e {
        ExprD::Add(a, b) | ExprD::Sub(a, b) => {
            let is_add = matches!(e, ExprD::Add(..));
            if let (Some((k1, x1)), Some((k2, x2))) = (const_mul(a), const_mul(b)) {
                if k1 == k2 {
                    let inner = if is_add {
                        ExprD::Add(Box::new(x1), Box::new(x2))
                    } else {
                        ExprD::Sub(Box::new(x1), Box::new(x2))
                    };
                    return Some(ExprD::Mul(Box::new(ExprD::Const(k1)), Box::new(inner)));
                }
            }
            if let (Some((k1, x1)), Some((k2, x2))) = (const_div(a), const_div(b)) {
                if k1 == k2 && k1 != zero() {
                    let inner = if is_add {
                        ExprD::Add(Box::new(x1), Box::new(x2))
                    } else {
                        ExprD::Sub(Box::new(x1), Box::new(x2))
                    };
                    return Some(ExprD::Div(Box::new(inner), Box::new(ExprD::Const(k1))));
                }
            }
        }
        _ => {}
    }
    None
}

/// Swap the children of an `Add` or `Mul`.
pub fn rule_commute(e: &ExprD) -> Option<ExprD> {
    match e {
        ExprD::Add(a, b) if a != b => Some(ExprD::Add(b.clone(), a.clone())),
        ExprD::Mul(a, b) if a != b => Some(ExprD::Mul(b.clone(), a.clone())),
        _ => None,
    }
}

/// Fold the constants of an additive chain into one constant term.
pub fn rule_fold_chain(e: &ExprD) -> Option<ExprD> {
    if !matches!(e, ExprD::Add(..) | ExprD::Sub(..)) {
        return None;
    }
    let ts = terms(e);
    let mut count = 0usize;
    let mut total = zero();
    let mut keep: Vec<(i8, ExprD)> = Vec::new();
    for (s, x) in ts {
        if let ExprD::Const(c) = &x {
            count += 1;
            let signed = if s > 0 {
                *c
            } else {
                rneg(*c)?
            };
            total = total.add(signed).ok()?;
        } else {
            keep.push((s, x));
        }
    }
    if count < 2 {
        return None;
    }
    if total != zero() {
        keep.push((1, ExprD::Const(total)));
    }
    let out = build_terms(&keep);
    if out == *e {
        None
    } else {
        Some(out)
    }
}

/// Combine two like variable terms of an additive chain.
pub fn rule_collect(e: &ExprD) -> Option<ExprD> {
    if !matches!(e, ExprD::Add(..) | ExprD::Sub(..)) {
        return None;
    }
    let ts = terms(e);
    // (position, variable, coefficient, sign)
    let mut idx: Vec<(usize, u32, Rational, i8)> = Vec::new();
    for (i, (s, x)) in ts.iter().enumerate() {
        match x {
            ExprD::Var(v) => idx.push((i, *v, one(), *s)),
            _ => {
                if let Some((k, inner)) = const_mul(x) {
                    if let ExprD::Var(v) = inner {
                        idx.push((i, v, k, *s));
                    }
                }
            }
        }
    }
    for a in 0..idx.len() {
        for b in (a + 1)..idx.len() {
            if idx[a].1 != idx[b].1 {
                continue;
            }
            let (i1, v, c1, s1) = idx[a];
            let (i2, _, c2, s2) = idx[b];
            let t1 = cmul(c1, Rational::from_int(s1 as i64))?;
            let t2 = cmul(c2, Rational::from_int(s2 as i64))?;
            let coef = t1.add(t2).ok()?;
            let mut keep: Vec<(i8, ExprD)> = Vec::new();
            let mut pos = 0usize;
            for (j, (s, x)) in ts.iter().enumerate() {
                if j == i1 || j == i2 {
                    continue;
                }
                if j < i1 {
                    pos += 1;
                }
                keep.push((*s, x.clone()));
            }
            if coef != zero() {
                let term = if coef == one() {
                    ExprD::Var(v)
                } else {
                    ExprD::Mul(Box::new(ExprD::Const(coef)), Box::new(ExprD::Var(v)))
                };
                keep.insert(pos, (1, term));
            }
            let out = build_terms(&keep);
            if out == *e {
                return None;
            }
            return Some(out);
        }
    }
    None
}

const RULES: [fn(&ExprD) -> Option<ExprD>; 7] = [
    rule_fold_const,
    rule_simplify,
    rule_expand,
    rule_factor,
    rule_commute,
    rule_fold_chain,
    rule_collect,
];

fn make_act(rule: usize, side: u8, path: &[u8]) -> ActD {
    let p = path.to_vec();
    match rule {
        0 => ActD::FoldConst { side, path: p },
        1 => ActD::Simplify { side, path: p },
        2 => ActD::Expand { side, path: p },
        3 => ActD::Factor { side, path: p },
        4 => ActD::Commute { side, path: p },
        5 => ActD::FoldChain { side, path: p },
        _ => ActD::Collect { side, path: p },
    }
}

/// Move the `index`-th additive term of one side to the other side, negated.
pub fn move_term(s: &StateD, side: u8, index: usize) -> Option<StateD> {
    let tl = terms(&s.lhs);
    let tr = terms(&s.rhs);
    let (src, dst) = if side == 0 { (&tl, &tr) } else { (&tr, &tl) };
    if index >= src.len() {
        return None;
    }
    let (sg, x) = src[index].clone();
    let rest: Vec<(i8, ExprD)> = src
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != index)
        .map(|(_, t)| t.clone())
        .collect();
    let mut dstn: Vec<(i8, ExprD)> = dst.clone();
    dstn.push((-sg, x));
    let new_src = build_terms(&rest);
    let new_dst = build_terms(&dstn);
    let out = if side == 0 {
        StateD {
            lhs: new_src,
            rhs: new_dst,
            var: s.var,
        }
    } else {
        StateD {
            lhs: new_dst,
            rhs: new_src,
            var: s.var,
        }
    };
    if out == *s {
        None
    } else {
        Some(out)
    }
}

/// `k * t` with the factor folded into the term's own constant coefficient.
fn scale_term(k: Rational, t: &ExprD) -> ExprD {
    match t {
        ExprD::Const(c) => match cmul(k, *c) {
            Some(v) => ExprD::Const(v),
            None => t.clone(),
        },
        ExprD::Var(v) => {
            if k == one() {
                ExprD::Var(*v)
            } else {
                ExprD::Mul(Box::new(ExprD::Const(k)), Box::new(ExprD::Var(*v)))
            }
        }
        ExprD::Mul(a, b) => {
            if let ExprD::Const(c) = &**a {
                let kk = match cmul(k, *c) {
                    Some(v) => v,
                    None => {
                        return ExprD::Mul(Box::new(ExprD::Const(k)), Box::new(t.clone()));
                    }
                };
                if let ExprD::Const(cc) = &**b {
                    if let Some(v) = cmul(kk, *cc) {
                        return ExprD::Const(v);
                    }
                }
                if kk == one() {
                    return (**b).clone();
                }
                return ExprD::Mul(Box::new(ExprD::Const(kk)), b.clone());
            }
            if let ExprD::Const(c) = &**b {
                let kk = match cmul(k, *c) {
                    Some(v) => v,
                    None => {
                        return ExprD::Mul(Box::new(ExprD::Const(k)), Box::new(t.clone()));
                    }
                };
                if kk == one() {
                    return (**a).clone();
                }
                return ExprD::Mul(a.clone(), Box::new(ExprD::Const(kk)));
            }
            ExprD::Mul(Box::new(ExprD::Const(k)), Box::new(t.clone()))
        }
        ExprD::Div(a, b) => {
            let sa = scale_term(k, a);
            if let (ExprD::Const(n), ExprD::Const(d)) = (&sa, &**b) {
                if let Ok(v) = n.div(*d) {
                    return ExprD::Const(v);
                }
            }
            ExprD::Div(Box::new(sa), b.clone())
        }
        ExprD::Add(..) | ExprD::Sub(..) => {
            ExprD::Mul(Box::new(ExprD::Const(k)), Box::new(t.clone()))
        }
    }
}

/// Multiply both sides by the nonzero constant `k`.
pub fn scale_state(s: &StateD, k: Rational) -> Option<StateD> {
    if k == zero() {
        return None;
    }
    let mul_terms = |ts: Vec<(i8, ExprD)>| -> Vec<(i8, ExprD)> {
        ts.into_iter()
            .map(|(sg, x)| (sg, scale_term(k, &x)))
            .collect()
    };
    let nl = build_terms(&mul_terms(terms(&s.lhs)));
    let nr = build_terms(&mul_terms(terms(&s.rhs)));
    let out = StateD {
        lhs: nl,
        rhs: nr,
        var: s.var,
    };
    if out == *s {
        None
    } else {
        Some(out)
    }
}

// ---------------------------------------------------------------- affine -----

fn map_add(
    a: &[(u32, Rational)],
    b: &[(u32, Rational)],
    sign: i64,
) -> Result<Vec<(u32, Rational)>> {
    let mut out: Vec<(u32, Rational)> = a.to_vec();
    for (v, c) in b.iter() {
        let signed = c.mul(Rational::from_int(sign))?;
        let mut found = false;
        for e in out.iter_mut() {
            if e.0 == *v {
                e.1 = e.1.add(signed)?;
                found = true;
                break;
            }
        }
        if !found {
            out.push((*v, signed));
        }
    }
    out.retain(|(_, c)| *c != zero());
    out.sort_by_key(|(v, _)| *v);
    Ok(out)
}

fn map_scale(m: &[(u32, Rational)], k: Rational) -> Result<Vec<(u32, Rational)>> {
    let mut out = Vec::new();
    for (v, c) in m.iter() {
        let s = c.mul(k)?;
        if s != zero() {
            out.push((*v, s));
        }
    }
    Ok(out)
}

/// The exact affine form of an expression: `(var -> coefficient, constant)`.
pub fn affine(e: &ExprD) -> Result<(Vec<(u32, Rational)>, Rational)> {
    match e {
        ExprD::Const(c) => Ok((Vec::new(), *c)),
        ExprD::Var(v) => Ok((vec![(*v, one())], zero())),
        ExprD::Add(a, b) | ExprD::Sub(a, b) => {
            let (ma, ca) = affine(a)?;
            let (mb, cb) = affine(b)?;
            let sign = if matches!(e, ExprD::Add(..)) { 1 } else { -1 };
            let m = map_add(&ma, &mb, sign)?;
            let c = ca.add(cb.mul(Rational::from_int(sign))?)?;
            Ok((m, c))
        }
        ExprD::Mul(a, b) => {
            if let ExprD::Const(k) = &**a {
                let (m, c) = affine(b)?;
                return Ok((map_scale(&m, *k)?, c.mul(*k)?));
            }
            if let ExprD::Const(k) = &**b {
                let (m, c) = affine(a)?;
                return Ok((map_scale(&m, *k)?, c.mul(*k)?));
            }
            Err(Error::State("r2 expr-d: non-linear product".into()))
        }
        ExprD::Div(a, b) => {
            if let ExprD::Const(k) = &**b {
                if *k == zero() {
                    return Err(Error::State("r2 expr-d: division by zero".into()));
                }
                let (m, c) = affine(a)?;
                let inv = one().div(*k)?;
                return Ok((map_scale(&m, inv)?, c.div(*k)?));
            }
            Err(Error::State("r2 expr-d: division by a non-constant".into()))
        }
    }
}

/// The affine difference `lhs - rhs`: `(var -> coefficient, constant)`.
pub fn diff(s: &StateD) -> Result<(Vec<(u32, Rational)>, Rational)> {
    let (ml, cl) = affine(&s.lhs)?;
    let (mr, cr) = affine(&s.rhs)?;
    let m = map_add(&ml, &mr, -1)?;
    let c = cl.sub(cr)?;
    Ok((m, c))
}

/// The exact value of an expression when every variable is replaced by `x`.
pub fn eval_at(e: &ExprD, x: Rational) -> Result<Rational> {
    let (m, c) = affine(e)?;
    let mut total = c;
    for (_, coef) in m {
        total = total.add(coef.mul(x)?)?;
    }
    Ok(total)
}

// -------------------------------------------------------------- candidates ----

/// Every legal action of a state, in a deterministic structural order.
pub fn candidates(s: &StateD) -> Vec<ActD> {
    let mut out: Vec<ActD> = Vec::new();
    for side in 0u8..2 {
        let tree = if side == 0 { &s.lhs } else { &s.rhs };
        for p in paths(tree) {
            let n = match node_at(tree, &p) {
                Some(x) => x,
                None => continue,
            };
            for (ri, f) in RULES.iter().enumerate() {
                if let Some(new) = f(n) {
                    if new != *n {
                        out.push(make_act(ri, side, &p));
                    }
                }
            }
        }
    }
    for side in 0u8..2 {
        let tree = if side == 0 { &s.lhs } else { &s.rhs };
        let n = terms(tree).len();
        for i in 0..n {
            if move_term(s, side, i).is_some() {
                out.push(ActD::MoveTerm { side, index: i });
            }
        }
    }
    let mut ks: Vec<Rational> = Vec::new();
    if let Ok((ml, _)) = affine(&s.lhs) {
        if let Some((_, c)) = ml.iter().find(|(v, _)| *v == s.var) {
            if *c != zero() {
                if let Ok(k) = one().div(*c) {
                    if k != one() {
                        ks.push(k);
                    }
                }
            }
        }
    }
    if let Ok((mr, _)) = affine(&s.rhs) {
        if let Some((_, c)) = mr.iter().find(|(v, _)| *v == s.var) {
            if *c != zero() {
                if let Ok(k) = one().div(*c) {
                    if k != one() && !ks.iter().any(|x| *x == k) {
                        ks.push(k);
                    }
                }
            }
        }
    }
    for k in ks {
        if scale_state(s, k).is_some() {
            out.push(ActD::Scale { k });
        }
    }
    if s.lhs != s.rhs {
        out.push(ActD::SwapSides);
    }
    out
}

fn apply_rule(
    s: &StateD,
    side: u8,
    path: &[u8],
    f: fn(&ExprD) -> Option<ExprD>,
) -> Result<StateD> {
    let tree = if side == 0 { &s.lhs } else { &s.rhs };
    let n = node_at(tree, path)
        .ok_or_else(|| Error::State("r2 expr-d: no node at the path".to_string()))?;
    let new = f(n).ok_or_else(|| Error::State("r2 expr-d: rule not applicable".to_string()))?;
    if new == *n {
        return Err(Error::State("r2 expr-d: the rule leaves the node unchanged".into()));
    }
    let nt = replace_at(tree, path, new)
        .ok_or_else(|| Error::State("r2 expr-d: the path could not be replaced".to_string()))?;
    Ok(if side == 0 {
        StateD {
            lhs: nt,
            rhs: s.rhs.clone(),
            var: s.var,
        }
    } else {
        StateD {
            lhs: s.lhs.clone(),
            rhs: nt,
            var: s.var,
        }
    })
}

/// The executor: apply one action, or an error when it is not applicable.
pub fn apply(s: &StateD, a: &ActD) -> Result<StateD> {
    match a {
        ActD::FoldConst { side, path } => apply_rule(s, *side, path, rule_fold_const),
        ActD::Simplify { side, path } => apply_rule(s, *side, path, rule_simplify),
        ActD::Expand { side, path } => apply_rule(s, *side, path, rule_expand),
        ActD::Factor { side, path } => apply_rule(s, *side, path, rule_factor),
        ActD::Commute { side, path } => apply_rule(s, *side, path, rule_commute),
        ActD::FoldChain { side, path } => apply_rule(s, *side, path, rule_fold_chain),
        ActD::Collect { side, path } => apply_rule(s, *side, path, rule_collect),
        ActD::MoveTerm { side, index } => move_term(s, *side, *index)
            .ok_or_else(|| Error::State("r2 expr-d: term move not applicable".to_string())),
        ActD::Scale { k } => scale_state(s, *k)
            .ok_or_else(|| Error::State("r2 expr-d: scale not applicable".to_string())),
        ActD::SwapSides => {
            if s.lhs == s.rhs {
                Err(Error::State("r2 expr-d: the sides are equal".into()))
            } else {
                Ok(StateD {
                    lhs: s.rhs.clone(),
                    rhs: s.lhs.clone(),
                    var: s.var,
                })
            }
        }
    }
}

/// Legality: the action is applicable in the state.
pub fn is_legal(s: &StateD, a: &ActD) -> bool {
    apply(s, a).is_ok()
}

/// Replay a derivation, returning the final state or an error at the first illegal step.
pub fn replay(s: &StateD, plan: &[ActD]) -> Result<StateD> {
    let mut cur = s.clone();
    for a in plan {
        cur = apply(&cur, a)?;
    }
    Ok(cur)
}

// ------------------------------------------------------------ oracle (BFS) ----

/// The result of a breadth-first search from a state.
#[derive(Clone)]
pub struct Oracle {
    /// The shortest derivation length to a solved state.
    pub opt: usize,
    /// The distance of every state reached within `opt` (distance from the root).
    pub dist: HashMap<StateD, usize>,
    /// The shortest remaining distance to a solved state, for every state in the ball of
    /// radius `opt` around the root. A state whose continuation would have to leave the
    /// ball is absent: every optimal continuation stays inside it.
    pub rem: HashMap<StateD, usize>,
    /// The number of states expanded.
    pub expanded: usize,
}

/// Breadth-first search: shortest derivation length and the distance of every state
/// within that depth. `None` when no solved state is reachable within the search limits.
///
/// The search also records the edges it traverses (from a state of depth `d < opt` to
/// each of its successors in the ball), so the reverse breadth-first search that yields
/// `rem` no longer has to expand every state of the ball a second time: it walks the
/// recorded edges. The result — `opt`, `dist` and `rem` — is exactly the same.
pub fn oracle(s: &StateD) -> Option<Oracle> {
    if is_solved(s) {
        let mut dist: HashMap<StateD, usize> = HashMap::new();
        dist.insert(s.clone(), 0);
        let mut rem: HashMap<StateD, usize> = HashMap::new();
        rem.insert(s.clone(), 0usize);
        return Some(Oracle {
            opt: 0,
            dist,
            rem,
            expanded: 0,
        });
    }
    let mut states: Vec<StateD> = vec![s.clone()];
    let mut depth: Vec<usize> = vec![0];
    let mut idx: HashMap<StateD, usize> = HashMap::new();
    idx.insert(s.clone(), 0);
    let mut q: VecDeque<usize> = VecDeque::new();
    q.push_back(0);
    let mut edges: Vec<(u32, u32)> = Vec::new();
    let mut found: Option<usize> = None;
    let mut expanded = 0usize;
    while let Some(i) = q.pop_front() {
        let d = depth[i];
        if let Some(f) = found {
            if d >= f {
                break;
            }
        }
        if d >= ORACLE_DEPTH {
            continue;
        }
        expanded += 1;
        if expanded > ORACLE_CAP {
            return None;
        }
        let cands = candidates(&states[i]);
        for a in cands.iter() {
            let next = match apply(&states[i], a) {
                Ok(n) => n,
                Err(_) => continue,
            };
            let known = idx.get(&next).copied();
            match known {
                Some(j) => edges.push((i as u32, j as u32)),
                None => {
                    let j = states.len();
                    idx.insert(next.clone(), j);
                    states.push(next);
                    depth.push(d + 1);
                    if states.len() > ORACLE_STATES {
                        return None;
                    }
                    edges.push((i as u32, j as u32));
                    if is_solved(&states[j]) {
                        if found.is_none() {
                            found = Some(d + 1);
                        }
                    } else {
                        let push = match found {
                            None => true,
                            Some(f) => d + 1 < f,
                        };
                        if push {
                            q.push_back(j);
                        }
                    }
                }
            }
        }
    }
    let f = found?;
    let n = states.len();
    // reverse adjacency of the recorded edges, as a compressed row structure
    let mut off: Vec<usize> = vec![0; n + 1];
    for &(_, to) in edges.iter() {
        off[to as usize + 1] += 1;
    }
    for i in 0..n {
        off[i + 1] += off[i];
    }
    let mut cursor = off.clone();
    let mut from: Vec<u32> = vec![0; edges.len()];
    for &(a, to) in edges.iter() {
        let p = cursor[to as usize];
        from[p] = a;
        cursor[to as usize] += 1;
    }
    // shortest remaining distance to a solved state, inside the ball
    let mut remd: Vec<usize> = vec![usize::MAX; n];
    let mut q2: VecDeque<usize> = VecDeque::new();
    for i in 0..n {
        if depth[i] == f && is_solved(&states[i]) {
            remd[i] = 0;
            q2.push_back(i);
        }
    }
    while let Some(x) = q2.pop_front() {
        let r = remd[x];
        for p in off[x]..off[x + 1] {
            let pred = from[p] as usize;
            if remd[pred] == usize::MAX {
                remd[pred] = r + 1;
                q2.push_back(pred);
            }
        }
    }
    let mut rem: HashMap<StateD, usize> = HashMap::new();
    for i in 0..n {
        if remd[i] != usize::MAX {
            rem.insert(states[i].clone(), remd[i]);
        }
    }
    let mut dist: HashMap<StateD, usize> = HashMap::with_capacity(n);
    for (i, st) in states.into_iter().enumerate() {
        dist.insert(st, depth[i]);
    }
    Some(Oracle {
        opt: f,
        dist,
        rem,
        expanded,
    })
}

/// The set of optimal first actions of a state, given an oracle built from it.
pub fn optimal_actions(o: &Oracle, s: &StateD) -> Vec<ActD> {
    let r = match o.rem.get(s) {
        Some(x) => *x,
        None => return Vec::new(),
    };
    if r == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for a in candidates(s) {
        if let Ok(next) = apply(s, &a) {
            if o.rem.get(&next) == Some(&(r - 1)) {
                out.push(a);
            }
        }
    }
    out
}

/// One shortest plan from a state, following the first optimal action at each step.
pub fn oracle_plan(o: &Oracle, s: &StateD) -> Option<Vec<ActD>> {
    let mut cur = s.clone();
    let mut plan = Vec::new();
    for _ in 0..=o.opt {
        if is_solved(&cur) {
            return Some(plan);
        }
        let acts = optimal_actions(o, &cur);
        let a = acts.into_iter().next()?;
        cur = apply(&cur, &a).ok()?;
        plan.push(a);
    }
    if is_solved(&cur) {
        Some(plan)
    } else {
        None
    }
}

/// The reference planner: the first optimal action of a state (it runs the oracle).
pub fn reference(s: &StateD) -> Option<ActD> {
    let o = oracle(s)?;
    optimal_actions(&o, s).into_iter().next()
}

// --------------------------------------------------------- non-search score ----

/// Number of nodes that `Expand` could act on.
pub fn expandable(e: &ExprD) -> usize {
    let mut n = 0usize;
    if let Some((_, inner)) = const_mul(e) {
        if matches!(inner, ExprD::Add(..) | ExprD::Sub(..)) {
            n += 1;
        }
    }
    if let Some((_, inner)) = const_div(e) {
        if matches!(inner, ExprD::Add(..) | ExprD::Sub(..)) {
            n += 1;
        }
    }
    if let ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) = e {
        n += expandable(a) + expandable(b);
    }
    n
}

/// Number of additive chains that still have two or more constant terms.
pub fn foldable(e: &ExprD) -> usize {
    let mut n = 0usize;
    if matches!(e, ExprD::Add(..) | ExprD::Sub(..)) {
        let c = terms(e)
            .iter()
            .filter(|(_, x)| matches!(x, ExprD::Const(_)))
            .count();
        if c >= 2 {
            n += 1;
        }
    }
    if let ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) = e {
        n += foldable(a) + foldable(b);
    }
    n
}

/// A structural "distance from solved" proxy. It uses no search: it only counts terms
/// and unresolved structures. Lower is better; a solved state has a negative value.
pub fn proxy(s: &StateD) -> f64 {
    if is_solved(s) {
        return -50.0;
    }
    let tl = terms(&s.lhs);
    let tr = terms(&s.rhs);
    let vl = tl.iter().filter(|(_, x)| x.contains_var(s.var)).count() as f64;
    let vr = tr.iter().filter(|(_, x)| x.contains_var(s.var)).count() as f64;
    let cl = tl.iter().filter(|(_, x)| matches!(x, ExprD::Const(_))).count() as f64;
    let cr = tr.iter().filter(|(_, x)| matches!(x, ExprD::Const(_))).count() as f64;
    let mut p = 0.0;
    if vr > 0.0 {
        p += 2.0;
    }
    p += (vl - 1.0).max(0.0);
    p += cl;
    p += vr;
    p += (cr - 1.0).max(0.0);
    p += expandable(&s.lhs) as f64 + expandable(&s.rhs) as f64;
    p += foldable(&s.lhs) as f64 + foldable(&s.rhs) as f64;
    p
}

// ----------------------------------------------------- independent checker ----

/// The independent exact-rational checker. It has its own `i128` fractions, its own
/// traversal, its own affine arithmetic and its own goal test; it never calls the
/// executor, the candidate enumerator, the policies or the oracle.
pub mod check_d {
    use super::{ExprD, StateD};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    struct Fr {
        n: i128,
        d: i128,
    }

    fn gcd(a: i128, b: i128) -> i128 {
        let (mut x, mut y) = (a.abs(), b.abs());
        while y != 0 {
            let t = x % y;
            x = y;
            y = t;
        }
        if x == 0 {
            1
        } else {
            x
        }
    }

    fn fr(n: i128, d: i128) -> Result<Fr, String> {
        if d == 0 {
            return Err("checker: zero denominator".to_string());
        }
        let g = gcd(n, d);
        let (mut nn, mut dd) = (n / g, d / g);
        if dd < 0 {
            nn = -nn;
            dd = -dd;
        }
        Ok(Fr { n: nn, d: dd })
    }

    fn fadd(a: Fr, b: Fr) -> Result<Fr, String> {
        fr(a.n * b.d + b.n * a.d, a.d * b.d)
    }

    fn fsub(a: Fr, b: Fr) -> Result<Fr, String> {
        fr(a.n * b.d - b.n * a.d, a.d * b.d)
    }

    fn fmul(a: Fr, b: Fr) -> Result<Fr, String> {
        fr(a.n * b.n, a.d * b.d)
    }

    fn fdiv(a: Fr, b: Fr) -> Result<Fr, String> {
        if b.n == 0 {
            return Err("checker: division by zero".to_string());
        }
        fr(a.n * b.d, a.d * b.n)
    }

    fn fzero() -> Fr {
        Fr { n: 0, d: 1 }
    }

    fn fone() -> Fr {
        Fr { n: 1, d: 1 }
    }

    fn fneg(a: Fr) -> Fr {
        Fr { n: -a.n, d: a.d }
    }

    /// An affine form: sorted (variable, coefficient) pairs plus a constant.
    type Aff = (Vec<(u32, Fr)>, Fr);

    fn aff_add(a: &Aff, b: &Aff) -> Result<Aff, String> {
        let mut m = a.0.clone();
        for (v, c) in b.0.iter() {
            let mut found = false;
            for e in m.iter_mut() {
                if e.0 == *v {
                    e.1 = fadd(e.1, *c)?;
                    found = true;
                    break;
                }
            }
            if !found {
                m.push((*v, *c));
            }
        }
        m.retain(|(_, c)| c.n != 0);
        m.sort_by_key(|(v, _)| *v);
        Ok((m, fadd(a.1, b.1)?))
    }

    fn aff_neg(a: &Aff) -> Aff {
        (
            a.0.iter().map(|(v, c)| (*v, fneg(*c))).collect(),
            fneg(a.1),
        )
    }

    fn aff_scale(a: &Aff, k: Fr) -> Result<Aff, String> {
        let mut m = Vec::new();
        for (v, c) in a.0.iter() {
            let s = fmul(*c, k)?;
            if s.n != 0 {
                m.push((*v, s));
            }
        }
        Ok((m, fmul(a.1, k)?))
    }

    fn aff_of(e: &ExprD) -> Result<Aff, String> {
        match e {
            ExprD::Const(c) => Ok((Vec::new(), fr(c.num() as i128, c.den() as i128)?)),
            ExprD::Var(v) => Ok((vec![(*v, fone())], fzero())),
            ExprD::Add(a, b) => {
                let x = aff_of(a)?;
                let y = aff_of(b)?;
                aff_add(&x, &y)
            }
            ExprD::Sub(a, b) => {
                let x = aff_of(a)?;
                let y = aff_of(b)?;
                aff_add(&x, &aff_neg(&y))
            }
            ExprD::Mul(a, b) => match (&**a, &**b) {
                (ExprD::Const(c), other) => {
                    let k = fr(c.num() as i128, c.den() as i128)?;
                    aff_scale(&aff_of(other)?, k)
                }
                (other, ExprD::Const(c)) => {
                    let k = fr(c.num() as i128, c.den() as i128)?;
                    aff_scale(&aff_of(other)?, k)
                }
                _ => Err("checker: product of two non-constant expressions".to_string()),
            },
            ExprD::Div(a, b) => match &**b {
                ExprD::Const(c) => {
                    if c.num() == 0 {
                        return Err("checker: division by zero".to_string());
                    }
                    let k = fr(c.num() as i128, c.den() as i128)?;
                    aff_scale(&aff_of(a)?, fdiv(fone(), k)?)
                }
                _ => Err("checker: division by a non-constant".to_string()),
            },
        }
    }

    /// The affine difference of an equation state.
    fn diff_of(s: &StateD) -> Result<Aff, String> {
        let l = aff_of(&s.lhs)?;
        let r = aff_of(&s.rhs)?;
        aff_add(&l, &aff_neg(&r))
    }

    fn is_zero(a: &Aff) -> bool {
        a.0.is_empty() && a.1.n == 0
    }

    /// The checker's own solved-form test: `Var(var) = Const`.
    pub fn solved_form(s: &StateD) -> Option<(u32, i128, i128)> {
        match (&s.lhs, &s.rhs) {
            (ExprD::Var(v), ExprD::Const(c)) if *v == s.var => {
                let q = fr(c.num() as i128, c.den() as i128).unwrap_or(fzero());
                Some((*v, q.n, q.d))
            }
            _ => None,
        }
    }

    /// True when `next` preserves the solution set of `prev`, i.e. the affine difference
    /// of `next` is a nonzero rational multiple of the affine difference of `prev`.
    pub fn sound_step(prev: &StateD, next: &StateD) -> bool {
        let a = match diff_of(prev) {
            Ok(x) => x,
            Err(_) => return false,
        };
        let b = match diff_of(next) {
            Ok(x) => x,
            Err(_) => return false,
        };
        if is_zero(&a) || is_zero(&b) {
            return false;
        }
        let (key, pv) = match a.0.iter().find(|(_, c)| c.n != 0) {
            Some((v, c)) => (Some(*v), *c),
            None => (None, a.1),
        };
        let cv = match key {
            Some(v) => b
                .0
                .iter()
                .find(|(w, _)| *w == v)
                .map(|(_, c)| *c)
                .unwrap_or(fzero()),
            None => b.1,
        };
        let k = match fdiv(cv, pv) {
            Ok(x) => x,
            Err(_) => return false,
        };
        if k.n == 0 {
            return false;
        }
        match aff_scale(&a, k) {
            Ok(s) => s.0 == b.0 && s.1 == b.1,
            Err(_) => false,
        }
    }

    /// Check one derivation: `initial`, then one state per step. Returns the solution.
    pub fn check_derivation(initial: &StateD, steps: &[StateD]) -> Result<(i128, i128), String> {
        let mut prev = diff_of(initial)?;
        if is_zero(&prev) {
            return Err("checker: the initial equation is an identity".to_string());
        }
        for (i, st) in steps.iter().enumerate() {
            let cur = diff_of(st)?;
            // the scale factor k is read from the first nonzero component of the
            // previous difference (a variable coefficient, or the constant term)
            let (key, pv) = match prev.0.iter().find(|(_, c)| c.n != 0) {
                Some((v, c)) => (Some(*v), *c),
                None => (None, prev.1),
            };
            let cv = match key {
                Some(v) => cur
                    .0
                    .iter()
                    .find(|(w, _)| *w == v)
                    .map(|(_, c)| *c)
                    .unwrap_or(fzero()),
                None => cur.1,
            };
            let k = fdiv(cv, pv)?;
            if k.n == 0 {
                return Err(format!("checker: step {} multiplied by zero", i + 1));
            }
            let scaled = aff_scale(&prev, k)?;
            if scaled.0 != cur.0 || scaled.1 != cur.1 {
                return Err(format!(
                    "checker: step {} does not preserve the solution set",
                    i + 1
                ));
            }
            prev = cur;
        }
        let last = steps.last().unwrap_or(initial);
        let (var, value) = match solved_form(last) {
            Some((v, n, d)) => (v, fr(n, d)?),
            None => return Err("checker: the final state is not the form var = const".into()),
        };
        // the value must satisfy the original equation
        let d0 = diff_of(initial)?;
        let coef = d0
            .0
            .iter()
            .find(|(v, _)| *v == var)
            .map(|(_, c)| *c)
            .unwrap_or(fzero());
        if coef.n == 0 {
            return Err("checker: the equation does not determine the variable".into());
        }
        let at = fadd(fmul(coef, value)?, d0.1)?;
        if at.n != 0 {
            return Err("checker: the reported value does not satisfy the equation".into());
        }
        Ok((value.n, value.d))
    }
}
