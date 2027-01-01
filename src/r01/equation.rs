//! R01 minimal pilot — equation state, actions, legality and the production executor.
//!
//! One-variable linear equations are term multisets on two sides of an equality. A term
//! has an opaque `id`, a kind (variable or constant) and an exact rational coefficient.
//! Zero-valued terms are never stored; ids are unique within a state.
//!
//! Four primitive actions, one atomic transition each:
//!
//! * [`Action::Combine`] — combine two same-kind terms on the same side; the pair is
//!   removed when the sum is zero, otherwise the combined term keeps the smaller id;
//! * [`Action::Move`] — move one term to the opposite side and negate its coefficient;
//! * [`Action::Scale`] — allowed only when the selected term is the sole variable term
//!   and is on the left: multiply every coefficient by its reciprocal (exact rational);
//! * [`Action::Stop`] — allowed only at the canonical goal `x = c` (right side empty
//!   when `c = 0`).
//!
//! The coefficients are exact [`Rational`] values: the generated equations are integer
//! (the spec's "integer coefficient") but [`Action::Scale`] produces rationals, so the
//! state holds rationals throughout and no rounding ever happens.

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

/// The action budget of the pilot: a trace longer than this is a failure.
pub const BUDGET: usize = 24;

/// The kind of a term.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    /// The unknown `x`.
    Var,
    /// A known constant.
    Const,
}

/// Which side of the equality a term is on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Side {
    /// The left-hand side.
    Left,
    /// The right-hand side.
    Right,
}

/// One term of the equation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Term {
    /// Opaque identity, unique within a state.
    pub id: u32,
    /// Variable or constant.
    pub kind: Kind,
    /// Exact coefficient (never zero).
    pub coeff: Rational,
}

/// The equation: two lists of terms.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct State {
    /// Left-hand terms.
    pub left: Vec<Term>,
    /// Right-hand terms.
    pub right: Vec<Term>,
}

/// One primitive action.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Combine two same-kind terms on one side. `a <= b`.
    Combine {
        /// The side the two terms are on.
        side: Side,
        /// First term id (`a <= b`).
        a: u32,
        /// Second term id.
        b: u32,
    },
    /// Move one term to the opposite side and negate its coefficient.
    Move {
        /// The term id.
        id: u32,
    },
    /// Multiply both sides by the reciprocal of the sole left variable term.
    Scale {
        /// The term id.
        id: u32,
    },
    /// Finish: legal only at the canonical goal.
    Stop,
}

impl State {
    /// The term with `id`, and the side it is on.
    pub fn find(&self, id: u32) -> Option<(Side, Term)> {
        if let Some(t) = self.left.iter().find(|t| t.id == id) {
            return Some((Side::Left, *t));
        }
        self.right.iter().find(|t| t.id == id).map(|t| (Side::Right, *t))
    }

    /// The number of terms on both sides.
    pub fn len(&self) -> usize {
        self.left.len() + self.right.len()
    }

    /// True when the state holds no terms (never produced by the generator).
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The canonical goal: left is the single variable term with coefficient 1; the
    /// right is empty or a single constant.
    pub fn is_goal(&self) -> bool {
        if self.left.len() != 1 {
            return false;
        }
        let t = &self.left[0];
        if t.kind != Kind::Var || t.coeff != Rational::from_int(1) {
            return false;
        }
        match self.right.len() {
            0 => true,
            1 => self.right[0].kind == Kind::Const,
            _ => false,
        }
    }

    /// Order-free identity of the state, for equality and deduplication.
    pub fn canonical(&self) -> Vec<(u8, u32, u8, i64, i64)> {
        let mut out: Vec<(u8, u32, u8, i64, i64)> = Vec::with_capacity(self.len());
        for (side, list) in [(0u8, &self.left), (1u8, &self.right)] {
            for t in list {
                let k = if t.kind == Kind::Var { 0u8 } else { 1u8 };
                out.push((side, t.id, k, t.coeff.num(), t.coeff.den()));
            }
        }
        out.sort_unstable();
        out
    }

    /// The four integer aggregates of a generated equation:
    /// `(left variable sum, right variable sum, left constant sum, right constant sum)`.
    ///
    /// `None` when any coefficient is not an integer (a scaled state).
    pub fn aggregate(&self) -> Option<(i64, i64, i64, i64)> {
        let mut lv = 0i64;
        let mut rv = 0i64;
        let mut lc = 0i64;
        let mut rc = 0i64;
        for t in &self.left {
            if !t.coeff.is_integer() {
                return None;
            }
            let c = t.coeff.as_int().ok()?;
            match t.kind {
                Kind::Var => lv += c,
                Kind::Const => lc += c,
            }
        }
        for t in &self.right {
            if !t.coeff.is_integer() {
                return None;
            }
            let c = t.coeff.as_int().ok()?;
            match t.kind {
                Kind::Var => rv += c,
                Kind::Const => rc += c,
            }
        }
        Some((lv, rv, lc, rc))
    }

    /// The net variable coefficient of the equation (`left - right`).
    pub fn net_var_coeff(&self) -> Result<i64> {
        let (lv, rv, _, _) = self
            .aggregate()
            .ok_or_else(|| Error::State("net_var_coeff: non-integer coefficient".into()))?;
        Ok(lv - rv)
    }
}

/// A fresh opaque id for `state`: one more than the largest id it holds.
pub fn next_id(state: &State) -> u32 {
    let mut m = 0u32;
    let mut any = false;
    for t in state.left.iter().chain(state.right.iter()) {
        if !any || t.id > m {
            m = t.id;
            any = true;
        }
    }
    if any {
        m + 1
    } else {
        0
    }
}

/// The id-free multiset of a state: sorted `(side, kind, num, den)`.
///
/// Two states with the same signature are isomorphic (they differ only in opaque ids),
/// which is what makes two pointer choices "semantically equivalent" for teacher
/// forcing.
pub fn signature(state: &State) -> Vec<(u8, u8, i64, i64)> {
    let mut out: Vec<(u8, u8, i64, i64)> = Vec::with_capacity(state.len());
    for (side, list) in [(0u8, &state.left), (1u8, &state.right)] {
        for t in list {
            let k = if t.kind == Kind::Var { 0u8 } else { 1u8 };
            out.push((side, k, t.coeff.num(), t.coeff.den()));
        }
    }
    out.sort_unstable();
    out
}

/// Every candidate action of `state`, in a fixed order.
///
/// The list includes actions that are **not legal** (a combine of two different kinds,
/// a scale when the condition does not hold, a premature stop): the policy scores every
/// candidate and must learn which ones are legal, so an invalid action stays a visible
/// failure in the rollout metrics.
pub fn candidates(state: &State) -> Vec<Action> {
    let mut out = Vec::new();
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                let (a, b) = (list[i].id.min(list[j].id), list[i].id.max(list[j].id));
                out.push(Action::Combine { side, a, b });
            }
        }
    }
    for t in &state.left {
        out.push(Action::Move { id: t.id });
    }
    for t in &state.right {
        out.push(Action::Move { id: t.id });
    }
    for t in &state.left {
        out.push(Action::Scale { id: t.id });
    }
    for t in &state.right {
        out.push(Action::Scale { id: t.id });
    }
    out.push(Action::Stop);
    out
}

/// True when `action` is legal in `state`.
pub fn is_legal(state: &State, action: &Action) -> bool {
    match *action {
        Action::Stop => state.is_goal(),
        Action::Combine { side, a, b } => {
            if a == b {
                return false;
            }
            let list = if side == Side::Left { &state.left } else { &state.right };
            let ta = list.iter().find(|t| t.id == a);
            let tb = list.iter().find(|t| t.id == b);
            match (ta, tb) {
                (Some(x), Some(y)) => x.kind == y.kind,
                _ => false,
            }
        }
        Action::Move { id } => state.find(id).is_some(),
        Action::Scale { id } => {
            // The written rule: the selected term is a nonzero variable term on the
            // LEFT and the only variable term in the WHOLE equation (both sides).
            // Constants may remain anywhere.
            let t = match state.left.iter().find(|t| t.id == id) {
                Some(t) => t,
                None => return false,
            };
            if t.kind != Kind::Var || t.coeff == Rational::from_int(0) {
                return false;
            }
            let vars = state.left.iter().filter(|x| x.kind == Kind::Var).count()
                + state.right.iter().filter(|x| x.kind == Kind::Var).count();
            vars == 1
        }
    }
}

/// The legal actions of `state` (a subset of [`candidates`]).
pub fn legal_actions(state: &State) -> Vec<Action> {
    candidates(state).into_iter().filter(|a| is_legal(state, a)).collect()
}

/// The production transition executor: apply one legal action.
///
/// An illegal action is [`Error::State`] and leaves nothing half-applied (the input is
/// never mutated).
pub fn apply(state: &State, action: &Action) -> Result<State> {
    if !is_legal(state, action) {
        return Err(Error::State(format!(
            "r01: illegal action {action:?} in a state with {} terms",
            state.len()
        )));
    }
    match *action {
        Action::Stop => Ok(state.clone()),
        Action::Combine { side, a, b } => {
            let (lo, hi) = (a.min(b), a.max(b));
            let (mut left, mut right) = (state.left.clone(), state.right.clone());
            let list = if side == Side::Left { &mut left } else { &mut right };
            let ta = match list.iter().find(|t| t.id == lo) {
                Some(t) => *t,
                None => return Err(Error::State("r01: combine: first id not found".into())),
            };
            let tb = match list.iter().find(|t| t.id == hi) {
                Some(t) => *t,
                None => return Err(Error::State("r01: combine: second id not found".into())),
            };
            let sum = ta.coeff.add(tb.coeff)?;
            list.retain(|t| t.id != lo && t.id != hi);
            if sum != Rational::from_int(0) {
                // the combined term gets a fresh opaque id (the amended specification:
                // "replace them with one term with a fresh opaque ID")
                let fresh = next_id(state);
                list.push(Term { id: fresh, kind: ta.kind, coeff: sum });
            }
            list.sort_unstable_by_key(|t| t.id);
            Ok(State { left, right })
        }
        Action::Move { id } => {
            let (side, t) = match state.find(id) {
                Some(x) => x,
                None => return Err(Error::State("r01: move: id not found".into())),
            };
            let neg = Rational::from_int(0).sub(t.coeff)?;
            let moved = Term { id, kind: t.kind, coeff: neg };
            let mut left: Vec<Term> = state.left.iter().copied().filter(|x| x.id != id).collect();
            let mut right: Vec<Term> = state.right.iter().copied().filter(|x| x.id != id).collect();
            if side == Side::Left {
                right.push(moved);
                right.sort_unstable_by_key(|x| x.id);
            } else {
                left.push(moved);
                left.sort_unstable_by_key(|x| x.id);
            }
            Ok(State { left, right })
        }
        Action::Scale { id } => {
            let c = match state.left.iter().find(|t| t.id == id) {
                Some(t) => t.coeff,
                None => {
                    return Err(Error::State(
                        "r01: scale: the selected term is not on the left".into(),
                    ))
                }
            };
            let mut left = Vec::with_capacity(state.left.len());
            for x in &state.left {
                left.push(Term { id: x.id, kind: x.kind, coeff: x.coeff.div(c)? });
            }
            let mut right = Vec::with_capacity(state.right.len());
            for x in &state.right {
                right.push(Term { id: x.id, kind: x.kind, coeff: x.coeff.div(c)? });
            }
            Ok(State { left, right })
        }
    }
}
