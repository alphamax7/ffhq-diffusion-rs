//! R2-00 — exact-rational linear equations in one variable.
//!
//! Typed state and typed actions, the production executor, the canonical reference
//! solver, an independently written rule-based policy, and a **separately implemented
//! checker** (its own fraction arithmetic over `i128` and its own legality code — it
//! never calls the executor or the reference solver).
//!
//! Schema (version [`SCHEMA_VERSION`]):
//!
//! * a [`State`] is a left and a right list of [`Term`]s; a term is an opaque `id`, a
//!   [`Kind`] (variable or constant) and an exact [`Rational`] coefficient;
//! * zero-valued terms are never stored; ids are unique in a state and are pointers
//!   only (never features);
//! * actions: [`Action::CombineLikeTerms`] (two same-kind terms on one side),
//!   [`Action::MoveTerm`] (transfer and negate), [`Action::ScaleBothSides`] (reciprocal
//!   of the selected variable term, legal only when it is the only variable term of the
//!   whole equation), [`Action::Stop`] (only at the canonical solved form).
//!
//! Terminal classification is explicit for all three cases (unique solution, no
//! solution, infinitely many solutions).

use crate::core::error::{Error, Result};
use crate::reasoning::rational::Rational;

/// Version of the math schema (states, actions, serialization).
pub const SCHEMA_VERSION: u32 = 1;

/// Term kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Kind {
    /// The variable term.
    Var,
    /// A constant term.
    Const,
}

/// Which side of the equation a term sits on.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Side {
    /// Left-hand side.
    Left,
    /// Right-hand side.
    Right,
}

/// One term: opaque id, kind, exact coefficient.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Term {
    /// Opaque pointer used by the actions; never a model feature.
    pub id: u32,
    /// Variable or constant.
    pub kind: Kind,
    /// Exact coefficient (never zero).
    pub coeff: Rational,
}

/// A linear equation state.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct State {
    /// Terms on the left.
    pub left: Vec<Term>,
    /// Terms on the right.
    pub right: Vec<Term>,
}

/// The typed action schema.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Action {
    /// Combine two same-kind terms on one side (`a != b`).
    CombineLikeTerms {
        /// The side that holds both terms.
        side: Side,
        /// First term id.
        a: u32,
        /// Second term id.
        b: u32,
    },
    /// Move a term to the other side and negate its coefficient.
    MoveTerm {
        /// The term id.
        id: u32,
    },
    /// Multiply both sides by the reciprocal of the selected variable term.
    ScaleBothSides {
        /// The selected variable term (the only variable term of the equation, on the left).
        id: u32,
    },
    /// Terminate: legal only in the canonical solved form.
    Stop,
}

/// The three terminal cases of a linear equation.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Terminal {
    /// `A x = B` with `A != 0`: the unique root.
    Unique(Rational),
    /// `0 x = B` with `B != 0`.
    NoSolution,
    /// `0 x = 0`.
    InfinitelyMany,
}

impl State {
    /// The term with `id`, with the side it is on.
    pub fn find(&self, id: u32) -> Option<(Side, Term)> {
        if let Some(t) = self.left.iter().find(|t| t.id == id) {
            return Some((Side::Left, *t));
        }
        self.right.iter().find(|t| t.id == id).map(|t| (Side::Right, *t))
    }

    /// The number of terms in the state.
    pub fn len(&self) -> usize {
        self.left.len() + self.right.len()
    }

    /// True when the state is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The canonical solved form: left is the single variable with coefficient 1 and the
    /// right is empty or a single constant.
    pub fn is_goal(&self) -> bool {
        self.left.len() == 1
            && self.left[0].kind == Kind::Var
            && self.left[0].coeff == Rational::from_int(1)
            && (self.right.is_empty()
                || (self.right.len() == 1 && self.right[0].kind == Kind::Const))
    }

    /// The linear form `A x = B` of the state: `A` is the net variable coefficient and
    /// `B` the net constant.
    pub fn linear_form(&self) -> Result<(Rational, Rational)> {
        let mut a = Rational::from_int(0);
        let mut b = Rational::from_int(0);
        for t in &self.left {
            if t.kind == Kind::Var {
                a = a.add(t.coeff)?;
            } else {
                b = b.sub(t.coeff)?;
            }
        }
        for t in &self.right {
            if t.kind == Kind::Var {
                a = a.sub(t.coeff)?;
            } else {
                b = b.add(t.coeff)?;
            }
        }
        Ok((a, b))
    }

    /// The terminal classification (unique root / no solution / infinitely many).
    pub fn classify(&self) -> Result<Terminal> {
        let (a, b) = self.linear_form()?;
        if a == Rational::from_int(0) {
            if b == Rational::from_int(0) {
                Ok(Terminal::InfinitelyMany)
            } else {
                Ok(Terminal::NoSolution)
            }
        } else {
            Ok(Terminal::Unique(b.div(a)?))
        }
    }

    /// The id-free multiset of the state: sorted `(side, kind, num, den)`.
    pub fn signature(&self) -> Vec<(u8, u8, i64, i64)> {
        let mut out: Vec<(u8, u8, i64, i64)> = Vec::with_capacity(self.len());
        for (side, list) in [(0u8, &self.left), (1u8, &self.right)] {
            for t in list {
                let k = if t.kind == Kind::Var { 0u8 } else { 1u8 };
                out.push((side, k, t.coeff.num(), t.coeff.den()));
            }
        }
        out.sort_unstable();
        out
    }

    /// A canonical text form (terms sorted by id) — the serialization used for hashing.
    pub fn to_text(&self) -> String {
        let mut l: Vec<Term> = self.left.clone();
        let mut r: Vec<Term> = self.right.clone();
        l.sort_unstable_by_key(|t| t.id);
        r.sort_unstable_by_key(|t| t.id);
        let f = |xs: &[Term]| -> String {
            xs.iter()
                .map(|t| {
                    format!(
                        "{}:{}{}",
                        t.id,
                        if t.kind == Kind::Var { "x" } else { "c" },
                        t.coeff.to_text()
                    )
                })
                .collect::<Vec<String>>()
                .join(",")
        };
        format!("L[{}]R[{}]", f(&l), f(&r))
    }
}

/// A fresh opaque id: one more than the largest id in the state (0 for an empty state).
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

/// Action legality, from the public preconditions only.
pub fn is_legal(state: &State, action: &Action) -> bool {
    match *action {
        Action::Stop => state.is_goal(),
        Action::CombineLikeTerms { side, a, b } => {
            if a == b {
                return false;
            }
            let list = if side == Side::Left { &state.left } else { &state.right };
            match (
                list.iter().find(|t| t.id == a),
                list.iter().find(|t| t.id == b),
            ) {
                (Some(x), Some(y)) => x.kind == y.kind,
                _ => false,
            }
        }
        Action::MoveTerm { id } => state.find(id).is_some(),
        Action::ScaleBothSides { id } => {
            // the written rule: the selected term is a nonzero variable term on the left
            // and the only variable term in the whole equation; constants may remain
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

/// The production executor: one atomic transition, `Error::State` when illegal.
pub fn apply(state: &State, action: &Action) -> Result<State> {
    if !is_legal(state, action) {
        return Err(Error::State(format!(
            "r2 math: illegal action {action:?} in state {}",
            state.to_text()
        )));
    }
    match *action {
        Action::Stop => Ok(state.clone()),
        Action::CombineLikeTerms { side, a, b } => {
            let (lo, hi) = (a.min(b), a.max(b));
            let mut left = state.left.clone();
            let mut right = state.right.clone();
            let list = if side == Side::Left { &mut left } else { &mut right };
            let ta = match list.iter().find(|t| t.id == lo) {
                Some(t) => *t,
                None => return Err(Error::State("r2 math: combine: missing term".into())),
            };
            let tb = match list.iter().find(|t| t.id == hi) {
                Some(t) => *t,
                None => return Err(Error::State("r2 math: combine: missing term".into())),
            };
            let sum = ta.coeff.add(tb.coeff)?;
            list.retain(|t| t.id != lo && t.id != hi);
            if sum != Rational::from_int(0) {
                let fresh = next_id(state);
                list.push(Term { id: fresh, kind: ta.kind, coeff: sum });
            }
            list.sort_unstable_by_key(|t| t.id);
            Ok(State { left, right })
        }
        Action::MoveTerm { id } => {
            let (side, t) = match state.find(id) {
                Some(x) => x,
                None => return Err(Error::State("r2 math: move: unknown id".into())),
            };
            let moved = Term { id: t.id, kind: t.kind, coeff: t.coeff.mul(Rational::from_int(-1))? };
            let mut left = state.left.clone();
            let mut right = state.right.clone();
            match side {
                Side::Left => {
                    left.retain(|x| x.id != id);
                    right.push(moved);
                    right.sort_unstable_by_key(|x| x.id);
                }
                Side::Right => {
                    right.retain(|x| x.id != id);
                    left.push(moved);
                    left.sort_unstable_by_key(|x| x.id);
                }
            }
            Ok(State { left, right })
        }
        Action::ScaleBothSides { id } => {
            let c = match state.left.iter().find(|t| t.id == id) {
                Some(t) => t.coeff,
                None => return Err(Error::State("r2 math: scale: the term is not on the left".into())),
            };
            let mut left = state.left.clone();
            let mut right = state.right.clone();
            for t in left.iter_mut() {
                t.coeff = t.coeff.div(c)?;
            }
            for t in right.iter_mut() {
                t.coeff = t.coeff.div(c)?;
            }
            Ok(State { left, right })
        }
    }
}

/// Every candidate action of the state, in a fixed order (mechanical: current ids and
/// the public schema only, no oracle information).
pub fn candidates(state: &State) -> Vec<Action> {
    let mut out = Vec::new();
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                let (a, b) = (list[i].id.min(list[j].id), list[i].id.max(list[j].id));
                out.push(Action::CombineLikeTerms { side, a, b });
            }
        }
    }
    for t in &state.left {
        out.push(Action::MoveTerm { id: t.id });
    }
    for t in &state.right {
        out.push(Action::MoveTerm { id: t.id });
    }
    for t in &state.left {
        out.push(Action::ScaleBothSides { id: t.id });
    }
    for t in &state.right {
        out.push(Action::ScaleBothSides { id: t.id });
    }
    out.push(Action::Stop);
    out
}

// ---- canonical reference solver ------------------------------------------------------

fn rat_lt(a: Rational, b: Rational) -> bool {
    (a.num() as i128) * (b.den() as i128) < (b.num() as i128) * (a.den() as i128)
}

/// The canonical same-kind pair: smallest coefficient pair, then kind (variable first),
/// then side (left first), then ids — the id order only decides between pairs that are
/// semantically interchangeable.
fn canonical_pair(state: &State) -> Option<(Side, u32, u32)> {
    let mut best: Option<((Rational, Rational), u8, u8, u32, u32)> = None;
    for (side_rank, side) in [(0u8, Side::Left), (1u8, Side::Right)] {
        let list = if side == Side::Left { &state.left } else { &state.right };
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                if list[i].kind != list[j].kind {
                    continue;
                }
                let (mut ca, mut cb) = (list[i].coeff, list[j].coeff);
                if rat_lt(cb, ca) {
                    std::mem::swap(&mut ca, &mut cb);
                }
                let kind_rank: u8 = if list[i].kind == Kind::Var { 0 } else { 1 };
                let (mut a, mut b) = (list[i].id, list[j].id);
                if a > b {
                    std::mem::swap(&mut a, &mut b);
                }
                let better = match best {
                    None => true,
                    Some(((ba, bb), bk, bs, bia, bib)) => {
                        if rat_lt(ca, ba) {
                            true
                        } else if rat_lt(ba, ca) {
                            false
                        } else if rat_lt(cb, bb) {
                            true
                        } else if rat_lt(bb, cb) {
                            false
                        } else if kind_rank != bk {
                            kind_rank < bk
                        } else if side_rank != bs {
                            side_rank < bs
                        } else {
                            (a, b) < (bia, bib)
                        }
                    }
                };
                if better {
                    best = Some(((ca, cb), kind_rank, side_rank, a, b));
                }
            }
        }
    }
    best.map(|(_, _, side_rank, a, b)| {
        (if side_rank == 0 { Side::Left } else { Side::Right }, a, b)
    })
}

/// The next action of the deterministic reference solver (the canonical teacher trace).
pub fn reference_next(state: &State) -> Option<Action> {
    if state.is_goal() {
        return Some(Action::Stop);
    }
    if let Some((side, a, b)) = canonical_pair(state) {
        return Some(Action::CombineLikeTerms { side, a, b });
    }
    if let Some(id) = state
        .right
        .iter()
        .filter(|t| t.kind == Kind::Var)
        .map(|t| t.id)
        .min()
    {
        return Some(Action::MoveTerm { id });
    }
    if let Some(id) = state
        .left
        .iter()
        .filter(|t| t.kind == Kind::Const)
        .map(|t| t.id)
        .min()
    {
        return Some(Action::MoveTerm { id });
    }
    for t in &state.left {
        if t.kind == Kind::Var && t.coeff != Rational::from_int(1) {
            let a = Action::ScaleBothSides { id: t.id };
            if is_legal(state, &a) {
                return Some(a);
            }
        }
    }
    None
}

/// The full canonical reference trace, if it reaches the solved form within `budget`.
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

/// The independently written rule-based policy: it scans the term lists in their stored
/// order and has its own priority ladder. It is not the reference solver.
pub fn rule_based_next(state: &State) -> Option<Action> {
    if state.is_goal() {
        return Some(Action::Stop);
    }
    for (side, list) in [(Side::Left, &state.left), (Side::Right, &state.right)] {
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                if list[i].kind == list[j].kind {
                    let (a, b) = (list[i].id.min(list[j].id), list[i].id.max(list[j].id));
                    return Some(Action::CombineLikeTerms { side, a, b });
                }
            }
        }
    }
    for t in &state.right {
        if t.kind == Kind::Var {
            return Some(Action::MoveTerm { id: t.id });
        }
    }
    for t in &state.left {
        if t.kind == Kind::Const {
            return Some(Action::MoveTerm { id: t.id });
        }
    }
    for t in &state.left {
        if t.kind == Kind::Var && t.coeff != Rational::from_int(1) {
            return Some(Action::ScaleBothSides { id: t.id });
        }
    }
    None
}

// ---- the independent checker ---------------------------------------------------------

/// The independent checker: its own `i128` fraction arithmetic and its own legality and
/// transition code. It never calls [`apply`], [`is_legal`], [`reference_next`] or any
/// other function of this module's production path.
pub mod check {
    use super::{Action, Kind, Side, State, Term};
    use crate::core::error::{Error, Result};
    use crate::reasoning::rational::Rational;

    /// An exact fraction `n / d` in lowest terms with `d > 0`, on `i128`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct Frac {
        /// Numerator.
        pub n: i128,
        /// Denominator (positive).
        pub d: i128,
    }

    fn gcd(a: i128, b: i128) -> i128 {
        let (mut a, mut b) = (a.abs(), b.abs());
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
        /// Normalized fraction; the caller guarantees `d != 0`.
        pub fn norm(n: i128, d: i128) -> Frac {
            let (n, d) = if d < 0 { (-n, -d) } else { (n, d) };
            let g = gcd(n, d);
            Frac { n: n / g, d: d / g }
        }
        /// From a `Rational`.
        pub fn of(r: Rational) -> Frac {
            Frac { n: r.num() as i128, d: r.den() as i128 }
        }
        /// To a `Rational` (errors when it does not fit the crate's bounded rational).
        pub fn to_rational(self) -> Result<Rational> {
            Rational::new(self.n as i64, self.d as i64)
        }
        fn add(self, o: Frac) -> Frac {
            Frac::norm(self.n * o.d + o.n * self.d, self.d * o.d)
        }
        fn sub(self, o: Frac) -> Frac {
            Frac::norm(self.n * o.d - o.n * self.d, self.d * o.d)
        }
        fn mul(self, o: Frac) -> Frac {
            Frac::norm(self.n * o.n, self.d * o.d)
        }
        fn div(self, o: Frac) -> Frac {
            Frac::norm(self.n * o.d, self.d * o.n)
        }
        fn is_zero(self) -> bool {
            self.n == 0
        }
    }

    /// A checker-side term: `(id, kind 0=var/1=const, coefficient)`.
    pub type CT = (u32, u8, Frac);

    fn find(list: &[CT], id: u32) -> Option<usize> {
        list.iter().position(|t| t.0 == id)
    }

    fn is_goal(left: &[CT], right: &[CT]) -> bool {
        left.len() == 1
            && left[0].1 == 0
            && left[0].2 == Frac { n: 1, d: 1 }
            && (right.is_empty() || (right.len() == 1 && right[0].1 == 1))
    }

    fn root_of(left: &[CT], right: &[CT]) -> Result<Frac> {
        let mut a = Frac { n: 0, d: 1 };
        let mut b = Frac { n: 0, d: 1 };
        for t in left {
            if t.1 == 0 {
                a = a.add(t.2);
            } else {
                b = b.sub(t.2);
            }
        }
        for t in right {
            if t.1 == 0 {
                a = a.sub(t.2);
            } else {
                b = b.add(t.2);
            }
        }
        if a.is_zero() {
            return Err(Error::State("check: the equation has no unique root".into()));
        }
        Ok(b.div(a))
    }

    /// Apply one action to the checker's own state. Returns `true` when it was `Stop`.
    fn apply_one(left: &mut Vec<CT>, right: &mut Vec<CT>, action: Action, i: usize) -> Result<bool> {
        match action {
            Action::Stop => {
                if !is_goal(left, right) {
                    return Err(Error::State(format!("check: Stop at a non-goal state at step {i}")));
                }
                Ok(true)
            }
            Action::CombineLikeTerms { side, a, b } => {
                if a == b {
                    return Err(Error::State(format!("check: combine of one id at step {i}")));
                }
                let fresh = {
                    let mut m = 0u32;
                    let mut any = false;
                    for t in left.iter().chain(right.iter()) {
                        if !any || t.0 > m {
                            m = t.0;
                            any = true;
                        }
                    }
                    if any {
                        m + 1
                    } else {
                        0
                    }
                };
                let list = if side == Side::Left { left } else { right };
                let ia = match find(list, a) {
                    Some(k) => k,
                    None => return Err(Error::State(format!("check: unknown id {a} at step {i}"))),
                };
                let ib = match find(list, b) {
                    Some(k) => k,
                    None => return Err(Error::State(format!("check: unknown id {b} at step {i}"))),
                };
                if list[ia].1 != list[ib].1 {
                    return Err(Error::State(format!("check: mismatched kinds at step {i}")));
                }
                let kind = list[ia].1;
                let sum = list[ia].2.add(list[ib].2);
                let (lo, hi) = (list[ia].0.min(list[ib].0), list[ia].0.max(list[ib].0));
                let mut rest: Vec<CT> = list.iter().copied().filter(|t| t.0 != lo && t.0 != hi).collect();
                if !sum.is_zero() {
                    rest.push((fresh, kind, sum));
                }
                rest.sort_unstable_by_key(|t| t.0);
                *list = rest;
                Ok(false)
            }
            Action::MoveTerm { id } => {
                let il = find(left, id);
                let ir = find(right, id);
                match (il, ir) {
                    (Some(k), None) => {
                        let t = left.remove(k);
                        right.push((t.0, t.1, Frac { n: -t.2.n, d: t.2.d }));
                        right.sort_unstable_by_key(|x| x.0);
                    }
                    (None, Some(k)) => {
                        let t = right.remove(k);
                        left.push((t.0, t.1, Frac { n: -t.2.n, d: t.2.d }));
                        left.sort_unstable_by_key(|x| x.0);
                    }
                    _ => {
                        return Err(Error::State(format!(
                            "check: move of id {id} that is absent or on both sides at step {i}"
                        )))
                    }
                }
                Ok(false)
            }
            Action::ScaleBothSides { id } => {
                let k = match find(left, id) {
                    Some(k) => k,
                    None => {
                        return Err(Error::State(format!(
                            "check: scale of id {id} that is not on the left at step {i}"
                        )))
                    }
                };
                if left[k].1 != 0 {
                    return Err(Error::State(format!("check: scale of a constant term at step {i}")));
                }
                if left[k].2.is_zero() {
                    return Err(Error::State(format!("check: scale by zero at step {i}")));
                }
                let vars = left.iter().filter(|t| t.1 == 0).count()
                    + right.iter().filter(|t| t.1 == 0).count();
                if vars != 1 {
                    return Err(Error::State(format!(
                        "check: scale while {vars} variable terms remain at step {i}"
                    )));
                }
                let c = left[k].2;
                for t in left.iter_mut() {
                    t.2 = t.2.div(c);
                }
                for t in right.iter_mut() {
                    t.2 = t.2.div(c);
                }
                Ok(false)
            }
        }
    }

    fn to_ct(state: &State) -> (Vec<CT>, Vec<CT>) {
        (
            state
                .left
                .iter()
                .map(|t| (t.id, if t.kind == Kind::Var { 0u8 } else { 1u8 }, Frac::of(t.coeff)))
                .collect(),
            state
                .right
                .iter()
                .map(|t| (t.id, if t.kind == Kind::Var { 0u8 } else { 1u8 }, Frac::of(t.coeff)))
                .collect(),
        )
    }

    /// Independently replay `trace` from `initial` and return the solved root.
    pub fn verify_trace(initial: &State, trace: &[Action]) -> Result<Rational> {
        let (mut left, mut right) = to_ct(initial);
        let mut stopped = false;
        for (i, action) in trace.iter().enumerate() {
            if stopped {
                return Err(Error::State(format!("check: action after Stop at step {i}")));
            }
            if apply_one(&mut left, &mut right, *action, i)? {
                stopped = true;
            }
        }
        if !stopped {
            return Err(Error::State("check: the trace does not end with Stop".into()));
        }
        root_of(&left, &right)?.to_rational()
    }

    /// Check one transition: the checker recomputes the successor itself and compares it
    /// with the submitted `next` state (semantic equality, ids included).
    pub fn check_transition(state: &State, action: &Action, next: &State) -> Result<()> {
        let (mut left, mut right) = to_ct(state);
        apply_one(&mut left, &mut right, *action, 0)?;
        if same_state(next, &left, &right) {
            Ok(())
        } else {
            Err(Error::State("check: the successor state differs from the checker's".into()))
        }
    }

    /// Exact substitution of `root` into the initial equation: `A * root == B`.
    pub fn substitute(initial: &State, root: Rational) -> bool {
        let mut a = Frac { n: 0, d: 1 };
        let mut b = Frac { n: 0, d: 1 };
        for t in &initial.left {
            let c = Frac::of(t.coeff);
            if t.kind == Kind::Var {
                a = a.add(c);
            } else {
                b = b.sub(c);
            }
        }
        for t in &initial.right {
            let c = Frac::of(t.coeff);
            if t.kind == Kind::Var {
                a = a.sub(c);
            } else {
                b = b.add(c);
            }
        }
        a.mul(Frac::of(root)) == b
    }

    /// Compare a production successor with the checker's own state (semantic equality).
    pub fn same_state(production: &State, left: &[CT], right: &[CT]) -> bool {
        let p: Vec<(u32, u8, Frac)> = production
            .left
            .iter()
            .map(|t: &Term| (t.id, if t.kind == Kind::Var { 0u8 } else { 1u8 }, Frac::of(t.coeff)))
            .collect();
        let q: Vec<(u32, u8, Frac)> = production
            .right
            .iter()
            .map(|t: &Term| (t.id, if t.kind == Kind::Var { 0u8 } else { 1u8 }, Frac::of(t.coeff)))
            .collect();
        let mut p = p;
        let mut q = q;
        p.sort_unstable_by_key(|t| t.0);
        q.sort_unstable_by_key(|t| t.0);
        p == left && q == right
    }
}
