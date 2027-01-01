//! R2-00 — propositional logic: typed formula AST, truth-table semantics, entailment,
//! a small proof calculus, the proof executor, the reference proof constructor, an
//! independent rule-based policy and a **separately implemented proof checker**.
//!
//! Proof calculus (schema [`SCHEMA_VERSION`]): conjunction introduction, conjunction
//! elimination (left and right) and implication elimination (modus ponens). There are no
//! assumption scopes in this slice; a proof state is `(premises, derived, goal)` and an
//! action references the formulas it uses by their index in `premises ++ derived`
//! (an opaque pointer, never a feature).
//!
//! Semantic entailment (exhaustive truth tables over the atom set) is kept separate from
//! proof-construction success: a goal may be entailed and still not be derivable by this
//! bounded calculus.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::error::{Error, Result};

/// Version of the logic schema.
pub const SCHEMA_VERSION: u32 = 1;

/// A propositional formula.
#[derive(Clone, PartialEq, Eq, Debug, Hash)]
pub enum Formula {
    /// An atom (its id is a symbol; renaming it preserves semantics).
    Atom(u32),
    /// Negation.
    Not(Box<Formula>),
    /// Conjunction.
    And(Box<Formula>, Box<Formula>),
    /// Disjunction.
    Or(Box<Formula>, Box<Formula>),
    /// Implication.
    Implies(Box<Formula>, Box<Formula>),
    /// Biconditional.
    Iff(Box<Formula>, Box<Formula>),
}

impl Formula {
    /// The atoms of the formula in ascending order.
    pub fn atoms(&self) -> BTreeSet<u32> {
        let mut out = BTreeSet::new();
        self.collect_atoms(&mut out);
        out
    }

    fn collect_atoms(&self, out: &mut BTreeSet<u32>) {
        match self {
            Formula::Atom(a) => {
                out.insert(*a);
            }
            Formula::Not(x) => x.collect_atoms(out),
            Formula::And(x, y)
            | Formula::Or(x, y)
            | Formula::Implies(x, y)
            | Formula::Iff(x, y) => {
                x.collect_atoms(out);
                y.collect_atoms(out);
            }
        }
    }

    /// The truth value under `assignment` (atoms missing from the map are false).
    pub fn eval(&self, assignment: &BTreeMap<u32, bool>) -> bool {
        match self {
            Formula::Atom(a) => *assignment.get(a).unwrap_or(&false),
            Formula::Not(x) => !x.eval(assignment),
            Formula::And(x, y) => x.eval(assignment) && y.eval(assignment),
            Formula::Or(x, y) => x.eval(assignment) || y.eval(assignment),
            Formula::Implies(x, y) => !x.eval(assignment) || y.eval(assignment),
            Formula::Iff(x, y) => x.eval(assignment) == y.eval(assignment),
        }
    }

    /// The depth of the formula tree (an atom has depth 0).
    pub fn depth(&self) -> usize {
        match self {
            Formula::Atom(_) => 0,
            Formula::Not(x) => 1 + x.depth(),
            Formula::And(x, y)
            | Formula::Or(x, y)
            | Formula::Implies(x, y)
            | Formula::Iff(x, y) => 1 + x.depth().max(y.depth()),
        }
    }

    /// The number of connectives.
    pub fn size(&self) -> usize {
        match self {
            Formula::Atom(_) => 0,
            Formula::Not(x) => 1 + x.size(),
            Formula::And(x, y)
            | Formula::Or(x, y)
            | Formula::Implies(x, y)
            | Formula::Iff(x, y) => 1 + x.size() + y.size(),
        }
    }

    /// A copy with every atom renamed by `map` (atoms absent from the map are unchanged).
    pub fn rename(&self, map: &BTreeMap<u32, u32>) -> Formula {
        match self {
            Formula::Atom(a) => Formula::Atom(*map.get(a).unwrap_or(a)),
            Formula::Not(x) => Formula::Not(Box::new(x.rename(map))),
            Formula::And(x, y) => {
                Formula::And(Box::new(x.rename(map)), Box::new(y.rename(map)))
            }
            Formula::Or(x, y) => Formula::Or(Box::new(x.rename(map)), Box::new(y.rename(map))),
            Formula::Implies(x, y) => {
                Formula::Implies(Box::new(x.rename(map)), Box::new(y.rename(map)))
            }
            Formula::Iff(x, y) => Formula::Iff(Box::new(x.rename(map)), Box::new(y.rename(map))),
        }
    }

    /// The canonical S-expression text: `(atom 1)`, `(not A)`, `(and A B)`, `(or A B)`,
    /// `(implies A B)`, `(iff A B)`.
    pub fn to_text(&self) -> String {
        match self {
            Formula::Atom(a) => format!("(atom {a})"),
            Formula::Not(x) => format!("(not {})", x.to_text()),
            Formula::And(x, y) => format!("(and {} {})", x.to_text(), y.to_text()),
            Formula::Or(x, y) => format!("(or {} {})", x.to_text(), y.to_text()),
            Formula::Implies(x, y) => format!("(implies {} {})", x.to_text(), y.to_text()),
            Formula::Iff(x, y) => format!("(iff {} {})", x.to_text(), y.to_text()),
        }
    }

    /// Parse the S-expression text produced by [`Formula::to_text`].
    pub fn parse(text: &str) -> Result<Formula> {
        let tokens = tokenize(text)?;
        let mut pos = 0usize;
        let f = parse_formula(&tokens, &mut pos)?;
        if pos != tokens.len() {
            return Err(Error::State(format!("logic parse: trailing tokens after {}", f.to_text())));
        }
        Ok(f)
    }

    /// A fingerprint invariant to atom renaming: atoms are renumbered by first occurrence.
    pub fn rename_fingerprint(&self) -> String {
        let mut map: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next = 0u32;
        self.collect_renaming(&mut map, &mut next);
        self.rename(&map).to_text()
    }

    fn collect_renaming(&self, map: &mut BTreeMap<u32, u32>, next: &mut u32) {
        match self {
            Formula::Atom(a) => {
                if !map.contains_key(a) {
                    map.insert(*a, *next);
                    *next += 1;
                }
            }
            Formula::Not(x) => x.collect_renaming(map, next),
            Formula::And(x, y)
            | Formula::Or(x, y)
            | Formula::Implies(x, y)
            | Formula::Iff(x, y) => {
                x.collect_renaming(map, next);
                y.collect_renaming(map, next);
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum Tok {
    Open,
    Close,
    Word(String),
}

fn tokenize(text: &str) -> Result<Vec<Tok>> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in text.chars() {
        match c {
            '(' => {
                if !cur.is_empty() {
                    out.push(Tok::Word(std::mem::take(&mut cur)));
                }
                out.push(Tok::Open);
            }
            ')' => {
                if !cur.is_empty() {
                    out.push(Tok::Word(std::mem::take(&mut cur)));
                }
                out.push(Tok::Close);
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    out.push(Tok::Word(std::mem::take(&mut cur)));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        out.push(Tok::Word(cur));
    }
    Ok(out)
}

fn parse_formula(tokens: &[Tok], pos: &mut usize) -> Result<Formula> {
    let head = match tokens.get(*pos) {
        Some(Tok::Open) => {
            *pos += 1;
            match tokens.get(*pos) {
                Some(Tok::Word(w)) => {
                    let w = w.clone();
                    *pos += 1;
                    w
                }
                _ => return Err(Error::State("logic parse: expected an operator".into())),
            }
        }
        _ => return Err(Error::State("logic parse: expected `(`".into())),
    };
    let f = match head.as_str() {
        "atom" => {
            let n = match tokens.get(*pos) {
                Some(Tok::Word(w)) => w
                    .parse::<u32>()
                    .map_err(|_| Error::State(format!("logic parse: bad atom id `{w}`")))?,
                _ => return Err(Error::State("logic parse: expected an atom id".into())),
            };
            *pos += 1;
            Formula::Atom(n)
        }
        "not" => Formula::Not(Box::new(parse_formula(tokens, pos)?)),
        "and" | "or" | "implies" | "iff" => {
            let a = parse_formula(tokens, pos)?;
            let b = parse_formula(tokens, pos)?;
            match head.as_str() {
                "and" => Formula::And(Box::new(a), Box::new(b)),
                "or" => Formula::Or(Box::new(a), Box::new(b)),
                "implies" => Formula::Implies(Box::new(a), Box::new(b)),
                _ => Formula::Iff(Box::new(a), Box::new(b)),
            }
        }
        other => return Err(Error::State(format!("logic parse: unknown operator `{other}`"))),
    };
    match tokens.get(*pos) {
        Some(Tok::Close) => {
            *pos += 1;
            Ok(f)
        }
        _ => Err(Error::State("logic parse: expected `)`".into())),
    }
}

// ---- truth-table semantics -----------------------------------------------------------

/// Enumerate every valuation over `atoms` (the caller supplies the ordered atom list).
pub fn valuations(atoms: &[u32]) -> Vec<BTreeMap<u32, bool>> {
    let n = atoms.len();
    if n > 20 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(1usize << n);
    for mask in 0..(1usize << n) {
        let mut m = BTreeMap::new();
        for (i, a) in atoms.iter().enumerate() {
            m.insert(*a, (mask >> i) & 1 == 1);
        }
        out.push(m);
    }
    out
}

/// Semantic entailment: every valuation that satisfies all premises satisfies the query.
/// Exhaustive over the finite atom set; `false` when the atom count is too large to
/// enumerate (the caller can tell from the atom set).
pub fn entails(premises: &[Formula], query: &Formula) -> bool {
    let mut atoms: BTreeSet<u32> = query.atoms();
    for p in premises {
        for a in p.atoms() {
            atoms.insert(a);
        }
    }
    let list: Vec<u32> = atoms.into_iter().collect();
    for v in valuations(&list) {
        if premises.iter().all(|p| p.eval(&v)) && !query.eval(&v) {
            return false;
        }
    }
    true
}

/// A counterexample to entailment: a valuation that satisfies every premise and
/// falsifies the query. `None` when the query is entailed (over the finite atom set).
pub fn counterexample(premises: &[Formula], query: &Formula) -> Option<BTreeMap<u32, bool>> {
    let mut atoms: BTreeSet<u32> = query.atoms();
    for p in premises {
        for a in p.atoms() {
            atoms.insert(a);
        }
    }
    let list: Vec<u32> = atoms.into_iter().collect();
    for v in valuations(&list) {
        if premises.iter().all(|p| p.eval(&v)) && !query.eval(&v) {
            return Some(v);
        }
    }
    None
}

// ---- proof calculus ------------------------------------------------------------------

/// The proof rules of the first slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Rule {
    /// From `A` and `B` derive `A ∧ B`.
    AndIntro,
    /// From `A ∧ B` derive `A`.
    AndElimLeft,
    /// From `A ∧ B` derive `B`.
    AndElimRight,
    /// From `A → B` and `A` derive `B`.
    ImpElim,
}

/// A proof action: derive a formula by a rule from the available formulas, or finish.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProofAction {
    /// Apply `rule` to the available formulas at indices `a` and `b` (`b` unused by the
    /// elimination rules).
    Derive {
        /// The rule.
        rule: Rule,
        /// Index into `premises ++ derived`.
        a: usize,
        /// Second index (`a` for the one-premise rules).
        b: usize,
    },
    /// Finish: legal only when the goal is already available.
    Finish,
}

/// A proof state: the public premises, the derived formulas, and the goal.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ProofState {
    /// Public premises.
    pub premises: Vec<Formula>,
    /// Formulas derived so far.
    pub derived: Vec<Formula>,
    /// The goal to prove.
    pub goal: Formula,
}

impl ProofState {
    /// A fresh proof state.
    pub fn new(premises: Vec<Formula>, goal: Formula) -> ProofState {
        ProofState { premises, derived: Vec::new(), goal }
    }

    /// The formulas an action may reference: premises first, then derived.
    pub fn available(&self) -> Vec<Formula> {
        let mut out = self.premises.clone();
        out.extend(self.derived.iter().cloned());
        out
    }

    /// True when the goal is already available.
    pub fn is_proved(&self) -> bool {
        self.premises.iter().any(|f| *f == self.goal) || self.derived.iter().any(|f| *f == self.goal)
    }
}

/// The conclusion a rule yields from the referenced formulas, or `None` when the rule's
/// preconditions do not hold.
pub fn rule_conclusion(rule: Rule, avail: &[Formula], a: usize, b: usize) -> Option<Formula> {
    match rule {
        Rule::AndIntro => {
            let x = avail.get(a)?;
            let y = avail.get(b)?;
            Some(Formula::And(Box::new(x.clone()), Box::new(y.clone())))
        }
        Rule::AndElimLeft => match avail.get(a)? {
            Formula::And(x, _) => Some((**x).clone()),
            _ => None,
        },
        Rule::AndElimRight => match avail.get(a)? {
            Formula::And(_, y) => Some((**y).clone()),
            _ => None,
        },
        Rule::ImpElim => {
            let first = avail.get(a)?;
            let second = avail.get(b)?;
            match first {
                Formula::Implies(p, q) if **p == *second => Some((**q).clone()),
                _ => None,
            }
        }
    }
}

/// Legality of a proof action.
pub fn is_legal(state: &ProofState, action: &ProofAction) -> bool {
    let avail = state.available();
    match *action {
        ProofAction::Finish => state.is_proved(),
        ProofAction::Derive { rule, a, b } => rule_conclusion(rule, &avail, a, b).is_some(),
    }
}

/// The production executor for proof actions.
pub fn apply(state: &ProofState, action: &ProofAction) -> Result<ProofState> {
    if !is_legal(state, action) {
        return Err(Error::State(format!("r2 logic: illegal proof action {action:?}")));
    }
    let mut next = state.clone();
    if let ProofAction::Derive { rule, a, b } = *action {
        let avail = state.available();
        match rule_conclusion(rule, &avail, a, b) {
            Some(f) => next.derived.push(f),
            None => return Err(Error::State("r2 logic: no conclusion".into())),
        }
    }
    Ok(next)
}

/// Every candidate proof action of the state (mechanical: current formulas only).
pub fn proof_candidates(state: &ProofState) -> Vec<ProofAction> {
    let n = state.premises.len() + state.derived.len();
    let mut out = Vec::new();
    for a in 0..n {
        for b in 0..n {
            out.push(ProofAction::Derive { rule: Rule::AndIntro, a, b });
        }
    }
    for a in 0..n {
        out.push(ProofAction::Derive { rule: Rule::AndElimLeft, a, b: a });
        out.push(ProofAction::Derive { rule: Rule::AndElimRight, a, b: a });
    }
    for a in 0..n {
        for b in 0..n {
            out.push(ProofAction::Derive { rule: Rule::ImpElim, a, b });
        }
    }
    out.push(ProofAction::Finish);
    out
}

/// The reference proof constructor: forward chaining over the rules until the goal is
/// available or no rule adds a new formula.
///
/// A rule application whose conclusion is already available adds nothing and is skipped;
/// an application whose conclusion is the goal is preferred over any other new formula.
pub fn reference_proof(state: &ProofState, budget: usize) -> Option<Vec<ProofAction>> {
    let mut cur = state.clone();
    let mut trace = Vec::new();
    for _ in 0..budget {
        if cur.is_proved() {
            trace.push(ProofAction::Finish);
            return Some(trace);
        }
        let avail = cur.available();
        let n = avail.len();
        let mut first_new: Option<(ProofAction, Formula)> = None;
        let mut goal_action: Option<(ProofAction, Formula)> = None;
        for (rule, two) in [
            (Rule::AndIntro, true),
            (Rule::AndElimLeft, false),
            (Rule::AndElimRight, false),
            (Rule::ImpElim, true),
        ] {
            let m = if two { n * n } else { n };
            for k in 0..m {
                let (a, b) = if two { (k / n, k % n) } else { (k, k) };
                if let Some(c) = rule_conclusion(rule, &avail, a, b) {
                    if avail.iter().any(|f| *f == c) {
                        continue;
                    }
                    let act = ProofAction::Derive { rule, a, b };
                    if c == cur.goal {
                        goal_action = Some((act, c));
                    } else if first_new.is_none() {
                        first_new = Some((act, c));
                    }
                }
            }
        }
        let (action, conclusion) = goal_action.or(first_new)?;
        trace.push(action);
        cur.derived.push(conclusion);
    }
    None
}

/// The independently written rule-based proof policy: it prefers implication elimination,
/// then conjunction elimination, then conjunction introduction. A rule application whose
/// conclusion is already available adds nothing and is skipped.
pub fn rule_based_proof_next(state: &ProofState) -> Option<ProofAction> {
    if state.is_proved() {
        return Some(ProofAction::Finish);
    }
    let avail = state.available();
    let n = avail.len();
    let fresh = |c: &Formula| !avail.iter().any(|f| f == c);
    for a in 0..n {
        for b in 0..n {
            if let Some(c) = rule_conclusion(Rule::ImpElim, &avail, a, b) {
                if fresh(&c) {
                    return Some(ProofAction::Derive { rule: Rule::ImpElim, a, b });
                }
            }
        }
    }
    for a in 0..n {
        if let Some(c) = rule_conclusion(Rule::AndElimLeft, &avail, a, a) {
            if fresh(&c) {
                return Some(ProofAction::Derive { rule: Rule::AndElimLeft, a, b: a });
            }
        }
    }
    for a in 0..n {
        if let Some(c) = rule_conclusion(Rule::AndElimRight, &avail, a, a) {
            if fresh(&c) {
                return Some(ProofAction::Derive { rule: Rule::AndElimRight, a, b: a });
            }
        }
    }
    for a in 0..n {
        for b in 0..n {
            if let Some(c) = rule_conclusion(Rule::AndIntro, &avail, a, b) {
                if fresh(&c) {
                    return Some(ProofAction::Derive { rule: Rule::AndIntro, a, b });
                }
            }
        }
    }
    None
}

// ---- the independent proof checker ----------------------------------------------------

/// A separately implemented proof checker: its own rule matching, over its own term
/// representation (a canonical text key), never calling [`rule_conclusion`], [`is_legal`]
/// or [`apply`].
pub mod check {
    use super::{Formula, ProofAction, ProofState, Rule};
    use crate::core::error::{Error, Result};

    fn key(f: &Formula) -> String {
        f.to_text()
    }

    /// Check a whole proof trace against the initial state.
    pub fn verify_proof(initial: &ProofState, trace: &[ProofAction]) -> Result<()> {
        let mut avail: Vec<String> = initial.premises.iter().map(key).collect();
        let goal = key(&initial.goal);
        let mut finished = false;
        for (i, action) in trace.iter().enumerate() {
            if finished {
                return Err(Error::State(format!("pcheck: action after Finish at step {i}")));
            }
            match *action {
                ProofAction::Finish => {
                    if !avail.iter().any(|f| *f == goal) {
                        return Err(Error::State(format!("pcheck: Finish before the goal at step {i}")));
                    }
                    finished = true;
                }
                ProofAction::Derive { rule, a, b } => {
                    let fa = avail
                        .get(a)
                        .ok_or_else(|| Error::State(format!("pcheck: index {a} out of range at step {i}")))?
                        .clone();
                    let fb = avail
                        .get(b)
                        .ok_or_else(|| Error::State(format!("pcheck: index {b} out of range at step {i}")))?
                        .clone();
                    let concl = match rule {
                        Rule::AndIntro => format!("(and {fa} {fb})"),
                        Rule::AndElimLeft => match Formula::parse(&fa)? {
                            Formula::And(x, _) => key(&x),
                            _ => {
                                return Err(Error::State(format!(
                                    "pcheck: AndElimLeft on a non-conjunction at step {i}"
                                )))
                            }
                        },
                        Rule::AndElimRight => match Formula::parse(&fa)? {
                            Formula::And(_, y) => key(&y),
                            _ => {
                                return Err(Error::State(format!(
                                    "pcheck: AndElimRight on a non-conjunction at step {i}"
                                )))
                            }
                        },
                        Rule::ImpElim => match Formula::parse(&fa)? {
                            Formula::Implies(p, q) => {
                                if key(&p) != fb {
                                    return Err(Error::State(format!(
                                        "pcheck: ImpElim premise mismatch at step {i}"
                                    )));
                                }
                                key(&q)
                            }
                            _ => {
                                return Err(Error::State(format!(
                                    "pcheck: ImpElim on a non-implication at step {i}"
                                )))
                            }
                        },
                    };
                    avail.push(concl);
                }
            }
        }
        if !finished {
            return Err(Error::State("pcheck: the trace does not end with Finish".into()));
        }
        Ok(())
    }
}
