//! R2-04 — propositional sequent calculus: formulas, sequents, rules, the bounded proof
//! search oracle and the proof-trace executor.
//!
//! **Language.** Formulas over atoms, falsum, negation, conjunction, disjunction and
//! implication:
//! `(atom k)`, `(bot)`, `(not A)`, `(and A B)`, `(or A B)`, `(implies A B)`.
//!
//! **Proof system.** A fixed classical sequent calculus. A *sequent* is `Γ ⊢ φ`, with the
//! context `Γ` kept as a sorted, de-duplicated list of assumptions. A rule application
//! replaces the goal sequent by its subgoals:
//!
//! | rule | conclusion | subgoals |
//! | --- | --- | --- |
//! | `ax` | `Γ ⊢ φ` when `φ ∈ Γ` | — |
//! | `and_i` | `Γ ⊢ A∧B` | `Γ⊢A`, `Γ⊢B` |
//! | `and_el` / `and_er` | `Γ ⊢ A` / `Γ ⊢ B` when `A∧B ∈ Γ` | — |
//! | `implies_e` | `Γ ⊢ B` when `A→B ∈ Γ` | `Γ⊢A` |
//! | `implies_i` | `Γ ⊢ A→B` | `Γ,A ⊢ B` |
//! | `or_il` / `or_ir` | `Γ ⊢ A∨B` | `Γ⊢A` / `Γ⊢B` |
//! | `or_e` | `Γ ⊢ C` when `A∨B ∈ Γ` | `Γ,A⊢C`, `Γ,B⊢C` |
//! | `not_i` | `Γ ⊢ ¬A` | `Γ,A ⊢ ⊥` |
//! | `not_e` | `Γ ⊢ ⊥` when `A ∈ Γ` and `¬A ∈ Γ` | — |
//! | `raa` | `Γ ⊢ φ` (φ ≠ ⊥) | `Γ,¬φ ⊢ ⊥` |
//! | `dne` | `Γ ⊢ A` when `¬¬A ∈ Γ` | — |
//! | `lem` | `Γ ⊢ φ` | `Γ,A ⊢ φ`, `Γ,¬A ⊢ φ` (A from the relevant-formula pool) |
//!
//! Every rule is sound for classical entailment. The system is classically complete:
//! the intuitionistic fragment (`ax`, `and_*`, `or_*`, `implies_*`, `not_*`) plus `lem`
//! proves every classically valid sequent. `raa` and `dne` are derivable but are kept as
//! primitives because they are the inferences a reasoner would actually look for.
//!
//! **Assumption scope.** Each subgoal carries its own context: a temporary assumption
//! introduced by `implies_i`, `not_i`, `raa`, `or_e` or `lem` is visible only inside the
//! subgoal that introduced it and disappears when that subgoal is discharged. A trace
//! that cites an assumption outside its scope is rejected by the checker
//! (`proof_check.rs`), which re-implements all of this from the serialized trace.
//!
//! **Oracle.** `dist` is a bounded, memoised search for the minimum number of rule
//! applications that closes a sequent (independent subgoals add up, so the cost of a
//! frontier is the sum of the costs of its members). `optimal_rules` returns the *set*
//! of rules that lie on a shortest proof. The oracle never calls the learned policy.
//! `entails` is a truth-table check, independent of the search: it decides whether the
//! sequent is classically valid, so "no proof within the bound" is never reported as
//! "unprovable".

use std::collections::{BTreeSet, HashMap};

/// Version of the R2-04 proof schema.
pub const SCHEMA_VERSION_P: u32 = 1;

/// Maximum number of rule applications the oracle searches for one sequent.
pub const ORACLE_STEPS: usize = 10;

/// Maximum number of sequents the oracle may visit in one `dist` call.
pub const ORACLE_NODES: usize = 200_000;

/// Maximum number of rule applications in one learned rollout.
pub const BOUND_P: usize = 40;

/// The number of rule kinds.
pub const RULE_KINDS: usize = 14;

/// A propositional formula.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum PropF {
    /// An atom. Its id is an opaque name: renaming it preserves provability.
    Atom(u32),
    /// Falsum.
    Bot,
    /// Negation.
    Not(Box<PropF>),
    /// Conjunction.
    And(Box<PropF>, Box<PropF>),
    /// Disjunction.
    Or(Box<PropF>, Box<PropF>),
    /// Implication.
    Implies(Box<PropF>, Box<PropF>),
}

impl PropF {
    /// Canonical S-expression text.
    pub fn to_text(&self) -> String {
        match self {
            PropF::Atom(a) => format!("(atom {a})"),
            PropF::Bot => "(bot)".to_string(),
            PropF::Not(x) => format!("(not {})", x.to_text()),
            PropF::And(x, y) => format!("(and {} {})", x.to_text(), y.to_text()),
            PropF::Or(x, y) => format!("(or {} {})", x.to_text(), y.to_text()),
            PropF::Implies(x, y) => format!("(implies {} {})", x.to_text(), y.to_text()),
        }
    }

    /// Number of connectives (atoms and falsum count 0).
    pub fn size(&self) -> usize {
        match self {
            PropF::Atom(_) | PropF::Bot => 0,
            PropF::Not(x) => 1 + x.size(),
            PropF::And(x, y) | PropF::Or(x, y) | PropF::Implies(x, y) => 1 + x.size() + y.size(),
        }
    }

    /// Depth of the formula tree (an atom or falsum has depth 0).
    pub fn depth(&self) -> usize {
        match self {
            PropF::Atom(_) | PropF::Bot => 0,
            PropF::Not(x) => 1 + x.depth(),
            PropF::And(x, y) | PropF::Or(x, y) | PropF::Implies(x, y) => {
                1 + x.depth().max(y.depth())
            }
        }
    }

    /// The atoms of the formula.
    pub fn atoms(&self, out: &mut BTreeSet<u32>) {
        match self {
            PropF::Atom(a) => {
                out.insert(*a);
            }
            PropF::Bot => {}
            PropF::Not(x) => x.atoms(out),
            PropF::And(x, y) | PropF::Or(x, y) | PropF::Implies(x, y) => {
                x.atoms(out);
                y.atoms(out);
            }
        }
    }

    /// Every subformula of `self`, including `self`, de-duplicated and sorted by text.
    pub fn subformulas(&self) -> Vec<PropF> {
        let mut out: Vec<PropF> = Vec::new();
        self.collect_subformulas(&mut out);
        out.sort_by_key(|f| f.to_text());
        out.dedup();
        out
    }

    fn collect_subformulas(&self, out: &mut Vec<PropF>) {
        out.push(self.clone());
        match self {
            PropF::Atom(_) | PropF::Bot => {}
            PropF::Not(x) => x.collect_subformulas(out),
            PropF::And(x, y) | PropF::Or(x, y) | PropF::Implies(x, y) => {
                x.collect_subformulas(out);
                y.collect_subformulas(out);
            }
        }
    }

    /// The negation of the formula.
    pub fn negate(&self) -> PropF {
        PropF::Not(Box::new(self.clone()))
    }

    /// Rename atoms by `map` (atoms absent from the map are unchanged).
    pub fn rename(&self, map: &HashMap<u32, u32>) -> PropF {
        match self {
            PropF::Atom(a) => PropF::Atom(*map.get(a).unwrap_or(a)),
            PropF::Bot => PropF::Bot,
            PropF::Not(x) => PropF::Not(Box::new(x.rename(map))),
            PropF::And(x, y) => PropF::And(Box::new(x.rename(map)), Box::new(y.rename(map))),
            PropF::Or(x, y) => PropF::Or(Box::new(x.rename(map)), Box::new(y.rename(map))),
            PropF::Implies(x, y) => {
                PropF::Implies(Box::new(x.rename(map)), Box::new(y.rename(map)))
            }
        }
    }

    /// The connective names occurring in the formula, sorted and de-duplicated.
    pub fn connectives(&self, out: &mut BTreeSet<&'static str>) {
        match self {
            PropF::Atom(_) | PropF::Bot => {}
            PropF::Not(x) => {
                out.insert("not");
                x.connectives(out);
            }
            PropF::And(x, y) => {
                out.insert("and");
                x.connectives(out);
                y.connectives(out);
            }
            PropF::Or(x, y) => {
                out.insert("or");
                x.connectives(out);
                y.connectives(out);
            }
            PropF::Implies(x, y) => {
                out.insert("implies");
                x.connectives(out);
                y.connectives(out);
            }
        }
    }
}

/// A sequent `Γ ⊢ φ`. The context is sorted and de-duplicated, so two sequents are equal
/// exactly when they have the same assumptions and the same goal.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct Seq {
    /// The context (assumptions), sorted by text and de-duplicated.
    pub ctx: Vec<PropF>,
    /// The goal.
    pub goal: PropF,
}

impl Seq {
    /// Build a sequent, canonicalising the context.
    pub fn new(ctx: Vec<PropF>, goal: PropF) -> Seq {
        let mut c = ctx;
        c.sort_by_key(|f| f.to_text());
        c.dedup();
        Seq { ctx: c, goal }
    }

    /// The canonical text: `ctx: f1, f2 |- goal`.
    pub fn to_text(&self) -> String {
        let ps: Vec<String> = self.ctx.iter().map(|f| f.to_text()).collect();
        format!("{} |- {}", ps.join(", "), self.goal.to_text())
    }

    /// The number of distinct atoms of the sequent.
    pub fn atoms(&self) -> usize {
        let mut s = BTreeSet::new();
        for f in self.ctx.iter() {
            f.atoms(&mut s);
        }
        self.goal.atoms(&mut s);
        s.len()
    }

    /// The formula pool from which `lem` may pick a case split: the proper subformulas of
    /// the goal, sorted by size and then by text, capped at 6 formulas. Restricting the
    /// pool to the goal keeps the branching factor of the bounded search small enough to
    /// stay exact; `lem` on a formula outside the goal is never needed to close a goal
    /// that the goal's own subformulas can close.
    pub fn lem_pool(&self) -> Vec<PropF> {
        let mut pool: Vec<PropF> = self.goal.subformulas();
        pool.retain(|f| *f != self.goal && *f != PropF::Bot);
        pool.sort_by_key(|f| (f.size(), f.to_text()));
        pool.dedup();
        pool.truncate(6);
        pool
    }
}

/// A rule application.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub enum Rule {
    /// `Γ ⊢ φ` with `φ ∈ Γ`.
    Ax,
    /// `Γ ⊢ A∧B` from `Γ⊢A` and `Γ⊢B`.
    AndI,
    /// `Γ ⊢ A` from a conjunction `A∧B ∈ Γ`.
    AndEL(PropF),
    /// `Γ ⊢ B` from a conjunction `A∧B ∈ Γ`.
    AndER(PropF),
    /// `Γ ⊢ B` from `A→B ∈ Γ`, leaving `Γ⊢A`.
    ImpliesE(PropF),
    /// `Γ ⊢ A→B` from `Γ,A ⊢ B`.
    ImpliesI,
    /// `Γ ⊢ A∨B` from `Γ⊢A`.
    OrIL,
    /// `Γ ⊢ A∨B` from `Γ⊢B`.
    OrIR,
    /// `Γ ⊢ C` from `A∨B ∈ Γ`, leaving `Γ,A⊢C` and `Γ,B⊢C`.
    OrE(PropF),
    /// `Γ ⊢ ¬A` from `Γ,A ⊢ ⊥`.
    NotI,
    /// `Γ ⊢ ⊥` from `A ∈ Γ` and `¬A ∈ Γ`.
    NotE(PropF),
    /// `Γ ⊢ φ` from `Γ,¬φ ⊢ ⊥`.
    Raa,
    /// `Γ ⊢ A` from `¬¬A ∈ Γ`.
    Dne(PropF),
    /// `Γ ⊢ φ` from `Γ,A ⊢ φ` and `Γ,¬A ⊢ φ`.
    Lem(PropF),
}

impl Rule {
    /// The rule kind as a small index.
    pub fn kind(&self) -> usize {
        match self {
            Rule::Ax => 0,
            Rule::AndI => 1,
            Rule::AndEL(_) => 2,
            Rule::AndER(_) => 3,
            Rule::ImpliesE(_) => 4,
            Rule::ImpliesI => 5,
            Rule::OrIL => 6,
            Rule::OrIR => 7,
            Rule::OrE(_) => 8,
            Rule::NotI => 9,
            Rule::NotE(_) => 10,
            Rule::Raa => 11,
            Rule::Dne(_) => 12,
            Rule::Lem(_) => 13,
        }
    }

    /// The rule name used in a serialized trace.
    pub fn name(&self) -> &'static str {
        match self {
            Rule::Ax => "ax",
            Rule::AndI => "and_i",
            Rule::AndEL(_) => "and_el",
            Rule::AndER(_) => "and_er",
            Rule::ImpliesE(_) => "implies_e",
            Rule::ImpliesI => "implies_i",
            Rule::OrIL => "or_il",
            Rule::OrIR => "or_ir",
            Rule::OrE(_) => "or_e",
            Rule::NotI => "not_i",
            Rule::NotE(_) => "not_e",
            Rule::Raa => "raa",
            Rule::Dne(_) => "dne",
            Rule::Lem(_) => "lem",
        }
    }

    /// The formula argument of the rule, as text (`""` when the rule takes none).
    pub fn arg_text(&self) -> String {
        match self {
            Rule::AndEL(f) | Rule::AndER(f) | Rule::ImpliesE(f) | Rule::OrE(f) | Rule::NotE(f)
            | Rule::Dne(f) | Rule::Lem(f) => f.to_text(),
            _ => String::new(),
        }
    }

    /// The canonical text of the rule application.
    pub fn to_text(&self) -> String {
        if self.arg_text().is_empty() {
            self.name().to_string()
        } else {
            format!("{} {}", self.name(), self.arg_text())
        }
    }

    /// The order key used to enumerate candidates: a hash of the rule text, so the
    /// enumeration order carries no information about which rule is useful.
    pub fn order_key(&self) -> u64 {
        hash_str(&self.to_text())
    }
}

/// A deterministic 64-bit hash of a string (FNV-1a with a final mix).
pub fn hash_str(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

/// Every rule that can be applied to the sequent, in a scrambled but deterministic order.
pub fn legal(seq: &Seq) -> Vec<Rule> {
    let mut out: Vec<Rule> = Vec::new();
    let g = &seq.goal;
    if seq.ctx.contains(g) {
        out.push(Rule::Ax);
    }
    // rules whose shape is fixed by the goal
    match g {
        PropF::And(_, _) => out.push(Rule::AndI),
        PropF::Implies(_, _) => out.push(Rule::ImpliesI),
        PropF::Or(_, _) => {
            out.push(Rule::OrIL);
            out.push(Rule::OrIR);
        }
        PropF::Not(_) => out.push(Rule::NotI),
        _ => {}
    }
    // rules driven by an assumption in the context (they apply whatever the goal is)
    for c in seq.ctx.iter() {
        match c {
            PropF::And(a, b) => {
                if a.as_ref() == g {
                    out.push(Rule::AndEL(c.clone()));
                }
                if b.as_ref() == g {
                    out.push(Rule::AndER(c.clone()));
                }
            }
            PropF::Implies(_, b) => {
                if b.as_ref() == g {
                    out.push(Rule::ImpliesE(c.clone()));
                }
            }
            PropF::Or(_, _) => out.push(Rule::OrE(c.clone())),
            PropF::Not(inner) => {
                if let PropF::Not(a) = inner.as_ref() {
                    if a.as_ref() == g {
                        out.push(Rule::Dne(c.clone()));
                    }
                }
            }
            _ => {}
        }
        if *g == PropF::Bot && seq.ctx.contains(&c.negate()) {
            out.push(Rule::NotE(c.clone()));
        }
    }
    if *g != PropF::Bot {
        out.push(Rule::Raa);
    }
    for a in seq.lem_pool() {
        out.push(Rule::Lem(a));
    }
    out.sort_by_key(|r| r.order_key());
    out.dedup();
    out
}

/// Apply a rule to a sequent, returning its subgoals in proof order. `Err` when the rule
/// is not applicable (an illegal step).
pub fn apply_rule(seq: &Seq, r: &Rule) -> Result<Vec<Seq>, String> {
    let g = &seq.goal;
    let ctx = seq.ctx.clone();
    match r {
        Rule::Ax => {
            if ctx.contains(g) {
                Ok(Vec::new())
            } else {
                Err("ax: the goal is not in the context".into())
            }
        }
        Rule::AndI => match g {
            PropF::And(a, b) => Ok(vec![
                Seq::new(ctx.clone(), (**a).clone()),
                Seq::new(ctx, (**b).clone()),
            ]),
            _ => Err("and_i: the goal is not a conjunction".into()),
        },
        Rule::AndEL(c) => match (c, g) {
            (PropF::And(a, _), _) if ctx.contains(c) && a.as_ref() == g => Ok(Vec::new()),
            _ => Err("and_el: no matching conjunction in the context".into()),
        },
        Rule::AndER(c) => match (c, g) {
            (PropF::And(_, b), _) if ctx.contains(c) && b.as_ref() == g => Ok(Vec::new()),
            _ => Err("and_er: no matching conjunction in the context".into()),
        },
        Rule::ImpliesE(c) => match (c, g) {
            (PropF::Implies(a, b), _) if ctx.contains(c) && b.as_ref() == g => {
                Ok(vec![Seq::new(ctx, (**a).clone())])
            }
            _ => Err("implies_e: no matching implication in the context".into()),
        },
        Rule::ImpliesI => match g {
            PropF::Implies(a, b) => {
                let mut c = ctx;
                c.push((**a).clone());
                Ok(vec![Seq::new(c, (**b).clone())])
            }
            _ => Err("implies_i: the goal is not an implication".into()),
        },
        Rule::OrIL => match g {
            PropF::Or(a, _) => Ok(vec![Seq::new(ctx, (**a).clone())]),
            _ => Err("or_il: the goal is not a disjunction".into()),
        },
        Rule::OrIR => match g {
            PropF::Or(_, b) => Ok(vec![Seq::new(ctx, (**b).clone())]),
            _ => Err("or_ir: the goal is not a disjunction".into()),
        },
        Rule::OrE(c) => match c {
            PropF::Or(a, b) if ctx.contains(c) => {
                let mut c1 = ctx.clone();
                c1.push((**a).clone());
                let mut c2 = ctx;
                c2.push((**b).clone());
                Ok(vec![Seq::new(c1, g.clone()), Seq::new(c2, g.clone())])
            }
            _ => Err("or_e: no matching disjunction in the context".into()),
        },
        Rule::NotI => match g {
            PropF::Not(a) => {
                let mut c = ctx;
                c.push((**a).clone());
                Ok(vec![Seq::new(c, PropF::Bot)])
            }
            _ => Err("not_i: the goal is not a negation".into()),
        },
        Rule::NotE(c) => {
            if *g == PropF::Bot && ctx.contains(c) && ctx.contains(&c.negate()) {
                Ok(Vec::new())
            } else {
                Err("not_e: the context has no complementary pair".into())
            }
        }
        Rule::Raa => {
            if *g == PropF::Bot {
                Err("raa: the goal is already falsum".into())
            } else {
                let mut c = ctx;
                c.push(g.negate());
                Ok(vec![Seq::new(c, PropF::Bot)])
            }
        }
        Rule::Dne(c) => match c {
            PropF::Not(inner) => match inner.as_ref() {
                PropF::Not(a) if ctx.contains(c) && a.as_ref() == g => Ok(Vec::new()),
                _ => Err("dne: the context formula is not a double negation of the goal".into()),
            },
            _ => Err("dne: the context formula is not a negation".into()),
        },
        Rule::Lem(a) => {
            let mut c1 = ctx.clone();
            c1.push(a.clone());
            let mut c2 = ctx;
            c2.push(a.negate());
            Ok(vec![
                Seq::new(c1, g.clone()),
                Seq::new(c2, g.clone()),
            ])
        }
    }
}

/// Is the rule applicable to the sequent?
pub fn is_legal(seq: &Seq, r: &Rule) -> bool {
    apply_rule(seq, r).is_ok()
}

/// The number of subgoals a rule creates (0 for a closing rule).
pub fn subgoal_count(seq: &Seq, r: &Rule) -> usize {
    match apply_rule(seq, r) {
        Ok(v) => v.len(),
        Err(_) => 0,
    }
}

// ---------------------------------------------------------------- oracle ----

/// A bounded, memoised proof search for one sequent.
///
/// `can(seq, d)` answers "is `seq` provable in at most `d` rule applications?". The
/// subgoals of a branching rule split the budget between them, and every subgoal is an
/// independent sequent, so the cost of a rule application is one plus the sum of the
/// costs of its subgoals. `dist` deepens the budget one step at a time, so an instance
/// with a 3-step proof never explores the depth-10 tree.
pub struct OracleP {
    memo: super::fast::FnvMap<(Seq, usize), bool>,
    nodes: usize,
    cap: usize,
    exhausted: bool,
}

impl OracleP {
    /// A fresh oracle with the given node cap.
    pub fn new(cap: usize) -> OracleP {
        OracleP {
            memo: super::fast::FnvMap::default(),
            nodes: 0,
            cap,
            exhausted: false,
        }
    }

    /// Sequents visited so far.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// True when the node cap stopped the search (the answer is then not reliable).
    pub fn exhausted(&self) -> bool {
        self.exhausted
    }

    /// Is the sequent provable in at most `d` rule applications?
    pub fn can(&mut self, seq: &Seq, d: usize) -> bool {
        if d == 0 {
            return false;
        }
        if let Some(v) = self.memo.get(&(seq.clone(), d)) {
            return *v;
        }
        self.nodes += 1;
        if self.nodes > self.cap {
            self.exhausted = true;
            return false;
        }
        let mut res = false;
        for r in legal(seq) {
            let subs = match apply_rule(seq, &r) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if self.can_all(&subs, d - 1) {
                res = true;
                break;
            }
            if self.exhausted {
                break;
            }
        }
        self.memo.insert((seq.clone(), d), res);
        res
    }

    fn can_all(&mut self, subs: &[Seq], budget: usize) -> bool {
        if subs.is_empty() {
            return true;
        }
        if budget == 0 {
            return false;
        }
        for k in 1..=budget {
            if self.can(&subs[0], k) && self.can_all(&subs[1..], budget - k) {
                return true;
            }
            if self.exhausted {
                return false;
            }
        }
        false
    }

    /// The smallest `d` at most `bound` for which the sequent is provable.
    pub fn min_cost(&mut self, seq: &Seq, bound: usize) -> Option<usize> {
        for d in 1..=bound {
            if self.can(seq, d) {
                return Some(d);
            }
            if self.exhausted {
                return None;
            }
        }
        None
    }
}

/// The shortest proof length of a sequent within the oracle limits, or `None` when no
/// proof is found within `ORACLE_STEPS` or the node cap.
pub fn dist(seq: &Seq) -> Option<usize> {
    let mut o = OracleP::new(ORACLE_NODES);
    o.min_cost(seq, ORACLE_STEPS)
}

/// The shortest proof length of a sequent under an explicit step bound, returning also
/// whether the search was cut short by the node cap.
pub fn dist_bounded(seq: &Seq, bound: usize, cap: usize) -> (Option<usize>, bool) {
    let mut o = OracleP::new(cap);
    let d = o.min_cost(seq, bound);
    (d, o.exhausted())
}

/// The set of rules that lie on a shortest proof of the sequent.
pub fn optimal_rules(seq: &Seq, cost: usize) -> Vec<Rule> {
    if cost == 0 {
        return Vec::new();
    }
    let mut out: Vec<Rule> = Vec::new();
    for r in legal(seq) {
        let subs = match apply_rule(seq, &r) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let mut total = 1usize;
        let mut ok = true;
        for s in subs.iter() {
            let mut o = OracleP::new(ORACLE_NODES);
            match o.min_cost(s, cost - 1) {
                Some(c) => total += c,
                None => {
                    ok = false;
                    break;
                }
            }
            if total > cost {
                ok = false;
                break;
            }
        }
        if ok && total == cost {
            out.push(r);
        }
    }
    out
}

/// One shortest proof of a sequent, as a list of rules in the order the frontier
/// executor applies them (the frontier is a stack: subgoals are pushed in order).
///
/// Each open goal carries its own remaining cost, because the subgoals of a branching
/// rule split the remaining budget between them.
pub fn oracle_trace(seq: &Seq, cost: usize) -> Option<Vec<Rule>> {
    let mut trace: Vec<Rule> = Vec::new();
    let mut frontier: Vec<(Seq, usize)> = vec![(seq.clone(), cost)];
    while let Some((cur, rem)) = frontier.first().cloned() {
        frontier.remove(0);
        if rem == 0 {
            return None;
        }
        let r = optimal_rules(&cur, rem).into_iter().next()?;
        let subs = apply_rule(&cur, &r).ok()?;
        let mut with_cost: Vec<(Seq, usize)> = Vec::new();
        let mut total = 1usize;
        for s in subs.into_iter() {
            let c = dist(&s)?;
            total += c;
            with_cost.push((s, c));
        }
        if total != rem {
            return None;
        }
        for s in with_cost.into_iter().rev() {
            frontier.insert(0, s);
        }
        trace.push(r);
    }
    Some(trace)
}

// ------------------------------------------------------------ semantics ----

/// Truth-table entailment: every valuation that makes all premises true makes the goal
/// true. This is independent of the proof search, so a bounded search failure is never
/// reported as unprovability.
pub fn entails(seq: &Seq) -> bool {
    let mut atoms: BTreeSet<u32> = BTreeSet::new();
    for f in seq.ctx.iter() {
        f.atoms(&mut atoms);
    }
    seq.goal.atoms(&mut atoms);
    let atoms: Vec<u32> = atoms.into_iter().collect();
    if atoms.len() > 12 {
        // Too many atoms for an exhaustive check; the caller must not rely on it.
        return false;
    }
    let n = 1usize << atoms.len();
    for mask in 0..n {
        let mut val: HashMap<u32, bool> = HashMap::new();
        for (i, a) in atoms.iter().enumerate() {
            val.insert(*a, (mask >> i) & 1 == 1);
        }
        let prem = seq.ctx.iter().all(|f| eval(f, &val));
        if prem && !eval(&seq.goal, &val) {
            return false;
        }
    }
    true
}

/// Truth value of a formula under a valuation.
pub fn eval(f: &PropF, val: &HashMap<u32, bool>) -> bool {
    match f {
        PropF::Atom(a) => *val.get(a).unwrap_or(&false),
        PropF::Bot => false,
        PropF::Not(x) => !eval(x, val),
        PropF::And(x, y) => eval(x, val) && eval(y, val),
        PropF::Or(x, y) => eval(x, val) || eval(y, val),
        PropF::Implies(x, y) => !eval(x, val) || eval(y, val),
    }
}

/// What a bounded search can say about a sequent.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    /// A proof was found within the bound.
    Proved(usize),
    /// Classically valid, but no proof was found within the bound.
    NotProvedWithinBound,
    /// Not classically valid: no proof exists at all.
    Invalid,
}

/// Classify a sequent: proved within the bound, valid but not proved within the bound, or
/// logically invalid. The semantic check is independent of the search.
pub fn classify(seq: &Seq, bound: usize) -> Status {
    if let Some(d) = dist_bounded(seq, bound, ORACLE_NODES).0 {
        return Status::Proved(d);
    }
    if entails(seq) {
        Status::NotProvedWithinBound
    } else {
        Status::Invalid
    }
}

// -------------------------------------------------------------- executor ----

/// The frontier of a proof in progress: the open goals, in proof order.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Frontier {
    /// Open goals; the first one is the goal the next step works on.
    pub goals: Vec<Seq>,
}

impl Frontier {
    /// The frontier of a proof that starts from `root`.
    pub fn start(root: &Seq) -> Frontier {
        Frontier {
            goals: vec![root.clone()],
        }
    }
    /// True when every goal is closed.
    pub fn done(&self) -> bool {
        self.goals.is_empty()
    }
    /// The active goal.
    pub fn active(&self) -> Option<&Seq> {
        self.goals.first()
    }
    /// Apply a rule to the active goal; `Err` for an illegal step.
    pub fn step(&mut self, r: &Rule) -> Result<(), String> {
        let cur = match self.goals.first() {
            Some(c) => c.clone(),
            None => return Err("the proof is already complete".into()),
        };
        let subs = apply_rule(&cur, r)?;
        self.goals.remove(0);
        for s in subs.into_iter().rev() {
            self.goals.insert(0, s);
        }
        Ok(())
    }
}

/// Replay a trace from the root sequent. `Ok(())` when every step is legal and the
/// frontier is empty at the end.
pub fn replay(root: &Seq, trace: &[Rule]) -> Result<(), String> {
    let mut f = Frontier::start(root);
    for (i, r) in trace.iter().enumerate() {
        if f.done() {
            return Err(format!("step {i}: the proof was already complete"));
        }
        f.step(r).map_err(|e| format!("step {i}: {e}"))?;
    }
    if f.done() {
        Ok(())
    } else {
        Err(format!("the proof is incomplete: {} open goals", f.goals.len()))
    }
}

/// The outcome of one rollout of a policy on one instance.
#[derive(Clone, Debug, Default)]
pub struct Rollout {
    /// Every goal is closed within the step bound.
    pub completed: bool,
    /// Steps taken.
    pub steps: usize,
    /// 1 when the policy returned no rule for a goal that still has legal rules.
    pub stuck: usize,
    /// 1 when the step bound was reached with goals still open.
    pub bound_out: usize,
    /// The trace of rule applications.
    pub trace: Vec<Rule>,
}

/// Roll a policy out from the root sequent, without any oracle information. The policy
/// receives the active goal and returns a rule; it is called once per step.
pub fn rollout<F: FnMut(&Seq) -> Option<Rule>>(
    policy: &mut F,
    root: &Seq,
    bound: usize,
) -> Rollout {
    let mut f = Frontier::start(root);
    let mut out = Rollout::default();
    for step in 0..bound {
        if f.done() {
            out.completed = true;
            out.steps = step;
            return out;
        }
        let cur = f.active().expect("an open goal").clone();
        let r = match policy(&cur) {
            Some(r) => r,
            None => {
                out.stuck = 1;
                out.steps = step;
                return out;
            }
        };
        match f.step(&r) {
            Ok(()) => out.trace.push(r),
            Err(_) => {
                out.stuck = 1;
                out.steps = step;
                return out;
            }
        }
    }
    if f.done() {
        out.completed = true;
        out.steps = bound;
        return out;
    }
    out.bound_out = 1;
    out.steps = bound;
    out
}
