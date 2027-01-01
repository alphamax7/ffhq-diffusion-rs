//! R2-06 — error detection, diagnosis and repair on derivation traces over integer
//! linear equations.
//!
//! **Language.** A *claim* is an equation `Σ c_i v_i = k` over three variables (`x`, `y`,
//! `z`, coefficients and constant in `i32`) or its negation (`Neq`). Equations are always
//! written in normal form — coefficients on the left, constant on the right — so that
//! equality of two equations is syntactic and a rule has exactly one correct result.
//!
//! **Rules.** A step states a claim and cites the steps (or problem premises) it was
//! derived from:
//!
//! | rule | premises | result |
//! | --- | --- | --- |
//! | `Given(i)` | problem premise `i` | that premise |
//! | `Scale(p, c)` | `p`, `c ≠ 0` | every coefficient and the constant multiplied by `c` |
//! | `AddEq(p, q)` | `p`, `q` | `p + q` |
//! | `SubEq(p, q)` | `p`, `q` | `p − q` |
//! | `Subst(p, q, v)` | `p`, `q`, `q` has a nonzero `v`-coefficient | `a·p − b·q` where `a = q[v]`, `b = p[v]`; eliminates `v` |
//! | `Solve(p, v)` | `p` solved for `v` (`v` the only nonzero coefficient, divisible) | `v = value` |
//! | `Neg(p)` | `p` | the claim with both sides negated |
//! | `Assume` | — | opens a sub-derivation whose hypothesis is the step's own claim |
//! | `CloseRaa` | — | closes the innermost open block whose hypothesis is `H`; requires a contradiction inside the block; concludes `¬H` |
//!
//! **Scopes.** A hypothesis introduced by `Assume` is visible only inside its block; a
//! step inside a block is visible only until the block is closed. After `CloseRaa` at step
//! `k` for a block opened at step `a`, the steps `a..k` are invisible to every later step.
//!
//! **What this module is.** The reference executor (`replay`) used by the generator to
//! build and validate traces, the rule semantics (`compute`) and the diagnosis categories.
//! The *independent checker* that decides a trace (and names the violated rule) lives in
//! `rep_check.rs` and re-implements all of this from the serialised text.

/// Number of variables.
pub const N_VARS: usize = 3;
/// Variable names.
pub const VAR_NAMES: [&str; N_VARS] = ["x", "y", "z"];
/// Number of rule kinds.
pub const RULE_KINDS: usize = 9;
/// Number of diagnosis categories.
pub const N_CATS: usize = 7;
/// Number of step labels: the seven categories plus `valid`.
pub const N_LABELS: usize = N_CATS + 1;

/// A linear equation in normal form: `Σ coef[i]·v_i = rhs`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct LinEq {
    /// Variable coefficients.
    pub coef: [i32; N_VARS],
    /// Right-hand constant.
    pub rhs: i32,
}

impl LinEq {
    /// Construct.
    pub fn new(coef: [i32; N_VARS], rhs: i32) -> LinEq {
        LinEq { coef, rhs }
    }
    /// The trivial equation `0 = 0`.
    pub fn zero() -> LinEq {
        LinEq { coef: [0; N_VARS], rhs: 0 }
    }
    /// Negate both sides.
    pub fn neg(&self) -> LinEq {
        LinEq {
            coef: [-self.coef[0], -self.coef[1], -self.coef[2]],
            rhs: -self.rhs,
        }
    }
    /// `self + o`.
    pub fn add(&self, o: &LinEq) -> LinEq {
        LinEq {
            coef: [
                self.coef[0] + o.coef[0],
                self.coef[1] + o.coef[1],
                self.coef[2] + o.coef[2],
            ],
            rhs: self.rhs + o.rhs,
        }
    }
    /// `self − o`.
    pub fn sub(&self, o: &LinEq) -> LinEq {
        LinEq {
            coef: [
                self.coef[0] - o.coef[0],
                self.coef[1] - o.coef[1],
                self.coef[2] - o.coef[2],
            ],
            rhs: self.rhs - o.rhs,
        }
    }
    /// `c · self`.
    pub fn scale(&self, c: i32) -> LinEq {
        LinEq {
            coef: [self.coef[0] * c, self.coef[1] * c, self.coef[2] * c],
            rhs: self.rhs * c,
        }
    }
    /// Number of nonzero variable coefficients.
    pub fn nz(&self) -> usize {
        self.coef.iter().filter(|c| **c != 0).count()
    }
    /// True when every variable coefficient is zero.
    pub fn zero_coefs(&self) -> bool {
        self.coef.iter().all(|c| *c == 0)
    }
    /// The absurdity `0 = k`, `k ≠ 0`.
    pub fn is_contradiction(&self) -> bool {
        self.zero_coefs() && self.rhs != 0
    }
    /// Canonical text `c0,c1,c2;rhs`.
    pub fn to_text(&self) -> String {
        format!(
            "{},{},{};{}",
            self.coef[0], self.coef[1], self.coef[2], self.rhs
        )
    }
    /// Parse the canonical text.
    pub fn parse(s: &str) -> Option<LinEq> {
        let (l, r) = s.split_once(';')?;
        let parts: Vec<&str> = l.split(',').collect();
        if parts.len() != N_VARS {
            return None;
        }
        let mut coef = [0i32; N_VARS];
        for (i, p) in parts.iter().enumerate() {
            coef[i] = p.parse().ok()?;
        }
        Some(LinEq {
            coef,
            rhs: r.parse().ok()?,
        })
    }
}

/// A claim: an equation or its negation.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Claim {
    /// The equation holds.
    Eq(LinEq),
    /// The equation does not hold.
    Neq(LinEq),
}

impl Claim {
    /// The underlying equation.
    pub fn lin(&self) -> LinEq {
        match self {
            Claim::Eq(e) | Claim::Neq(e) => *e,
        }
    }
    /// Logical negation of the claim.
    pub fn negate(&self) -> Claim {
        match self {
            Claim::Eq(e) => Claim::Neq(*e),
            Claim::Neq(e) => Claim::Eq(*e),
        }
    }
    /// True when the claim is absurd: `0 = k` with `k ≠ 0`, or `¬(0 = 0)`.
    pub fn is_contradiction(&self) -> bool {
        match self {
            Claim::Eq(e) => e.is_contradiction(),
            Claim::Neq(e) => e.zero_coefs() && e.rhs == 0,
        }
    }
    /// Canonical text: `eq[c0,c1,c2;rhs]` or `neq[...]`.
    pub fn to_text(&self) -> String {
        match self {
            Claim::Eq(e) => format!("eq[{}]", e.to_text()),
            Claim::Neq(e) => format!("neq[{}]", e.to_text()),
        }
    }
    /// Parse the canonical text.
    pub fn parse(s: &str) -> Option<Claim> {
        let t = s.trim();
        if let Some(inner) = t.strip_prefix("eq[").and_then(|x| x.strip_suffix(']')) {
            return Some(Claim::Eq(LinEq::parse(inner)?));
        }
        if let Some(inner) = t.strip_prefix("neq[").and_then(|x| x.strip_suffix(']')) {
            return Some(Claim::Neq(LinEq::parse(inner)?));
        }
        None
    }
}

/// A rule kind. Premises and arguments are stored on the [`Step`], so a malformed step
/// (too few premises, a missing argument) is representable and can be checked.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum RuleKind {
    /// Cite problem premise `i`.
    Given,
    /// Multiply a premise by a nonzero constant.
    Scale,
    /// Add two equations.
    AddEq,
    /// Subtract two equations.
    SubEq,
    /// Substitute a variable solved from one equation into another.
    Subst,
    /// Solve a single-variable equation.
    Solve,
    /// Negate both sides.
    Neg,
    /// Open a sub-derivation with the step's own claim as hypothesis.
    Assume,
    /// Close the innermost block by contradiction.
    CloseRaa,
}

/// All rule kinds, in id order.
pub const ALL_KINDS: [RuleKind; RULE_KINDS] = [
    RuleKind::Given,
    RuleKind::Scale,
    RuleKind::AddEq,
    RuleKind::SubEq,
    RuleKind::Subst,
    RuleKind::Solve,
    RuleKind::Neg,
    RuleKind::Assume,
    RuleKind::CloseRaa,
];

impl RuleKind {
    /// Stable id in `0..RULE_KINDS`.
    pub fn id(self) -> usize {
        match self {
            RuleKind::Given => 0,
            RuleKind::Scale => 1,
            RuleKind::AddEq => 2,
            RuleKind::SubEq => 3,
            RuleKind::Subst => 4,
            RuleKind::Solve => 5,
            RuleKind::Neg => 6,
            RuleKind::Assume => 7,
            RuleKind::CloseRaa => 8,
        }
    }
    /// Name used in the serialised trace.
    pub fn name(self) -> &'static str {
        match self {
            RuleKind::Given => "given",
            RuleKind::Scale => "scale",
            RuleKind::AddEq => "addeq",
            RuleKind::SubEq => "subeq",
            RuleKind::Subst => "subst",
            RuleKind::Solve => "solve",
            RuleKind::Neg => "neg",
            RuleKind::Assume => "assume",
            RuleKind::CloseRaa => "closeraa",
        }
    }
    /// Parse a rule name.
    pub fn from_name(s: &str) -> Option<RuleKind> {
        ALL_KINDS.iter().copied().find(|k| k.name() == s.trim())
    }
    /// Number of premises the rule requires.
    pub fn arity(self) -> usize {
        match self {
            RuleKind::Given | RuleKind::Scale | RuleKind::Solve | RuleKind::Neg => 1,
            RuleKind::AddEq | RuleKind::SubEq | RuleKind::Subst => 2,
            RuleKind::Assume | RuleKind::CloseRaa => 0,
        }
    }
    /// Number of integer arguments the rule requires.
    pub fn n_args(self) -> usize {
        match self {
            RuleKind::Scale | RuleKind::Subst | RuleKind::Solve => 1,
            _ => 0,
        }
    }
    /// Rules whose premises must be equations (not negated equations).
    pub fn needs_eq(self) -> bool {
        !matches!(self, RuleKind::Given | RuleKind::Assume | RuleKind::CloseRaa)
    }
}

/// One step of a derivation trace.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Step {
    /// The claim the step asserts.
    pub claim: Claim,
    /// The rule the step cites.
    pub kind: RuleKind,
    /// Premise indices (problem premise index for `Given`, earlier step indices otherwise).
    pub prem: Vec<usize>,
    /// Integer arguments (scale factor, or variable index).
    pub args: Vec<i32>,
}

impl Step {
    /// Build a step.
    pub fn new(claim: Claim, kind: RuleKind, prem: Vec<usize>, args: Vec<i32>) -> Step {
        Step {
            claim,
            kind,
            prem,
            args,
        }
    }
    /// Canonical text `claim|kind|p1,p2|a1`.
    pub fn to_text(&self) -> String {
        let p: Vec<String> = self.prem.iter().map(|x| x.to_string()).collect();
        let a: Vec<String> = self.args.iter().map(|x| x.to_string()).collect();
        format!(
            "{}|{}|{}|{}",
            self.claim.to_text(),
            self.kind.name(),
            p.join(","),
            a.join(",")
        )
    }
    /// Parse the canonical text.
    pub fn parse(line: &str) -> Option<Step> {
        let f: Vec<&str> = line.trim().split('|').collect();
        if f.len() != 4 {
            return None;
        }
        let claim = Claim::parse(f[0])?;
        let kind = RuleKind::from_name(f[1])?;
        let prem: Vec<usize> = if f[2].is_empty() {
            Vec::new()
        } else {
            let mut v = Vec::new();
            for x in f[2].split(',') {
                v.push(x.parse().ok()?);
            }
            v
        };
        let args: Vec<i32> = if f[3].is_empty() {
            Vec::new()
        } else {
            let mut v = Vec::new();
            for x in f[3].split(',') {
                v.push(x.parse().ok()?);
            }
            v
        };
        Some(Step {
            claim,
            kind,
            prem,
            args,
        })
    }
}

/// Serialise a trace: one step per line.
pub fn trace_text(trace: &[Step]) -> String {
    trace
        .iter()
        .map(|s| s.to_text())
        .collect::<Vec<String>>()
        .join("\n")
}

/// Parse a trace from its text.
pub fn parse_trace(text: &str) -> Option<Vec<Step>> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        out.push(Step::parse(line)?);
    }
    Some(out)
}

/// A problem: the premises and the goal claim the trace must establish.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Problem {
    /// Given equations.
    pub premises: Vec<LinEq>,
    /// The claim the last step must equal.
    pub goal: Claim,
}

impl Problem {
    /// Canonical text.
    pub fn to_text(&self) -> String {
        let ps: Vec<String> = self.premises.iter().map(|p| p.to_text()).collect();
        format!("premises={};goal={}", ps.join(","), self.goal.to_text())
    }
}

/// The seven diagnosis categories (the violated rule, in structured form).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum Cat {
    /// The rule cannot be applied to the cited premises (scale by zero, solving a
    /// non-solvable equation, substituting a variable the equation does not contain).
    InvalidOperation,
    /// The rule applies but the stated claim has a flipped sign.
    SignError,
    /// The rule applies but the stated claim is a different equation (arithmetic slip).
    ArithmeticError,
    /// A premise is unavailable (not derived yet) or of the wrong type, or a `Given`
    /// states something other than the cited premise.
    IllegalInference,
    /// A premise the rule needs is missing (wrong arity).
    DroppedPremise,
    /// The stated claim is the result of substituting a different variable or premise.
    WrongSubstitution,
    /// An assumption was cited outside its block, or a block was closed without a
    /// contradiction / with the wrong conclusion.
    ScopeViolation,
}

/// All categories in id order.
pub const ALL_CATS: [Cat; N_CATS] = [
    Cat::InvalidOperation,
    Cat::SignError,
    Cat::ArithmeticError,
    Cat::IllegalInference,
    Cat::DroppedPremise,
    Cat::WrongSubstitution,
    Cat::ScopeViolation,
];

impl Cat {
    /// Id in `0..N_CATS`.
    pub fn id(self) -> usize {
        ALL_CATS.iter().position(|c| *c == self).unwrap()
    }
    /// Stable name.
    pub fn name(self) -> &'static str {
        match self {
            Cat::InvalidOperation => "invalid_operation",
            Cat::SignError => "sign_error",
            Cat::ArithmeticError => "arithmetic_error",
            Cat::IllegalInference => "illegal_inference",
            Cat::DroppedPremise => "dropped_premise",
            Cat::WrongSubstitution => "wrong_substitution",
            Cat::ScopeViolation => "scope_violation",
        }
    }
}

/// Label id of a valid step.
pub const LABEL_VALID: usize = N_CATS;

/// Name of a step label (`0..N_LABELS`).
pub fn label_name(l: usize) -> &'static str {
    if l == LABEL_VALID {
        "valid"
    } else {
        ALL_CATS[l].name()
    }
}

/// The result the rule produces, given the premise claims and arguments. `Err` means the
/// rule is **not applicable** (an invalid operation), not that the stated claim is wrong.
pub fn compute(
    kind: RuleKind,
    prem: &[Claim],
    args: &[i32],
    premises: &[LinEq],
) -> Result<Claim, String> {
    match kind {
        RuleKind::Given => Err("given: the cited premise is not part of the claim list".to_string()),
        RuleKind::Scale => {
            let c = *args.first().ok_or("scale: missing factor")?;
            if c == 0 {
                return Err("scale: factor is zero".to_string());
            }
            let e = eq_of(prem.first().ok_or("scale: no premise")?)?;
            Ok(Claim::Eq(e.scale(c)))
        }
        RuleKind::AddEq => {
            if prem.len() < 2 {
                return Err("addeq: needs two premises".to_string());
            }
            let a = eq_of(&prem[0])?;
            let b = eq_of(&prem[1])?;
            Ok(Claim::Eq(a.add(&b)))
        }
        RuleKind::SubEq => {
            if prem.len() < 2 {
                return Err("subeq: needs two premises".to_string());
            }
            let a = eq_of(&prem[0])?;
            let b = eq_of(&prem[1])?;
            Ok(Claim::Eq(a.sub(&b)))
        }
        RuleKind::Subst => {
            if prem.len() < 2 {
                return Err("subst: needs two premises".to_string());
            }
            let v = *args.first().ok_or("subst: missing variable")?;
            if v < 0 || v as usize >= N_VARS {
                return Err("subst: variable out of range".to_string());
            }
            let v = v as usize;
            let p = eq_of(&prem[0])?;
            let q = eq_of(&prem[1])?;
            let a = q.coef[v];
            if a == 0 {
                return Err("subst: the second premise has no such variable".to_string());
            }
            let b = p.coef[v];
            Ok(Claim::Eq(p.scale(a).sub(&q.scale(b))))
        }
        RuleKind::Solve => {
            let v = *args.first().ok_or("solve: missing variable")?;
            if v < 0 || v as usize >= N_VARS {
                return Err("solve: variable out of range".to_string());
            }
            let v = v as usize;
            let e = eq_of(prem.first().ok_or("solve: no premise")?)?;
            let c = e.coef[v];
            if c == 0 {
                return Err("solve: the equation has no such variable".to_string());
            }
            if e.nz() != 1 {
                return Err("solve: the equation is not solved for one variable".to_string());
            }
            if e.rhs % c != 0 {
                return Err("solve: the solution is not an integer".to_string());
            }
            let mut coef = [0i32; N_VARS];
            coef[v] = 1;
            Ok(Claim::Eq(LinEq::new(coef, e.rhs / c)))
        }
        RuleKind::Neg => {
            let c = prem.first().ok_or("neg: no premise")?;
            Ok(match c {
                Claim::Eq(e) => Claim::Eq(e.neg()),
                Claim::Neq(e) => Claim::Neq(e.neg()),
            })
        }
        RuleKind::Assume => Err("assume: the hypothesis is the step's own claim".to_string()),
        RuleKind::CloseRaa => Err("closeraa: the conclusion is the negated hypothesis".to_string()),
    }
}

/// The equation of a premise claim; a negated equation is the wrong type for these rules.
fn eq_of(c: &Claim) -> Result<LinEq, String> {
    match c {
        Claim::Eq(e) => Ok(*e),
        Claim::Neq(_) => Err("premise is a negated equation".to_string()),
    }
}

/// The three sign-slip variants of a claim (all signs flipped, right-hand side only,
/// coefficients only), excluding the claim itself.
pub fn sign_variants(c: &Claim) -> Vec<Claim> {
    let e = c.lin();
    let mk = |x: LinEq| -> Claim {
        match c {
            Claim::Eq(_) => Claim::Eq(x),
            Claim::Neq(_) => Claim::Neq(x),
        }
    };
    let mut out = Vec::new();
    for v in [
        mk(e.neg()),
        mk(LinEq {
            coef: e.coef,
            rhs: -e.rhs,
        }),
        mk(LinEq {
            coef: [-e.coef[0], -e.coef[1], -e.coef[2]],
            rhs: e.rhs,
        }),
    ] {
        if v != *c && !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// An open assumption block.
#[derive(Clone, Debug)]
struct Scope {
    hyp: Claim,
    assume_idx: usize,
    contrad: bool,
}

/// Reference replay of a trace. `Ok(())` when the whole trace is valid; otherwise the
/// earliest failing step and a plain-text reason. This is the executor used by the
/// generator; the independent checker in `rep_check.rs` re-implements the same semantics
/// from the serialised text and names the violated rule.
pub fn replay(problem: &Problem, trace: &[Step]) -> Result<(), (usize, String)> {
    let n = trace.len();
    let mut visible = vec![true; n];
    let mut scopes: Vec<Scope> = Vec::new();
    for (i, st) in trace.iter().enumerate() {
        // premise availability
        if st.prem.len() != st.kind.arity() {
            return Err((i, format!("wrong number of premises for {}", st.kind.name())));
        }
        if st.args.len() != st.kind.n_args() {
            return Err((i, format!("wrong number of arguments for {}", st.kind.name())));
        }
        if st.kind == RuleKind::Given {
            let pi = st.prem[0];
            if pi >= problem.premises.len() {
                return Err((i, "given: premise index out of range".to_string()));
            }
        } else {
            for &j in st.prem.iter() {
                if j >= i {
                    return Err((i, format!("premise {j} is not derived yet")));
                }
                if !visible[j] {
                    return Err((i, format!("premise {j} is outside its scope")));
                }
            }
        }
        if st.kind == RuleKind::Assume {
            scopes.push(Scope {
                hyp: st.claim,
                assume_idx: i,
                contrad: false,
            });
            if st.claim.is_contradiction() {
                for s in scopes.iter_mut() {
                    s.contrad = true;
                }
            }
            continue;
        }
        if st.kind == RuleKind::CloseRaa {
            let sc = match scopes.pop() {
                Some(s) => s,
                None => return Err((i, "closeraa: no open block".to_string())),
            };
            if !sc.contrad {
                return Err((i, "closeraa: no contradiction inside the block".to_string()));
            }
            if st.claim != sc.hyp.negate() {
                return Err((i, "closeraa: conclusion is not the negated hypothesis".to_string()));
            }
            for v in visible.iter_mut().take(i).skip(sc.assume_idx) {
                *v = false;
            }
            continue;
        }
        // ordinary rule
        if st.kind == RuleKind::Given {
            let expected = Claim::Eq(problem.premises[st.prem[0]]);
            if st.claim != expected {
                return Err((i, format!("stated {} but the premise says {}", st.claim.to_text(), expected.to_text())));
            }
            if st.claim.is_contradiction() {
                for s in scopes.iter_mut() {
                    s.contrad = true;
                }
            }
            continue;
        }
        let prem_claims: Vec<Claim> = st.prem.iter().map(|&j| trace[j].claim).collect();
        if st.kind.needs_eq() && prem_claims.iter().any(|c| matches!(c, Claim::Neq(_))) {
            return Err((i, "premise is a negated equation".to_string()));
        }
        let expected = match compute(st.kind, &prem_claims, &st.args, &problem.premises) {
            Ok(c) => c,
            Err(e) => return Err((i, e)),
        };
        if st.claim != expected {
            return Err((
                i,
                format!("stated {} but the rule gives {}", st.claim.to_text(), expected.to_text()),
            ));
        }
        if st.claim.is_contradiction() {
            for s in scopes.iter_mut() {
                s.contrad = true;
            }
        }
    }
    Ok(())
}

/// The visibility of every step of a trace after replaying it (steps inside a closed
/// block are invisible). Assumes the trace is valid.
pub fn visibility(trace: &[Step]) -> Vec<bool> {
    let n = trace.len();
    let mut visible = vec![true; n];
    let mut stack: Vec<usize> = Vec::new();
    for (i, st) in trace.iter().enumerate() {
        match st.kind {
            RuleKind::Assume => stack.push(i),
            RuleKind::CloseRaa => {
                if let Some(a) = stack.pop() {
                    for v in visible.iter_mut().take(i).skip(a) {
                        *v = false;
                    }
                }
            }
            _ => {}
        }
    }
    visible
}

/// True when `problem.goal` is `Eq(v = val)` for a single variable: returns `(v, val)`.
pub fn single_var_goal(goal: &Claim) -> Option<(usize, i32)> {
    if let Claim::Eq(e) = goal {
        if e.nz() == 1 {
            for v in 0..N_VARS {
                if e.coef[v] != 0 && e.rhs % e.coef[v] == 0 {
                    return Some((v, e.rhs / e.coef[v]));
                }
            }
        }
    }
    None
}

/// A 64-bit FNV-1a hash of a string.
pub fn hash_text(s: &str) -> u64 {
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

/// A 16-hex-digit digest of a set of texts.
pub fn digest(texts: &[String]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for t in texts {
        let x = hash_text(t);
        h ^= x;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    format!("{:016x}", h)
}
