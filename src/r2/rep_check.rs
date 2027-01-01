//! R2-06 — the independent checker.
//!
//! The checker reads only the serialised trace text and the problem, re-implements the
//! rule semantics from scratch (in `i64`, with its own arithmetic and its own scope
//! bookkeeping) and returns a **structured verdict**: valid, or the earliest invalid step
//! with the violated rule named by a diagnosis category and a one-line explanation.
//!
//! It shares no code with `rep.rs` beyond the value types and the text format, and it
//! never sees the generator's fault metadata. A second entry point, [`check_shallow`],
//! implements the *syntax / rule-shape only* baseline: it checks premise counts, premise
//! availability, scope visibility and premise types but does no arithmetic at all.

use super::rep::{
    Cat, Claim, LinEq, Problem, RuleKind, Step, N_VARS,
};

/// The checker's verdict on one trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// True when the whole trace is accepted.
    pub valid: bool,
    /// Index of the earliest invalid step (the trace length when valid).
    pub step: usize,
    /// The violated rule, when invalid.
    pub cat: Option<Cat>,
    /// A one-line explanation.
    pub detail: String,
}

impl Verdict {
    fn ok(n: usize) -> Verdict {
        Verdict {
            valid: true,
            step: n,
            cat: None,
            detail: "accepted".to_string(),
        }
    }
    fn bad(step: usize, cat: Cat, detail: &str) -> Verdict {
        Verdict {
            valid: false,
            step,
            cat: Some(cat),
            detail: detail.to_string(),
        }
    }
}

/// i64 form of an equation, for the checker's own arithmetic.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Eq64 {
    c: [i64; N_VARS],
    r: i64,
}

impl Eq64 {
    fn of(e: &LinEq) -> Eq64 {
        Eq64 {
            c: [e.coef[0] as i64, e.coef[1] as i64, e.coef[2] as i64],
            r: e.rhs as i64,
        }
    }
    fn lin(&self) -> Option<LinEq> {
        let mut coef = [0i32; N_VARS];
        for i in 0..N_VARS {
            if self.c[i] > i32::MAX as i64 || self.c[i] < i32::MIN as i64 {
                return None;
            }
            coef[i] = self.c[i] as i32;
        }
        if self.r > i32::MAX as i64 || self.r < i32::MIN as i64 {
            return None;
        }
        Some(LinEq {
            coef,
            rhs: self.r as i32,
        })
    }
    fn nz(&self) -> usize {
        self.c.iter().filter(|x| **x != 0).count()
    }
}

fn eq_of(c: &Claim) -> Result<Eq64, String> {
    match c {
        Claim::Eq(e) => Ok(Eq64::of(e)),
        Claim::Neq(_) => Err("the premise is a negated equation".to_string()),
    }
}

/// The checker's own rule evaluation. `Err` means the rule cannot be applied.
fn expected_of(
    kind: RuleKind,
    prem: &[Claim],
    args: &[i32],
    premises: &[LinEq],
) -> Result<Claim, String> {
    match kind {
        RuleKind::Given => Err("given is checked against the premises directly".to_string()),
        RuleKind::Scale => {
            let f = *args.first().ok_or("no factor")?;
            if f == 0 {
                return Err("factor is zero".to_string());
            }
            let a = eq_of(prem.first().ok_or("no premise")?)?;
            let mut out = Eq64 {
                c: [0; N_VARS],
                r: a.r * f as i64,
            };
            for i in 0..N_VARS {
                out.c[i] = a.c[i] * f as i64;
            }
            out.lin().map(Claim::Eq).ok_or("overflow".to_string())
        }
        RuleKind::AddEq | RuleKind::SubEq => {
            if prem.len() < 2 {
                return Err("needs two premises".to_string());
            }
            let a = eq_of(&prem[0])?;
            let b = eq_of(&prem[1])?;
            let s: i64 = if kind == RuleKind::AddEq { 1 } else { -1 };
            let mut out = Eq64 {
                c: [0; N_VARS],
                r: a.r + s * b.r,
            };
            for i in 0..N_VARS {
                out.c[i] = a.c[i] + s * b.c[i];
            }
            out.lin().map(Claim::Eq).ok_or("overflow".to_string())
        }
        RuleKind::Subst => {
            if prem.len() < 2 {
                return Err("needs two premises".to_string());
            }
            let v = *args.first().ok_or("no variable")?;
            if v < 0 || v as usize >= N_VARS {
                return Err("variable out of range".to_string());
            }
            let v = v as usize;
            let p = eq_of(&prem[0])?;
            let q = eq_of(&prem[1])?;
            if q.c[v] == 0 {
                return Err("the second premise does not contain the variable".to_string());
            }
            // a·p − b·q with a = q[v], b = p[v]
            let (a, b) = (q.c[v], p.c[v]);
            let mut out = Eq64 {
                c: [0; N_VARS],
                r: a * p.r - b * q.r,
            };
            for i in 0..N_VARS {
                out.c[i] = a * p.c[i] - b * q.c[i];
            }
            out.lin().map(Claim::Eq).ok_or("overflow".to_string())
        }
        RuleKind::Solve => {
            let v = *args.first().ok_or("no variable")?;
            if v < 0 || v as usize >= N_VARS {
                return Err("variable out of range".to_string());
            }
            let v = v as usize;
            let a = eq_of(prem.first().ok_or("no premise")?)?;
            if a.c[v] == 0 {
                return Err("the equation does not contain the variable".to_string());
            }
            if a.nz() != 1 {
                return Err("the equation is not solved for one variable".to_string());
            }
            if a.r % a.c[v] != 0 {
                return Err("the solution is not an integer".to_string());
            }
            let mut coef = [0i32; N_VARS];
            coef[v] = 1;
            Ok(Claim::Eq(LinEq {
                coef,
                rhs: (a.r / a.c[v]) as i32,
            }))
        }
        RuleKind::Neg => {
            let c = prem.first().ok_or("no premise")?;
            match c {
                Claim::Eq(e) => Ok(Claim::Eq(e.neg())),
                Claim::Neq(e) => Ok(Claim::Neq(e.neg())),
            }
        }
        RuleKind::Assume => Err("assume".to_string()),
        RuleKind::CloseRaa => Err("closeraa".to_string()),
    }
}

/// The three sign-slip variants of a claim, in the checker's own form.
fn is_sign_slip(stated: &Claim, expected: &Claim) -> bool {
    let e = expected.lin();
    let flip = |x: LinEq| -> Claim {
        match expected {
            Claim::Eq(_) => Claim::Eq(x),
            Claim::Neq(_) => Claim::Neq(x),
        }
    };
    let cands = [
        flip(e.neg()),
        flip(LinEq {
            coef: e.coef,
            rhs: -e.rhs,
        }),
        flip(LinEq {
            coef: [-e.coef[0], -e.coef[1], -e.coef[2]],
            rhs: e.rhs,
        }),
    ];
    cands.iter().any(|c| c == stated && c != expected)
}

/// An open assumption block as the checker tracks it.
struct Block {
    hyp: Claim,
    opened_at: usize,
    saw_contradiction: bool,
}

/// Check a trace given as parsed steps. (The text entry point below is what the
/// experiment uses.)
pub fn check(problem: &Problem, trace: &[Step]) -> Verdict {
    let n = trace.len();
    let mut alive = vec![true; n];
    let mut blocks: Vec<Block> = Vec::new();

    for (i, st) in trace.iter().enumerate() {
        // ---- shape of the step -------------------------------------------------
        if st.args.len() != st.kind.n_args() {
            return Verdict::bad(
                i,
                Cat::InvalidOperation,
                &format!("{} takes {} argument(s)", st.kind.name(), st.kind.n_args()),
            );
        }
        let need = st.kind.arity();
        if st.prem.len() < need {
            return Verdict::bad(
                i,
                Cat::DroppedPremise,
                &format!(
                    "{} needs {} premise(s), {} given",
                    st.kind.name(),
                    need,
                    st.prem.len()
                ),
            );
        }
        if st.prem.len() > need {
            return Verdict::bad(
                i,
                Cat::IllegalInference,
                &format!("{} takes {} premise(s)", st.kind.name(), need),
            );
        }

        // ---- availability of the cited premises --------------------------------
        if st.kind == RuleKind::Given {
            if st.prem[0] >= problem.premises.len() {
                return Verdict::bad(
                    i,
                    Cat::DroppedPremise,
                    &format!("there is no premise {}", st.prem[0]),
                );
            }
        } else {
            for &j in st.prem.iter() {
                if j >= i {
                    return Verdict::bad(
                        i,
                        Cat::IllegalInference,
                        &format!("premise {j} is not derived yet"),
                    );
                }
                if !alive[j] {
                    return Verdict::bad(
                        i,
                        Cat::ScopeViolation,
                        &format!("premise {j} belongs to a closed block"),
                    );
                }
            }
        }

        // ---- assumption blocks --------------------------------------------------
        if st.kind == RuleKind::Assume {
            blocks.push(Block {
                hyp: st.claim,
                opened_at: i,
                saw_contradiction: st.claim.is_contradiction(),
            });
            if st.claim.is_contradiction() {
                for b in blocks.iter_mut() {
                    b.saw_contradiction = true;
                }
            }
            continue;
        }
        if st.kind == RuleKind::CloseRaa {
            let b = match blocks.pop() {
                Some(b) => b,
                None => {
                    return Verdict::bad(i, Cat::InvalidOperation, "no open block to close")
                }
            };
            if !b.saw_contradiction {
                return Verdict::bad(
                    i,
                    Cat::ScopeViolation,
                    "the block derives no contradiction",
                );
            }
            if st.claim != b.hyp.negate() {
                return Verdict::bad(
                    i,
                    Cat::ScopeViolation,
                    "the discharge does not conclude the negation of the hypothesis",
                );
            }
            for a in alive.iter_mut().take(i).skip(b.opened_at) {
                *a = false;
            }
            continue;
        }

        // ---- premise types -------------------------------------------------------
        if st.kind.needs_eq() && st.prem.iter().any(|&j| matches!(trace[j].claim, Claim::Neq(_))) {
            return Verdict::bad(
                i,
                Cat::IllegalInference,
                &format!("{} needs equation premises", st.kind.name()),
            );
        }

        let prem_claims: Vec<Claim> = if st.kind == RuleKind::Given {
            Vec::new()
        } else {
            st.prem.iter().map(|&j| trace[j].claim).collect()
        };
        let expected = if st.kind == RuleKind::Given {
            Claim::Eq(problem.premises[st.prem[0]])
        } else {
            match expected_of(st.kind, &prem_claims, &st.args, &problem.premises) {
            Ok(c) => c,
                Err(why) => {
                    return Verdict::bad(
                        i,
                        Cat::InvalidOperation,
                        &format!("{} cannot be applied: {why}", st.kind.name()),
                    )
                }
            }
        };

        if st.claim != expected {
            // ---- diagnosis of a wrong claim -------------------------------------
            if st.kind == RuleKind::Given {
                let cited = Claim::Eq(problem.premises[st.prem[0]]);
                let other = problem
                    .premises
                    .iter()
                    .enumerate()
                    .any(|(k, p)| k != st.prem[0] && Claim::Eq(*p) == st.claim);
                if other {
                    return Verdict::bad(
                        i,
                        Cat::IllegalInference,
                        "the stated claim is another premise, not the cited one",
                    );
                }
                if is_sign_slip(&st.claim, &cited) {
                    return Verdict::bad(i, Cat::SignError, "sign slip on a cited premise");
                }
                return Verdict::bad(
                    i,
                    Cat::ArithmeticError,
                    "the stated claim is not the cited premise",
                );
            }
            if st.kind == RuleKind::Subst {
                // a different variable
                let v = st.args[0];
                for alt in 0..N_VARS as i32 {
                    if alt == v {
                        continue;
                    }
                    if let Ok(c) = expected_of(st.kind, &prem_claims, &[alt], &problem.premises) {
                        if c == st.claim {
                            return Verdict::bad(
                                i,
                                Cat::WrongSubstitution,
                                "the claim is what substituting a different variable gives",
                            );
                        }
                    }
                }
                // a different second premise
                let v = v as usize;
                for j in 0..i {
                    if j == st.prem[1] || !alive[j] || st.prem.contains(&j) {
                        continue;
                    }
                    let alt = vec![prem_claims[0], trace[j].claim];
                    if let Ok(c) = expected_of(st.kind, &alt, &st.args, &problem.premises) {
                        if c == st.claim {
                            return Verdict::bad(
                                i,
                                Cat::WrongSubstitution,
                                &format!("the claim is what substituting from step {j} gives"),
                            );
                        }
                    }
                    let _ = v;
                }
            }
            if st.kind == RuleKind::SubEq {
                let swapped = vec![prem_claims[1], prem_claims[0]];
                if let Ok(c) = expected_of(st.kind, &swapped, &st.args, &problem.premises) {
                    if c == st.claim {
                        return Verdict::bad(
                            i,
                            Cat::SignError,
                            "the subtraction is taken in the wrong order",
                        );
                    }
                }
            }
            if st.kind == RuleKind::Scale {
                let flipped = [-st.args[0]];
                if let Ok(c) = expected_of(st.kind, &prem_claims, &flipped, &problem.premises) {
                    if c == st.claim {
                        return Verdict::bad(i, Cat::SignError, "the scale factor has the wrong sign");
                    }
                }
            }
            if is_sign_slip(&st.claim, &expected) {
                return Verdict::bad(i, Cat::SignError, "a sign is flipped in the stated claim");
            }
            return Verdict::bad(
                i,
                Cat::ArithmeticError,
                &format!(
                    "stated {} but the rule gives {}",
                    st.claim.to_text(),
                    expected.to_text()
                ),
            );
        }
        if st.claim.is_contradiction() {
            for b in blocks.iter_mut() {
                b.saw_contradiction = true;
            }
        }
    }
    Verdict::ok(n)
}

/// Check a trace given as serialised text.
pub fn check_text(problem: &Problem, text: &str) -> Verdict {
    let mut trace: Vec<Step> = Vec::new();
    for (i, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        match Step::parse(line) {
            Some(s) => trace.push(s),
            None => {
                return Verdict::bad(
                    i,
                    Cat::IllegalInference,
                    "the step cannot be parsed",
                )
            }
        }
    }
    check(problem, &trace)
}

/// The **syntax / rule-shape only** baseline: premise counts, premise availability,
/// scope visibility, premise types and the presence of a hypothesis. No arithmetic.
pub fn check_shallow(problem: &Problem, trace: &[Step]) -> Verdict {
    let n = trace.len();
    let mut alive = vec![true; n];
    let mut blocks: Vec<(Claim, usize)> = Vec::new();
    for (i, st) in trace.iter().enumerate() {
        if st.args.len() != st.kind.n_args() {
            return Verdict::bad(i, Cat::InvalidOperation, "wrong number of arguments");
        }
        let need = st.kind.arity();
        if st.prem.len() < need {
            return Verdict::bad(i, Cat::DroppedPremise, "too few premises");
        }
        if st.prem.len() > need {
            return Verdict::bad(i, Cat::IllegalInference, "too many premises");
        }
        if st.kind == RuleKind::Given {
            if st.prem[0] >= problem.premises.len() {
                return Verdict::bad(i, Cat::DroppedPremise, "no such premise");
            }
        } else {
            for &j in st.prem.iter() {
                if j >= i {
                    return Verdict::bad(i, Cat::IllegalInference, "premise not derived yet");
                }
                if !alive[j] {
                    return Verdict::bad(i, Cat::ScopeViolation, "premise outside its scope");
                }
            }
        }
        if st.kind == RuleKind::Assume {
            blocks.push((st.claim, i));
            continue;
        }
        if st.kind == RuleKind::CloseRaa {
            match blocks.pop() {
                None => return Verdict::bad(i, Cat::InvalidOperation, "no open block"),
                Some((h, a)) => {
                    if st.claim != h.negate() {
                        return Verdict::bad(i, Cat::ScopeViolation, "wrong discharge");
                    }
                    for x in alive.iter_mut().take(i).skip(a) {
                        *x = false;
                    }
                }
            }
            continue;
        }
        if st.kind.needs_eq() && st.prem.iter().any(|&j| matches!(trace[j].claim, Claim::Neq(_))) {
            return Verdict::bad(i, Cat::IllegalInference, "wrong premise type");
        }
    }
    Verdict::ok(n)
}
