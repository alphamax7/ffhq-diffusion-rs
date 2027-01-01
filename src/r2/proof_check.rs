//! R2-04 — the **independent proof checker**.
//!
//! This module re-implements the propositional language and every rule of the sequent
//! calculus from scratch. It shares no type, no parser, no helper and no search code
//! with `proof.rs`: it takes the root sequent and the trace as *text* (the canonical
//! S-expression form and the rule names) and validates the trace step by step.
//!
//! What it checks:
//!
//! 1. every step is a sound application of the named rule to the current goal sequent;
//! 2. the assumptions introduced by `implies_i`, `not_i`, `raa`, `or_e` and `lem` are
//!    visible **only** inside the subgoal that introduced them — each subgoal carries its
//!    own context list, so a step that cites a formula from another branch fails;
//! 3. the trace ends with every goal closed, and it does not continue after that.
//!
//! It performs no search: it never asks which rule would be useful, only whether the
//! step that was given is legal.

/// A formula of the checker's own language.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Cf {
    Atom(u32),
    Bot,
    Not(Box<Cf>),
    And(Box<Cf>, Box<Cf>),
    Or(Box<Cf>, Box<Cf>),
    Implies(Box<Cf>, Box<Cf>),
}

fn negate(f: &Cf) -> Cf {
    Cf::Not(Box::new(f.clone()))
}

// ------------------------------------------------------------------ parser ----

fn tokenize(s: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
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
    out
}

/// Parse the canonical S-expression form of a formula.
pub fn parse_formula(text: &str) -> Result<Cf, String> {
    let toks = tokenize(text);
    let mut pos = 0usize;
    let f = parse_expr(&toks, &mut pos)?;
    if pos != toks.len() {
        return Err(format!("trailing tokens in formula: {text}"));
    }
    Ok(f)
}

fn parse_expr(toks: &[String], pos: &mut usize) -> Result<Cf, String> {
    if *pos >= toks.len() || toks[*pos] != "(" {
        return Err("expected '('".to_string());
    }
    *pos += 1;
    if *pos >= toks.len() {
        return Err("unexpected end of formula".to_string());
    }
    let head = toks[*pos].clone();
    *pos += 1;
    let f = match head.as_str() {
        "bot" => Cf::Bot,
        "atom" => {
            if *pos >= toks.len() {
                return Err("atom without an index".to_string());
            }
            let n: u32 = toks[*pos].parse().map_err(|_| "atom index is not a number".to_string())?;
            *pos += 1;
            Cf::Atom(n)
        }
        "not" => {
            let a = parse_expr(toks, pos)?;
            Cf::Not(Box::new(a))
        }
        "and" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Cf::And(Box::new(a), Box::new(b))
        }
        "or" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Cf::Or(Box::new(a), Box::new(b))
        }
        "implies" => {
            let a = parse_expr(toks, pos)?;
            let b = parse_expr(toks, pos)?;
            Cf::Implies(Box::new(a), Box::new(b))
        }
        other => return Err(format!("unknown connective {other}")),
    };
    if *pos >= toks.len() || toks[*pos] != ")" {
        return Err("expected ')'".to_string());
    }
    *pos += 1;
    Ok(f)
}

// ------------------------------------------------------------- the checker ----

/// The verdict on one trace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Verdict {
    /// Every step was accepted.
    pub accepted: bool,
    /// The first failing step index, when the trace was rejected.
    pub failed_step: Option<usize>,
    /// Why it was rejected.
    pub reason: Option<String>,
    /// Steps accepted before the failure (or all steps when accepted).
    pub accepted_steps: usize,
}

/// An open goal of the replay: its own context and its goal formula.
struct Goal {
    ctx: Vec<Cf>,
    goal: Cf,
}

fn has(ctx: &[Cf], f: &Cf) -> bool {
    ctx.iter().any(|x| x == f)
}

/// Check a trace. `premises` and `goal` are canonical formula texts; `trace` is a list of
/// `(rule name, argument formula text)` pairs, the argument being empty for rules that
/// take none. The first open goal of the frontier is the goal a step works on, and a
/// rule's subgoals are pushed in order (depth-first, left to right).
pub fn check(premises: &[String], goal: &str, trace: &[(String, String)]) -> Verdict {
    let mut ctx: Vec<Cf> = Vec::new();
    for p in premises {
        match parse_formula(p) {
            Ok(f) => ctx.push(f),
            Err(e) => {
                return Verdict {
                    accepted: false,
                    failed_step: Some(0),
                    reason: Some(format!("premise does not parse: {e}")),
                    accepted_steps: 0,
                }
            }
        }
    }
    let root = match parse_formula(goal) {
        Ok(f) => f,
        Err(e) => {
            return Verdict {
                accepted: false,
                failed_step: Some(0),
                reason: Some(format!("goal does not parse: {e}")),
                accepted_steps: 0,
            }
        }
    };
    let mut frontier: Vec<Goal> = vec![Goal { ctx, goal: root }];
    let mut accepted_steps = 0usize;
    for (i, (name, arg)) in trace.iter().enumerate() {
        if frontier.is_empty() {
            return Verdict {
                accepted: false,
                failed_step: Some(i),
                reason: Some("a step follows the end of the proof".to_string()),
                accepted_steps,
            };
        }
        let g = frontier.remove(0);
        let a = if arg.trim().is_empty() {
            None
        } else {
            match parse_formula(arg) {
                Ok(f) => Some(f),
                Err(e) => {
                    return Verdict {
                        accepted: false,
                        failed_step: Some(i),
                        reason: Some(format!("argument does not parse: {e}")),
                        accepted_steps,
                    }
                }
            }
        };
        let subs: Vec<Goal> = match apply(name, a.as_ref(), &g) {
            Ok(v) => v,
            Err(e) => {
                return Verdict {
                    accepted: false,
                    failed_step: Some(i),
                    reason: Some(e),
                    accepted_steps,
                }
            }
        };
        for s in subs.into_iter().rev() {
            frontier.insert(0, s);
        }
        accepted_steps += 1;
    }
    if !frontier.is_empty() {
        return Verdict {
            accepted: false,
            failed_step: None,
            reason: Some(format!("{} open goals remain", frontier.len())),
            accepted_steps,
        };
    }
    Verdict {
        accepted: true,
        failed_step: None,
        reason: None,
        accepted_steps,
    }
}

/// Validate one rule application and return its subgoals. This is the checker's own
/// statement of each rule; it does not consult the executor of `proof.rs`.
fn apply(name: &str, arg: Option<&Cf>, g: &Goal) -> Result<Vec<Goal>, String> {
    let ctx = &g.ctx;
    let goal = &g.goal;
    let need_arg = || -> Result<Cf, String> {
        arg.cloned().ok_or_else(|| format!("{name} needs a formula argument"))
    };
    let no_arg = || -> Result<(), String> {
        if arg.is_some() {
            Err(format!("{name} takes no argument"))
        } else {
            Ok(())
        }
    };
    match name {
        "ax" => {
            no_arg()?;
            if has(ctx, goal) {
                Ok(Vec::new())
            } else {
                Err("ax: the goal is not among the assumptions in scope".to_string())
            }
        }
        "and_i" => {
            no_arg()?;
            match goal {
                Cf::And(a, b) => Ok(vec![
                    Goal { ctx: ctx.clone(), goal: (**a).clone() },
                    Goal { ctx: ctx.clone(), goal: (**b).clone() },
                ]),
                _ => Err("and_i: the goal is not a conjunction".to_string()),
            }
        }
        "and_el" => {
            let c = need_arg()?;
            match (&c, goal) {
                (Cf::And(a, _), _) if has(ctx, &c) && a.as_ref() == goal => Ok(Vec::new()),
                _ => Err("and_el: no conjunction in scope with this left conjunct".to_string()),
            }
        }
        "and_er" => {
            let c = need_arg()?;
            match (&c, goal) {
                (Cf::And(_, b), _) if has(ctx, &c) && b.as_ref() == goal => Ok(Vec::new()),
                _ => Err("and_er: no conjunction in scope with this right conjunct".to_string()),
            }
        }
        "implies_e" => {
            let c = need_arg()?;
            match &c {
                Cf::Implies(a, b) if has(ctx, &c) && b.as_ref() == goal => Ok(vec![Goal {
                    ctx: ctx.clone(),
                    goal: (**a).clone(),
                }]),
                _ => Err("implies_e: no implication in scope with this consequent".to_string()),
            }
        }
        "implies_i" => {
            no_arg()?;
            match goal {
                Cf::Implies(a, b) => {
                    let mut c2 = ctx.clone();
                    c2.push((**a).clone());
                    Ok(vec![Goal { ctx: c2, goal: (**b).clone() }])
                }
                _ => Err("implies_i: the goal is not an implication".to_string()),
            }
        }
        "or_il" => {
            no_arg()?;
            match goal {
                Cf::Or(a, _) => Ok(vec![Goal { ctx: ctx.clone(), goal: (**a).clone() }]),
                _ => Err("or_il: the goal is not a disjunction".to_string()),
            }
        }
        "or_ir" => {
            no_arg()?;
            match goal {
                Cf::Or(_, b) => Ok(vec![Goal { ctx: ctx.clone(), goal: (**b).clone() }]),
                _ => Err("or_ir: the goal is not a disjunction".to_string()),
            }
        }
        "or_e" => {
            let c = need_arg()?;
            match &c {
                Cf::Or(a, b) if has(ctx, &c) => {
                    let mut c1 = ctx.clone();
                    c1.push((**a).clone());
                    let mut c2 = ctx.clone();
                    c2.push((**b).clone());
                    Ok(vec![
                        Goal { ctx: c1, goal: goal.clone() },
                        Goal { ctx: c2, goal: goal.clone() },
                    ])
                }
                _ => Err("or_e: no disjunction in scope".to_string()),
            }
        }
        "not_i" => {
            no_arg()?;
            match goal {
                Cf::Not(a) => {
                    let mut c2 = ctx.clone();
                    c2.push((**a).clone());
                    Ok(vec![Goal { ctx: c2, goal: Cf::Bot }])
                }
                _ => Err("not_i: the goal is not a negation".to_string()),
            }
        }
        "not_e" => {
            let c = need_arg()?;
            if *goal == Cf::Bot && has(ctx, &c) && has(ctx, &negate(&c)) {
                Ok(Vec::new())
            } else {
                Err("not_e: the assumptions in scope contain no complementary pair".to_string())
            }
        }
        "raa" => {
            no_arg()?;
            if *goal == Cf::Bot {
                return Err("raa: the goal is already falsum".to_string());
            }
            let mut c2 = ctx.clone();
            c2.push(negate(goal));
            Ok(vec![Goal { ctx: c2, goal: Cf::Bot }])
        }
        "dne" => {
            let c = need_arg()?;
            match &c {
                Cf::Not(inner) => match inner.as_ref() {
                    Cf::Not(a) if has(ctx, &c) && a.as_ref() == goal => Ok(Vec::new()),
                    _ => Err("dne: the assumption is not a double negation of the goal".to_string()),
                },
                _ => Err("dne: the assumption is not a negation".to_string()),
            }
        }
        "lem" => {
            let a = need_arg()?;
            let mut c1 = ctx.clone();
            c1.push(a.clone());
            let mut c2 = ctx.clone();
            c2.push(negate(&a));
            Ok(vec![
                Goal { ctx: c1, goal: goal.clone() },
                Goal { ctx: c2, goal: goal.clone() },
            ])
        }
        other => Err(format!("unknown rule {other}")),
    }
}
