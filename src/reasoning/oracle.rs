//! F13 — the exact oracles.
//!
//! An oracle is a *program* that recomputes the answer from the canonical problem, with
//! no learned component and no floating point. It is the only thing that can set a
//! record's [`VerificationStatus`]; a generator's own arithmetic is never ground truth.
//!
//! Two independent code paths meet here:
//!
//! - the generator builds an [`ArithExpr`] tree and evaluates it bottom-up
//!   (`generators::arithmetic`);
//! - the oracle **parses the canonical text** and evaluates it directly on the byte
//!   stream ([`eval_arith_str`]), with checked integer arithmetic.
//!
//! They share no evaluation code, so a bug in one shows up as a disagreement and the
//! record is rejected. This is two implementations, not a proof.
//!
//! ## What the oracles cover, and what they do not
//!
//! Covered exactly: integer arithmetic over `+ - *` and exact `/`, and one-variable
//! linear equations over the rationals (solved and then substituted back).
//!
//! Not covered, and therefore **not** claimed: approximate or real arithmetic, irrational
//! results, division with a remainder, inequalities, systems of equations, sequences,
//! number theory, geometry, logic, constraint satisfaction and graph problems. The
//! [`crate::reasoning::schema::Domain`] enum names those domains so the schema is
//! complete, but no generator and no oracle exists for them yet — see
//! `docs/REASONING_DATA_CONTRACT.md` §6.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §5.

use crate::core::{Error, Result};
use crate::data::dataset::Target;

use super::rational::Rational;
use super::schema::{
    target_int, target_rational, ArithExpr, DerivationTrace, Problem, TraceStep,
};

/// The oracle's name, recorded alongside a verification.
pub const ORACLE_NAME: &str = "exact-integer-rational-v1";

/// The structured-target field that carries an arithmetic answer.
pub const ARITH_ANSWER_FIELD: &str = "value";
/// The structured-target field that carries a rational answer's numerator.
pub const X_NUM_FIELD: &str = "x_num";
/// The structured-target field that carries a rational answer's denominator.
pub const X_DEN_FIELD: &str = "x_den";

/// The answer the oracle computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OracleAnswer {
    /// An integer answer.
    Int(i64),
    /// An exact rational answer.
    Rational(Rational),
}

// ---------------------------------------------------------------------------------------
// Integer arithmetic: parse the canonical text, evaluate with checked arithmetic.
// ---------------------------------------------------------------------------------------

fn apply_op(op: u8, lhs: i64, rhs: i64) -> Result<i64> {
    match op {
        b'+' => lhs
            .checked_add(rhs)
            .ok_or_else(|| Error::State(format!("integer overflow: {lhs} + {rhs}"))),
        b'-' => lhs
            .checked_sub(rhs)
            .ok_or_else(|| Error::State(format!("integer overflow: {lhs} - {rhs}"))),
        b'*' => lhs
            .checked_mul(rhs)
            .ok_or_else(|| Error::State(format!("integer overflow: {lhs} * {rhs}"))),
        b'/' => {
            if rhs == 0 {
                return Err(Error::State(format!("division by zero: {lhs} / 0")));
            }
            if lhs % rhs != 0 {
                return Err(Error::State(format!(
                    "division is not exact: {lhs} / {rhs}"
                )));
            }
            lhs.checked_div(rhs)
                .ok_or_else(|| Error::State(format!("integer overflow: {lhs} / {rhs}")))
        }
        other => Err(Error::Format(format!(
            "unknown arithmetic operator `{}`",
            other as char
        ))),
    }
}

/// Evaluate one fully parenthesised canonical expression starting at `*pos`.
fn eval_at(bytes: &[u8], pos: &mut usize) -> Result<i64> {
    if *pos >= bytes.len() {
        return Err(Error::Format("unexpected end of expression".into()));
    }
    if bytes[*pos] == b'(' {
        *pos += 1;
        let lhs = eval_at(bytes, pos)?;
        if *pos >= bytes.len() {
            return Err(Error::Format("expression ended before its operator".into()));
        }
        let op = bytes[*pos];
        *pos += 1;
        let rhs = eval_at(bytes, pos)?;
        if *pos >= bytes.len() || bytes[*pos] != b')' {
            return Err(Error::Format("missing `)` in expression".into()));
        }
        *pos += 1;
        apply_op(op, lhs, rhs)
    } else {
        let start = *pos;
        while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
            *pos += 1;
        }
        if start == *pos {
            return Err(Error::Format(format!(
                "expected a digit or `(` at byte {start}"
            )));
        }
        let text = std::str::from_utf8(&bytes[start..*pos])
            .map_err(|_| Error::Format("non-UTF-8 expression".into()))?;
        text.parse::<i64>()
            .map_err(|_| Error::Format(format!("literal `{text}` does not fit in i64")))
    }
}

/// Parse and evaluate a fully parenthesised canonical arithmetic expression.
///
/// This is the oracle for `Problem::Arithmetic`: it reads the canonical text and never
/// sees the generator's tree.
pub fn eval_arith_str(text: &str) -> Result<i64> {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return Err(Error::Format("empty arithmetic expression".into()));
    }
    let mut pos = 0usize;
    let value = eval_at(bytes, &mut pos)?;
    if pos != bytes.len() {
        return Err(Error::Format(format!(
            "trailing input at byte {pos} of `{text}`"
        )));
    }
    Ok(value)
}

/// Evaluate an expression tree by walking it. The generator uses this; the oracle uses
/// [`eval_arith_str`]. They are separate implementations on purpose.
pub fn eval_tree(expr: &ArithExpr) -> Result<i64> {
    match expr {
        ArithExpr::Lit(v) => Ok(*v),
        ArithExpr::Add(l, r) => apply_op(b'+', eval_tree(l)?, eval_tree(r)?),
        ArithExpr::Sub(l, r) => apply_op(b'-', eval_tree(l)?, eval_tree(r)?),
        ArithExpr::Mul(l, r) => apply_op(b'*', eval_tree(l)?, eval_tree(r)?),
        ArithExpr::ExactDiv(l, r) => apply_op(b'/', eval_tree(l)?, eval_tree(r)?),
    }
}

// ---------------------------------------------------------------------------------------
// Linear equations over the rationals.
// ---------------------------------------------------------------------------------------

/// Solve `a*x + b = c` exactly. `a == 0` is `Error::State` (no unique solution).
pub fn solve_linear(a: i64, b: i64, c: i64) -> Result<Rational> {
    if a == 0 {
        return Err(Error::State(
            "linear equation with a == 0 has no unique solution".into(),
        ));
    }
    let rhs = c
        .checked_sub(b)
        .ok_or_else(|| Error::State(format!("integer overflow: {c} - {b}")))?;
    Rational::new(rhs, a)
}

/// Check a candidate solution by substituting it back: `a*x + b == c` exactly.
pub fn check_linear_solution(a: i64, b: i64, c: i64, x: Rational) -> Result<()> {
    let lhs = Rational::from_int(a).mul(x)?.add(Rational::from_int(b))?;
    if lhs != Rational::from_int(c) {
        return Err(Error::State(format!(
            "substitution failed: {a}*({}) + {b} = {} != {c}",
            x.to_text(),
            lhs.to_text()
        )));
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Whole-record verification.
// ---------------------------------------------------------------------------------------

/// Recompute the answer of a problem.
pub fn answer_of(problem: &Problem) -> Result<OracleAnswer> {
    match problem {
        Problem::Arithmetic { expr } => Ok(OracleAnswer::Int(eval_arith_str(&expr.canonical())?)),
        Problem::LinearEquation { a, b, c } => {
            let x = solve_linear(*a, *b, *c)?;
            check_linear_solution(*a, *b, *c, x)?;
            Ok(OracleAnswer::Rational(x))
        }
    }
}

/// Verify a claimed answer against the oracle. Returns the recomputed answer.
///
/// A mismatch is `Error::State`: the caller must not keep the record.
pub fn verify_record_parts(problem: &Problem, target: &Target) -> Result<OracleAnswer> {
    match problem {
        Problem::Arithmetic { expr } => {
            let value = eval_arith_str(&expr.canonical())?;
            let claimed = target_int(target, ARITH_ANSWER_FIELD)?;
            if claimed != value {
                return Err(Error::State(format!(
                    "claimed answer {claimed} but the oracle computes {value}"
                )));
            }
            Ok(OracleAnswer::Int(value))
        }
        Problem::LinearEquation { a, b, c } => {
            let x = solve_linear(*a, *b, *c)?;
            check_linear_solution(*a, *b, *c, x)?;
            let claimed = target_rational(target, X_NUM_FIELD, X_DEN_FIELD)?;
            if claimed != x {
                return Err(Error::State(format!(
                    "claimed solution {} but the oracle computes {}",
                    claimed.to_text(),
                    x.to_text()
                )));
            }
            Ok(OracleAnswer::Rational(x))
        }
    }
}

/// Verify a derivation trace step by step and check that its last step states the
/// verified answer.
///
/// For an arithmetic problem every step must be `Eval` and the steps must end on the
/// whole expression. For a linear equation the trace must be exactly
/// `SubtractBothSides` followed by `DivideBothSides`.
pub fn verify_trace_parts(problem: &Problem, target: &Target, trace: &DerivationTrace) -> Result<()> {
    let steps = trace.steps();
    if steps.is_empty() {
        return Err(Error::Shape("empty derivation trace".into()));
    }
    match problem {
        Problem::Arithmetic { expr } => {
            let mut last: Option<i64> = None;
            let mut last_expr: Option<String> = None;
            for (i, step) in steps.iter().enumerate() {
                match step {
                    TraceStep::Eval { expr: e, value } => {
                        let computed = eval_arith_str(&e.canonical())?;
                        if computed != *value {
                            return Err(Error::State(format!(
                                "trace step {i}: `{}` is {computed}, not {value}",
                                e.canonical()
                            )));
                        }
                        last = Some(computed);
                        last_expr = Some(e.canonical());
                    }
                    other => {
                        return Err(Error::State(format!(
                            "trace step {i} is not an arithmetic evaluation: {other:?}"
                        )))
                    }
                }
            }
            let claimed = target_int(target, ARITH_ANSWER_FIELD)?;
            if last != Some(claimed) {
                return Err(Error::State(format!(
                    "the trace ends at {last:?}, the answer is {claimed}"
                )));
            }
            if last_expr.as_deref() != Some(expr.canonical().as_str()) {
                return Err(Error::State(
                    "the trace does not end on the problem's own expression".into(),
                ));
            }
            Ok(())
        }
        Problem::LinearEquation { a, b, c } => {
            if steps.len() != 2 {
                return Err(Error::Shape(format!(
                    "a linear-equation trace has two steps, found {}",
                    steps.len()
                )));
            }
            let rhs = match &steps[0] {
                TraceStep::SubtractBothSides { a: sa, b: sb, c: sc, rhs } => {
                    if (sa, sb, sc) != (a, b, c) {
                        return Err(Error::State(
                            "trace step 0 does not state the problem's own equation".into(),
                        ));
                    }
                    let expected = c
                        .checked_sub(*b)
                        .ok_or_else(|| Error::State(format!("integer overflow: {c} - {b}")))?;
                    if *rhs != expected {
                        return Err(Error::State(format!(
                            "trace step 0: subtracting {b} from {c} gives {expected}, not {rhs}"
                        )));
                    }
                    *rhs
                }
                other => {
                    return Err(Error::State(format!(
                        "trace step 0 must subtract both sides, found {other:?}"
                    )))
                }
            };
            let x = match &steps[1] {
                TraceStep::DivideBothSides { a: da, d, x } => {
                    if da != a {
                        return Err(Error::State(
                            "trace step 1 does not divide by the problem's own coefficient"
                                .into(),
                        ));
                    }
                    if *d != rhs {
                        return Err(Error::State(format!(
                            "trace step 1 divides {d}, but the previous step produced {rhs}"
                        )));
                    }
                    let expected = Rational::new(rhs, *a)?;
                    if *x != expected {
                        return Err(Error::State(format!(
                            "trace step 1: {} / {} is {}, not {}",
                            rhs,
                            a,
                            expected.to_text(),
                            x.to_text()
                        )));
                    }
                    *x
                }
                other => {
                    return Err(Error::State(format!(
                        "trace step 1 must divide both sides, found {other:?}"
                    )))
                }
            };
            let claimed = target_rational(target, X_NUM_FIELD, X_DEN_FIELD)?;
            if x != claimed {
                return Err(Error::State(format!(
                    "the trace ends at {}, the answer is {}",
                    x.to_text(),
                    claimed.to_text()
                )));
            }
            Ok(())
        }
    }
}
