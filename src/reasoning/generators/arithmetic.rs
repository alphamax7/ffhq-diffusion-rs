//! F13 — the arithmetic-expression generator.
//!
//! Four template families, all built from the operators a [`SplitProfile`] allows and
//! bounded by its value range and depth limit:
//!
//! | template | shape | needs |
//! | --- | --- | --- |
//! | `arith.sum` | `(a ± b)` or `((a ± b) ± c)` | `+`, `-` |
//! | `arith.product` | `(a * b)` or `((a * b) ± c)` | `*` and `+`/`-` |
//! | `arith.nested` | `((a ± b) * c)` | `+`/`-` and `*` |
//! | `arith.exact_div` | `((a * b) / c)` or `(((a * b) / c) + d)` | `*`, `/`, and `+` at depth 3 |
//!
//! `arith.exact_div` draws `c` from the proper divisors of `a * b` (never `1`, `a` or
//! `b`), so the division is exact by construction — and the oracle still checks it.
//!
//! The generator evaluates its tree with [`oracle::eval_tree`]; the record is accepted
//! only when [`oracle::eval_arith_str`] — a separate implementation that parses the
//! canonical text — agrees.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §3.1.

use crate::core::{Error, Result};
use crate::data::sampler::SplitMix64;

use super::super::oracle::{eval_tree, ARITH_ANSWER_FIELD};
use super::super::schema::{
    int_target, ArithExpr, DerivationTrace, GeneratorId, Op, Problem, ReasoningDraft,
    ReasoningRecord, Template, TraceStep,
};
use super::super::split::SplitProfile;
use super::{attempt_budget, check_request, record_id, GeneratedBatch, Generator};

/// The arithmetic-expression generator.
#[derive(Clone, Copy, Debug, Default)]
pub struct ArithmeticGenerator;

/// The four templates this generator produces.
const TEMPLATES: [Template; 4] = [
    Template::ArithSum,
    Template::ArithProduct,
    Template::ArithNested,
    Template::ArithExactDiv,
];

/// The generator name recorded in every record.
pub const GENERATOR_NAME: &str = "arith-expr";
/// The generator version recorded in every record.
pub const GENERATOR_VERSION: u32 = 1;

impl ArithmeticGenerator {
    /// A generator instance.
    pub fn new() -> ArithmeticGenerator {
        ArithmeticGenerator
    }
}

fn lit(value: i64) -> Result<ArithExpr> {
    ArithExpr::lit(value)
}

fn bin(op: Op, lhs: ArithExpr, rhs: ArithExpr) -> ArithExpr {
    match op {
        Op::Add => ArithExpr::Add(Box::new(lhs), Box::new(rhs)),
        Op::Sub => ArithExpr::Sub(Box::new(lhs), Box::new(rhs)),
        Op::Mul => ArithExpr::Mul(Box::new(lhs), Box::new(rhs)),
        Op::ExactDiv => ArithExpr::ExactDiv(Box::new(lhs), Box::new(rhs)),
    }
}

fn pick(range_min: i64, range_max: i64, rng: &mut SplitMix64) -> i64 {
    let span = range_max - range_min + 1;
    if span <= 1 {
        return range_min;
    }
    range_min + rng.below(span as usize) as i64
}

/// Pick one of the two allowed operators (`+` or `-`); `Add` when only one is allowed.
fn pick_add_sub(profile: &SplitProfile, rng: &mut SplitMix64) -> Result<Op> {
    let add = profile.allows_op(Op::Add);
    let sub = profile.allows_op(Op::Sub);
    match (add, sub) {
        (true, true) => Ok(if rng.below(2) == 0 { Op::Add } else { Op::Sub }),
        (true, false) => Ok(Op::Add),
        (false, true) => Ok(Op::Sub),
        (false, false) => Err(Error::State(
            "profile allows neither `+` nor `-`".into(),
        )),
    }
}

/// Build one candidate expression, or `Ok(None)` when the template's constraints cannot
/// be met for this draw (the caller retries).
fn build(
    template: Template,
    profile: &SplitProfile,
    rng: &mut SplitMix64,
) -> Result<Option<ArithExpr>> {
    let lo = profile.range.min;
    let hi = profile.range.max;
    match template {
        Template::ArithSum => {
            let a = pick(lo, hi, rng);
            let b = pick(lo, hi, rng);
            let op = pick_add_sub(profile, rng)?;
            let first = bin(op, lit(a)?, lit(b)?);
            if profile.max_depth >= 2 {
                let c = pick(lo, hi, rng);
                let outer = pick_add_sub(profile, rng)?;
                return Ok(Some(bin(outer, first, lit(c)?)));
            }
            Ok(Some(first))
        }
        Template::ArithProduct => {
            if !profile.allows_op(Op::Mul) {
                return Err(Error::State("arith.product needs `*`".into()));
            }
            let a = pick(lo, hi, rng);
            let b = pick(lo, hi, rng);
            let product = bin(Op::Mul, lit(a)?, lit(b)?);
            if profile.max_depth >= 2 {
                let c = pick(lo, hi, rng);
                let outer = pick_add_sub(profile, rng)?;
                return Ok(Some(bin(outer, product, lit(c)?)));
            }
            Ok(Some(product))
        }
        Template::ArithNested => {
            if !profile.allows_op(Op::Mul) {
                return Err(Error::State("arith.nested needs `*`".into()));
            }
            if profile.max_depth < 2 {
                return Err(Error::State(
                    "arith.nested needs max_depth >= 2".into(),
                ));
            }
            let a = pick(lo, hi, rng);
            let b = pick(lo, hi, rng);
            let c = pick(lo, hi, rng);
            let inner_op = pick_add_sub(profile, rng)?;
            let inner = bin(inner_op, lit(a)?, lit(b)?);
            Ok(Some(bin(Op::Mul, inner, lit(c)?)))
        }
        Template::ArithExactDiv => {
            if !profile.allows_op(Op::Mul) || !profile.allows_op(Op::ExactDiv) {
                return Err(Error::State(
                    "arith.exact_div needs `*` and `/`".into(),
                ));
            }
            // `a` and `b` at least 2, so `a * b` has a proper divisor distinct from both.
            if hi < 2 {
                return Ok(None);
            }
            let a = pick(lo.max(2), hi, rng);
            let b = pick(lo.max(2), hi, rng);
            let product = a * b;
            // The divisor is a literal of the expression, so it must also stay inside
            // the profile's value range.
            let mut divisors: Vec<i64> = Vec::new();
            let mut d = lo.max(2);
            while d <= hi && d < product {
                if product % d == 0 && d != a && d != b {
                    divisors.push(d);
                }
                d += 1;
            }
            if divisors.is_empty() {
                return Ok(None);
            }
            let c = divisors[rng.below(divisors.len())];
            let quotient = bin(Op::ExactDiv, bin(Op::Mul, lit(a)?, lit(b)?), lit(c)?);
            if profile.max_depth >= 3 && profile.allows_op(Op::Add) {
                let addend = pick(lo, hi, rng);
                return Ok(Some(bin(Op::Add, quotient, lit(addend)?)));
            }
            Ok(Some(quotient))
        }
        other => Err(Error::State(format!(
            "arithmetic generator cannot build template {}",
            other.name()
        ))),
    }
}

impl Generator for ArithmeticGenerator {
    fn name(&self) -> &'static str {
        GENERATOR_NAME
    }

    fn version(&self) -> u32 {
        GENERATOR_VERSION
    }

    fn templates(&self) -> &'static [Template] {
        &TEMPLATES
    }

    fn generate(
        &self,
        profile: &SplitProfile,
        template: Template,
        count: usize,
    ) -> Result<GeneratedBatch> {
        check_request(GENERATOR_NAME, &TEMPLATES, profile, template, count)?;
        let generator = GeneratorId::new(GENERATOR_NAME, GENERATOR_VERSION)?;
        let mut rng = SplitMix64::new(profile.template_seed(template));
        let mut seen: Vec<String> = Vec::new();
        let mut records: Vec<ReasoningRecord> = Vec::new();
        let mut attempts = 0usize;
        let mut rejected_duplicates = 0usize;
        let mut rejected_unsatisfiable = 0usize;
        let budget = attempt_budget(count);

        while records.len() < count && attempts < budget {
            attempts += 1;
            let expr = match build(template, profile, &mut rng)? {
                Some(e) => e,
                None => {
                    rejected_unsatisfiable += 1;
                    continue;
                }
            };
            let canonical = expr.canonical();
            if seen.iter().any(|c| *c == canonical) {
                rejected_duplicates += 1;
                continue;
            }
            let value = eval_tree(&expr)?;
            let seed = rng.next_u64();
            let trace_steps: Vec<TraceStep> = expr
                .post_order()
                .into_iter()
                .map(|sub| {
                    eval_tree(sub).map(|v| TraceStep::Eval {
                        expr: sub.clone(),
                        value: v,
                    })
                })
                .collect::<Result<Vec<TraceStep>>>()?;
            let draft = ReasoningDraft {
                id: record_id(GENERATOR_NAME, template, profile.split, records.len()),
                domain: template.domain(),
                skills: expr.skills(),
                difficulty: Problem::Arithmetic { expr: expr.clone() }.difficulty(),
                template,
                split: profile.split,
                surface: format!("Compute {}.", canonical),
                target: int_target(ARITH_ANSWER_FIELD, value)?,
                trace: Some(DerivationTrace::new(trace_steps)?),
                problem: Problem::Arithmetic { expr },
                generator: generator.clone(),
                seed,
            };
            let record = ReasoningRecord::verified(draft)?;
            seen.push(canonical);
            records.push(record);
        }

        if records.len() < count {
            return Err(Error::Shape(format!(
                "arith-expr produced only {} of {count} distinct {} problems within the \
                 {budget}-attempt budget",
                records.len(),
                template.name()
            )));
        }
        Ok(GeneratedBatch {
            split: profile.split,
            template,
            records,
            attempts,
            rejected_duplicates,
            rejected_unsatisfiable,
        })
    }
}
