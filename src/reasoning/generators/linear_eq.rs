//! F13 — the one-variable linear-equation generator.
//!
//! Three template families over `a*x + b = c` with `a != 0`:
//!
//! | template | root | construction |
//! | --- | --- | --- |
//! | `lin.integer_root` | positive integer | `x`, `a >= 2`, signed `b`, `c = a*x + b` |
//! | `lin.rational_root` | reduced fraction `p/q`, `q in {2,3}` | `a = q*k`, `c = (a/q)*p + b` |
//! | `lin.negative_root` | negative integer | `x <= -1`, `a >= 2`, signed `b`, `c = a*x + b` |
//!
//! The generator builds the equation *from* a chosen root; the oracle solves the
//! equation *from* `(a, b, c)` and substitutes the answer back. The two computations
//! share no code, and the record is rejected unless they agree.
//!
//! The trace is the two-step derivation `a*x + b = c  ->  a*x = c - b  ->  x = (c - b)/a`,
//! which [`oracle::verify_trace_parts`] checks step by step.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §3.2.

use crate::core::{Error, Result};
use crate::data::sampler::SplitMix64;

use super::super::oracle::{solve_linear, X_DEN_FIELD, X_NUM_FIELD};
use super::super::rational::Rational;
use super::super::schema::{
    rational_target, DerivationTrace, GeneratorId, Problem, ReasoningDraft, ReasoningRecord,
    Skill, Template, TraceStep,
};
use super::super::split::SplitProfile;
use super::{attempt_budget, check_request, record_id, GeneratedBatch, Generator};

/// The linear-equation generator.
#[derive(Clone, Copy, Debug, Default)]
pub struct LinearEquationGenerator;

/// The three templates this generator produces.
const TEMPLATES: [Template; 3] = [
    Template::LinEqIntegerRoot,
    Template::LinEqRationalRoot,
    Template::LinEqNegativeRoot,
];

/// The generator name recorded in every record.
pub const GENERATOR_NAME: &str = "lin-eq";
/// The generator version recorded in every record.
pub const GENERATOR_VERSION: u32 = 1;

impl LinearEquationGenerator {
    /// A generator instance.
    pub fn new() -> LinearEquationGenerator {
        LinearEquationGenerator
    }
}

fn pick(range_min: i64, range_max: i64, rng: &mut SplitMix64) -> i64 {
    let span = range_max - range_min + 1;
    if span <= 1 {
        return range_min;
    }
    range_min + rng.below(span as usize) as i64
}

/// A signed value in `-max..=max`.
fn pick_signed(max: i64, rng: &mut SplitMix64) -> i64 {
    let span = 2 * max + 1;
    rng.below(span as usize) as i64 - max
}

fn gcd(a: i64, b: i64) -> i64 {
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

/// One drawn equation and its root, or `None` when the draw did not satisfy the
/// template's constraints.
struct Draw {
    a: i64,
    b: i64,
    c: i64,
    x: Rational,
}

fn draw(template: Template, profile: &SplitProfile, rng: &mut SplitMix64) -> Result<Option<Draw>> {
    let lo = profile.range.min.max(1);
    let hi = profile.range.max;
    if hi < 2 {
        return Err(Error::Shape(
            "linear-equation generation needs a value range of at least 2".into(),
        ));
    }
    match template {
        Template::LinEqIntegerRoot => {
            let x = pick(lo, hi, rng);
            let a = pick(2, hi, rng);
            let b = pick_signed(hi, rng);
            let c = a
                .checked_mul(x)
                .and_then(|p| p.checked_add(b))
                .ok_or_else(|| Error::State("linear-equation construction overflowed".into()))?;
            Ok(Some(Draw { a, b, c, x: Rational::from_int(x) }))
        }
        Template::LinEqNegativeRoot => {
            let x = -pick(lo, hi, rng);
            let a = pick(2, hi, rng);
            let b = pick_signed(hi, rng);
            let c = a
                .checked_mul(x)
                .and_then(|p| p.checked_add(b))
                .ok_or_else(|| Error::State("linear-equation construction overflowed".into()))?;
            Ok(Some(Draw { a, b, c, x: Rational::from_int(x) }))
        }
        Template::LinEqRationalRoot => {
            let q = if rng.below(2) == 0 { 2 } else { 3 };
            let p = pick(lo, hi, rng);
            if gcd(p, q) != 1 || p % q == 0 {
                return Ok(None);
            }
            let k = pick(1, (hi / q).max(1), rng);
            let a = q * k;
            if a < 2 {
                return Ok(None);
            }
            let b = pick_signed(hi, rng);
            let c = (a / q)
                .checked_mul(p)
                .and_then(|v| v.checked_add(b))
                .ok_or_else(|| Error::State("linear-equation construction overflowed".into()))?;
            Ok(Some(Draw { a, b, c, x: Rational::new(p, q)? }))
        }
        other => Err(Error::State(format!(
            "linear-equation generator cannot build template {}",
            other.name()
        ))),
    }
}

fn skills_for(template: Template) -> Vec<Skill> {
    match template {
        Template::LinEqIntegerRoot => vec![Skill::LinearEquation, Skill::IntegerSolution],
        Template::LinEqRationalRoot => vec![Skill::LinearEquation, Skill::RationalSolution],
        Template::LinEqNegativeRoot => vec![
            Skill::LinearEquation,
            Skill::NegativeSolution,
            Skill::IntegerSolution,
        ],
        _ => vec![Skill::LinearEquation],
    }
}

impl Generator for LinearEquationGenerator {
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
            let d = match draw(template, profile, &mut rng)? {
                Some(d) => d,
                None => {
                    rejected_unsatisfiable += 1;
                    continue;
                }
            };
            let problem = Problem::LinearEquation { a: d.a, b: d.b, c: d.c };
            let canonical = problem.canonical();
            if seen.iter().any(|c| *c == canonical) {
                rejected_duplicates += 1;
                continue;
            }
            let seed = rng.next_u64();
            let rhs = d
                .c
                .checked_sub(d.b)
                .ok_or_else(|| Error::State("linear-equation subtraction overflowed".into()))?;
            let solution = solve_linear(d.a, d.b, d.c)?;
            let trace = DerivationTrace::new(vec![
                TraceStep::SubtractBothSides { a: d.a, b: d.b, c: d.c, rhs },
                TraceStep::DivideBothSides { a: d.a, d: rhs, x: solution },
            ])?;
            let draft = ReasoningDraft {
                id: record_id(GENERATOR_NAME, template, profile.split, records.len()),
                domain: template.domain(),
                skills: skills_for(template),
                difficulty: problem.difficulty(),
                template,
                split: profile.split,
                surface: format!("Solve for x: {}*x{:+}={}", d.a, d.b, d.c),
                target: rational_target(X_NUM_FIELD, X_DEN_FIELD, d.x)?,
                trace: Some(trace),
                problem,
                generator: generator.clone(),
                seed,
            };
            let record = ReasoningRecord::verified(draft)?;
            seen.push(canonical);
            records.push(record);
        }

        if records.len() < count {
            return Err(Error::Shape(format!(
                "lin-eq produced only {} of {count} distinct {} problems within the \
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
