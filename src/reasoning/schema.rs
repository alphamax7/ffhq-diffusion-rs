//! F13 — the typed reasoning-data schema.
//!
//! A [`ReasoningRecord`] is one verified problem/answer pair. Every field the F13 task
//! asks for is present and typed:
//!
//! | field | meaning |
//! | --- | --- |
//! | `id` | stable, unique identifier (generator + template + split + ordinal) |
//! | `domain` | one of the nine [`Domain`]s of the task |
//! | `skills` | the [`Skill`] tags the problem exercises |
//! | `difficulty` | a [`Difficulty`] in `1..=5` |
//! | `template` | the [`Template`] family the instance was drawn from |
//! | `split` | the split the record was generated for |
//! | `problem` | the **canonical symbolic** representation ([`Problem`]) |
//! | `surface` | the natural-language surface form, kept separate from the symbolic form |
//! | `target` | the typed answer, a `data::dataset::Target` (never flattened) |
//! | `trace` | an optional [`DerivationTrace`], present only when every step verifies |
//! | `generator` | the [`GeneratorId`] (name + version) that produced the record |
//! | `seed` | the per-record RNG value |
//! | `verification` | [`VerificationStatus`]; only the oracle sets `VerifiedByOracle` |
//!
//! **The answer is never trusted because a generator wrote it.** `verification` is a
//! private field and the only way to obtain a record is
//! [`ReasoningRecord::verified`], which recomputes the answer with the independent
//! oracle in [`super::oracle`] and fails on any disagreement. A record that is merely
//! `Unverified` cannot be built through this API at all.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §2.

use crate::core::{Error, Result};
use crate::data::dataset::{Input, Sample, Split, Target, TargetValue};

use super::oracle;
use super::rational::Rational;

/// The nine reasoning domains named by the F13 task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Domain {
    /// Arithmetic and number sense.
    Arithmetic,
    /// Algebra and equation solving.
    Algebra,
    /// Sequences.
    Sequences,
    /// Elementary number theory.
    NumberTheory,
    /// Geometry where exact symbolic verification is possible.
    Geometry,
    /// Propositional / first-order logic fragments.
    Logic,
    /// Constraint satisfaction.
    ConstraintSatisfaction,
    /// Graph algorithms and reachability.
    GraphAlgorithms,
    /// Compositional multi-step problems.
    Compositional,
}

impl Domain {
    /// The stable lowercase name used in reports and identifiers.
    pub fn name(self) -> &'static str {
        match self {
            Domain::Arithmetic => "arithmetic",
            Domain::Algebra => "algebra",
            Domain::Sequences => "sequences",
            Domain::NumberTheory => "number_theory",
            Domain::Geometry => "geometry",
            Domain::Logic => "logic",
            Domain::ConstraintSatisfaction => "constraint_satisfaction",
            Domain::GraphAlgorithms => "graph_algorithms",
            Domain::Compositional => "compositional",
        }
    }

    /// Every domain, in a fixed order.
    pub fn all() -> [Domain; 9] {
        [
            Domain::Arithmetic,
            Domain::Algebra,
            Domain::Sequences,
            Domain::NumberTheory,
            Domain::Geometry,
            Domain::Logic,
            Domain::ConstraintSatisfaction,
            Domain::GraphAlgorithms,
            Domain::Compositional,
        ]
    }

    /// The inverse of [`Domain::name`]; an unknown name is `Error::Format`.
    pub fn parse(name: &str) -> Result<Domain> {
        for d in Domain::all() {
            if d.name() == name {
                return Ok(d);
            }
        }
        Err(Error::Format(format!("unknown domain `{name}`")))
    }
}

/// A skill tag: what a problem exercises, independent of its domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Skill {
    /// Addition of two integers.
    Addition,
    /// Subtraction of two integers.
    Subtraction,
    /// Multiplication of two integers.
    Multiplication,
    /// An exact (zero-remainder) division.
    ExactDivision,
    /// A nested expression, where the parenthesisation matters.
    Nesting,
    /// Solving a one-variable linear equation.
    LinearEquation,
    /// The solution is an integer.
    IntegerSolution,
    /// The solution is a non-integer rational.
    RationalSolution,
    /// The solution is negative.
    NegativeSolution,
}

impl Skill {
    /// The stable lowercase name.
    pub fn name(self) -> &'static str {
        match self {
            Skill::Addition => "addition",
            Skill::Subtraction => "subtraction",
            Skill::Multiplication => "multiplication",
            Skill::ExactDivision => "exact_division",
            Skill::Nesting => "nesting",
            Skill::LinearEquation => "linear_equation",
            Skill::IntegerSolution => "integer_solution",
            Skill::RationalSolution => "rational_solution",
            Skill::NegativeSolution => "negative_solution",
        }
    }
}

/// The smallest and largest difficulty level.
pub const MIN_DIFFICULTY: u8 = 1;
/// The largest difficulty level.
pub const MAX_DIFFICULTY: u8 = 5;

/// A difficulty level in `1..=5`. Out-of-range is rejected at construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Difficulty(u8);

impl Difficulty {
    /// A difficulty in `1..=5`; anything else is `Error::Shape`.
    pub fn new(level: u8) -> Result<Difficulty> {
        if !(MIN_DIFFICULTY..=MAX_DIFFICULTY).contains(&level) {
            return Err(Error::Shape(format!(
                "difficulty {level} is outside {MIN_DIFFICULTY}..={MAX_DIFFICULTY}"
            )));
        }
        Ok(Difficulty(level))
    }

    /// The numeric level.
    pub fn level(self) -> u8 {
        self.0
    }
}

/// An arithmetic operator of a canonical expression.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`
    Mul,
    /// Exact division `/` (zero remainder required by the oracle).
    ExactDiv,
}

impl Op {
    /// The single-character symbol used in the canonical form.
    pub fn symbol(self) -> char {
        match self {
            Op::Add => '+',
            Op::Sub => '-',
            Op::Mul => '*',
            Op::ExactDiv => '/',
        }
    }

    /// The stable name used in reports and near-duplicate keys.
    pub fn name(self) -> &'static str {
        match self {
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::ExactDiv => "exact_div",
        }
    }
}

/// A canonical arithmetic expression. Literals are non-negative; a negative value is
/// written with a subtraction from zero, so the fully parenthesised text form has
/// exactly one reading.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ArithExpr {
    /// A non-negative integer literal.
    Lit(i64),
    /// `(lhs + rhs)`
    Add(Box<ArithExpr>, Box<ArithExpr>),
    /// `(lhs - rhs)`
    Sub(Box<ArithExpr>, Box<ArithExpr>),
    /// `(lhs * rhs)`
    Mul(Box<ArithExpr>, Box<ArithExpr>),
    /// `(lhs / rhs)` — exact division, checked by the oracle.
    ExactDiv(Box<ArithExpr>, Box<ArithExpr>),
}

impl ArithExpr {
    /// A literal node; a negative literal is `Error::Shape` (use `Sub(Lit(0), ..)`).
    pub fn lit(value: i64) -> Result<ArithExpr> {
        if value < 0 {
            return Err(Error::Shape(format!(
                "arithmetic literal {value} is negative; write a subtraction instead"
            )));
        }
        Ok(ArithExpr::Lit(value))
    }

    /// The fully parenthesised canonical text form. `parse_canonical` in
    /// [`super::oracle`] is its inverse and is the oracle's only input.
    pub fn canonical(&self) -> String {
        match self {
            ArithExpr::Lit(v) => format!("{v}"),
            ArithExpr::Add(l, r) => format!("({}+{})", l.canonical(), r.canonical()),
            ArithExpr::Sub(l, r) => format!("({}-{})", l.canonical(), r.canonical()),
            ArithExpr::Mul(l, r) => format!("({}*{})", l.canonical(), r.canonical()),
            ArithExpr::ExactDiv(l, r) => format!("({}/{})", l.canonical(), r.canonical()),
        }
    }

    /// The number of binary operators on the longest root-to-leaf path (a literal is 0).
    pub fn depth(&self) -> u8 {
        match self {
            ArithExpr::Lit(_) => 0,
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::ExactDiv(l, r) => 1 + l.depth().max(r.depth()),
        }
    }

    /// Every literal value, in left-to-right order.
    pub fn literals(&self) -> Vec<i64> {
        let mut out = Vec::new();
        self.collect_literals(&mut out);
        out
    }

    fn collect_literals(&self, out: &mut Vec<i64>) {
        match self {
            ArithExpr::Lit(v) => out.push(*v),
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::ExactDiv(l, r) => {
                l.collect_literals(out);
                r.collect_literals(out);
            }
        }
    }

    /// Every operator, in left-to-right order.
    pub fn ops(&self) -> Vec<Op> {
        let mut out = Vec::new();
        self.collect_ops(&mut out);
        out
    }

    fn collect_ops(&self, out: &mut Vec<Op>) {
        match self {
            ArithExpr::Lit(_) => {}
            ArithExpr::Add(l, r) => {
                l.collect_ops(out);
                r.collect_ops(out);
                out.push(Op::Add);
            }
            ArithExpr::Sub(l, r) => {
                l.collect_ops(out);
                r.collect_ops(out);
                out.push(Op::Sub);
            }
            ArithExpr::Mul(l, r) => {
                l.collect_ops(out);
                r.collect_ops(out);
                out.push(Op::Mul);
            }
            ArithExpr::ExactDiv(l, r) => {
                l.collect_ops(out);
                r.collect_ops(out);
                out.push(Op::ExactDiv);
            }
        }
    }

    /// The largest literal in the expression (0 for a literal 0).
    pub fn max_literal(&self) -> i64 {
        self.literals().into_iter().max().unwrap_or(0)
    }

    /// The skill tags the expression exercises: one per operator plus `Nesting` when the
    /// expression is deeper than one level.
    pub fn skills(&self) -> Vec<Skill> {
        let mut out: Vec<Skill> = Vec::new();
        for op in self.ops() {
            let s = match op {
                Op::Add => Skill::Addition,
                Op::Sub => Skill::Subtraction,
                Op::Mul => Skill::Multiplication,
                Op::ExactDiv => Skill::ExactDivision,
            };
            if !out.contains(&s) {
                out.push(s);
            }
        }
        if self.depth() >= 2 && !out.contains(&Skill::Nesting) {
            out.push(Skill::Nesting);
        }
        out
    }

    /// Every sub-expression in post-order (children before their parent). The arithmetic
    /// derivation trace is exactly this list.
    pub fn post_order(&self) -> Vec<&ArithExpr> {
        let mut out = Vec::new();
        self.collect_post_order(&mut out);
        out
    }

    fn collect_post_order<'a>(&'a self, out: &mut Vec<&'a ArithExpr>) {
        match self {
            ArithExpr::Lit(_) => out.push(self),
            ArithExpr::Add(l, r)
            | ArithExpr::Sub(l, r)
            | ArithExpr::Mul(l, r)
            | ArithExpr::ExactDiv(l, r) => {
                l.collect_post_order(out);
                r.collect_post_order(out);
                out.push(self);
            }
        }
    }
}

/// The canonical symbolic form of a problem. The natural-language surface form is a
/// separate field on [`ReasoningRecord`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Problem {
    /// An arithmetic expression to evaluate.
    Arithmetic {
        /// The canonical expression.
        expr: ArithExpr,
    },
    /// A one-variable linear equation `a*x + b = c` with `a != 0`.
    LinearEquation {
        /// The coefficient of `x` (non-zero).
        a: i64,
        /// The constant added to `a*x`.
        b: i64,
        /// The right-hand side.
        c: i64,
    },
}

impl Problem {
    /// The canonical text form used for deduplication: `arith:<expr>` or
    /// `lin:<a>*x<+/->b=<c>`.
    pub fn canonical(&self) -> String {
        match self {
            Problem::Arithmetic { expr } => format!("arith:{}", expr.canonical()),
            Problem::LinearEquation { a, b, c } => format!("lin:{}*x{:+}={}", a, b, c),
        }
    }

    /// The domain of the problem.
    pub fn domain(&self) -> Domain {
        match self {
            Problem::Arithmetic { .. } => Domain::Arithmetic,
            Problem::LinearEquation { .. } => Domain::Algebra,
        }
    }

    /// Reject a malformed problem: a linear equation with `a == 0` has no unique
    /// solution, so it is never a valid problem.
    pub fn validate(&self) -> Result<()> {
        match self {
            Problem::Arithmetic { .. } => Ok(()),
            Problem::LinearEquation { a, .. } => {
                if *a == 0 {
                    return Err(Error::State(
                        "linear equation with a == 0 has no unique solution".into(),
                    ));
                }
                Ok(())
            }
        }
    }

    /// The difficulty label of a problem: a deterministic function of the symbolic form
    /// (never of the generator's mood).
    ///
    /// - arithmetic: `1 + depth`, plus 1 when the largest literal is at least 10;
    /// - linear equation: `2`, plus 1 when `|a| >= 10`, plus 1 when `|b| >= 10` or
    ///   `|c| >= 10`.
    ///
    /// The result is clamped to `1..=5`.
    pub fn difficulty(&self) -> Difficulty {
        let level: u16 = match self {
            Problem::Arithmetic { expr } => {
                let mut d = 1 + expr.depth() as u16;
                if expr.max_literal() >= 10 {
                    d += 1;
                }
                d
            }
            Problem::LinearEquation { a, b, c } => {
                let mut d: u16 = 2;
                if a.abs() >= 10 {
                    d += 1;
                }
                if b.abs() >= 10 || c.abs() >= 10 {
                    d += 1;
                }
                d
            }
        };
        let level = level.clamp(MIN_DIFFICULTY as u16, MAX_DIFFICULTY as u16) as u8;
        Difficulty(level)
    }
}

/// A template family: the shape of an instance, independent of its values.
///
/// Template families are partitioned across splits (see [`super::split`]), so a
/// near-duplicate template family cannot appear on both sides of a split boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Template {
    /// `((a+b)-c)` / `(a+b)` — addition and subtraction only.
    ArithSum,
    /// `(a*b)` / `((a*b)+c)` / `((a*b)-c)`.
    ArithProduct,
    /// `((a+b)*c)` / `(a*(b+c))` — nesting.
    ArithNested,
    /// `((a*b)/c)` with an exact division (and `+ d` when the depth allows it).
    ArithExactDiv,
    /// `a*x + b = c` with an integer solution.
    LinEqIntegerRoot,
    /// `a*x + b = c` with a non-integer rational solution.
    LinEqRationalRoot,
    /// `a*x + b = c` with a negative solution.
    LinEqNegativeRoot,
}

impl Template {
    /// The stable name used in record identifiers and near-duplicate keys.
    pub fn name(self) -> &'static str {
        match self {
            Template::ArithSum => "arith.sum",
            Template::ArithProduct => "arith.product",
            Template::ArithNested => "arith.nested",
            Template::ArithExactDiv => "arith.exact_div",
            Template::LinEqIntegerRoot => "lin.integer_root",
            Template::LinEqRationalRoot => "lin.rational_root",
            Template::LinEqNegativeRoot => "lin.negative_root",
        }
    }

    /// The domain of the template.
    pub fn domain(self) -> Domain {
        match self {
            Template::ArithSum
            | Template::ArithProduct
            | Template::ArithNested
            | Template::ArithExactDiv => Domain::Arithmetic,
            Template::LinEqIntegerRoot
            | Template::LinEqRationalRoot
            | Template::LinEqNegativeRoot => Domain::Algebra,
        }
    }

    /// Every template, in a fixed order.
    pub fn all() -> [Template; 7] {
        [
            Template::ArithSum,
            Template::ArithProduct,
            Template::ArithNested,
            Template::ArithExactDiv,
            Template::LinEqIntegerRoot,
            Template::LinEqRationalRoot,
            Template::LinEqNegativeRoot,
        ]
    }

    /// The inverse of [`Template::name`]; an unknown name is `Error::Format`.
    pub fn parse(name: &str) -> Result<Template> {
        for t in Template::all() {
            if t.name() == name {
                return Ok(t);
            }
        }
        Err(Error::Format(format!("unknown template `{name}`")))
    }
}

/// One step of a derivation trace. Every variant is independently checkable by
/// [`super::oracle::verify_trace_parts`]; a trace is kept only when every step verifies.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TraceStep {
    /// `expr` evaluates to `value`.
    Eval {
        /// The sub-expression.
        expr: ArithExpr,
        /// The value it must have.
        value: i64,
    },
    /// `a*x + b = c` becomes `a*x = rhs` (so `rhs` must equal `c - b`).
    SubtractBothSides {
        /// The coefficient of `x`.
        a: i64,
        /// The constant on the left.
        b: i64,
        /// The right-hand side.
        c: i64,
        /// The new right-hand side.
        rhs: i64,
    },
    /// `a*x = d` gives `x = d / a` (exact rational division).
    DivideBothSides {
        /// The coefficient of `x`.
        a: i64,
        /// The right-hand side after the subtraction.
        d: i64,
        /// The solution.
        x: Rational,
    },
}

/// An ordered derivation of the answer. Stored as supervision only when every step
/// verifies against the oracle.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DerivationTrace {
    steps: Vec<TraceStep>,
}

impl DerivationTrace {
    /// A non-empty trace; an empty trace is `Error::Shape`.
    pub fn new(steps: Vec<TraceStep>) -> Result<DerivationTrace> {
        if steps.is_empty() {
            return Err(Error::Shape("derivation trace with no step".into()));
        }
        Ok(DerivationTrace { steps })
    }

    /// The steps, in order.
    pub fn steps(&self) -> &[TraceStep] {
        &self.steps
    }
}

/// Whether a record's answer was recomputed by the independent oracle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerificationStatus {
    /// The oracle recomputed the answer from the problem and agreed.
    VerifiedByOracle,
    /// Not verified. No public constructor produces a record in this state.
    Unverified,
}

/// The identity of the generator that produced a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GeneratorId {
    /// The generator name, e.g. `"arith-expr"`.
    pub name: String,
    /// The generator version. A change of output for the same seed bumps this.
    pub version: u32,
}

impl GeneratorId {
    /// A validated generator identity: a non-empty name without `,`, `=` or a newline.
    pub fn new(name: &str, version: u32) -> Result<GeneratorId> {
        if name.is_empty() {
            return Err(Error::State("generator name is empty".into()));
        }
        if name.contains(',') || name.contains('=') || name.contains('\n') {
            return Err(Error::State(format!(
                "generator name `{name}` contains `,`, `=` or a newline"
            )));
        }
        Ok(GeneratorId { name: name.to_string(), version })
    }

    /// The stable text form `name/version`.
    pub fn to_text(&self) -> String {
        format!("{}/{}", self.name, self.version)
    }
}

/// Everything needed to build a record except its verification status.
#[derive(Clone, Debug)]
pub struct ReasoningDraft {
    /// Stable, unique identifier.
    pub id: String,
    /// The domain of the problem.
    pub domain: Domain,
    /// The skill tags.
    pub skills: Vec<Skill>,
    /// The difficulty level.
    pub difficulty: Difficulty,
    /// The template family.
    pub template: Template,
    /// The split the record is generated for.
    pub split: Split,
    /// The canonical symbolic problem.
    pub problem: Problem,
    /// The natural-language surface form.
    pub surface: String,
    /// The claimed answer.
    pub target: Target,
    /// An optional derivation trace.
    pub trace: Option<DerivationTrace>,
    /// The generator that produced the record.
    pub generator: GeneratorId,
    /// The per-record RNG value.
    pub seed: u64,
}

/// One verified reasoning record.
#[derive(Clone, Debug)]
pub struct ReasoningRecord {
    /// Stable, unique identifier.
    pub id: String,
    /// The domain of the problem.
    pub domain: Domain,
    /// The skill tags.
    pub skills: Vec<Skill>,
    /// The difficulty level.
    pub difficulty: Difficulty,
    /// The template family.
    pub template: Template,
    /// The split the record was generated for.
    pub split: Split,
    /// The canonical symbolic problem.
    pub problem: Problem,
    /// The natural-language surface form, kept separate from `problem`.
    pub surface: String,
    /// The verified answer.
    pub target: Target,
    /// The verified derivation, when one was produced.
    pub trace: Option<DerivationTrace>,
    /// The generator that produced the record.
    pub generator: GeneratorId,
    /// The per-record RNG value.
    pub seed: u64,
    verification: VerificationStatus,
}

impl ReasoningRecord {
    /// Build a record **only if the independent oracle agrees with the claimed answer**.
    ///
    /// The draft is validated, the answer is recomputed from the canonical problem by
    /// [`oracle::verify_record_parts`], the trace (when present) is checked by
    /// [`oracle::verify_trace_parts`], and only then is the record returned with
    /// `VerificationStatus::VerifiedByOracle`. A disagreement is `Error::State`: the
    /// record is not produced at all, so a wrong answer cannot enter a dataset.
    pub fn verified(draft: ReasoningDraft) -> Result<ReasoningRecord> {
        if draft.id.is_empty() {
            return Err(Error::State("reasoning record with an empty id".into()));
        }
        if draft.skills.is_empty() {
            return Err(Error::State(format!(
                "reasoning record `{}` has no skill tag",
                draft.id
            )));
        }
        if draft.surface.is_empty() {
            return Err(Error::State(format!(
                "reasoning record `{}` has an empty surface form",
                draft.id
            )));
        }
        if draft.domain != draft.problem.domain() {
            return Err(Error::State(format!(
                "reasoning record `{}`: domain {} does not match the problem domain {}",
                draft.id,
                draft.domain.name(),
                draft.problem.domain().name()
            )));
        }
        if draft.template.domain() != draft.domain {
            return Err(Error::State(format!(
                "reasoning record `{}`: template {} is in domain {}, not {}",
                draft.id,
                draft.template.name(),
                draft.template.domain().name(),
                draft.domain.name()
            )));
        }
        draft.problem.validate()?;
        oracle::verify_record_parts(&draft.problem, &draft.target).map_err(|e| {
            Error::State(format!(
                "reasoning record `{}`: oracle rejected the claimed answer: {}",
                draft.id,
                e.message()
            ))
        })?;
        if let Some(trace) = &draft.trace {
            oracle::verify_trace_parts(&draft.problem, &draft.target, trace).map_err(|e| {
                Error::State(format!(
                    "reasoning record `{}`: oracle rejected the derivation trace: {}",
                    draft.id,
                    e.message()
                ))
            })?;
        }
        Ok(ReasoningRecord {
            id: draft.id,
            domain: draft.domain,
            skills: draft.skills,
            difficulty: draft.difficulty,
            template: draft.template,
            split: draft.split,
            problem: draft.problem,
            surface: draft.surface,
            target: draft.target,
            trace: draft.trace,
            generator: draft.generator,
            seed: draft.seed,
            verification: VerificationStatus::VerifiedByOracle,
        })
    }

    /// The verification status (always `VerifiedByOracle` for a constructed record).
    pub fn verification(&self) -> VerificationStatus {
        self.verification
    }

    /// The canonical form used for deduplication.
    pub fn canonical(&self) -> String {
        self.problem.canonical()
    }

    /// The near-duplicate key: the template family plus the value multiset, so
    /// `(3+4)` and `(4+3)` share a key while `(3+5)` does not.
    pub fn near_duplicate_key(&self) -> String {
        match &self.problem {
            Problem::Arithmetic { expr } => {
                let mut lits = expr.literals();
                lits.sort();
                let mut ops: Vec<&str> = expr.ops().iter().map(|o| o.name()).collect();
                ops.sort();
                format!("{}|lits={:?}|ops={:?}", self.template.name(), lits, ops)
            }
            Problem::LinearEquation { a, b, c } => {
                let mut v = [a.abs(), b.abs(), c.abs()];
                v.sort();
                format!("{}|abc={:?}", self.template.name(), v)
            }
        }
    }

    /// The integer value of a structured target field.
    pub fn target_int(&self, field: &str) -> Result<i64> {
        target_int(&self.target, field)
    }

    /// The framework sample for this record at dataset index `index`: the canonical
    /// symbolic form byte-encoded as token ids, and the verified typed target.
    ///
    /// The encoding is `canonical.as_bytes()` with each byte widened to a `u32`; it is
    /// lossless and deterministic, and it is versioned as the dataset's preprocessing
    /// (`reasoning_canonical_utf8_bytes` v1).
    pub fn to_sample(&self, index: usize) -> Result<Sample> {
        let text = self.canonical();
        let tokens: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        Sample::new(index, self.split, Input::Tokens(tokens), self.target.clone())
    }
}

/// Read an integer field out of a structured target.
pub fn target_int(target: &Target, field: &str) -> Result<i64> {
    match target {
        Target::Structured(fields) => {
            for (name, value) in fields {
                if name == field {
                    return match value {
                        TargetValue::Int(v) => Ok(*v),
                        other => Err(Error::Dtype(format!(
                            "structured field `{field}` is not an integer: {other:?}"
                        ))),
                    };
                }
            }
            Err(Error::State(format!(
                "structured target has no field `{field}`"
            )))
        }
        other => Err(Error::Dtype(format!(
            "expected a structured target, found {}",
            other.kind().name()
        ))),
    }
}

/// The structured target of an arithmetic answer.
pub fn int_target(field: &str, value: i64) -> Result<Target> {
    let t = Target::Structured(vec![(field.to_string(), TargetValue::Int(value))]);
    t.validate()?;
    Ok(t)
}

/// The structured target of a rational answer: two integer fields `num` and `den`.
pub fn rational_target(num_field: &str, den_field: &str, x: Rational) -> Result<Target> {
    let t = Target::Structured(vec![
        (num_field.to_string(), TargetValue::Int(x.num())),
        (den_field.to_string(), TargetValue::Int(x.den())),
    ]);
    t.validate()?;
    Ok(t)
}

/// Read a rational answer out of a structured target.
pub fn target_rational(target: &Target, num_field: &str, den_field: &str) -> Result<Rational> {
    let num = target_int(target, num_field)?;
    let den = target_int(target, den_field)?;
    Rational::new(num, den)
}
