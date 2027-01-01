//! F15 — the extended reasoning metrics.
//!
//! The task lists: *exact answer accuracy, partial/step accuracy only when a valid rubric
//! exists, calibration, consistency under paraphrase/permutation, compositional OOD,
//! difficulty extrapolation and per-domain performance. For generated tasks compare
//! against exact oracle. Include error taxonomy.*
//!
//! Every metric here is computed from an actual forward pass of a trained
//! [`ReasoningNet`](crate::reasoning_arch::model::ReasoningNet) over F13 records, and the
//! answer it is compared with is the **oracle's** answer, recomputed by
//! [`examples_from_records`] — never a model output and never a stale label.
//!
//! | metric | definition | rubric |
//! | --- | --- | --- |
//! | exact match | decoded argmax answer, exactly normalised, equals the oracle answer | exact |
//! | slot accuracy | fraction of non-pad answer slots whose argmax equals the target class | a slot-level rubric over the structured answer |
//! | calibration | expected calibration error over 10 confidence bins + Brier score, with the confidence = the minimum over slots of the largest softmax probability | measured |
//! | permutation consistency | the same problem with its commutative operands swapped (arithmetic) or its constant moved to the right-hand side (linear equation) must get the same answer | measured |
//! | paraphrase consistency | the model reads the **canonical** form only, so two surface forms of one problem are the same input by construction; the count of records whose surface differs from the canonical form is reported so the claim is checkable | measured |
//! | compositional OOD | exact match on the held-out template families (the frozen benchmark) | exact |
//! | difficulty extrapolation | exact match per F13 difficulty level 1..=5 | exact |
//! | per-domain, per-template | the same metrics grouped | exact |
//! | error taxonomy | every wrong answer classified: malformed, non-numeric, sign error, off-by-one, other wrong value | measured |
//!
//! **No step accuracy is reported.** F13 records carry an optional derivation trace but
//! F14's model predicts the answer slots only and never a step, so there is no step
//! prediction to score and therefore no valid step rubric. Inventing one would be a
//! fabricated metric. The slot accuracy is the only partial-credit number here, and it
//! is a rubric over the answer string, not over reasoning steps.

use crate::autograd::Graph;
use crate::core::{Error, Result};
use crate::nn::module::{ForwardCtx, Mode};
use crate::nn::set_mode;
use crate::reasoning::rational::Rational;
use crate::reasoning::schema::{ArithExpr, Problem, ReasoningRecord};

use crate::reasoning_arch::encoding::{
    decode_answer, normalize_answer, EncodedExample, PAD_CLASS,
};
use crate::reasoning_arch::model::{confidence, ReasoningNet};
use crate::reasoning_arch::task::argmax_classes;

/// How many confidence bins the calibration error uses.
pub const CALIBRATION_BINS: usize = 10;

/// Per-example metadata the record carries that the encoded example does not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExampleMeta {
    /// The F13 difficulty level, 1..=5.
    pub difficulty: u8,
    /// The domain name.
    pub domain: String,
    /// The template family name.
    pub template: String,
    /// True when the record's natural-language surface form differs from its canonical
    /// form (so the model, which reads the canonical form, never saw the paraphrase).
    pub surface_differs: bool,
}

/// The metadata of a list of records, in the same order.
pub fn metadata(records: &[ReasoningRecord]) -> Vec<ExampleMeta> {
    records
        .iter()
        .map(|r| ExampleMeta {
            difficulty: r.difficulty.level(),
            domain: r.domain.name().to_string(),
            template: r.template.name().to_string(),
            surface_differs: r.surface != r.canonical(),
        })
        .collect()
}

/// Swap the children of every commutative node of `expr` (`+`, `*`).
///
/// `-` and `/` are not commutative and are left alone; the literals are unchanged, so
/// the value of the expression is unchanged. Returns `None` when the expression has no
/// commutative node (the permutation would be the identity).
pub fn permute_expr(expr: &ArithExpr) -> Option<ArithExpr> {
    fn walk(e: &ArithExpr) -> (ArithExpr, bool) {
        match e {
            ArithExpr::Lit(v) => (ArithExpr::Lit(*v), false),
            ArithExpr::Add(l, r) => {
                let (l2, lc) = walk(l);
                let (r2, rc) = walk(r);
                (ArithExpr::Add(Box::new(r2), Box::new(l2)), true || lc || rc)
            }
            ArithExpr::Mul(l, r) => {
                let (l2, lc) = walk(l);
                let (r2, rc) = walk(r);
                (ArithExpr::Mul(Box::new(r2), Box::new(l2)), true || lc || rc)
            }
            ArithExpr::Sub(l, r) => {
                let (l2, lc) = walk(l);
                let (r2, rc) = walk(r);
                (ArithExpr::Sub(Box::new(l2), Box::new(r2)), lc || rc)
            }
            ArithExpr::ExactDiv(l, r) => {
                let (l2, lc) = walk(l);
                let (r2, rc) = walk(r);
                (ArithExpr::ExactDiv(Box::new(l2), Box::new(r2)), lc || rc)
            }
        }
    }
    let (out, changed) = walk(expr);
    if changed {
        Some(out)
    } else {
        None
    }
}

/// A permuted form of `problem` with the same solution, or `None` when there is none.
///
/// * arithmetic — every commutative node (`+`, `*`) has its operands swapped;
/// * linear equation `a·x + b = c` — the constant is moved to the right: `a·x = c − b`.
///
/// The caller must still check the answer: [`permuted_example`] does.
pub fn permute_problem(problem: &Problem) -> Option<Problem> {
    match problem {
        Problem::Arithmetic { expr } => permute_expr(expr).map(|e| Problem::Arithmetic { expr: e }),
        Problem::LinearEquation { a, b, c } => Some(Problem::LinearEquation {
            a: *a,
            b: 0,
            c: c - b,
        }),
    }
}

/// The permuted example of one record, or `None` when the record has no permutation.
///
/// The permuted problem's answer is recomputed with the oracle and must equal the
/// original answer; a disagreement is [`Error::State`] (it would mean the permutation
/// changed the value, which would make the consistency metric meaningless).
pub fn permuted_example(
    record: &ReasoningRecord,
    cfg: &crate::reasoning_arch::config::ArchConfig,
) -> Result<Option<EncodedExample>> {
    let permuted = match permute_problem(&record.problem) {
        Some(p) => p,
        None => return Ok(None),
    };
    if permuted.canonical() == record.problem.canonical() {
        return Ok(None);
    }
    let answer = crate::reasoning_arch::encoding::answer_text(&permuted)?;
    let original = crate::reasoning_arch::encoding::answer_text(&record.problem)?;
    if normalize_answer(&answer)? != normalize_answer(&original)? {
        return Err(Error::State(format!(
            "permuted_example: the permutation of `{}` changed the answer ({original} -> {answer})",
            record.id
        )));
    }
    let ex = EncodedExample::new(
        &permuted.canonical(),
        permuted.domain(),
        &answer,
        record.template.name(),
        cfg.max_seq,
        cfg.answer_slots,
    )?;
    Ok(Some(ex))
}

/// The permuted examples of a list of records, in the same order.
pub fn permuted_examples(
    records: &[ReasoningRecord],
    cfg: &crate::reasoning_arch::config::ArchConfig,
) -> Result<Vec<Option<EncodedExample>>> {
    let mut out = Vec::with_capacity(records.len());
    for r in records {
        out.push(permuted_example(r, cfg)?);
    }
    Ok(out)
}

/// Calibration of one run.
#[derive(Clone, Debug, PartialEq)]
pub struct Calibration {
    /// How many examples the numbers are over.
    pub n: usize,
    /// Expected calibration error: the bin-weighted mean |accuracy − confidence|.
    pub ece: f64,
    /// The mean squared error between confidence and correctness (Brier score).
    pub brier: f64,
    /// The mean confidence.
    pub mean_confidence: f64,
    /// The mean correctness.
    pub accuracy: f64,
}

/// Consistency of the model under a permutation of the same problem.
#[derive(Clone, Debug, PartialEq)]
pub struct Consistency {
    /// How many examples have a permutation.
    pub n: usize,
    /// How many of them the model answers correctly in **both** forms.
    pub both_correct: usize,
    /// How many of them the model answers correctly in the original form.
    pub original_correct: usize,
    /// How many of them the model answers correctly in the permuted form.
    pub permuted_correct: usize,
    /// How many of them the model gives the same decoded answer in both forms.
    pub same_answer: usize,
}

impl Consistency {
    /// The fraction of paired examples answered correctly in both forms.
    pub fn both_correct_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.both_correct as f64 / self.n as f64
        }
    }

    /// The fraction of paired examples that get the same decoded answer in both forms.
    pub fn agreement_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.same_answer as f64 / self.n as f64
        }
    }
}

/// One row of a grouped metric.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupRow {
    /// The group's name.
    pub name: String,
    /// How many examples are in the group.
    pub n: usize,
    /// Exact-match accuracy in the group.
    pub exact_match: f64,
    /// Slot accuracy in the group.
    pub slot_accuracy: f64,
    /// Mean confidence in the group.
    pub mean_confidence: f64,
}

/// The error taxonomy of the wrong answers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorTaxonomy {
    /// Answers exactly equal to the oracle answer.
    pub correct: usize,
    /// The decoded slots are not a well-formed answer string.
    pub malformed: usize,
    /// A well-formed answer that is not a number the oracle can read.
    pub non_numeric: usize,
    /// A well-formed number that is the negation of the answer.
    pub sign_error: usize,
    /// A well-formed number that differs from the answer by exactly 1.
    pub off_by_one: usize,
    /// A well-formed number that differs by more than 1.
    pub other_wrong_value: usize,
}

impl ErrorTaxonomy {
    /// The taxonomy as `(name, count)` rows, in a fixed order.
    pub fn rows(&self) -> Vec<(&'static str, usize)> {
        vec![
            ("correct", self.correct),
            ("malformed", self.malformed),
            ("non_numeric", self.non_numeric),
            ("sign_error", self.sign_error),
            ("off_by_one", self.off_by_one),
            ("other_wrong_value", self.other_wrong_value),
        ]
    }

    /// The total number of examples classified.
    pub fn total(&self) -> usize {
        self.rows().iter().map(|(_, n)| *n).sum()
    }
}

/// The full evaluation of one example set.
#[derive(Clone, Debug, PartialEq)]
pub struct ExtendedReport {
    /// How many examples were evaluated.
    pub n: usize,
    /// Exact-match accuracy over all examples.
    pub exact_match: f64,
    /// Fraction of well-formed decoded answers.
    pub well_formed: f64,
    /// Slot accuracy over the non-pad slots.
    pub slot_accuracy: f64,
    /// Per-domain rows.
    pub by_domain: Vec<GroupRow>,
    /// Per-template rows.
    pub by_template: Vec<GroupRow>,
    /// Per-difficulty rows (levels present, in ascending order).
    pub by_difficulty: Vec<GroupRow>,
    /// Calibration.
    pub calibration: Calibration,
    /// Permutation consistency.
    pub consistency: Consistency,
    /// Error taxonomy.
    pub errors: ErrorTaxonomy,
    /// How many examples came from a record whose surface form differs from its
    /// canonical form (the paraphrase count).
    pub surface_differs: usize,
}

fn parse_answer(text: &str) -> Option<Rational> {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    match compact.split_once('/') {
        Some((n, d)) => {
            let num = n.parse::<i64>().ok()?;
            let den = d.parse::<i64>().ok()?;
            Rational::new(num, den).ok()
        }
        None => Some(Rational::from_int(compact.parse::<i64>().ok()?)),
    }
}

fn classify(decoded: &Result<String>, target: &str) -> &'static str {
    match decoded {
        Err(_) => "malformed",
        Ok(text) => match normalize_answer(text) {
            Err(_) => "malformed",
            Ok(norm) => {
                if norm == target {
                    return "correct";
                }
                match (parse_answer(&norm), parse_answer(target)) {
                    (Some(a), Some(t)) => {
                        // compare a against −t and against t ± 1 in exact rationals
                        let neg = Rational::new(-t.num(), t.den());
                        if let Ok(neg) = neg {
                            if a == neg {
                                return "sign_error";
                            }
                        }
                        let plus = t.add(Rational::from_int(1));
                        let minus = t.sub(Rational::from_int(1));
                        if matches!(plus, Ok(p) if p == a) || matches!(minus, Ok(m) if m == a) {
                            return "off_by_one";
                        }
                        "other_wrong_value"
                    }
                    _ => "non_numeric",
                }
            }
        },
    }
}

struct Accum {
    n: usize,
    exact: usize,
    well_formed: usize,
    slots_right: usize,
    slots_total: usize,
    confidence_sum: f64,
}

impl Accum {
    fn new() -> Accum {
        Accum { n: 0, exact: 0, well_formed: 0, slots_right: 0, slots_total: 0, confidence_sum: 0.0 }
    }

    fn add(&mut self, exact: bool, well_formed: bool, right: usize, total: usize, conf: f64) {
        self.n += 1;
        if exact {
            self.exact += 1;
        }
        if well_formed {
            self.well_formed += 1;
        }
        self.slots_right += right;
        self.slots_total += total;
        self.confidence_sum += conf;
    }

    fn row(&self, name: &str) -> GroupRow {
        let n = self.n.max(1) as f64;
        GroupRow {
            name: name.to_string(),
            n: self.n,
            exact_match: self.exact as f64 / n,
            slot_accuracy: if self.slots_total == 0 {
                0.0
            } else {
                self.slots_right as f64 / self.slots_total as f64
            },
            mean_confidence: self.confidence_sum / n,
        }
    }
}

fn push_group(groups: &mut Vec<(String, Accum)>, name: &str) {
    if !groups.iter().any(|(n, _)| n == name) {
        groups.push((name.to_string(), Accum::new()));
    }
}

fn group_index(groups: &mut Vec<(String, Accum)>, name: &str) -> usize {
    push_group(groups, name);
    groups.iter().position(|(n, _)| n == name).unwrap_or(0)
}

/// Forward one example and return its argmax classes and its confidence.
fn forward_one(model: &ReasoningNet, ex: &EncodedExample) -> Result<(Vec<usize>, f32)> {
    let mut graph = Graph::new();
    let out = {
        let mut ctx = ForwardCtx::new(&mut graph);
        model.forward_problem(&mut ctx, &ex.problem)?
    };
    let classes = argmax_classes(&out.logits)?;
    let conf = confidence(&out.logits)?;
    Ok((classes, conf))
}

/// Evaluate `model` on `examples` with the metadata and the permuted examples.
///
/// `meta` and `permuted` must be as long as `examples` (both may be empty, in which case
/// the grouped and consistency metrics are simply not filled). Returns [`Error::Shape`]
/// on a length mismatch and [`Error::Shape`] on an empty example list.
pub fn evaluate_extended(
    model: &ReasoningNet,
    examples: &[EncodedExample],
    meta: &[ExampleMeta],
    permuted: &[Option<EncodedExample>],
) -> Result<ExtendedReport> {
    if examples.is_empty() {
        return Err(Error::Shape("evaluate_extended: no example".to_string()));
    }
    if !meta.is_empty() && meta.len() != examples.len() {
        return Err(Error::Shape(format!(
            "evaluate_extended: {} metadata rows for {} examples",
            meta.len(),
            examples.len()
        )));
    }
    if !permuted.is_empty() && permuted.len() != examples.len() {
        return Err(Error::Shape(format!(
            "evaluate_extended: {} permutation slots for {} examples",
            permuted.len(),
            examples.len()
        )));
    }
    set_mode(model, Mode::Eval)?;

    let mut all = Accum::new();
    let mut domains: Vec<(String, Accum)> = Vec::new();
    let mut templates: Vec<(String, Accum)> = Vec::new();
    let mut difficulties: Vec<(String, Accum)> = Vec::new();
    let mut bins: Vec<(usize, usize, f64)> = vec![(0, 0, 0.0); CALIBRATION_BINS];
    let mut brier = 0.0f64;
    let mut errors = ErrorTaxonomy {
        correct: 0,
        malformed: 0,
        non_numeric: 0,
        sign_error: 0,
        off_by_one: 0,
        other_wrong_value: 0,
    };
    let mut consistency = Consistency {
        n: 0,
        both_correct: 0,
        original_correct: 0,
        permuted_correct: 0,
        same_answer: 0,
    };
    let mut surface_differs = 0usize;

    for (i, ex) in examples.iter().enumerate() {
        let (classes, conf) = forward_one(model, ex)?;
        let mut right = 0usize;
        let mut total = 0usize;
        for (s, &c) in classes.iter().enumerate() {
            if let Some(t) = ex.target.get(s) {
                if *t != PAD_CLASS {
                    total += 1;
                    if *t == c {
                        right += 1;
                    }
                }
            }
        }
        let decoded = decode_answer(&classes);
        let well_formed = decoded.is_ok();
        let exact = match &decoded {
            Ok(text) => matches!(normalize_answer(text), Ok(n) if n == ex.answer),
            Err(_) => false,
        };
        let verdict = classify(&decoded, &ex.answer);
        match verdict {
            "correct" => errors.correct += 1,
            "malformed" => errors.malformed += 1,
            "non_numeric" => errors.non_numeric += 1,
            "sign_error" => errors.sign_error += 1,
            "off_by_one" => errors.off_by_one += 1,
            _ => errors.other_wrong_value += 1,
        }
        let cf = conf as f64;
        let correct_f = if exact { 1.0 } else { 0.0 };
        brier += (cf - correct_f) * (cf - correct_f);
        let bin = ((cf * CALIBRATION_BINS as f64).floor() as usize).min(CALIBRATION_BINS - 1);
        if let Some(b) = bins.get_mut(bin) {
            b.0 += 1;
            if exact {
                b.1 += 1;
            }
            b.2 += cf;
        }

        all.add(exact, well_formed, right, total, cf);
        if let Some(m) = meta.get(i) {
            let di = group_index(&mut domains, &m.domain);
            if let Some((_, a)) = domains.get_mut(di) {
                a.add(exact, well_formed, right, total, cf);
            }
            let ti = group_index(&mut templates, &m.template);
            if let Some((_, a)) = templates.get_mut(ti) {
                a.add(exact, well_formed, right, total, cf);
            }
            let level = m.difficulty.to_string();
            let li = group_index(&mut difficulties, &level);
            if let Some((_, a)) = difficulties.get_mut(li) {
                a.add(exact, well_formed, right, total, cf);
            }
            if m.surface_differs {
                surface_differs += 1;
            }
        }

        if let Some(Some(perm)) = permuted.get(i) {
            let (pclasses, _) = forward_one(model, perm)?;
            let pdecoded = decode_answer(&pclasses);
            let pexact = match &pdecoded {
                Ok(text) => matches!(normalize_answer(text), Ok(n) if n == perm.answer),
                Err(_) => false,
            };
            consistency.n += 1;
            if exact {
                consistency.original_correct += 1;
            }
            if pexact {
                consistency.permuted_correct += 1;
            }
            if exact && pexact {
                consistency.both_correct += 1;
            }
            let same = match (&decoded, &pdecoded) {
                (Ok(a), Ok(b)) => normalize_answer(a).ok() == normalize_answer(b).ok(),
                _ => false,
            };
            if same {
                consistency.same_answer += 1;
            }
        }
    }

    let n = all.n.max(1) as f64;
    let mut ece = 0.0f64;
    for (count, correct, conf_sum) in &bins {
        if *count == 0 {
            continue;
        }
        let acc = *correct as f64 / *count as f64;
        let bin_conf = *conf_sum / *count as f64;
        ece += (*count as f64 / n) * (acc - bin_conf).abs();
    }

    let calibration = Calibration {
        n: all.n,
        ece,
        brier: brier / n,
        mean_confidence: all.confidence_sum / n,
        accuracy: all.exact as f64 / n,
    };

    let overall = all.row("all");
    let mut by_difficulty: Vec<GroupRow> = difficulties.iter().map(|(n, a)| a.row(n)).collect();
    by_difficulty.sort_by(|a, b| a.name.cmp(&b.name));

    Ok(ExtendedReport {
        n: overall.n,
        exact_match: overall.exact_match,
        well_formed: all.well_formed as f64 / n,
        slot_accuracy: overall.slot_accuracy,
        by_domain: domains.iter().map(|(n, a)| a.row(n)).collect(),
        by_template: templates.iter().map(|(n, a)| a.row(n)).collect(),
        by_difficulty,
        calibration,
        consistency,
        errors,
        surface_differs,
    })
}
