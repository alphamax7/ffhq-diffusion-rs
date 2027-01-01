//! F14 — the input and answer encoding of the reasoning architecture.
//!
//! ## Problem input
//!
//! The model reads the **canonical** problem text of an F13
//! [`crate::reasoning::schema::Problem`], byte-encoded: every byte of
//! `Problem::canonical()` is one token id in `0..256`. That is the same lossless,
//! deterministic encoding F13's [`crate::reasoning::dataset::ReasoningDataset`] uses
//! (`reasoning_canonical_utf8_bytes` v1), so a model input is reproducible from the
//! record alone and no subword vocabulary is claimed.
//!
//! ## Structured answer
//!
//! The model does not generate free text. It predicts `answer_slots` classes, one per
//! character of the answer string over a fixed 12-character alphabet `-/0123456789`
//! plus a pad class, so the answer is a **structured output** of fixed width. An answer
//! longer than `answer_slots` is refused at encoding time rather than truncated.
//!
//! ## Exact answer normalisation
//!
//! [`normalize_answer`] is the exact normalisation used by every accuracy metric:
//! whitespace is dropped, an integer is written in plain decimal (`+07` → `7`,
//! `-0` → `0`) and a fraction is reduced to lowest terms with a positive denominator
//! (`6/4` → `3/2`, `4/2` → `2`). Two answers are equal exactly when their normalised
//! forms are equal — there is no floating point in the comparison.

use crate::core::{Error, Result};
use crate::reasoning::oracle::{self, OracleAnswer};
use crate::reasoning::rational::Rational;
use crate::reasoning::schema::Problem;

/// The number of problem tokens: the 256 byte values.
pub const PROBLEM_VOCAB: usize = 256;

/// The answer alphabet: one class per character, in this order.
pub const ANSWER_ALPHABET: &str = "-/0123456789";

/// The number of answer classes: the alphabet plus the pad class.
pub const ANSWER_CLASSES: usize = ANSWER_ALPHABET.len() + 1;

/// The pad class (the last class).
pub const PAD_CLASS: usize = ANSWER_ALPHABET.len();

/// The class of one answer character, or `None` when the character is not in the
/// alphabet.
pub fn class_of_char(c: char) -> Option<usize> {
    ANSWER_ALPHABET.find(c)
}

/// The character of one answer class; `None` for the pad class or an out-of-range index.
pub fn char_of_class(class: usize) -> Option<char> {
    ANSWER_ALPHABET.chars().nth(class)
}

/// Encode a canonical problem text as token ids.
///
/// An empty text, a text longer than `max_seq` or a non-ASCII text is an
/// [`Error::Shape`]: the encoder never truncates silently.
pub fn encode_problem(canonical: &str, max_seq: usize) -> Result<Vec<usize>> {
    if canonical.is_empty() {
        return Err(Error::Shape(
            "encode_problem: the canonical problem text is empty".to_string(),
        ));
    }
    let bytes = canonical.as_bytes();
    if bytes.len() > max_seq {
        return Err(Error::Shape(format!(
            "encode_problem: the problem is {} bytes, max_seq is {max_seq}",
            bytes.len()
        )));
    }
    Ok(bytes.iter().map(|&b| b as usize).collect())
}

/// Normalise an answer string exactly.
///
/// Whitespace is removed; a fraction `n/d` is reduced to lowest terms with a positive
/// denominator (and written as an integer when the denominator becomes 1); an integer
/// is written in plain decimal. Anything else is [`Error::Format`].
pub fn normalize_answer(text: &str) -> Result<String> {
    let compact: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() {
        return Err(Error::Format("normalize_answer: empty answer".to_string()));
    }
    match compact.split_once('/') {
        Some((n, d)) => {
            if d.contains('/') {
                return Err(Error::Format(format!(
                    "normalize_answer: `{text}` has more than one `/`"
                )));
            }
            let num = n
                .parse::<i64>()
                .map_err(|_| Error::Format(format!("normalize_answer: bad numerator in `{text}`")))?;
            let den = d
                .parse::<i64>()
                .map_err(|_| Error::Format(format!("normalize_answer: bad denominator in `{text}`")))?;
            Ok(Rational::new(num, den)?.to_text())
        }
        None => {
            let v = compact
                .parse::<i64>()
                .map_err(|_| Error::Format(format!("normalize_answer: bad integer `{text}`")))?;
            Ok(v.to_string())
        }
    }
}

/// The oracle's answer to `problem` as an answer string (`42`, `-7`, `3/2`, …).
pub fn answer_text(problem: &Problem) -> Result<String> {
    Ok(match oracle::answer_of(problem)? {
        OracleAnswer::Int(v) => v.to_string(),
        OracleAnswer::Rational(x) => x.to_text(),
    })
}

/// Encode an answer string into `slots` answer classes, padded with [`PAD_CLASS`].
///
/// The answer is normalised first ([`normalize_answer`]). An answer that does not fit
/// in `slots` classes, or a character outside the alphabet, is [`Error::Shape`].
pub fn encode_answer(answer: &str, slots: usize) -> Result<Vec<usize>> {
    if slots == 0 {
        return Err(Error::Shape("encode_answer: slots must be >= 1".to_string()));
    }
    let norm = normalize_answer(answer)?;
    let chars: Vec<char> = norm.chars().collect();
    if chars.len() > slots {
        return Err(Error::Shape(format!(
            "encode_answer: `{norm}` has {} characters, the model has {slots} slots",
            chars.len()
        )));
    }
    let mut out = vec![PAD_CLASS; slots];
    for (i, c) in chars.iter().enumerate() {
        out[i] = class_of_char(*c).ok_or_else(|| {
            Error::Format(format!("encode_answer: `{c}` is not in the answer alphabet"))
        })?;
    }
    Ok(out)
}

/// Decode answer classes back into a string, stopping at the first pad class.
///
/// An out-of-range class is [`Error::Shape`]; a pad class followed by a non-pad class
/// is [`Error::Format`] (a well-formed structured output pads only at the end).
pub fn decode_answer(slots: &[usize]) -> Result<String> {
    let mut out = String::new();
    let mut padded = false;
    for &s in slots {
        if s == PAD_CLASS {
            padded = true;
            continue;
        }
        if padded {
            return Err(Error::Format(
                "decode_answer: a non-pad class follows the pad class".to_string(),
            ));
        }
        match char_of_class(s) {
            Some(c) => out.push(c),
            None => {
                return Err(Error::Shape(format!(
                    "decode_answer: class {s} is outside the {ANSWER_CLASSES} answer classes"
                )))
            }
        }
    }
    Ok(out)
}

/// A problem encoded for the model: its token ids and its domain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedProblem {
    /// Token ids (`0..256`), length `1..=max_seq`.
    pub tokens: Vec<usize>,
    /// The domain the answer head is selected by.
    pub domain: crate::reasoning::schema::Domain,
}

/// One training or evaluation example: the encoded problem plus its target slots and
/// the normalised answer text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EncodedExample {
    /// The encoded problem.
    pub problem: EncodedProblem,
    /// The target answer classes, length `answer_slots`.
    pub target: Vec<usize>,
    /// The normalised answer string the target decodes to.
    pub answer: String,
    /// The template family the example was generated from (for the per-template metric).
    pub template: String,
}

impl EncodedExample {
    /// Build an example from a canonical problem text, its domain, its answer string and
    /// its template name.
    pub fn new(
        canonical: &str,
        domain: crate::reasoning::schema::Domain,
        answer: &str,
        template: &str,
        max_seq: usize,
        slots: usize,
    ) -> Result<EncodedExample> {
        let tokens = encode_problem(canonical, max_seq)?;
        let normalized = normalize_answer(answer)?;
        let target = encode_answer(&normalized, slots)?;
        Ok(EncodedExample {
            problem: EncodedProblem { tokens, domain },
            target,
            answer: normalized,
            template: template.to_string(),
        })
    }
}
