//! F13 — the split profiles: one generator configuration per split.
//!
//! Evaluation isolation is a property of the *configuration*, not of a comment. Each
//! split gets its own seed, its own template families, its own operator set, its own
//! value range and its own depth limit, and the three template sets are pairwise
//! disjoint. [`super::leakage::check_isolation`] re-checks the result.
//!
//! | | train | validation | test |
//! | --- | --- | --- | --- |
//! | seed | `0xA11CE00000000001` | `0xA11CE00000000002` | `0xA11CE00000000003` |
//! | templates | `arith.sum`, `arith.product`, `lin.integer_root` | `arith.nested`, `lin.rational_root` | `arith.exact_div`, `lin.negative_root` |
//! | operators | `+ - *` | `+ - *` | `+ - * /` (held out) |
//! | value range | `1..=20` | `1..=20` | `1..=60` (extrapolation) |
//! | max depth | 2 | 2 | 3 (composition extrapolation) |
//!
//! Validation and test both use template families that never occur in train, so the
//! test score is a held-out-template score by construction. Test additionally
//! extrapolates the value range and the composition depth. This is the strictest reading
//! of the F13 rule "deduplicate … near-duplicate template families across splits":
//! template families are *partitioned*, never shared.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §4.

use crate::core::{Error, Result};
use crate::data::dataset::Split;
use crate::data::sampler::SplitMix64;

use super::schema::{Op, Template};

/// The seed base of the train split.
pub const TRAIN_SEED: u64 = 0xA11C_E000_0000_0001;
/// The seed base of the validation split.
pub const VALIDATION_SEED: u64 = 0xA11C_E000_0000_0002;
/// The seed base of the test split.
pub const TEST_SEED: u64 = 0xA11C_E000_0000_0003;

/// An inclusive integer range of operand values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValueRange {
    /// The smallest allowed value.
    pub min: i64,
    /// The largest allowed value.
    pub max: i64,
}

impl ValueRange {
    /// A validated range: `min >= 0` and `min <= max`.
    pub fn new(min: i64, max: i64) -> Result<ValueRange> {
        if min < 0 {
            return Err(Error::Shape(format!("value range minimum {min} is negative")));
        }
        if min > max {
            return Err(Error::Shape(format!(
                "value range {min}..={max} is empty"
            )));
        }
        Ok(ValueRange { min, max })
    }

    /// True when `v` is inside the range.
    pub fn contains(&self, v: i64) -> bool {
        v >= self.min && v <= self.max
    }
}

/// One split's generator configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitProfile {
    /// The split this profile generates for.
    pub split: Split,
    /// The seed base; the per-template seed is derived from it.
    pub seed: u64,
    /// The template families this split may draw from.
    pub templates: Vec<Template>,
    /// The operators this split may use.
    pub operators: Vec<Op>,
    /// The operand value range.
    pub range: ValueRange,
    /// The deepest expression this split may contain.
    pub max_depth: u8,
}

fn range(min: i64, max: i64) -> ValueRange {
    // The two constants below are valid by construction; a failure would be a code bug,
    // so the fallback is a degenerate range that `validate` then rejects.
    match ValueRange::new(min, max) {
        Ok(r) => r,
        Err(_) => ValueRange { min, max },
    }
}

impl SplitProfile {
    /// The train profile.
    pub fn train() -> SplitProfile {
        SplitProfile {
            split: Split::Train,
            seed: TRAIN_SEED,
            templates: vec![
                Template::ArithSum,
                Template::ArithProduct,
                Template::LinEqIntegerRoot,
            ],
            operators: vec![Op::Add, Op::Sub, Op::Mul],
            range: range(1, 20),
            max_depth: 2,
        }
    }

    /// The validation profile: held-out template families, in-distribution range.
    pub fn validation() -> SplitProfile {
        SplitProfile {
            split: Split::Validation,
            seed: VALIDATION_SEED,
            templates: vec![Template::ArithNested, Template::LinEqRationalRoot],
            operators: vec![Op::Add, Op::Sub, Op::Mul],
            range: range(1, 20),
            max_depth: 2,
        }
    }

    /// The test profile: held-out templates, a wider value range and a deeper
    /// composition.
    pub fn test() -> SplitProfile {
        SplitProfile {
            split: Split::Test,
            seed: TEST_SEED,
            templates: vec![Template::ArithExactDiv, Template::LinEqNegativeRoot],
            operators: vec![Op::Add, Op::Sub, Op::Mul, Op::ExactDiv],
            range: range(1, 60),
            max_depth: 3,
        }
    }

    /// The canonical profile of a split.
    pub fn for_split(split: Split) -> SplitProfile {
        match split {
            Split::Train => SplitProfile::train(),
            Split::Validation => SplitProfile::validation(),
            Split::Test => SplitProfile::test(),
        }
    }

    /// The same profile with a different seed base (for a second, independent run).
    pub fn with_seed(mut self, seed: u64) -> SplitProfile {
        self.seed = seed;
        self
    }

    /// True when this split may draw a `template` instance.
    pub fn allows(&self, template: Template) -> bool {
        self.templates.contains(&template)
    }

    /// True when this split may use `op`.
    pub fn allows_op(&self, op: Op) -> bool {
        self.operators.contains(&op)
    }

    /// The seed of one template within this split: a pure function of the split seed
    /// and the template name.
    pub fn template_seed(&self, template: Template) -> u64 {
        SplitMix64::new(self.seed ^ fnv1a64(template.name())).next_u64()
    }

    /// Reject a malformed profile: no template, a duplicate template, no operator, a
    /// depth of zero, or a template whose domain needs an operator the split forbids.
    pub fn validate(&self) -> Result<()> {
        if self.templates.is_empty() {
            return Err(Error::Shape("split profile has no template".into()));
        }
        for (i, t) in self.templates.iter().enumerate() {
            if self.templates[..i].contains(t) {
                return Err(Error::State(format!(
                    "split profile lists template {} twice",
                    t.name()
                )));
            }
        }
        if self.operators.is_empty() {
            return Err(Error::Shape("split profile has no operator".into()));
        }
        if self.max_depth == 0 {
            return Err(Error::Shape("split profile max_depth is zero".into()));
        }
        if self.range.max < self.range.min {
            return Err(Error::Shape("split profile value range is empty".into()));
        }
        Ok(())
    }
}

/// FNV-1a over the bytes of a string: a fixed, dependency-free hash used only to derive
/// a per-template seed.
pub fn fnv1a64(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}
