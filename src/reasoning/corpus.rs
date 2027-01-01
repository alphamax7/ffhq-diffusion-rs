//! F13 — the corpus builder: the three splits, generated from separate profiles.
//!
//! [`generate`] runs every generator over the three [`SplitProfile`]s, collects the
//! records per split and then runs [`super::leakage::check_isolation`] on the result.
//! The report is returned even when it is not clean — a caller that wants to reject a
//! leaked corpus checks [`super::leakage::LeakageReport::is_clean`]. It is a check, not
//! a silent repair.
//!
//! The split profiles partition the template families, so a clean report is expected by
//! construction; the check exists to prove it for an actual corpus rather than to assert
//! it.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §4.

use crate::core::Result;
use crate::data::dataset::Split;

use super::dataset::ReasoningDataset;
use super::generators::arithmetic::ArithmeticGenerator;
use super::generators::linear_eq::LinearEquationGenerator;
use super::generators::{GeneratedBatch, Generator};
use super::leakage::{self, LeakageReport};
use super::schema::ReasoningRecord;
use super::split::SplitProfile;

/// The generators F13 provides, in a fixed order.
pub fn generators() -> Vec<Box<dyn Generator>> {
    vec![
        Box::new(ArithmeticGenerator::new()),
        Box::new(LinearEquationGenerator::new()),
    ]
}

/// One generated corpus: the three record lists, the batches they came from and the
/// isolation report.
#[derive(Clone, Debug)]
pub struct Corpus {
    /// The train records.
    pub train: Vec<ReasoningRecord>,
    /// The validation records.
    pub validation: Vec<ReasoningRecord>,
    /// The test records.
    pub test: Vec<ReasoningRecord>,
    /// Every batch produced, in generation order.
    pub batches: Vec<GeneratedBatch>,
    /// The isolation report for the three splits.
    pub isolation: LeakageReport,
}

impl Corpus {
    /// The records of one split.
    pub fn records(&self, split: Split) -> &[ReasoningRecord] {
        match split {
            Split::Train => &self.train,
            Split::Validation => &self.validation,
            Split::Test => &self.test,
        }
    }

    /// The framework dataset of one split.
    pub fn dataset(&self, split: Split) -> Result<ReasoningDataset> {
        let name = format!("reasoning-{}", split.name());
        ReasoningDataset::new(&name, split, self.records(split).to_vec())
    }
}

/// Generate `count_per_template` records for every template each split profile allows.
///
/// A split's count is therefore `count_per_template * (number of templates the split's
/// generators cover)`: train has 3 templates (2 arithmetic + 1 linear), validation and
/// test have 2 each.
pub fn generate(count_per_template: usize) -> Result<Corpus> {
    let mut batches: Vec<GeneratedBatch> = Vec::new();
    let mut train: Vec<ReasoningRecord> = Vec::new();
    let mut validation: Vec<ReasoningRecord> = Vec::new();
    let mut test: Vec<ReasoningRecord> = Vec::new();

    for split in [Split::Train, Split::Validation, Split::Test] {
        let profile = SplitProfile::for_split(split);
        for generator in generators() {
            for batch in generator.generate_profile(&profile, count_per_template)? {
                match split {
                    Split::Train => train.extend(batch.records.iter().cloned()),
                    Split::Validation => validation.extend(batch.records.iter().cloned()),
                    Split::Test => test.extend(batch.records.iter().cloned()),
                }
                batches.push(batch);
            }
        }
    }

    let isolation = leakage::check_isolation(&train, &validation, &test)?;
    Ok(Corpus { train, validation, test, batches, isolation })
}
