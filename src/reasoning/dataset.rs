//! F13 — [`ReasoningDataset`]: a reasoning corpus behind the F08 [`Dataset`] interface.
//!
//! The dataset is a random-access view over verified [`ReasoningRecord`]s. It re-checks
//! every record with the oracle in its constructor and refuses a corpus that contains an
//! unverified answer, a duplicate canonical problem, a duplicate id or a record whose
//! split label disagrees with the dataset's.
//!
//! The model input is the canonical symbolic form, byte-encoded: each byte of
//! `Problem::canonical()` widened to a `u32` token id. That is lossless, deterministic
//! and versioned as the dataset's preprocessing (`reasoning_canonical_utf8_bytes` v1).
//! It is a *placeholder-free* encoding — not a subword tokenizer — and the contract says
//! so; a real tokenizer is F14 work.
//!
//! The record itself stays reachable through [`ReasoningDataset::record`], so nothing
//! (template, skills, difficulty, trace, seed, generator) is lost at the dataset
//! boundary.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §6.

use crate::core::{Error, Result};
use crate::data::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target,
};
use crate::data::provenance::{content_digest, PreprocessConfig};

use super::oracle;
use super::schema::{ReasoningRecord, VerificationStatus};

/// The format version of a reasoning dataset.
pub const FORMAT_VERSION: u32 = 1;
/// The preprocessing name recorded in the provenance.
pub const PREPROCESS_NAME: &str = "reasoning_canonical_utf8_bytes";
/// The preprocessing version recorded in the provenance.
pub const PREPROCESS_VERSION: u32 = 1;

/// A corpus of verified reasoning records for one split.
#[derive(Clone, Debug)]
pub struct ReasoningDataset {
    name: String,
    split: Split,
    records: Vec<ReasoningRecord>,
    fingerprint: String,
    generator_version: String,
    split_manifest: String,
}

fn text_bytes(records: &[ReasoningRecord]) -> Vec<u8> {
    let mut bytes: Vec<u8> = Vec::new();
    for r in records {
        bytes.extend_from_slice(r.id.as_bytes());
        bytes.push(b'|');
        bytes.extend_from_slice(r.canonical().as_bytes());
        bytes.push(b'\n');
    }
    bytes
}

fn generator_version_of(records: &[ReasoningRecord]) -> String {
    let mut names: Vec<String> = Vec::new();
    for r in records {
        let t = r.generator.to_text();
        if !names.contains(&t) {
            names.push(t);
        }
    }
    names.sort();
    names.join(",")
}

fn split_manifest_of(records: &[ReasoningRecord], split: Split) -> String {
    let mut names: Vec<&str> = Vec::new();
    for r in records {
        let n = r.template.name();
        if !names.contains(&n) {
            names.push(n);
        }
    }
    names.sort();
    let mut text = String::new();
    for n in names {
        text.push_str(n);
        text.push('=');
        text.push_str(split.name());
        text.push('\n');
    }
    content_digest(text.as_bytes())
}

impl ReasoningDataset {
    /// Build a dataset. Rejects an empty corpus, a record for another split, an
    /// unverified record, a record the oracle now rejects, a duplicate canonical problem
    /// and a duplicate id.
    pub fn new(
        name: &str,
        split: Split,
        records: Vec<ReasoningRecord>,
    ) -> Result<ReasoningDataset> {
        if name.is_empty() {
            return Err(Error::State("reasoning dataset name is empty".into()));
        }
        if records.is_empty() {
            return Err(Error::Shape("reasoning dataset has no record".into()));
        }
        let mut canonicals: Vec<String> = Vec::new();
        let mut ids: Vec<String> = Vec::new();
        for (i, r) in records.iter().enumerate() {
            if r.split != split {
                return Err(Error::State(format!(
                    "record `{}` (row {i}) is for split {}, not {}",
                    r.id,
                    r.split.name(),
                    split.name()
                )));
            }
            if r.verification() != VerificationStatus::VerifiedByOracle {
                return Err(Error::State(format!(
                    "record `{}` (row {i}) is not oracle-verified",
                    r.id
                )));
            }
            oracle::verify_record_parts(&r.problem, &r.target).map_err(|e| {
                Error::State(format!(
                    "record `{}` (row {i}) no longer verifies: {}",
                    r.id,
                    e.message()
                ))
            })?;
            let canonical = r.canonical();
            if canonicals.contains(&canonical) {
                return Err(Error::State(format!(
                    "record `{}` (row {i}) repeats the canonical problem `{canonical}`",
                    r.id
                )));
            }
            canonicals.push(canonical);
            if ids.contains(&r.id) {
                return Err(Error::State(format!(
                    "record id `{}` occurs twice",
                    r.id
                )));
            }
            ids.push(r.id.clone());
        }
        let fingerprint = content_digest(&text_bytes(&records));
        let generator_version = generator_version_of(&records);
        let split_manifest = split_manifest_of(&records, split);
        Ok(ReasoningDataset {
            name: name.to_string(),
            split,
            records,
            fingerprint,
            generator_version,
            split_manifest,
        })
    }

    /// The record at `index`; out of range is `Error::Shape`.
    pub fn record(&self, index: usize) -> Result<&ReasoningRecord> {
        match self.records.get(index) {
            Some(r) => Ok(r),
            None => Err(index_out_of_range(index, self.records.len())),
        }
    }

    /// Every record, in index order.
    pub fn records(&self) -> &[ReasoningRecord] {
        &self.records
    }

    /// How many records use each template family, in template order.
    pub fn template_counts(&self) -> Vec<(String, usize)> {
        let mut out: Vec<(String, usize)> = Vec::new();
        for r in &self.records {
            let name = r.template.name().to_string();
            match out.iter_mut().find(|(n, _)| *n == name) {
                Some((_, count)) => *count += 1,
                None => out.push((name, 1)),
            }
        }
        out
    }
}

impl Dataset for ReasoningDataset {
    fn len(&self) -> usize {
        self.records.len()
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let r = self.record(index)?;
        let canonical = r.canonical();
        let tokens: Vec<u32> = canonical.bytes().map(|b| b as u32).collect();
        Sample::new(index, self.split, Input::Tokens(tokens), r.target.clone())
    }

    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity {
            name: self.name.clone(),
            format_version: FORMAT_VERSION,
            items: self.records.len(),
            fingerprint: self.fingerprint.clone(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn preprocessing(&self) -> PreprocessConfig {
        PreprocessConfig {
            name: PREPROCESS_NAME.to_string(),
            version: PREPROCESS_VERSION,
        }
    }

    fn generator_version(&self) -> String {
        self.generator_version.clone()
    }

    fn split_manifest(&self) -> String {
        self.split_manifest.clone()
    }
}

/// The target of a record, for a caller that wants the typed label without the sample.
pub fn record_target(record: &ReasoningRecord) -> Target {
    record.target.clone()
}
