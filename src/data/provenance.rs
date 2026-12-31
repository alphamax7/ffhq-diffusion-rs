//! L7' — reproducibility records: dataset identity, the split plan and the provenance
//! record of one epoch/cursor position.
//!
//! Everything here is plain data with a stable, line-oriented text form, so a run's data
//! provenance can be written next to a checkpoint and compared byte-for-byte.
//!
//! See `docs/DATA_CONTRACT.md` §5.

use std::fs::File;
use std::io::Read;

use crate::core::{Error, Result};
use crate::k2::sha256::sha256_hex;

use super::dataset::{DatasetIdentity, Split};
use super::sampler::{epoch_seed, SplitMix64};

/// The size of one hashing chunk (1 MiB). A digest never holds more than one chunk plus
/// the 32-byte per-chunk digests, so a multi-gigabyte file is hashed in bounded memory.
pub const DIGEST_CHUNK: usize = 1 << 20;

/// The content digest of an in-memory buffer.
///
/// Construction: `sha256(len_le8 || sha256(chunk_0) || sha256(chunk_1) || ...)` with
/// 1 MiB chunks. This is **not** plain SHA-256 of the bytes — it is a streaming digest so
/// that a file of any size can be hashed in bounded memory. Compare fingerprints only with
/// fingerprints produced by this same function.
pub fn content_digest(bytes: &[u8]) -> String {
    let mut acc: Vec<u8> = Vec::with_capacity(8 + 32 * (bytes.len() / DIGEST_CHUNK + 1));
    acc.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    for chunk in bytes.chunks(DIGEST_CHUNK) {
        acc.extend_from_slice(&sha256_bytes(chunk));
    }
    sha256_hex(&acc)
}

/// The content digest of a file, read once, sequentially, in 1 MiB chunks (bounded
/// memory; see [`content_digest`] for the construction).
pub fn file_digest(path: &str) -> Result<String> {
    let mut f = File::open(path).map_err(|e| Error::Io(format!("open {path}: {e}")))?;
    let mut buf = vec![0u8; DIGEST_CHUNK];
    let mut acc: Vec<u8> = Vec::new();
    let mut total: u64 = 0;
    loop {
        let n = f.read(&mut buf).map_err(|e| Error::Io(format!("read {path}: {e}")))?;
        if n == 0 {
            break;
        }
        total += n as u64;
        acc.extend_from_slice(&sha256_bytes(&buf[..n]));
    }
    let mut head = total.to_le_bytes().to_vec();
    head.extend_from_slice(&acc);
    Ok(sha256_hex(&head))
}

fn sha256_bytes(bytes: &[u8]) -> [u8; 32] {
    // `k2::sha256::sha256` is the crate's single SHA-256 implementation (a pure host
    // utility, no driver call). Hashing a chunk needs the raw digest, not its hex form.
    crate::k2::sha256::sha256(bytes)
}

/// How the stored representation was produced (tokenisation, normalisation, encoding).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreprocessConfig {
    /// A stable name, e.g. `"identity"`, `"ffhq_chw_minus1_1"`, `"token_ids"`.
    pub name: String,
    /// The version of that preprocessing.
    pub version: u32,
}

impl PreprocessConfig {
    /// A validated preprocessing descriptor: the name is non-empty and contains no `=`
    /// or newline (so the provenance text form is unambiguous).
    pub fn new(name: &str, version: u32) -> Result<PreprocessConfig> {
        let c = PreprocessConfig { name: name.to_string(), version };
        c.validate()?;
        Ok(c)
    }

    /// The no-op preprocessing.
    pub fn identity() -> PreprocessConfig {
        PreprocessConfig { name: "identity".to_string(), version: 1 }
    }

    /// Reject a name that would break the provenance text format.
    pub fn validate(&self) -> Result<()> {
        if self.name.is_empty() {
            return Err(Error::State("preprocessing name is empty".into()));
        }
        if self.name.contains('=') || self.name.contains('\n') {
            return Err(Error::State(format!(
                "preprocessing name `{}` contains `=` or a newline",
                self.name
            )));
        }
        Ok(())
    }
}

/// The provenance of one epoch/cursor position: everything needed to say *which* data a
/// step consumed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DataProvenance {
    /// The dataset identity (name, format version, item count, fingerprint).
    pub dataset: DatasetIdentity,
    /// The split being read.
    pub split: Split,
    /// The fingerprint of the split assignment, or `"none"`.
    pub split_manifest: String,
    /// The sampler name (`"sequential"` or `"shuffled"`).
    pub sampler: String,
    /// The sampler seed.
    pub sampler_seed: u64,
    /// The epoch number.
    pub epoch: usize,
    /// The position in the epoch order of the next item to read.
    pub cursor: usize,
    /// The preprocessing that produced the stored representation.
    pub preprocessing: PreprocessConfig,
    /// The version of the generator that produced the data (`"none"` when not generated).
    pub generator_version: String,
}

impl DataProvenance {
    /// The canonical text form: one `key=value` line per field, in a fixed order.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("dataset_name={}\n", self.dataset.name));
        s.push_str(&format!("dataset_format_version={}\n", self.dataset.format_version));
        s.push_str(&format!("dataset_items={}\n", self.dataset.items));
        s.push_str(&format!("dataset_fingerprint={}\n", self.dataset.fingerprint));
        s.push_str(&format!("split={}\n", self.split.name()));
        s.push_str(&format!("split_manifest={}\n", self.split_manifest));
        s.push_str(&format!("sampler={}\n", self.sampler));
        s.push_str(&format!("sampler_seed={}\n", self.sampler_seed));
        s.push_str(&format!("epoch={}\n", self.epoch));
        s.push_str(&format!("cursor={}\n", self.cursor));
        s.push_str(&format!("preprocess_name={}\n", self.preprocessing.name));
        s.push_str(&format!("preprocess_version={}\n", self.preprocessing.version));
        s.push_str(&format!("generator_version={}\n", self.generator_version));
        s
    }

    /// Parse the text form produced by [`DataProvenance::to_text`]. Every key must be
    /// present exactly once; an unknown or missing key is `Error::Format`.
    pub fn from_text(text: &str) -> Result<DataProvenance> {
        let mut name: Option<String> = None;
        let mut format_version: Option<u32> = None;
        let mut items: Option<usize> = None;
        let mut fingerprint: Option<String> = None;
        let mut split: Option<Split> = None;
        let mut manifest: Option<String> = None;
        let mut sampler: Option<String> = None;
        let mut seed: Option<u64> = None;
        let mut epoch: Option<usize> = None;
        let mut cursor: Option<usize> = None;
        let mut pre_name: Option<String> = None;
        let mut pre_version: Option<u32> = None;
        let mut generator: Option<String> = None;

        let mut seen_keys: Vec<&str> = Vec::new();
        for (lineno, line) in text.lines().enumerate() {
            if line.is_empty() {
                continue;
            }
            let (key, value) = match line.split_once('=') {
                Some(kv) => kv,
                None => {
                    return Err(Error::Format(format!(
                        "line {}: `{line}` is not a key=value pair",
                        lineno + 1
                    )))
                }
            };
            if seen_keys.contains(&key) {
                return Err(Error::Format(format!(
                    "line {}: duplicate key `{key}`",
                    lineno + 1
                )));
            }
            seen_keys.push(key);
            let num = |what: &str| -> Result<u64> {
                value.parse::<u64>().map_err(|_| {
                    Error::Format(format!("line {}: `{what}` is not a number: `{value}`", lineno + 1))
                })
            };
            let num32 = |what: &str| -> Result<u32> {
                let v = num(what)?;
                if v > u32::MAX as u64 {
                    return Err(Error::Format(format!(
                        "line {}: `{what}` value {v} does not fit in u32",
                        lineno + 1
                    )));
                }
                Ok(v as u32)
            };
            let set_str = |slot: &mut Option<String>, what: &str| -> Result<()> {
                if slot.is_some() {
                    return Err(Error::Format(format!(
                        "line {}: duplicate key `{what}`",
                        lineno + 1
                    )));
                }
                *slot = Some(value.to_string());
                Ok(())
            };
            match key {
                "dataset_name" => set_str(&mut name, key)?,
                "dataset_format_version" => format_version = Some(num32(key)?),
                "dataset_items" => items = Some(num(key)? as usize),
                "dataset_fingerprint" => set_str(&mut fingerprint, key)?,
                "split" => split = Some(Split::parse(value)?),
                "split_manifest" => set_str(&mut manifest, key)?,
                "sampler" => set_str(&mut sampler, key)?,
                "sampler_seed" => seed = Some(num(key)?),
                "epoch" => epoch = Some(num(key)? as usize),
                "cursor" => cursor = Some(num(key)? as usize),
                "preprocess_name" => set_str(&mut pre_name, key)?,
                "preprocess_version" => pre_version = Some(num32(key)?),
                "generator_version" => set_str(&mut generator, key)?,
                other => {
                    return Err(Error::Format(format!(
                        "line {}: unknown key `{other}`",
                        lineno + 1
                    )))
                }
            }
        }

        let missing = |what: &str| Error::Format(format!("missing key `{what}`"));
        let dataset = DatasetIdentity::new(
            name.as_deref().ok_or_else(|| missing("dataset_name"))?,
            format_version.ok_or_else(|| missing("dataset_format_version"))?,
            items.ok_or_else(|| missing("dataset_items"))?,
            fingerprint.as_deref().ok_or_else(|| missing("dataset_fingerprint"))?,
        )?;
        let preprocessing =
            PreprocessConfig::new(pre_name.as_deref().ok_or_else(|| missing("preprocess_name"))?, pre_version.ok_or_else(|| missing("preprocess_version"))?)?;
        Ok(DataProvenance {
            dataset,
            split: split.ok_or_else(|| missing("split"))?,
            split_manifest: manifest.ok_or_else(|| missing("split_manifest"))?,
            sampler: sampler.ok_or_else(|| missing("sampler"))?,
            sampler_seed: seed.ok_or_else(|| missing("sampler_seed"))?,
            epoch: epoch.ok_or_else(|| missing("epoch"))?,
            cursor: cursor.ok_or_else(|| missing("cursor"))?,
            preprocessing,
            generator_version: generator.ok_or_else(|| missing("generator_version"))?,
        })
    }

    /// A digest of the canonical text form: two runs with the same provenance record have
    /// the same fingerprint.
    pub fn fingerprint(&self) -> String {
        content_digest(self.to_text().as_bytes())
    }
}

/// A disjoint train/validation/test assignment over `0..items`.
///
/// The assignment is a seeded permutation: the first `train` indices of the permutation
/// are `Train`, the next `validation` are `Validation`, and the rest are `Test`. Every
/// index therefore belongs to exactly one split by construction, and the plan can be
/// rebuilt from `(items, train, validation, test, seed)` alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SplitPlan {
    items: usize,
    seed: u64,
    assignment: Vec<Split>,
}

impl SplitPlan {
    /// Build a plan with explicit counts. The counts must sum to `items`.
    pub fn new(
        items: usize,
        train: usize,
        validation: usize,
        test: usize,
        seed: u64,
    ) -> Result<SplitPlan> {
        let sum = train
            .checked_add(validation)
            .and_then(|s| s.checked_add(test))
            .ok_or_else(|| Error::Shape("split counts overflow".into()))?;
        if sum != items {
            return Err(Error::Shape(format!(
                "split counts {train}+{validation}+{test} = {sum} do not add up to {items} items"
            )));
        }
        let mut order: Vec<usize> = (0..items).collect();
        let mut rng = SplitMix64::new(epoch_seed(seed, 0));
        let mut i = items;
        while i > 1 {
            i -= 1;
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut assignment = vec![Split::Test; items];
        for &idx in order.iter().take(train) {
            assignment[idx] = Split::Train;
        }
        for &idx in order.iter().skip(train).take(validation) {
            assignment[idx] = Split::Validation;
        }
        let plan = SplitPlan { items, seed, assignment };
        plan.verify()?;
        Ok(plan)
    }

    /// The split of `index`; out of range is `Error::Shape`.
    pub fn split_of(&self, index: usize) -> Result<Split> {
        match self.assignment.get(index) {
            Some(s) => Ok(*s),
            None => Err(Error::Shape(format!(
                "index {index} is outside the split plan (0..{})",
                self.items
            ))),
        }
    }

    /// Every index of `split`, ascending.
    pub fn indices(&self, split: Split) -> Vec<usize> {
        self.assignment
            .iter()
            .enumerate()
            .filter(|(_, s)| **s == split)
            .map(|(i, _)| i)
            .collect()
    }

    /// How many indices `split` has.
    pub fn count(&self, split: Split) -> usize {
        self.assignment.iter().filter(|s| **s == split).count()
    }

    /// The number of items the plan covers.
    pub fn items(&self) -> usize {
        self.items
    }

    /// The seed the plan was built with.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Re-check the plan: one split per index, every index covered, counts consistent.
    pub fn verify(&self) -> Result<()> {
        if self.assignment.len() != self.items {
            return Err(Error::State(format!(
                "split plan covers {} of {} items",
                self.assignment.len(),
                self.items
            )));
        }
        let (mut train, mut validation, mut test) = (0usize, 0usize, 0usize);
        for s in &self.assignment {
            match s {
                Split::Train => train += 1,
                Split::Validation => validation += 1,
                Split::Test => test += 1,
            }
        }
        if train + validation + test != self.items {
            return Err(Error::State("split plan counts do not cover every item".into()));
        }
        Ok(())
    }

    /// A digest of the assignment (used as `split_manifest` in a provenance record).
    pub fn fingerprint(&self) -> String {
        let mut bytes: Vec<u8> = Vec::with_capacity(16 + self.assignment.len());
        bytes.extend_from_slice(&(self.items as u64).to_le_bytes());
        bytes.extend_from_slice(&self.seed.to_le_bytes());
        for s in &self.assignment {
            bytes.push(match s {
                Split::Train => 0u8,
                Split::Validation => 1u8,
                Split::Test => 2u8,
            });
        }
        content_digest(&bytes)
    }
}
