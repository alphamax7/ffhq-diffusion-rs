//! L7' — supervised structured examples: dense float feature rows with typed targets.
//!
//! A row is `(features: [dim] f32, target: Target)`. All rows of one dataset share `dim`
//! and every target is validated at construction, so a batch built from this dataset
//! stacks to `[rows, dim]` without padding or coercion.
//!
//! Classification, regression and structured labels all live here: the target variant is
//! kept, so a class label still knows its `num_classes` and a structured label still
//! knows its field names.
//!
//! See `docs/DATA_CONTRACT.md` §8.

use crate::core::{Error, Result};

use super::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target,
};
use super::provenance::{content_digest, PreprocessConfig};

/// One supervised example.
#[derive(Clone, Debug, PartialEq)]
pub struct StructuredRow {
    /// The dense float feature row.
    pub features: Vec<f32>,
    /// The typed target.
    pub target: Target,
}

impl StructuredRow {
    /// A row from its features and target.
    pub fn new(features: Vec<f32>, target: Target) -> StructuredRow {
        StructuredRow { features, target }
    }
}

/// A dataset of [`StructuredRow`]s held in memory.
#[derive(Debug)]
pub struct StructuredDataset {
    name: String,
    split: Split,
    rows: Vec<StructuredRow>,
    dim: usize,
    fingerprint: String,
}

impl StructuredDataset {
    /// Build a dataset. Rejects an empty row list, a zero-length feature row, a ragged
    /// feature matrix, a non-finite feature, and any invalid target.
    pub fn new(name: &str, split: Split, rows: Vec<StructuredRow>) -> Result<StructuredDataset> {
        if rows.is_empty() {
            return Err(Error::Shape("structured dataset has no rows".into()));
        }
        let dim = rows[0].features.len();
        if dim == 0 {
            return Err(Error::Shape("structured dataset row 0 has no feature".into()));
        }
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&(rows.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(dim as u64).to_le_bytes());
        for (i, row) in rows.iter().enumerate() {
            if row.features.len() != dim {
                return Err(Error::Shape(format!(
                    "row {i} has {} features, row 0 has {dim}",
                    row.features.len()
                )));
            }
            if row.features.iter().any(|x| !x.is_finite()) {
                return Err(Error::Format(format!("row {i} has a non-finite feature")));
            }
            row.target.validate().map_err(|e| {
                Error::State(format!("row {i}: {}", e.message().to_string()))
            })?;
            for x in &row.features {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        let fingerprint = content_digest(&bytes);
        Ok(StructuredDataset {
            name: name.to_string(),
            split,
            rows,
            dim,
            fingerprint,
        })
    }

    /// The feature width shared by every row.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// One row, borrowed.
    pub fn row(&self, index: usize) -> Result<&StructuredRow> {
        match self.rows.get(index) {
            Some(r) => Ok(r),
            None => Err(index_out_of_range(index, self.rows.len())),
        }
    }
}

impl Dataset for StructuredDataset {
    fn len(&self) -> usize {
        self.rows.len()
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let row = self.row(index)?;
        Sample::new(
            index,
            self.split,
            Input::Features(row.features.clone()),
            row.target.clone(),
        )
    }

    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity {
            name: self.name.clone(),
            format_version: 1,
            items: self.rows.len(),
            fingerprint: self.fingerprint.clone(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn preprocessing(&self) -> PreprocessConfig {
        PreprocessConfig { name: "dense_features".to_string(), version: 1 }
    }

    fn generator_version(&self) -> String {
        "structured/v1".to_string()
    }
}
