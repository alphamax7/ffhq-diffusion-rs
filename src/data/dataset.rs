//! L7' — the framework data interfaces: [`Sample`], [`Input`], the typed [`Target`],
//! [`Split`] and the [`Dataset`] trait.
//!
//! A dataset is a random-access, index-addressable source of [`Sample`]s. It is *not*
//! required to hold its items in memory: [`Dataset::get`] takes `&self` so a file-backed
//! implementation can seek with interior mutability (see `super::token::TokenFile`).
//!
//! The target is typed so that classification, next-token, regression and structured
//! labels coexist without being flattened into a bare float vector — a `Class` target
//! still knows its number of classes, a `NextToken` target still knows it is a token id
//! sequence, and a `Structured` target keeps its field names.
//!
//! See `docs/DATA_CONTRACT.md`.

use crate::core::{Error, Result, Shape};

/// Which split an item belongs to. Splits are kept separate by construction: every
/// dataset declares one split, every sample carries it, and the loader refuses a sample
/// whose split differs from its dataset's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Split {
    /// Training items.
    Train,
    /// Validation items (model selection only).
    Validation,
    /// Test items (never used for any decision).
    Test,
}

impl Split {
    /// The stable lowercase name used in the provenance text format.
    pub fn name(self) -> &'static str {
        match self {
            Split::Train => "train",
            Split::Validation => "validation",
            Split::Test => "test",
        }
    }

    /// The inverse of [`Split::name`]; an unknown name is `Error::Format`.
    pub fn parse(s: &str) -> Result<Split> {
        match s {
            "train" => Ok(Split::Train),
            "validation" => Ok(Split::Validation),
            "test" => Ok(Split::Test),
            other => Err(Error::Format(format!("unknown split `{other}`"))),
        }
    }
}

/// The kind of learning task a [`Target`] belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TaskKind {
    /// A single class index out of a fixed number of classes.
    Classification,
    /// A sequence of next-token ids.
    NextToken,
    /// One or more real-valued regression targets.
    Regression,
    /// Named, typed label fields.
    Structured,
}

impl TaskKind {
    /// The stable lowercase name used in reports.
    pub fn name(self) -> &'static str {
        match self {
            TaskKind::Classification => "classification",
            TaskKind::NextToken => "next_token",
            TaskKind::Regression => "regression",
            TaskKind::Structured => "structured",
        }
    }
}

/// One typed label value inside a [`Target::Structured`] target.
#[derive(Clone, Debug, PartialEq)]
pub enum TargetValue {
    /// An integer label (class id, index, count).
    Int(i64),
    /// A real-valued label.
    Float(f32),
    /// A text label.
    Text(String),
    /// A boolean label.
    Bool(bool),
}

/// A typed task target. The variant *is* the task semantics: it is never flattened
/// into a float vector at the dataset boundary.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    /// Classification: a class index in `0..num_classes`.
    Class {
        /// The class index of this example.
        class: usize,
        /// The size of the label space; carried so a batch can validate it.
        num_classes: usize,
    },
    /// Next-token prediction: the token ids the model must predict.
    NextToken(Vec<u32>),
    /// Regression: real-valued targets.
    Regression(Vec<f32>),
    /// Structured labels: ordered `(name, value)` fields.
    Structured(Vec<(String, TargetValue)>),
}

impl Target {
    /// A validated classification target.
    pub fn class(class: usize, num_classes: usize) -> Result<Target> {
        let t = Target::Class { class, num_classes };
        t.validate()?;
        Ok(t)
    }

    /// The task kind of this target.
    pub fn kind(&self) -> TaskKind {
        match self {
            Target::Class { .. } => TaskKind::Classification,
            Target::NextToken(_) => TaskKind::NextToken,
            Target::Regression(_) => TaskKind::Regression,
            Target::Structured(_) => TaskKind::Structured,
        }
    }

    /// The number of label values carried by this target.
    pub fn len(&self) -> usize {
        match self {
            Target::Class { .. } => 1,
            Target::NextToken(v) => v.len(),
            Target::Regression(v) => v.len(),
            Target::Structured(v) => v.len(),
        }
    }

    /// True when the target carries no label value at all.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Reject a malformed target. Called by every dataset constructor and by
    /// [`Sample::new`], so an invalid target cannot reach a batch.
    pub fn validate(&self) -> Result<()> {
        match self {
            Target::Class { class, num_classes } => {
                if *num_classes == 0 {
                    return Err(Error::State("class target with num_classes == 0".into()));
                }
                if *class >= *num_classes {
                    return Err(Error::State(format!(
                        "class {class} is outside 0..{num_classes}"
                    )));
                }
                Ok(())
            }
            Target::NextToken(v) => {
                if v.is_empty() {
                    return Err(Error::State("empty next-token target".into()));
                }
                Ok(())
            }
            Target::Regression(v) => {
                if v.is_empty() {
                    return Err(Error::State("empty regression target".into()));
                }
                if v.iter().any(|x| !x.is_finite()) {
                    return Err(Error::State("non-finite regression target".into()));
                }
                Ok(())
            }
            Target::Structured(fields) => {
                if fields.is_empty() {
                    return Err(Error::State("empty structured target".into()));
                }
                let mut seen: Vec<&str> = Vec::with_capacity(fields.len());
                for (name, value) in fields {
                    if name.is_empty() {
                        return Err(Error::State("structured target with an empty field name".into()));
                    }
                    if seen.contains(&name.as_str()) {
                        return Err(Error::State(format!(
                            "duplicate structured target field `{name}`"
                        )));
                    }
                    seen.push(name.as_str());
                    if let TargetValue::Float(x) = value {
                        if !x.is_finite() {
                            return Err(Error::State(format!(
                                "non-finite float in structured field `{name}`"
                            )));
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// The model input of one sample: a token id sequence or a dense float feature row.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// Token ids (next-token / language modelling).
    Tokens(Vec<u32>),
    /// Dense float features, row-major (structured examples, images, encoded graphs).
    Features(Vec<f32>),
}

impl Input {
    /// The number of elements in the row.
    pub fn len(&self) -> usize {
        match self {
            Input::Tokens(v) => v.len(),
            Input::Features(v) => v.len(),
        }
    }

    /// True when the row has no element.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The shape of one row: rank 1, `[len]`.
    pub fn shape(&self) -> Shape {
        Shape::new(vec![self.len()])
    }

    /// The float view of a `Features` row; a `Tokens` row is `Error::Dtype`.
    pub fn features(&self) -> Result<&[f32]> {
        match self {
            Input::Features(v) => Ok(v),
            Input::Tokens(_) => Err(Error::Dtype(
                "token input has no float view; use Input::Tokens".into(),
            )),
        }
    }

    /// The token view of a `Tokens` row; a `Features` row is `Error::Dtype`.
    pub fn tokens(&self) -> Result<&[u32]> {
        match self {
            Input::Tokens(v) => Ok(v),
            Input::Features(_) => Err(Error::Dtype(
                "float input has no token view; use Input::Features".into(),
            )),
        }
    }
}

/// One example: its dataset index, its split, its input and its typed target.
#[derive(Clone, Debug, PartialEq)]
pub struct Sample {
    /// The index this sample was fetched at; a dataset must return a sample whose
    /// `index` equals the requested index (the loader checks it).
    pub index: usize,
    /// The split this sample belongs to.
    pub split: Split,
    /// The model input.
    pub input: Input,
    /// The typed task target.
    pub target: Target,
}

impl Sample {
    /// A validated sample. Rejects an empty input or a malformed target.
    pub fn new(index: usize, split: Split, input: Input, target: Target) -> Result<Sample> {
        if input.is_empty() {
            return Err(Error::Shape(format!(
                "sample {index}: input has no element"
            )));
        }
        target.validate()?;
        Ok(Sample { index, split, input, target })
    }
}

/// What a dataset is: its name, the version of the format/generator that produced it,
/// how many items it has, and a content fingerprint.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetIdentity {
    /// A stable, human-readable dataset name (also used as a provenance key).
    pub name: String,
    /// The format or generator version of the underlying data.
    pub format_version: u32,
    /// The number of items.
    pub items: usize,
    /// The content fingerprint (see `super::provenance::content_digest`). A fingerprint
    /// is only comparable with one produced by the same digest construction.
    pub fingerprint: String,
}

impl DatasetIdentity {
    /// A validated identity: a non-empty name and fingerprint, and a fingerprint that
    /// is safe in the line-oriented provenance text format.
    pub fn new(
        name: &str,
        format_version: u32,
        items: usize,
        fingerprint: &str,
    ) -> Result<DatasetIdentity> {
        if name.is_empty() {
            return Err(Error::State("dataset name is empty".into()));
        }
        if name.contains('=') || name.contains('\n') {
            return Err(Error::State(format!(
                "dataset name `{name}` contains `=` or a newline"
            )));
        }
        if fingerprint.is_empty() {
            return Err(Error::State("dataset fingerprint is empty".into()));
        }
        if fingerprint.contains('\n') {
            return Err(Error::State("dataset fingerprint contains a newline".into()));
        }
        Ok(DatasetIdentity {
            name: name.to_string(),
            format_version,
            items,
            fingerprint: fingerprint.to_string(),
        })
    }
}

/// A random-access collection of [`Sample`]s.
///
/// Implementations must be deterministic: `get(i)` on the same dataset returns the same
/// sample, and `identity()` describes the data actually read. `get` takes `&self` so a
/// file-backed dataset can seek through interior mutability; it must not retain the
/// items it has returned, which is what keeps a large corpus out of RAM.
pub trait Dataset {
    /// The number of items.
    fn len(&self) -> usize;

    /// The sample at `index`. An out-of-range index is `Error::Shape`; a malformed
    /// record is `Error::Format`; a broken file is `Error::Io`.
    fn get(&self, index: usize) -> Result<Sample>;

    /// The identity of the data actually behind this dataset.
    fn identity(&self) -> DatasetIdentity;

    /// The split this dataset serves.
    fn split(&self) -> Split;

    /// True when the dataset has no item.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The preprocessing that produced the stored representation (recorded in the
    /// provenance; `identity` by default).
    fn preprocessing(&self) -> super::provenance::PreprocessConfig {
        super::provenance::PreprocessConfig::identity()
    }

    /// The version of the generator that produced the data (`"none"` by default).
    fn generator_version(&self) -> String {
        "none".to_string()
    }

    /// A fingerprint of the split assignment this dataset was built from (`"none"` when
    /// the dataset is not part of a [`super::provenance::SplitPlan`]).
    fn split_manifest(&self) -> String {
        "none".to_string()
    }
}

/// The shared out-of-range error of every dataset implementation.
pub fn index_out_of_range(index: usize, len: usize) -> Error {
    Error::Shape(format!(
        "index {index} is out of range for a dataset of {len} items"
    ))
}
