//! L7' — [`Batch`]: a collated group of samples and the tensor views of it.
//!
//! A batch keeps the *rows* aligned: `indices[i]`, `inputs[i]` and `targets[i]` always
//! describe the same example. Nothing is silently reordered or padded: a batch whose
//! rows disagree in length is `Error::Shape` from the tensor view, not a zero-filled
//! tensor.
//!
//! See `docs/DATA_CONTRACT.md` §4.

use crate::core::{Error, Result, Shape};
use crate::tensor::Tensor;

use super::dataset::{Input, Split, Target};

/// A collated group of samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// The number of rows (`indices.len()`).
    pub rows: usize,
    /// The epoch this batch belongs to.
    pub epoch: usize,
    /// The position of this batch within the epoch, from 0.
    pub batch_index: usize,
    /// The split every row belongs to.
    pub split: Split,
    /// The dataset indices of the rows, in batch order.
    pub indices: Vec<usize>,
    /// The inputs of the rows, in batch order.
    pub inputs: Vec<Input>,
    /// The targets of the rows, in batch order.
    pub targets: Vec<Target>,
}

impl Batch {
    /// A validated batch: all four row-parallel vectors must have the same length and the
    /// batch must have at least one row.
    pub fn new(
        split: Split,
        epoch: usize,
        batch_index: usize,
        indices: Vec<usize>,
        inputs: Vec<Input>,
        targets: Vec<Target>,
    ) -> Result<Batch> {
        let rows = indices.len();
        if rows == 0 {
            return Err(Error::Shape("empty batch".into()));
        }
        if inputs.len() != rows {
            return Err(Error::Shape(format!(
                "batch has {rows} indices but {} inputs",
                inputs.len()
            )));
        }
        if targets.len() != rows {
            return Err(Error::Shape(format!(
                "batch has {rows} indices but {} targets",
                targets.len()
            )));
        }
        for (i, t) in targets.iter().enumerate() {
            t.validate().map_err(|e| {
                Error::State(format!("batch row {i}: {}", e.message().to_string()))
            })?;
        }
        Ok(Batch { rows, epoch, batch_index, split, indices, inputs, targets })
    }

    /// The common shape of the input rows: `[dim]` when every row is a `Features` row of
    /// the same length; `Error::Shape` for a ragged batch or one mixing input kinds.
    pub fn input_shape(&self) -> Result<Shape> {
        let first = self.inputs[0].len();
        for (i, input) in self.inputs.iter().enumerate() {
            match (input, &self.inputs[0]) {
                (Input::Features(_), Input::Features(_)) | (Input::Tokens(_), Input::Tokens(_)) => {}
                _ => {
                    return Err(Error::Shape(format!(
                        "batch row {i} has a different input kind from row 0"
                    )))
                }
            }
            if input.len() != first {
                return Err(Error::Shape(format!(
                    "batch row {i} has {} elements, row 0 has {first}",
                    input.len()
                )));
            }
        }
        Ok(Shape::new(vec![first]))
    }

    /// The stacked float inputs as a host tensor of shape `[rows, dim]`.
    /// A token batch or a ragged batch is `Error::Shape`/`Error::Dtype`.
    pub fn dense_inputs(&self) -> Result<Tensor<'static>> {
        let dim = self.input_shape()?.dim(0).unwrap_or(0);
        let mut data: Vec<f32> = Vec::with_capacity(self.rows * dim);
        for (i, input) in self.inputs.iter().enumerate() {
            let row = input.features().map_err(|e| {
                Error::Dtype(format!("batch row {i}: {}", e.message().to_string()))
            })?;
            data.extend_from_slice(row);
        }
        Tensor::from_vec(Shape::new(vec![self.rows, dim]), data)
    }

    /// The token rows of a token batch, in batch order. A float batch is `Error::Dtype`.
    pub fn token_rows(&self) -> Result<Vec<&[u32]>> {
        let mut out = Vec::with_capacity(self.rows);
        for (i, input) in self.inputs.iter().enumerate() {
            let row = input.tokens().map_err(|e| {
                Error::Dtype(format!("batch row {i}: {}", e.message().to_string()))
            })?;
            out.push(row);
        }
        Ok(out)
    }

    /// The classification labels of a classification batch, in batch order.
    /// A batch with any other target kind is `Error::State`.
    pub fn labels(&self) -> Result<Vec<usize>> {
        let mut out = Vec::with_capacity(self.rows);
        for (i, t) in self.targets.iter().enumerate() {
            match t {
                Target::Class { class, .. } => out.push(*class),
                other => {
                    return Err(Error::State(format!(
                        "batch row {i}: target kind {} is not a class label",
                        other.kind().name()
                    )))
                }
            }
        }
        Ok(out)
    }

    /// The regression targets stacked as a host tensor of shape `[rows, dim]`.
    /// A batch with any other target kind, or a ragged target, is an error.
    pub fn regression_targets(&self) -> Result<Tensor<'static>> {
        let mut dim: Option<usize> = None;
        let mut data: Vec<f32> = Vec::new();
        for (i, t) in self.targets.iter().enumerate() {
            match t {
                Target::Regression(v) => {
                    match dim {
                        None => dim = Some(v.len()),
                        Some(d) if d == v.len() => {}
                        Some(d) => {
                            return Err(Error::Shape(format!(
                                "regression row {i} has {} values, row 0 has {d}",
                                v.len()
                            )))
                        }
                    }
                    data.extend_from_slice(v);
                }
                other => {
                    return Err(Error::State(format!(
                        "batch row {i}: target kind {} is not a regression target",
                        other.kind().name()
                    )))
                }
            }
        }
        let dim = dim.unwrap_or(0);
        Tensor::from_vec(Shape::new(vec![self.rows, dim]), data)
    }

    /// The number of rows whose target is a classification label, and the largest
    /// `num_classes` seen — `None` when the batch has no classification target.
    pub fn class_space(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for t in &self.targets {
            if let Target::Class { num_classes, .. } = t {
                best = Some(match best {
                    None => *num_classes,
                    Some(b) => b.max(*num_classes),
                });
            }
        }
        best
    }
}
