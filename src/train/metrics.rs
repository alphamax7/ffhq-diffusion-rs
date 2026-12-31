//! Weighted metric aggregation (F09).
//!
//! A metric of a training run is the **weighted mean of its per-batch values**, where
//! the weight is the number of samples (or tokens) the batch value was computed over.
//! Averaging the per-batch means with equal weight is wrong as soon as the batches
//! differ in size — the last batch of an epoch is usually smaller — so every value here
//! is stored as `(sum, weight)` and the mean is `sum / weight`:
//!
//! ```text
//! epoch mean = Σ_b (batch_mean_b · weight_b) / Σ_b weight_b
//! ```
//!
//! `add_mean` takes a per-batch mean and its weight, `add_sum` a total and its weight,
//! and both accumulate in `f64` (a `f32` sum over a long epoch loses the small terms).
//!
//! This module has no global state: an accumulator is an ordinary value, created per
//! epoch by the engine and handed to callers in the epoch record.

use crate::core::error::{Error, Result};

/// One metric value of one batch: a per-batch mean and the weight it was averaged over.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricSample {
    /// The metric name (`"accuracy"`, `"tokens_per_second"`, …).
    pub name: String,
    /// The value for this batch: a mean over the batch.
    pub value: f64,
    /// The number of samples/tokens `value` covers; the weight of the mean.
    pub weight: f64,
}

impl MetricSample {
    /// A per-batch **mean** and the number of samples it was computed over.
    ///
    /// `value` and `weight` must be finite and `weight >= 0`; an empty name, a
    /// non-finite value or a negative weight is an [`Error::Other`].
    pub fn mean(name: &str, value: f64, weight: f64) -> Result<MetricSample> {
        check_name(name)?;
        check_value(name, value)?;
        check_weight(name, weight)?;
        Ok(MetricSample { name: name.to_string(), value, weight })
    }
}

fn check_name(name: &str) -> Result<()> {
    if name.is_empty() {
        return Err(Error::Other("metric name must not be empty".to_string()));
    }
    if name.contains(' ') {
        return Err(Error::Other(format!("metric name `{name}` contains a space")));
    }
    Ok(())
}

fn check_value(name: &str, value: f64) -> Result<()> {
    if !value.is_finite() {
        return Err(Error::Other(format!(
            "metric `{name}` has a non-finite value {value}"
        )));
    }
    Ok(())
}

fn check_weight(name: &str, weight: f64) -> Result<()> {
    if !weight.is_finite() || weight < 0.0 {
        return Err(Error::Other(format!(
            "metric `{name}` has an invalid weight {weight} (must be finite and >= 0)"
        )));
    }
    Ok(())
}

/// One accumulated metric: the weighted sum and the weight it covers.
#[derive(Clone, Debug, PartialEq)]
pub struct MetricEntry {
    /// The metric name.
    pub name: String,
    /// The weighted sum of every value added so far.
    pub total: f64,
    /// The sum of the weights added so far.
    pub weight: f64,
}

impl MetricEntry {
    /// The weighted mean `total / weight`, or `None` when nothing was added
    /// (`weight == 0`).
    pub fn mean(&self) -> Option<f64> {
        if self.weight > 0.0 {
            Some(self.total / self.weight)
        } else {
            None
        }
    }
}

/// A weighted accumulator over named metrics.
///
/// Entries keep their **first-insertion order**, so a report built from an accumulator
/// is deterministic for a given task.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MetricAccumulator {
    entries: Vec<MetricEntry>,
}

impl MetricAccumulator {
    /// An empty accumulator.
    pub fn new() -> MetricAccumulator {
        MetricAccumulator { entries: Vec::new() }
    }

    /// Add a **total** for `name` covering `weight` samples.
    ///
    /// A zero weight is allowed only for a zero total: a metric with no samples and a
    /// non-zero total is a bookkeeping bug, and is an [`Error::Other`].
    pub fn add_sum(&mut self, name: &str, total: f64, weight: f64) -> Result<()> {
        check_name(name)?;
        check_value(name, total)?;
        check_weight(name, weight)?;
        if weight == 0.0 && total != 0.0 {
            return Err(Error::Other(format!(
                "metric `{name}`: a total of {total} with weight 0 has no meaning"
            )));
        }
        self.accumulate(name, total, weight);
        Ok(())
    }

    /// Add a per-batch **mean** for `name` covering `weight` samples.
    ///
    /// The stored sum is `mean * weight`, so a batch of 4 samples weighs twice a batch
    /// of 2 and the epoch mean is the sample-weighted mean, not the mean of the means.
    pub fn add_mean(&mut self, name: &str, mean: f64, weight: f64) -> Result<()> {
        check_name(name)?;
        check_value(name, mean)?;
        check_weight(name, weight)?;
        self.accumulate(name, mean * weight, weight);
        Ok(())
    }

    /// Add one [`MetricSample`]: a per-batch mean and the weight it covers.
    ///
    /// Equivalent to [`Self::add_mean`] with the sample's name, value and weight.
    pub fn add_sample(&mut self, sample: &MetricSample) -> Result<()> {
        self.add_mean(&sample.name, sample.value, sample.weight)
    }

    /// Add every entry of `other` into `self`.
    pub fn merge(&mut self, other: &MetricAccumulator) {
        for e in other.entries.iter() {
            self.accumulate(&e.name, e.total, e.weight);
        }
    }

    fn accumulate(&mut self, name: &str, total: f64, weight: f64) {
        match self.entries.iter_mut().find(|e| e.name == name) {
            Some(e) => {
                e.total += total;
                e.weight += weight;
            }
            None => self.entries.push(MetricEntry {
                name: name.to_string(),
                total,
                weight,
            }),
        }
    }

    /// The weighted mean of `name`, or `None` when it was never added (or has no
    /// weight yet).
    pub fn mean(&self, name: &str) -> Option<f64> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .and_then(|e| e.mean())
    }

    /// The accumulated weight of `name` (`0.0` when it was never added).
    pub fn weight(&self, name: &str) -> f64 {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.weight)
            .unwrap_or(0.0)
    }

    /// The whole entry of `name`, when present.
    pub fn entry(&self, name: &str) -> Option<&MetricEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Whether `name` was added.
    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// Every entry, in first-insertion order.
    pub fn entries(&self) -> &[MetricEntry] {
        &self.entries
    }

    /// The metric names, in first-insertion order.
    pub fn names(&self) -> Vec<&str> {
        self.entries.iter().map(|e| e.name.as_str()).collect()
    }

    /// The number of metrics.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// True when no metric was added.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The weighted means, in first-insertion order; a metric with no weight is skipped.
    pub fn pairs(&self) -> Vec<(String, f64)> {
        self.entries
            .iter()
            .filter_map(|e| e.mean().map(|m| (e.name.clone(), m)))
            .collect()
    }

    /// Drop every entry.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
