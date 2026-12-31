//! L7' — [`DataLoader`]: deterministic batching, `drop_last`, and cursor resume.
//!
//! The loader walks one epoch's index order (from a [`Sampler`]) and fetches items one
//! batch at a time from the [`Dataset`]. It never reads the whole dataset: at most
//! `batch_size` samples are alive at once, and a batch is dropped when the caller moves
//! on. The only per-epoch allocation proportional to the dataset size is the index
//! permutation (`8 * len` bytes of metadata — never the item payloads).
//!
//! There is no prefetch thread and no background worker: the layer is single-threaded,
//! and a prefetch queue would add a second failure path (partial reads, ordering) with
//! no measurement to justify it. The task says prefetch is optional "only if justified";
//! it is not implemented and not claimed.
//!
//! See `docs/DATA_CONTRACT.md` §6.

use crate::core::{Error, Result};

use super::batch::Batch;
use super::dataset::{Dataset, Sample};
use super::provenance::DataProvenance;
use super::sampler::{validate_order, Sampler};

/// How a [`DataLoader`] batches and where in the epoch it starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoaderConfig {
    /// The maximum number of rows per batch (must be > 0).
    pub batch_size: usize,
    /// Drop a final partial batch instead of yielding it.
    pub drop_last: bool,
    /// The epoch whose order is used.
    pub epoch: usize,
    /// The position in the epoch order to start at (a resume cursor, in items).
    pub cursor: usize,
}

impl LoaderConfig {
    /// A configuration with `batch_size` rows, `drop_last = false`, epoch 0, cursor 0.
    pub fn new(batch_size: usize) -> Result<LoaderConfig> {
        let c = LoaderConfig { batch_size, drop_last: false, epoch: 0, cursor: 0 };
        c.validate()?;
        Ok(c)
    }

    /// Drop the final partial batch.
    pub fn with_drop_last(mut self, drop_last: bool) -> LoaderConfig {
        self.drop_last = drop_last;
        self
    }

    /// Use `epoch`'s order.
    pub fn with_epoch(mut self, epoch: usize) -> LoaderConfig {
        self.epoch = epoch;
        self
    }

    /// Resume at `cursor` items into the epoch order.
    pub fn with_cursor(mut self, cursor: usize) -> LoaderConfig {
        self.cursor = cursor;
        self
    }

    /// Reject a zero batch size.
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(Error::Shape("batch_size must be > 0".into()));
        }
        Ok(())
    }
}

/// Batches samples of one dataset, in a deterministic order, with a resumable cursor.
pub struct DataLoader<'a, D: Dataset + ?Sized> {
    dataset: &'a D,
    sampler: Box<dyn Sampler>,
    batch_size: usize,
    drop_last: bool,
    epoch: usize,
    cursor: usize,
    batch_index: usize,
    order: Vec<usize>,
}

impl<'a, D: Dataset + ?Sized> DataLoader<'a, D> {
    /// Build a loader. The sampler's order is validated to be a permutation of
    /// `0..dataset.len()`; a bad sampler is `Error::State` and an out-of-range cursor is
    /// `Error::Shape`.
    pub fn new(dataset: &'a D, sampler: Box<dyn Sampler>, config: LoaderConfig) -> Result<Self> {
        config.validate()?;
        let len = dataset.len();
        if config.cursor > len {
            return Err(Error::Shape(format!(
                "cursor {} is past the end of a {len}-item dataset",
                config.cursor
            )));
        }
        let order = sampler.order(len, config.epoch)?;
        validate_order(&order, len)?;
        Ok(DataLoader {
            dataset,
            sampler,
            batch_size: config.batch_size,
            drop_last: config.drop_last,
            epoch: config.epoch,
            cursor: config.cursor,
            batch_index: config.cursor / config.batch_size,
            order,
        })
    }

    /// The epoch whose order is in use.
    pub fn epoch(&self) -> usize {
        self.epoch
    }

    /// The position in the epoch order of the next item to read.
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// The number of batches already produced this epoch.
    pub fn batch_index(&self) -> usize {
        self.batch_index
    }

    /// The batch size limit.
    pub fn batch_size(&self) -> usize {
        self.batch_size
    }

    /// Move the cursor to `cursor` items into the current epoch order. `cursor` must be
    /// inside the epoch and should be a batch boundary to keep `batch_index` meaningful.
    pub fn seek(&mut self, cursor: usize) -> Result<()> {
        if cursor > self.order.len() {
            return Err(Error::Shape(format!(
                "cursor {cursor} is past the end of a {}-item epoch",
                self.order.len()
            )));
        }
        self.cursor = cursor;
        self.batch_index = cursor / self.batch_size;
        Ok(())
    }

    /// Switch to `epoch`'s order, resetting the cursor to 0.
    pub fn set_epoch(&mut self, epoch: usize) -> Result<()> {
        let order = self.sampler.order(self.dataset.len(), epoch)?;
        validate_order(&order, self.dataset.len())?;
        self.order = order;
        self.epoch = epoch;
        self.cursor = 0;
        self.batch_index = 0;
        Ok(())
    }

    /// The full index order of the current epoch.
    pub fn order(&self) -> &[usize] {
        &self.order
    }

    /// How many batches the current epoch yields in total.
    pub fn batches_per_epoch(&self) -> usize {
        if self.drop_last {
            self.order.len() / self.batch_size
        } else {
            (self.order.len() + self.batch_size - 1) / self.batch_size
        }
    }

    /// How many batches are left from the current cursor.
    pub fn batches_remaining(&self) -> usize {
        let rem = self.order.len().saturating_sub(self.cursor);
        if self.drop_last {
            rem / self.batch_size
        } else {
            (rem + self.batch_size - 1) / self.batch_size
        }
    }

    /// The provenance of the current position (dataset identity, split, sampler, seed,
    /// epoch, cursor, preprocessing, generator version).
    pub fn provenance(&self) -> Result<DataProvenance> {
        Ok(DataProvenance {
            dataset: self.dataset.identity(),
            split: self.dataset.split(),
            split_manifest: self.dataset.split_manifest(),
            sampler: self.sampler.name().to_string(),
            sampler_seed: self.sampler.seed(),
            epoch: self.epoch,
            cursor: self.cursor,
            preprocessing: self.dataset.preprocessing(),
            generator_version: self.dataset.generator_version(),
        })
    }

    /// The next batch, or `None` at the end of the epoch.
    ///
    /// A sample whose `split` differs from the dataset's split, or whose `index` differs
    /// from the index it was requested at, is `Error::State`: the loader refuses to build
    /// a batch that crosses splits or loses its label alignment. A malformed record is
    /// the dataset's own error, with the index added.
    pub fn next_batch(&mut self) -> Result<Option<Batch>> {
        let total = self.order.len();
        if self.cursor >= total {
            return Ok(None);
        }
        let remaining = total - self.cursor;
        if remaining < self.batch_size && self.drop_last {
            self.cursor = total;
            return Ok(None);
        }
        let take = if remaining < self.batch_size { remaining } else { self.batch_size };
        let slice: Vec<usize> = self.order[self.cursor..self.cursor + take].to_vec();
        let mut inputs = Vec::with_capacity(take);
        let mut targets = Vec::with_capacity(take);
        for &idx in &slice {
            let sample: Sample = self.dataset.get(idx).map_err(|e| with_index(e, idx))?;
            if sample.split != self.dataset.split() {
                return Err(Error::State(format!(
                    "cross-split mixing: index {idx} is a {} sample in a {} dataset",
                    sample.split.name(),
                    self.dataset.split().name()
                )));
            }
            if sample.index != idx {
                return Err(Error::State(format!(
                    "dataset returned index {} for requested index {idx}",
                    sample.index
                )));
            }
            inputs.push(sample.input);
            targets.push(sample.target);
        }
        let batch = Batch::new(
            self.dataset.split(),
            self.epoch,
            self.batch_index,
            slice,
            inputs,
            targets,
        )?;
        self.cursor += take;
        self.batch_index += 1;
        Ok(Some(batch))
    }

    /// Every remaining batch of the epoch, as an iterator of results. The iterator stops
    /// at the first error.
    pub fn iter_epoch(&mut self) -> BatchIter<'_, 'a, D> {
        BatchIter { loader: self, failed: false }
    }
}

/// Add the failing index to an error while keeping its classification.
fn with_index(e: Error, idx: usize) -> Error {
    let msg = format!("index {idx}: {}", e.message());
    match e {
        Error::Shape(_) => Error::Shape(msg),
        Error::Dtype(_) => Error::Dtype(msg),
        Error::Device(_) => Error::Device(msg),
        Error::Backend { code, .. } => Error::Backend { code, msg },
        Error::Io(_) => Error::Io(msg),
        Error::Format(_) => Error::Format(msg),
        Error::Autograd(_) => Error::Autograd(msg),
        Error::State(_) => Error::State(msg),
        Error::Unsupported(_) => Error::Unsupported(msg),
        Error::Other(_) => Error::Other(msg),
    }
}

/// The iterator returned by [`DataLoader::iter_epoch`].
pub struct BatchIter<'l, 'a, D: Dataset + ?Sized> {
    loader: &'l mut DataLoader<'a, D>,
    failed: bool,
}

impl<'l, 'a, D: Dataset + ?Sized> Iterator for BatchIter<'l, 'a, D> {
    type Item = Result<Batch>;

    fn next(&mut self) -> Option<Result<Batch>> {
        if self.failed {
            return None;
        }
        match self.loader.next_batch() {
            Ok(Some(b)) => Some(Ok(b)),
            Ok(None) => None,
            Err(e) => {
                self.failed = true;
                Some(Err(e))
            }
        }
    }
}
