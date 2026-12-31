//! L7' — the FFHQ image adapter: the existing `FFHQ64B\0` binary reader behind the
//! framework [`Dataset`] interface, without changing the file format.
//!
//! The legacy reader ([`crate::data::Dataset`]) is kept exactly as it is: `open` validates
//! the header, `get` seeks to `24 + idx * h*w*c` and returns one image as CHW floats in
//! `[-1, 1]`. The adapter wraps it in a `RefCell` (the legacy `get` needs `&mut self`, the
//! framework `get` takes `&self`) and serves one sample per record, so the file is read
//! one image at a time and a large corpus never has to fit in RAM.
//!
//! FFHQ-64 is unlabelled: the sample input is the image (CHW, `[-1, 1]`) and the target
//! carries the record metadata as a `Structured` target (`index`, `height`, `width`,
//! `channels`). No label is invented.
//!
//! ## Migration plan (F12)
//!
//! 1. **Now (F08)**: the adapter is read-only and additive; `src/data.rs`,
//!    `tools/export_bin.py` and every `FFHQ64B\0` file are untouched.
//! 2. **F12**: the U-Net moves to `models/unet.rs`; the diffusion trainer takes its
//!    batches from `DataLoader<FfhqImageDataset>` instead of calling `Dataset::get`
//!    directly. The legacy `Dataset` type keeps its path and its behaviour
//!    (`src/bin/train.rs` uses it today) and becomes a thin adapter over this module.
//! 3. **Never**: change a `FFHQ64B\0` byte or its normalisation (`u8/127.5 - 1`).
//!    `src/data.rs` remains the only implementation of the header and the CHW layout.

use std::cell::RefCell;

use crate::core::{Error, Result};
use crate::data::Dataset as FfhqFile;

use super::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target, TargetValue,
};
use super::provenance::{file_digest, PreprocessConfig};

/// The `FFHQ64B\0` format version this adapter understands (the legacy reader's `1`).
pub const FFHQ_FORMAT_VERSION: u32 = 1;

/// The FFHQ-64 image dataset behind the framework `Dataset` interface.
pub struct FfhqImageDataset {
    name: String,
    split: Split,
    reader: RefCell<FfhqFile>,
    count: usize,
    height: usize,
    width: usize,
    channels: usize,
    fingerprint: String,
}

impl FfhqImageDataset {
    /// Open an `FFHQ64B\0` file. The header is validated by the legacy reader; the
    /// fingerprint is a streaming digest of the whole file, computed once here.
    pub fn open(name: &str, split: Split, path: &str) -> Result<FfhqImageDataset> {
        let reader = FfhqFile::open(path).map_err(Error::Format)?;
        let (count, height, width, channels) = (reader.count, reader.h, reader.w, reader.c);
        let fingerprint = file_digest(path)?;
        Ok(FfhqImageDataset {
            name: name.to_string(),
            split,
            reader: RefCell::new(reader),
            count,
            height,
            width,
            channels,
            fingerprint,
        })
    }

    /// One image as CHW floats in `[-1, 1]` (the legacy normalisation, unchanged).
    pub fn image(&self, index: usize) -> Result<Vec<f32>> {
        let mut reader = self
            .reader
            .try_borrow_mut()
            .map_err(|_| Error::State("FFHQ reader is already borrowed".into()))?;
        if index >= reader.count {
            return Err(index_out_of_range(index, reader.count));
        }
        reader.get(index).map_err(Error::Format)
    }

    /// `(height, width, channels)` of one image.
    pub fn image_shape(&self) -> (usize, usize, usize) {
        (self.height, self.width, self.channels)
    }
}

impl Dataset for FfhqImageDataset {
    fn len(&self) -> usize {
        self.count
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let image = self.image(index)?;
        let target = Target::Structured(vec![
            ("index".to_string(), TargetValue::Int(index as i64)),
            ("height".to_string(), TargetValue::Int(self.height as i64)),
            ("width".to_string(), TargetValue::Int(self.width as i64)),
            ("channels".to_string(), TargetValue::Int(self.channels as i64)),
        ]);
        Sample::new(index, self.split, Input::Features(image), target)
    }

    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity {
            name: self.name.clone(),
            format_version: FFHQ_FORMAT_VERSION,
            items: self.len(),
            fingerprint: self.fingerprint.clone(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn preprocessing(&self) -> PreprocessConfig {
        PreprocessConfig { name: "ffhq_chw_minus1_1".to_string(), version: 1 }
    }

    fn generator_version(&self) -> String {
        "ffhq64b/v1".to_string()
    }
}

impl std::fmt::Debug for FfhqImageDataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FfhqImageDataset")
            .field("name", &self.name)
            .field("split", &self.split)
            .field("count", &self.count)
            .field("height", &self.height)
            .field("width", &self.width)
            .field("channels", &self.channels)
            .field("fingerprint", &self.fingerprint)
            .finish()
    }
}
