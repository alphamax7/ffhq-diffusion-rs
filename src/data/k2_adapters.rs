//! L7' — the K2 graph adapter: the existing `K2D1` graph dataset behind the framework
//! [`Dataset`] interface, without changing the frozen K2 format or protocol.
//!
//! What it does: reads a `K2D1` file with `k2::data::load` (the existing, single
//! implementation of the byte format), and serves each record as a framework [`Sample`]:
//!
//! - input: `Input::Features` — the graph encoded by `k2::data::encode_graph` with the
//!   **identity** node -> slot map (`node u -> slot u`), flattened as
//!   `[flags (32*3) | adjacency (32*32) | active mask (32)]` = 1152 floats. The identity
//!   map is used so the adapter is deterministic and needs no RNG; the training protocol's
//!   random slot map ([`crate::k2::data::random_slot_map`]) is the caller's choice and is
//!   applied by the caller, so the K2 protocol is not changed here.
//! - target: `Target::Class { class: label as usize, num_classes: 2 }` — the K2 label is
//!   binary (positive / negative).
//!
//! The raw `k2::graph::Sample` stays reachable through [`K2GraphDataset::raw`], so no
//! information (path length, source, target, adjacency bitsets) is lost by the adapter.
//!
//! ## Migration plan (F12)
//!
//! 1. **Now (F08)**: the adapter is read-only and additive. `src/k2/data.rs`,
//!    `src/k2/graph.rs`, `k2/*.json`, `k2/*.sha256`, `k2/PROTOCOL.md` and every `K2D1`
//!    file are untouched; `tests/frozen_artifacts.rs` still guards the manifest digests.
//! 2. **F12**: the K2 model moves to `models/k2/*`; the graph/data/audit/cost/manifest/
//!    json/sha256 modules stay where they are (§3.2). `K2GraphDataset` becomes the only
//!    way the trainer sees K2 data, and the `K2D1` reader gains an offset index so a
//!    `K2D1` file is also served without holding every record in memory (today the
//!    adapter holds the parsed samples: the record is variable length — `6 + 4n` bytes —
//!    so a seek-per-record reader needs an offset table, which is F12 work).
//! 3. **Never**: change a `K2D1` byte, a K2 split, or the K2 protocol. The adapter reads;
//!    it never writes.

use crate::core::{Error, Result};
use crate::k2::graph::Sample as K2Sample;

use super::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target,
};
use super::provenance::{file_digest, PreprocessConfig};

/// Floats per encoded K2 graph: flags `32*3`, adjacency `32*32`, mask `32`.
pub const K2_ENCODED_LEN: usize = 32 * 3 + 32 * 32 + 32;
/// The number of classes of the K2 binary label.
pub const K2_NUM_CLASSES: usize = 2;

/// The K2 graph dataset behind the framework `Dataset` interface.
#[derive(Debug)]
pub struct K2GraphDataset {
    name: String,
    split: Split,
    samples: Vec<K2Sample>,
    fingerprint: String,
}

impl K2GraphDataset {
    /// Open a `K2D1` file and wrap its records. The file is read, never written.
    pub fn open(name: &str, split: Split, path: &str) -> Result<K2GraphDataset> {
        let samples = crate::k2::data::load(path).map_err(Error::Format)?;
        let fingerprint = file_digest(path)?;
        Ok(K2GraphDataset { name: name.to_string(), split, samples, fingerprint })
    }

    /// Wrap already-parsed K2 samples (no file).
    pub fn from_samples(
        name: &str,
        split: Split,
        samples: Vec<K2Sample>,
    ) -> Result<K2GraphDataset> {
        let fingerprint = samples_digest(&samples);
        Ok(K2GraphDataset { name: name.to_string(), split, samples, fingerprint })
    }

    /// The raw K2 record at `index` (graph, source, target, label, distance).
    pub fn raw(&self, index: usize) -> Result<&K2Sample> {
        match self.samples.get(index) {
            Some(s) => Ok(s),
            None => Err(index_out_of_range(index, self.samples.len())),
        }
    }

    /// The encoded feature row of record `index`: `[flags | adjacency | mask]`.
    pub fn encoded(&self, index: usize) -> Result<Vec<f32>> {
        let s = self.raw(index)?;
        encode_sample(s)
    }
}

/// Encode one K2 record with the identity node -> slot map.
fn encode_sample(s: &K2Sample) -> Result<Vec<f32>> {
    let map: Vec<u32> = (0..s.n as u32).collect();
    let g = crate::k2::data::encode_graph(s, &map).map_err(Error::Format)?;
    let mut out = Vec::with_capacity(K2_ENCODED_LEN);
    out.extend_from_slice(&g.flags);
    out.extend_from_slice(&g.adj);
    for m in &g.mask {
        out.push(*m as f32);
    }
    Ok(out)
}

/// A digest of the records, used when the dataset was not built from a file.
fn samples_digest(samples: &[K2Sample]) -> String {
    let mut bytes: Vec<u8> = Vec::new();
    bytes.extend_from_slice(&(samples.len() as u64).to_le_bytes());
    for s in samples {
        bytes.push(s.n as u8);
        bytes.push(s.src as u8);
        bytes.push(s.dst as u8);
        bytes.push(s.label as u8);
        let d: u16 = match s.dist {
            Some(v) => v as u16,
            None => 0xffff,
        };
        bytes.extend_from_slice(&d.to_le_bytes());
        for u in 0..s.n {
            let row = if u < s.adj.len() { s.adj[u] } else { 0 };
            bytes.extend_from_slice(&row.to_le_bytes());
        }
    }
    super::provenance::content_digest(&bytes)
}

impl Dataset for K2GraphDataset {
    fn len(&self) -> usize {
        self.samples.len()
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let s = self.raw(index)?;
        let features = encode_sample(s)?;
        if features.len() != K2_ENCODED_LEN {
            return Err(Error::Format(format!(
                "record {index}: encoded to {} floats, expected {K2_ENCODED_LEN}",
                features.len()
            )));
        }
        let target = Target::class(s.label as usize, K2_NUM_CLASSES)?;
        Sample::new(index, self.split, Input::Features(features), target)
    }

    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity {
            name: self.name.clone(),
            format_version: 1,
            items: self.samples.len(),
            fingerprint: self.fingerprint.clone(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn preprocessing(&self) -> PreprocessConfig {
        PreprocessConfig { name: "k2_identity_slot_map".to_string(), version: 1 }
    }

    fn generator_version(&self) -> String {
        "k2d1/v1".to_string()
    }
}
