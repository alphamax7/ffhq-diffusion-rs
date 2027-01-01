//! L8 — versioned checkpoints and state-dict serialization (F10).
//!
//! | file | contents |
//! | --- | --- |
//! | `format.rs` | the `MICROCHK` envelope: magic, version, sections, endian policy, CRC-32 |
//! | `state_dict.rs` | `StateDict`, `TensorEntry` — named tensors with shape and dtype metadata |
//! | `load.rs` | `DeviceMap`, `LoadOptions`, `LoadReport` — strict and partial loads |
//! | `io.rs` | atomic write (temporary file + rename) and read |
//! | `training.rs` | `TrainingState` — the scalar side: step/epoch, optimizer, RNG, data cursor |
//! | `legacy.rs` | the `FFHQCHK1` / `FFHQCHK2` adapter and the migration path |
//!
//! ## What a checkpoint is
//!
//! A [`Checkpoint`] is three separate things, and they stay separate in the file:
//!
//! * **metadata** — scalars: the optimizer step and learning rate, the trainer's epoch,
//!   global step and best epoch, the RNG state, the data cursor and the run seed
//!   ([`TrainingState`] writes and reads them, under documented keys);
//! * **config** — the model configuration as `key=value` text, never mixed in with the
//!   learned tensors;
//! * **state** — a [`StateDict`]: every learned tensor under its stable name, with its
//!   dtype and shape, including the optimizer moments (`optimizer.m.<name>`,
//!   `optimizer.v.<name>`) and an EMA shadow (`ema.<name>`) when a run has them.
//!
//! The learning-rate schedule is not state: `optim::sched` schedules are pure functions
//! of the step index, so a resumed run recomputes them; a descriptor string is stored
//! only so a resume can check it is the same schedule.
//!
//! ## What this layer is not
//!
//! * **No device path.** Every framework parameter is a host tensor (F04/F06), so a
//!   load materializes `cpu` tensors. [`DeviceMap`] is explicit about that: mapping a
//!   tensor to `cuda` is a clear `Unsupported` error, never a silent fallback. A file
//!   never contains a pointer, an address or a device handle — the only device
//!   information it can carry is a name a caller put in the metadata.
//! * **No migration of the legacy binaries.** `src/ckpt.rs`, `src/llm_model.rs`
//!   (`LLMCKPT3`) and `src/bin/k2.rs` (`K2W1`) keep their readers exactly as they were;
//!   the diffusion format is additionally readable here through
//!   [`legacy::parse_ffhq`], with a byte-for-byte parity test and a migration function.
//! * **No autograd graph, no pickled code, no tensors of unknown dtype.** Only `f32`.
//! * **No partial write.** A save is one atomic rename; an interrupted save leaves the
//!   previous checkpoint intact (see [`io`]).
//!
//! The contract, the byte layout and the key names are written down in
//! `docs/CHECKPOINT_FORMAT.md`.
//!
//! This layer imports `crate::core`, `crate::tensor` and `crate::nn` only
//! (`tests/checkpoint.rs::checkpoint_source_rules`), holds no global or thread-local
//! state, reads no environment variable, names no CUDA symbol and has no panicking call.

pub mod format;
pub mod io;
pub mod legacy;
pub mod load;
pub mod state_dict;
pub mod training;

use crate::core::{Error, Result};
use crate::nn::Module;

pub use format::{crc32, decode, encode, MAGIC, VERSION};
pub use io::{read_bytes, tmp_path, write_atomic};
pub use load::{
    load_state_dict, load_state_dict_partial, DeviceMap, LoadOptions, LoadReport,
};
pub use state_dict::{validate_name, StateDict, TensorEntry};
pub use training::TrainingState;

/// A complete checkpoint document: scalars, model config and named tensors.
#[derive(Clone, Debug, PartialEq)]
pub struct Checkpoint {
    /// The envelope version this document was read from or will be written as.
    pub format_version: u32,
    /// Scalar metadata (`optimizer.step`, `rng.state`, …), in insertion order.
    pub metadata: Vec<(String, String)>,
    /// The model configuration, kept apart from the learned tensors.
    pub config: Vec<(String, String)>,
    /// The learned tensors, keyed by stable name.
    pub state: StateDict,
}

impl Checkpoint {
    /// An empty checkpoint in the current format version.
    pub fn new() -> Checkpoint {
        Checkpoint {
            format_version: VERSION,
            metadata: Vec::new(),
            config: Vec::new(),
            state: StateDict::new(),
        }
    }

    /// Set (or replace) a metadata scalar.
    pub fn set_metadata(&mut self, key: &str, value: &str) {
        set_pair(&mut self.metadata, key, value);
    }

    /// The metadata value for `key`, if present.
    pub fn metadata_value(&self, key: &str) -> Option<&str> {
        get_pair(&self.metadata, key)
    }

    /// Set (or replace) a model-config entry.
    pub fn set_config(&mut self, key: &str, value: &str) {
        set_pair(&mut self.config, key, value);
    }

    /// The config value for `key`, if present.
    pub fn config_value(&self, key: &str) -> Option<&str> {
        get_pair(&self.config, key)
    }

    /// Builder form of [`Checkpoint::set_config`].
    pub fn with_config(mut self, key: &str, value: &str) -> Checkpoint {
        self.set_config(key, value);
        self
    }

    /// Serialize to the `MICROCHK` envelope.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        encode(self)
    }

    /// Parse the `MICROCHK` envelope (a legacy `FFHQCHK` file is refused with the
    /// migration hint).
    pub fn from_bytes(bytes: &[u8]) -> Result<Checkpoint> {
        decode(bytes)
    }

    /// Write the checkpoint atomically to `path` (temporary file + rename).
    pub fn write_to(&self, path: &str) -> Result<()> {
        write_atomic(path, &self.to_bytes()?)
    }

    /// Read a checkpoint from `path`.
    pub fn read_from(path: &str) -> Result<Checkpoint> {
        Checkpoint::from_bytes(&read_bytes(path)?)
    }

    /// A checkpoint holding a module's named state and nothing else.
    pub fn from_module(root: &dyn Module) -> Result<Checkpoint> {
        let mut ckpt = Checkpoint::new();
        ckpt.state = StateDict::from_module(root)?;
        Ok(ckpt)
    }

    /// Load this checkpoint's tensors into a module tree, with the given options.
    pub fn load_state_into(
        &self,
        root: &dyn Module,
        options: &LoadOptions,
    ) -> Result<LoadReport> {
        load_state_dict(root, &self.state, options)
    }

    /// The tensors of this checkpoint, without the scalars.
    pub fn state_dict(&self) -> &StateDict {
        &self.state
    }
}

impl Default for Checkpoint {
    fn default() -> Checkpoint {
        Checkpoint::new()
    }
}

fn set_pair(pairs: &mut Vec<(String, String)>, key: &str, value: &str) {
    if let Some(slot) = pairs.iter_mut().find(|(k, _)| k == key) {
        slot.1 = value.to_string();
    } else {
        pairs.push((key.to_string(), value.to_string()));
    }
}

fn get_pair<'a>(pairs: &'a [(String, String)], key: &str) -> Option<&'a str> {
    pairs
        .iter()
        .find(|(k, _)| k == key)
        .map(|(_, v)| v.as_str())
}

/// Write a checkpoint to `path` atomically.
pub fn save(checkpoint: &Checkpoint, path: &str) -> Result<()> {
    checkpoint.write_to(path)
}

/// Read a checkpoint from `path`.
pub fn load(path: &str) -> Result<Checkpoint> {
    Checkpoint::read_from(path)
}

/// Check that a `format_version` on a document is one this build writes.
pub fn check_version(checkpoint: &Checkpoint) -> Result<()> {
    if checkpoint.format_version != VERSION {
        return Err(Error::Format(format!(
            "checkpoint document declares format version {}, this build writes {VERSION}",
            checkpoint.format_version
        )));
    }
    Ok(())
}
