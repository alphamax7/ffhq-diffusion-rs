//! FFHQ-64 binary dataset reader (no image codecs needed).
//!
//! File layout, written by `tools/export_bin.py`:
//!
//! ```text
//! magic   "FFHQ64B\0"   (8 bytes)
//! u32     version = 1
//! u32     count
//! u32     h, w, c
//! count * h * w * c bytes of uint8 RGB, row-major, HWC
//! ```
//!
//! ## Framework data layer (F08)
//!
//! This file is the root of the `data` module (layer L7'). The legacy reader below is
//! unchanged and keeps its path. The F08 abstractions live in the submodules:
//!
//! - [`dataset`] — the `Dataset` trait, `Sample`, `Input`, the typed `Target`, `Split`
//! - [`sampler`] — the splitmix64 RNG, `Sequential` and the seeded `Shuffled` sampler
//! - [`batch`] — `Batch` and its tensor views
//! - [`dataloader`] — `DataLoader`: batching, `drop_last`, cursor resume
//! - [`provenance`] — dataset identity, `SplitPlan`, `DataProvenance`, content digests
//! - [`token`] — token-sequence dataset (in memory and file-backed `TOKD1` streaming)
//! - [`structured`] — supervised structured examples
//! - [`k2_adapters`] — the K2 graph adapter and its migration plan
//! - [`ffhq_adapter`] — the FFHQ image adapter and its migration plan
//!
//! See `docs/DATA_CONTRACT.md`.

pub mod batch;
pub mod dataloader;
pub mod dataset;
pub mod ffhq_adapter;
pub mod k2_adapters;
pub mod provenance;
pub mod sampler;
pub mod structured;
pub mod token;

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

const MAGIC: &[u8; 8] = b"FFHQ64B\0";
const HEADER: usize = 8 + 4 * 5;

pub struct Dataset {
    file: File,
    pub count: usize,
    pub h: usize,
    pub w: usize,
    pub c: usize,
}

impl Dataset {
    pub fn open(path: &str) -> Result<Dataset, String> {
        let mut file = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut head = [0u8; HEADER];
        file.read_exact(&mut head).map_err(|e| format!("read header of {path}: {e}"))?;
        if &head[0..8] != MAGIC {
            return Err(format!(
                "{path}: not an FFHQ64 binary (run tools/export_bin.py on your image folder)"
            ));
        }
        let u = |o: usize| -> usize {
            u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]]) as usize
        };
        let version = u(8);
        if version != 1 {
            return Err(format!("{path}: unsupported version {version}"));
        }
        let (count, h, w, c) = (u(12), u(16), u(20), u(24));
        if count == 0 || h == 0 || w == 0 || c != 3 {
            return Err(format!("{path}: bad header count={count} h={h} w={w} c={c}"));
        }
        Ok(Dataset { file, count, h, w, c })
    }

    /// One image as CHW floats in [-1, 1] (same normalisation as the Python loader).
    pub fn get(&mut self, idx: usize) -> Result<Vec<f32>, String> {
        if idx >= self.count {
            return Err(format!("image {idx} out of range (dataset has {})", self.count));
        }
        let hw = self.h * self.w;
        let n = hw * self.c;
        let off = (HEADER + idx * n) as u64;
        self.file
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek to image {idx}: {e}"))?;
        let mut buf = vec![0u8; n];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read image {idx}: {e}"))?;
        let mut out = vec![0f32; n];
        for i in 0..hw {
            for ch in 0..self.c {
                out[ch * hw + i] = buf[i * self.c + ch] as f32 / 127.5 - 1.0;
            }
        }
        Ok(out)
    }
}
