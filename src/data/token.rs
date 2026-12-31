//! L7' — token-sequence dataset, in memory and file-backed (streaming).
//!
//! Each record is a token id sequence; the sample is a next-token example: the input is
//! `tokens[..n-1]` and the target is `Target::NextToken(tokens[1..])`, so input and
//! target are aligned by construction (the shift is one position) and the dataset cannot
//! return a mismatched pair.
//!
//! ## File format `TOKD1` (little endian)
//!
//! ```text
//! magic     "TOKD1\0\0\0"   (8 bytes)
//! u32       version = 1
//! u32       count
//! u32       max_len         (tokens per record, > 0)
//! u32       reserved = 0
//! count records, each 4 + 4 * max_len bytes:
//!   u32     len             (1 <= len <= max_len)
//!   u32 x max_len           token ids, the first `len` meaningful, the rest 0
//! ```
//!
//! Records are fixed size, so `get(i)` seeks directly to `24 + i * (4 + 4*max_len)` and
//! reads one record: a corpus of any size is served in bounded memory (one record at a
//! time). A record whose `len` is 0 or exceeds `max_len`, a bad magic and a wrong version
//! are `Error::Format`; a short file is `Error::Format` at open.
//!
//! See `docs/DATA_CONTRACT.md` §7.

use std::cell::RefCell;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};

use crate::core::{Error, Result};

use super::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target,
};
use super::provenance::{content_digest, file_digest, PreprocessConfig};

/// The magic of a token-sequence file.
pub const TOKEN_MAGIC: &[u8; 8] = b"TOKD1\0\0\0";
/// The `TOKD1` format version.
pub const TOKEN_FORMAT_VERSION: u32 = 1;
/// The header size of a token-sequence file.
pub const TOKEN_HEADER: usize = 24;
/// The largest accepted `max_len` (guards against a corrupt header asking for gigabytes).
pub const TOKEN_MAX_LEN: usize = 1 << 20;

/// Write token sequences to a `TOKD1` file. `max_len` must be at least the longest
/// sequence; a shorter one is `Error::Shape`.
pub fn write_token_file(path: &str, sequences: &[Vec<u32>], max_len: usize) -> Result<()> {
    if max_len == 0 || max_len > TOKEN_MAX_LEN {
        return Err(Error::Shape(format!(
            "max_len {max_len} is outside 1..={TOKEN_MAX_LEN}"
        )));
    }
    if sequences.is_empty() {
        return Err(Error::Shape("cannot write an empty token file".into()));
    }
    for (i, s) in sequences.iter().enumerate() {
        if s.is_empty() {
            return Err(Error::Shape(format!("sequence {i} is empty")));
        }
        if s.len() > max_len {
            return Err(Error::Shape(format!(
                "sequence {i} has {} tokens, max_len is {max_len}",
                s.len()
            )));
        }
    }
    let rec = 4 + 4 * max_len;
    let mut buf: Vec<u8> = Vec::with_capacity(TOKEN_HEADER + sequences.len() * rec);
    buf.extend_from_slice(TOKEN_MAGIC);
    buf.extend_from_slice(&TOKEN_FORMAT_VERSION.to_le_bytes());
    buf.extend_from_slice(&(sequences.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(max_len as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    for s in sequences {
        buf.extend_from_slice(&(s.len() as u32).to_le_bytes());
        for i in 0..max_len {
            let t = if i < s.len() { s[i] } else { 0 };
            buf.extend_from_slice(&t.to_le_bytes());
        }
    }
    fs::write(path, &buf).map_err(|e| Error::Io(format!("write {path}: {e}")))
}

/// A read-only, seek-per-record handle on a `TOKD1` file.
#[derive(Debug)]
pub struct TokenFile {
    path: String,
    file: RefCell<File>,
    count: usize,
    max_len: usize,
}

impl TokenFile {
    /// Open a `TOKD1` file and validate its header and length.
    pub fn open(path: &str) -> Result<TokenFile> {
        let mut file = File::open(path).map_err(|e| Error::Io(format!("open {path}: {e}")))?;
        let mut head = [0u8; TOKEN_HEADER];
        file.read_exact(&mut head)
            .map_err(|e| Error::Format(format!("{path}: short header: {e}")))?;
        if &head[0..8] != TOKEN_MAGIC {
            return Err(Error::Format(format!("{path}: not a TOKD1 token file")));
        }
        let u = |o: usize| -> u32 {
            u32::from_le_bytes([head[o], head[o + 1], head[o + 2], head[o + 3]])
        };
        let version = u(8);
        if version != TOKEN_FORMAT_VERSION {
            return Err(Error::Format(format!(
                "{path}: unsupported TOKD1 version {version}"
            )));
        }
        let count = u(12) as usize;
        let max_len = u(16) as usize;
        if count == 0 {
            return Err(Error::Format(format!("{path}: count is 0")));
        }
        if max_len == 0 || max_len > TOKEN_MAX_LEN {
            return Err(Error::Format(format!(
                "{path}: max_len {max_len} is outside 1..={TOKEN_MAX_LEN}"
            )));
        }
        let rec = 4 + 4 * max_len;
        let need = TOKEN_HEADER + count.saturating_mul(rec);
        let have = fs::metadata(path)
            .map_err(|e| Error::Io(format!("stat {path}: {e}")))?
            .len() as usize;
        if have < need {
            return Err(Error::Format(format!(
                "{path}: truncated, {have} bytes for {count} records of {rec} bytes"
            )));
        }
        Ok(TokenFile { path: path.to_string(), file: RefCell::new(file), count, max_len })
    }

    /// The number of records.
    pub fn count(&self) -> usize {
        self.count
    }

    /// The record width in tokens.
    pub fn max_len(&self) -> usize {
        self.max_len
    }

    /// The path the file was opened from.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Read record `index`. A corrupt record is `Error::Format`.
    pub fn read_record(&self, index: usize) -> Result<Vec<u32>> {
        if index >= self.count {
            return Err(index_out_of_range(index, self.count));
        }
        let rec = 4 + 4 * self.max_len;
        let off = (TOKEN_HEADER + index * rec) as u64;
        let mut buf = vec![0u8; rec];
        {
            let mut file = self
                .file
                .try_borrow_mut()
                .map_err(|_| Error::State("token file is already borrowed".into()))?;
            file.seek(SeekFrom::Start(off))
                .map_err(|e| Error::Io(format!("seek to record {index}: {e}")))?;
            file.read_exact(&mut buf)
                .map_err(|e| Error::Format(format!("read record {index}: {e}")))?;
        }
        let len = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as usize;
        if len == 0 || len > self.max_len {
            return Err(Error::Format(format!(
                "record {index}: length {len} is outside 1..={}",
                self.max_len
            )));
        }
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let p = 4 + 4 * i;
            out.push(u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]));
        }
        Ok(out)
    }
}

#[derive(Debug)]
enum Source {
    Memory(Vec<Vec<u32>>),
    File(TokenFile),
}

/// A next-token dataset over token sequences, in memory or streamed from a `TOKD1` file.
#[derive(Debug)]
pub struct TokenSequenceDataset {
    name: String,
    split: Split,
    source: Source,
    fingerprint: String,
}

impl TokenSequenceDataset {
    /// A dataset over in-memory sequences. Every sequence must have at least 2 tokens
    /// (a next-token example needs an input and a target).
    pub fn from_sequences(
        name: &str,
        split: Split,
        sequences: Vec<Vec<u32>>,
    ) -> Result<TokenSequenceDataset> {
        if sequences.is_empty() {
            return Err(Error::Shape("token dataset has no sequences".into()));
        }
        let max_len = sequences.iter().map(|s| s.len()).max().unwrap_or(0);
        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(&(sequences.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(max_len as u64).to_le_bytes());
        for (i, s) in sequences.iter().enumerate() {
            if s.len() < 2 {
                return Err(Error::Format(format!(
                    "sequence {i} has {} tokens; a next-token example needs at least 2",
                    s.len()
                )));
            }
            bytes.extend_from_slice(&(s.len() as u32).to_le_bytes());
            for t in s {
                bytes.extend_from_slice(&t.to_le_bytes());
            }
        }
        let fingerprint = content_digest(&bytes);
        Ok(TokenSequenceDataset {
            name: name.to_string(),
            split,
            source: Source::Memory(sequences),
            fingerprint,
        })
    }

    /// A dataset streamed from a `TOKD1` file. Nothing but the header is read at open;
    /// each `get` reads exactly one record.
    pub fn open_file(name: &str, split: Split, path: &str) -> Result<TokenSequenceDataset> {
        let file = TokenFile::open(path)?;
        let fingerprint = file_digest(path)?;
        Ok(TokenSequenceDataset {
            name: name.to_string(),
            split,
            source: Source::File(file),
            fingerprint,
        })
    }

    /// The raw token sequence at `index` (before the next-token shift).
    pub fn sequence(&self, index: usize) -> Result<Vec<u32>> {
        match &self.source {
            Source::Memory(v) => match v.get(index) {
                Some(s) => Ok(s.clone()),
                None => Err(index_out_of_range(index, v.len())),
            },
            Source::File(f) => f.read_record(index),
        }
    }
}

impl Dataset for TokenSequenceDataset {
    fn len(&self) -> usize {
        match &self.source {
            Source::Memory(v) => v.len(),
            Source::File(f) => f.count(),
        }
    }

    fn get(&self, index: usize) -> Result<Sample> {
        let tokens = self.sequence(index)?;
        if tokens.len() < 2 {
            return Err(Error::Format(format!(
                "record {index} has {} tokens; a next-token example needs at least 2",
                tokens.len()
            )));
        }
        let n = tokens.len();
        let input = Input::Tokens(tokens[..n - 1].to_vec());
        let target = Target::NextToken(tokens[1..].to_vec());
        Sample::new(index, self.split, input, target)
    }

    fn identity(&self) -> DatasetIdentity {
        let items = self.len();
        DatasetIdentity {
            name: self.name.clone(),
            format_version: TOKEN_FORMAT_VERSION,
            items,
            fingerprint: self.fingerprint.clone(),
        }
    }

    fn split(&self) -> Split {
        self.split
    }

    fn preprocessing(&self) -> PreprocessConfig {
        PreprocessConfig { name: "token_ids".to_string(), version: 1 }
    }

    fn generator_version(&self) -> String {
        format!("tokd1/v{TOKEN_FORMAT_VERSION}")
    }
}
