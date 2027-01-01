//! The versioned `MICROCHK` envelope: magic, version, sections, checksums.
//!
//! ```text
//! offset  size  field
//! 0       8     magic          "MICROCHK"
//! 8       4     version        u32 LE, currently 1
//! 12      4     flags          u32 LE, 0 (a non-zero flag is a format error)
//! 16      4     section_count  u32 LE
//! 20      ...   sections       see below
//! end-4   4     crc32          u32 LE, CRC-32/IEEE over every byte before it
//! ```
//!
//! Every section is `kind u32 | name_len u32 | name | payload_len u32 | payload`.
//!
//! | kind | name | payload |
//! | --- | --- | --- |
//! | 1 | `metadata` | scalar pairs (`count u32`, then `key_len u32, key, value_len u32, value`) |
//! | 2 | `config` | the model configuration, same pair encoding |
//! | 3 | `state` | tensors (`count u32`, then per tensor: name, dtype, rank, dims, crc32, data) |
//!
//! A tensor is `name_len u32, name, dtype u32 (1 = f32), rank u32, dims u32 × rank,
//! crc32 u32 (over its data bytes), numel × f32 LE`.
//!
//! **Endian policy:** every fixed-width field is little-endian; `f32` is written as its
//! IEEE-754 little-endian bit pattern; there is no padding and no alignment requirement,
//! so a file written on one machine reads identically on another. Nothing is stored in
//! native byte order and no pointer, address or device handle is ever serialized — the
//! only device information in a file is the *name* of a device, if a caller records one
//! in the metadata.
//!
//! **Checksums:** a CRC-32/IEEE trailer covers the whole file, and each tensor carries
//! its own CRC-32 over its data bytes, so a corrupted tensor is reported by name.

use super::state_dict::{StateDict, TensorEntry};
use super::Checkpoint;
use crate::core::{DType, Error, Result, Shape};

/// The eight magic bytes that start every checkpoint file.
pub const MAGIC: [u8; 8] = *b"MICROCHK";

/// The format version this build writes and the only one it reads.
pub const VERSION: u32 = 1;

/// Section kind for the scalar metadata (step, epoch, rng, data cursor, …).
pub const SECTION_METADATA: u32 = 1;
/// Section kind for the model configuration (kept apart from the learned tensors).
pub const SECTION_CONFIG: u32 = 2;
/// Section kind for the tensor state dict.
pub const SECTION_STATE: u32 = 3;

/// Length of the checksum trailer in bytes.
pub const TRAILER_LEN: usize = 4;

/// The smallest possible file: header (20) + trailer (4).
pub const MIN_FILE_LEN: usize = 20 + TRAILER_LEN;

const DTYPE_F32: u32 = 1;

/// CRC-32/IEEE (reflected polynomial `0xEDB88320`), the checksum used by the envelope.
///
/// Test vector: `crc32(b"123456789") == 0xCBF43926`.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for b in bytes {
        crc ^= *b as u32;
        for _ in 0..8 {
            let mask = 0u32.wrapping_sub(crc & 1);
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_str(buf: &mut Vec<u8>, s: &str) {
    push_u32(buf, s.len() as u32);
    buf.extend_from_slice(s.as_bytes());
}

/// A bounds-checked little-endian reader over a byte slice.
struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Cursor<'a> {
        Cursor { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8]> {
        if self.remaining() < n {
            return Err(Error::Format(format!(
                "checkpoint is truncated: {what} needs {n} bytes, {} left",
                self.remaining()
            )));
        }
        let out = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }

    fn u32(&mut self, what: &str) -> Result<u32> {
        let b = self.take(4, what)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn string(&mut self, what: &str) -> Result<String> {
        let n = self.u32(what)? as usize;
        let b = self.take(n, what)?;
        String::from_utf8(b.to_vec())
            .map_err(|_| Error::Format(format!("{what} is not valid UTF-8")))
    }
}

fn encode_pairs(pairs: &[(String, String)], what: &str) -> Result<Vec<u8>> {
    let mut sorted: Vec<&(String, String)> = pairs.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for pair in sorted.windows(2) {
        if pair[0].0 == pair[1].0 {
            return Err(Error::State(format!(
                "{what} key `{}` appears more than once",
                pair[0].0
            )));
        }
    }
    for (k, _) in &sorted {
        if k.is_empty() {
            return Err(Error::State(format!("{what} key must not be empty")));
        }
    }
    let mut out = Vec::new();
    push_u32(&mut out, sorted.len() as u32);
    for (k, v) in sorted {
        push_str(&mut out, k);
        push_str(&mut out, v);
    }
    Ok(out)
}

fn encode_tensors(state: &StateDict) -> Result<Vec<u8>> {
    state.validate()?;
    let mut out = Vec::new();
    push_u32(&mut out, state.len() as u32);
    for e in state.entries() {
        push_str(&mut out, &e.name);
        push_u32(&mut out, DTYPE_F32);
        let dims = e.shape.dims();
        push_u32(&mut out, dims.len() as u32);
        for d in dims {
            push_u32(&mut out, *d as u32);
        }
        let mut data = Vec::with_capacity(e.data.len() * 4);
        for x in &e.data {
            data.extend_from_slice(&x.to_le_bytes());
        }
        push_u32(&mut out, crc32(&data));
        out.extend_from_slice(&data);
    }
    Ok(out)
}

fn push_section(buf: &mut Vec<u8>, kind: u32, name: &str, payload: &[u8]) {
    push_u32(buf, kind);
    push_str(buf, name);
    push_u32(buf, payload.len() as u32);
    buf.extend_from_slice(payload);
}

/// Serialize a checkpoint to the `MICROCHK` envelope.
///
/// The bytes are deterministic: the metadata and config pairs are sorted by key, so the
/// same document always produces the same file.
pub fn encode(checkpoint: &Checkpoint) -> Result<Vec<u8>> {
    let metadata = encode_pairs(&checkpoint.metadata, "metadata")?;
    let config = encode_pairs(&checkpoint.config, "config")?;
    let state = encode_tensors(&checkpoint.state)?;

    let mut buf = Vec::new();
    buf.extend_from_slice(&MAGIC);
    push_u32(&mut buf, VERSION);
    push_u32(&mut buf, 0);
    push_u32(&mut buf, 3);
    push_section(&mut buf, SECTION_METADATA, "metadata", &metadata);
    push_section(&mut buf, SECTION_CONFIG, "config", &config);
    push_section(&mut buf, SECTION_STATE, "state", &state);
    let crc = crc32(&buf);
    push_u32(&mut buf, crc);
    Ok(buf)
}

fn decode_pairs(payload: &[u8], what: &str) -> Result<Vec<(String, String)>> {
    let mut c = Cursor::new(payload);
    let n = c.u32(what)? as usize;
    let mut out: Vec<(String, String)> = Vec::with_capacity(n.min(1024));
    for _ in 0..n {
        let k = c.string(what)?;
        let v = c.string(what)?;
        if k.is_empty() {
            return Err(Error::Format(format!("{what} contains an empty key")));
        }
        if out.iter().any(|(pk, _)| *pk == k) {
            return Err(Error::Format(format!(
                "{what} key `{k}` appears more than once"
            )));
        }
        out.push((k, v));
    }
    if c.remaining() != 0 {
        return Err(Error::Format(format!(
            "{what} section has {} trailing bytes",
            c.remaining()
        )));
    }
    Ok(out)
}

fn decode_tensors(payload: &[u8]) -> Result<StateDict> {
    let mut c = Cursor::new(payload);
    let n = c.u32("tensor count")? as usize;
    let mut dict = StateDict::new();
    for _ in 0..n {
        let name = c.string("tensor name")?;
        let dtype_code = c.u32("tensor dtype")?;
        if dtype_code != DTYPE_F32 {
            return Err(Error::Dtype(format!(
                "tensor `{name}`: dtype code {dtype_code} is not supported (1 = f32)"
            )));
        }
        let rank = c.u32("tensor rank")? as usize;
        if rank > 8 {
            return Err(Error::Format(format!(
                "tensor `{name}`: rank {rank} exceeds the supported maximum of 8"
            )));
        }
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            dims.push(c.u32("tensor dimension")? as usize);
        }
        let shape = Shape::new(dims);
        let numel = shape.numel()?;
        let stored_crc = c.u32("tensor checksum")?;
        let need = numel
            .checked_mul(4)
            .ok_or_else(|| Error::Shape(format!("tensor `{name}`: byte count overflow")))?;
        if c.remaining() < need {
            return Err(Error::Format(format!(
                "checkpoint is truncated: tensor `{name}` needs {need} data bytes, {} left",
                c.remaining()
            )));
        }
        let raw = c.take(need, "tensor data")?;
        let computed = crc32(raw);
        if computed != stored_crc {
            return Err(Error::Format(format!(
                "tensor `{name}`: checksum mismatch (stored {stored_crc:#010x}, computed {computed:#010x})"
            )));
        }
        let mut data = Vec::with_capacity(numel);
        for i in 0..numel {
            let b = &raw[i * 4..i * 4 + 4];
            data.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        }
        let entry = TensorEntry::new(&name, shape, data)?;
        if entry.dtype != DType::F32 {
            return Err(Error::Dtype(format!(
                "tensor `{name}`: dtype `{}` is not supported",
                entry.dtype
            )));
        }
        dict.insert_entry(entry)?;
    }
    if c.remaining() != 0 {
        return Err(Error::Format(format!(
            "state section has {} trailing bytes",
            c.remaining()
        )));
    }
    Ok(dict)
}

/// Parse the `MICROCHK` envelope.
///
/// The checks are ordered so the most likely corruption is named first: length, magic,
/// version, flags, whole-file checksum, then each section and each tensor.
pub fn decode(bytes: &[u8]) -> Result<Checkpoint> {
    if bytes.len() >= 8 {
        let head = &bytes[0..8];
        if head == b"FFHQCHK1" || head == b"FFHQCHK2" {
            return Err(Error::Format(format!(
                "this is a legacy {} checkpoint, not a MICROCHK one; convert it with \
                 checkpoint::legacy::migrate_ffhq_file (see docs/CHECKPOINT_FORMAT.md)",
                String::from_utf8_lossy(head)
            )));
        }
    }
    if bytes.len() < MIN_FILE_LEN {
        return Err(Error::Format(format!(
            "checkpoint is truncated: {} bytes, a MICROCHK file needs at least {MIN_FILE_LEN}",
            bytes.len()
        )));
    }
    if bytes[0..8] != MAGIC {
        return Err(Error::Format(format!(
            "bad checkpoint magic {:?}; expected {:?}",
            String::from_utf8_lossy(&bytes[0..8]),
            String::from_utf8_lossy(&MAGIC)
        )));
    }
    let body = &bytes[..bytes.len() - TRAILER_LEN];
    let trailer = &bytes[bytes.len() - TRAILER_LEN..];
    let stored = u32::from_le_bytes([trailer[0], trailer[1], trailer[2], trailer[3]]);
    let computed = crc32(body);
    if stored != computed {
        return Err(Error::Format(format!(
            "checkpoint checksum mismatch (stored {stored:#010x}, computed {computed:#010x}): \
             the file is corrupted or was not written by this format"
        )));
    }

    let mut c = Cursor::new(&body[8..]);
    let version = c.u32("version")?;
    if version != VERSION {
        return Err(Error::Format(format!(
            "unsupported checkpoint version {version}; this build reads version {VERSION}"
        )));
    }
    let flags = c.u32("flags")?;
    if flags != 0 {
        return Err(Error::Format(format!(
            "unsupported checkpoint flags {flags:#010x}; this build understands flags = 0"
        )));
    }
    let count = c.u32("section count")? as usize;
    let mut metadata: Option<Vec<(String, String)>> = None;
    let mut config: Option<Vec<(String, String)>> = None;
    let mut state: Option<StateDict> = None;
    for _ in 0..count {
        let kind = c.u32("section kind")?;
        let name = c.string("section name")?;
        let len = c.u32("section length")? as usize;
        let payload = c.take(len, &format!("section `{name}`"))?;
        match kind {
            SECTION_METADATA => {
                if metadata.is_some() {
                    return Err(Error::Format("checkpoint has two metadata sections".to_string()));
                }
                metadata = Some(decode_pairs(payload, "metadata")?);
            }
            SECTION_CONFIG => {
                if config.is_some() {
                    return Err(Error::Format("checkpoint has two config sections".to_string()));
                }
                config = Some(decode_pairs(payload, "config")?);
            }
            SECTION_STATE => {
                if state.is_some() {
                    return Err(Error::Format("checkpoint has two state sections".to_string()));
                }
                state = Some(decode_tensors(payload)?);
            }
            other => {
                return Err(Error::Format(format!(
                    "unknown section kind {other} (`{name}`): this build reads kinds 1..=3"
                )))
            }
        }
    }
    if c.remaining() != 0 {
        return Err(Error::Format(format!(
            "checkpoint has {} trailing bytes after the last section",
            c.remaining()
        )));
    }
    let metadata =
        metadata.ok_or_else(|| Error::Format("checkpoint has no metadata section".to_string()))?;
    let config =
        config.ok_or_else(|| Error::Format("checkpoint has no config section".to_string()))?;
    let state = state.ok_or_else(|| Error::Format("checkpoint has no state section".to_string()))?;
    Ok(Checkpoint { format_version: VERSION, metadata, config, state })
}
