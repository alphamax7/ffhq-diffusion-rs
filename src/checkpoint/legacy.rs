//! Legacy checkpoint adapters: the diffusion `FFHQCHK1` / `FFHQCHK2` format.
//!
//! `src/ckpt.rs` has written this format since the diffusion trainer existed, and the
//! binaries (`src/bin/train.rs`, `src/bin/sample.rs`) still read it. The adapter here
//! **does not replace it**: it parses the same bytes into a [`FfhqLegacy`] value, encodes
//! them back byte-for-byte (checked by `tests/checkpoint.rs`, the parity evidence ADR-0003
//! asks for), and converts a legacy file into a [`Checkpoint`] of the new format so an
//! old run can be continued with the framework.
//!
//! The legacy layout has **no names**: it is four parallel sets of positional tensors.
//! Converting therefore needs the names supplied — [`default_ffhq_names`] gives
//! `weight_0, weight_1, …` when the caller has none.
//!
//! | file | magic | layout |
//! | --- | --- | --- |
//! | v1 | `FFHQCHK1` | step u32, n u32, then weights, m, v, ema (n tensors each: len u32 + f32 LE) |
//! | v2 | `FFHQCHK2` | step u32, rng u64, n u32, then the same four sets |
//!
//! The other legacy formats (`LLMCKPT3` in `src/llm_model.rs`, `K2W1` in `src/bin/k2.rs`)
//! keep their own readers untouched; they are not converted here.

use crate::core::{Error, Result, Shape};

use super::state_dict::StateDict;
use super::{io, Checkpoint};

/// Magic of the first diffusion checkpoint layout (no RNG state).
pub const MAGIC_V1: [u8; 8] = *b"FFHQCHK1";
/// Magic of the second diffusion checkpoint layout (with RNG state).
pub const MAGIC_V2: [u8; 8] = *b"FFHQCHK2";

/// The prefix a weight tensor gets in the new format.
pub const WEIGHT_PREFIX: &str = "model.";
/// The prefix an AdamW first moment gets.
pub const MOMENT_M_PREFIX: &str = "optimizer.m.";
/// The prefix an AdamW second moment gets.
pub const MOMENT_V_PREFIX: &str = "optimizer.v.";
/// The prefix an EMA shadow gets.
pub const EMA_PREFIX: &str = "ema.";

/// A legacy diffusion checkpoint, parsed: step, RNG, and the four positional tensor sets.
#[derive(Clone, Debug, PartialEq)]
pub struct FfhqLegacy {
    /// 1 for `FFHQCHK1`, 2 for `FFHQCHK2`.
    pub version: u32,
    /// The completed optimizer step.
    pub step: usize,
    /// The sampler RNG state (0 for v1, which did not store one).
    pub rng: u64,
    /// The weights.
    pub weights: Vec<Vec<f32>>,
    /// The AdamW first moments.
    pub m: Vec<Vec<f32>>,
    /// The AdamW second moments.
    pub v: Vec<Vec<f32>>,
    /// The EMA shadow.
    pub ema: Vec<Vec<f32>>,
}

/// True when `bytes` start with either diffusion magic.
pub fn is_legacy_ffhq(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && (bytes[0..8] == MAGIC_V1 || bytes[0..8] == MAGIC_V2)
}

fn read_u32(buf: &[u8], p: &mut usize) -> Result<u32> {
    if *p + 4 > buf.len() {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint is truncated at byte {} (reading a u32)",
            *p
        )));
    }
    let v = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]);
    *p += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], p: &mut usize) -> Result<u64> {
    if *p + 8 > buf.len() {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint is truncated at byte {} (reading a u64)",
            *p
        )));
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&buf[*p..*p + 8]);
    *p += 8;
    Ok(u64::from_le_bytes(b))
}

fn read_tensor(buf: &[u8], p: &mut usize) -> Result<Vec<f32>> {
    let n = read_u32(buf, p)? as usize;
    let need = n
        .checked_mul(4)
        .ok_or_else(|| Error::Format("legacy FFHQ checkpoint: tensor length overflow".to_string()))?;
    if *p + need > buf.len() {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint is truncated: a tensor of {n} elements needs {need} bytes, \
             {} left",
            buf.len() - *p
        )));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = &buf[*p + i * 4..*p + i * 4 + 4];
        out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    *p += need;
    Ok(out)
}

/// Parse the bytes of an `FFHQCHK1` / `FFHQCHK2` file.
///
/// The parse is strict about truncation and about trailing bytes: the file must be
/// exactly what the legacy writer produces.
pub fn parse_ffhq(bytes: &[u8]) -> Result<FfhqLegacy> {
    if bytes.len() < 8 {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint is truncated: {} bytes",
            bytes.len()
        )));
    }
    let version = if bytes[0..8] == MAGIC_V1 {
        1
    } else if bytes[0..8] == MAGIC_V2 {
        2
    } else {
        return Err(Error::Format(format!(
            "bad legacy magic {:?}; expected FFHQCHK1 or FFHQCHK2",
            String::from_utf8_lossy(&bytes[0..8])
        )));
    };
    let mut p = 8usize;
    let step = read_u32(bytes, &mut p)? as usize;
    let rng = if version == 2 { read_u64(bytes, &mut p)? } else { 0 };
    let n = read_u32(bytes, &mut p)? as usize;
    let mut sets: Vec<Vec<Vec<f32>>> = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut set = Vec::with_capacity(n.min(1024));
        for _ in 0..n {
            set.push(read_tensor(bytes, &mut p)?);
        }
        sets.push(set);
    }
    if p != bytes.len() {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint has {} trailing bytes",
            bytes.len() - p
        )));
    }
    let mut it = sets.into_iter();
    let weights = it.next().unwrap_or_default();
    let m = it.next().unwrap_or_default();
    let v = it.next().unwrap_or_default();
    let ema = it.next().unwrap_or_default();
    Ok(FfhqLegacy { version, step, rng, weights, m, v, ema })
}

/// Encode a legacy checkpoint exactly as `ckpt::save` does (same magic, field order,
/// endianness and tensor order).
pub fn encode_ffhq(legacy: &FfhqLegacy) -> Result<Vec<u8>> {
    let n = legacy.weights.len();
    for (what, set) in [("m", &legacy.m), ("v", &legacy.v), ("ema", &legacy.ema)] {
        if set.len() != n {
            return Err(Error::State(format!(
                "legacy FFHQ checkpoint: {n} weights but {} `{what}` tensors",
                set.len()
            )));
        }
    }
    if legacy.version != 1 && legacy.version != 2 {
        return Err(Error::Format(format!(
            "legacy FFHQ checkpoint: version {} is not 1 or 2",
            legacy.version
        )));
    }
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(if legacy.version == 2 { &MAGIC_V2 } else { &MAGIC_V1 });
    buf.extend_from_slice(&(legacy.step as u32).to_le_bytes());
    if legacy.version == 2 {
        buf.extend_from_slice(&legacy.rng.to_le_bytes());
    }
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    for set in [&legacy.weights, &legacy.m, &legacy.v, &legacy.ema] {
        for t in set {
            buf.extend_from_slice(&(t.len() as u32).to_le_bytes());
            for x in t {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    Ok(buf)
}

/// The names the legacy tensors get when the caller has none: `weight_0, weight_1, …`.
pub fn default_ffhq_names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("weight_{i}")).collect()
}

/// Convert a parsed legacy checkpoint into a new-format [`Checkpoint`].
///
/// `names` supplies one name per weight tensor (the legacy format has none); the four
/// sets become `model.<name>`, `optimizer.m.<name>`, `optimizer.v.<name>` and
/// `ema.<name>`. The step and the RNG state become the `optimizer.step` and `rng.state`
/// metadata keys, so the result can be continued by the framework.
pub fn to_checkpoint(legacy: &FfhqLegacy, names: &[String]) -> Result<Checkpoint> {
    let n = legacy.weights.len();
    if names.len() != n {
        return Err(Error::State(format!(
            "legacy FFHQ checkpoint has {n} weight tensors but {} names were given",
            names.len()
        )));
    }
    let mut ckpt = Checkpoint::new();
    ckpt.set_metadata("legacy.format", if legacy.version == 2 { "FFHQCHK2" } else { "FFHQCHK1" });
    ckpt.set_metadata("legacy.version", &legacy.version.to_string());
    ckpt.set_metadata("legacy.tensor_count", &n.to_string());
    ckpt.set_metadata(super::training::KEY_OPTIMIZER_STEP, &legacy.step.to_string());
    ckpt.set_metadata(super::training::KEY_RNG_STATE, &legacy.rng.to_string());

    let mut state = StateDict::new();
    for (i, name) in names.iter().enumerate() {
        for (prefix, set) in [
            (WEIGHT_PREFIX, &legacy.weights),
            (MOMENT_M_PREFIX, &legacy.m),
            (MOMENT_V_PREFIX, &legacy.v),
            (EMA_PREFIX, &legacy.ema),
        ] {
            let t = set
                .get(i)
                .ok_or_else(|| Error::State(format!("legacy FFHQ checkpoint: set has no tensor {i}")))?;
            state.insert(&format!("{prefix}{name}"), Shape::new(vec![t.len()]), t.clone())?;
        }
    }
    ckpt.state = state;
    Ok(ckpt)
}

/// The inverse of [`to_checkpoint`]: pull the four legacy sets back out of a checkpoint.
///
/// The tensors are taken in the order their names appear, so a checkpoint written by
/// [`to_checkpoint`] converts back to the exact bytes it came from.
pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<FfhqLegacy> {
    let mut weights: Vec<Vec<f32>> = Vec::new();
    let mut m: Vec<Vec<f32>> = Vec::new();
    let mut v: Vec<Vec<f32>> = Vec::new();
    let mut ema: Vec<Vec<f32>> = Vec::new();
    for e in checkpoint.state.entries() {
        let target = if e.name.starts_with(WEIGHT_PREFIX) {
            &mut weights
        } else if e.name.starts_with(MOMENT_M_PREFIX) {
            &mut m
        } else if e.name.starts_with(MOMENT_V_PREFIX) {
            &mut v
        } else if e.name.starts_with(EMA_PREFIX) {
            &mut ema
        } else {
            return Err(Error::State(format!(
                "checkpoint tensor `{}` is not one of the four legacy sets",
                e.name
            )));
        };
        target.push(e.data.clone());
    }
    let version = match checkpoint.metadata_value("legacy.version") {
        Some("1") => 1,
        Some("2") => 2,
        Some(other) => {
            return Err(Error::Format(format!(
                "checkpoint metadata `legacy.version` is `{other}`; expected 1 or 2"
            )))
        }
        None => 2,
    };
    let step = match checkpoint.metadata_value(super::training::KEY_OPTIMIZER_STEP) {
        Some(raw) => raw.parse::<usize>().map_err(|_| {
            Error::Format(format!("checkpoint metadata `optimizer.step` is not a number: `{raw}`"))
        })?,
        None => 0,
    };
    let rng = match checkpoint.metadata_value(super::training::KEY_RNG_STATE) {
        Some(raw) => raw.parse::<u64>().map_err(|_| {
            Error::Format(format!("checkpoint metadata `rng.state` is not a number: `{raw}`"))
        })?,
        None => 0,
    };
    Ok(FfhqLegacy { version, step, rng, weights, m, v, ema })
}

/// Read a legacy file, convert it to the new format and write it to `out_path`.
///
/// This is the migration path for an old diffusion checkpoint; the original file is left
/// untouched. Returns the converted checkpoint.
pub fn migrate_ffhq_file(
    path: &str,
    out_path: &str,
    names: &[String],
) -> Result<Checkpoint> {
    let bytes = io::read_bytes(path)?;
    let legacy = parse_ffhq(&bytes)?;
    let ckpt = to_checkpoint(&legacy, names)?;
    ckpt.write_to(out_path)?;
    Ok(ckpt)
}
