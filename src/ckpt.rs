//! Checkpoint file format (`last.bin`): weights, AdamW moments, the EMA shadow and the
//! sampler's RNG state.
//!
//! Layout (`FFHQCHK2`): magic, step (u32), rng state (u64), tensor count (u32), then four
//! tensor sets (weights, m, v, ema) one after the other, each tensor as `len (u32)` +
//! `f32` LE values. `FFHQCHK1` (no rng) is still read, with the rng reported as 0.
//!
//! Writes go to `<path>.tmp` and are renamed over the target, so an interrupted save
//! cannot leave a half-written checkpoint.

use std::fs;
use std::io::Read;

fn write_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn read_u32(buf: &[u8], p: &mut usize) -> Result<u32, String> {
    if *p + 4 > buf.len() {
        return Err("checkpoint is truncated".to_string());
    }
    let v = u32::from_le_bytes([buf[*p], buf[*p + 1], buf[*p + 2], buf[*p + 3]]);
    *p += 4;
    Ok(v)
}

fn read_tensor(buf: &[u8], p: &mut usize) -> Result<Vec<f32>, String> {
    let n = read_u32(buf, p)? as usize;
    if *p + n * 4 > buf.len() {
        return Err("checkpoint is truncated".to_string());
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = &buf[*p + i * 4..*p + i * 4 + 4];
        out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
    }
    *p += n * 4;
    Ok(out)
}

/// Write a checkpoint with the weights, AdamW moments, the EMA shadow and the sampler's
/// RNG state. Written to `<path>.tmp` and renamed, so an interrupted save is harmless.
pub fn save(
    path: &str,
    step: usize,
    rng: u64,
    weights: &[Vec<f32>],
    m: &[Vec<f32>],
    v: &[Vec<f32>],
    ema: &[Vec<f32>],
) -> Result<(), String> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"FFHQCHK2");
    write_u32(&mut buf, step as u32);
    buf.extend_from_slice(&rng.to_le_bytes());
    write_u32(&mut buf, weights.len() as u32);
    for set in [weights, m, v, ema] {
        for t in set {
            write_u32(&mut buf, t.len() as u32);
            for x in t {
                buf.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, &buf).map_err(|e| format!("write {tmp}: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {tmp} -> {path}: {e}"))
}

/// Read a checkpoint: `(step, rng, weights, m, v, ema)`.
#[allow(clippy::type_complexity)]
pub fn load(
    path: &str,
) -> Result<
    (
        usize,
        u64,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
        Vec<Vec<f32>>,
    ),
    String,
> {
    let mut buf = Vec::new();
    fs::File::open(path)
        .map_err(|e| format!("open {path}: {e}"))?
        .read_to_end(&mut buf)
        .map_err(|e| format!("read {path}: {e}"))?;
    let v2 = buf.len() >= 16 && &buf[0..8] == b"FFHQCHK2";
    let v1 = buf.len() >= 16 && &buf[0..8] == b"FFHQCHK1";
    if !v1 && !v2 {
        return Err(format!("{path}: not a checkpoint"));
    }
    let mut p = 8usize;
    let step = read_u32(&buf, &mut p)? as usize;
    let rng = if v2 {
        if p + 8 > buf.len() {
            return Err("checkpoint is truncated".to_string());
        }
        let v = u64::from_le_bytes([
            buf[p],
            buf[p + 1],
            buf[p + 2],
            buf[p + 3],
            buf[p + 4],
            buf[p + 5],
            buf[p + 6],
            buf[p + 7],
        ]);
        p += 8;
        v
    } else {
        0
    };
    let n_tensors = read_u32(&buf, &mut p)? as usize;
    let mut sets = Vec::new();
    for _ in 0..4 {
        let mut set = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            set.push(read_tensor(&buf, &mut p)?);
        }
        sets.push(set);
    }
    let mut it = sets.into_iter();
    let weights = it.next().unwrap();
    let m = it.next().unwrap();
    let v = it.next().unwrap();
    let ema = it.next().unwrap();
    Ok((step, rng, weights, m, v, ema))
}
