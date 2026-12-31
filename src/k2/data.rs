//! The k2 data interface: the shared graph encoding and the binary dataset file.
//!
//! One token per node, 32 node slots (inactive slots are zero and masked). A node token
//! is a 35-float vector: its 32-bit outgoing adjacency row, the source flag, the target
//! flag, and the active flag. All three models receive the same tensor and mask.

use std::fs;

use super::graph::{Sample, MAX_NODES};

/// Floats per node token: 32 adjacency bits + source + target + active.
pub const FEATURES: usize = MAX_NODES + 3;

/// Encode a sample as `[MAX_NODES, FEATURES]` row-major and a `[MAX_NODES]` active mask.
pub fn encode(s: &Sample) -> (Vec<f32>, Vec<u8>) {
    let mut x = vec![0f32; MAX_NODES * FEATURES];
    let mut mask = vec![0u8; MAX_NODES];
    for i in 0..s.n.min(MAX_NODES) {
        mask[i] = 1;
        for j in 0..MAX_NODES {
            x[i * FEATURES + j] = ((s.adj[i] >> j) & 1) as f32;
        }
        x[i * FEATURES + MAX_NODES] = (i == s.src) as u8 as f32;
        x[i * FEATURES + MAX_NODES + 1] = (i == s.dst) as u8 as f32;
        x[i * FEATURES + MAX_NODES + 2] = 1.0;
    }
    (x, mask)
}

/// Dataset file: `K2D1`, u32 count, u32 slots (32), then per sample
/// `n u8, src u8, dst u8, label u8, dist u16 (0xffff = unreachable), adj u32 x 32`.
pub fn save(path: &str, samples: &[Sample]) -> Result<(), String> {
    let mut buf = Vec::with_capacity(12 + samples.len() * (6 + MAX_NODES * 4));
    buf.extend_from_slice(b"K2D1");
    buf.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(MAX_NODES as u32).to_le_bytes());
    for s in samples {
        buf.push(s.n as u8);
        buf.push(s.src as u8);
        buf.push(s.dst as u8);
        buf.push(s.label as u8);
        let d: u16 = match s.dist {
            Some(v) => v as u16,
            None => 0xffff,
        };
        buf.extend_from_slice(&d.to_le_bytes());
        for i in 0..MAX_NODES {
            let row = if i < s.adj.len() { s.adj[i] } else { 0 };
            buf.extend_from_slice(&row.to_le_bytes());
        }
    }
    let tmp = format!("{path}.tmp");
    fs::write(&tmp, &buf).map_err(|e| format!("write {tmp}: {e}"))?;
    fs::rename(&tmp, path).map_err(|e| format!("rename {tmp} -> {path}: {e}"))
}

pub fn load(path: &str) -> Result<Vec<Sample>, String> {
    let buf = fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
    if buf.len() < 12 || &buf[0..4] != b"K2D1" {
        return Err(format!("{path}: not a k2 dataset"));
    }
    let count = u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    let slots = u32::from_le_bytes([buf[8], buf[9], buf[10], buf[11]]) as usize;
    if slots != MAX_NODES {
        return Err(format!("{path}: {slots} slots, expected {MAX_NODES}"));
    }
    let rec = 6 + MAX_NODES * 4;
    if buf.len() < 12 + count * rec {
        return Err(format!("{path}: truncated"));
    }
    let mut out = Vec::with_capacity(count);
    for k in 0..count {
        let o = 12 + k * rec;
        let n = buf[o] as usize;
        let src = buf[o + 1] as usize;
        let dst = buf[o + 2] as usize;
        let label = buf[o + 3] != 0;
        let d = u16::from_le_bytes([buf[o + 4], buf[o + 5]]);
        let mut adj = Vec::with_capacity(n);
        for i in 0..n {
            let p = o + 6 + i * 4;
            adj.push(u32::from_le_bytes([buf[p], buf[p + 1], buf[p + 2], buf[p + 3]]));
        }
        out.push(Sample {
            n,
            adj,
            src,
            dst,
            label,
            dist: if d == 0xffff { None } else { Some(d as usize) },
        });
    }
    Ok(out)
}
