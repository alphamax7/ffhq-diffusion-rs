//! The k2 data interface: the shared graph encoding and the binary dataset file.
//!
//! One token per node, 32 node slots. A token has 67 features:
//!
//! | indices | meaning |
//! | --- | --- |
//! | `0..31` | outgoing adjacency bits, indexed by destination slot |
//! | `32..63` | one-hot identity of the node owning this row (the token's own slot) |
//! | `64` | source flag |
//! | `65` | target flag |
//! | `66` | active flag |
//!
//! Inactive slots are an all-zero feature row with mask value 0. Active nodes are placed
//! at arbitrary slots through an explicit `node_to_slot` mapping ([`random_slot_map`] makes
//! a reproducible one), and the same mapping is used for the adjacency row ownership, the
//! adjacency destination columns, the identity one-hot, the source and target flags and
//! the active mask.

use std::fs;

use super::graph::{Sample, MAX_NODES};
use crate::unet::Rng;

/// Floats per node token: 32 adjacency bits + 32 identity bits + source + target + active.
pub const FEATURES: usize = MAX_NODES * 2 + 3;
/// Feature index of the source flag.
pub const F_SRC: usize = MAX_NODES * 2;
/// Feature index of the target flag.
pub const F_DST: usize = MAX_NODES * 2 + 1;
/// Feature index of the active flag.
pub const F_ACTIVE: usize = MAX_NODES * 2 + 2;
/// Feature index of the first identity bit (the one-hot spans `F_ID + slot`).
pub const F_ID: usize = MAX_NODES;

/// Node flags per slot: source, target, active.
pub const FLAGS: usize = 3;

/// The graph as the models consume it: per-slot flags `[L, FLAGS]` (source, target,
/// active), the directed adjacency `[L, L]` (`adj[i*L + j] = 1` for edge slot i -> slot j)
/// and the active mask `[L]`.
///
/// This is the input of the permutation-equivariant encoder: the adjacency is a separate
/// pairwise relation tensor, never 32 fixed feature coordinates, so permuting the slots
/// permutes both adjacency axes and the flags together.
#[derive(Clone, Debug)]
pub struct GraphInput {
    pub flags: Vec<f32>,
    pub adj: Vec<f32>,
    pub mask: Vec<u8>,
}

/// Build the model input for a sample with an explicit node -> slot mapping.
pub fn encode_graph(s: &Sample, node_to_slot: &[u32]) -> Result<GraphInput, String> {
    validate_slot_map(node_to_slot, s.n)?;
    let mut flags = vec![0f32; MAX_NODES * FLAGS];
    let mut adj = vec![0f32; MAX_NODES * MAX_NODES];
    let mut mask = vec![0u8; MAX_NODES];
    for u in 0..s.n {
        let slot = node_to_slot[u] as usize;
        mask[slot] = 1;
        flags[slot * FLAGS] = (u == s.src) as u8 as f32;
        flags[slot * FLAGS + 1] = (u == s.dst) as u8 as f32;
        flags[slot * FLAGS + 2] = 1.0;
        let mut m = s.adj[u];
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            adj[slot * MAX_NODES + node_to_slot[v] as usize] = 1.0;
        }
    }
    Ok(GraphInput { flags, adj, mask })
}

/// Validate a node -> slot mapping: one slot per node, distinct, all inside `0..MAX_NODES`.
pub fn validate_slot_map(map: &[u32], n: usize) -> Result<(), String> {
    if map.len() != n {
        return Err(format!("slot map has {} entries for {n} nodes", map.len()));
    }
    if n > MAX_NODES {
        return Err(format!("{n} nodes do not fit in {MAX_NODES} slots"));
    }
    let mut seen = [false; MAX_NODES];
    for (node, &slot) in map.iter().enumerate() {
        if slot as usize >= MAX_NODES {
            return Err(format!(
                "node {node}: slot {slot} is outside 0..{}",
                MAX_NODES - 1
            ));
        }
        if seen[slot as usize] {
            return Err(format!("slot {slot} is assigned to more than one node"));
        }
        seen[slot as usize] = true;
    }
    Ok(())
}

/// A reproducible random node -> slot mapping (a partial permutation of `0..MAX_NODES`).
/// Active nodes can land anywhere in the 32 slots, not only in the first `n`.
pub fn random_slot_map(rng: &mut Rng, n: usize) -> Vec<u32> {
    assert!(n <= MAX_NODES, "n must be <= {MAX_NODES}");
    let mut pool: Vec<u32> = (0..MAX_NODES as u32).collect();
    for i in 0..n {
        let j = i + rng.below(MAX_NODES - i);
        pool.swap(i, j);
    }
    pool[..n].to_vec()
}

/// Encode a sample as `[MAX_NODES, FEATURES]` row-major and a `[MAX_NODES]` active mask,
/// with the given node -> slot mapping (validated; an invalid mapping is an error).
pub fn encode(s: &Sample, node_to_slot: &[u32]) -> Result<(Vec<f32>, Vec<u8>), String> {
    validate_slot_map(node_to_slot, s.n)?;
    let mut x = vec![0f32; MAX_NODES * FEATURES];
    let mut mask = vec![0u8; MAX_NODES];
    for u in 0..s.n {
        let row = node_to_slot[u] as usize;
        let base = row * FEATURES;
        mask[row] = 1;
        x[base + F_ID + row] = 1.0; // identity one-hot: the slot that owns this row
        x[base + F_SRC] = (u == s.src) as u8 as f32;
        x[base + F_DST] = (u == s.dst) as u8 as f32;
        x[base + F_ACTIVE] = 1.0;
        let mut m = s.adj[u];
        while m != 0 {
            let v = m.trailing_zeros() as usize;
            m &= m - 1;
            x[base + node_to_slot[v] as usize] = 1.0; // destination column = its slot
        }
    }
    Ok((x, mask))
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
