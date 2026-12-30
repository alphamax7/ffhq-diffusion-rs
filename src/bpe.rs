//! Byte-level BPE vocabulary written by `tools/bpe.py` (`vocab.bin` / `merges.bin`).
//!
//! The trainer reads a pre-tokenized u32 corpus (`tools/bpe.py encode`) — it never encodes
//! text itself. This module is for the prompts and the printed samples: `encode` merges
//! the lowest-rank adjacent pair of a short string, `decode` turns ids back into bytes.

use std::collections::HashMap;
use std::fs;

pub struct Bpe {
    /// token id -> bytes (ids 0..255 are the single bytes, then the merges)
    pub vocab: Vec<Vec<u8>>,
    /// (a, b) -> merged id (256 + rank)
    pub ranks: HashMap<(u32, u32), u32>,
}

fn u32_at(buf: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
}

impl Bpe {
    /// Load `<dir>/vocab.bin` and `<dir>/merges.bin`.
    pub fn load(dir: &str) -> Result<Bpe, String> {
        let vp = format!("{dir}/vocab.bin");
        let vbuf = fs::read(&vp).map_err(|e| format!("load {vp}: {e}"))?;
        if vbuf.len() < 9 || &vbuf[0..5] != b"BPEV1" {
            return Err(format!("{vp}: bad magic (expected BPEV1)"));
        }
        let n = u32_at(&vbuf, 5) as usize;
        let mut p = 9usize;
        let mut vocab = Vec::with_capacity(n);
        for _ in 0..n {
            if p + 4 > vbuf.len() {
                return Err(format!("{vp}: truncated"));
            }
            let l = u32_at(&vbuf, p) as usize;
            p += 4;
            if p + l > vbuf.len() {
                return Err(format!("{vp}: truncated"));
            }
            vocab.push(vbuf[p..p + l].to_vec());
            p += l;
        }

        let mp = format!("{dir}/merges.bin");
        let mbuf = fs::read(&mp).map_err(|e| format!("load {mp}: {e}"))?;
        if mbuf.len() < 9 || &mbuf[0..5] != b"BPEM1" {
            return Err(format!("{mp}: bad magic (expected BPEM1)"));
        }
        let m = u32_at(&mbuf, 5) as usize;
        if mbuf.len() < 9 + m * 8 {
            return Err(format!("{mp}: truncated"));
        }
        let mut ranks = HashMap::with_capacity(m);
        for i in 0..m {
            let o = 9 + i * 8;
            ranks.insert((u32_at(&mbuf, o), u32_at(&mbuf, o + 4)), 256 + i as u32);
        }
        Ok(Bpe { vocab, ranks })
    }

    /// Encode text: start from its bytes, then repeatedly merge the lowest-rank adjacent
    /// pair until no pair has a rank. `tools/bpe.py encode` pre-tokenizes first, so this
    /// agrees with it except where a learned pair happens to straddle a word boundary —
    /// fine for a prompt (the corpus is tokenized by the Python tool, not here).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut parts: Vec<u32> = text.bytes().map(|b| b as u32).collect();
        while parts.len() > 1 {
            let mut best: Option<((u32, u32), u32)> = None;
            for w in parts.windows(2) {
                if let Some(&id) = self.ranks.get(&(w[0], w[1])) {
                    if best.map_or(true, |(_, r)| id < r) {
                        best = Some(((w[0], w[1]), id));
                    }
                }
            }
            let Some(((a, b), id)) = best else { break };
            let mut out = Vec::with_capacity(parts.len());
            let mut i = 0;
            while i < parts.len() {
                if i + 1 < parts.len() && parts[i] == a && parts[i + 1] == b {
                    out.push(id);
                    i += 2;
                } else {
                    out.push(parts[i]);
                    i += 1;
                }
            }
            parts = out;
        }
        parts
    }

    /// Token ids back to bytes.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        let mut out = Vec::new();
        for &i in ids {
            if let Some(b) = self.vocab.get(i as usize) {
                out.extend_from_slice(b);
            }
        }
        out
    }

    /// Number of token ids in the vocabulary.
    pub fn len(&self) -> usize {
        self.vocab.len()
    }

    pub fn is_empty(&self) -> bool {
        self.vocab.is_empty()
    }
}
