//! Byte-level BPE: train, encode and decode, with the same file formats as `tools/bpe.py`
//! (`vocab.bin` = `BPEV1`, `merges.bin` = `BPEM1`).
//!
//! - [`Bpe::train_bpe`] learns `vocab - 256` merges from a text sample
//! - [`Bpe::encode_bytes`] tokenizes a buffer with a per-word cache
//! - [`Bpe::encode`] / [`Bpe::decode`] are the short-prompt helpers `llmsample` uses
//!
//! The trainer itself reads a pre-tokenized u32 corpus (`bpetool encode`); the binaries
//! are `bpetool train` and `bpetool encode`.

use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;

pub struct Bpe {
    /// token id -> bytes (ids 0..255 are the single bytes, then the merges)
    pub vocab: Vec<Vec<u8>>,
    /// pair key `(a << 20) | b` -> merged id (256 + rank)
    pub ranks: HashMap<u64, u32>,
}

fn u32_at(buf: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]])
}

#[inline]
fn pair_key(a: u32, b: u32) -> u64 {
    ((a as u64) << 20) | b as u64
}

/// Byte class for pre-tokenization: 0 letters, 1 digits, 2 punctuation, 3 whitespace.
#[inline]
fn class(b: u8) -> u8 {
    if b.is_ascii_alphabetic() {
        0
    } else if b.is_ascii_digit() {
        1
    } else if b.is_ascii_whitespace() {
        3
    } else {
        2
    }
}

/// Length of the pre-token starting at `s[0]`: the GPT-2 pattern
/// `'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+`.
fn pretoken_len(s: &[u8]) -> usize {
    if s.len() >= 2 && s[0] == b'\'' {
        match s[1] {
            b's' | b't' | b'm' | b'd' => return 2,
            b'r' | b'v' | b'l' => {
                if s.len() >= 3
                    && ((s[1] == b'r' && s[2] == b'e')
                        || (s[1] == b'v' && s[2] == b'e')
                        || (s[1] == b'l' && s[2] == b'l'))
                {
                    return 3;
                }
            }
            _ => {}
        }
    }
    let (off, c) = if s[0] == b' ' && s.len() > 1 && class(s[1]) != 3 {
        (1, class(s[1]))
    } else {
        (0, class(s[0]))
    };
    if c == 3 {
        let mut n = 0;
        while n < s.len() && class(s[n]) == 3 {
            n += 1;
        }
        return n.max(1);
    }
    let mut n = off + 1;
    while n < s.len() && class(s[n]) == c {
        n += 1;
    }
    n
}

/// Call `f` on each pre-token of `data` (zero-copy slices).
pub fn for_each_pretoken<'a>(data: &'a [u8], mut f: impl FnMut(&'a [u8])) {
    let mut i = 0usize;
    while i < data.len() {
        let n = pretoken_len(&data[i..]).max(1).min(data.len() - i);
        f(&data[i..i + n]);
        i += n;
    }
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
            ranks.insert(pair_key(u32_at(&mbuf, o), u32_at(&mbuf, o + 4)), 256 + i as u32);
        }
        Ok(Bpe { vocab, ranks })
    }

    /// Build from a vocabulary and a merge list (ids 0..255 are bytes).
    pub fn from_parts(vocab: Vec<Vec<u8>>, merges: &[(u32, u32)]) -> Bpe {
        let mut ranks = HashMap::with_capacity(merges.len());
        for (i, &(a, b)) in merges.iter().enumerate() {
            ranks.insert(pair_key(a, b), 256 + i as u32);
        }
        Bpe { vocab, ranks }
    }

    /// Write `<dir>/vocab.bin` and `<dir>/merges.bin` (merges sorted by rank = id - 256).
    pub fn save(&self, dir: &str) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {dir}: {e}"))?;
        let mut vbuf = Vec::new();
        vbuf.extend_from_slice(b"BPEV1");
        vbuf.extend_from_slice(&(self.vocab.len() as u32).to_le_bytes());
        for v in &self.vocab {
            vbuf.extend_from_slice(&(v.len() as u32).to_le_bytes());
            vbuf.extend_from_slice(v);
        }
        let vp = format!("{dir}/vocab.bin");
        fs::write(&vp, &vbuf).map_err(|e| format!("write {vp}: {e}"))?;

        let mut merges: Vec<(u32, u32)> = self.ranks.iter().map(|(&k, _)| ((k >> 20) as u32, (k & 0xfffff) as u32)).collect();
        merges.sort_by_key(|&(a, b)| self.ranks[&pair_key(a, b)]);
        let mut mbuf = Vec::new();
        mbuf.extend_from_slice(b"BPEM1");
        mbuf.extend_from_slice(&(merges.len() as u32).to_le_bytes());
        for (a, b) in merges {
            mbuf.extend_from_slice(&a.to_le_bytes());
            mbuf.extend_from_slice(&b.to_le_bytes());
        }
        let mp = format!("{dir}/merges.bin");
        fs::write(&mp, &mbuf).map_err(|e| format!("write {mp}: {e}"))
    }

    /// Rank-greedy merges of one pre-token: the lowest-rank adjacent pair is merged until
    /// no pair has a rank.
    pub fn encode_word(&self, w: &[u8]) -> Vec<u32> {
        let mut parts: Vec<u32> = w.iter().map(|&b| b as u32).collect();
        while parts.len() > 1 {
            let mut best: Option<(u64, u32)> = None;
            for i in 0..parts.len() - 1 {
                let k = pair_key(parts[i], parts[i + 1]);
                if let Some(&id) = self.ranks.get(&k) {
                    if best.map_or(true, |(_, r)| id < r) {
                        best = Some((k, id));
                    }
                }
            }
            let Some((k, id)) = best else { break };
            let a = (k >> 20) as u32;
            let b = (k & 0xfffff) as u32;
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

    /// Encode text: pre-tokenize, then merge each pre-token (no cache — for short prompts).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        for_each_pretoken(text.as_bytes(), |w| out.extend_from_slice(&self.encode_word(w)));
        out
    }

    /// Encode a buffer with a per-word cache: `cache` maps a pre-token to its index in
    /// `table`. Used by `bpetool encode` (the cache is what makes a big corpus fast).
    pub fn encode_bytes(
        &self,
        data: &[u8],
        cache: &mut HashMap<Vec<u8>, u32>,
        table: &mut Vec<Vec<u32>>,
        out: &mut Vec<u32>,
    ) {
        for_each_pretoken(data, |w| match cache.get(w) {
            Some(&idx) => out.extend_from_slice(&table[idx as usize]),
            None => {
                let ids = self.encode_word(w);
                let idx = table.len() as u32;
                table.push(ids.clone());
                cache.insert(w.to_vec(), idx);
                out.extend_from_slice(&ids);
            }
        });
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

    /// Learn `vocab_size - 256` merges from `text` (bytes).
    ///
    /// Incremental pair counts (a merge only re-counts the words that contain the pair,
    /// through a pair -> word-index map) and a lazy max-heap for the argmax, like
    /// `tools/bpe.py`.
    pub fn train_bpe(text: &[u8], vocab_size: usize) -> (Vec<Vec<u8>>, Vec<(u32, u32)>) {
        let n_merges = vocab_size.saturating_sub(256);
        let mut freq: HashMap<Vec<u8>, u64> = HashMap::new();
        for_each_pretoken(text, |w| {
            *freq.entry(w.to_vec()).or_insert(0) += 1;
        });
        let mut words: Vec<Vec<u32>> = Vec::with_capacity(freq.len());
        let mut freqs: Vec<u64> = Vec::with_capacity(freq.len());
        for (w, f) in freq.iter() {
            words.push(w.iter().map(|&b| b as u32).collect());
            freqs.push(*f);
        }
        drop(freq);

        let mut pair_counts: HashMap<u64, i64> = HashMap::new();
        let mut pair_where: HashMap<u64, HashSet<u32>> = HashMap::new();
        for (i, w) in words.iter().enumerate() {
            let f = freqs[i] as i64;
            for j in 0..w.len().saturating_sub(1) {
                let k = pair_key(w[j], w[j + 1]);
                *pair_counts.entry(k).or_insert(0) += f;
                pair_where.entry(k).or_default().insert(i as u32);
            }
        }
        let mut heap: BinaryHeap<(i64, u64)> =
            pair_counts.iter().map(|(&k, &c)| (c, k)).collect();
        let mut merges: Vec<(u32, u32)> = Vec::new();
        let mut touched: Vec<u64> = Vec::new();

        for step in 0..n_merges {
            let mut best: Option<(u64, i64)> = None;
            while let Some((c, k)) = heap.pop() {
                if pair_counts.get(&k) == Some(&c) {
                    best = Some((k, c));
                    break;
                }
            }
            let Some((key, cnt)) = best else { break };
            if cnt < 2 {
                break;
            }
            let a = (key >> 20) as u32;
            let b = (key & 0xfffff) as u32;
            let new_id = 256 + step as u32;
            merges.push((a, b));
            touched.clear();
            let list: Vec<u32> = match pair_where.get(&key) {
                Some(set) => set.iter().copied().collect(),
                None => Vec::new(),
            };
            {
                for i in list {
                    let idx = i as usize;
                    let f = freqs[idx] as i64;
                    {
                        let w = &words[idx];
                        for j in 0..w.len().saturating_sub(1) {
                            let k = pair_key(w[j], w[j + 1]);
                            let c = pair_counts.get(&k).copied().unwrap_or(0) - f;
                            if c <= 0 {
                                pair_counts.remove(&k);
                            } else {
                                pair_counts.insert(k, c);
                            }
                            touched.push(k);
                            let empty = if let Some(s) = pair_where.get_mut(&k) {
                                s.remove(&i);
                                s.is_empty()
                            } else {
                                false
                            };
                            if empty {
                                pair_where.remove(&k);
                            }
                        }
                    }
                    let out = {
                        let w = &words[idx];
                        let mut out: Vec<u32> = Vec::with_capacity(w.len());
                        let mut j = 0;
                        while j < w.len() {
                            if j + 1 < w.len() && w[j] == a && w[j + 1] == b {
                                out.push(new_id);
                                j += 2;
                            } else {
                                out.push(w[j]);
                                j += 1;
                            }
                        }
                        out
                    };
                    for j in 0..out.len().saturating_sub(1) {
                        let k = pair_key(out[j], out[j + 1]);
                        *pair_counts.entry(k).or_insert(0) += f;
                        pair_where.entry(k).or_default().insert(i);
                        touched.push(k);
                    }
                    words[idx] = out;
                }
            }
            pair_counts.remove(&key);
            pair_where.remove(&key);
            for &k in touched.iter() {
                if let Some(&c) = pair_counts.get(&k) {
                    if c > 0 {
                        heap.push((c, k));
                    }
                }
            }
        }

        let mut vocab: Vec<Vec<u8>> = (0..256).map(|i| vec![i as u8]).collect();
        for &(a, b) in merges.iter() {
            let mut v = vocab[a as usize].clone();
            v.extend_from_slice(&vocab[b as usize]);
            vocab.push(v);
        }
        (vocab, merges)
    }
}
