//! Inference-cost accounting for the three K2 models (Cycle 007).
//!
//! Convention (one convention for every model): **1 multiply-accumulate (MAC) = 2 FLOPs**.
//! The counts are analytical dense-operation counts of the matrix/vector products that
//! `src/k2/model.rs` actually executes in one forward pass for one example (batch 1).
//! Excluded from the MAC count (documented, not counted): residual and bias additions,
//! LayerNorm, SiLU, softmax, the key mask, the adjacency sparsity test, the masked mean
//! readout and all memory movement.
//!
//! Derivation from the code:
//! - encoder (`enc_forward`): flags `[L, 3] @ wf [3, d]` -> `L*3*d`; each of `hops`
//!   rounds does the neighbour aggregation `agg_i = sum_j A[i,j] h_j` and two projections
//!   `h @ ws [d, d]` and `agg @ wn [d, d]` -> `2*L*d*d`. The aggregation is counted in its
//!   dense bound `L*L*d`; the executed work is `edges*d` (see [`encoder_edge_macs`]).
//! - attention (`attn_fwd`): `q = xq @ wq` (nq*d*d), `k = kv @ wk` (nk*d*d),
//!   `v = kv @ wv` (nk*d*d), scores `q k^T` (nq*nk*d across all heads), `p @ v` (nq*nk*d),
//!   `attn @ wo` (nq*d*d) -> `2*nq*d*d + 2*nk*d*d + 2*nq*nk*d`.
//! - MLP (`w1` d->ff, `w2` ff->d) over `n` rows: `2*n*d*ff`.
//! - head: `pooled [d] @ dec_w [d]` -> `d`.

use super::model::{Cln0Config, DeepConfig, LoopedConfig};

/// A cost breakdown for one example (batch 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cost {
    /// the shared graph encoder (flags projection + every message-passing round)
    pub encoder: u64,
    /// the architecture-specific part (attention blocks / recurrent cycles / layers)
    pub arch: u64,
    /// the readout + classifier head
    pub head: u64,
    /// encoder + arch + head
    pub total: u64,
    /// 2 x total (1 MAC = 2 FLOPs)
    pub flops: u64,
}

fn make(encoder: u64, arch: u64, head: u64) -> Cost {
    let total = encoder + arch + head;
    Cost {
        encoder,
        arch,
        head,
        total,
        flops: 2 * total,
    }
}

/// Encoder MACs, dense aggregation bound: flags projection + `hops` rounds of
/// (aggregation `L*L*d` + two `L*d*d` projections).
pub fn encoder_macs(slots: usize, d: usize, hops: usize) -> u64 {
    let l = slots as u64;
    let dd = d as u64;
    let h = hops as u64;
    3 * l * dd + h * (l * l * dd + 2 * l * dd * dd)
}

/// Encoder MACs with the aggregation counted as executed: `edges * d` instead of the dense
/// `L*L*d` (the implementation skips absent edges). An optional bound, not the primary
/// convention.
pub fn encoder_edge_macs(slots: usize, d: usize, hops: usize, edges: usize) -> u64 {
    let l = slots as u64;
    let dd = d as u64;
    let h = hops as u64;
    3 * l * dd + h * (edges as u64 * dd + 2 * l * dd * dd)
}

/// One multi-head attention call with `nq` queries, `nk` keys, width `d`.
pub fn attn_macs(nq: usize, nk: usize, d: usize) -> u64 {
    let (nq, nk, d) = (nq as u64, nk as u64, d as u64);
    2 * nq * d * d + 2 * nk * d * d + 2 * nq * nk * d
}

/// One two-layer MLP over `rows` token rows.
pub fn mlp_macs(rows: usize, d: usize, ff: usize) -> u64 {
    2 * rows as u64 * d as u64 * ff as u64
}

/// CLN-0: encoder + latent-init cross-attention + `cycles` x (cross, self, MLP) + head.
pub fn cln0_cost(cfg: &Cln0Config) -> Cost {
    let enc = encoder_macs(cfg.slots, cfg.d, cfg.enc_hops.max(1));
    let ca = attn_macs(cfg.k, cfg.slots, cfg.d);
    let sa = attn_macs(cfg.k, cfg.k, cfg.d);
    let mlp = mlp_macs(cfg.k, cfg.d, cfg.d_ff);
    let arch = ca + cfg.cycles as u64 * (ca + sa + mlp);
    make(enc, arch, cfg.d as u64)
}

/// Looped Transformer: encoder + `cycles` x (self-attention over L tokens + MLP) + head.
pub fn looped_cost(cfg: &LoopedConfig) -> Cost {
    let enc = encoder_macs(cfg.slots, cfg.d, cfg.enc_hops.max(1));
    let blk = attn_macs(cfg.slots, cfg.slots, cfg.d) + mlp_macs(cfg.slots, cfg.d, cfg.d_ff);
    make(enc, cfg.cycles as u64 * blk, cfg.d as u64)
}

/// Deep Transformer: encoder + `layers` x (self-attention over L tokens + MLP) + head.
pub fn deep_cost(cfg: &DeepConfig) -> Cost {
    let enc = encoder_macs(cfg.slots, cfg.d, cfg.enc_hops.max(1));
    let blk = attn_macs(cfg.slots, cfg.slots, cfg.d) + mlp_macs(cfg.slots, cfg.d, cfg.d_ff);
    make(enc, cfg.layers as u64 * blk, cfg.d as u64)
}

/// A matched triple: one configuration per model family whose inference FLOPs per example
/// all lie within `tol` (relative) of `budget`.
#[derive(Clone, Copy, Debug)]
pub struct Matched {
    pub budget: u64,
    pub cln0: Cln0Config,
    pub cln0_cost: Cost,
    pub looped: LoopedConfig,
    pub looped_cost: Cost,
    pub deep: DeepConfig,
    pub deep_cost: Cost,
}

/// Candidate grid used by [`find_matched_triple`] (documented, deterministic).
pub const GRID_D: &[usize] = &[16, 24, 32, 48, 64];
pub const GRID_FF_MULT: &[usize] = &[2, 4];
pub const GRID_HEADS: &[usize] = &[2, 4];
pub const GRID_HOPS: &[usize] = &[2, 4];
pub const GRID_K: &[usize] = &[4, 8, 16];
pub const MAX_CYCLES: usize = 32;
pub const MAX_LAYERS: usize = 16;

fn cln0_candidates() -> Vec<Cln0Config> {
    let mut v = Vec::new();
    for &d in GRID_D {
        for &hm in GRID_FF_MULT {
            for &heads in GRID_HEADS {
                if d % heads != 0 {
                    continue;
                }
                for &hops in GRID_HOPS {
                    for &k in GRID_K {
                        for cycles in 1..=MAX_CYCLES {
                            v.push(Cln0Config {
                                slots: 32,
                                d,
                                k,
                                heads,
                                cycles,
                                d_ff: d * hm,
                                enc_hops: hops,
                            });
                        }
                    }
                }
            }
        }
    }
    v
}

fn looped_candidates() -> Vec<LoopedConfig> {
    let mut v = Vec::new();
    for &d in GRID_D {
        for &hm in GRID_FF_MULT {
            for &heads in GRID_HEADS {
                if d % heads != 0 {
                    continue;
                }
                for &hops in GRID_HOPS {
                    for cycles in 1..=MAX_CYCLES {
                        v.push(LoopedConfig {
                            slots: 32,
                            d,
                            heads,
                            cycles,
                            d_ff: d * hm,
                            enc_hops: hops,
                        });
                    }
                }
            }
        }
    }
    v
}

fn deep_candidates() -> Vec<DeepConfig> {
    let mut v = Vec::new();
    for &d in GRID_D {
        for &hm in GRID_FF_MULT {
            for &heads in GRID_HEADS {
                if d % heads != 0 {
                    continue;
                }
                for &hops in GRID_HOPS {
                    for layers in 1..=MAX_LAYERS {
                        v.push(DeepConfig {
                            slots: 32,
                            d,
                            heads,
                            layers,
                            d_ff: d * hm,
                            enc_hops: hops,
                        });
                    }
                }
            }
        }
    }
    v
}

/// Enumerate the candidate grid and return a triple (CLN-0, Looped, Deep) that shares the
/// same encoder configuration (slots, d, heads, d_ff, enc_hops) and whose inference MACs
/// per example all lie within `tol` (relative) of the Looped/Deep cost at `cycles`
/// (= `layers`). Prefers the smallest deviation, then the smallest budget. `None` when no
/// such triple exists inside the tolerance.
///
/// Uses cost only — no data, no labels, no model performance.
pub fn find_matched_triple(tol: f64) -> Option<Matched> {
    let mut best: Option<(f64, Matched)> = None;
    for &d in GRID_D {
        for &hm in GRID_FF_MULT {
            for &heads in GRID_HEADS {
                if d % heads != 0 {
                    continue;
                }
                for &hops in GRID_HOPS {
                    let ff = d * hm;
                    for cycles in 1..=MAX_CYCLES {
                        let lcfg = LoopedConfig {
                            slots: 32,
                            d,
                            heads,
                            cycles,
                            d_ff: ff,
                            enc_hops: hops,
                        };
                        let lc = looped_cost(&lcfg);
                        let budget = lc.total;
                        let dcfg = DeepConfig {
                            slots: 32,
                            d,
                            heads,
                            layers: cycles,
                            d_ff: ff,
                            enc_hops: hops,
                        };
                        let dc = deep_cost(&dcfg);
                        // the looped and deep blocks are the same block, so their costs
                        // coincide when layers == cycles
                        debug_assert_eq!(lc.total, dc.total);
                        let mut best_c: Option<(f64, Cln0Config, Cost)> = None;
                        for &k in GRID_K {
                            for t in 1..=MAX_CYCLES {
                                let ccfg = Cln0Config {
                                    slots: 32,
                                    d,
                                    k,
                                    heads,
                                    cycles: t,
                                    d_ff: ff,
                                    enc_hops: hops,
                                };
                                let cc = cln0_cost(&ccfg);
                                let rel = ((cc.total as f64) - (budget as f64)).abs() / budget as f64;
                                if rel <= tol
                                    && best_c.as_ref().map_or(true, |(r, _, _)| rel < *r)
                                {
                                    best_c = Some((rel, ccfg, cc));
                                }
                            }
                        }
                        if let Some((rel, ccfg, cc)) = best_c {
                            let m = Matched {
                                budget,
                                cln0: ccfg,
                                cln0_cost: cc,
                                looped: lcfg,
                                looped_cost: lc,
                                deep: dcfg,
                                deep_cost: dc,
                            };
                            let better = match &best {
                                None => true,
                                Some((bw, bm)) => rel < *bw || (rel == *bw && budget < bm.budget),
                            };
                            if better {
                                best = Some((rel, m));
                            }
                        }
                    }
                }
            }
        }
    }
    best.map(|(_, m)| m)
}
