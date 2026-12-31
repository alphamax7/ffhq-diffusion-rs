//! Inference-cost accounting for the three K2 models (Cycle 007, refined in Cycle 008).
//!
//! Two clearly named measures, one convention: **1 MAC = 2 FLOPs**.
//!
//! 1. **Dense-equivalent upper bound** ([`cln0_cost`], [`looped_cost`], [`deep_cost`],
//!    [`Cost`]): every matrix/vector product of the forward pass counted as if it were
//!    dense. The encoder aggregation is charged at `L*L*d` per round and the flags
//!    projection at `3*L*d`. This is an upper bound, not the executed work.
//! 2. **Graph-dependent executed work** ([`GraphCost`], [`cln0_graph_cost`] ...): derived
//!    from the actual loops of `enc_forward` in `src/k2/model.rs`:
//!    - the flags projection multiplies only for nonzero flag entries
//!      (`if v != 0.0`) -> `nonzero_flags*d` multiply-adds;
//!    - the neighbour aggregation adds only for present edges
//!      (`if g.adj[i*L+j] != 0.0`) -> `hops*edges*d` **additions** (a conditional `+=`
//!      with no multiply, so it is reported as an addition, not as a MAC);
//!    - the two per-round projections stay dense: `hops*2*L*d*d` multiply-adds.
//!    The rest of the model (attention, MLP, head) is dense in both modes.
//!
//! Excluded in both modes: bias and residual additions, LayerNorm, SiLU, softmax, the key
//! mask, the masked mean readout, the `mm` zero-input skip on dense activations and all
//! memory movement.
//!
//! Per-family derivations (dense-equivalent):
//! - attention (`attn_fwd`): q (nq*d*d), k and v (nk*d*d each), scores (nq*nk*d across all
//!   heads), p@v (nq*nk*d), out (nq*d*d) -> `2*nq*d*d + 2*nk*d*d + 2*nq*nk*d`
//! - MLP (`w1` d->ff, `w2` ff->d) over n rows: `2*n*d*ff`
//! - head: `d`
//! - CLN-0: encoder + cross-attention (K->L) for the latent init + `cycles` x (cross, self,
//!   MLP) + head
//! - Looped: encoder + `cycles` x (self-attention L->L, MLP) + head
//! - Deep: encoder + `layers` x (same block) + head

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

// ---------------------------------------------------------------------------------------
// Graph-dependent (executed) encoder work — see the module docs.
// ---------------------------------------------------------------------------------------

/// Encoder multiply-adds actually executed for a graph with `nonzero_flags` nonzero flag
/// entries: `nonzero_flags*d` (flags projection) + `hops*2*L*d*d` (dense projections).
pub fn encoder_exec_macs(slots: usize, d: usize, hops: usize, nonzero_flags: usize) -> u64 {
    let l = slots as u64;
    let dd = d as u64;
    let h = hops as u64;
    nonzero_flags as u64 * dd + h * 2 * l * dd * dd
}

/// Encoder additions actually executed for a graph with `edges` directed edges:
/// `hops * edges * d` (the neighbour aggregation is a conditional add, not a MAC).
pub fn encoder_exec_adds(d: usize, hops: usize, edges: usize) -> u64 {
    hops as u64 * edges as u64 * d as u64
}

/// A cost under the graph-dependent (executed) encoder accounting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GraphCost {
    /// executed encoder multiply-adds (flags projection + the dense per-round projections)
    pub encoder_macs: u64,
    /// executed encoder additions (the neighbour aggregation), not counted in the MACs
    pub encoder_adds: u64,
    /// architecture-specific multiply-adds (identical to the dense-equivalent term)
    pub arch: u64,
    /// readout + classifier head multiply-adds
    pub head: u64,
    /// encoder_macs + arch + head
    pub total_macs: u64,
    /// encoder_adds (kept apart from the MAC total)
    pub total_adds: u64,
    /// 2 x total_macs
    pub flops: u64,
}

/// Convert a dense-equivalent [`Cost`] into the graph-dependent one by replacing the
/// encoder term with the executed work of a graph with `edges` directed edges and
/// `nonzero_flags` nonzero flag entries (a graph with `n` active nodes has `n + 2`:
/// the active flag of each active node plus the source and target flags).
pub fn graph_cost(
    dense: Cost,
    slots: usize,
    d: usize,
    hops: usize,
    edges: usize,
    nonzero_flags: usize,
) -> GraphCost {
    let em = encoder_exec_macs(slots, d, hops, nonzero_flags);
    let ea = encoder_exec_adds(d, hops, edges);
    let total = em + dense.arch + dense.head;
    GraphCost {
        encoder_macs: em,
        encoder_adds: ea,
        arch: dense.arch,
        head: dense.head,
        total_macs: total,
        total_adds: ea,
        flops: 2 * total,
    }
}

/// Graph-dependent cost of CLN-0.
pub fn cln0_graph_cost(cfg: &Cln0Config, edges: usize, nonzero_flags: usize) -> GraphCost {
    graph_cost(cln0_cost(cfg), cfg.slots, cfg.d, cfg.enc_hops.max(1), edges, nonzero_flags)
}

/// Graph-dependent cost of the looped Transformer.
pub fn looped_graph_cost(cfg: &LoopedConfig, edges: usize, nonzero_flags: usize) -> GraphCost {
    graph_cost(looped_cost(cfg), cfg.slots, cfg.d, cfg.enc_hops.max(1), edges, nonzero_flags)
}

/// Graph-dependent cost of the deep Transformer.
pub fn deep_graph_cost(cfg: &DeepConfig, edges: usize, nonzero_flags: usize) -> GraphCost {
    graph_cost(deep_cost(cfg), cfg.slots, cfg.d, cfg.enc_hops.max(1), edges, nonzero_flags)
}

/// A matched triple: one configuration per model family whose inference FLOPs per example
/// all lie within `tol` (relative) of `budget`.
#[derive(Clone, Copy, Debug)]
pub struct Matched {
    /// the looped cost of the triple (the reference budget)
    pub budget: u64,
    /// the largest relative deviation of the three costs from `budget`
    pub worst_rel: f64,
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

pub fn cln0_candidates() -> Vec<Cln0Config> {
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

pub fn looped_candidates() -> Vec<LoopedConfig> {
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

pub fn deep_candidates() -> Vec<DeepConfig> {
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

/// Number of candidate configurations enumerated for each family (within the bounds).
pub fn candidate_counts() -> (usize, usize, usize) {
    (cln0_candidates().len(), looped_candidates().len(), deep_candidates().len())
}

/// Every triple on the grid whose three costs are all within `tol` (relative) of the
/// looped cost (the budget). The three configs share one encoder configuration
/// (slots, d, heads, d_ff, enc_hops); each family is enumerated within its own bounds
/// (CLN-0 cycles 1..=MAX_CYCLES, Looped cycles 1..=MAX_CYCLES, Deep layers
/// 1..=MAX_LAYERS — no tie between looped cycles and deep layers).
///
/// Deterministic order: d, ff_mult, heads, hops, looped cycles, deep layers, cln0 k,
/// cln0 cycles. Uses cost only — no data, no labels, no model performance.
pub fn enumerate_matched(tol: f64) -> Vec<Matched> {
    let mut out = Vec::new();
    for &d in GRID_D {
        for &hm in GRID_FF_MULT {
            for &heads in GRID_HEADS {
                if d % heads != 0 {
                    continue;
                }
                for &hops in GRID_HOPS {
                    let ff = d * hm;
                    let looped: Vec<(LoopedConfig, Cost)> = (1..=MAX_CYCLES)
                        .map(|c| {
                            let cfg = LoopedConfig {
                                slots: 32,
                                d,
                                heads,
                                cycles: c,
                                d_ff: ff,
                                enc_hops: hops,
                            };
                            let k = looped_cost(&cfg);
                            (cfg, k)
                        })
                        .collect();
                    let deep: Vec<(DeepConfig, Cost)> = (1..=MAX_LAYERS)
                        .map(|l| {
                            let cfg = DeepConfig {
                                slots: 32,
                                d,
                                heads,
                                layers: l,
                                d_ff: ff,
                                enc_hops: hops,
                            };
                            let k = deep_cost(&cfg);
                            (cfg, k)
                        })
                        .collect();
                    let cln0: Vec<(Cln0Config, Cost)> = GRID_K
                        .iter()
                        .flat_map(|&k| {
                            (1..=MAX_CYCLES).map(move |c| {
                                let cfg = Cln0Config {
                                    slots: 32,
                                    d,
                                    k,
                                    heads,
                                    cycles: c,
                                    d_ff: ff,
                                    enc_hops: hops,
                                };
                                let kk = cln0_cost(&cfg);
                                (cfg, kk)
                            })
                        })
                        .collect();
                    for (lc, lcost) in &looped {
                        let budget = lcost.total;
                        let rel = |x: u64| ((x as f64 - budget as f64).abs()) / budget as f64;
                        for (dc, dcost) in &deep {
                            let rd = rel(dcost.total);
                            if rd > tol {
                                continue;
                            }
                            for (cc, ccost) in &cln0 {
                                let rc = rel(ccost.total);
                                if rc > tol {
                                    continue;
                                }
                                out.push(Matched {
                                    budget,
                                    worst_rel: rd.max(rc),
                                    cln0: *cc,
                                    cln0_cost: *ccost,
                                    looped: *lc,
                                    looped_cost: *lcost,
                                    deep: *dc,
                                    deep_cost: *dcost,
                                });
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// The selected triple: the feasible one with the smallest maximum relative deviation,
/// ties broken by the smallest budget, then by enumeration order. `None` when no triple
/// is feasible inside `tol`.
pub fn find_matched_triple(tol: f64) -> Option<Matched> {
    let all = enumerate_matched(tol);
    let mut best: Option<Matched> = None;
    for m in all {
        let better = match &best {
            None => true,
            Some(b) => {
                m.worst_rel < b.worst_rel || (m.worst_rel == b.worst_rel && m.budget < b.budget)
            }
        };
        if better {
            best = Some(m);
        }
    }
    best
}

fn push_triple(s: &mut String, m: &Matched) {
    s.push_str(&format!(
        "{{\"budget\": {}, \"worst_rel\": {:.6}, \"cln0\": {{\"d\": {}, \"k\": {}, \"heads\": {}, \"cycles\": {}, \"d_ff\": {}, \"enc_hops\": {}, \"macs\": {}}}, \"looped\": {{\"d\": {}, \"heads\": {}, \"cycles\": {}, \"d_ff\": {}, \"enc_hops\": {}, \"macs\": {}}}, \"deep\": {{\"d\": {}, \"heads\": {}, \"layers\": {}, \"d_ff\": {}, \"enc_hops\": {}, \"macs\": {}}}}}",
        m.budget,
        m.worst_rel,
        m.cln0.d,
        m.cln0.k,
        m.cln0.heads,
        m.cln0.cycles,
        m.cln0.d_ff,
        m.cln0.enc_hops,
        m.cln0_cost.total,
        m.looped.d,
        m.looped.heads,
        m.looped.cycles,
        m.looped.d_ff,
        m.looped.enc_hops,
        m.looped_cost.total,
        m.deep.d,
        m.deep.heads,
        m.deep.layers,
        m.deep.d_ff,
        m.deep.enc_hops,
        m.deep_cost.total,
    ));
}

/// A deterministic JSON report of the matched-triple search: the grid and bounds, the
/// candidate counts, the tolerance, the tie-break rule, the selected triple and every
/// feasible triple. Cost mode: dense-equivalent encoder accounting.
pub fn search_report(tol: f64) -> String {
    let triples = enumerate_matched(tol);
    let selected = find_matched_triple(tol);
    let (nc, nl, nd) = candidate_counts();
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"mode\": \"dense-equivalent\",\n");
    s.push_str(
        "  \"convention\": \"1 MAC = 2 FLOPs; encoder aggregation charged at the dense bound L^2*d\",\n",
    );
    s.push_str(&format!("  \"tolerance\": {:.6},\n", tol));
    s.push_str("  \"grid\": {\"slots\": 32, \"d\": [16, 24, 32, 48, 64], \"ff_mult\": [2, 4], \"heads\": [2, 4], \"hops\": [2, 4], \"k\": [4, 8, 16]},\n");
    s.push_str(&format!(
        "  \"bounds\": {{\"cln0_cycles\": [1, {}], \"looped_cycles\": [1, {}], \"deep_layers\": [1, {}]}},\n",
        MAX_CYCLES, MAX_CYCLES, MAX_LAYERS
    ));
    s.push_str(&format!(
        "  \"candidates\": {{\"cln0\": {}, \"looped\": {}, \"deep\": {}}},\n",
        nc, nl, nd
    ));
    s.push_str(&format!("  \"feasible_triples\": {},\n", triples.len()));
    s.push_str("  \"budget\": \"the looped cost of the triple\",\n");
    s.push_str(
        "  \"tie_break\": \"smallest max relative deviation, then smallest budget, then enumeration order\",\n",
    );
    match selected {
        Some(m) => {
            s.push_str("  \"selected\": ");
            push_triple(&mut s, &m);
            s.push_str(",\n");
        }
        None => s.push_str("  \"selected\": null,\n"),
    }
    s.push_str("  \"triples\": [\n");
    for (i, m) in triples.iter().enumerate() {
        s.push_str("    ");
        push_triple(&mut s, m);
        if i + 1 < triples.len() {
            s.push(',');
        }
        s.push('\n');
    }
    s.push_str("  ]\n}\n");
    s
}
