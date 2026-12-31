//! CLN-0 (Cognitive Loop Network, version 0) — the host reference implementation.
//!
//! From MICROMIND-EXP-001 §3: an input encoder produces `H` from the encoded graph, `K`
//! learned latent slots `S_t` are updated by a shared recurrent block for `T` cycles,
//! and a decoder reads out a reachability logit.
//!
//! ```text
//!   H      = silu(X W_e + b_e)                      [L, d]
//!   S_0    = E_S + CrossAttn(LN(E_S), H, H)         [K, d]
//!   A_t    = CrossAttn(LN(S_t), H, H)
//!   U_t    = S_t + A_t
//!   V_t    = U_t + SelfAttn(LN(U_t))
//!   S_{t+1}= V_t + MLP(LN(V_t))
//!   logit  = mean_K(S_T) · w_dec + b_dec
//! ```
//!
//! The same parameters are reused at every cycle; backward unrolls all of them (full
//! BPTT). The device path (same maths on the PTX kernels) comes with the GPU port; this
//! host version is the parity oracle for it.

use super::data::{GraphInput, FLAGS};
use crate::unet::Rng;

/// Shapes of a CLN-0 model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cln0Config {
    pub slots: usize,
    pub d: usize,
    pub k: usize,
    pub heads: usize,
    pub cycles: usize,
    pub d_ff: usize,
    /// message-passing rounds of the shared graph encoder (4 by default, see Cycle 004)
    pub enc_hops: usize,
}

impl Cln0Config {
    /// The small pilot configuration: d 64, K 8, 4 heads, 8 cycles, ff 256.
    pub fn small() -> Cln0Config {
        Cln0Config {
            slots: 32,
            d: 64,
            k: 8,
            heads: 4,
            cycles: 8,
            d_ff: 256,
            enc_hops: 4,
        }
    }
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn silu_bwd_v(v: f32) -> f32 {
    let s = 1.0 / (1.0 + (-v).exp());
    s * (1.0 + v * (1.0 - s))
}

/// y = x @ w, x [n, k], w [k, m] → y [n, m].
fn mm(x: &[f32], n: usize, k: usize, w: &[f32], m: usize) -> Vec<f32> {
    let mut y = vec![0f32; n * m];
    for i in 0..n {
        let xr = &x[i * k..(i + 1) * k];
        let yr = &mut y[i * m..(i + 1) * m];
        for p in 0..k {
            let a = xr[p];
            if a == 0.0 {
                continue;
            }
            let wr = &w[p * m..(p + 1) * m];
            for j in 0..m {
                yr[j] += a * wr[j];
            }
        }
    }
    y
}

/// Backward of `mm`: given dy [n, m] → dx [n, k]; dw [k, m] += xᵀ dy.
fn mm_bwd(
    x: &[f32],
    n: usize,
    k: usize,
    w: &[f32],
    m: usize,
    dy: &[f32],
    dw: &mut [f32],
) -> Vec<f32> {
    let mut dx = vec![0f32; n * k];
    for i in 0..n {
        let xr = &x[i * k..(i + 1) * k];
        let dyr = &dy[i * m..(i + 1) * m];
        for p in 0..k {
            let a = xr[p];
            let mut acc = 0f32;
            for j in 0..m {
                let g = dyr[j];
                if g == 0.0 {
                    continue;
                }
                acc += g * w[p * m + j];
                if a != 0.0 {
                    dw[p * m + j] += a * g;
                }
            }
            dx[i * k + p] = acc;
        }
    }
    dx
}

/// LayerNorm over the last dim: returns (y, mean, rstd).
fn ln_fwd(x: &[f32], n: usize, d: usize, w: &[f32], b: &[f32], eps: f32) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mut y = vec![0f32; n * d];
    let mut mean = vec![0f32; n];
    let mut rstd = vec![0f32; n];
    for i in 0..n {
        let r = &x[i * d..(i + 1) * d];
        let m: f32 = r.iter().sum::<f32>() / d as f32;
        let v: f32 = r.iter().map(|a| (a - m) * (a - m)).sum::<f32>() / d as f32;
        let rs = 1.0 / (v + eps).sqrt();
        mean[i] = m;
        rstd[i] = rs;
        for j in 0..d {
            y[i * d + j] = (r[j] - m) * rs * w[j] + b[j];
        }
    }
    (y, mean, rstd)
}

/// Backward of `ln_fwd`; accumulates dw, db.
fn ln_bwd(
    x: &[f32],
    n: usize,
    d: usize,
    w: &[f32],
    mean: &[f32],
    rstd: &[f32],
    dy: &[f32],
    dw: &mut [f32],
    db: &mut [f32],
) -> Vec<f32> {
    let mut dx = vec![0f32; n * d];
    for i in 0..n {
        let r = &x[i * d..(i + 1) * d];
        let dyr = &dy[i * d..(i + 1) * d];
        let m = mean[i];
        let rs = rstd[i];
        // dhat_j = dy_j * w_j
        let mut c1 = 0f32;
        let mut c2 = 0f32;
        for j in 0..d {
            let xh = (r[j] - m) * rs;
            let dhat = dyr[j] * w[j];
            dw[j] += dyr[j] * xh;
            db[j] += dyr[j];
            c1 += dhat;
            c2 += dhat * xh;
        }
        c1 /= d as f32;
        c2 /= d as f32;
        for j in 0..d {
            let xh = (r[j] - m) * rs;
            let dhat = dyr[j] * w[j];
            dx[i * d + j] = rs * (dhat - c1 - xh * c2);
        }
    }
    dx
}

/// One attention block's cache.
struct AttnCache {
    xq: Vec<f32>,    // pre-norm queries [nq, d]
    kv: Vec<f32>,    // the key/value input before the projections [nk, d]
    ln_mean: Vec<f32>,
    ln_rstd: Vec<f32>,
    qn: Vec<f32>,    // normalized queries [nq, d]
    q: Vec<f32>,     // [nq, d]
    k: Vec<f32>,     // [nk, d]
    v: Vec<f32>,     // [nk, d]
    p: Vec<f32>,     // [heads, nq, nk]
    attn: Vec<f32>,  // concatenated head outputs [nq, d]
    nq: usize,
    nk: usize,
}

/// The CLN-0 weights.
pub struct Cln0 {
    pub cfg: Cln0Config,
    pub wf: Vec<f32>, // [3, d] flag embedding
    pub bf: Vec<f32>, // [d]
    pub ws: Vec<f32>, // [d, d] self projection
    pub wn: Vec<f32>, // [d, d] neighbour-aggregate projection
    pub bh: Vec<f32>, // [d]
    pub lat: Vec<f32>,   // [K, d]
    pub ca_ln_w: Vec<f32>,
    pub ca_ln_b: Vec<f32>,
    pub ca_wq: Vec<f32>, // [d, d]
    pub ca_wk: Vec<f32>,
    pub ca_wv: Vec<f32>,
    pub ca_wo: Vec<f32>,
    pub sa_ln_w: Vec<f32>,
    pub sa_ln_b: Vec<f32>,
    pub sa_wq: Vec<f32>,
    pub sa_wk: Vec<f32>,
    pub sa_wv: Vec<f32>,
    pub sa_wo: Vec<f32>,
    pub mlp_ln_w: Vec<f32>,
    pub mlp_ln_b: Vec<f32>,
    pub w1: Vec<f32>, // [d, d_ff]
    pub b1: Vec<f32>, // [d_ff]
    pub w2: Vec<f32>, // [d_ff, d]
    pub b2: Vec<f32>, // [d]
    pub dec_w: Vec<f32>, // [d]
    pub dec_b: Vec<f32>, // [1]
}

/// A gradient set with the same shapes as [`Cln0`].
pub struct Cln0Grads {
    pub wf: Vec<f32>,
    pub bf: Vec<f32>,
    pub ws: Vec<f32>,
    pub wn: Vec<f32>,
    pub bh: Vec<f32>,
    pub lat: Vec<f32>,
    pub ca_ln_w: Vec<f32>,
    pub ca_ln_b: Vec<f32>,
    pub ca_wq: Vec<f32>,
    pub ca_wk: Vec<f32>,
    pub ca_wv: Vec<f32>,
    pub ca_wo: Vec<f32>,
    pub sa_ln_w: Vec<f32>,
    pub sa_ln_b: Vec<f32>,
    pub sa_wq: Vec<f32>,
    pub sa_wk: Vec<f32>,
    pub sa_wv: Vec<f32>,
    pub sa_wo: Vec<f32>,
    pub mlp_ln_w: Vec<f32>,
    pub mlp_ln_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub dec_w: Vec<f32>,
    pub dec_b: Vec<f32>,
}

impl Cln0Grads {
    /// Flatten in the same order as [`Cln0::to_flat`].
    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::new();
        for part in [
            &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, &self.lat, &self.ca_ln_w,
            &self.ca_ln_b, &self.ca_wq,
            &self.ca_wk, &self.ca_wv, &self.ca_wo, &self.sa_ln_w, &self.sa_ln_b, &self.sa_wq,
            &self.sa_wk, &self.sa_wv, &self.sa_wo, &self.mlp_ln_w, &self.mlp_ln_b, &self.w1,
            &self.b1, &self.w2, &self.b2, &self.dec_w, &self.dec_b,
        ] {
            v.extend_from_slice(part);
        }
        v
    }
}

/// Binary cross-entropy with a logit input (numerically stable) and its derivative.
pub fn bce_with_logits(logit: f32, target: f32) -> f32 {
    let m = logit.max(0.0);
    m - logit * target + (1.0 + (-logit.abs()).exp()).ln()
}

/// dL/dlogit of [`bce_with_logits`].
pub fn bce_grad(logit: f32, target: f32) -> f32 {
    1.0 / (1.0 + (-logit).exp()) - target
}

fn init_vec(rng: &mut Rng, n: usize, fan_in: usize) -> Vec<f32> {
    let bound = 1.0 / (fan_in.max(1) as f32).sqrt();
    (0..n).map(|_| (rng.next_f32() - 0.5) * 2.0 * bound).collect()
}


// ---------------------------------------------------------------------------------------
// The shared permutation-equivariant graph input encoder: a small message-passing stack.
//
//   u_i      = silu(bf + W_f F_i)                     node flags (source, target, active)
//   h_i^(0)  = u_i
//   agg_i^r  = sum_{j: A[i,j]=1} h_j^(r)              out-neighbour aggregation (relation)
//   h_i^(r+1)= silu(bh_r + h_i^(r) W_s[r] + agg_i^r W_n[r])     for r = 0 .. hops-1
//   H        = h^(hops)
//
// Every step is shared across nodes; the adjacency enters only as the pairwise relation in
// the aggregation, never as fixed per-coordinate weights. Under a slot permutation P:
// h^(r) -> P h^(r) for every r, so Encode(P A P^T, P F, P m) = P Encode(A, F, m).
//
// One round (Cycle 003) was too weak: every node carried only its own flags plus the sum
// of its neighbours' flag embeddings, so the encoded graphs of different samples were
// almost identical (logit spread 0.009 at init, loss stuck at ln 2 for ~120 steps).
// Deeper message passing restores sample-specific structure (Cycle 004).
// ---------------------------------------------------------------------------------------

/// Cache of the graph encoder (one sample).
struct EncCache {
    zf: Vec<f32>,  // [L, d] pre-silu flag embedding
    hs: Vec<f32>,  // [hops + 1, L, d]: hs[0] = u, hs[r + 1] = silu(z[r])
    agg: Vec<f32>, // [hops, L, d] out-neighbour sum for each round
    z: Vec<f32>,   // [hops, L, d] pre-silu node state for each round
}

#[allow(clippy::too_many_arguments)]
fn enc_forward(
    d: usize,
    l: usize,
    hops: usize,
    wf: &[f32],
    bf: &[f32],
    ws: &[f32],
    wn: &[f32],
    bh: &[f32],
    g: &GraphInput,
) -> (Vec<f32>, EncCache) {
    // zf = bf + F W_f   (F: [L, 3] flags)
    let mut zf = vec![0f32; l * d];
    for i in 0..l {
        for j in 0..d {
            zf[i * d + j] = bf[j];
        }
        for f in 0..FLAGS {
            let v = g.flags[i * FLAGS + f];
            if v != 0.0 {
                for j in 0..d {
                    zf[i * d + j] += v * wf[f * d + j];
                }
            }
        }
    }
    let u: Vec<f32> = zf.iter().map(|v| silu(*v)).collect();
    let mut hs = Vec::with_capacity((hops + 1) * l * d);
    hs.extend_from_slice(&u);
    let mut agg = vec![0f32; hops * l * d];
    let mut z = vec![0f32; hops * l * d];
    for r in 0..hops {
        let h_in = hs[r * l * d..(r + 1) * l * d].to_vec();
        let ag = &mut agg[r * l * d..(r + 1) * l * d];
        for i in 0..l {
            for j in 0..l {
                if g.adj[i * l + j] != 0.0 {
                    for t in 0..d {
                        ag[i * d + t] += h_in[j * d + t];
                    }
                }
            }
        }
        let ws_r = &ws[r * d * d..(r + 1) * d * d];
        let wn_r = &wn[r * d * d..(r + 1) * d * d];
        let us = mm(&h_in, l, d, ws_r, d);
        let an = mm(ag, l, d, wn_r, d);
        for i in 0..l {
            for j in 0..d {
                z[r * l * d + i * d + j] = bh[r * d + j] + us[i * d + j] + an[i * d + j];
            }
        }
        let h_out: Vec<f32> = z[r * l * d..(r + 1) * l * d].iter().map(|v| silu(*v)).collect();
        hs.extend_from_slice(&h_out);
    }
    let h = hs[hops * l * d..(hops + 1) * l * d].to_vec();
    (h, EncCache { zf, hs, agg, z })
}

#[allow(clippy::too_many_arguments)]
fn enc_backward(
    d: usize,
    l: usize,
    hops: usize,
    ws: &[f32],
    wn: &[f32],
    c: &EncCache,
    g: &GraphInput,
    dh: &[f32],
    dwf: &mut [f32],
    dbf: &mut [f32],
    dws: &mut [f32],
    dwn: &mut [f32],
    dbh: &mut [f32],
) {
    let mut dh_cur = dh.to_vec();
    for r in (0..hops).rev() {
        let dz: Vec<f32> = dh_cur
            .iter()
            .zip(&c.z[r * l * d..(r + 1) * l * d])
            .map(|(g, z)| g * silu_bwd_v(*z))
            .collect();
        let h_in = c.hs[r * l * d..(r + 1) * l * d].to_vec();
        let ag = c.agg[r * l * d..(r + 1) * l * d].to_vec();
        let ws_r = &ws[r * d * d..(r + 1) * d * d];
        let wn_r = &wn[r * d * d..(r + 1) * d * d];
        let dh_in = mm_bwd(&h_in, l, d, ws_r, d, &dz, &mut dws[r * d * d..(r + 1) * d * d]);
        let dagg = mm_bwd(&ag, l, d, wn_r, d, &dz, &mut dwn[r * d * d..(r + 1) * d * d]);
        for i in 0..l {
            for j in 0..d {
                dbh[r * d + j] += dz[i * d + j];
            }
        }
        // agg_i = sum_j A[i,j] h_j  ->  dh_j += sum_i A[i,j] dagg_i
        let mut dh_prev = dh_in;
        for i in 0..l {
            for j in 0..l {
                if g.adj[i * l + j] != 0.0 {
                    for t in 0..d {
                        dh_prev[j * d + t] += dagg[i * d + t];
                    }
                }
            }
        }
        dh_cur = dh_prev;
    }
    // h^(0) = u = silu(zf), zf = bf + F W_f
    let dzf: Vec<f32> = dh_cur.iter().zip(&c.zf).map(|(g, z)| g * silu_bwd_v(*z)).collect();
    for i in 0..l {
        for j in 0..d {
            dbf[j] += dzf[i * d + j];
        }
        for f in 0..FLAGS {
            let v = g.flags[i * FLAGS + f];
            if v != 0.0 {
                for j in 0..d {
                    dwf[f * d + j] += v * dzf[i * d + j];
                }
            }
        }
    }
}

impl Cln0 {
    pub fn init(cfg: Cln0Config, seed: u64) -> Cln0 {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let ff = cfg.d_ff;
        let k = cfg.k;
        let hops = cfg.enc_hops.max(1);
        Cln0 {
            cfg,
            wf: init_vec(&mut rng, FLAGS * d, FLAGS),
            bf: vec![0f32; d],
            ws: init_vec(&mut rng, hops * d * d, d),
            wn: init_vec(&mut rng, hops * d * d, d),
            bh: vec![0f32; hops * d],
            lat: init_vec(&mut rng, k * d, d),
            ca_ln_w: vec![1f32; d],
            ca_ln_b: vec![0f32; d],
            ca_wq: init_vec(&mut rng, d * d, d),
            ca_wk: init_vec(&mut rng, d * d, d),
            ca_wv: init_vec(&mut rng, d * d, d),
            ca_wo: init_vec(&mut rng, d * d, d),
            sa_ln_w: vec![1f32; d],
            sa_ln_b: vec![0f32; d],
            sa_wq: init_vec(&mut rng, d * d, d),
            sa_wk: init_vec(&mut rng, d * d, d),
            sa_wv: init_vec(&mut rng, d * d, d),
            sa_wo: init_vec(&mut rng, d * d, d),
            mlp_ln_w: vec![1f32; d],
            mlp_ln_b: vec![0f32; d],
            w1: init_vec(&mut rng, d * ff, d),
            b1: vec![0f32; ff],
            w2: init_vec(&mut rng, ff * d, ff),
            b2: vec![0f32; d],
            dec_w: init_vec(&mut rng, d, d),
            dec_b: vec![0f32],
        }
    }

    /// The encoder output `H [L, d]` for a graph input (the shared equivariant encoder).
    pub fn encode(&self, g: &GraphInput) -> Vec<f32> {
        let (h, _) = enc_forward(
            self.cfg.d, self.cfg.slots, self.cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws,
            &self.wn, &self.bh, g,
        );
        h
    }

    pub fn n_params(&self) -> usize {
        let d = self.cfg.d;
        let ff = self.cfg.d_ff;
        let k = self.cfg.k;
        let hops = self.cfg.enc_hops.max(1);
        // encoder: W_f (3 x d) + b_f (d) + hops x (W_s (d x d) + W_n (d x d) + b (d))
        FLAGS * d + d + hops * (2 * d * d + d)
            + k * d
            + 4 * (2 * d + 4 * d * d) // cross + self attention: ln (w,b) + 4 matrices
            + 2 * d + d * ff + ff + ff * d + d
            + d + 1
    }

    /// Flatten every parameter in a fixed order.
    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        for part in [
            &self.wf,
            &self.bf,
            &self.ws,
            &self.wn,
            &self.bh,
            &self.lat,
            &self.ca_ln_w,
            &self.ca_ln_b,
            &self.ca_wq,
            &self.ca_wk,
            &self.ca_wv,
            &self.ca_wo,
            &self.sa_ln_w,
            &self.sa_ln_b,
            &self.sa_wq,
            &self.sa_wk,
            &self.sa_wv,
            &self.sa_wo,
            &self.mlp_ln_w,
            &self.mlp_ln_b,
            &self.w1,
            &self.b1,
            &self.w2,
            &self.b2,
            &self.dec_w,
            &self.dec_b,
        ] {
            v.extend_from_slice(part);
        }
        v
    }

    pub fn from_flat(cfg: Cln0Config, flat: &[f32]) -> Cln0 {
        let d = cfg.d;
        let ff = cfg.d_ff;
        let k = cfg.k;
        let mut p = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = flat[p..p + n].to_vec();
            p += n;
            v
        };
        let hops = cfg.enc_hops.max(1);
        let wf = take(FLAGS * d);
        let bf = take(d);
        let ws = take(hops * d * d);
        let wn = take(hops * d * d);
        let bh = take(hops * d);
        let lat = take(k * d);
        let ca_ln_w = take(d);
        let ca_ln_b = take(d);
        let ca_wq = take(d * d);
        let ca_wk = take(d * d);
        let ca_wv = take(d * d);
        let ca_wo = take(d * d);
        let sa_ln_w = take(d);
        let sa_ln_b = take(d);
        let sa_wq = take(d * d);
        let sa_wk = take(d * d);
        let sa_wv = take(d * d);
        let sa_wo = take(d * d);
        let mlp_ln_w = take(d);
        let mlp_ln_b = take(d);
        let w1 = take(d * ff);
        let b1 = take(ff);
        let w2 = take(ff * d);
        let b2 = take(d);
        let dec_w = take(d);
        let dec_b = take(1);
        Cln0 {
            cfg,
            wf,
            bf,
            ws,
            wn,
            bh,
            lat,
            ca_ln_w,
            ca_ln_b,
            ca_wq,
            ca_wk,
            ca_wv,
            ca_wo,
            sa_ln_w,
            sa_ln_b,
            sa_wq,
            sa_wk,
            sa_wv,
            sa_wo,
            mlp_ln_w,
            mlp_ln_b,
            w1,
            b1,
            w2,
            b2,
            dec_w,
            dec_b,
        }
    }
}

/// One recurrent cycle's cache.
struct CycleCache {
    ca: AttnCache,
    sa: AttnCache,
    v: Vec<f32>,
    mlp_ln: (Vec<f32>, Vec<f32>, Vec<f32>), // (x, mean, rstd)
    h1: Vec<f32>, // pre-silu hidden [K, d_ff]
    h2: Vec<f32>, // post-silu [K, d_ff]
}

/// The forward cache.
pub struct Cln0Cache {
    g: GraphInput,
    enc: EncCache,
    s0_ca: AttnCache,
    cycles: Vec<CycleCache>,
    pooled: Vec<f32>,
}

const EPS: f32 = 1e-5;

fn attn_fwd(
    d: usize,
    heads: usize,
    xq: &[f32],
    kv: &[f32],
    key_mask: Option<&[u8]>,
    nq: usize,
    nk: usize,
    ln_w: &[f32],
    ln_b: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
) -> AttnCache {
    let h = heads;
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let (qn, mean, rstd) = ln_fwd(xq, nq, d, ln_w, ln_b, EPS);
    let q = mm(&qn, nq, d, wq, d);
    let k = mm(kv, nk, d, wk, d);
    let v = mm(kv, nk, d, wv, d);
    let mut p = vec![0f32; h * nq * nk];
    let mut attn = vec![0f32; nq * d];
    for hi in 0..h {
        let off = hi * hd;
        for i in 0..nq {
            let mut sc = vec![0f32; nk];
            for j in 0..nk {
                let mut s = 0f32;
                for t in 0..hd {
                    s += q[i * d + off + t] * k[j * d + off + t];
                }
                sc[j] = s * scale;
                if let Some(m) = key_mask {
                    if m[j] == 0 {
                        sc[j] = -1e30;
                    }
                }
            }
            let mx = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0f32;
            for j in 0..nk {
                sc[j] = (sc[j] - mx).exp();
                sum += sc[j];
            }
            for j in 0..nk {
                let pv = sc[j] / sum;
                p[(hi * nq + i) * nk + j] = pv;
            }
            for t in 0..hd {
                let mut acc = 0f32;
                for j in 0..nk {
                    acc += p[(hi * nq + i) * nk + j] * v[j * d + off + t];
                }
                attn[i * d + off + t] = acc;
            }
        }
    }
    let _ = wo; // out = attn @ wo is applied by the caller via mm
    AttnCache {
        xq: xq.to_vec(),
        kv: kv.to_vec(),
        ln_mean: mean,
        ln_rstd: rstd,
        qn,
        q,
        k,
        v,
        p,
        attn,
        nq,
        nk,
    }
}

/// Backward of [`Cln0::attn_fwd`]: returns (dxq, dkv) and accumulates the weight grads.
#[allow(clippy::too_many_arguments)]
fn attn_bwd(
    d: usize,
    heads: usize,
    c: &AttnCache,
    dout: &[f32],
    ln_w: &[f32],
    _ln_b: &[f32],
    wq: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
    dln_w: &mut [f32],
    dln_b: &mut [f32],
    dwq: &mut [f32],
    dwk: &mut [f32],
    dwv: &mut [f32],
    dwo: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
    let h = heads;
    let hd = d / heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let nq = c.nq;
    let nk = c.nk;
    // out = attn @ wo
    let dattn = mm_bwd(&c.attn, nq, d, wo, d, dout, dwo);
    // per head: dp = dattn_h @ v_h^T; dv_h = p_h^T @ dattn_h; ds = softmax_bwd(p, dp)
    let mut dq = vec![0f32; nq * d];
    let mut dk = vec![0f32; nk * d];
    let mut dv = vec![0f32; nk * d];
    for hi in 0..h {
        let off = hi * hd;
        for i in 0..nq {
            // dp_j = Σ_t dattn[i, off+t] * v[j, off+t]
            let mut dp = vec![0f32; nk];
            for j in 0..nk {
                let mut s = 0f32;
                for t in 0..hd {
                    s += dattn[i * d + off + t] * c.v[j * d + off + t];
                }
                dp[j] = s;
            }
            // softmax backward
            let mut dot = 0f32;
            for j in 0..nk {
                dot += c.p[(hi * nq + i) * nk + j] * dp[j];
            }
            let mut ds = vec![0f32; nk];
            for j in 0..nk {
                ds[j] = c.p[(hi * nq + i) * nk + j] * (dp[j] - dot);
            }
            for j in 0..nk {
                // dv[j] += p_ij * dattn[i]
                let pv = c.p[(hi * nq + i) * nk + j];
                for t in 0..hd {
                    dv[j * d + off + t] += pv * dattn[i * d + off + t];
                }
            }
            for t in 0..hd {
                // dq[i, off+t] = scale * Σ_j ds_j k[j, off+t]
                let mut s = 0f32;
                for j in 0..nk {
                    s += ds[j] * c.k[j * d + off + t];
                }
                dq[i * d + off + t] = s * scale;
            }
            for j in 0..nk {
                for t in 0..hd {
                    dk[j * d + off + t] += ds[j] * c.q[i * d + off + t] * scale;
                }
            }
        }
    }
    // projections
    let dqn = mm_bwd(&c.qn, nq, d, wq, d, &dq, dwq);
    // wk and wv act on the key/value input, so their weight gradients use `kv`,
    // not the projected k / v
    let dkv_k = mm_bwd(&c.kv, nk, d, wk, d, &dk, dwk);
    let dkv_v = mm_bwd(&c.kv, nk, d, wv, d, &dv, dwv);
    let mut dkv = dkv_k;
    for i in 0..dkv.len() {
        dkv[i] += dkv_v[i];
    }
    let dxq = ln_bwd(&c.xq, nq, d, ln_w, c.ln_mean.as_slice(), c.ln_rstd.as_slice(), &dqn, dln_w, dln_b);
    (dxq, dkv)
}


impl Cln0 {
    /// Forward one sample from its encoded graph (`flags`, `adj`, `mask`).
    pub fn forward(&self, g: &GraphInput, target: f32) -> (f32, Cln0Cache) {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let k = cfg.k;
        let mask: &[u8] = &g.mask;
        // the shared permutation-equivariant encoder
        let (h, enc) = enc_forward(
            d, l, cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, g,
        );

        // S_0 = E_S + CrossAttn(LN(E_S), H, H)
        let s0_ca = attn_fwd(self.cfg.d, self.cfg.heads, 
            &self.lat, &h, Some(mask), k, l, &self.ca_ln_w, &self.ca_ln_b, &self.ca_wq, &self.ca_wk,
            &self.ca_wv, &self.ca_wo,
        );
        let s0_out = mm(&s0_ca.attn, k, d, &self.ca_wo, d);
        let mut s: Vec<f32> = self.lat.iter().zip(s0_out.iter()).map(|(a, b)| a + b).collect();

        let mut cycles = Vec::with_capacity(cfg.cycles);
        for _ in 0..cfg.cycles {
            let ca = attn_fwd(self.cfg.d, self.cfg.heads, 
                &s, &h, Some(mask), k, l, &self.ca_ln_w, &self.ca_ln_b, &self.ca_wq, &self.ca_wk,
                &self.ca_wv, &self.ca_wo,
            );
            let a = mm(&ca.attn, k, d, &self.ca_wo, d);
            let u: Vec<f32> = s.iter().zip(a.iter()).map(|(x, y)| x + y).collect();
            let sa = attn_fwd(self.cfg.d, self.cfg.heads, 
                &u, &u, None, k, k, &self.sa_ln_w, &self.sa_ln_b, &self.sa_wq, &self.sa_wk, &self.sa_wv,
                &self.sa_wo,
            );
            let sa_out = mm(&sa.attn, k, d, &self.sa_wo, d);
            let v: Vec<f32> = u.iter().zip(sa_out.iter()).map(|(x, y)| x + y).collect();
            // MLP(LN(V))
            let (ln_v, mean, rstd) = ln_fwd(&v, k, d, &self.mlp_ln_w, &self.mlp_ln_b, EPS);
            let mut h1 = mm(&ln_v, k, d, &self.w1, cfg.d_ff);
            for i in 0..k {
                for j in 0..cfg.d_ff {
                    h1[i * cfg.d_ff + j] += self.b1[j];
                }
            }
            let h2: Vec<f32> = h1.iter().map(|x| silu(*x)).collect();
            let mut mlp_out = mm(&h2, k, cfg.d_ff, &self.w2, d);
            for i in 0..k {
                for j in 0..d {
                    mlp_out[i * d + j] += self.b2[j];
                }
            }
            let s_new: Vec<f32> = v.iter().zip(mlp_out.iter()).map(|(x, y)| x + y).collect();
            cycles.push(CycleCache {
                ca,
                sa,
                v,
                mlp_ln: (ln_v, mean, rstd),
                h1,
                h2,
            });
            s = s_new;
        }

        // decoder: mean over the K slots, then a linear to one logit
        let mut pooled = vec![0f32; d];
        for i in 0..k {
            for j in 0..d {
                pooled[j] += s[i * d + j];
            }
        }
        for j in 0..d {
            pooled[j] /= k as f32;
        }
        let logit: f32 = pooled.iter().zip(&self.dec_w).map(|(a, b)| a * b).sum::<f32>() + self.dec_b[0];
        let _ = target;
        let cache = Cln0Cache {
            g: g.clone(),
            enc,
            s0_ca,
            cycles,
            pooled,
        };
        (logit, cache)
    }

    /// Backward from a scalar gradient on the logit.
    pub fn backward(&self, c: &Cln0Cache, dlogit: f32) -> Cln0Grads {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let k = cfg.k;
        let ff = cfg.d_ff;
        let hops = cfg.enc_hops.max(1);
        let mut g = Cln0Grads {
            wf: vec![0f32; FLAGS * d],
            bf: vec![0f32; d],
            ws: vec![0f32; hops * d * d],
            wn: vec![0f32; hops * d * d],
            bh: vec![0f32; hops * d],
            lat: vec![0f32; k * d],
            ca_ln_w: vec![0f32; d],
            ca_ln_b: vec![0f32; d],
            ca_wq: vec![0f32; d * d],
            ca_wk: vec![0f32; d * d],
            ca_wv: vec![0f32; d * d],
            ca_wo: vec![0f32; d * d],
            sa_ln_w: vec![0f32; d],
            sa_ln_b: vec![0f32; d],
            sa_wq: vec![0f32; d * d],
            sa_wk: vec![0f32; d * d],
            sa_wv: vec![0f32; d * d],
            sa_wo: vec![0f32; d * d],
            mlp_ln_w: vec![0f32; d],
            mlp_ln_b: vec![0f32; d],
            w1: vec![0f32; d * ff],
            b1: vec![0f32; ff],
            w2: vec![0f32; ff * d],
            b2: vec![0f32; d],
            dec_w: vec![0f32; d],
            dec_b: vec![0f32; 1],
        };

        // decoder
        for j in 0..d {
            g.dec_w[j] += dlogit * c.pooled[j];
        }
        g.dec_b[0] += dlogit;
        let mut dpooled = vec![0f32; d];
        for j in 0..d {
            dpooled[j] = dlogit * self.dec_w[j];
        }
        // pooled = mean over K slots of S_T
        let mut ds = vec![0f32; k * d];
        for i in 0..k {
            for j in 0..d {
                ds[i * d + j] = dpooled[j] / k as f32;
            }
        }

        // gradient on H accumulated across every cycle's cross-attention and the init one
        let mut dh_acc = vec![0f32; l * d];
        // unroll the cycles in reverse
        for ci in (0..cfg.cycles).rev() {
            let cy = &c.cycles[ci];
            // S_{t+1} = V + MLP(LN(V)) → dV = ds, plus through the MLP
            let mut dv = ds.clone();
            // dmlp_out = ds
            let dh2 = mm_bwd(&cy.h2, k, ff, &self.w2, d, &ds, &mut g.w2);
            for i in 0..k {
                for j in 0..d {
                    g.b2[j] += ds[i * d + j];
                }
            }
            // silu backward on h1
            let dh1: Vec<f32> = dh2.iter().zip(&cy.h1).map(|(dy, x)| dy * silu_bwd_v(*x)).collect();
            let dln_v = mm_bwd(&cy.mlp_ln.0, k, d, &self.w1, ff, &dh1, &mut g.w1);
            for i in 0..k {
                for j in 0..ff {
                    g.b1[j] += dh1[i * ff + j];
                }
            }
            let dv_ln = ln_bwd(
                &cy.v, k, d, &self.mlp_ln_w, &cy.mlp_ln.1, &cy.mlp_ln.2, &dln_v, &mut g.mlp_ln_w,
                &mut g.mlp_ln_b,
            );
            for i in 0..dv.len() {
                dv[i] += dv_ln[i];
            }

            // V = U + SelfAttn(LN(U)) → dU = dV, plus through self-attention
            let mut du = dv.clone();
            let (du_sa, dkv_sa) = attn_bwd(self.cfg.d, self.cfg.heads, 
                &cy.sa, &dv, &self.sa_ln_w, &self.sa_ln_b, &self.sa_wq, &self.sa_wk, &self.sa_wv,
                &self.sa_wo, &mut g.sa_ln_w, &mut g.sa_ln_b, &mut g.sa_wq, &mut g.sa_wk,
                &mut g.sa_wv, &mut g.sa_wo,
            );
            // self-attention: the queries and the keys/values are the same tensor U, so
            // its gradient takes both the query and the key/value path
            for i in 0..du.len() {
                du[i] += du_sa[i] + dkv_sa[i];
            }

            // U = S_t + CrossAttn(LN(S_t), H, H) → dS_t = dU + through cross-attention,
            // and dH += dkv
            let (ds_ca, dkv) = attn_bwd(self.cfg.d, self.cfg.heads, 
                &cy.ca, &du, &self.ca_ln_w, &self.ca_ln_b, &self.ca_wq, &self.ca_wk, &self.ca_wv,
                &self.ca_wo, &mut g.ca_ln_w, &mut g.ca_ln_b, &mut g.ca_wq, &mut g.ca_wk,
                &mut g.ca_wv, &mut g.ca_wo,
            );
            let mut ds_new = du;
            for i in 0..ds_new.len() {
                ds_new[i] += ds_ca[i];
            }
            // dH += dkv from this cycle's cross-attention (every cycle reaches H)
            for i in 0..dh_acc.len() {
                dh_acc[i] += dkv[i];
            }
            ds = ds_new;
        }

        // S_0 = E_S + CrossAttn(LN(E_S), H, H): ds is now dS_0
        let (dlat_ca, dkv0) = attn_bwd(self.cfg.d, self.cfg.heads, 
            &c.s0_ca, &ds, &self.ca_ln_w, &self.ca_ln_b, &self.ca_wq, &self.ca_wk, &self.ca_wv,
            &self.ca_wo, &mut g.ca_ln_w, &mut g.ca_ln_b, &mut g.ca_wq, &mut g.ca_wk, &mut g.ca_wv,
            &mut g.ca_wo,
        );
        for i in 0..g.lat.len() {
            g.lat[i] = ds[i] + dlat_ca[i];
        }
        // dH from the initial cross-attention too
        let mut dh = dh_acc;
        for i in 0..dh.len() {
            dh[i] += dkv0[i];
        }
        // the shared permutation-equivariant encoder
        enc_backward(
            d, l, cfg.enc_hops.max(1), &self.ws, &self.wn, &c.enc, &c.g, &dh, &mut g.wf,
            &mut g.bf, &mut g.ws, &mut g.wn, &mut g.bh,
        );
        g
    }
}

// ---------------------------------------------------------------------------------------
// Looped Transformer baseline: one shared Transformer block applied `cycles` times to the
// full node-token sequence (no latent bottleneck). Same input encoding, same output head.
// ---------------------------------------------------------------------------------------

/// Shapes of a looped Transformer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopedConfig {
    pub slots: usize,
    pub d: usize,
    pub heads: usize,
    pub cycles: usize,
    pub d_ff: usize,
    /// message-passing rounds of the shared graph encoder (4 by default, see Cycle 004)
    pub enc_hops: usize,
}

impl LoopedConfig {
    pub fn small() -> LoopedConfig {
        LoopedConfig {
            slots: 32,
            d: 64,
            heads: 4,
            cycles: 8,
            d_ff: 256,
            enc_hops: 4,
        }
    }
}

pub struct Looped {
    pub cfg: LoopedConfig,
    pub wf: Vec<f32>,
    pub bf: Vec<f32>,
    pub ws: Vec<f32>,
    pub wn: Vec<f32>,
    pub bh: Vec<f32>,
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub dec_w: Vec<f32>,
    pub dec_b: Vec<f32>,
}

pub struct LoopedGrads {
    pub wf: Vec<f32>,
    pub bf: Vec<f32>,
    pub ws: Vec<f32>,
    pub wn: Vec<f32>,
    pub bh: Vec<f32>,
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub dec_w: Vec<f32>,
    pub dec_b: Vec<f32>,
}

impl LoopedGrads {
    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::new();
        for part in [
            &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, &self.ln1_w, &self.ln1_b,
            &self.wq, &self.wk, &self.wv, &self.wo, &self.ln2_w, &self.ln2_b, &self.w1,
            &self.b1, &self.w2, &self.b2, &self.dec_w, &self.dec_b,
        ] {
            v.extend_from_slice(part);
        }
        v
    }
}

struct LoopedCycle {
    a: AttnCache,
    h_mid: Vec<f32>,
    ln: (Vec<f32>, Vec<f32>, Vec<f32>),
    h1: Vec<f32>,
    h2: Vec<f32>,
}

pub struct LoopedCache {
    g: GraphInput,
    enc: EncCache,
    mask: Vec<u8>,
    n_active: usize,
    cycles: Vec<LoopedCycle>,
    pooled: Vec<f32>,
}

impl Looped {
    pub fn init(cfg: LoopedConfig, seed: u64) -> Looped {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let ff = cfg.d_ff;
        let hops = cfg.enc_hops.max(1);
        Looped {
            cfg,
            wf: init_vec(&mut rng, FLAGS * d, FLAGS),
            bf: vec![0f32; d],
            ws: init_vec(&mut rng, hops * d * d, d),
            wn: init_vec(&mut rng, hops * d * d, d),
            bh: vec![0f32; hops * d],
            ln1_w: vec![1f32; d],
            ln1_b: vec![0f32; d],
            wq: init_vec(&mut rng, d * d, d),
            wk: init_vec(&mut rng, d * d, d),
            wv: init_vec(&mut rng, d * d, d),
            wo: init_vec(&mut rng, d * d, d),
            ln2_w: vec![1f32; d],
            ln2_b: vec![0f32; d],
            w1: init_vec(&mut rng, d * ff, d),
            b1: vec![0f32; ff],
            w2: init_vec(&mut rng, ff * d, ff),
            b2: vec![0f32; d],
            dec_w: init_vec(&mut rng, d, d),
            dec_b: vec![0f32],
        }
    }

    /// The encoder output `H [L, d]` for a graph input (the shared equivariant encoder).
    pub fn encode(&self, g: &GraphInput) -> Vec<f32> {
        let (h, _) = enc_forward(
            self.cfg.d, self.cfg.slots, self.cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws,
            &self.wn, &self.bh, g,
        );
        h
    }

    pub fn n_params(&self) -> usize {
        let d = self.cfg.d;
        let ff = self.cfg.d_ff;
        let hops = self.cfg.enc_hops.max(1);
        FLAGS * d + d + hops * (2 * d * d + d) + 4 * d + 4 * d * d + 2 * d + d * ff + ff + ff * d
            + d + d + 1
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        for part in [
            &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, &self.ln1_w, &self.ln1_b,
            &self.wq, &self.wk, &self.wv, &self.wo, &self.ln2_w, &self.ln2_b, &self.w1,
            &self.b1, &self.w2, &self.b2, &self.dec_w, &self.dec_b,
        ] {
            v.extend_from_slice(part);
        }
        v
    }

    pub fn from_flat(cfg: LoopedConfig, flat: &[f32]) -> Looped {
        let d = cfg.d;
        let ff = cfg.d_ff;
        let mut p = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = flat[p..p + n].to_vec();
            p += n;
            v
        };
        let hops = cfg.enc_hops.max(1);
        Looped {
            cfg,
            wf: take(FLAGS * d),
            bf: take(d),
            ws: take(hops * d * d),
            wn: take(hops * d * d),
            bh: take(hops * d),
            ln1_w: take(d),
            ln1_b: take(d),
            wq: take(d * d),
            wk: take(d * d),
            wv: take(d * d),
            wo: take(d * d),
            ln2_w: take(d),
            ln2_b: take(d),
            w1: take(d * ff),
            b1: take(ff),
            w2: take(ff * d),
            b2: take(d),
            dec_w: take(d),
            dec_b: take(1),
        }
    }

    /// Forward one sample from its encoded graph (`flags`, `adj`, `mask`).
    pub fn forward(&self, g: &GraphInput) -> (f32, LoopedCache) {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let ff = cfg.d_ff;
        let mask: &[u8] = &g.mask;
        let (mut h, enc) = enc_forward(
            d, l, cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, g,
        );
        let mut cycles = Vec::with_capacity(cfg.cycles);
        for _ in 0..cfg.cycles {
            let a = attn_fwd(
                d, cfg.heads, &h, &h, Some(mask), l, l, &self.ln1_w, &self.ln1_b, &self.wq,
                &self.wk, &self.wv, &self.wo,
            );
            let ao = mm(&a.attn, l, d, &self.wo, d);
            let h_mid: Vec<f32> = h.iter().zip(ao.iter()).map(|(x, y)| x + y).collect();
            let (ln, mean, rstd) = ln_fwd(&h_mid, l, d, &self.ln2_w, &self.ln2_b, EPS);
            let mut h1 = mm(&ln, l, d, &self.w1, ff);
            for i in 0..l {
                for j in 0..ff {
                    h1[i * ff + j] += self.b1[j];
                }
            }
            let h2: Vec<f32> = h1.iter().map(|v| silu(*v)).collect();
            let mut mo = mm(&h2, l, ff, &self.w2, d);
            for i in 0..l {
                for j in 0..d {
                    mo[i * d + j] += self.b2[j];
                }
            }
            h = h_mid.iter().zip(mo.iter()).map(|(x, y)| x + y).collect();
            cycles.push(LoopedCycle {
                a,
                h_mid,
                ln: (ln, mean, rstd),
                h1,
                h2,
            });
        }
        let mut pooled = vec![0f32; d];
        let mut cnt = 0usize;
        for i in 0..l {
            if mask[i] != 0 {
                cnt += 1;
                for j in 0..d {
                    pooled[j] += h[i * d + j];
                }
            }
        }
        let cntf = cnt.max(1) as f32;
        for j in 0..d {
            pooled[j] /= cntf;
        }
        let logit: f32 = pooled.iter().zip(&self.dec_w).map(|(a, b)| a * b).sum::<f32>() + self.dec_b[0];
        (
            logit,
            LoopedCache {
                g: g.clone(),
                enc,
                mask: mask.to_vec(),
                n_active: cnt,
                cycles,
                pooled,
            },
        )
    }

    pub fn backward(&self, c: &LoopedCache, dlogit: f32) -> LoopedGrads {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let ff = cfg.d_ff;
        let hops = cfg.enc_hops.max(1);
        let mut g = LoopedGrads {
            wf: vec![0f32; FLAGS * d],
            bf: vec![0f32; d],
            ws: vec![0f32; hops * d * d],
            wn: vec![0f32; hops * d * d],
            bh: vec![0f32; hops * d],
            ln1_w: vec![0f32; d],
            ln1_b: vec![0f32; d],
            wq: vec![0f32; d * d],
            wk: vec![0f32; d * d],
            wv: vec![0f32; d * d],
            wo: vec![0f32; d * d],
            ln2_w: vec![0f32; d],
            ln2_b: vec![0f32; d],
            w1: vec![0f32; d * ff],
            b1: vec![0f32; ff],
            w2: vec![0f32; ff * d],
            b2: vec![0f32; d],
            dec_w: vec![0f32; d],
            dec_b: vec![0f32; 1],
        };
        for j in 0..d {
            g.dec_w[j] += dlogit * c.pooled[j];
        }
        g.dec_b[0] += dlogit;
        // pooled = mean over the active slots of the last H
        let mut dh = vec![0f32; l * d];
        let n_act = c.n_active.max(1) as f32;
        for j in 0..d {
            let dpool = dlogit * self.dec_w[j];
            for i in 0..l {
                if c.mask[i] != 0 {
                    dh[i * d + j] = dpool / n_act;
                }
            }
        }
        for ci in (0..cfg.cycles).rev() {
            let cy = &c.cycles[ci];
            let mut dh_mid = dh.clone();
            let dh2 = mm_bwd(&cy.h2, l, ff, &self.w2, d, &dh, &mut g.w2);
            for i in 0..l {
                for j in 0..d {
                    g.b2[j] += dh[i * d + j];
                }
            }
            let dh1: Vec<f32> = dh2.iter().zip(&cy.h1).map(|(dy, x)| dy * silu_bwd_v(*x)).collect();
            let dln = mm_bwd(&cy.ln.0, l, d, &self.w1, ff, &dh1, &mut g.w1);
            for i in 0..l {
                for j in 0..ff {
                    g.b1[j] += dh1[i * ff + j];
                }
            }
            let dh_ln = ln_bwd(
                &cy.h_mid, l, d, &self.ln2_w, &cy.ln.1, &cy.ln.2, &dln, &mut g.ln2_w, &mut g.ln2_b,
            );
            for i in 0..dh_mid.len() {
                dh_mid[i] += dh_ln[i];
            }
            // self-attention: queries and keys/values are the same H
            let (dq, dkv) = attn_bwd(
                d, cfg.heads, &cy.a, &dh_mid, &self.ln1_w, &self.ln1_b, &self.wq, &self.wk,
                &self.wv, &self.wo, &mut g.ln1_w, &mut g.ln1_b, &mut g.wq, &mut g.wk, &mut g.wv,
                &mut g.wo,
            );
            for i in 0..dh.len() {
                dh[i] = dh_mid[i] + dq[i] + dkv[i];
            }
        }
        enc_backward(
            d, l, cfg.enc_hops.max(1), &self.ws, &self.wn, &c.enc, &c.g, &dh, &mut g.wf,
            &mut g.bf, &mut g.ws, &mut g.wn, &mut g.bh,
        );
        g
    }
}

// ---------------------------------------------------------------------------------------
// Deep Transformer baseline (Cycle 006): a non-recurrent stack of ordinary Transformer
// blocks. Every block has its own parameters (no weight sharing across depth); the
// input encoder, mask, readout and loss are the same as the recurrent models.
// ---------------------------------------------------------------------------------------

/// Shapes of the deep (non-recurrent) Transformer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeepConfig {
    pub slots: usize,
    pub d: usize,
    pub heads: usize,
    /// number of independent blocks in the stack (no sharing)
    pub layers: usize,
    pub d_ff: usize,
    /// message-passing rounds of the shared graph encoder
    pub enc_hops: usize,
}

impl DeepConfig {
    pub fn small() -> DeepConfig {
        DeepConfig {
            slots: 32,
            d: 64,
            heads: 4,
            layers: 4,
            d_ff: 256,
            enc_hops: 4,
        }
    }
}

/// One Transformer block's parameters.
pub struct DeepLayer {
    pub ln1_w: Vec<f32>,
    pub ln1_b: Vec<f32>,
    pub wq: Vec<f32>,
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub ln2_w: Vec<f32>,
    pub ln2_b: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
}

pub struct Deep {
    pub cfg: DeepConfig,
    pub wf: Vec<f32>,
    pub bf: Vec<f32>,
    pub ws: Vec<f32>,
    pub wn: Vec<f32>,
    pub bh: Vec<f32>,
    pub layers: Vec<DeepLayer>,
    pub dec_w: Vec<f32>,
    pub dec_b: Vec<f32>,
}

pub struct DeepGrads {
    pub wf: Vec<f32>,
    pub bf: Vec<f32>,
    pub ws: Vec<f32>,
    pub wn: Vec<f32>,
    pub bh: Vec<f32>,
    pub layers: Vec<DeepLayer>,
    pub dec_w: Vec<f32>,
    pub dec_b: Vec<f32>,
}

impl DeepLayer {
    fn zeros(d: usize, ff: usize) -> DeepLayer {
        DeepLayer {
            ln1_w: vec![0f32; d],
            ln1_b: vec![0f32; d],
            wq: vec![0f32; d * d],
            wk: vec![0f32; d * d],
            wv: vec![0f32; d * d],
            wo: vec![0f32; d * d],
            ln2_w: vec![0f32; d],
            ln2_b: vec![0f32; d],
            w1: vec![0f32; d * ff],
            b1: vec![0f32; ff],
            w2: vec![0f32; ff * d],
            b2: vec![0f32; d],
        }
    }
}

impl DeepGrads {
    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::new();
        for part in [&self.wf, &self.bf, &self.ws, &self.wn, &self.bh] {
            v.extend_from_slice(part);
        }
        for l in &self.layers {
            for part in [
                &l.ln1_w, &l.ln1_b, &l.wq, &l.wk, &l.wv, &l.wo, &l.ln2_w, &l.ln2_b, &l.w1, &l.b1,
                &l.w2, &l.b2,
            ] {
                v.extend_from_slice(part);
            }
        }
        v.extend_from_slice(&self.dec_w);
        v.extend_from_slice(&self.dec_b);
        v
    }
}

struct DeepLayerCache {
    a: AttnCache,
    h_mid: Vec<f32>,
    ln: (Vec<f32>, Vec<f32>, Vec<f32>),
    h1: Vec<f32>,
    h2: Vec<f32>,
}

pub struct DeepCache {
    g: GraphInput,
    enc: EncCache,
    layers: Vec<DeepLayerCache>,
    pooled: Vec<f32>,
    mask: Vec<u8>,
    n_active: usize,
}

impl Deep {
    pub fn init(cfg: DeepConfig, seed: u64) -> Deep {
        let mut rng = Rng::new(seed);
        let d = cfg.d;
        let ff = cfg.d_ff;
        let hops = cfg.enc_hops.max(1);
        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            layers.push(DeepLayer {
                ln1_w: vec![1f32; d],
                ln1_b: vec![0f32; d],
                wq: init_vec(&mut rng, d * d, d),
                wk: init_vec(&mut rng, d * d, d),
                wv: init_vec(&mut rng, d * d, d),
                wo: init_vec(&mut rng, d * d, d),
                ln2_w: vec![1f32; d],
                ln2_b: vec![0f32; d],
                w1: init_vec(&mut rng, d * ff, d),
                b1: vec![0f32; ff],
                w2: init_vec(&mut rng, ff * d, ff),
                b2: vec![0f32; d],
            });
        }
        Deep {
            cfg,
            wf: init_vec(&mut rng, FLAGS * d, FLAGS),
            bf: vec![0f32; d],
            ws: init_vec(&mut rng, hops * d * d, d),
            wn: init_vec(&mut rng, hops * d * d, d),
            bh: vec![0f32; hops * d],
            layers,
            dec_w: init_vec(&mut rng, d, d),
            dec_b: vec![0f32],
        }
    }

    fn layer_params(d: usize, ff: usize) -> usize {
        4 * d + 4 * d * d + d * ff + ff + ff * d + d
    }

    pub fn n_params(&self) -> usize {
        let d = self.cfg.d;
        let ff = self.cfg.d_ff;
        let hops = self.cfg.enc_hops.max(1);
        FLAGS * d + d + hops * (2 * d * d + d) + self.cfg.layers * Self::layer_params(d, ff) + d + 1
    }

    pub fn to_flat(&self) -> Vec<f32> {
        let mut v = Vec::with_capacity(self.n_params());
        for part in [&self.wf, &self.bf, &self.ws, &self.wn, &self.bh] {
            v.extend_from_slice(part);
        }
        for l in &self.layers {
            for part in [
                &l.ln1_w, &l.ln1_b, &l.wq, &l.wk, &l.wv, &l.wo, &l.ln2_w, &l.ln2_b, &l.w1, &l.b1,
                &l.w2, &l.b2,
            ] {
                v.extend_from_slice(part);
            }
        }
        v.extend_from_slice(&self.dec_w);
        v.extend_from_slice(&self.dec_b);
        v
    }

    pub fn from_flat(cfg: DeepConfig, flat: &[f32]) -> Deep {
        let d = cfg.d;
        let ff = cfg.d_ff;
        let hops = cfg.enc_hops.max(1);
        let mut p = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = flat[p..p + n].to_vec();
            p += n;
            v
        };
        let wf = take(FLAGS * d);
        let bf = take(d);
        let ws = take(hops * d * d);
        let wn = take(hops * d * d);
        let bh = take(hops * d);
        let mut layers = Vec::with_capacity(cfg.layers);
        for _ in 0..cfg.layers {
            layers.push(DeepLayer {
                ln1_w: take(d),
                ln1_b: take(d),
                wq: take(d * d),
                wk: take(d * d),
                wv: take(d * d),
                wo: take(d * d),
                ln2_w: take(d),
                ln2_b: take(d),
                w1: take(d * ff),
                b1: take(ff),
                w2: take(ff * d),
                b2: take(d),
            });
        }
        let dec_w = take(d);
        let dec_b = take(1);
        Deep {
            cfg,
            wf,
            bf,
            ws,
            wn,
            bh,
            layers,
            dec_w,
            dec_b,
        }
    }

    /// The encoder output `H [L, d]` for a graph input (the shared equivariant encoder).
    pub fn encode(&self, g: &GraphInput) -> Vec<f32> {
        let (h, _) = enc_forward(
            self.cfg.d, self.cfg.slots, self.cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws,
            &self.wn, &self.bh, g,
        );
        h
    }

    /// Forward one sample from its encoded graph (`flags`, `adj`, `mask`).
    pub fn forward(&self, g: &GraphInput) -> (f32, DeepCache) {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let ff = cfg.d_ff;
        let mask: &[u8] = &g.mask;
        let (mut h, enc) = enc_forward(
            d, l, cfg.enc_hops.max(1), &self.wf, &self.bf, &self.ws, &self.wn, &self.bh, g,
        );
        let mut caches = Vec::with_capacity(cfg.layers);
        for lay in &self.layers {
            let a = attn_fwd(
                d, cfg.heads, &h, &h, Some(mask), l, l, &lay.ln1_w, &lay.ln1_b, &lay.wq, &lay.wk,
                &lay.wv, &lay.wo,
            );
            let ao = mm(&a.attn, l, d, &lay.wo, d);
            let h_mid: Vec<f32> = h.iter().zip(ao.iter()).map(|(x, y)| x + y).collect();
            let (ln, mean, rstd) = ln_fwd(&h_mid, l, d, &lay.ln2_w, &lay.ln2_b, EPS);
            let mut h1 = mm(&ln, l, d, &lay.w1, ff);
            for i in 0..l {
                for j in 0..ff {
                    h1[i * ff + j] += lay.b1[j];
                }
            }
            let h2: Vec<f32> = h1.iter().map(|v| silu(*v)).collect();
            let mut mo = mm(&h2, l, ff, &lay.w2, d);
            for i in 0..l {
                for j in 0..d {
                    mo[i * d + j] += lay.b2[j];
                }
            }
            h = h_mid.iter().zip(mo.iter()).map(|(x, y)| x + y).collect();
            caches.push(DeepLayerCache {
                a,
                h_mid,
                ln: (ln, mean, rstd),
                h1,
                h2,
            });
        }
        let mut pooled = vec![0f32; d];
        let mut cnt = 0usize;
        for i in 0..l {
            if mask[i] != 0 {
                cnt += 1;
                for j in 0..d {
                    pooled[j] += h[i * d + j];
                }
            }
        }
        let cntf = cnt.max(1) as f32;
        for j in 0..d {
            pooled[j] /= cntf;
        }
        let logit: f32 = pooled.iter().zip(&self.dec_w).map(|(a, b)| a * b).sum::<f32>() + self.dec_b[0];
        (
            logit,
            DeepCache {
                g: g.clone(),
                enc,
                layers: caches,
                pooled,
                mask: mask.to_vec(),
                n_active: cnt,
            },
        )
    }

    pub fn backward(&self, c: &DeepCache, dlogit: f32) -> DeepGrads {
        let cfg = &self.cfg;
        let l = cfg.slots;
        let d = cfg.d;
        let ff = cfg.d_ff;
        let mut g = DeepGrads {
            wf: vec![0f32; FLAGS * d],
            bf: vec![0f32; d],
            ws: vec![0f32; cfg.enc_hops.max(1) * d * d],
            wn: vec![0f32; cfg.enc_hops.max(1) * d * d],
            bh: vec![0f32; cfg.enc_hops.max(1) * d],
            layers: (0..cfg.layers).map(|_| DeepLayer::zeros(d, ff)).collect(),
            dec_w: vec![0f32; d],
            dec_b: vec![0f32; 1],
        };
        for j in 0..d {
            g.dec_w[j] += dlogit * c.pooled[j];
        }
        g.dec_b[0] += dlogit;
        // pooled = mean over the active slots of the last block's output
        let mut dh = vec![0f32; l * d];
        let n_act = c.n_active.max(1) as f32;
        for j in 0..d {
            let dpool = dlogit * self.dec_w[j];
            for i in 0..l {
                if c.mask[i] != 0 {
                    dh[i * d + j] = dpool / n_act;
                }
            }
        }
        for li in (0..cfg.layers).rev() {
            let cy = &c.layers[li];
            let lay = &self.layers[li];
            let gl = &mut g.layers[li];
            let mut dh_mid = dh.clone();
            let dh2 = mm_bwd(&cy.h2, l, ff, &lay.w2, d, &dh, &mut gl.w2);
            for i in 0..l {
                for j in 0..d {
                    gl.b2[j] += dh[i * d + j];
                }
            }
            let dh1: Vec<f32> = dh2.iter().zip(&cy.h1).map(|(dy, x)| dy * silu_bwd_v(*x)).collect();
            let dln = mm_bwd(&cy.ln.0, l, d, &lay.w1, ff, &dh1, &mut gl.w1);
            for i in 0..l {
                for j in 0..ff {
                    gl.b1[j] += dh1[i * ff + j];
                }
            }
            let dh_ln = ln_bwd(
                &cy.h_mid, l, d, &lay.ln2_w, &cy.ln.1, &cy.ln.2, &dln, &mut gl.ln2_w, &mut gl.ln2_b,
            );
            for i in 0..dh_mid.len() {
                dh_mid[i] += dh_ln[i];
            }
            // self-attention: queries and keys/values are the same tensor
            let (dq, dkv) = attn_bwd(
                d, cfg.heads, &cy.a, &dh_mid, &lay.ln1_w, &lay.ln1_b, &lay.wq, &lay.wk, &lay.wv,
                &lay.wo, &mut gl.ln1_w, &mut gl.ln1_b, &mut gl.wq, &mut gl.wk, &mut gl.wv,
                &mut gl.wo,
            );
            for i in 0..dh.len() {
                dh[i] = dh_mid[i] + dq[i] + dkv[i];
            }
        }
        enc_backward(
            d, l, cfg.enc_hops.max(1), &self.ws, &self.wn, &c.enc, &c.g, &dh, &mut g.wf,
            &mut g.bf, &mut g.ws, &mut g.wn, &mut g.bh,
        );
        g
    }
}
