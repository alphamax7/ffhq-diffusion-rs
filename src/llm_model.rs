//! A small decoder-only LLM (Llama-style: RMSNorm, RoPE, causal attention, SwiGLU,
//! tied embeddings) built from the kernels in `crate::llm` and `crate::kernels`.
//!
//! Everything is composed on the host side: each op is a GPU kernel, the activations are
//! downloaded between ops. That keeps the code short and obviously correct; the kernels
//! are the same ones the diffusion trainer uses.
//!
//! Shapes: tokens are `u32` in `0..vocab`; activations are row-major `[T, d]`.

use crate::gpu::Gpu;
use crate::kernels::gemm_tc;
use crate::llm;

pub struct LlmConfig {
    pub vocab: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub seq: usize,
}

impl LlmConfig {
    /// ~1.8M parameters, fits any 4 GB card comfortably.
    pub fn tiny() -> Self {
        LlmConfig {
            vocab: 256,
            d_model: 192,
            n_layers: 4,
            n_heads: 6,
            d_ff: 512,
            seq: 128,
        }
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub fn n_params(&self) -> usize {
        let d = self.d_model;
        let f = self.d_ff;
        let per_layer = 4 * d * d + 3 * d * f + 2 * d;
        self.vocab * d + self.n_layers * per_layer + d
    }
}

pub struct LayerW {
    pub attn_norm: Vec<f32>, // [d]
    pub wq: Vec<f32>,        // [d, d]  (in, out)
    pub wk: Vec<f32>,
    pub wv: Vec<f32>,
    pub wo: Vec<f32>,
    pub mlp_norm: Vec<f32>, // [d]
    pub wgate: Vec<f32>,    // [d, f]
    pub wup: Vec<f32>,      // [d, f]
    pub wdown: Vec<f32>,    // [f, d]
}

pub struct LlmWeights {
    pub embed: Vec<f32>, // [vocab, d]  (also the lm head, tied)
    pub layers: Vec<LayerW>,
    pub norm_f: Vec<f32>, // [d]
}

struct Rng(u64);
impl Rng {
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32) / 2147483648.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| (self.next_f32() - 0.5) * scale).collect()
    }
}

impl LlmWeights {
    pub fn init(cfg: &LlmConfig, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let s = 0.02f32;
        let layers = (0..cfg.n_layers)
            .map(|_| LayerW {
                attn_norm: vec![1.0; d],
                wq: rng.vec(d * d, s),
                wk: rng.vec(d * d, s),
                wv: rng.vec(d * d, s),
                wo: rng.vec(d * d, s),
                mlp_norm: vec![1.0; d],
                wgate: rng.vec(d * f, s),
                wup: rng.vec(d * f, s),
                wdown: rng.vec(f * d, s),
            })
            .collect();
        LlmWeights {
            embed: rng.vec(cfg.vocab * d, s),
            layers,
            norm_f: vec![1.0; d],
        }
    }

    /// Flat view of every parameter (for the optimiser and for checkpoints).
    pub fn to_flat(&self, cfg: &LlmConfig) -> Vec<f32> {
        let mut v = Vec::with_capacity(cfg.n_params());
        v.extend_from_slice(&self.embed);
        for l in &self.layers {
            v.extend_from_slice(&l.attn_norm);
            v.extend_from_slice(&l.wq);
            v.extend_from_slice(&l.wk);
            v.extend_from_slice(&l.wv);
            v.extend_from_slice(&l.wo);
            v.extend_from_slice(&l.mlp_norm);
            v.extend_from_slice(&l.wgate);
            v.extend_from_slice(&l.wup);
            v.extend_from_slice(&l.wdown);
        }
        v.extend_from_slice(&self.norm_f);
        v
    }

    pub fn from_flat(cfg: &LlmConfig, flat: &[f32]) -> Self {
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let mut i = 0usize;
        let mut take = |n: usize| -> Vec<f32> {
            let v = flat[i..i + n].to_vec();
            i += n;
            v
        };
        let embed = take(cfg.vocab * d);
        let layers = (0..cfg.n_layers)
            .map(|_| LayerW {
                attn_norm: take(d),
                wq: take(d * d),
                wk: take(d * d),
                wv: take(d * d),
                wo: take(d * d),
                mlp_norm: take(d),
                wgate: take(d * f),
                wup: take(d * f),
                wdown: take(f * d),
            })
            .collect();
        let norm_f = take(d);
        LlmWeights {
            embed,
            layers,
            norm_f,
        }
    }
}

// ---------------------------------------------------------------- helpers

fn transpose(a: &[f32], m: usize, n: usize) -> Vec<f32> {
    let mut t = vec![0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            t[j * m + i] = a[i * n + j];
        }
    }
    t
}

/// y = x @ w  with x [t, i], w [i, o]
fn lin_fwd(gpu: &Gpu, x: &[f32], w: &[f32], t: usize, i: usize, o: usize) -> Vec<f32> {
    gemm_tc(gpu, x, w, t, o, i).expect("gemm_tc fwd")
}

/// (dx, dw) for y = x @ w
fn lin_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    t: usize,
    i: usize,
    o: usize,
) -> (Vec<f32>, Vec<f32>) {
    let wt = transpose(w, i, o); // [o, i]
    let dx = gemm_tc(gpu, dy, &wt, t, i, o).expect("gemm_tc dx");
    let xt = transpose(x, t, i); // [i, t]
    let dw = gemm_tc(gpu, &xt, dy, i, o, t).expect("gemm_tc dw");
    (dx, dw)
}

fn add_into(dst: &mut [f32], src: &[f32]) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d += *s;
    }
}

fn add_into_mut(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// Extract head `h` of an activation laid out [T, H*hd] into a contiguous [T, hd].
fn head_slice(x: &[f32], t: usize, h: usize, n_heads: usize, hd: usize) -> Vec<f32> {
    let d = n_heads * hd;
    let mut out = Vec::with_capacity(t * hd);
    for ti in 0..t {
        let base = ti * d + h * hd;
        out.extend_from_slice(&x[base..base + hd]);
    }
    out
}

/// Scatter a [T, hd] head result back into a [T, H*hd] buffer.
fn head_put(dst: &mut [f32], src: &[f32], t: usize, h: usize, n_heads: usize, hd: usize) {
    let d = n_heads * hd;
    for ti in 0..t {
        let base = ti * d + h * hd;
        dst[base..base + hd].copy_from_slice(&src[ti * hd..(ti + 1) * hd]);
    }
}

// ---------------------------------------------------------------- forward / backward

pub struct LayerCache {
    pub x_in: Vec<f32>,
    pub h1: Vec<f32>,
    pub rstd1: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub qr: Vec<f32>,
    pub kr: Vec<f32>,
    pub p: Vec<f32>, // [H, T, T]
    pub attn_out: Vec<f32>,
    pub x_mid: Vec<f32>,
    pub h2: Vec<f32>,
    pub rstd2: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub m: Vec<f32>,
}

pub struct Cache {
    pub tokens: Vec<u32>,
    pub x_emb: Vec<f32>,
    pub layers: Vec<LayerCache>,
    pub hf: Vec<f32>,
    pub rstd_f: Vec<f32>,
    pub logits: Vec<f32>,
}

pub struct ForwardOut {
    pub loss: f32,
    pub logits: Vec<f32>,
    pub cache: Cache,
}

/// Forward pass over one sequence of `T` tokens; returns the loss against `targets`
/// (T targets, the next token for each position).
pub fn forward(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmWeights,
    tokens: &[u32],
    targets: &[u32],
) -> ForwardOut {
    let t = tokens.len();
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let f = cfg.d_ff;
    let scale = 1.0 / (hd as f32).sqrt();

    let x_emb = llm::embed_gather(gpu, &w.embed, tokens, t, d).expect("embed_gather");
    let mut x = x_emb.clone();

    // RoPE tables for T positions, repeated per head: rows = T*H
    let mut positions = Vec::with_capacity(t * h);
    for ti in 0..t {
        for _ in 0..h {
            positions.push(ti);
        }
    }
    let (cos, sin) = llm::rope_tables(&positions, hd, 10000.0);

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for lw in &w.layers {
        let x_in = x.clone();
        let (h1, rstd1) = llm::rmsnorm_fwd(gpu, &x_in, &lw.attn_norm, t, d, 1e-5).expect("rmsnorm");
        let q = lin_fwd(gpu, &h1, &lw.wq, t, d, d);
        let k = lin_fwd(gpu, &h1, &lw.wk, t, d, d);
        let v = lin_fwd(gpu, &h1, &lw.wv, t, d, d);
        let qr = llm::rope_fwd(gpu, &q, &cos, &sin, t * h, hd).expect("rope q");
        let kr = llm::rope_fwd(gpu, &k, &cos, &sin, t * h, hd).expect("rope k");

        // causal attention, per head
        let mut p_all = vec![0f32; h * t * t];
        let mut attn_out = vec![0f32; t * d];
        for hh in 0..h {
            let qh = head_slice(&qr, t, hh, h, hd);
            let kh = head_slice(&kr, t, hh, h, hd);
            let vh = head_slice(&v, t, hh, h, hd);
            let kt = transpose(&kh, t, hd); // [hd, T]
            let mut s = gemm_tc(gpu, &qh, &kt, t, t, hd).expect("scores");
            for v in s.iter_mut() {
                *v *= scale;
            }
            let s = llm::causal_mask(gpu, &s, t, t).expect("causal_mask");
            let p = llm::softmax_rows(gpu, &s, t, t).expect("softmax");
            let oh = gemm_tc(gpu, &p, &vh, t, hd, t).expect("attn out");
            p_all[hh * t * t..(hh + 1) * t * t].copy_from_slice(&p);
            head_put(&mut attn_out, &oh, t, hh, h, hd);
        }
        let proj = lin_fwd(gpu, &attn_out, &lw.wo, t, d, d);
        let x_mid = add_into_mut(&x_in, &proj);

        let (h2, rstd2) = llm::rmsnorm_fwd(gpu, &x_mid, &lw.mlp_norm, t, d, 1e-5).expect("rmsnorm");
        let gate = lin_fwd(gpu, &h2, &lw.wgate, t, d, f);
        let up = lin_fwd(gpu, &h2, &lw.wup, t, d, f);
        let m = llm::swiglu_fwd(gpu, &gate, &up).expect("swiglu");
        let down = lin_fwd(gpu, &m, &lw.wdown, t, f, d);
        x = add_into_mut(&x_mid, &down);

        layers.push(LayerCache {
            x_in,
            h1,
            rstd1,
            q,
            k,
            v,
            qr,
            kr,
            p: p_all,
            attn_out,
            x_mid,
            h2,
            rstd2,
            gate,
            up,
            m,
        });
    }

    let (hf, rstd_f) = llm::rmsnorm_fwd(gpu, &x, &w.norm_f, t, d, 1e-5).expect("rmsnorm f");
    let wt = transpose(&w.embed, cfg.vocab, d); // [d, vocab]
    let logits = gemm_tc(gpu, &hf, &wt, t, cfg.vocab, d).expect("lm head");
    let (loss, _dl) = llm::cross_entropy(gpu, &logits, targets, t, cfg.vocab).expect("cross_entropy");

    ForwardOut {
        loss,
        logits: logits.clone(),
        cache: Cache {
            tokens: tokens.to_vec(),
            x_emb,
            layers,
            hf,
            rstd_f,
            logits,
        },
    }
}

/// Backward pass; returns the flat gradient vector in the same order as
/// [`LlmWeights::to_flat`].
pub fn backward(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmWeights,
    cache: &Cache,
    targets: &[u32],
) -> Vec<f32> {
    let t = cache.tokens.len();
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let f = cfg.d_ff;
    let scale = 1.0 / (hd as f32).sqrt();

    // dlogits from the fused cross-entropy (it also returns the loss, which we ignore here)
    let (_, dlogits) =
        llm::cross_entropy(gpu, &cache.logits, targets, t, cfg.vocab).expect("cross_entropy");

    let mut grads = Vec::with_capacity(cfg.n_params());

    // lm head: logits = hf @ embed^T
    let embed_t = transpose(&w.embed, cfg.vocab, d); // [d, vocab]
    let d_hf = gemm_tc(gpu, &dlogits, &embed_t, t, d, cfg.vocab).expect("d_hf");
    let dl_t = transpose(&dlogits, t, cfg.vocab); // [vocab, t]
    let mut d_embed = gemm_tc(gpu, &dl_t, &cache.hf, cfg.vocab, d, t).expect("d_embed");

    let (mut dx, d_norm_f) = llm::rmsnorm_bwd(gpu, &cache.hf, &w.norm_f, &d_hf, &cache.rstd_f, t, d)
        .expect("rmsnorm_bwd f");

    let mut layer_grads: Vec<Vec<f32>> = vec![Vec::new(); cfg.n_layers];
    for li in (0..cfg.n_layers).rev() {
        let lc = &cache.layers[li];
        let lw = &w.layers[li];
        let mut g = Vec::with_capacity(4 * d * d + 3 * d * f + 2 * d);

        // ---- MLP: x = x_mid + m @ wdown
        let (dm, dwdown) = lin_bwd(gpu, &lc.m, &lw.wdown, &dx, t, f, d);
        let (dgate, dup) = llm::swiglu_bwd(gpu, &lc.gate, &lc.up, &dm).expect("swiglu bwd");
        let (dh2_g, dwgate) = lin_bwd(gpu, &lc.h2, &lw.wgate, &dgate, t, d, f);
        let (dh2_u, dwup) = lin_bwd(gpu, &lc.h2, &lw.wup, &dup, t, d, f);
        let dh2 = add_into_mut(&dh2_g, &dh2_u);
        let (dx_mid_mlp, d_mlp_norm) =
            llm::rmsnorm_bwd(gpu, &lc.x_mid, &lw.mlp_norm, &dh2, &lc.rstd2, t, d)
                .expect("rmsnorm_bwd 2");
        let mut dx_mid = add_into_mut(&dx, &dx_mid_mlp);

        // ---- attention: x_mid = x_in + attn_out @ wo
        let (dattn_out, dwo) = lin_bwd(gpu, &lc.attn_out, &lw.wo, &dx_mid, t, d, d);

        let mut dqr = vec![0f32; t * d];
        let mut dkr = vec![0f32; t * d];
        let mut dv = vec![0f32; t * d];
        for hh in 0..h {
            let qh = head_slice(&lc.qr, t, hh, h, hd);
            let kh = head_slice(&lc.kr, t, hh, h, hd);
            let vh = head_slice(&lc.v, t, hh, h, hd);
            let ph = &lc.p[hh * t * t..(hh + 1) * t * t];
            let doh = head_slice(&dattn_out, t, hh, h, hd);

            let vt = transpose(&vh, t, hd); // [hd, t]
            let dp = gemm_tc(gpu, &doh, &vt, t, t, hd).expect("dP");
            let pt = transpose(ph, t, t); // [t, t]
            let dvh = gemm_tc(gpu, &pt, &doh, t, hd, t).expect("dV");
            let ds = llm::softmax_bwd(gpu, ph, &dp, t, t).expect("softmax_bwd");
            let kt = transpose(&kh, t, hd);
            let mut dqh = gemm_tc(gpu, &ds, &kt, t, hd, t).expect("dQ");
            for v in dqh.iter_mut() {
                *v *= scale;
            }
            let dst = transpose(&ds, t, t);
            let mut dkh = gemm_tc(gpu, &dst, &qh, t, hd, t).expect("dK");
            for v in dkh.iter_mut() {
                *v *= scale;
            }
            head_put(&mut dqr, &dqh, t, hh, h, hd);
            head_put(&mut dkr, &dkh, t, hh, h, hd);
            head_put(&mut dv, &dvh, t, hh, h, hd);
        }

        // rope backward (transpose of the rotation)
        let mut positions = Vec::with_capacity(t * h);
        for ti in 0..t {
            for _ in 0..h {
                positions.push(ti);
            }
        }
        let (cos, sin) = llm::rope_tables(&positions, hd, 10000.0);
        let dq = llm::rope_bwd(gpu, &dqr, &cos, &sin, t * h, hd).expect("rope_bwd q");
        let dk = llm::rope_bwd(gpu, &dkr, &cos, &sin, t * h, hd).expect("rope_bwd k");

        let (dh1_q, dwq) = lin_bwd(gpu, &lc.h1, &lw.wq, &dq, t, d, d);
        let (dh1_k, dwk) = lin_bwd(gpu, &lc.h1, &lw.wk, &dk, t, d, d);
        let (dh1_v, dwv) = lin_bwd(gpu, &lc.h1, &lw.wv, &dv, t, d, d);
        let dh1 = add_into_mut(&add_into_mut(&dh1_q, &dh1_k), &dh1_v);
        let (dx_in_attn, d_attn_norm) =
            llm::rmsnorm_bwd(gpu, &lc.x_in, &lw.attn_norm, &dh1, &lc.rstd1, t, d)
                .expect("rmsnorm_bwd 1");

        add_into(&mut dx_mid, &dx_in_attn);
        dx = dx_mid;

        g.extend_from_slice(&d_attn_norm);
        g.extend_from_slice(&dwq);
        g.extend_from_slice(&dwk);
        g.extend_from_slice(&dwv);
        g.extend_from_slice(&dwo);
        g.extend_from_slice(&d_mlp_norm);
        g.extend_from_slice(&dwgate);
        g.extend_from_slice(&dwup);
        g.extend_from_slice(&dwdown);
        layer_grads[li] = g;
    }

    // embedding: gather backward (scatter-add)
    llm::embed_scatter_add(gpu, &mut d_embed, &cache.tokens, &dx, t, d).expect("embed scatter");

    grads.extend_from_slice(&d_embed);
    for g in layer_grads {
        grads.extend_from_slice(&g);
    }
    grads.extend_from_slice(&d_norm_f);
    grads
}

/// One AdamW step on the flat parameter vector.
pub fn adamw_step(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    step: usize,
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    wd: f32,
) {
    let bc1 = 1.0 - beta1.powi(step as i32);
    let bc2 = 1.0 - beta2.powi(step as i32);
    for i in 0..params.len() {
        let g = grads[i];
        m[i] = beta1 * m[i] + (1.0 - beta1) * g;
        v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        params[i] -= lr * (mh / (vh.sqrt() + eps) + wd * params[i]);
    }
}
