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

#[derive(Clone, Copy, Debug)]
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

    /// ~5.2 M parameters (d 256, 6 layers, 8 heads, ff 768).
    pub fn small() -> Self {
        LlmConfig {
            vocab: 256,
            d_model: 256,
            n_layers: 6,
            n_heads: 8,
            d_ff: 768,
            seq: 128,
        }
    }

    /// ~14.3 M parameters (d 384, 6 layers, 6 heads, ff 1536).
    pub fn medium() -> Self {
        LlmConfig {
            vocab: 256,
            d_model: 384,
            n_layers: 6,
            n_heads: 6,
            d_ff: 1536,
            seq: 128,
        }
    }

    /// ~33.7 M parameters (d 512, 8 layers, 8 heads, ff 2048). About 330 MB of device
    /// memory for weights + gradients + activations, so it fits a 4 GB card.
    pub fn large() -> Self {
        LlmConfig {
            vocab: 256,
            d_model: 512,
            n_layers: 8,
            n_heads: 8,
            d_ff: 2048,
            seq: 128,
        }
    }

    /// ~113.5 M parameters (d 768, 12 layers, 12 heads, ff 3072). ~1.0 GB of device memory
    /// (weights + gradients + activations) and ~1.8 GB of host RAM for the flat parameter,
    /// AdamW moments and gradient vector; ~3.5 s/step at batch 8 / seq 128 on the 3050.
    pub fn xl() -> Self {
        LlmConfig {
            vocab: 256,
            d_model: 768,
            n_layers: 12,
            n_heads: 12,
            d_ff: 3072,
            seq: 128,
        }
    }

    /// Named preset: `tiny` / `small` / `medium` / `large` / `xl`.
    pub fn preset(name: &str) -> Option<LlmConfig> {
        match name {
            "tiny" => Some(LlmConfig::tiny()),
            "small" => Some(LlmConfig::small()),
            "medium" => Some(LlmConfig::medium()),
            "large" => Some(LlmConfig::large()),
            "xl" => Some(LlmConfig::xl()),
            _ => None,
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
    /// input to the final RMSNorm (the pre-norm value, which rmsnorm_bwd needs)
    pub x_last: Vec<f32>,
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

    let x_last = x.clone();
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
            x_last,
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

    // lm head: logits = hf @ embed^T, so d_hf = dlogits @ embed.
    // gemm_tc(a, b, m, n, k) wants b as (k, n) = (vocab, d): that is `embed` itself,
    // not its transpose (both have vocab*d elements, so a wrong layout is silent).
    let d_hf = gemm_tc(gpu, &dlogits, &w.embed, t, d, cfg.vocab).expect("d_hf");
    let dl_t = transpose(&dlogits, t, cfg.vocab); // [vocab, t]
    let mut d_embed = gemm_tc(gpu, &dl_t, &cache.hf, cfg.vocab, d, t).expect("d_embed");

    // rmsnorm_bwd takes the pre-norm input (x_last), not the normalised hf
    let (mut dx, d_norm_f) =
        llm::rmsnorm_bwd(gpu, &cache.x_last, &w.norm_f, &d_hf, &cache.rstd_f, t, d)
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
            // dQ = dS @ K: b must be K as (t, hd), not its transpose
            let mut dqh = gemm_tc(gpu, &ds, &kh, t, hd, t).expect("dQ");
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

// ---------------------------------------------------------------- checkpoints

/// Everything a run needs to continue: weights, AdamW moments, the sampler's RNG state
/// and the schedule settings the run was started with.
#[derive(Clone, Debug)]
pub struct LlmCkpt {
    pub cfg: LlmConfig,
    pub step: usize,
    /// total steps of the LR schedule (a resume warns if it changes)
    pub steps: usize,
    pub warmup: usize,
    pub lr: f32,
    /// sampler RNG state (window and timestep draws)
    pub rng: u64,
    pub flat: Vec<f32>,
    /// AdamW first and second moments, same order as `flat`
    pub m: Vec<f32>,
    pub v: Vec<f32>,
}

impl LlmCkpt {
    /// A resume is only meaningful if the model shape matches; returns why it does not.
    pub fn config_mismatch(&self, cfg: &LlmConfig) -> Option<String> {
        let a = &self.cfg;
        if a.vocab != cfg.vocab
            || a.d_model != cfg.d_model
            || a.n_layers != cfg.n_layers
            || a.n_heads != cfg.n_heads
            || a.d_ff != cfg.d_ff
            || a.seq != cfg.seq
        {
            return Some(format!(
                "checkpoint is vocab {} d {} layers {} heads {} ff {} seq {}, this run is vocab {} d {} layers {} heads {} ff {} seq {}",
                a.vocab, a.d_model, a.n_layers, a.n_heads, a.d_ff, a.seq,
                cfg.vocab, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.d_ff, cfg.seq
            ));
        }
        None
    }
}

/// Save everything: `LLMCKPT3`, 6 config u32, step / steps / warmup u32, lr f32, rng u64,
/// n u32, then n weights, n m and n v as f32 LE. Written to `<path>.tmp` and renamed, so
/// an interrupted save cannot leave a half-written checkpoint.
pub fn save_ckpt(path: &str, ck: &LlmCkpt) -> Result<(), String> {
    let n = ck.flat.len();
    if ck.m.len() != n || ck.v.len() != n {
        return Err(format!(
            "save_ckpt: {} weights, {} m, {} v",
            n,
            ck.m.len(),
            ck.v.len()
        ));
    }
    let mut buf = Vec::with_capacity(64 + n * 12);
    buf.extend_from_slice(b"LLMCKPT3");
    for v in [
        ck.cfg.vocab,
        ck.cfg.d_model,
        ck.cfg.n_layers,
        ck.cfg.n_heads,
        ck.cfg.d_ff,
        ck.cfg.seq,
        ck.step,
        ck.steps,
        ck.warmup,
    ] {
        buf.extend_from_slice(&(v as u32).to_le_bytes());
    }
    buf.extend_from_slice(&ck.lr.to_le_bytes());
    buf.extend_from_slice(&ck.rng.to_le_bytes());
    buf.extend_from_slice(&(n as u32).to_le_bytes());
    for set in [&ck.flat, &ck.m, &ck.v] {
        for v in set {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let tmp = format!("{path}.tmp");
    std::fs::write(&tmp, &buf).map_err(|e| format!("save {tmp}: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("rename {tmp} -> {path}: {e}"))
}

/// Read a checkpoint written by [`save_ckpt`]. `LLMCKPT2` (weights only, no moments) is
/// still accepted: m and v come back as zeros and the rng as 0.
pub fn load_ckpt(path: &str) -> Result<LlmCkpt, String> {
    let buf = std::fs::read(path).map_err(|e| format!("load {path}: {e}"))?;
    let v3 = buf.len() >= 64 && &buf[0..8] == b"LLMCKPT3";
    let v2 = buf.len() >= 44 && &buf[0..8] == b"LLMCKPT2";
    if !v3 && !v2 {
        return Err(format!("{path}: bad checkpoint magic (expected LLMCKPT3)"));
    }
    let u = |i: usize| -> u32 { u32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) };
    let f = |i: usize| -> f32 { f32::from_le_bytes([buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]) };
    let cfg = LlmConfig {
        vocab: u(8) as usize,
        d_model: u(12) as usize,
        n_layers: u(16) as usize,
        n_heads: u(20) as usize,
        d_ff: u(24) as usize,
        seq: u(28) as usize,
    };
    if v2 {
        let step = u(32) as usize;
        let n = u(36) as usize;
        if buf.len() < 40 + n * 4 {
            return Err("checkpoint truncated".to_string());
        }
        let mut flat = Vec::with_capacity(n);
        for i in 0..n {
            flat.push(f(40 + i * 4));
        }
        return Ok(LlmCkpt {
            cfg,
            step,
            steps: 0,
            warmup: 0,
            lr: 0.0,
            rng: 0,
            m: vec![0f32; n],
            v: vec![0f32; n],
            flat,
        });
    }
    let step = u(32) as usize;
    let steps = u(36) as usize;
    let warmup = u(40) as usize;
    let lr = f(44);
    let mut rng_bytes = [0u8; 8];
    rng_bytes.copy_from_slice(&buf[48..56]);
    let rng = u64::from_le_bytes(rng_bytes);
    let n = u(56) as usize;
    let need = 60 + n * 12;
    if buf.len() < need {
        return Err(format!(
            "checkpoint truncated: {} bytes, need {need} for {n} parameters",
            buf.len()
        ));
    }
    let take = |off: usize| -> Vec<f32> { (0..n).map(|i| f(off + i * 4)).collect() };
    Ok(LlmCkpt {
        cfg,
        step,
        steps,
        warmup,
        lr,
        rng,
        flat: take(60),
        m: take(60 + n * 4),
        v: take(60 + n * 8),
    })
}


// ---------------------------------------------------------------- generation

/// One step of incremental decoding: run the token at `pos` through the layers, using and
/// extending the per-layer KV cache (each cache is a flat `[pos, d]` buffer).
fn decode_step(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmWeights,
    token: u32,
    pos: usize,
    k_cache: &mut [Vec<f32>],
    v_cache: &mut [Vec<f32>],
) -> Vec<f32> {
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let f = cfg.d_ff;
    let scale = 1.0 / (hd as f32).sqrt();

    let mut x = llm::embed_gather(gpu, &w.embed, &[token], 1, d).expect("embed_gather");
    let positions = vec![pos; h];
    let (cos, sin) = llm::rope_tables(&positions, hd, 10000.0);

    for (li, lw) in w.layers.iter().enumerate() {
        let (h1, _r) = llm::rmsnorm_fwd(gpu, &x, &lw.attn_norm, 1, d, 1e-5).expect("rmsnorm");
        let q = lin_fwd(gpu, &h1, &lw.wq, 1, d, d);
        let k = lin_fwd(gpu, &h1, &lw.wk, 1, d, d);
        let v = lin_fwd(gpu, &h1, &lw.wv, 1, d, d);
        let qr = llm::rope_fwd(gpu, &q, &cos, &sin, h, hd).expect("rope q");
        let kr = llm::rope_fwd(gpu, &k, &cos, &sin, h, hd).expect("rope k");

        k_cache[li].extend_from_slice(&kr);
        v_cache[li].extend_from_slice(&v);
        let t = pos + 1;

        let mut attn_out = vec![0f32; d];
        for hh in 0..h {
            let qh: Vec<f32> = qr[hh * hd..(hh + 1) * hd].to_vec();
            let kh = head_slice(&k_cache[li], t, hh, h, hd);
            let vh = head_slice(&v_cache[li], t, hh, h, hd);
            let kt = transpose(&kh, t, hd);
            let mut s = gemm_tc(gpu, &qh, &kt, 1, t, hd).expect("scores");
            for v in s.iter_mut() {
                *v *= scale;
            }
            let p = llm::softmax_rows(gpu, &s, 1, t).expect("softmax");
            let oh = gemm_tc(gpu, &p, &vh, 1, hd, t).expect("attn out");
            attn_out[hh * hd..(hh + 1) * hd].copy_from_slice(&oh);
        }
        let proj = lin_fwd(gpu, &attn_out, &lw.wo, 1, d, d);
        let x_mid = add_into_mut(&x, &proj);

        let (h2, _r2) = llm::rmsnorm_fwd(gpu, &x_mid, &lw.mlp_norm, 1, d, 1e-5).expect("rmsnorm");
        let gate = lin_fwd(gpu, &h2, &lw.wgate, 1, d, f);
        let up = lin_fwd(gpu, &h2, &lw.wup, 1, d, f);
        let m = llm::swiglu_fwd(gpu, &gate, &up).expect("swiglu");
        let down = lin_fwd(gpu, &m, &lw.wdown, 1, f, d);
        x = add_into_mut(&x_mid, &down);
    }

    let (hf, _rf) = llm::rmsnorm_fwd(gpu, &x, &w.norm_f, 1, d, 1e-5).expect("rmsnorm f");
    let wt = transpose(&w.embed, cfg.vocab, d);
    gemm_tc(gpu, &hf, &wt, 1, cfg.vocab, d).expect("lm head")
}

fn sample_token(logits: &[f32], temperature: f32, top_k: usize, rng: &mut u64) -> u32 {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    let temp = if temperature > 0.0 { temperature } else { 1e-6 };
    let scaled: Vec<f32> = logits.iter().map(|v| v / temp).collect();
    order.sort_by(|&a, &b| scaled[b].partial_cmp(&scaled[a]).unwrap());
    let k = if top_k == 0 || top_k >= logits.len() {
        logits.len()
    } else {
        top_k
    };
    let top = &order[..k];
    let mx = scaled[top[0]];
    let mut sum = 0f32;
    let probs: Vec<f32> = top
        .iter()
        .map(|&i| {
            let e = (scaled[i] - mx).exp();
            sum += e;
            e
        })
        .collect();
    *rng = rng
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*rng >> 11) as f32) / ((1u64 << 53) as f32);
    let mut acc = 0f32;
    for (idx, p) in probs.iter().enumerate() {
        acc += p / sum;
        if u <= acc {
            return top[idx] as u32;
        }
    }
    top[top.len() - 1] as u32
}

/// Generate `max_new` tokens after `prompt` with a KV cache (greedy when
/// `temperature == 0`, otherwise top-k sampling).
pub fn generate(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmWeights,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    seed: u64,
) -> Vec<u32> {
    generate_with(gpu, cfg, w, prompt, max_new, temperature, top_k, seed, |_| {})
}

/// Same as [`generate`], calling `on_token(i)` after each token is produced (for a
/// progress bar).
#[allow(clippy::too_many_arguments)]
pub fn generate_with(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmWeights,
    prompt: &[u32],
    max_new: usize,
    temperature: f32,
    top_k: usize,
    seed: u64,
    mut on_token: impl FnMut(usize),
) -> Vec<u32> {
    let mut k_cache: Vec<Vec<f32>> = vec![Vec::new(); cfg.n_layers];
    let mut v_cache: Vec<Vec<f32>> = vec![Vec::new(); cfg.n_layers];
    let mut out: Vec<u32> = prompt.to_vec();
    let mut rng = seed.wrapping_mul(6364136223846793005).wrapping_add(1);

    // prefill: feed the prompt one token at a time (the cache makes it incremental)
    let mut logits = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        logits = decode_step(gpu, cfg, w, tok, pos, &mut k_cache, &mut v_cache);
    }
    let mut next = sample_token(&logits, temperature, top_k, &mut rng);
    out.push(next);
    on_token(1);
    for i in 1..max_new {
        let pos = prompt.len() + i - 1;
        logits = decode_step(gpu, cfg, w, next, pos, &mut k_cache, &mut v_cache);
        next = sample_token(&logits, temperature, top_k, &mut rng);
        out.push(next);
        on_token(1);
    }
    out
}

// =======================================================================================
// Device-resident path
//
// The host path above uploads and downloads around every op (~330 ops per sequence, each
// with a device-to-host sync). Here the weights are uploaded once per step, the
// activations stay in device buffers, and the gradient buffers are accumulated on the
// device across the batch: one download per step instead of thousands.
// =======================================================================================

use crate::gpu::{Buffer, CUdeviceptr};
use crate::kernels as k;

/// Device copy of the weights.
pub struct LlmDevLayer {
    pub attn_norm: Buffer,
    pub wq: Buffer,
    pub wk: Buffer,
    pub wv: Buffer,
    pub wo: Buffer,
    pub mlp_norm: Buffer,
    pub wgate: Buffer,
    pub wup: Buffer,
    pub wdown: Buffer,
}

pub struct LlmDev {
    pub embed: Buffer,   // [vocab, d]
    pub embed_t: Buffer, // [d, vocab] (lm head)
    pub norm_f: Buffer,  // [d]
    pub layers: Vec<LlmDevLayer>,
}

impl LlmDev {
    pub fn upload(gpu: &Gpu, cfg: &LlmConfig, w: &LlmWeights) -> Result<LlmDev, String> {
        let mut layers = Vec::with_capacity(w.layers.len());
        for l in &w.layers {
            layers.push(LlmDevLayer {
                attn_norm: Buffer::from_slice(gpu, &l.attn_norm)?,
                wq: Buffer::from_slice(gpu, &l.wq)?,
                wk: Buffer::from_slice(gpu, &l.wk)?,
                wv: Buffer::from_slice(gpu, &l.wv)?,
                wo: Buffer::from_slice(gpu, &l.wo)?,
                mlp_norm: Buffer::from_slice(gpu, &l.mlp_norm)?,
                wgate: Buffer::from_slice(gpu, &l.wgate)?,
                wup: Buffer::from_slice(gpu, &l.wup)?,
                wdown: Buffer::from_slice(gpu, &l.wdown)?,
            });
        }
        let embed = Buffer::from_slice(gpu, &w.embed)?;
        let embed_t = gpu.alloc(cfg.d_model * cfg.vocab)?;
        k::transpose_raw(gpu, embed.ptr(), embed_t.ptr(), cfg.vocab, cfg.d_model)?;
        Ok(LlmDev {
            embed,
            embed_t,
            norm_f: Buffer::from_slice(gpu, &w.norm_f)?,
            layers,
        })
    }
}

impl LlmDev {
    /// Every weight buffer in `to_flat` order (without the derived `embed_t`).
    pub fn each(&self) -> Vec<&Buffer> {
        let mut v = vec![&self.embed];
        for l in &self.layers {
            v.push(&l.attn_norm);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.mlp_norm);
            v.push(&l.wgate);
            v.push(&l.wup);
            v.push(&l.wdown);
        }
        v.push(&self.norm_f);
        v
    }

    /// Download the weights in `to_flat` order (checkpoint / sampling only).
    pub fn download(&self) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        for b in self.each() {
            out.extend_from_slice(&b.to_vec()?);
        }
        Ok(out)
    }

    /// Recompute the derived `embed_t` (lm head) after an in-place weight update.
    pub fn refresh_embed_t(&self, gpu: &Gpu, cfg: &LlmConfig) -> Result<(), String> {
        k::transpose_raw(gpu, self.embed.ptr(), self.embed_t.ptr(), cfg.vocab, cfg.d_model)
    }
}

/// Gradient buffers on the device, in the same order as [`LlmWeights::to_flat`].
pub struct LlmDevGrads {
    pub embed: Buffer,
    pub layers: Vec<LlmDevLayerGrads>,
    pub norm_f: Buffer,
}

pub struct LlmDevLayerGrads {
    pub attn_norm: Buffer,
    pub wq: Buffer,
    pub wk: Buffer,
    pub wv: Buffer,
    pub wo: Buffer,
    pub mlp_norm: Buffer,
    pub wgate: Buffer,
    pub wup: Buffer,
    pub wdown: Buffer,
}

impl LlmDevGrads {
    pub fn zeros(gpu: &Gpu, cfg: &LlmConfig) -> Result<LlmDevGrads, String> {
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LlmDevLayerGrads {
                attn_norm: Buffer::zeros(gpu, d)?,
                wq: Buffer::zeros(gpu, d * d)?,
                wk: Buffer::zeros(gpu, d * d)?,
                wv: Buffer::zeros(gpu, d * d)?,
                wo: Buffer::zeros(gpu, d * d)?,
                mlp_norm: Buffer::zeros(gpu, d)?,
                wgate: Buffer::zeros(gpu, d * f)?,
                wup: Buffer::zeros(gpu, d * f)?,
                wdown: Buffer::zeros(gpu, f * d)?,
            });
        }
        Ok(LlmDevGrads {
            embed: Buffer::zeros(gpu, cfg.vocab * d)?,
            layers,
            norm_f: Buffer::zeros(gpu, d)?,
        })
    }

    /// Every gradient buffer in `to_flat` order.
    pub fn each(&self) -> Vec<&Buffer> {
        let mut v = vec![&self.embed];
        for l in &self.layers {
            v.push(&l.attn_norm);
            v.push(&l.wq);
            v.push(&l.wk);
            v.push(&l.wv);
            v.push(&l.wo);
            v.push(&l.mlp_norm);
            v.push(&l.wgate);
            v.push(&l.wup);
            v.push(&l.wdown);
        }
        v.push(&self.norm_f);
        v
    }

    /// One download of the whole gradient vector, in `to_flat` order.
    pub fn download(&self) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        for b in self.each() {
            out.extend_from_slice(&b.to_vec()?);
        }
        Ok(out)
    }

    /// Upload a flat vector in `to_flat` order (used to restore the AdamW moments on
    /// `--resume`).
    pub fn from_flat(gpu: &Gpu, cfg: &LlmConfig, flat: &[f32]) -> Result<LlmDevGrads, String> {
        let g = LlmDevGrads::zeros(gpu, cfg)?;
        let mut off = 0usize;
        for b in g.each() {
            if off + b.len > flat.len() {
                return Err(format!(
                    "LlmDevGrads::from_flat: {} values is too short (needed {})",
                    flat.len(),
                    off + b.len
                ));
            }
            b.copy_from(&flat[off..off + b.len])?;
            off += b.len;
        }
        if off != flat.len() {
            return Err(format!(
                "LlmDevGrads::from_flat: {} values, expected {off}",
                flat.len()
            ));
        }
        Ok(g)
    }
}

/// Per-layer activations kept for the backward.
pub struct DevLayerCache {
    pub x_in: Buffer,
    pub h1: Buffer,
    pub rstd1: Buffer,
    pub qr: Buffer,
    pub kr: Buffer,
    pub v: Buffer,
    pub qt: Buffer, // [h, t, hd]
    pub kt: Buffer,
    pub vt: Buffer,
    pub p: Vec<Buffer>, // [h] of [t, t]
    pub attn: Buffer,   // [t, d]
    pub x_mid: Buffer,
    pub h2: Buffer,
    pub rstd2: Buffer,
    pub gate: Buffer,
    pub up: Buffer,
    pub m: Buffer,
}

pub struct DevCache {
    pub tokens: Vec<u32>,
    /// batch: number of sequences in this pass
    pub b: usize,
    /// tokens per sequence
    pub t: usize,
    pub tok: Buffer,
    pub cos: Buffer,
    pub sin: Buffer,
    pub layers: Vec<DevLayerCache>,
    pub x_final: Buffer,
    pub hf: Buffer,
    pub rstd_f: Buffer,
    pub logits: Buffer,
    pub dlogits: Buffer,
}

fn bits_of(tokens: &[u32]) -> Vec<f32> {
    tokens.iter().map(|&t| f32::from_bits(t)).collect()
}

fn dup_dev(gpu: &Gpu, b: &Buffer) -> Result<Buffer, String> {
    let out = gpu.alloc(b.len)?;
    b.copy_to(&out)?;
    Ok(out)
}

/// y = x @ w  ([t, i] @ [i, o])
fn lin_dev(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    y: &Buffer,
    t: usize,
    i: usize,
    o: usize,
) -> Result<(), String> {
    k::gemm_tc_raw(gpu, x.ptr(), w.ptr(), y.ptr(), t, o, i)
}

/// dx = dy @ w^T, dw_acc += x^T @ dy
#[allow(clippy::too_many_arguments)]
fn lin_bwd_dev(
    gpu: &Gpu,
    x: &Buffer,
    w: &Buffer,
    dy: &Buffer,
    dx: &Buffer,
    dw_acc: &Buffer,
    t: usize,
    i: usize,
    o: usize,
) -> Result<(), String> {
    let wt = gpu.alloc(o * i)?;
    k::transpose_raw(gpu, w.ptr(), wt.ptr(), i, o)?;
    k::gemm_tc_raw(gpu, dy.ptr(), wt.ptr(), dx.ptr(), t, i, o)?;
    let xt = gpu.alloc(i * t)?;
    k::transpose_raw(gpu, x.ptr(), xt.ptr(), t, i)?;
    let dw = gpu.alloc(i * o)?;
    k::gemm_tc_raw(gpu, xt.ptr(), dy.ptr(), dw.ptr(), i, o, t)?;
    k::add_f32_raw(gpu, dw_acc.ptr(), dw.ptr(), dw_acc.ptr(), i * o)
}

/// Forward over one sequence, entirely on the device. Returns the loss and the cache.
/// One small download (the per-row losses) per call.
pub fn forward_dev(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    tokens: &[u32],
    targets: &[u32],
) -> Result<(f32, DevCache), String> {
    let t = tokens.len();
    let acc = Buffer::zeros(gpu, 1)?;
    let c = forward_dev_batch(gpu, cfg, w, tokens, targets, 1, t, &acc)?;
    Ok((acc.to_vec()?[0], c))
}

/// Forward over `b` sequences of `t` tokens in one pass (`tokens`/`targets` are `b * t`).
///
/// Row-wise ops (RMSNorm, the linear layers, SwiGLU, RoPE, the lm head, cross-entropy)
/// see `rows = b * t`; attention runs one `[t, t]` block per (sequence, head), i.e. `b * h`
/// blocks, with the RoPE positions and the causal mask restarting at every sequence. The
/// loss (a mean over all `rows`) is **added** into `loss_acc` — nothing is downloaded.
pub fn forward_dev_batch(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    tokens: &[u32],
    targets: &[u32],
    b: usize,
    t: usize,
    loss_acc: &Buffer,
) -> Result<DevCache, String> {
    let rows = b * t;
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let f = cfg.d_ff;
    let scale = 1.0 / (hd as f32).sqrt();
    if b == 0 || t == 0 || tokens.len() != rows || targets.len() != rows {
        return Err(format!(
            "forward_dev_batch: need {b}x{t} tokens and targets, got {} / {}",
            tokens.len(),
            targets.len()
        ));
    }
    if loss_acc.len != 1 {
        return Err("forward_dev_batch: loss_acc must hold one float".to_string());
    }

    let tok = Buffer::from_slice(gpu, &bits_of(tokens))?;
    let tgt = Buffer::from_slice(gpu, &bits_of(targets))?;
    // RoPE positions restart at every sequence
    let mut positions = Vec::with_capacity(rows * h);
    for _bi in 0..b {
        for ti in 0..t {
            for _ in 0..h {
                positions.push(ti);
            }
        }
    }
    let (cos_h, sin_h) = llm::rope_tables(&positions, hd, 10000.0);
    let cos = Buffer::from_slice(gpu, &cos_h)?;
    let sin = Buffer::from_slice(gpu, &sin_h)?;

    let mut x = gpu.alloc(rows * d)?;
    llm::embed_gather_raw(gpu, w.embed.ptr(), tok.ptr(), x.ptr(), rows, d)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for li in 0..cfg.n_layers {
        let lw = &w.layers[li];
        let x_in = dup_dev(gpu, &x)?;
        let h1 = gpu.alloc(rows * d)?;
        let rstd1 = gpu.alloc(rows)?;
        llm::rmsnorm_fwd_raw(gpu, x_in.ptr(), lw.attn_norm.ptr(), h1.ptr(), rstd1.ptr(), rows, d, 1e-5)?;
        let q = gpu.alloc(rows * d)?;
        lin_dev(gpu, &h1, &lw.wq, &q, rows, d, d)?;
        let kk = gpu.alloc(rows * d)?;
        lin_dev(gpu, &h1, &lw.wk, &kk, rows, d, d)?;
        let v = gpu.alloc(rows * d)?;
        lin_dev(gpu, &h1, &lw.wv, &v, rows, d, d)?;
        let qr = gpu.alloc(rows * d)?;
        llm::rope_fwd_raw(gpu, q.ptr(), cos.ptr(), sin.ptr(), qr.ptr(), rows * h, hd)?;
        let kr = gpu.alloc(rows * d)?;
        llm::rope_fwd_raw(gpu, kk.ptr(), cos.ptr(), sin.ptr(), kr.ptr(), rows * h, hd)?;

        // [b*t, d] -> [b*h, t, hd]: one block per (sequence, head)
        let qt = gpu.alloc(rows * d)?;
        k::nhwc_to_bhnd_raw(gpu, qr.ptr(), qt.ptr(), rows * d, d, t, h, hd)?;
        let kt = gpu.alloc(rows * d)?;
        k::nhwc_to_bhnd_raw(gpu, kr.ptr(), kt.ptr(), rows * d, d, t, h, hd)?;
        let vt = gpu.alloc(rows * d)?;
        k::nhwc_to_bhnd_raw(gpu, v.ptr(), vt.ptr(), rows * d, d, t, h, hd)?;

        let mut p_all = Vec::with_capacity(b * h);
        let attn_t = gpu.alloc(rows * d)?;
        for blk in 0..b * h {
            let off = (blk * t * hd) as CUdeviceptr * 4;
            let kth = gpu.alloc(hd * t)?;
            k::transpose_raw(gpu, kt.ptr() + off, kth.ptr(), t, hd)?;
            let sc = gpu.alloc(t * t)?;
            k::gemm_tc_raw(gpu, qt.ptr() + off, kth.ptr(), sc.ptr(), t, t, hd)?;
            k::scale_f32_raw(gpu, sc.ptr(), sc.ptr(), t * t, scale)?;
            llm::causal_mask_raw(gpu, sc.ptr(), t, t)?;
            let p = gpu.alloc(t * t)?;
            llm::softmax_rows_raw(gpu, sc.ptr(), p.ptr(), t, t)?;
            let oh = gpu.alloc(t * hd)?;
            k::gemm_tc_raw(gpu, p.ptr(), vt.ptr() + off, oh.ptr(), t, hd, t)?;
            oh.copy_slice_to(0, &attn_t, blk * t * hd, t * hd)?;
            p_all.push(p);
        }
        let attn = gpu.alloc(rows * d)?;
        k::bhnd_to_nhwc_raw(gpu, attn_t.ptr(), attn.ptr(), rows * d, d, t, h, hd)?;
        let proj = gpu.alloc(rows * d)?;
        lin_dev(gpu, &attn, &lw.wo, &proj, rows, d, d)?;
        let x_mid = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, x_in.ptr(), proj.ptr(), x_mid.ptr(), rows * d)?;

        let h2 = gpu.alloc(rows * d)?;
        let rstd2 = gpu.alloc(rows)?;
        llm::rmsnorm_fwd_raw(gpu, x_mid.ptr(), lw.mlp_norm.ptr(), h2.ptr(), rstd2.ptr(), rows, d, 1e-5)?;
        let gate = gpu.alloc(rows * f)?;
        lin_dev(gpu, &h2, &lw.wgate, &gate, rows, d, f)?;
        let up = gpu.alloc(rows * f)?;
        lin_dev(gpu, &h2, &lw.wup, &up, rows, d, f)?;
        let m = gpu.alloc(rows * f)?;
        llm::swiglu_fwd_raw(gpu, gate.ptr(), up.ptr(), m.ptr(), rows * f)?;
        let down = gpu.alloc(rows * d)?;
        lin_dev(gpu, &m, &lw.wdown, &down, rows, f, d)?;
        let x_new = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, x_mid.ptr(), down.ptr(), x_new.ptr(), rows * d)?;
        x = x_new;

        layers.push(DevLayerCache {
            x_in,
            h1,
            rstd1,
            qr,
            kr,
            v,
            qt,
            kt,
            vt,
            p: p_all,
            attn,
            x_mid,
            h2,
            rstd2,
            gate,
            up,
            m,
        });
    }

    let hf = gpu.alloc(rows * d)?;
    let rstd_f = gpu.alloc(rows)?;
    llm::rmsnorm_fwd_raw(gpu, x.ptr(), w.norm_f.ptr(), hf.ptr(), rstd_f.ptr(), rows, d, 1e-5)?;
    let logits = gpu.alloc(rows * cfg.vocab)?;
    k::gemm_tc_raw(gpu, hf.ptr(), w.embed_t.ptr(), logits.ptr(), rows, cfg.vocab, d)?;
    let loss_buf = gpu.alloc(rows)?;
    let dlogits = gpu.alloc(rows * cfg.vocab)?;
    llm::cross_entropy_raw(gpu, logits.ptr(), tgt.ptr(), loss_buf.ptr(), dlogits.ptr(), rows, cfg.vocab)?;
    // the per-row losses already carry 1/rows, so their sum is the mean over b * t
    let row_sum = gpu.alloc(1)?;
    k::colsum_rows_raw(gpu, loss_buf.ptr(), row_sum.ptr(), rows, 1)?;
    k::add_f32_raw(gpu, loss_acc.ptr(), row_sum.ptr(), loss_acc.ptr(), 1)?;

    Ok(DevCache {
        tokens: tokens.to_vec(),
        b,
        t,
        tok,
        cos,
        sin,
        layers,
        x_final: x,
        hf,
        rstd_f,
        logits,
        dlogits,
    })
}

/// One sequence: [`forward_dev_batch`] with `b = 1`.
pub fn forward_dev_acc(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    tokens: &[u32],
    targets: &[u32],
    loss_acc: &Buffer,
) -> Result<DevCache, String> {
    let t = tokens.len();
    forward_dev_batch(gpu, cfg, w, tokens, targets, 1, t, loss_acc)
}

/// Backward over `b` sequences on the device (`rows = b * t`); `g` accumulates (call
/// `zeros` once per step). `dh_extra`, when given, is a `[rows, d]` device buffer added to
/// the gradient of the hidden state that feeds the lm head — the JEPA hook.
pub fn backward_dev_batch_with(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    c: &DevCache,
    g: &mut LlmDevGrads,
    dh_extra: Option<&Buffer>,
) -> Result<(), String> {
    let t = c.t;
    let rows = c.b * c.t;
    let d = cfg.d_model;
    let h = cfg.n_heads;
    let hd = cfg.head_dim();
    let f = cfg.d_ff;
    let scale = 1.0 / (hd as f32).sqrt();

    // lm head: d_hf = dlogits @ embed, d_embed += dlogits^T @ hf
    let d_hf = gpu.alloc(rows * d)?;
    k::gemm_tc_raw(gpu, c.dlogits.ptr(), w.embed.ptr(), d_hf.ptr(), rows, d, cfg.vocab)?;
    if let Some(extra) = dh_extra {
        if extra.len != rows * d {
            return Err(format!(
                "backward_dev_batch_with: dh_extra has {} values, expected {rows}x{d}",
                extra.len
            ));
        }
        k::add_f32_raw(gpu, d_hf.ptr(), extra.ptr(), d_hf.ptr(), rows * d)?;
    }
    let dl_t = gpu.alloc(cfg.vocab * rows)?;
    k::transpose_raw(gpu, c.dlogits.ptr(), dl_t.ptr(), rows, cfg.vocab)?;
    let d_embed_h = gpu.alloc(cfg.vocab * d)?;
    k::gemm_tc_raw(gpu, dl_t.ptr(), c.hf.ptr(), d_embed_h.ptr(), cfg.vocab, d, rows)?;
    k::add_f32_raw(gpu, g.embed.ptr(), d_embed_h.ptr(), g.embed.ptr(), cfg.vocab * d)?;

    let mut dx = gpu.alloc(rows * d)?;
    let d_norm_f = Buffer::zeros(gpu, d)?; // rmsnorm_bwd adds into dw
    llm::rmsnorm_bwd_raw(
        gpu,
        c.x_final.ptr(),
        w.norm_f.ptr(),
        d_hf.ptr(),
        dx.ptr(),
        d_norm_f.ptr(),
        c.rstd_f.ptr(),
        rows,
        d,
    )?;
    k::add_f32_raw(gpu, g.norm_f.ptr(), d_norm_f.ptr(), g.norm_f.ptr(), d)?;

    for li in (0..cfg.n_layers).rev() {
        let lw = &w.layers[li];
        let lg = &g.layers[li];
        let lc = &c.layers[li];

        // MLP
        let dm = gpu.alloc(rows * f)?;
        lin_bwd_dev(gpu, &lc.m, &lw.wdown, &dx, &dm, &lg.wdown, rows, f, d)?;
        let dgate = gpu.alloc(rows * f)?;
        let dup = gpu.alloc(rows * f)?;
        llm::swiglu_bwd_raw(gpu, lc.gate.ptr(), lc.up.ptr(), dm.ptr(), dgate.ptr(), dup.ptr(), rows * f)?;
        let dh2_g = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.h2, &lw.wgate, &dgate, &dh2_g, &lg.wgate, rows, d, f)?;
        let dh2_u = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.h2, &lw.wup, &dup, &dh2_u, &lg.wup, rows, d, f)?;
        let dh2 = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, dh2_g.ptr(), dh2_u.ptr(), dh2.ptr(), rows * d)?;
        let dx_mid_mlp = gpu.alloc(rows * d)?;
        let d_mlp_norm = Buffer::zeros(gpu, d)?; // rmsnorm_bwd adds into dw
        llm::rmsnorm_bwd_raw(
            gpu,
            lc.x_mid.ptr(),
            lw.mlp_norm.ptr(),
            dh2.ptr(),
            dx_mid_mlp.ptr(),
            d_mlp_norm.ptr(),
            lc.rstd2.ptr(),
            rows,
            d,
        )?;
        k::add_f32_raw(gpu, lg.mlp_norm.ptr(), d_mlp_norm.ptr(), lg.mlp_norm.ptr(), d)?;
        let dx_mid = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, dx.ptr(), dx_mid_mlp.ptr(), dx_mid.ptr(), rows * d)?;

        // attention
        let dattn = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.attn, &lw.wo, &dx_mid, &dattn, &lg.wo, rows, d, d)?;
        let dattn_t = gpu.alloc(rows * d)?;
        k::nhwc_to_bhnd_raw(gpu, dattn.ptr(), dattn_t.ptr(), rows * d, d, t, h, hd)?;
        let dqt = gpu.alloc(rows * d)?;
        let dkt = gpu.alloc(rows * d)?;
        let dvt = gpu.alloc(rows * d)?;
        for blk in 0..c.b * h {
            let off = (blk * t * hd) as CUdeviceptr * 4;
            let doh = dattn_t.ptr() + off;
            let ph = lc.p[blk].ptr();
            // dP = dout @ v^T
            let vht = gpu.alloc(hd * t)?;
            k::transpose_raw(gpu, lc.vt.ptr() + off, vht.ptr(), t, hd)?;
            let dp = gpu.alloc(t * t)?;
            k::gemm_tc_raw(gpu, doh, vht.ptr(), dp.ptr(), t, t, hd)?;
            // dV = p^T @ dout
            let pt = gpu.alloc(t * t)?;
            k::transpose_raw(gpu, ph, pt.ptr(), t, t)?;
            let dvh = gpu.alloc(t * hd)?;
            k::gemm_tc_raw(gpu, pt.ptr(), doh, dvh.ptr(), t, hd, t)?;
            // dS
            let ds = gpu.alloc(t * t)?;
            llm::softmax_bwd_raw(gpu, ph, dp.ptr(), ds.ptr(), t, t)?;
            // dQ = dS @ K * scale
            let dqh = gpu.alloc(t * hd)?;
            k::gemm_tc_raw(gpu, ds.ptr(), lc.kt.ptr() + off, dqh.ptr(), t, hd, t)?;
            k::scale_f32_raw(gpu, dqh.ptr(), dqh.ptr(), t * hd, scale)?;
            // dK = dS^T @ Q * scale
            let dst = gpu.alloc(t * t)?;
            k::transpose_raw(gpu, ds.ptr(), dst.ptr(), t, t)?;
            let dkh = gpu.alloc(t * hd)?;
            k::gemm_tc_raw(gpu, dst.ptr(), lc.qt.ptr() + off, dkh.ptr(), t, hd, t)?;
            k::scale_f32_raw(gpu, dkh.ptr(), dkh.ptr(), t * hd, scale)?;
            dqh.copy_slice_to(0, &dqt, blk * t * hd, t * hd)?;
            dkh.copy_slice_to(0, &dkt, blk * t * hd, t * hd)?;
            dvh.copy_slice_to(0, &dvt, blk * t * hd, t * hd)?;
        }
        let dq = gpu.alloc(rows * d)?;
        k::bhnd_to_nhwc_raw(gpu, dqt.ptr(), dq.ptr(), rows * d, d, t, h, hd)?;
        let dk = gpu.alloc(rows * d)?;
        k::bhnd_to_nhwc_raw(gpu, dkt.ptr(), dk.ptr(), rows * d, d, t, h, hd)?;
        let dv = gpu.alloc(rows * d)?;
        k::bhnd_to_nhwc_raw(gpu, dvt.ptr(), dv.ptr(), rows * d, d, t, h, hd)?;
        let dqr = gpu.alloc(rows * d)?;
        llm::rope_bwd_raw(gpu, dq.ptr(), c.cos.ptr(), c.sin.ptr(), dqr.ptr(), rows * h, hd)?;
        let dkr = gpu.alloc(rows * d)?;
        llm::rope_bwd_raw(gpu, dk.ptr(), c.cos.ptr(), c.sin.ptr(), dkr.ptr(), rows * h, hd)?;

        let dh1_q = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.h1, &lw.wq, &dqr, &dh1_q, &lg.wq, rows, d, d)?;
        let dh1_k = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.h1, &lw.wk, &dkr, &dh1_k, &lg.wk, rows, d, d)?;
        let dh1_v = gpu.alloc(rows * d)?;
        lin_bwd_dev(gpu, &lc.h1, &lw.wv, &dv, &dh1_v, &lg.wv, rows, d, d)?;
        let dh1 = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, dh1_q.ptr(), dh1_k.ptr(), dh1.ptr(), rows * d)?;
        k::add_f32_raw(gpu, dh1.ptr(), dh1_v.ptr(), dh1.ptr(), rows * d)?;

        let dx_in = gpu.alloc(rows * d)?;
        let d_attn_norm = Buffer::zeros(gpu, d)?; // rmsnorm_bwd adds into dw
        llm::rmsnorm_bwd_raw(
            gpu,
            lc.x_in.ptr(),
            lw.attn_norm.ptr(),
            dh1.ptr(),
            dx_in.ptr(),
            d_attn_norm.ptr(),
            lc.rstd1.ptr(),
            rows,
            d,
        )?;
        k::add_f32_raw(gpu, lg.attn_norm.ptr(), d_attn_norm.ptr(), lg.attn_norm.ptr(), d)?;

        let dx_new = gpu.alloc(rows * d)?;
        k::add_f32_raw(gpu, dx_mid.ptr(), dx_in.ptr(), dx_new.ptr(), rows * d)?;
        dx = dx_new;
    }

    llm::embed_scatter_add_raw(gpu, g.embed.ptr(), c.tok.ptr(), dx.ptr(), rows, d)?;
    Ok(())
}
/// Backward over one sequence on the device; `g` accumulates (call `zeros` once per step).
pub fn backward_dev(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    c: &DevCache,
    g: &mut LlmDevGrads,
) -> Result<(), String> {
    backward_dev_batch_with(gpu, cfg, w, c, g, None)
}

/// [`backward_dev_batch_with`] with the JEPA gradient hook.
pub fn backward_dev_with(
    gpu: &Gpu,
    cfg: &LlmConfig,
    w: &LlmDev,
    c: &DevCache,
    g: &mut LlmDevGrads,
    dh_extra: Option<&Buffer>,
) -> Result<(), String> {
    backward_dev_batch_with(gpu, cfg, w, c, g, dh_extra)
}

