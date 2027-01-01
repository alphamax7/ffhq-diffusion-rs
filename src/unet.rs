//! The DDPM UNet forward pass, ported from `ffhq_diffusion/model.py`.
//!
//! Weights, one input and the expected output come from `tests/data/unet_parity.bin`,
//! written by the Python model with a fixed seed (see the README for the layout).

use std::collections::HashMap;

use crate::gpu::{Buffer, CUdeviceptr, Gpu};
use crate::kernels;
use crate::prof;

#[derive(Clone)]
pub struct UnetConfig {
    pub image_size: usize,
    pub base_channels: usize,
    pub time_dim: usize,
    pub heads: usize,
    pub num_res_blocks: usize,
    pub mults: Vec<usize>,
    pub in_ch: usize,
    pub out_ch: usize,
    pub attention_resolutions: Vec<usize>,
}

impl UnetConfig {
    pub fn n_levels(&self) -> usize {
        self.mults.len()
    }
    pub fn level_ch(&self, i: usize) -> usize {
        self.base_channels * self.mults[i]
    }
    pub fn level_res(&self, i: usize) -> usize {
        self.image_size >> i
    }
    pub fn has_attn(&self, res: usize) -> bool {
        self.attention_resolutions.contains(&res)
    }
}

pub struct ResBlockW {
    pub in_ch: usize,
    pub out_ch: usize,
    pub norm1_w: Vec<f32>,
    pub norm1_b: Vec<f32>,
    pub conv1_w: Vec<f32>,
    pub conv1_b: Vec<f32>,
    pub tp_w: Vec<f32>,
    pub tp_b: Vec<f32>,
    pub norm2_w: Vec<f32>,
    pub norm2_b: Vec<f32>,
    pub conv2_w: Vec<f32>,
    pub conv2_b: Vec<f32>,
    pub skip_w: Vec<f32>,
    pub skip_b: Vec<f32>,
}

pub struct AttnW {
    pub ch: usize,
    pub norm_w: Vec<f32>,
    pub norm_b: Vec<f32>,
    pub qkv_w: Vec<f32>,
    pub qkv_b: Vec<f32>,
    pub proj_w: Vec<f32>,
    pub proj_b: Vec<f32>,
}

pub enum Block {
    Res(ResBlockW),
    Attn(AttnW),
}

pub struct Unet {
    pub cfg: UnetConfig,
    pub time_w1: Vec<f32>,
    pub time_b1: Vec<f32>,
    pub time_w2: Vec<f32>,
    pub time_b2: Vec<f32>,
    pub init_w: Vec<f32>,
    pub init_b: Vec<f32>,
    pub down: Vec<Vec<Block>>,
    pub down_conv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub mid1: ResBlockW,
    pub mid_attn: AttnW,
    pub mid2: ResBlockW,
    pub up: Vec<Vec<Block>>,
    pub up_conv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub final_norm_w: Vec<f32>,
    pub final_norm_b: Vec<f32>,
    pub final_w: Vec<f32>,
    pub final_b: Vec<f32>,
}

struct Reader<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn u32(&mut self) -> usize {
        let v = u32::from_le_bytes(self.d[self.p..self.p + 4].try_into().unwrap()) as usize;
        self.p += 4;
        v
    }
    fn f32s(&mut self) -> Vec<f32> {
        let n = self.u32();
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let b = self.d[self.p + i * 4..self.p + i * 4 + 4].try_into().unwrap();
            v.push(f32::from_le_bytes(b));
        }
        self.p += n * 4;
        v
    }
}

fn read_res(r: &mut Reader, in_ch: usize, out_ch: usize) -> ResBlockW {
    ResBlockW {
        in_ch,
        out_ch,
        norm1_w: r.f32s(),
        norm1_b: r.f32s(),
        conv1_w: r.f32s(),
        conv1_b: r.f32s(),
        tp_w: r.f32s(),
        tp_b: r.f32s(),
        norm2_w: r.f32s(),
        norm2_b: r.f32s(),
        conv2_w: r.f32s(),
        conv2_b: r.f32s(),
        skip_w: r.f32s(),
        skip_b: r.f32s(),
    }
}

fn read_attn(r: &mut Reader, ch: usize) -> AttnW {
    AttnW {
        ch,
        norm_w: r.f32s(),
        norm_b: r.f32s(),
        qkv_w: r.f32s(),
        qkv_b: r.f32s(),
        proj_w: r.f32s(),
        proj_b: r.f32s(),
    }
}

/// Load the model, the test input, the timestep and the expected output.
pub fn load_with_io(bytes: &[u8]) -> Result<(Unet, Vec<f32>, f32, Vec<f32>), String> {
    let mut r = Reader { d: bytes, p: 0 };

    let n_attn = r.u32();
    let mut attention_resolutions = Vec::new();
    for _ in 0..n_attn {
        attention_resolutions.push(r.u32());
    }
    let image_size = r.u32();
    let base_channels = r.u32();
    let time_dim = r.u32();
    let heads = r.u32();
    let num_res_blocks = r.u32();
    let n_mults = r.u32();
    let mut mults = Vec::new();
    for _ in 0..n_mults {
        mults.push(r.u32());
    }
    let in_ch = r.u32();
    let out_ch = r.u32();

    let cfg = UnetConfig {
        image_size,
        base_channels,
        time_dim,
        heads,
        num_res_blocks,
        mults,
        in_ch,
        out_ch,
        attention_resolutions,
    };

    let time_w1 = r.f32s();
    let time_b1 = r.f32s();
    let time_w2 = r.f32s();
    let time_b2 = r.f32s();
    let init_w = r.f32s();
    let init_b = r.f32s();

    let nl = cfg.n_levels();
    let mut down: Vec<Vec<Block>> = Vec::new();
    let mut down_conv: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::new();
    for i in 0..nl {
        let mut ch_in = if i == 0 { cfg.base_channels } else { cfg.level_ch(i - 1) };
        let ch_out = cfg.level_ch(i);
        let mut blocks = Vec::new();
        for _ in 0..cfg.num_res_blocks {
            // model.py does `ch = out_ch` after each block, so only the first one
            // changes the channel count; the rest are in == out (identity skip).
            blocks.push(Block::Res(read_res(&mut r, ch_in, ch_out)));
            ch_in = ch_out;
        }
        if cfg.has_attn(cfg.level_res(i)) {
            blocks.push(Block::Attn(read_attn(&mut r, ch_out)));
        }
        down.push(blocks);
        if i < nl - 1 {
            let w = r.f32s();
            let b = r.f32s();
            down_conv.push(Some((w, b)));
        } else {
            down_conv.push(None);
        }
    }

    let ch_last = cfg.level_ch(nl - 1);
    let mid1 = read_res(&mut r, ch_last, ch_last);
    let mid_attn = read_attn(&mut r, ch_last);
    let mid2 = read_res(&mut r, ch_last, ch_last);

    let mut up: Vec<Vec<Block>> = Vec::new();
    let mut up_conv: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::new();
    let mut cur_ch = ch_last;
    for idx in 0..nl {
        let i = nl - 1 - idx;
        let skip_ch = cfg.level_ch(i);
        let out_ch_l = skip_ch;
        let mut blocks = Vec::new();
        blocks.push(Block::Res(read_res(&mut r, cur_ch + skip_ch, out_ch_l)));
        blocks.push(Block::Res(read_res(&mut r, out_ch_l, out_ch_l)));
        if cfg.has_attn(cfg.level_res(i)) {
            blocks.push(Block::Attn(read_attn(&mut r, out_ch_l)));
        }
        up.push(blocks);
        if i > 0 {
            let w = r.f32s();
            let b = r.f32s();
            up_conv.push(Some((w, b)));
        } else {
            up_conv.push(None);
        }
        cur_ch = out_ch_l;
    }

    let final_norm_w = r.f32s();
    let final_norm_b = r.f32s();
    let final_w = r.f32s();
    let final_b = r.f32s();

    let x = r.f32s();
    let t = r.f32s()[0];
    let y = r.f32s();

    let m = Unet {
        cfg,
        time_w1,
        time_b1,
        time_w2,
        time_b2,
        init_w,
        init_b,
        down,
        down_conv,
        mid1,
        mid_attn,
        mid2,
        up,
        up_conv,
        final_norm_w,
        final_norm_b,
        final_w,
        final_b,
    };
    Ok((m, x, t, y))
}

fn groups_for(c: usize) -> usize {
    for g in (1..=8).rev() {
        if c % g == 0 {
            return g;
        }
    }
    1
}

fn heads_for(c: usize, max_heads: usize) -> usize {
    for h in (1..=max_heads.min(c)).rev() {
        if c % h == 0 {
            return h;
        }
    }
    1
}

fn silu_scalar(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// y[o] = sum_i w[o * in_dim + i] * x[i] + b[o]
fn linear_host(x: &[f32], w: &[f32], b: &[f32], out: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0f32; out];
    for o in 0..out {
        let mut acc = b[o];
        for i in 0..in_dim {
            acc += w[o * in_dim + i] * x[i];
        }
        y[o] = acc;
    }
    y
}

fn time_embedding(m: &Unet, t: f32) -> Vec<f32> {
    let td = m.cfg.time_dim;
    let half = td / 2;
    let mut emb = vec![0f32; td];
    for i in 0..half {
        let f = -(10000.0f32).ln() * i as f32 / (half as f32 - 1.0);
        let arg = t * f.exp();
        emb[i] = arg.sin();
        emb[half + i] = arg.cos();
    }
    let h1 = linear_host(&emb, &m.time_w1, &m.time_b1, td * 4, td);
    let h1: Vec<f32> = h1.into_iter().map(silu_scalar).collect();
    linear_host(&h1, &m.time_w2, &m.time_b2, td, td * 4)
}

fn gn(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<Vec<f32>, String> {
    Ok(kernels::group_norm_fwd(gpu, x, w, b, n, c, h, wd, groups_for(c), 1e-5)?.0)
}

fn add(a: &[f32], b: &[f32]) -> Vec<f32> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// 3x3 conv forward, fp32 or tensor-core (tf32) depending on `tc`.
fn conv3(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    tc: bool,
) -> Result<Vec<f32>, String> {
    if tc {
        kernels::conv2d_fwd_tc(gpu, x, w, b, n, cin, h, wd, cout)
    } else {
        kernels::conv2d_fwd(gpu, x, w, b, n, cin, h, wd, cout)
    }
}

fn resblock_fwd(
    gpu: &Gpu,
    rb: &ResBlockW,
    x: &[f32],
    temb: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    tc: bool,
) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let x1 = kernels::group_norm_silu_fwd(
        gpu, x, &rb.norm1_w, &rb.norm1_b, n, rb.in_ch, h, wd, groups_for(rb.in_ch), 1e-5,
    )?
    .0;
    let mut y = conv3(gpu, &x1, &rb.conv1_w, &rb.conv1_b, n, rb.in_ch, h, wd, rb.out_ch, tc)?;

    let t_silu: Vec<f32> = temb.iter().map(|v| silu_scalar(*v)).collect();
    let tp = linear_host(&t_silu, &rb.tp_w, &rb.tp_b, rb.out_ch, t_silu.len());
    for (i, v) in y.iter_mut().enumerate() {
        let c = (i / hw) % rb.out_ch;
        *v += tp[c];
    }

    let y2 = kernels::group_norm_silu_fwd(
        gpu, &y, &rb.norm2_w, &rb.norm2_b, n, rb.out_ch, h, wd, groups_for(rb.out_ch), 1e-5,
    )?
    .0;
    let y3 = conv3(gpu, &y2, &rb.conv2_w, &rb.conv2_b, n, rb.out_ch, h, wd, rb.out_ch, tc)?;

    let skip = if rb.skip_w.is_empty() {
        x.to_vec()
    } else {
        kernels::conv1x1(gpu, x, &rb.skip_w, &rb.skip_b, n, rb.in_ch, hw, rb.out_ch)?
    };
    Ok(add(&y3, &skip))
}

fn attn_block_fwd(
    gpu: &Gpu,
    aw: &AttnW,
    x: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    max_heads: usize,
) -> Result<Vec<f32>, String> {
    let ch = aw.ch;
    let hw = h * wd;
    let normed = gn(gpu, x, &aw.norm_w, &aw.norm_b, n, ch, h, wd)?;

    // qkv weight is (3*ch, ch); split into q, k, v row blocks
    let rows = |r0: usize, r1: usize| -> Vec<f32> { aw.qkv_w[r0 * ch..r1 * ch].to_vec() };
    let wq = rows(0, ch);
    let wk = rows(ch, 2 * ch);
    let wv = rows(2 * ch, 3 * ch);
    let bq = aw.qkv_b[0..ch].to_vec();
    let bk = aw.qkv_b[ch..2 * ch].to_vec();
    let bv = aw.qkv_b[2 * ch..3 * ch].to_vec();

    let q = kernels::conv1x1(gpu, &normed, &wq, &bq, n, ch, hw, ch)?;
    let k = kernels::conv1x1(gpu, &normed, &wk, &bk, n, ch, hw, ch)?;
    let v = kernels::conv1x1(gpu, &normed, &wv, &bv, n, ch, hw, ch)?;

    let heads = heads_for(ch, max_heads);
    let d = ch / heads;
    let qt = kernels::nchw_to_bhnd(gpu, &q, n, ch, h, wd, heads)?;
    let kt = kernels::nchw_to_bhnd(gpu, &k, n, ch, h, wd, heads)?;
    let vt = kernels::nchw_to_bhnd(gpu, &v, n, ch, h, wd, heads)?;

    let out = kernels::attention_fwd(gpu, &qt, &kt, &vt, n * heads, hw, d)?;
    let out = kernels::bhnd_to_nchw(gpu, &out, n, ch, h, wd, heads)?;
    let proj = kernels::conv1x1(gpu, &out, &aw.proj_w, &aw.proj_b, n, ch, hw, ch)?;
    Ok(add(x, &proj))
}

fn concat_channels(a: &[f32], ca: usize, b: &[f32], cb: usize, n: usize, hw: usize) -> Vec<f32> {
    let mut out = vec![0f32; n * (ca + cb) * hw];
    for ni in 0..n {
        let a_off = ni * ca * hw;
        let b_off = ni * cb * hw;
        let o_off = ni * (ca + cb) * hw;
        out[o_off..o_off + ca * hw].copy_from_slice(&a[a_off..a_off + ca * hw]);
        out[o_off + ca * hw..o_off + (ca + cb) * hw].copy_from_slice(&b[b_off..b_off + cb * hw]);
    }
    out
}

/// Run the UNet forward on x (n, in_ch, image_size, image_size) at timestep t.
pub fn forward(gpu: &Gpu, m: &Unet, x: &[f32], t: f32, tc: bool) -> Result<Vec<f32>, String> {
    let cfg = &m.cfg;
    let h0 = cfg.image_size;
    let n = x.len() / (cfg.in_ch * h0 * h0);
    let temb = time_embedding(m, t);

    let mut h = conv3(gpu, x, &m.init_w, &m.init_b, n, cfg.in_ch, h0, h0, cfg.base_channels, tc)?;

    let mut skips: Vec<Vec<f32>> = Vec::new();
    let mut res = h0;
    for level in 0..cfg.n_levels() {
        for block in &m.down[level] {
            h = match block {
                Block::Res(rb) => resblock_fwd(gpu, rb, &h, &temb, n, res, res, tc)?,
                Block::Attn(aw) => attn_block_fwd(gpu, aw, &h, n, res, res, cfg.heads)?,
            };
        }
        skips.push(h.clone());
        if let Some((w, b)) = &m.down_conv[level] {
            let c = cfg.level_ch(level);
            h = kernels::conv3x3_s2(gpu, &h, w, b, n, c, res, res, c)?;
            res /= 2;
        }
    }

    h = resblock_fwd(gpu, &m.mid1, &h, &temb, n, res, res, tc)?;
    h = attn_block_fwd(gpu, &m.mid_attn, &h, n, res, res, cfg.heads)?;
    h = resblock_fwd(gpu, &m.mid2, &h, &temb, n, res, res, tc)?;

    let mut cur_ch = cfg.level_ch(cfg.n_levels() - 1);
    for idx in 0..cfg.n_levels() {
        let level = cfg.n_levels() - 1 - idx;
        let skip = skips.pop().ok_or("unet: skip stack underflow")?;
        let skip_ch = cfg.level_ch(level);
        h = concat_channels(&h, cur_ch, &skip, skip_ch, n, res * res);
        cur_ch += skip_ch;
        for block in &m.up[idx] {
            h = match block {
                Block::Res(rb) => {
                    cur_ch = rb.out_ch;
                    resblock_fwd(gpu, rb, &h, &temb, n, res, res, tc)?
                }
                Block::Attn(aw) => attn_block_fwd(gpu, aw, &h, n, res, res, cfg.heads)?,
            };
        }
        if let Some((w, b)) = &m.up_conv[idx] {
            h = kernels::upsample2x(gpu, &h, n, cur_ch, res, res)?;
            res *= 2;
            h = conv3(gpu, &h, w, b, n, cur_ch, res, res, cur_ch, tc)?;
        }
    }

    h = kernels::group_norm_silu_fwd(
        gpu, &h, &m.final_norm_w, &m.final_norm_b, n, cur_ch, res, res, groups_for(cur_ch), 1e-5,
    )?
    .0;
    conv3(gpu, &h, &m.final_w, &m.final_b, n, cur_ch, res, res, cfg.out_ch, tc)
}
// ---------------------------------------------------------------- caches + backward

pub struct ResCache {
    // device-resident: the resblock chain never leaves the GPU
    pub x: Buffer,
    pub b: Buffer,
    pub d: Buffer,
    pub f: Buffer,
    pub mean1: Buffer,
    pub rstd1: Buffer,
    pub mean2: Buffer,
    pub rstd2: Buffer,
}

pub struct AttnCache {
    // device-resident, same as ResCache
    pub x: Buffer,
    pub nrm: Buffer,
    pub o: Buffer,
    pub qt: Buffer,
    pub kt: Buffer,
    pub vt: Buffer,
    pub mean: Buffer,
    pub rstd: Buffer,
}

pub enum BlockCache {
    Res(ResCache),
    Attn(AttnCache),
}

pub struct UnetCache {
    // the time path is device-resident too (see TimeDev)
    pub time: TimeDev,
    pub x_in: Buffer,
    pub down: Vec<Vec<BlockCache>>,
    pub mid1: BlockCache,
    pub mid_attn: BlockCache,
    pub mid2: BlockCache,
    pub up: Vec<Vec<BlockCache>>,
    pub up_conv_in: Vec<Option<Buffer>>,
    pub skips: Vec<Buffer>,
    pub final_in: Buffer,
}

pub struct ResGrads {
    pub n1w: Vec<f32>,
    pub n1b: Vec<f32>,
    pub c1w: Vec<f32>,
    pub c1b: Vec<f32>,
    pub tpw: Vec<f32>,
    pub tpb: Vec<f32>,
    pub n2w: Vec<f32>,
    pub n2b: Vec<f32>,
    pub c2w: Vec<f32>,
    pub c2b: Vec<f32>,
    pub sw: Vec<f32>,
    pub sb: Vec<f32>,
}

pub struct AttnGrads {
    pub nw: Vec<f32>,
    pub nb: Vec<f32>,
    pub qkvw: Vec<f32>,
    pub qkvb: Vec<f32>,
    pub pw: Vec<f32>,
    pub pb: Vec<f32>,
}

pub enum BlockGrads {
    Res(ResGrads),
    Attn(AttnGrads),
}

pub struct UnetGrads {
    pub time_w1: Vec<f32>,
    pub time_b1: Vec<f32>,
    pub time_w2: Vec<f32>,
    pub time_b2: Vec<f32>,
    pub init_w: Vec<f32>,
    pub init_b: Vec<f32>,
    pub down: Vec<Vec<BlockGrads>>,
    pub down_conv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub mid1: BlockGrads,
    pub mid_attn: BlockGrads,
    pub mid2: BlockGrads,
    pub up: Vec<Vec<BlockGrads>>,
    pub up_conv: Vec<Option<(Vec<f32>, Vec<f32>)>>,
    pub final_nw: Vec<f32>,
    pub final_nb: Vec<f32>,
    pub final_w: Vec<f32>,
    pub final_b: Vec<f32>,
}

fn push_block(out: &mut Vec<Vec<f32>>, b: &BlockGrads) {
    match b {
        BlockGrads::Res(g) => {
            out.push(g.n1w.clone());
            out.push(g.n1b.clone());
            out.push(g.c1w.clone());
            out.push(g.c1b.clone());
            out.push(g.tpw.clone());
            out.push(g.tpb.clone());
            out.push(g.n2w.clone());
            out.push(g.n2b.clone());
            out.push(g.c2w.clone());
            out.push(g.c2b.clone());
            out.push(g.sw.clone());
            out.push(g.sb.clone());
        }
        BlockGrads::Attn(g) => {
            out.push(g.nw.clone());
            out.push(g.nb.clone());
            out.push(g.qkvw.clone());
            out.push(g.qkvb.clone());
            out.push(g.pw.clone());
            out.push(g.pb.clone());
        }
    }
}

impl UnetGrads {
    /// Gradients in the same order the weight dump (and the loader) uses.
    pub fn flatten(&self) -> Vec<Vec<f32>> {
        let mut out = Vec::new();
        out.push(self.time_w1.clone());
        out.push(self.time_b1.clone());
        out.push(self.time_w2.clone());
        out.push(self.time_b2.clone());
        out.push(self.init_w.clone());
        out.push(self.init_b.clone());
        for (li, level) in self.down.iter().enumerate() {
            for b in level {
                push_block(&mut out, b);
            }
            if let Some((w, b)) = &self.down_conv[li] {
                out.push(w.clone());
                out.push(b.clone());
            }
        }
        push_block(&mut out, &self.mid1);
        push_block(&mut out, &self.mid_attn);
        push_block(&mut out, &self.mid2);
        for idx in 0..self.up.len() {
            for b in &self.up[idx] {
                push_block(&mut out, b);
            }
            if let Some((w, b)) = &self.up_conv[idx] {
                out.push(w.clone());
                out.push(b.clone());
            }
        }
        out.push(self.final_nw.clone());
        out.push(self.final_nb.clone());
        out.push(self.final_w.clone());
        out.push(self.final_b.clone());
        out
    }
}

/// Time embedding for one timestep per sample: every returned vector is `n`-concatenated.
/// The sinusoidal timestep embedding (n, td) on the host: the only part of the time path
/// that is cheaper to compute than to upload.
fn time_embedding_sin_cos(ts: &[f32], td: usize) -> Vec<f32> {
    let n = ts.len();
    let half = td / 2;
    let mut emb = vec![0f32; n * td];
    for s in 0..n {
        let t = ts[s];
        for i in 0..half {
            let f = -(10000.0f32).ln() * i as f32 / (half as f32 - 1.0);
            let arg = t * f.exp();
            emb[s * td + i] = arg.sin();
            emb[s * td + half + i] = arg.cos();
        }
    }
    emb
}

/// The time path on the device: the sin/cos embedding, both MLP layers and `silu(temb)`
/// (one buffer shared by every resblock's time projection).
pub struct TimeDev {
    pub emb: Buffer,    // (n, td)
    pub y1: Buffer,     // (n, td4)
    pub z1: Buffer,     // (n, td4)
    pub temb: Buffer,   // (n, td)
    pub t_silu: Buffer, // (n, td)
}

/// Time MLP forward on the device: `y1 = emb @ w1ᵀ + b1`, `z1 = silu(y1)`,
/// `temb = z1 @ w2ᵀ + b2`, `t_silu = silu(temb)`.
fn time_mlp_fwd_dev(
    gpu: &Gpu,
    m: &Unet,
    ts: &[f32],
    n: usize,
    tc: bool,
    wc: &mut WeightCache,
) -> Result<TimeDev, String> {
    let td = m.cfg.time_dim;
    let td4 = td * 4;
    let emb = Buffer::from_slice(gpu, &time_embedding_sin_cos(ts, td))?;

    let w1t = wc.wt_1x1(gpu, &m.time_w1, td, td4)?;
    let y1 = gpu.alloc(n * td4)?;
    if tc {
        kernels::gemm_tc_raw(gpu, emb.ptr(), w1t, y1.ptr(), n, td4, td)?;
    } else {
        kernels::gemm_fp32_raw(gpu, emb.ptr(), w1t, y1.ptr(), n, td4, td)?;
    }
    let b1 = wc.ptr(gpu, &m.time_b1)?;
    kernels::bias_add_nhwc_raw(gpu, y1.ptr(), b1, n * td4, td4)?;
    let z1 = gpu.alloc(n * td4)?;
    kernels::silu_fwd_raw(gpu, y1.ptr(), z1.ptr(), n * td4)?;

    let w2t = wc.wt_1x1(gpu, &m.time_w2, td4, td)?;
    let temb = gpu.alloc(n * td)?;
    if tc {
        kernels::gemm_tc_raw(gpu, z1.ptr(), w2t, temb.ptr(), n, td, td4)?;
    } else {
        kernels::gemm_fp32_raw(gpu, z1.ptr(), w2t, temb.ptr(), n, td, td4)?;
    }
    let b2 = wc.ptr(gpu, &m.time_b2)?;
    kernels::bias_add_nhwc_raw(gpu, temb.ptr(), b2, n * td, td)?;
    let t_silu = gpu.alloc(n * td)?;
    kernels::silu_fwd_raw(gpu, temb.ptr(), t_silu.ptr(), n * td)?;

    Ok(TimeDev {
        emb,
        y1,
        z1,
        temb,
        t_silu,
    })
}

/// Time MLP backward on the device: `g_w2 = d_tembᵀ @ z1`, `g_b2 = colsum(d_temb)`,
/// `dz1 = d_temb @ w2`, `dy1 = silu'(y1) dz1`, `g_w1 = dy1ᵀ @ emb`, `g_b1 = colsum(dy1)`.
/// With a sink the four gradients go straight into slots 0..3 and empty vectors come back.
#[allow(clippy::too_many_arguments)]
fn time_mlp_bwd_dev(
    gpu: &Gpu,
    m: &Unet,
    t: &TimeDev,
    d_silu_acc: CUdeviceptr,
    n: usize,
    tc: bool,
    wc: &mut WeightCache,
    sink: Option<&GradSink>,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let td = m.cfg.time_dim;
    let td4 = td * 4;
    let d_temb = gpu.alloc(n * td)?;
    kernels::silu_bwd_raw(gpu, t.temb.ptr(), d_silu_acc, d_temb.ptr(), n * td)?;

    let dt_t = gpu.alloc(td * n)?;
    kernels::transpose_raw(gpu, d_temb.ptr(), dt_t.ptr(), n, td)?;
    let g_w2 = gpu.alloc(td * td4)?;
    if tc {
        kernels::gemm_tc_raw(gpu, dt_t.ptr(), t.z1.ptr(), g_w2.ptr(), td, td4, n)?;
    } else {
        kernels::gemm_fp32_raw(gpu, dt_t.ptr(), t.z1.ptr(), g_w2.ptr(), td, td4, n)?;
    }
    let g_b2 = gpu.alloc(td)?;
    kernels::colsum_rows_raw(gpu, d_temb.ptr(), g_b2.ptr(), n, td)?;

    let w2 = wc.ptr(gpu, &m.time_w2)?;
    let dz1 = gpu.alloc(n * td4)?;
    if tc {
        kernels::gemm_tc_raw(gpu, d_temb.ptr(), w2, dz1.ptr(), n, td4, td)?;
    } else {
        kernels::gemm_fp32_raw(gpu, d_temb.ptr(), w2, dz1.ptr(), n, td4, td)?;
    }
    let dy1 = gpu.alloc(n * td4)?;
    kernels::silu_bwd_raw(gpu, t.y1.ptr(), dz1.ptr(), dy1.ptr(), n * td4)?;

    let dy_t = gpu.alloc(td4 * n)?;
    kernels::transpose_raw(gpu, dy1.ptr(), dy_t.ptr(), n, td4)?;
    let g_w1 = gpu.alloc(td4 * td)?;
    if tc {
        kernels::gemm_tc_raw(gpu, dy_t.ptr(), t.emb.ptr(), g_w1.ptr(), td4, td, n)?;
    } else {
        kernels::gemm_fp32_raw(gpu, dy_t.ptr(), t.emb.ptr(), g_w1.ptr(), td4, td, n)?;
    }
    let g_b1 = gpu.alloc(td4)?;
    kernels::colsum_rows_raw(gpu, dy1.ptr(), g_b1.ptr(), n, td4)?;

    match sink {
        Some(sk) => {
            // slots 0..3 are time_w1, time_b1, time_w2, time_b2 in grad_layout order
            sk.put(0, &g_w1)?;
            sk.put(1, &g_b1)?;
            sk.put(2, &g_w2)?;
            sk.put(3, &g_b2)?;
            Ok((Vec::new(), Vec::new(), Vec::new(), Vec::new()))
        }
        None => Ok((g_w1.to_vec()?, g_b1.to_vec()?, g_w2.to_vec()?, g_b2.to_vec()?)),
    }
}

// ---------------------------------------------------------------------------
// Kernel plan (F11)
// ---------------------------------------------------------------------------
//
// Before F11 the convolution variant was chosen by three process-global atomic byte
// switches read once from `FFHQ_DB`/`FFHQ_F16`/`FFHQ_WINO`, plus a lazily initialised
// lock holding an optional autotune table. Those statics are gone. The choice is now a
// plain immutable value,
// `crate::backend::plan::KernelPlan`, that the caller builds and passes to the
// plan-aware entry points (`forward_with_cache_ts_plan`, `forward_with_cache_plan`,
// `backward_plan`, `backward_into_plan`).
//
// `KernelPlan::default_f32()` is the pre-F11 default (fp32 gemm, no winograd, no f16, no
// double buffering) and reproduces it exactly. `KernelPlan::from_env()` is the only
// function in the library that reads `FFHQ_DB`/`FFHQ_F16`/`FFHQ_WINO`; the binaries call
// it once at start-up.
//
// The `set_*_mode` / `set_kernel_plan` / `clear_kernel_plan` / `*_enabled` / `wino_name`
// functions below are the deprecated pre-F11 API. They are kept for one release window
// (FRAMEWORK_ARCHITECTURE §9.3: nothing is removed before F17) and mutate the single
// process-wide compatibility default that only the legacy entry points read.

pub use crate::backend::plan::{Conv3Variant, KernelPlan};

/// Deprecated in F11 — install a compatibility default plan. The plan-aware entry
/// points never read it; pass the plan explicitly instead.
pub fn set_kernel_plan(plan: KernelPlan) {
    crate::backend::plan::set_default_plan(plan);
}

/// Deprecated in F11 — drop the compatibility default plan.
pub fn clear_kernel_plan() {
    crate::backend::plan::clear_default_plan();
}

/// Deprecated in F11 — the autotuned variant for this shape in the compatibility
/// default plan. Use `plan.variant(cin, cout)` on a plan you own.
pub fn plan_variant(cin: usize, cout: usize) -> Option<Conv3Variant> {
    crate::backend::plan::default_plan().variant(cin, cout)
}

/// Deprecated in F11 — set the double-buffered `cp.async` forward conv on the
/// compatibility default plan. Pass `plan.with_db(on)` explicitly instead.
pub fn set_db_mode(on: bool) {
    eprintln!("warning: unet::set_db_mode is deprecated since F11 and changes the numerics of the legacy entry points; pass KernelPlan::with_db(..) to the plan-aware entry points");
    crate::backend::plan::update_default_plan(|p| p.with_db(on));
}

/// Deprecated in F11 — read from the compatibility default plan.
pub fn db_enabled() -> bool {
    crate::backend::plan::default_plan().db_enabled()
}

/// Deprecated in F11 — set the f16 tensor-core convs on the compatibility default plan.
pub fn set_f16_mode(on: bool) {
    eprintln!("warning: unet::set_f16_mode is deprecated since F11 and changes the numerics of the legacy entry points; pass KernelPlan::with_f16(..) to the plan-aware entry points");
    crate::backend::plan::update_default_plan(|p| p.with_f16(on));
}

/// Deprecated in F11 — read from the compatibility default plan.
pub fn f16_enabled() -> bool {
    crate::backend::plan::default_plan().f16_enabled()
}

/// Deprecated in F11 — set the Winograd mode on the compatibility default plan.
pub fn set_wino_mode(mode: u8) {
    eprintln!("warning: unet::set_wino_mode is deprecated since F11 and changes the numerics of the legacy entry points; pass KernelPlan::with_wino(..) to the plan-aware entry points");
    crate::backend::plan::update_default_plan(|p| p.with_wino(mode));
}

/// Deprecated in F11 — read from the compatibility default plan.
pub fn wino_mode() -> u8 {
    crate::backend::plan::default_plan().wino_mode()
}

/// Deprecated in F11 — read from the compatibility default plan.
pub fn wino_enabled() -> bool {
    wino_mode() != 0
}

/// Deprecated in F11 — human-readable name of the Winograd mode of the compatibility
/// default plan (for logs).
pub fn wino_name() -> &'static str {
    match wino_mode() {
        0 => "off",
        2 => "two-pass",
        _ => "fused",
    }
}

fn launch_conv3_variant(
    gpu: &Gpu,
    v: Conv3Variant,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    match v {
        Conv3Variant::Fp32 => kernels::conv3_nhwc_fwd_raw(gpu, x, wt, b, y, n, h, wd, cin, cout),
        Conv3Variant::Tc => kernels::conv3_nhwc_fwd_tc_raw(gpu, x, wt, b, y, n, h, wd, cin, cout),
        Conv3Variant::F16 => kernels::conv3_nhwc_fwd_f16_raw(gpu, x, wt, b, y, n, h, wd, cin, cout),
        Conv3Variant::Db => kernels::conv3_nhwc_fwd_tc_db_raw(gpu, x, wt, b, y, n, h, wd, cin, cout),
    }
}

/// Time every variant on each shape (one 64x64 image) and keep the fastest that is also
/// numerically sound: each candidate must match the fp32 reference on data whose
/// magnitude spans the range the real activations reach (f16 saturates past 65504).
pub fn autotune_conv3(gpu: &Gpu, shapes: &[(usize, usize)]) -> Result<KernelPlan, String> {
    let (n, h, wd) = (1usize, 64usize, 64usize);
    let mut plan = KernelPlan::default_f32();
    let mut seed: u32 = 0x1234_5678;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    for &(cin, cout) in shapes {
        if plan.variant(cin, cout).is_some() {
            continue;
        }
        let xv: Vec<f32> = (0..n * h * wd * cin).map(|_| next() * 400_000.0).collect();
        let wv: Vec<f32> = (0..9 * cin * cout).map(|_| next() * 0.1).collect();
        let bv: Vec<f32> = (0..cout).map(|_| next() * 0.01).collect();
        let x = Buffer::from_slice(gpu, &xv)?;
        let wt = Buffer::from_slice(gpu, &wv)?;
        let b = Buffer::from_slice(gpu, &bv)?;
        let y = Buffer::zeros(gpu, n * h * wd * cout)?;

        // fp32 reference
        launch_conv3_variant(gpu, Conv3Variant::Fp32, x.ptr(), wt.ptr(), b.ptr(), y.ptr(), n, h, wd, cin, cout)?;
        gpu.synchronize()?;
        let y_ref = y.to_vec()?;
        let scale = y_ref.iter().fold(0f32, |a, v| a.max(v.abs())).max(1e-6);

        let mut best = (f64::MAX, Conv3Variant::Tc);
        for v in Conv3Variant::ALL {
            launch_conv3_variant(gpu, v, x.ptr(), wt.ptr(), b.ptr(), y.ptr(), n, h, wd, cin, cout)?;
            gpu.synchronize()?;
            let yv = y.to_vec()?;
            let err = yv
                .iter()
                .zip(&y_ref)
                .fold(0f32, |a, (p, q)| a.max((p - q).abs()))
                / scale;
            if err > 2e-2 {
                continue; // numerically unusable for this range
            }
            let t0 = std::time::Instant::now();
            for _ in 0..3 {
                launch_conv3_variant(gpu, v, x.ptr(), wt.ptr(), b.ptr(), y.ptr(), n, h, wd, cin, cout)?;
            }
            gpu.synchronize()?;
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            if ms < best.0 {
                best = (ms, v);
            }
        }
        plan = plan.with_variant(cin, cout, best.1);
    }
    Ok(plan)
}

/// The distinct (cin, cout) pairs of the stride-1 3x3 convs in this model.
pub fn conv3_shapes(m: &Unet) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    let mut push = |a: usize, b: usize| {
        if !out.contains(&(a, b)) {
            out.push((a, b));
        }
    };
    push(m.cfg.in_ch, m.cfg.base_channels);
    for level in &m.down {
        for blk in level {
            if let Block::Res(rb) = blk {
                push(rb.in_ch, rb.out_ch);
                push(rb.out_ch, rb.out_ch);
            }
        }
    }
    push(m.mid1.in_ch, m.mid1.out_ch);
    push(m.mid1.out_ch, m.mid1.out_ch);
    push(m.mid2.in_ch, m.mid2.out_ch);
    push(m.mid2.out_ch, m.mid2.out_ch);
    for level in &m.up {
        for blk in level {
            if let Block::Res(rb) = blk {
                push(rb.in_ch, rb.out_ch);
                push(rb.out_ch, rb.out_ch);
            }
        }
    }
    let out_ch = m.cfg.out_ch;
    if m.final_w.len() % (9 * out_ch) == 0 {
        push(m.final_w.len() / (9 * out_ch), out_ch);
    }
    out
}

fn conv3_fwd_dispatch(
    gpu: &Gpu,
    w: &[f32],
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(), String> {
    prof::timed(gpu, "conv3_fwd", || conv3_fwd_dispatch_inner(gpu, w, x, wt, b, y, n, h, wd, cin, cout, tc, plan, wc))
}

fn conv3_fwd_dispatch_inner(
    gpu: &Gpu,
    w: &[f32],
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(), String> {
    if let Some(v) = plan.variant(cin, cout) {
        return launch_conv3_variant(gpu, v, x, wt, b, y, n, h, wd, cin, cout);
    }
    if tc && plan.db_enabled() {
        return kernels::conv3_nhwc_fwd_tc_db_raw(gpu, x, wt, b, y, n, h, wd, cin, cout);
    }
    if tc && plan.f16_enabled() {
        return kernels::conv3_nhwc_fwd_f16_raw(gpu, x, wt, b, y, n, h, wd, cin, cout);
    }
    if tc && cin % 4 == 0 && cout % 4 == 0 {
        let mode = plan.wino_mode();
        if mode != 0 {
            let u = wc.wt_wino(gpu, w, cin, cout)?;
            return if mode == 2 {
                kernels::conv3_nhwc_fwd_wino_raw(gpu, x, u, b, y, n, h, wd, cin, cout)
            } else {
                kernels::conv3_nhwc_fwd_wino_fused_raw(gpu, x, u, b, y, n, h, wd, cin, cout)
            };
        }
    }
    if tc {
        kernels::conv3_nhwc_fwd_tc_raw(gpu, x, wt, b, y, n, h, wd, cin, cout)
    } else {
        kernels::conv3_nhwc_fwd_raw(gpu, x, wt, b, y, n, h, wd, cin, cout)
    }
}

/// Like [`conv3_fwd_dispatch`], but the residual add is fused into the conv epilogue
/// (`y = conv(x) + bias + res`) when the chosen kernel has such a variant (the tf32 tc
/// one); otherwise it falls back to the conv plus a separate `add_f32`.
#[allow(clippy::too_many_arguments)]
fn conv3_fwd_dispatch_res(
    gpu: &Gpu,
    w: &[f32],
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    res: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(), String> {
    prof::timed(gpu, "conv3_fwd_res", || conv3_fwd_dispatch_res_inner(gpu, w, x, wt, b, y, res, n, h, wd, cin, cout, tc, plan, wc))
}

fn conv3_fwd_dispatch_res_inner(
    gpu: &Gpu,
    w: &[f32],
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    res: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(), String> {
    let plain_tc = match plan.variant(cin, cout) {
        Some(v) => v == Conv3Variant::Tc,
        None => !plan.db_enabled() && !plan.f16_enabled() && plan.wino_mode() == 0,
    };
    if tc && plain_tc {
        return kernels::conv3_nhwc_fwd_tc_res_raw(gpu, x, wt, b, y, res, n, h, wd, cin, cout);
    }
    conv3_fwd_dispatch(gpu, w, x, wt, b, y, n, h, wd, cin, cout, tc, plan, wc)?;
    kernels::add_f32_raw(gpu, y, res, y, n * h * wd * cout)
}

/// 3x3 conv backward: fp32 implicit GEMM (`w` in the model layout) or tf32 tensor cores
/// (`wdx` in the (9, cout, cin) layout).
#[allow(clippy::too_many_arguments)]
fn conv3_bwd_dispatch(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
) -> Result<(), String> {
    prof::timed(gpu, "conv3_bwd", || conv3_bwd_dispatch_inner(gpu, x, w, wdx, dy, dx, dw, db, n, h, wd, cin, cout, tc, plan))
}

fn conv3_bwd_dispatch_inner(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
    plan: &KernelPlan,
) -> Result<(), String> {
    if tc && plan.f16_enabled() {
        kernels::conv3_nhwc_bwd_f16_raw(gpu, x, wdx, dy, dx, dw, db, n, h, wd, cin, cout)
    } else if tc {
        kernels::conv3_nhwc_bwd_tc_raw(gpu, x, wdx, dy, dx, dw, db, n, h, wd, cin, cout)
    } else {
        kernels::conv3_nhwc_bwd_raw(gpu, x, w, dy, dx, dw, db, n, h, wd, cin, cout)
    }
}

/// 1x1 conv forward: fp32 implicit GEMM or tf32 tensor cores (a plain GEMM over pixels).
#[allow(clippy::too_many_arguments)]
fn conv1x1_fwd_dispatch(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    prof::timed(gpu, "conv1x1_fwd", || conv1x1_fwd_dispatch_inner(gpu, x, wt, b, y, p, cin, cout, tc))
}

fn conv1x1_fwd_dispatch_inner(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        kernels::conv1x1_nhwc_fwd_tc_raw(gpu, x, wt, b, y, p, cin, cout)
    } else {
        kernels::conv1x1_nhwc_fwd_raw(gpu, x, wt, b, y, p, cin, cout)
    }
}

/// 1x1 conv backward: fp32 implicit GEMM or tf32 tensor cores.
#[allow(clippy::too_many_arguments)]
fn conv1x1_bwd_dispatch(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    prof::timed(gpu, "conv1x1_bwd", || conv1x1_bwd_dispatch_inner(gpu, x, w, dy, dx, dw, db, p, cin, cout, tc))
}

fn conv1x1_bwd_dispatch_inner(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        kernels::conv1x1_nhwc_bwd_tc_raw(gpu, x, w, dy, dx, dw, db, p, cin, cout)
    } else {
        kernels::conv1x1_nhwc_bwd_raw(gpu, x, w, dy, dx, dw, db, p, cin, cout)
    }
}

/// Stride-2 3x3 conv forward: fp32 implicit GEMM or tf32 tensor cores.
#[allow(clippy::too_many_arguments)]
fn conv3_s2_fwd_dispatch(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    prof::timed(gpu, "conv3_s2_fwd", || conv3_s2_fwd_dispatch_inner(gpu, x, wt, b, y, n, h, wd, cin, cout, tc))
}

fn conv3_s2_fwd_dispatch_inner(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        kernels::conv3x3_s2_nhwc_fwd_tc_raw(gpu, x, wt, b, y, n, h, wd, cin, cout)
    } else {
        kernels::conv3x3_s2_nhwc_fwd_raw(gpu, x, wt, b, y, n, h, wd, cin, cout)
    }
}

/// Stride-2 3x3 conv backward: fp32 implicit GEMM or tf32 tensor cores.
#[allow(clippy::too_many_arguments)]
fn conv3_s2_bwd_dispatch(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    prof::timed(gpu, "conv3_s2_bwd", || conv3_s2_bwd_dispatch_inner(gpu, x, w, wdx, dy, dx, dw, db, n, h, wd, cin, cout, tc))
}

fn conv3_s2_bwd_dispatch_inner(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        kernels::conv3x3_s2_nhwc_bwd_tc_raw(gpu, x, wdx, dy, dx, dw, db, n, h, wd, cin, cout)
    } else {
        kernels::conv3x3_s2_nhwc_bwd_raw(gpu, x, w, dy, dx, dw, db, n, h, wd, cin, cout)
    }
}

fn resblock_fwd_cache(
    gpu: &Gpu,
    rb: &ResBlockW,
    x: Buffer,
    t_silu: CUdeviceptr,
    td: usize,
    n: usize,
    h: usize,
    wd: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(Buffer, ResCache), String> {
    let hw = h * wd;
    let g_in = groups_for(rb.in_ch);
    let g_out = groups_for(rb.out_ch);
    let len_out = n * rb.out_ch * hw;

    let n1w = wc.ptr(gpu, &rb.norm1_w)?;
    let n1b = wc.ptr(gpu, &rb.norm1_b)?;
    let c1w = wc.wt_conv(gpu, &rb.conv1_w, rb.in_ch, rb.out_ch)?;
    let c1b = wc.ptr(gpu, &rb.conv1_b)?;
    let n2w = wc.ptr(gpu, &rb.norm2_w)?;
    let n2b = wc.ptr(gpu, &rb.norm2_b)?;
    let c2w = wc.wt_conv(gpu, &rb.conv2_w, rb.out_ch, rb.out_ch)?;
    let c2b = wc.ptr(gpu, &rb.conv2_b)?;

    let b = gpu.alloc(n * rb.in_ch * hw)?;
    let mean1 = gpu.alloc(n * g_in)?;
    let rstd1 = gpu.alloc(n * g_in)?;
    prof::timed(gpu, "gn_silu_fwd", || kernels::gn_silu_nhwc_fwd_raw(
        gpu, x.ptr(), n1w, n1b, b.ptr(), mean1.ptr(), rstd1.ptr(),
        rb.in_ch, hw, g_in, 1e-5, true, n,
    ))?;

    let d = gpu.alloc(len_out)?;
    conv3_fwd_dispatch(gpu, &rb.conv1_w, b.ptr(), c1w, c1b, d.ptr(), n, h, wd, rb.in_ch, rb.out_ch, tc, plan, wc)?;

    // time projection on the device; silu(temb) is already a device buffer
    let btp = time_proj_forward(gpu, rb, t_silu, n, td, tc, wc)?;
    prof::timed(gpu, "bias_add", || kernels::bias_add_nhwc_ps_raw(gpu, d.ptr(), btp.ptr(), len_out, rb.out_ch, hw))?;

    let f = gpu.alloc(len_out)?;
    let mean2 = gpu.alloc(n * g_out)?;
    let rstd2 = gpu.alloc(n * g_out)?;
    prof::timed(gpu, "gn_silu_fwd", || kernels::gn_silu_nhwc_fwd_raw(
        gpu, d.ptr(), n2w, n2b, f.ptr(), mean2.ptr(), rstd2.ptr(),
        rb.out_ch, hw, g_out, 1e-5, true, n,
    ))?;

    let y = gpu.alloc(len_out)?;
    if rb.skip_w.is_empty() {
        // same channels: the residual add rides along in the conv epilogue
        conv3_fwd_dispatch_res(
            gpu, &rb.conv2_w, f.ptr(), c2w, c2b, y.ptr(), x.ptr(), n, h, wd, rb.out_ch, rb.out_ch,
            tc, plan, wc,
        )?;
    } else {
        conv3_fwd_dispatch(
            gpu, &rb.conv2_w, f.ptr(), c2w, c2b, y.ptr(), n, h, wd, rb.out_ch, rb.out_ch, tc, plan, wc,
        )?;
        let sw = wc.wt_1x1(gpu, &rb.skip_w, rb.in_ch, rb.out_ch)?;
        let sb = wc.ptr(gpu, &rb.skip_b)?;
        let skip = gpu.alloc(len_out)?;
        conv1x1_fwd_dispatch(gpu, x.ptr(), sw, sb, skip.ptr(), n * hw, rb.in_ch, rb.out_ch, tc)?;
        prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, y.ptr(), skip.ptr(), y.ptr(), len_out))?;
    }

    Ok((y, ResCache { x, b, d, f, mean1, rstd1, mean2, rstd2 }))
}

fn attn_fwd_cache(
    gpu: &Gpu,
    aw: &AttnW,
    x: Buffer,
    n: usize,
    h: usize,
    wd: usize,
    max_heads: usize,
    tc: bool,
    wc: &mut WeightCache,
) -> Result<(Buffer, AttnCache), String> {
    let ch = aw.ch;
    let hw = h * wd;
    let g = groups_for(ch);
    let heads = heads_for(ch, max_heads);
    let d = ch / heads;
    let len = n * ch * hw;

    let nw = wc.ptr(gpu, &aw.norm_w)?;
    let nb = wc.ptr(gpu, &aw.norm_b)?;

    let nrm = gpu.alloc(len)?;
    let mean = gpu.alloc(n * g)?;
    let rstd = gpu.alloc(n * g)?;
    prof::timed(gpu, "gn_silu_fwd", || kernels::gn_silu_nhwc_fwd_raw(
        gpu, x.ptr(), nw, nb, nrm.ptr(), mean.ptr(), rstd.ptr(), ch, hw, g, 1e-5, false, n,
    ))?;

    // qkv is one (3*ch, ch) weight; each third is a contiguous block of its own.
    let qwt = wc.wt_1x1(gpu, &aw.qkv_w[0..ch * ch], ch, ch)?;
    let kwt = wc.wt_1x1(gpu, &aw.qkv_w[ch * ch..2 * ch * ch], ch, ch)?;
    let vwt = wc.wt_1x1(gpu, &aw.qkv_w[2 * ch * ch..3 * ch * ch], ch, ch)?;
    let qb = wc.ptr(gpu, &aw.qkv_b[0..ch])?;
    let kb = wc.ptr(gpu, &aw.qkv_b[ch..2 * ch])?;
    let vb = wc.ptr(gpu, &aw.qkv_b[2 * ch..3 * ch])?;
    let q = gpu.alloc(len)?;
    let k = gpu.alloc(len)?;
    let v = gpu.alloc(len)?;
    conv1x1_fwd_dispatch(gpu, nrm.ptr(), qwt, qb, q.ptr(), n * hw, ch, ch, tc)?;
    conv1x1_fwd_dispatch(gpu, nrm.ptr(), kwt, kb, k.ptr(), n * hw, ch, ch, tc)?;
    conv1x1_fwd_dispatch(gpu, nrm.ptr(), vwt, vb, v.ptr(), n * hw, ch, ch, tc)?;

    let qt = gpu.alloc(len)?;
    let kt = gpu.alloc(len)?;
    let vt = gpu.alloc(len)?;
    prof::timed(gpu, "layout_fwd", || kernels::nhwc_to_bhnd_raw(gpu, q.ptr(), qt.ptr(), len, ch, hw, heads, d))?;
    prof::timed(gpu, "layout_fwd", || kernels::nhwc_to_bhnd_raw(gpu, k.ptr(), kt.ptr(), len, ch, hw, heads, d))?;
    prof::timed(gpu, "layout_fwd", || kernels::nhwc_to_bhnd_raw(gpu, v.ptr(), vt.ptr(), len, ch, hw, heads, d))?;

    let att = gpu.alloc(len)?;
    prof::timed(gpu, "attention_fwd", || kernels::attention_fwd_raw(gpu, qt.ptr(), kt.ptr(), vt.ptr(), att.ptr(), n * heads, hw, d))?;

    let o = gpu.alloc(len)?;
    prof::timed(gpu, "layout_bwd", || kernels::bhnd_to_nhwc_raw(gpu, att.ptr(), o.ptr(), len, ch, hw, heads, d))?;

    let pw = wc.wt_1x1(gpu, &aw.proj_w, ch, ch)?;
    let pb = wc.ptr(gpu, &aw.proj_b)?;
    let proj = gpu.alloc(len)?;
    conv1x1_fwd_dispatch(gpu, o.ptr(), pw, pb, proj.ptr(), n * hw, ch, ch, tc)?;
    prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, proj.ptr(), x.ptr(), proj.ptr(), len))?;

    Ok((proj, AttnCache { x, nrm, o, qt, kt, vt, mean, rstd }))
}

/// Forward, keeping everything the backward pass needs.

/// Debug-only finiteness check, enabled with the FFHQ_DEBUG environment variable.
fn dbg_check(tag: &str, b: &Buffer) {
    if std::env::var_os("FFHQ_DEBUG").is_none() {
        return;
    }
    if let Ok(v) = b.to_vec() {
        let bad = v.iter().filter(|x| !x.is_finite()).count();
        let mx = v.iter().filter(|x| x.is_finite()).fold(0f32, |a, x| a.max(x.abs()));
        if bad > 0 {
            println!("  [debug] {tag}: {bad}/{} non-finite (max |v| {mx:.3e})", v.len());
        } else if mx > 65504.0 {
            let over = v.iter().filter(|x| x.abs() > 65504.0).count();
            println!(
                "  [debug] {tag}: {over}/{} values exceed the f16 range (max |v| {mx:.3e})",
                v.len()
            );
        }
    }
}

/// One timestep for the whole batch (kept for tests and callers that share a t).
pub fn forward_with_cache(
    gpu: &Gpu,
    m: &Unet,
    x: &[f32],
    t: f32,
    tc: bool,
    wc: &mut WeightCache,
) -> Result<(Vec<f32>, UnetCache), String> {
    let h0 = m.cfg.image_size;
    let n = x.len() / (m.cfg.in_ch * h0 * h0);
    let ts = vec![t; n];
    forward_with_cache_ts(gpu, m, x, &ts, tc, wc)
}

/// One timestep for the whole batch under an explicit kernel plan (the plan-aware form
/// of [`forward_with_cache`]).
#[allow(clippy::too_many_arguments)]
pub fn forward_with_cache_plan(
    gpu: &Gpu,
    m: &Unet,
    x: &[f32],
    t: f32,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(Vec<f32>, UnetCache), String> {
    let h0 = m.cfg.image_size;
    let n = x.len() / (m.cfg.in_ch * h0 * h0);
    let ts = vec![t; n];
    forward_with_cache_ts_plan(gpu, m, x, &ts, tc, plan, wc)
}

/// Forward with one timestep per sample (`ts.len() == n`).
pub fn forward_with_cache_ts(
    gpu: &Gpu,
    m: &Unet,
    x: &[f32],
    ts: &[f32],
    tc: bool,
    wc: &mut WeightCache,
) -> Result<(Vec<f32>, UnetCache), String> {
    let plan = crate::backend::plan::default_plan();
    forward_with_cache_ts_plan(gpu, m, x, ts, tc, &plan, wc)
}

/// Forward with one timestep per sample (`ts.len() == n`) under an explicit kernel plan.
///
/// This is the plan-aware form of [`forward_with_cache_ts`]: the convolution variant is
/// chosen by `plan` and by nothing else — no process-global switch and no environment
/// read is involved.
#[allow(clippy::too_many_arguments)]
pub fn forward_with_cache_ts_plan(
    gpu: &Gpu,
    m: &Unet,
    x: &[f32],
    ts: &[f32],
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<(Vec<f32>, UnetCache), String> {
    let _ = tc;
    let cfg = &m.cfg;
    let h0 = cfg.image_size;
    let n = x.len() / (cfg.in_ch * h0 * h0);
    let nl = cfg.n_levels();
    let td = cfg.time_dim;
    let time = prof::timed(gpu, "temb_fwd", || time_mlp_fwd_dev(gpu, m, ts, n, tc, wc))?;
    let t_silu_ptr = time.t_silu.ptr();

    // the network runs channels-last: convert the NCHW input on the host, upload once
    let x_nhwc = kernels::nchw_to_nhwc(x, n, cfg.in_ch, h0, h0);
    let bx = Buffer::from_slice(gpu, &x_nhwc)?;
    let iw = wc.wt_conv(gpu, &m.init_w, cfg.in_ch, cfg.base_channels)?;
    let ib = wc.ptr(gpu, &m.init_b)?;
    let mut h = gpu.alloc(n * cfg.base_channels * h0 * h0)?;
    conv3_fwd_dispatch(gpu, &m.init_w, bx.ptr(), iw, ib, h.ptr(), n, h0, h0, cfg.in_ch, cfg.base_channels, tc, plan, wc)?;
    dbg_check("init conv", &h);

    let mut skips: Vec<Buffer> = Vec::new();
    let mut down_cache: Vec<Vec<BlockCache>> = Vec::new();
    let mut res = h0;
    for level in 0..nl {
        let mut bc = Vec::new();
        for block in &m.down[level] {
            match block {
                Block::Res(rb) => {
                    let (out, c) = resblock_fwd_cache(gpu, rb, h, t_silu_ptr, td, n, res, res, tc, plan, wc)?;
                    h = out;
                    dbg_check("down resblock", &h);
                    bc.push(BlockCache::Res(c));
                }
                Block::Attn(aw) => {
                    let (out, c) = attn_fwd_cache(gpu, aw, h, n, res, res, cfg.heads, tc, wc)?;
                    h = out;
                    dbg_check("down attn", &h);
                    bc.push(BlockCache::Attn(c));
                }
            }
        }
        down_cache.push(bc);
        // keep a copy of the skip tensor; the downsample conv reads h directly
        let sk = gpu.alloc(h.len)?;
        prof::timed(gpu, "copy_f32", || kernels::copy_f32_raw(gpu, h.ptr(), sk.ptr(), h.len))?;
        skips.push(sk);
        if let Some((w, b)) = &m.down_conv[level] {
            let c = cfg.level_ch(level);
            let wq = wc.wt_conv(gpu, w, c, c)?;
            let bq = wc.ptr(gpu, b)?;
            let y = gpu.alloc(n * c * (res / 2) * (res / 2))?;
            conv3_s2_fwd_dispatch(gpu, h.ptr(), wq, bq, y.ptr(), n, res, res, c, c, tc)?;
            dbg_check("down conv", &y);
            h = y;
            res /= 2;
        }
    }

    let (h_m1, c_m1) = resblock_fwd_cache(gpu, &m.mid1, h, t_silu_ptr, td, n, res, res, tc, plan, wc)?;
    dbg_check("mid1", &h_m1);
    let (h_ma, c_ma) = attn_fwd_cache(gpu, &m.mid_attn, h_m1, n, res, res, cfg.heads, tc, wc)?;
    dbg_check("mid attn", &h_ma);
    let (h_m2, c_m2) = resblock_fwd_cache(gpu, &m.mid2, h_ma, t_silu_ptr, td, n, res, res, tc, plan, wc)?;
    dbg_check("mid2", &h_m2);
    h = h_m2;

    let mut up_cache: Vec<Vec<BlockCache>> = Vec::new();
    let mut up_conv_in: Vec<Option<Buffer>> = Vec::new();
    let mut cur_ch = cfg.level_ch(nl - 1);
    for idx in 0..nl {
        let level = nl - 1 - idx;
        // borrow the skip by index: the same buffers stay in the cache for the backward
        let skip_i = nl - 1 - idx;
        let skip_ch = cfg.level_ch(level);
        let cat = gpu.alloc(n * (cur_ch + skip_ch) * res * res)?;
        prof::timed(gpu, "concat", || kernels::concat_ch_nhwc_raw(
            gpu, h.ptr(), skips[skip_i].ptr(), cat.ptr(),
            n * res * res * (cur_ch + skip_ch), cur_ch, cur_ch + skip_ch,
        ))?;
        dbg_check("concat", &cat);
        h = cat;
        cur_ch += skip_ch;
        let mut bc = Vec::new();
        for block in &m.up[idx] {
            match block {
                Block::Res(rb) => {
                    cur_ch = rb.out_ch;
                    let (out, c) = resblock_fwd_cache(gpu, rb, h, t_silu_ptr, td, n, res, res, tc, plan, wc)?;
                    h = out;
                    dbg_check("up resblock", &h);
                    bc.push(BlockCache::Res(c));
                }
                Block::Attn(aw) => {
                    let (out, c) = attn_fwd_cache(gpu, aw, h, n, res, res, cfg.heads, tc, wc)?;
                    h = out;
                    dbg_check("up attn", &h);
                    bc.push(BlockCache::Attn(c));
                }
            }
        }
        up_cache.push(bc);
        if let Some((w, b)) = &m.up_conv[idx] {
            let up = gpu.alloc(n * cur_ch * (res * 2) * (res * 2))?;
            prof::timed(gpu, "upsample_fwd", || kernels::upsample2x_nhwc_fwd_raw(
                gpu, h.ptr(), up.ptr(), n * 4 * res * res * cur_ch, cur_ch, res, res,
            ))?;
            dbg_check("upsample", &up);
            res *= 2;
            let wq = wc.wt_conv(gpu, w, cur_ch, cur_ch)?;
            let bq = wc.ptr(gpu, b)?;
            let y = gpu.alloc(n * cur_ch * res * res)?;
            conv3_fwd_dispatch(gpu, w, up.ptr(), wq, bq, y.ptr(), n, res, res, cur_ch, cur_ch, tc, plan, wc)?;
            dbg_check("up conv", &y);
            up_conv_in.push(Some(up));
            h = y;
        } else {
            up_conv_in.push(None);
        }
    }

    let final_in = h;
    let g_fin = groups_for(cur_ch);
    let h_silu = gpu.alloc(n * cur_ch * res * res)?;
    let meanf = gpu.alloc(n * g_fin)?;
    let rstd = gpu.alloc(n * g_fin)?;
    let fnw = wc.ptr(gpu, &m.final_norm_w)?;
    let fnb = wc.ptr(gpu, &m.final_norm_b)?;
    prof::timed(gpu, "gn_silu_fwd", || kernels::gn_silu_nhwc_fwd_raw(
        gpu, final_in.ptr(), fnw, fnb, h_silu.ptr(), meanf.ptr(), rstd.ptr(),
        cur_ch, res * res, g_fin, 1e-5, true, n,
    ))?;
    dbg_check("final gn_silu", &h_silu);
    let fw = wc.wt_conv(gpu, &m.final_w, cur_ch, cfg.out_ch)?;
    let fb = wc.ptr(gpu, &m.final_b)?;
    let out_buf = gpu.alloc(n * cfg.out_ch * res * res)?;
    conv3_fwd_dispatch(gpu, &m.final_w, h_silu.ptr(), fw, fb, out_buf.ptr(), n, res, res, cur_ch, cfg.out_ch, tc, plan, wc)?;
    let out = kernels::nhwc_to_nchw(&out_buf.to_vec()?, n, cfg.out_ch, res, res);

    let cache = UnetCache {
        time,
        x_in: bx,
        down: down_cache,
        mid1: BlockCache::Res(c_m1),
        mid_attn: BlockCache::Attn(c_ma),
        mid2: BlockCache::Res(c_m2),
        up: up_cache,
        up_conv_in,
        skips,
        final_in,
    };
    Ok((out, cache))
}


/// Captures gradients on the device: the backward copies each finished gradient buffer
/// into `bufs[slot]` (a device-to-device copy) instead of downloading it to the host.
/// The slot indices follow [`flatten_weights`] order (see [`grad_layout`]).
pub struct GradSink<'a> {
    pub bufs: &'a [Buffer],
}

impl<'a> GradSink<'a> {
    fn put(&self, slot: usize, b: &Buffer) -> Result<(), String> {
        match self.bufs.get(slot) {
            Some(dst) => b.copy_to(dst),
            None => Err(format!("GradSink: slot {slot} is out of range")),
        }
    }
}

/// Slot (in [`flatten_weights`] order) of every block and conv in the model.
pub struct GradLayout {
    pub time: usize,
    pub init: usize,
    pub down: Vec<Vec<usize>>,
    pub down_conv: Vec<Option<usize>>,
    pub mid1: usize,
    pub mid_attn: usize,
    pub mid2: usize,
    pub up: Vec<Vec<usize>>,
    pub up_conv: Vec<Option<usize>>,
    pub final_nw: usize,
    pub final_nb: usize,
    pub final_w: usize,
    pub final_b: usize,
}

pub fn grad_layout(m: &Unet) -> GradLayout {
    let mut i = 0usize;
    let time = i;
    i += 4;
    let init = i;
    i += 2;
    let nl = m.down.len();
    let mut down = Vec::new();
    let mut down_conv = Vec::new();
    for level in 0..nl {
        let mut v = Vec::new();
        for b in &m.down[level] {
            v.push(i);
            i += match b {
                Block::Res(_) => 12,
                Block::Attn(_) => 6,
            };
        }
        down.push(v);
        if m.down_conv[level].is_some() {
            down_conv.push(Some(i));
            i += 2;
        } else {
            down_conv.push(None);
        }
    }
    let mid1 = i;
    i += 12;
    let mid_attn = i;
    i += 6;
    let mid2 = i;
    i += 12;
    let mut up = Vec::new();
    let mut up_conv = Vec::new();
    for idx in 0..m.up.len() {
        let mut v = Vec::new();
        for b in &m.up[idx] {
            v.push(i);
            i += match b {
                Block::Res(_) => 12,
                Block::Attn(_) => 6,
            };
        }
        up.push(v);
        if m.up_conv[idx].is_some() {
            up_conv.push(Some(i));
            i += 2;
        } else {
            up_conv.push(None);
        }
    }
    let final_nw = i;
    GradLayout {
        time,
        init,
        down,
        down_conv,
        mid1,
        mid_attn,
        mid2,
        up,
        up_conv,
        final_nw,
        final_nb: final_nw + 1,
        final_w: final_nw + 2,
        final_b: final_nw + 3,
    }
}

/// Time projection on the device: `tp = silu(temb) @ tp_w^T + tp_b`, shape (n, out_ch).
/// Replaces the host `linear_host` loop (n * out_ch * td multiply-adds per resblock).
fn time_proj_forward(
    gpu: &Gpu,
    rb: &ResBlockW,
    t_silu: CUdeviceptr,
    n: usize,
    td: usize,
    tc: bool,
    wc: &mut WeightCache,
) -> Result<Buffer, String> {
    let tpw_t = wc.wt_1x1(gpu, &rb.tp_w, td, rb.out_ch)?;
    let out = gpu.alloc(n * rb.out_ch)?;
    if tc {
        prof::timed(gpu, "tp_gemm", || kernels::gemm_tc_raw(gpu, t_silu, tpw_t, out.ptr(), n, rb.out_ch, td))?;
    } else {
        prof::timed(gpu, "tp_gemm", || kernels::gemm_fp32_raw(gpu, t_silu, tpw_t, out.ptr(), n, rb.out_ch, td))?;
    }
    // the same bias on every row: bias_add_nhwc adds bias[i % c] (no replicated host copy)
    let tpb = wc.ptr(gpu, &rb.tp_b)?;
    prof::timed(gpu, "bias_add", || kernels::bias_add_nhwc_raw(gpu, out.ptr(), tpb, n * rb.out_ch, rb.out_ch))?;
    Ok(out)
}

fn resblock_backward(
    gpu: &Gpu,
    rb: &ResBlockW,
    c: &ResCache,
    dout: &Buffer,
    t_silu: CUdeviceptr,
    td: usize,
    n: usize,
    h: usize,
    wd: usize,
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
    sink: Option<&GradSink>,
    base: usize,
    d_silu_acc: CUdeviceptr,
) -> Result<(Buffer, ResGrads), String> {
    let hw = h * wd;
    let g_in = groups_for(rb.in_ch);
    let g_out = groups_for(rb.out_ch);
    let len_in = n * rb.in_ch * hw;
    let len_out = n * rb.out_ch * hw;

    let n1w = wc.ptr(gpu, &rb.norm1_w)?;
    let n1b = wc.ptr(gpu, &rb.norm1_b)?;
    let c1w = wc.ptr(gpu, &rb.conv1_w)?;
    let c1w_dx = wc.wt_dx(gpu, &rb.conv1_w, rb.in_ch, rb.out_ch)?;
    let n2w = wc.ptr(gpu, &rb.norm2_w)?;
    let n2b = wc.ptr(gpu, &rb.norm2_b)?;
    let c2w = wc.ptr(gpu, &rb.conv2_w)?;
    let c2w_dx = wc.wt_dx(gpu, &rb.conv2_w, rb.out_ch, rb.out_ch)?;

    let d_f = gpu.alloc(len_out)?;
    // the tc conv backward accumulates dW with add_f32, so it starts at zero
    let g_c2w = Buffer::zeros(gpu, rb.conv2_w.len())?;
    let g_c2b = Buffer::zeros(gpu, rb.out_ch)?;   // the fused dW kernel accumulates it
    conv3_bwd_dispatch(
        gpu, c.f.ptr(), c2w, c2w_dx, dout.ptr(), d_f.ptr(), g_c2w.ptr(), g_c2b.ptr(),
        n, h, wd, rb.out_ch, rb.out_ch, tc, plan,
    )?;

    let d_d = gpu.alloc(len_out)?;
    // the NHWC groupnorm backward accumulates dgamma/dbeta with atomics: start at zero
    let g_n2w = Buffer::zeros(gpu, rb.out_ch)?;
    let g_n2b = Buffer::zeros(gpu, rb.out_ch)?;
    prof::timed(gpu, "gn_silu_bwd", || kernels::gn_silu_nhwc_bwd_raw(
        gpu, d_f.ptr(), c.d.ptr(), n2w, c.mean2.ptr(), c.rstd2.ptr(),
        d_d.ptr(), g_n2w.ptr(), g_n2b.ptr(), n2b, rb.out_ch, hw, g_out, true, n,
    ))?;

    let d_tp_buf = gpu.alloc(n * rb.out_ch)?;
    prof::timed(gpu, "sum_ps", || kernels::sum_ps_nhwc_raw(gpu, d_d.ptr(), d_tp_buf.ptr(), n, hw, rb.out_ch))?;

    // time-projection gradients on the device (no host loop, no per-resblock download):
    //   g_tpw = d_tp^T @ t_silu     g_tpb = column sums of d_tp
    //   d_silu_temb += d_tp @ tp_w  (accumulated in d_silu_acc across the whole backward)
    let dtp_t = gpu.alloc(rb.out_ch * n)?;
    prof::timed(gpu, "transpose", || kernels::transpose_raw(gpu, d_tp_buf.ptr(), dtp_t.ptr(), n, rb.out_ch))?;
    let g_tpw_dev = gpu.alloc(rb.out_ch * td)?;
    let g_tpb_dev = gpu.alloc(rb.out_ch)?;
    let d_silu_dev = gpu.alloc(n * td)?;
    let tpw = wc.ptr(gpu, &rb.tp_w)?;
    if tc {
        prof::timed(gpu, "tp_gemm", || kernels::gemm_tc_raw(gpu, dtp_t.ptr(), t_silu, g_tpw_dev.ptr(), rb.out_ch, td, n))?;
        prof::timed(gpu, "tp_gemm", || kernels::gemm_tc_raw(gpu, d_tp_buf.ptr(), tpw, d_silu_dev.ptr(), n, td, rb.out_ch))?;
    } else {
        prof::timed(gpu, "tp_gemm", || kernels::gemm_fp32_raw(gpu, dtp_t.ptr(), t_silu, g_tpw_dev.ptr(), rb.out_ch, td, n))?;
        prof::timed(gpu, "tp_gemm", || kernels::gemm_fp32_raw(gpu, d_tp_buf.ptr(), tpw, d_silu_dev.ptr(), n, td, rb.out_ch))?;
    }
    prof::timed(gpu, "colsum", || kernels::colsum_rows_raw(gpu, d_tp_buf.ptr(), g_tpb_dev.ptr(), n, rb.out_ch))?;
    prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_silu_acc, d_silu_dev.ptr(), d_silu_acc, n * td))?;

    let d_b = gpu.alloc(len_in)?;
    let g_c1w = Buffer::zeros(gpu, rb.conv1_w.len())?;
    let g_c1b = Buffer::zeros(gpu, rb.out_ch)?;   // the fused dW kernel accumulates it
    conv3_bwd_dispatch(
        gpu, c.b.ptr(), c1w, c1w_dx, d_d.ptr(), d_b.ptr(), g_c1w.ptr(), g_c1b.ptr(),
        n, h, wd, rb.in_ch, rb.out_ch, tc, plan,
    )?;

    let d_xn = gpu.alloc(len_in)?;
    let g_n1w = Buffer::zeros(gpu, rb.in_ch)?;
    let g_n1b = Buffer::zeros(gpu, rb.in_ch)?;
    prof::timed(gpu, "gn_silu_bwd", || kernels::gn_silu_nhwc_bwd_raw(
        gpu, d_b.ptr(), c.x.ptr(), n1w, c.mean1.ptr(), c.rstd1.ptr(),
        d_xn.ptr(), g_n1w.ptr(), g_n1b.ptr(), n1b, rb.in_ch, hw, g_in, true, n,
    ))?;

    let cap = |b: &Buffer, slot: usize| -> Result<Vec<f32>, String> {
        match sink {
            Some(s) => {
                s.put(slot, b)?;
                Ok(Vec::new())
            }
            None => b.to_vec(),
        }
    };
    let mut g_sw: Vec<f32> = Vec::new();
    let mut g_sb: Vec<f32> = Vec::new();
    if rb.skip_w.is_empty() {
        prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_xn.ptr(), dout.ptr(), d_xn.ptr(), len_in))?;
    } else {
        let sw = wc.ptr(gpu, &rb.skip_w)?;
        let d_xs = gpu.alloc(len_in)?;
        let gsw = Buffer::zeros(gpu, rb.skip_w.len())?;
        let gsb = gpu.alloc(rb.out_ch)?;
        conv1x1_bwd_dispatch(
            gpu, c.x.ptr(), sw, dout.ptr(), d_xs.ptr(), gsw.ptr(), gsb.ptr(),
            n * hw, rb.in_ch, rb.out_ch, tc,
        )?;
        prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_xn.ptr(), d_xs.ptr(), d_xn.ptr(), len_in))?;
        g_sw = cap(&gsw, base + 10)?;
        g_sb = cap(&gsb, base + 11)?;
    }

    let g = ResGrads {
        n1w: cap(&g_n1w, base)?,
        n1b: cap(&g_n1b, base + 1)?,
        c1w: cap(&g_c1w, base + 2)?,
        c1b: cap(&g_c1b, base + 3)?,
        tpw: cap(&g_tpw_dev, base + 4)?,
        tpb: cap(&g_tpb_dev, base + 5)?,
        n2w: cap(&g_n2w, base + 6)?,
        n2b: cap(&g_n2b, base + 7)?,
        c2w: cap(&g_c2w, base + 8)?,
        c2b: cap(&g_c2b, base + 9)?,
        sw: g_sw,
        sb: g_sb,
    };
    Ok((d_xn, g))
}

fn attn_backward(
    gpu: &Gpu,
    aw: &AttnW,
    c: &AttnCache,
    dout: &Buffer,
    n: usize,
    h: usize,
    wd: usize,
    max_heads: usize,
    tc: bool,
    wc: &mut WeightCache,
    sink: Option<&GradSink>,
    base: usize,
) -> Result<(Buffer, AttnGrads), String> {
    let ch = aw.ch;
    let hw = h * wd;
    let g = groups_for(ch);
    let heads = heads_for(ch, max_heads);
    let d = ch / heads;
    let len = n * ch * hw;

    let pw = wc.ptr(gpu, &aw.proj_w)?;
    let d_o = gpu.alloc(len)?;
    let g_pw = Buffer::zeros(gpu, aw.proj_w.len())?;
    let g_pb = gpu.alloc(ch)?;
    conv1x1_bwd_dispatch(gpu, c.o.ptr(), pw, dout.ptr(), d_o.ptr(), g_pw.ptr(), g_pb.ptr(), n * hw, ch, ch, tc)?;

    let d_att = gpu.alloc(len)?;
    prof::timed(gpu, "layout_fwd", || kernels::nhwc_to_bhnd_raw(gpu, d_o.ptr(), d_att.ptr(), len, ch, hw, heads, d))?;

    let d_qt = Buffer::zeros(gpu, len)?;
    let d_kt = Buffer::zeros(gpu, len)?;
    let d_vt = Buffer::zeros(gpu, len)?;
    prof::timed(gpu, "attention_bwd", || kernels::attention_bwd_raw(
        gpu, c.qt.ptr(), c.kt.ptr(), c.vt.ptr(), d_att.ptr(),
        d_qt.ptr(), d_kt.ptr(), d_vt.ptr(), n * heads, hw, d,
    ))?;

    let d_q = gpu.alloc(len)?;
    let d_k = gpu.alloc(len)?;
    let d_v = gpu.alloc(len)?;
    prof::timed(gpu, "layout_bwd", || kernels::bhnd_to_nhwc_raw(gpu, d_qt.ptr(), d_q.ptr(), len, ch, hw, heads, d))?;
    prof::timed(gpu, "layout_bwd", || kernels::bhnd_to_nhwc_raw(gpu, d_kt.ptr(), d_k.ptr(), len, ch, hw, heads, d))?;
    prof::timed(gpu, "layout_bwd", || kernels::bhnd_to_nhwc_raw(gpu, d_vt.ptr(), d_v.ptr(), len, ch, hw, heads, d))?;

    let qkvw = wc.ptr(gpu, &aw.qkv_w)?;
    let woff = (ch * ch * 4) as CUdeviceptr;
    let boff = (ch * 4) as CUdeviceptr;
    let g_qkvw = Buffer::zeros(gpu, 3 * ch * ch)?;
    let g_qkvb = gpu.alloc(3 * ch)?;
    let d_n = gpu.alloc(len)?;
    let d_tmp = gpu.alloc(len)?;

    conv1x1_bwd_dispatch(gpu, c.nrm.ptr(), qkvw, d_q.ptr(), d_n.ptr(), g_qkvw.ptr(), g_qkvb.ptr(), n * hw, ch, ch, tc)?;
    conv1x1_bwd_dispatch(
        gpu, c.nrm.ptr(), qkvw + woff, d_k.ptr(), d_tmp.ptr(),
        g_qkvw.ptr() + woff, g_qkvb.ptr() + boff, n * hw, ch, ch, tc,
    )?;
    prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_n.ptr(), d_tmp.ptr(), d_n.ptr(), len))?;
    conv1x1_bwd_dispatch(
        gpu, c.nrm.ptr(), qkvw + 2 * woff, d_v.ptr(), d_tmp.ptr(),
        g_qkvw.ptr() + 2 * woff, g_qkvb.ptr() + 2 * boff, n * hw, ch, ch, tc,
    )?;
    prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_n.ptr(), d_tmp.ptr(), d_n.ptr(), len))?;

    let nw = wc.ptr(gpu, &aw.norm_w)?;
    let nb = wc.ptr(gpu, &aw.norm_b)?;
    let d_xn = gpu.alloc(len)?;
    let g_nw = Buffer::zeros(gpu, ch)?;
    let g_nb = Buffer::zeros(gpu, ch)?;
    prof::timed(gpu, "gn_silu_bwd", || kernels::gn_silu_nhwc_bwd_raw(
        gpu, d_n.ptr(), c.x.ptr(), nw, c.mean.ptr(), c.rstd.ptr(),
        d_xn.ptr(), g_nw.ptr(), g_nb.ptr(), nb, ch, hw, g, false, n,
    ))?;
    prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_xn.ptr(), dout.ptr(), d_xn.ptr(), len))?;

    let cap = |b: &Buffer, slot: usize| -> Result<Vec<f32>, String> {
        match sink {
            Some(s) => {
                s.put(slot, b)?;
                Ok(Vec::new())
            }
            None => b.to_vec(),
        }
    };
    let g = AttnGrads {
        nw: cap(&g_nw, base)?,
        nb: cap(&g_nb, base + 1)?,
        qkvw: cap(&g_qkvw, base + 2)?,
        qkvb: cap(&g_qkvb, base + 3)?,
        pw: cap(&g_pw, base + 4)?,
        pb: cap(&g_pb, base + 5)?,
    };
    Ok((d_xn, g))
}

/// Backward pass: given dL/d(out) returns every parameter gradient.
fn backward_impl(
    gpu: &Gpu,
    m: &Unet,
    cache: &UnetCache,
    d_out: &[f32],
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
    sink: Option<&GradSink>,
) -> Result<UnetGrads, String> {
    let _ = tc;
    let lay = grad_layout(m);
    let cap = |b: &Buffer, slot: usize| -> Result<Vec<f32>, String> {
        match sink {
            Some(s) => {
                s.put(slot, b)?;
                Ok(Vec::new())
            }
            None => b.to_vec(),
        }
    };
    let cfg = &m.cfg;
    let h0 = cfg.image_size;
    let n = cache.x_in.len / (cfg.in_ch * h0 * h0);
    let nl = cfg.n_levels();
    let td = cfg.time_dim;
    let t_silu_ptr = cache.time.t_silu.ptr();
    // d_silu_temb is accumulated on the device by every resblock and downloaded once
    let d_silu_acc = Buffer::zeros(gpu, n * cfg.time_dim)?;

    let base_ch = cfg.level_ch(0);
    let g_base = groups_for(base_ch);
    let d_out_nhwc = kernels::nchw_to_nhwc(d_out, n, cfg.out_ch, h0, h0);
    let bdout = Buffer::from_slice(gpu, &d_out_nhwc)?;

    // final: conv <- gn_silu <- h
    let h_silu = gpu.alloc(n * base_ch * h0 * h0)?;
    let mean_f = gpu.alloc(n * g_base)?;
    let rstd_f = gpu.alloc(n * g_base)?;
    let fnw = wc.ptr(gpu, &m.final_norm_w)?;
    let fnb = wc.ptr(gpu, &m.final_norm_b)?;
    prof::timed(gpu, "gn_silu_fwd", || kernels::gn_silu_nhwc_fwd_raw(
        gpu, cache.final_in.ptr(), fnw, fnb, h_silu.ptr(), mean_f.ptr(), rstd_f.ptr(),
        base_ch, h0 * h0, g_base, 1e-5, true, n,
    ))?;

    let d_fgn = gpu.alloc(n * base_ch * h0 * h0)?;
    // the tc conv backward accumulates dW with add_f32, so it starts at zero
    let g_fw = Buffer::zeros(gpu, m.final_w.len())?;
    let g_fb = Buffer::zeros(gpu, cfg.out_ch)?;   // the fused dW kernel accumulates it
    dbg_check("final gn_silu", &h_silu);
    let fw = wc.ptr(gpu, &m.final_w)?;
    let fw_dx = wc.wt_dx(gpu, &m.final_w, base_ch, cfg.out_ch)?;
    conv3_bwd_dispatch(
        gpu, h_silu.ptr(), fw, fw_dx, bdout.ptr(), d_fgn.ptr(), g_fw.ptr(), g_fb.ptr(),
        n, h0, h0, base_ch, cfg.out_ch, tc, plan,
    )?;

    let mut d_h = gpu.alloc(n * base_ch * h0 * h0)?;
    let g_fnw = Buffer::zeros(gpu, base_ch)?;
    let g_fnb = Buffer::zeros(gpu, base_ch)?;
    prof::timed(gpu, "gn_silu_bwd", || kernels::gn_silu_nhwc_bwd_raw(
        gpu, d_fgn.ptr(), cache.final_in.ptr(), fnw, mean_f.ptr(), rstd_f.ptr(),
        d_h.ptr(), g_fnw.ptr(), g_fnb.ptr(), fnb, base_ch, h0 * h0, g_base, true, n,
    ))?;

    let mut up_grads: Vec<Vec<BlockGrads>> = Vec::new();
    let mut up_conv_grads: Vec<Option<(Vec<f32>, Vec<f32>)>> = Vec::new();
    let mut d_skips: Vec<Buffer> = Vec::new();

    for idx in (0..nl).rev() {
        let level = nl - 1 - idx;
        let skip_ch = cfg.level_ch(level);
        let r = cfg.level_res(level);

        if let Some((w, _b)) = &m.up_conv[idx] {
            let r2 = r * 2;
            let h_up = cache.up_conv_in[idx].as_ref().ok_or("unet: missing up_conv cache")?;
            let wq = wc.ptr(gpu, w)?;
            let d_hup = gpu.alloc(n * skip_ch * r2 * r2)?;
            let g_w = Buffer::zeros(gpu, w.len())?;
            let g_b = Buffer::zeros(gpu, skip_ch)?;   // the fused dW kernel accumulates it
            let wq_dx = wc.wt_dx(gpu, w, skip_ch, skip_ch)?;
            conv3_bwd_dispatch(
                gpu, h_up.ptr(), wq, wq_dx, d_h.ptr(), d_hup.ptr(), g_w.ptr(), g_b.ptr(),
                n, r2, r2, skip_ch, skip_ch, tc, plan,
            )?;
            let cbase = lay.up_conv[idx].unwrap_or(0);
            up_conv_grads.push(Some((cap(&g_w, cbase)?, cap(&g_b, cbase + 1)?)));
            let d_ups = gpu.alloc(n * skip_ch * r * r)?;
            prof::timed(gpu, "upsample_bwd", || kernels::upsample2x_nhwc_bwd_raw(
                gpu, d_hup.ptr(), d_ups.ptr(), n * r * r * skip_ch, skip_ch, r, r,
            ))?;
            d_h = d_ups;
        } else {
            up_conv_grads.push(None);
        }

        let mut bgrads: Vec<BlockGrads> = Vec::new();
        let mut d = d_h;
        for bi in (0..m.up[idx].len()).rev() {
            match (&m.up[idx][bi], &cache.up[idx][bi]) {
                (Block::Res(rb), BlockCache::Res(c)) => {
                    let (dx, g) = resblock_backward(
                        gpu, rb, c, &d, t_silu_ptr, td, n, r, r, tc, plan, wc, sink, lay.up[idx][bi], d_silu_acc.ptr(),
                    )?;
                    bgrads.push(BlockGrads::Res(g));
                    d = dx;
                }
                (Block::Attn(aw), BlockCache::Attn(c)) => {
                    let (dx, g) =
                        attn_backward(gpu, aw, c, &d, n, r, r, cfg.heads, tc, wc, sink, lay.up[idx][bi])?;
                    bgrads.push(BlockGrads::Attn(g));
                    d = dx;
                }
                _ => return Err("unet: cache/block mismatch".to_string()),
            }
        }
        bgrads.reverse();
        up_grads.push(bgrads);

        // split the concat gradient: [prev | skip]
        let ch_prev = cfg.level_ch(if level + 1 < nl { level + 1 } else { nl - 1 });
        let hw = r * r;
        let total = ch_prev + skip_ch;
        let d_prev = gpu.alloc(n * ch_prev * hw)?;
        let d_skip = gpu.alloc(n * skip_ch * hw)?;
        prof::timed(gpu, "slice", || kernels::slice_ch_nhwc_raw(gpu, d.ptr(), d_prev.ptr(), n * hw * ch_prev, total, 0, ch_prev))?;
        prof::timed(gpu, "slice", || kernels::slice_ch_nhwc_raw(gpu, d.ptr(), d_skip.ptr(), n * hw * skip_ch, total, ch_prev, skip_ch))?;
        d_skips.push(d_skip);
        d_h = d_prev;
    }
    up_grads.reverse();
    up_conv_grads.reverse();

    // mid
    let r_mid = cfg.level_res(nl - 1);
    let (d_m2, g_m2) = match &cache.mid2 {
        BlockCache::Res(c) => resblock_backward(
            gpu, &m.mid2, c, &d_h, t_silu_ptr, td, n, r_mid, r_mid, tc, plan, wc, sink, lay.mid2, d_silu_acc.ptr(),
        )?,
        _ => return Err("unet: mid2 cache mismatch".to_string()),
    };
    let (d_ma, g_ma) = match &cache.mid_attn {
        BlockCache::Attn(c) => attn_backward(
            gpu, &m.mid_attn, c, &d_m2, n, r_mid, r_mid, cfg.heads, tc, wc, sink, lay.mid_attn,
        )?,
        _ => return Err("unet: mid_attn cache mismatch".to_string()),
    };
    let (d_m1, g_m1) = match &cache.mid1 {
        BlockCache::Res(c) => resblock_backward(
            gpu, &m.mid1, c, &d_ma, t_silu_ptr, td, n, r_mid, r_mid, tc, plan, wc, sink, lay.mid1, d_silu_acc.ptr(),
        )?,
        _ => return Err("unet: mid1 cache mismatch".to_string()),
    };

    // down (reversed)
    let mut down_grads: Vec<Vec<BlockGrads>> = (0..nl).map(|_| Vec::new()).collect();
    let mut down_conv_grads: Vec<Option<(Vec<f32>, Vec<f32>)>> = (0..nl).map(|_| None).collect();
    let mut d_cur = d_m1;
    for level in (0..nl).rev() {
        let r = cfg.level_res(level);
        let sk = &d_skips[level];
        prof::timed(gpu, "add_f32", || kernels::add_f32_raw(gpu, d_cur.ptr(), sk.ptr(), d_cur.ptr(), d_cur.len))?;
        let mut bgrads: Vec<BlockGrads> = Vec::new();
        for bi in (0..m.down[level].len()).rev() {
            match (&m.down[level][bi], &cache.down[level][bi]) {
                (Block::Res(rb), BlockCache::Res(c)) => {
                    let (dx, g) = resblock_backward(
                        gpu, rb, c, &d_cur, t_silu_ptr, td, n, r, r, tc, plan, wc, sink,
                        lay.down[level][bi], d_silu_acc.ptr(),
                    )?;
                    bgrads.push(BlockGrads::Res(g));
                    d_cur = dx;
                }
                (Block::Attn(aw), BlockCache::Attn(c)) => {
                    let (dx, g) = attn_backward(
                        gpu, aw, c, &d_cur, n, r, r, cfg.heads, tc, wc, sink, lay.down[level][bi],
                    )?;
                    bgrads.push(BlockGrads::Attn(g));
                    d_cur = dx;
                }
                _ => return Err("unet: down cache mismatch".to_string()),
            }
        }
        bgrads.reverse();
        down_grads[level] = bgrads;

        if level > 0 {
            let rprev = cfg.level_res(level - 1);
            let chprev = cfg.level_ch(level - 1);
            let (w, _b) = m.down_conv[level - 1].as_ref().ok_or("unet: missing down conv")?;
            let x_in = &cache.skips[level - 1];
            let wq = wc.ptr(gpu, w)?;
            let d_prev = Buffer::zeros(gpu, n * chprev * rprev * rprev)?;
            let g_w = Buffer::zeros(gpu, w.len())?;
            let g_b = Buffer::zeros(gpu, chprev)?;
            let wq_dx = wc.wt_dx(gpu, w, chprev, chprev)?;
            conv3_s2_bwd_dispatch(
                gpu, x_in.ptr(), wq, wq_dx, d_cur.ptr(), d_prev.ptr(), g_w.ptr(), g_b.ptr(),
                n, rprev, rprev, chprev, chprev, tc,
            )?;
            let cbase = lay.down_conv[level - 1].unwrap_or(0);
            down_conv_grads[level - 1] = Some((cap(&g_w, cbase)?, cap(&g_b, cbase + 1)?));
            d_cur = d_prev;
        }
    }

    // init conv
    let d_x = gpu.alloc(n * cfg.in_ch * h0 * h0)?;
    let g_iw = Buffer::zeros(gpu, m.init_w.len())?;
    let g_ib = Buffer::zeros(gpu, cfg.base_channels)?;   // the fused dW kernel accumulates it
    let iw = wc.ptr(gpu, &m.init_w)?;
    let iw_dx = wc.wt_dx(gpu, &m.init_w, cfg.in_ch, cfg.base_channels)?;
    conv3_bwd_dispatch(
        gpu, cache.x_in.ptr(), iw, iw_dx, d_cur.ptr(), d_x.ptr(), g_iw.ptr(), g_ib.ptr(),
        n, h0, h0, cfg.in_ch, cfg.base_channels, tc, plan,
    )?;
    let _ = d_x;

    // time path on the device: temb -> silu -> per-block tp -> time_mlp -> emb
    let (g_w1, g_b1, g_w2, g_b2) = prof::timed(gpu, "temb_bwd", || {
        time_mlp_bwd_dev(gpu, m, &cache.time, d_silu_acc.ptr(), n, tc, wc, sink)
    })?;

    Ok(UnetGrads {
        time_w1: g_w1,
        time_b1: g_b1,
        time_w2: g_w2,
        time_b2: g_b2,
        init_w: cap(&g_iw, lay.init)?,
        init_b: cap(&g_ib, lay.init + 1)?,
        down: down_grads,
        down_conv: down_conv_grads,
        mid1: BlockGrads::Res(g_m1),
        mid_attn: BlockGrads::Attn(g_ma),
        mid2: BlockGrads::Res(g_m2),
        up: up_grads,
        up_conv: up_conv_grads,
        final_nw: cap(&g_fnw, lay.final_nw)?,
        final_nb: cap(&g_fnb, lay.final_nb)?,
        final_w: cap(&g_fw, lay.final_w)?,
        final_b: cap(&g_fb, lay.final_b)?,
    })
}

/// Backward pass: given dL/d(out) returns every parameter gradient (host copies).
pub fn backward(
    gpu: &Gpu,
    m: &Unet,
    cache: &UnetCache,
    d_out: &[f32],
    tc: bool,
    wc: &mut WeightCache,
) -> Result<UnetGrads, String> {
    let plan = crate::backend::plan::default_plan();
    backward_impl(gpu, m, cache, d_out, tc, &plan, wc, None)
}

/// [`backward`] under an explicit kernel plan: the f16 tensor-core backward variant is
/// chosen by `plan` and by nothing else.
#[allow(clippy::too_many_arguments)]
pub fn backward_plan(
    gpu: &Gpu,
    m: &Unet,
    cache: &UnetCache,
    d_out: &[f32],
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
) -> Result<UnetGrads, String> {
    backward_impl(gpu, m, cache, d_out, tc, plan, wc, None)
}

/// Like [`backward`], but copies every device-computed gradient into `sink` (device
/// buffers in `flatten_weights` order) instead of downloading it. The returned gradients
/// hold only the host-computed tensors (the time embedding MLP and the per-resblock time
/// projection); everything else comes back empty.
pub fn backward_into(
    gpu: &Gpu,
    m: &Unet,
    cache: &UnetCache,
    d_out: &[f32],
    tc: bool,
    wc: &mut WeightCache,
    sink: &GradSink,
) -> Result<UnetGrads, String> {
    let plan = crate::backend::plan::default_plan();
    backward_impl(gpu, m, cache, d_out, tc, &plan, wc, Some(sink))
}

/// [`backward_into`] under an explicit kernel plan.
#[allow(clippy::too_many_arguments)]
pub fn backward_into_plan(
    gpu: &Gpu,
    m: &Unet,
    cache: &UnetCache,
    d_out: &[f32],
    tc: bool,
    plan: &KernelPlan,
    wc: &mut WeightCache,
    sink: &GradSink,
) -> Result<UnetGrads, String> {
    backward_impl(gpu, m, cache, d_out, tc, plan, wc, Some(sink))
}

/// One walk over the model's tensors, in `flatten_weights` order: `visit(slot, name, t)`.
/// Every per-tensor view (flatten, device bind, host-read flags, host refresh) is derived
/// from this single order.
fn walk_tensors(m: &mut Unet, visit: &mut dyn FnMut(usize, &'static str, &mut Vec<f32>)) {
    let mut slot = 0usize;
    let mut v = |name: &'static str, t: &mut Vec<f32>| {
        visit(slot, name, t);
        slot += 1;
    };
    v("time_w1", &mut m.time_w1);
    v("time_b1", &mut m.time_b1);
    v("time_w2", &mut m.time_w2);
    v("time_b2", &mut m.time_b2);
    v("init_w", &mut m.init_w);
    v("init_b", &mut m.init_b);
    for li in 0..m.down.len() {
        for b in m.down[li].iter_mut() {
            match b {
                Block::Res(rb) => walk_res(&mut v, rb),
                Block::Attn(aw) => walk_attn(&mut v, aw),
            }
        }
        if let Some((w, b)) = &mut m.down_conv[li] {
            v("down_w", w);
            v("down_b", b);
        }
    }
    walk_res(&mut v, &mut m.mid1);
    walk_attn(&mut v, &mut m.mid_attn);
    walk_res(&mut v, &mut m.mid2);
    for idx in 0..m.up.len() {
        for b in m.up[idx].iter_mut() {
            match b {
                Block::Res(rb) => walk_res(&mut v, rb),
                Block::Attn(aw) => walk_attn(&mut v, aw),
            }
        }
        if let Some((w, b)) = &mut m.up_conv[idx] {
            v("up_w", w);
            v("up_b", b);
        }
    }
    v("final_norm_w", &mut m.final_norm_w);
    v("final_norm_b", &mut m.final_norm_b);
    v("final_w", &mut m.final_w);
    v("final_b", &mut m.final_b);
}

fn walk_res(v: &mut dyn FnMut(&'static str, &mut Vec<f32>), rb: &mut ResBlockW) {
    v("norm1_w", &mut rb.norm1_w);
    v("norm1_b", &mut rb.norm1_b);
    v("conv1_w", &mut rb.conv1_w);
    v("conv1_b", &mut rb.conv1_b);
    v("tp_w", &mut rb.tp_w);
    v("tp_b", &mut rb.tp_b);
    v("norm2_w", &mut rb.norm2_w);
    v("norm2_b", &mut rb.norm2_b);
    v("conv2_w", &mut rb.conv2_w);
    v("conv2_b", &mut rb.conv2_b);
    v("skip_w", &mut rb.skip_w);
    v("skip_b", &mut rb.skip_b);
}

fn walk_attn(v: &mut dyn FnMut(&'static str, &mut Vec<f32>), aw: &mut AttnW) {
    v("norm_w", &mut aw.norm_w);
    v("norm_b", &mut aw.norm_b);
    v("qkv_w", &mut aw.qkv_w);
    v("qkv_b", &mut aw.qkv_b);
    v("proj_w", &mut aw.proj_w);
    v("proj_b", &mut aw.proj_b);
}

/// Tensors the cached forward/backward reads on the host: the time embedding MLP and the
/// per-resblock time projection.
fn is_host_read(name: &str) -> bool {
    name.starts_with("time_") || name == "tp_w" || name == "tp_b"
}

pub fn flatten_weights(m: &mut Unet) -> Vec<Vec<f32>> {
    let mut out = Vec::new();
    walk_tensors(m, &mut |_, _, t| out.push(t.clone()));
    out
}

/// Addresses of the model's own tensors, in the same order as [`flatten_weights`].
/// Used to bind each host tensor to the device buffer that holds its live values.
pub fn weight_addrs(m: &mut Unet) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    walk_tensors(m, &mut |_, _, t| out.push(t.as_ptr() as usize));
    out
}

/// Which tensors (in [`flatten_weights`] order) the cached forward/backward reads on the
/// host, so only those host copies need refreshing each step.
pub fn host_read_flags(m: &mut Unet) -> Vec<bool> {
    let mut out: Vec<bool> = Vec::new();
    walk_tensors(m, &mut |_, name, _| out.push(is_host_read(name)));
    out
}

/// Copy only the host-read tensors (see [`host_read_flags`]) into the model.
pub fn refresh_host_tensors(m: &mut Unet, tensors: &[Vec<f32>]) -> Result<(), String> {
    let mut err: Option<String> = None;
    walk_tensors(m, &mut |slot, name, t| {
        if err.is_some() || !is_host_read(name) {
            return;
        }
        match tensors.get(slot) {
            Some(src) if src.len() == t.len() => t.copy_from_slice(src),
            _ => {
                err = Some(format!(
                    "refresh_host_tensors: slot {slot} ({name}) has a different length"
                ))
            }
        }
    });
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}


// ---------------------------------------------------------------- weight plumbing + random init

/// The real FFHQ-64 model: 14,148,547 parameters, same as `ffhq_diffusion/model.py`.
pub fn ffhq64_config() -> UnetConfig {
    UnetConfig {
        image_size: 64,
        base_channels: 64,
        time_dim: 256,
        heads: 4,
        num_res_blocks: 2,
        mults: vec![1, 2, 2, 4],
        in_ch: 3,
        out_ch: 3,
        attention_resolutions: vec![16, 8],
    }
}

/// Deterministic LCG so runs are repeatable without any dependency.
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407))
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        // the top 32 bits: >> 33 left only 31, so next_f32 (>> 8) gave [0, 0.5)
        (self.0 >> 32) as u32
    }
    /// Uniform in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / 16_777_216.0
    }
    /// Standard normal (Box-Muller).
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
    /// Uniform in [0, n).
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n.max(1)
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| (self.next_f32() - 0.5) * scale).collect()
    }
}

/// PyTorch's default Conv2d / Linear init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)).
/// The fixed +-0.05 used before ignores fan_in, so the 512-channel convs started 3.4x
/// too large and the initial output RMS was ~7.4 (initial loss 55 instead of ~2).
fn rand_kaiming(rng: &mut Rng, n: usize, fan_in: usize) -> Vec<f32> {
    let bound = 1.0 / (fan_in.max(1) as f32).sqrt();
    rng.vec(n, 2.0 * bound)
}

fn rand_res(rng: &mut Rng, in_ch: usize, out_ch: usize, time_dim: usize) -> ResBlockW {
    let identity_skip = in_ch == out_ch;
    ResBlockW {
        in_ch,
        out_ch,
        norm1_w: vec![1.0; in_ch],
        norm1_b: vec![0.0; in_ch],
        conv1_w: rand_kaiming(rng, out_ch * in_ch * 9, in_ch * 9),
        conv1_b: vec![0.0; out_ch],
        tp_w: rand_kaiming(rng, out_ch * time_dim, time_dim),
        tp_b: vec![0.0; out_ch],
        norm2_w: vec![1.0; out_ch],
        norm2_b: vec![0.0; out_ch],
        conv2_w: rand_kaiming(rng, out_ch * out_ch * 9, out_ch * 9),
        conv2_b: vec![0.0; out_ch],
        skip_w: if identity_skip { vec![] } else { rand_kaiming(rng, out_ch * in_ch, in_ch) },
        skip_b: if identity_skip { vec![] } else { vec![0.0; out_ch] },
    }
}

fn rand_attn(rng: &mut Rng, ch: usize) -> AttnW {
    AttnW {
        ch,
        norm_w: vec![1.0; ch],
        norm_b: vec![0.0; ch],
        qkv_w: rand_kaiming(rng, 3 * ch * ch, ch),
        qkv_b: vec![0.0; 3 * ch],
        proj_w: vec![0.0; ch * ch],   // zero-init, as the PyTorch reference does
        proj_b: vec![0.0; ch],
    }
}

/// A randomly initialised model with the exact layout `load_with_io` reads.
pub fn random_unet(cfg: UnetConfig, seed: u64) -> Unet {
    let mut rng = Rng::new(seed);
    let td = cfg.time_dim;
    let nl = cfg.n_levels();

    let mut down = Vec::new();
    let mut down_conv = Vec::new();
    for i in 0..nl {
        let mut cur_in = if i == 0 { cfg.base_channels } else { cfg.level_ch(i - 1) };
        let ch_out = cfg.level_ch(i);
        let mut blocks = Vec::new();
        for _ in 0..cfg.num_res_blocks {
            blocks.push(Block::Res(rand_res(&mut rng, cur_in, ch_out, td)));
            cur_in = ch_out;
        }
        if cfg.has_attn(cfg.level_res(i)) {
            blocks.push(Block::Attn(rand_attn(&mut rng, ch_out)));
        }
        down.push(blocks);
        if i < nl - 1 {
            let c = cfg.level_ch(i);
            down_conv.push(Some((rand_kaiming(&mut rng, c * c * 9, c * 9), vec![0.0; c])));
        } else {
            down_conv.push(None);
        }
    }

    let ch_last = cfg.level_ch(nl - 1);
    let mid1 = rand_res(&mut rng, ch_last, ch_last, td);
    let mid_attn = rand_attn(&mut rng, ch_last);
    let mid2 = rand_res(&mut rng, ch_last, ch_last, td);

    let mut up = Vec::new();
    let mut up_conv = Vec::new();
    let mut cur = ch_last;
    for idx in 0..nl {
        let i = nl - 1 - idx;
        let skip = cfg.level_ch(i);
        let mut blocks = vec![
            Block::Res(rand_res(&mut rng, cur + skip, skip, td)),
            Block::Res(rand_res(&mut rng, skip, skip, td)),
        ];
        if cfg.has_attn(cfg.level_res(i)) {
            blocks.push(Block::Attn(rand_attn(&mut rng, skip)));
        }
        up.push(blocks);
        if i > 0 {
            up_conv.push(Some((rand_kaiming(&mut rng, skip * skip * 9, skip * 9), vec![0.0; skip])));
        } else {
            up_conv.push(None);
        }
        cur = skip;
    }

    let base_ch = cfg.level_ch(0);
    Unet {
        time_w1: rand_kaiming(&mut rng, td * 4 * td, td),
        time_b1: vec![0.0; td * 4],
        time_w2: rand_kaiming(&mut rng, td * td * 4, td * 4),
        time_b2: vec![0.0; td],
        init_w: rand_kaiming(&mut rng, cfg.base_channels * cfg.in_ch * 9, cfg.in_ch * 9),
        init_b: vec![0.0; cfg.base_channels],
        down,
        down_conv,
        mid1,
        mid_attn,
        mid2,
        up,
        up_conv,
        final_norm_w: vec![1.0; base_ch],
        final_norm_b: vec![0.0; base_ch],
        final_w: rand_kaiming(&mut rng, cfg.out_ch * base_ch * 9, base_ch * 9),
        final_b: vec![0.0; cfg.out_ch],
        cfg,
    }
}

fn put_weight(dst: &mut Vec<f32>, src: &[Vec<f32>], i: &mut usize) -> Result<(), String> {
    if *i >= src.len() {
        return Err("set_weights: not enough tensors".to_string());
    }
    if dst.len() != src[*i].len() {
        return Err(format!(
            "set_weights: tensor {} has {} values, expected {}",
            *i,
            src[*i].len(),
            dst.len()
        ));
    }
    dst.copy_from_slice(&src[*i]);
    *i += 1;
    Ok(())
}

/// Write a weight list (in `flatten_weights` order) back into the model.
pub fn set_weights(m: &mut Unet, tensors: &[Vec<f32>]) -> Result<(), String> {
    let mut i = 0usize;
    put_weight(&mut m.time_w1, tensors, &mut i)?;
    put_weight(&mut m.time_b1, tensors, &mut i)?;
    put_weight(&mut m.time_w2, tensors, &mut i)?;
    put_weight(&mut m.time_b2, tensors, &mut i)?;
    put_weight(&mut m.init_w, tensors, &mut i)?;
    put_weight(&mut m.init_b, tensors, &mut i)?;

    fn put_res(rb: &mut ResBlockW, t: &[Vec<f32>], i: &mut usize) -> Result<(), String> {
        put_weight(&mut rb.norm1_w, t, i)?;
        put_weight(&mut rb.norm1_b, t, i)?;
        put_weight(&mut rb.conv1_w, t, i)?;
        put_weight(&mut rb.conv1_b, t, i)?;
        put_weight(&mut rb.tp_w, t, i)?;
        put_weight(&mut rb.tp_b, t, i)?;
        put_weight(&mut rb.norm2_w, t, i)?;
        put_weight(&mut rb.norm2_b, t, i)?;
        put_weight(&mut rb.conv2_w, t, i)?;
        put_weight(&mut rb.conv2_b, t, i)?;
        put_weight(&mut rb.skip_w, t, i)?;
        put_weight(&mut rb.skip_b, t, i)?;
        Ok(())
    }
    fn put_attn(aw: &mut AttnW, t: &[Vec<f32>], i: &mut usize) -> Result<(), String> {
        put_weight(&mut aw.norm_w, t, i)?;
        put_weight(&mut aw.norm_b, t, i)?;
        put_weight(&mut aw.qkv_w, t, i)?;
        put_weight(&mut aw.qkv_b, t, i)?;
        put_weight(&mut aw.proj_w, t, i)?;
        put_weight(&mut aw.proj_b, t, i)?;
        Ok(())
    }

    let nl = m.down.len();
    for li in 0..nl {
        for b in m.down[li].iter_mut() {
            match b {
                Block::Res(rb) => put_res(rb, tensors, &mut i)?,
                Block::Attn(aw) => put_attn(aw, tensors, &mut i)?,
            }
        }
        if let Some((w, bb)) = m.down_conv[li].as_mut() {
            put_weight(w, tensors, &mut i)?;
            put_weight(bb, tensors, &mut i)?;
        }
    }
    put_res(&mut m.mid1, tensors, &mut i)?;
    put_attn(&mut m.mid_attn, tensors, &mut i)?;
    put_res(&mut m.mid2, tensors, &mut i)?;
    for idx in 0..m.up.len() {
        for b in m.up[idx].iter_mut() {
            match b {
                Block::Res(rb) => put_res(rb, tensors, &mut i)?,
                Block::Attn(aw) => put_attn(aw, tensors, &mut i)?,
            }
        }
        if let Some((w, bb)) = m.up_conv[idx].as_mut() {
            put_weight(w, tensors, &mut i)?;
            put_weight(bb, tensors, &mut i)?;
        }
    }
    put_weight(&mut m.final_norm_w, tensors, &mut i)?;
    put_weight(&mut m.final_norm_b, tensors, &mut i)?;
    put_weight(&mut m.final_w, tensors, &mut i)?;
    put_weight(&mut m.final_b, tensors, &mut i)?;
    if i != tensors.len() {
        return Err(format!("set_weights: {} tensors left over", tensors.len() - i));
    }
    Ok(())
}


/// Device copies of the model weights, uploaded once per (pointer, length).
/// The keys are the addresses of the host tensors, so the model must not move
/// while the cache is alive; call `clear()` when the weights change.
pub struct WeightCache {
    map: HashMap<(usize, usize), CUdeviceptr>,
    map_t: HashMap<(usize, usize), CUdeviceptr>,
    map_dx: HashMap<(usize, usize), CUdeviceptr>,
    map_wino: HashMap<(usize, usize), CUdeviceptr>,
    /// host weight address -> (length in floats, device buffer) that actually holds the
    /// live weight. When set, the transposed layouts are built on the device from that
    /// buffer, so the trainer never has to copy the weights back to the host.
    bind: HashMap<usize, (usize, CUdeviceptr)>,
    keep: Vec<Buffer>,
}

impl WeightCache {
    pub fn new() -> WeightCache {
        WeightCache {
            map: HashMap::new(),
            map_t: HashMap::new(),
            map_dx: HashMap::new(),
            map_wino: HashMap::new(),
            bind: HashMap::new(),
            keep: Vec::new(),
        }
    }

    /// Point a host weight slice at the device buffer that holds its live values.
    /// The host slice is then only used for its address (and its length).
    pub fn bind_dev(&mut self, w: &[f32], dev: CUdeviceptr) {
        self.bind.insert(w.as_ptr() as usize, (w.len(), dev));
    }

    /// Same, keyed by the raw address (see [`weight_addrs`]).
    pub fn bind_addr(&mut self, addr: usize, len: usize, dev: CUdeviceptr) {
        self.bind.insert(addr, (len, dev));
    }

    /// Device pointer for `w`: either a bound tensor itself or a sub-slice of one
    /// (the attention q/k/v projections are slices of one `qkv_w` tensor).
    fn dev_of(&self, w: &[f32]) -> Option<CUdeviceptr> {
        let addr = w.as_ptr() as usize;
        let bytes = w.len() * 4;
        if let Some(&(len, dev)) = self.bind.get(&addr) {
            if w.len() <= len {
                return Some(dev);
            }
        }
        for (&base, &(len, dev)) in self.bind.iter() {
            let end = base + len * 4;
            if addr >= base && addr + bytes <= end {
                return Some(dev + (addr - base) as u64);
            }
        }
        None
    }

    /// Upload `s` on first sight, then return its device pointer. A bound tensor is not
    /// uploaded at all: its device buffer already holds the live values.
    pub fn ptr(&mut self, gpu: &Gpu, s: &[f32]) -> Result<CUdeviceptr, String> {
        let key = (s.as_ptr() as usize, s.len());
        if let Some(p) = self.map.get(&key) {
            return Ok(*p);
        }
        if let Some(dev) = self.dev_of(s) {
            self.map.insert(key, dev);
            return Ok(dev);
        }
        let b = Buffer::from_slice(gpu, s)?;
        let p = b.ptr();
        self.keep.push(b);
        self.map.insert(key, p);
        Ok(p)
    }

    /// Upload the 3x3 conv weight transposed to (9*cin, cout) for the NHWC forward.
    pub fn wt_conv(&mut self, gpu: &Gpu, w: &[f32], cin: usize, cout: usize) -> Result<CUdeviceptr, String> {
        let key = (w.as_ptr() as usize, w.len());
        if let Some(p) = self.map_t.get(&key) {
            return Ok(*p);
        }
        // the transpose kernel writes every element, so the buffer needs no zeroing
        let b = gpu.alloc(9 * cin * cout)?;
        match self.dev_of(w) {
            Some(src) => prof::timed(gpu, "wt_transpose", || kernels::wt_conv3_dev_raw(gpu, src, b.ptr(), cin, cout))?,
            None => {
                let t = kernels::transpose_conv_weight(w, cin, cout);
                b.copy_from(&t)?;
            }
        }
        let p = b.ptr();
        self.keep.push(b);
        self.map_t.insert(key, p);
        Ok(p)
    }

    /// Upload a 3x3 conv weight in the (9, cout, cin) layout the tc dX kernel reads.
    pub fn wt_dx(&mut self, gpu: &Gpu, w: &[f32], cin: usize, cout: usize) -> Result<CUdeviceptr, String> {
        let key = (w.as_ptr() as usize, w.len());
        if let Some(p) = self.map_dx.get(&key) {
            return Ok(*p);
        }
        let b = gpu.alloc(9 * cout * cin)?;
        match self.dev_of(w) {
            Some(src) => prof::timed(gpu, "wt_transpose", || kernels::wt_dx3_dev_raw(gpu, src, b.ptr(), cin, cout))?,
            None => {
                let t = kernels::transpose_conv_weight_dx(w, cin, cout);
                b.copy_from(&t)?;
            }
        }
        let p = b.ptr();
        self.keep.push(b);
        self.map_dx.insert(key, p);
        Ok(p)
    }

    /// Upload a 1x1 conv weight transposed to (cin, cout) for the NHWC forward.
    pub fn wt_1x1(&mut self, gpu: &Gpu, w: &[f32], cin: usize, cout: usize) -> Result<CUdeviceptr, String> {
        let key = (w.as_ptr() as usize, w.len());
        if let Some(p) = self.map_t.get(&key) {
            return Ok(*p);
        }
        let b = gpu.alloc(cin * cout)?;
        match self.dev_of(w) {
            Some(src) => prof::timed(gpu, "wt_transpose", || kernels::wt_1x1_dev_raw(gpu, src, b.ptr(), cin, cout))?,
            None => {
                let t = kernels::transpose_conv1x1_weight(w, cin, cout);
                b.copy_from(&t)?;
            }
        }
        let p = b.ptr();
        self.keep.push(b);
        self.map_t.insert(key, p);
        Ok(p)
    }

    /// Upload the Winograd F(2x2, 3x3) transform of a 3x3 weight: (16, cin, cout).
    /// The transform is done on the host, so it needs the host values: with device-bound
    /// weights (the trainer's fast path) it is refused instead of silently reading stale
    /// host copies.
    pub fn wt_wino(&mut self, gpu: &Gpu, w: &[f32], cin: usize, cout: usize) -> Result<CUdeviceptr, String> {
        let key = (w.as_ptr() as usize, w.len());
        if let Some(p) = self.map_wino.get(&key) {
            return Ok(*p);
        }
        if self.dev_of(w).is_some() {
            return Err(
                "WeightCache: Winograd needs host weights; run with --no-wino (or FFHQ_WINO=0)"
                    .to_string(),
            );
        }
        let t = kernels::wino_weight_host(w, cin, cout);
        let b = Buffer::from_slice(gpu, &t)?;
        let p = b.ptr();
        self.keep.push(b);
        self.map_wino.insert(key, p);
        Ok(p)
    }

    /// Forget every cached upload (after the host weights changed).
    pub fn clear(&mut self) {
        self.map.clear();
        self.map_t.clear();
        self.map_dx.clear();
        self.map_wino.clear();
        self.keep.clear();
    }
}

impl Default for WeightCache {
    fn default() -> Self {
        WeightCache::new()
    }
}

#[cfg(test)]
mod rng_tests {
    use super::Rng;

    #[test]
    fn next_f32_covers_the_unit_interval() {
        let mut r = Rng::new(1);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for _ in 0..10_000 {
            let v = r.next_f32();
            lo = lo.min(v);
            hi = hi.max(v);
        }
        assert!(lo < 0.01 && hi > 0.99, "next_f32 range {lo}..{hi}");
    }

    #[test]
    fn normal_has_unit_variance() {
        let mut r = Rng::new(1);
        let n = 200_000;
        let var = (0..n).map(|_| (r.normal() as f64).powi(2)).sum::<f64>() / n as f64;
        assert!((var - 1.0).abs() < 0.02, "var = {var}");
    }
}
