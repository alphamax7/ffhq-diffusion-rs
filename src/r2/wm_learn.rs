//! R2-05 — the learned systems: a recurrent event encoder and a bounded-window
//! feed-forward encoder, both evaluated online, one event at a time.
//!
//! ## What the model sees
//!
//! Only the event stream, in order. The encoding of one event is a one-hot block per
//! field: the event kind, two entity slots, an attribute name, a relation name, a value and
//! a priority. No field names an answer, a split, a delay, the position of the query, the
//! generator's intent or any other metadata. The answer of a query is produced from the
//! hidden state reached *after* reading that query event, and nothing later in the stream
//! is visible: [`features`] is a pure function of one event, and the recurrent state at
//! step `t` is a function of events `0..=t` only.
//!
//! ## What memory is carried
//!
//! * the **recurrent** model keeps a hidden vector `h_t` of `H` numbers between steps:
//!   `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`, `h_0 = 0`. That hidden vector is the only
//!   memory; it is not a summary supplied by the environment.
//! * the **window** model keeps nothing: it reads the last `W` events and the query event
//!   and applies an MLP. Events older than `W` are invisible to it.
//!
//! The answer head is masked by the query type: an attribute query can answer a value or
//! `NONE`, a relation query can answer `YES` or `NO`. Both models use the same mask.

use crate::data::sampler::SplitMix64;

use super::wm::{
    Ans, Ev, ANS_NO, ANS_NONE, ANS_YES, EV_KINDS, N_ANS, N_ATTR, N_ENT, N_PRIO, N_REL, N_VAL,
};
use super::wm_gen::Stream;

/// Width of the encoding of one event.
pub const D: usize = EV_KINDS + N_ENT + N_ENT + N_ATTR + N_REL + N_VAL + N_PRIO;

/// The one-hot encoding of one event. The only input any learned model receives.
pub fn features(ev: &Ev) -> [f64; D] {
    let mut x = [0.0; D];
    x[ev.kind()] = 1.0;
    let mut ent_a: Option<usize> = None;
    let mut ent_b: Option<usize> = None;
    let mut attr: Option<usize> = None;
    let mut rel: Option<usize> = None;
    let mut val: Option<usize> = None;
    let mut prio: Option<usize> = None;
    match *ev {
        Ev::SetAttr {
            ent,
            attr: a,
            val: v,
            prio: p,
        } => {
            ent_a = Some(ent);
            attr = Some(a);
            val = Some(v);
            prio = Some(p);
        }
        Ev::DelAttr { ent, attr: a, prio: p } => {
            ent_a = Some(ent);
            attr = Some(a);
            prio = Some(p);
        }
        Ev::AddRel { rel: r, a, b, prio: p } => {
            rel = Some(r);
            ent_a = Some(a);
            ent_b = Some(b);
            prio = Some(p);
        }
        Ev::DelRel { rel: r, a, b, prio: p } => {
            rel = Some(r);
            ent_a = Some(a);
            ent_b = Some(b);
            prio = Some(p);
        }
        Ev::Rename { from, to } => {
            ent_a = Some(from);
            ent_b = Some(to);
        }
        Ev::QueryAttr { ent, attr: a } => {
            ent_a = Some(ent);
            attr = Some(a);
        }
        Ev::QueryRel { rel: r, a, b } => {
            rel = Some(r);
            ent_a = Some(a);
            ent_b = Some(b);
        }
        Ev::Distract { ent } => {
            ent_a = Some(ent);
        }
    }
    let base_ent_b = EV_KINDS + N_ENT;
    let base_attr = base_ent_b + N_ENT;
    let base_rel = base_attr + N_ATTR;
    let base_val = base_rel + N_REL;
    let base_prio = base_val + N_VAL;
    if let Some(e) = ent_a {
        x[EV_KINDS + e] = 1.0;
    }
    if let Some(e) = ent_b {
        x[base_ent_b + e] = 1.0;
    }
    if let Some(a) = attr {
        x[base_attr + a] = 1.0;
    }
    if let Some(r) = rel {
        x[base_rel + r] = 1.0;
    }
    if let Some(v) = val {
        x[base_val + v] = 1.0;
    }
    if let Some(p) = prio {
        x[base_prio + p] = 1.0;
    }
    x
}

/// The answer mask of a query event: which answer indices are legal.
pub fn answer_mask(q: &Ev) -> [bool; N_ANS] {
    let mut m = [false; N_ANS];
    match q {
        Ev::QueryAttr { .. } => {
            for i in 0..N_VAL {
                m[i] = true;
            }
            m[ANS_NONE] = true;
        }
        _ => {
            m[ANS_YES] = true;
            m[ANS_NO] = true;
        }
    }
    m
}

fn masked_softmax(scores: &[f64], mask: &[bool; N_ANS]) -> Vec<f64> {
    let mut mx = f64::NEG_INFINITY;
    for i in 0..N_ANS {
        if mask[i] && scores[i] > mx {
            mx = scores[i];
        }
    }
    let mut p = vec![0.0; N_ANS];
    let mut z = 0.0;
    for i in 0..N_ANS {
        if mask[i] {
            p[i] = (scores[i] - mx).exp();
            z += p[i];
        }
    }
    if z > 0.0 {
        for v in p.iter_mut() {
            *v /= z;
        }
    }
    p
}

/// The argmax over the legal answers (ties keep the first index).
pub fn argmax(scores: &[f64], mask: &[bool; N_ANS]) -> Ans {
    let mut best = 0usize;
    let mut bs = f64::NEG_INFINITY;
    for i in 0..N_ANS {
        if mask[i] && scores[i] > bs {
            bs = scores[i];
            best = i;
        }
    }
    best
}

// ------------------------------------------------------------- the RNN ----

/// A compact Elman RNN: `D -> H (tanh)`, with an answer head `H -> N_ANS`.
#[derive(Clone, Debug)]
pub struct Rnn {
    /// Input weights, `H x D`.
    pub wx: Vec<f64>,
    /// Recurrent weights, `H x H`.
    pub wh: Vec<f64>,
    /// Hidden bias, `H`.
    pub b: Vec<f64>,
    /// Output weights, `N_ANS x H`.
    pub wo: Vec<f64>,
    /// Output bias, `N_ANS`.
    pub bo: Vec<f64>,
    /// Hidden width.
    pub h: usize,
}

impl Rnn {
    /// A deterministic initialisation.
    pub fn init(h: usize, seed: u64) -> Rnn {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, scale: f64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale)
                .collect()
        };
        Rnn {
            wx: fill(h * D, 0.3),
            wh: fill(h * h, 0.2),
            b: vec![0.0; h],
            wo: fill(N_ANS * h, 0.3),
            bo: vec![0.0; N_ANS],
            h,
        }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.wx.len() + self.wh.len() + self.b.len() + self.wo.len() + self.bo.len()
    }
    /// Parameter bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }
    /// Run the hidden state forward over a prefix of events, returning the state after
    /// each event. `h_0 = 0`.
    pub fn hidden_states(&self, events: &[Ev]) -> Vec<Vec<f64>> {
        let mut out = Vec::with_capacity(events.len());
        let mut h = vec![0.0; self.h];
        for ev in events.iter() {
            let x = features(ev);
            let mut z = vec![0.0; self.h];
            for r in 0..self.h {
                let mut acc = self.b[r];
                for c in 0..D {
                    acc += self.wx[r * D + c] * x[c];
                }
                for k in 0..self.h {
                    acc += self.wh[r * self.h + k] * h[k];
                }
                z[r] = acc.tanh();
            }
            h = z;
            out.push(h.clone());
        }
        out
    }
    /// The answer scores at a hidden state.
    pub fn head(&self, h: &[f64]) -> Vec<f64> {
        let mut s = self.bo.clone();
        for a in 0..N_ANS {
            for k in 0..self.h {
                s[a] += self.wo[a * self.h + k] * h[k];
            }
        }
        s
    }
}

/// The gradients of an RNN.
#[derive(Clone, Debug, Default)]
pub struct Grads {
    /// Gradient of `wx`.
    pub wx: Vec<f64>,
    /// Gradient of `wh`.
    pub wh: Vec<f64>,
    /// Gradient of `b`.
    pub b: Vec<f64>,
    /// Gradient of `wo`.
    pub wo: Vec<f64>,
    /// Gradient of `bo`.
    pub bo: Vec<f64>,
}

/// The loss and gradient of one stream (full BPTT over the whole stream).
///
/// `answers[k]` is the target of the query at index `queries[k]`. The loss is the sum of
/// the per-query cross-entropies.
pub fn rnn_grad(m: &Rnn, s: &Stream) -> (f64, Grads) {
    let h = m.h;
    let n = s.events.len();
    let xs: Vec<[f64; D]> = s.events.iter().map(features).collect();
    // forward
    let mut hs: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut cur = vec![0.0; h];
    for t in 0..n {
        let mut z = vec![0.0; h];
        for r in 0..h {
            let mut acc = m.b[r];
            for c in 0..D {
                acc += m.wx[r * D + c] * xs[t][c];
            }
            for k in 0..h {
                acc += m.wh[r * h + k] * cur[k];
            }
            z[r] = acc.tanh();
        }
        cur = z;
        hs.push(cur.clone());
    }
    let mut g = Grads {
        wx: vec![0.0; h * D],
        wh: vec![0.0; h * h],
        b: vec![0.0; h],
        wo: vec![0.0; N_ANS * h],
        bo: vec![0.0; N_ANS],
    };
    let mut loss = 0.0;
    // per-step upstream gradient on the hidden state
    let mut dh: Vec<Vec<f64>> = vec![vec![0.0; h]; n];
    for (k, &t) in s.queries.iter().enumerate() {
        let mask = answer_mask(&s.events[t]);
        let scores = m.head(&hs[t]);
        let p = masked_softmax(&scores, &mask);
        let y = s.answers[k];
        loss += -(p[y].max(1e-12)).ln();
        let mut dscore = p.clone();
        dscore[y] -= 1.0;
        for a in 0..N_ANS {
            if !mask[a] {
                dscore[a] = 0.0;
            }
        }
        for a in 0..N_ANS {
            g.bo[a] += dscore[a];
            for r in 0..h {
                g.wo[a * h + r] += dscore[a] * hs[t][r];
                dh[t][r] += dscore[a] * m.wo[a * h + r];
            }
        }
    }
    // backward through time
    let mut dnext = vec![0.0; h];
    for t in (0..n).rev() {
        let mut dz = vec![0.0; h];
        for r in 0..h {
            let hval = hs[t][r];
            dz[r] = (dh[t][r] + dnext[r]) * (1.0 - hval * hval);
        }
        for r in 0..h {
            g.b[r] += dz[r];
            for c in 0..D {
                g.wx[r * D + c] += dz[r] * xs[t][c];
            }
            if t > 0 {
                for k in 0..h {
                    g.wh[r * h + k] += dz[r] * hs[t - 1][k];
                }
            }
        }
        let mut dprev = vec![0.0; h];
        for k in 0..h {
            let mut acc = 0.0;
            for r in 0..h {
                acc += m.wh[r * h + k] * dz[r];
            }
            dprev[k] = acc;
        }
        dnext = dprev;
    }
    (loss, g)
}

/// One SGD step on an RNN.
pub fn rnn_step(m: &mut Rnn, g: &Grads, lr: f64) {
    for i in 0..m.wx.len() {
        m.wx[i] -= lr * g.wx[i];
    }
    for i in 0..m.wh.len() {
        m.wh[i] -= lr * g.wh[i];
    }
    for i in 0..m.b.len() {
        m.b[i] -= lr * g.b[i];
    }
    for i in 0..m.wo.len() {
        m.wo[i] -= lr * g.wo[i];
    }
    for i in 0..m.bo.len() {
        m.bo[i] -= lr * g.bo[i];
    }
}

// ------------------------------------------------------- the window MLP ----

/// A feed-forward model over the last `W` events plus the query event.
#[derive(Clone, Debug)]
pub struct Window {
    /// Window length (events kept).
    pub w: usize,
    /// First-layer weights, `H2 x (D*(W+1))`.
    pub w1: Vec<f64>,
    /// First-layer bias.
    pub b1: Vec<f64>,
    /// Second-layer weights, `N_ANS x H2`.
    pub w2: Vec<f64>,
    /// Second-layer bias.
    pub b2: Vec<f64>,
    /// Hidden width.
    pub h: usize,
}

impl Window {
    /// A deterministic initialisation.
    pub fn init(w: usize, h: usize, seed: u64) -> Window {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, scale: f64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale)
                .collect()
        };
        let din = D * (w + 1);
        Window {
            w,
            w1: fill(h * din, 0.3),
            b1: vec![0.0; h],
            w2: fill(N_ANS * h, 0.3),
            b2: vec![0.0; N_ANS],
            h,
        }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
    /// Parameter bytes.
    pub fn bytes(&self) -> usize {
        self.parameters() * std::mem::size_of::<f64>()
    }
    /// The input vector at step `t`: the last `W` events before `t` (padded with zeros on
    /// the left) followed by the event at `t`.
    pub fn input_at(&self, xs: &[[f64; D]], t: usize) -> Vec<f64> {
        let din = D * (self.w + 1);
        let mut v = vec![0.0; din];
        for j in 0..self.w {
            // slot j holds the event at t - W + j
            let idx = t as isize - self.w as isize + j as isize;
            if idx >= 0 {
                let src = &xs[idx as usize];
                for c in 0..D {
                    v[j * D + c] = src[c];
                }
            }
        }
        for c in 0..D {
            v[self.w * D + c] = xs[t][c];
        }
        v
    }
    /// The answer scores at step `t`.
    pub fn scores_at(&self, xs: &[[f64; D]], t: usize) -> Vec<f64> {
        let v = self.input_at(xs, t);
        let din = D * (self.w + 1);
        let mut hid = vec![0.0; self.h];
        for r in 0..self.h {
            let mut acc = self.b1[r];
            for c in 0..din {
                acc += self.w1[r * din + c] * v[c];
            }
            hid[r] = acc.tanh();
        }
        let mut s = self.b2.clone();
        for a in 0..N_ANS {
            for r in 0..self.h {
                s[a] += self.w2[a * self.h + r] * hid[r];
            }
        }
        s
    }
}

/// The loss and gradient of one stream for the window model (queries are scored
/// independently; there is no state between steps).
pub fn window_grad(m: &Window, s: &Stream) -> (f64, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let din = D * (m.w + 1);
    let xs: Vec<[f64; D]> = s.events.iter().map(features).collect();
    let mut gw1 = vec![0.0; m.h * din];
    let mut gb1 = vec![0.0; m.h];
    let mut gw2 = vec![0.0; N_ANS * m.h];
    let mut gb2 = vec![0.0; N_ANS];
    let mut loss = 0.0;
    for (k, &t) in s.queries.iter().enumerate() {
        let v = m.input_at(&xs, t);
        let mut hid = vec![0.0; m.h];
        for r in 0..m.h {
            let mut acc = m.b1[r];
            for c in 0..din {
                acc += m.w1[r * din + c] * v[c];
            }
            hid[r] = acc.tanh();
        }
        let mut sc = m.b2.clone();
        for a in 0..N_ANS {
            for r in 0..m.h {
                sc[a] += m.w2[a * m.h + r] * hid[r];
            }
        }
        let mask = answer_mask(&s.events[t]);
        let p = masked_softmax(&sc, &mask);
        let y = s.answers[k];
        loss += -(p[y].max(1e-12)).ln();
        let mut ds = p.clone();
        ds[y] -= 1.0;
        for a in 0..N_ANS {
            if !mask[a] {
                ds[a] = 0.0;
            }
        }
        for a in 0..N_ANS {
            gb2[a] += ds[a];
            for r in 0..m.h {
                gw2[a * m.h + r] += ds[a] * hid[r];
                let dz = ds[a] * m.w2[a * m.h + r] * (1.0 - hid[r] * hid[r]);
                gb1[r] += dz;
                for c in 0..din {
                    gw1[r * din + c] += dz * v[c];
                }
            }
        }
    }
    (loss, gw1, gb1, gw2, gb2)
}

/// One SGD step on the window model.
pub fn window_step(m: &mut Window, g: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), lr: f64) {
    for i in 0..m.w1.len() {
        m.w1[i] -= lr * g.0[i];
    }
    for i in 0..m.b1.len() {
        m.b1[i] -= lr * g.1[i];
    }
    for i in 0..m.w2.len() {
        m.w2[i] -= lr * g.2[i];
    }
    for i in 0..m.b2.len() {
        m.b2[i] -= lr * g.3[i];
    }
}

// ------------------------------------------------------------ optimiser ----

/// Adam on one parameter array.
#[derive(Clone, Debug)]
pub struct Adam {
    m: Vec<f64>,
    v: Vec<f64>,
    t: u32,
}

impl Adam {
    /// A fresh optimiser state for `n` parameters.
    pub fn new(n: usize) -> Adam {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
            t: 0,
        }
    }
    /// One Adam update of `p` with gradient `g`.
    pub fn step(&mut self, p: &mut [f64], g: &[f64], lr: f64) {
        let b1 = 0.9f64;
        let b2 = 0.999f64;
        let eps = 1e-8f64;
        self.t += 1;
        let c1 = 1.0 - b1.powi(self.t as i32);
        let c2 = 1.0 - b2.powi(self.t as i32);
        for i in 0..p.len() {
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * g[i];
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * g[i] * g[i];
            let mh = self.m[i] / c1;
            let vh = self.v[i] / c2;
            p[i] -= lr * mh / (vh.sqrt() + eps);
        }
    }
}

/// The Adam state of an RNN.
#[derive(Clone, Debug)]
pub struct RnnAdam {
    wx: Adam,
    wh: Adam,
    b: Adam,
    wo: Adam,
    bo: Adam,
}

impl RnnAdam {
    /// Fresh optimiser state for `m`.
    pub fn new(m: &Rnn) -> RnnAdam {
        RnnAdam {
            wx: Adam::new(m.wx.len()),
            wh: Adam::new(m.wh.len()),
            b: Adam::new(m.b.len()),
            wo: Adam::new(m.wo.len()),
            bo: Adam::new(m.bo.len()),
        }
    }
    /// One Adam step on an RNN.
    pub fn step(&mut self, m: &mut Rnn, g: &Grads, lr: f64) {
        self.wx.step(&mut m.wx, &g.wx, lr);
        self.wh.step(&mut m.wh, &g.wh, lr);
        self.b.step(&mut m.b, &g.b, lr);
        self.wo.step(&mut m.wo, &g.wo, lr);
        self.bo.step(&mut m.bo, &g.bo, lr);
    }
}

/// The Adam state of the window model.
#[derive(Clone, Debug)]
pub struct WindowAdam {
    w1: Adam,
    b1: Adam,
    w2: Adam,
    b2: Adam,
}

impl WindowAdam {
    /// Fresh optimiser state for `m`.
    pub fn new(m: &Window) -> WindowAdam {
        WindowAdam {
            w1: Adam::new(m.w1.len()),
            b1: Adam::new(m.b1.len()),
            w2: Adam::new(m.w2.len()),
            b2: Adam::new(m.b2.len()),
        }
    }
    /// One Adam step on the window model.
    pub fn step(&mut self, m: &mut Window, g: &(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), lr: f64) {
        self.w1.step(&mut m.w1, &g.0, lr);
        self.b1.step(&mut m.b1, &g.1, lr);
        self.w2.step(&mut m.w2, &g.2, lr);
        self.b2.step(&mut m.b2, &g.3, lr);
    }
}

// ------------------------------------------------------------- training ----

/// Training statistics.
#[derive(Clone, Debug, Default)]
pub struct TrainStats {
    /// Streams used.
    pub streams: usize,
    /// Queries used.
    pub queries: usize,
    /// Epochs.
    pub epochs: usize,
    /// Mean per-query loss before training.
    pub initial_loss: f64,
    /// Mean per-query loss after the last epoch.
    pub final_loss: f64,
    /// Parameters.
    pub parameters: usize,
}

fn shuffle_idx(rng: &mut SplitMix64, order: &mut [usize]) {
    for i in (1..order.len()).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
}

/// Train the recurrent model.
pub fn train_rnn(
    streams: &[Stream],
    h: usize,
    epochs: usize,
    lr: f64,
    seed: u64,
) -> (Rnn, TrainStats) {
    let mut m = Rnn::init(h, seed);
    let queries: usize = streams.iter().map(|s| s.queries.len()).sum();
    let mut stats = TrainStats {
        streams: streams.len(),
        queries,
        epochs,
        parameters: m.parameters(),
        ..TrainStats::default()
    };
    stats.initial_loss = mean_loss_rnn(&m, streams);
    stats.final_loss = stats.initial_loss;
    let mut order: Vec<usize> = (0..streams.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0D05_D05D);
    let mut opt = RnnAdam::new(&m);
    for _ in 0..epochs {
        shuffle_idx(&mut rng, &mut order);
        let mut sum = 0.0;
        for &i in order.iter() {
            let (l, g) = rnn_grad(&m, &streams[i]);
            opt.step(&mut m, &g, lr);
            sum += l;
        }
        stats.final_loss = sum / (queries.max(1) as f64);
    }
    (m, stats)
}

fn mean_loss_rnn(m: &Rnn, streams: &[Stream]) -> f64 {
    let mut sum = 0.0;
    let mut q = 0usize;
    for s in streams {
        let (l, _) = rnn_grad(m, s);
        sum += l;
        q += s.queries.len();
    }
    if q == 0 {
        0.0
    } else {
        sum / q as f64
    }
}

/// Train the bounded-window model.
pub fn train_window(
    streams: &[Stream],
    w: usize,
    h: usize,
    epochs: usize,
    lr: f64,
    seed: u64,
) -> (Window, TrainStats) {
    let mut m = Window::init(w, h, seed);
    let queries: usize = streams.iter().map(|s| s.queries.len()).sum();
    let mut stats = TrainStats {
        streams: streams.len(),
        queries,
        epochs,
        parameters: m.parameters(),
        ..TrainStats::default()
    };
    stats.initial_loss = mean_loss_window(&m, streams);
    stats.final_loss = stats.initial_loss;
    let mut order: Vec<usize> = (0..streams.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0D05_D05D);
    let mut opt = WindowAdam::new(&m);
    for _ in 0..epochs {
        shuffle_idx(&mut rng, &mut order);
        let mut sum = 0.0;
        for &i in order.iter() {
            let (l, gw1, gb1, gw2, gb2) = window_grad(&m, &streams[i]);
            opt.step(&mut m, &(gw1, gb1, gw2, gb2), lr);
            sum += l;
        }
        stats.final_loss = sum / (queries.max(1) as f64);
    }
    (m, stats)
}

fn mean_loss_window(m: &Window, streams: &[Stream]) -> f64 {
    let mut sum = 0.0;
    let mut q = 0usize;
    for s in streams {
        let (l, _, _, _, _) = window_grad(m, s);
        sum += l;
        q += s.queries.len();
    }
    if q == 0 {
        0.0
    } else {
        sum / q as f64
    }
}

// ----------------------------------------------------------- evaluation ----

/// The prediction of a policy at query step `t` of a stream.
pub type Policy<'a> = &'a dyn Fn(&Stream, usize) -> Ans;

/// A Wilson 95 % confidence interval of `k` successes in `n` trials.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z = 1.959_963_984_540_054f64;
    let p = k as f64 / n as f64;
    let z2 = z * z;
    let den = 1.0 + z2 / n as f64;
    let centre = (p + z2 / (2.0 * n as f64)) / den;
    let half = z * ((p * (1.0 - p) / n as f64 + z2 / (4.0 * n as f64 * n as f64)).sqrt()) / den;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}

/// One accuracy bucket (by delay or by depth).
#[derive(Clone, Debug, Default)]
pub struct Bucket {
    /// The bucket label.
    pub label: String,
    /// Queries in the bucket.
    pub n: usize,
    /// Correct answers.
    pub correct: usize,
}

/// The evaluation of one policy on one split.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Streams.
    pub streams: usize,
    /// Queries.
    pub queries: usize,
    /// Correct answers.
    pub correct: usize,
    /// Streams whose every query is answered correctly.
    pub streams_exact: usize,
    /// Accuracy by delay bucket.
    pub by_delay: Vec<Bucket>,
    /// Accuracy by depth bucket.
    pub by_depth: Vec<Bucket>,
    /// Accuracy by query type: `[attribute, relation]`.
    pub by_type: [Bucket; 2],
    /// Accuracy when the stream contains a dominated (conflicting) write.
    pub conflict: Bucket,
    /// Accuracy when the stream contains a rename.
    pub rename: Bucket,
}

impl Metrics {
    /// Exact answer accuracy.
    pub fn accuracy(&self) -> f64 {
        if self.queries == 0 {
            0.0
        } else {
            self.correct as f64 / self.queries as f64
        }
    }
    /// Sequence-level accuracy: the fraction of streams with every query correct.
    pub fn sequence_accuracy(&self) -> f64 {
        if self.streams == 0 {
            0.0
        } else {
            self.streams_exact as f64 / self.streams as f64
        }
    }
    /// The 95 % Wilson interval of the exact answer accuracy.
    pub fn ci(&self) -> (f64, f64) {
        wilson(self.correct, self.queries)
    }
}

fn delay_bucket(d: usize) -> &'static str {
    match d {
        0 => "0",
        1..=2 => "1-2",
        3..=5 => "3-5",
        6..=8 => "6-8",
        _ => "9+",
    }
}

fn depth_bucket(d: usize) -> &'static str {
    match d {
        0 => "0",
        1..=2 => "1-2",
        3..=5 => "3-5",
        _ => "6+",
    }
}

const DELAY_LABELS: [&str; 5] = ["0", "1-2", "3-5", "6-8", "9+"];
const DEPTH_LABELS: [&str; 4] = ["0", "1-2", "3-5", "6+"];

/// Evaluate a policy on a list of streams. The policy sees a stream and a query step index
/// and must return the answer; a policy that would look past the query step is impossible
/// because the recurrent hidden state at step `t` is computed from `events[..=t]` only and
/// the window model reads only `events[..=t]`.
pub fn evaluate(streams: &[Stream], policy: Policy) -> Metrics {
    let mut m = Metrics {
        streams: streams.len(),
        by_delay: DELAY_LABELS
            .iter()
            .map(|l| Bucket {
                label: l.to_string(),
                ..Bucket::default()
            })
            .collect(),
        by_depth: DEPTH_LABELS
            .iter()
            .map(|l| Bucket {
                label: l.to_string(),
                ..Bucket::default()
            })
            .collect(),
        by_type: [
            Bucket {
                label: "attr".to_string(),
                ..Bucket::default()
            },
            Bucket {
                label: "rel".to_string(),
                ..Bucket::default()
            },
        ],
        conflict: Bucket {
            label: "conflict".to_string(),
            ..Bucket::default()
        },
        rename: Bucket {
            label: "rename".to_string(),
            ..Bucket::default()
        },
        ..Metrics::default()
    };
    for s in streams {
        let mut all_ok = true;
        for (k, &t) in s.queries.iter().enumerate() {
            let pred = policy(s, t);
            let ok = pred == s.answers[k];
            m.queries += 1;
            if ok {
                m.correct += 1;
            } else {
                all_ok = false;
            }
            let db = DELAY_LABELS
                .iter()
                .position(|l| *l == delay_bucket(s.delays[k]))
                .unwrap();
            m.by_delay[db].n += 1;
            if ok {
                m.by_delay[db].correct += 1;
            }
            let xb = DEPTH_LABELS
                .iter()
                .position(|l| *l == depth_bucket(s.depths[k]))
                .unwrap();
            m.by_depth[xb].n += 1;
            if ok {
                m.by_depth[xb].correct += 1;
            }
            let ty = if matches!(s.events[t], Ev::QueryAttr { .. }) {
                0
            } else {
                1
            };
            m.by_type[ty].n += 1;
            if ok {
                m.by_type[ty].correct += 1;
            }
            if s.has_conflict {
                m.conflict.n += 1;
                if ok {
                    m.conflict.correct += 1;
                }
            }
            if s.has_rename {
                m.rename.n += 1;
                if ok {
                    m.rename.correct += 1;
                }
            }
        }
        if all_ok {
            m.streams_exact += 1;
        }
    }
    m
}

// ------------------------------------------------------------ policies ----

/// The learned recurrent policy: the argmax of the answer head at the query step.
pub fn rnn_policy(m: &Rnn, s: &Stream, t: usize) -> Ans {
    let hs = m.hidden_states(&s.events[..=t]);
    let h = &hs[t];
    let scores = m.head(h);
    argmax(&scores, &answer_mask(&s.events[t]))
}

/// The learned window policy.
pub fn window_policy(m: &Window, s: &Stream, t: usize) -> Ans {
    let xs: Vec<[f64; D]> = s.events[..=t].iter().map(features).collect();
    let scores = m.scores_at(&xs, t);
    argmax(&scores, &answer_mask(&s.events[t]))
}

/// The rule-based state tracker: replay the stream online with the reference engine and
/// answer from the state. This is the exact reference, reported for comparison.
pub fn rule_tracker(s: &Stream, t: usize) -> Ans {
    let st = super::wm::State::after(&s.events[..t]);
    st.query(&s.events[t])
}

/// A bounded-window rule: look at the last `w` events before the query for the most recent
/// write to the queried key and answer it; `w = 1` is the last-observation baseline.
/// Renames and priorities are ignored — it is a plain recent-write reader.
pub fn window_rule(s: &Stream, t: usize, w: usize) -> Ans {
    let q = &s.events[t];
    let lo = t.saturating_sub(w);
    let mut ans: Option<Ans> = None;
    for j in (lo..t).rev() {
        match (&s.events[j], q) {
            (Ev::SetAttr { ent, attr, val, .. }, Ev::QueryAttr { ent: e, attr: a })
                if ent == e && attr == a =>
            {
                ans = Some(*val);
                break;
            }
            (Ev::DelAttr { ent, attr, .. }, Ev::QueryAttr { ent: e, attr: a })
                if ent == e && attr == a =>
            {
                ans = Some(ANS_NONE);
                break;
            }
            (Ev::AddRel { rel, a, b, .. }, Ev::QueryRel { rel: r, a: x, b: y })
                if rel == r && a == x && b == y =>
            {
                ans = Some(ANS_YES);
                break;
            }
            (Ev::DelRel { rel, a, b, .. }, Ev::QueryRel { rel: r, a: x, b: y })
                if rel == r && a == x && b == y =>
            {
                ans = Some(ANS_NO);
                break;
            }
            _ => {}
        }
    }
    match ans {
        Some(a) => a,
        None => match q {
            Ev::QueryAttr { .. } => ANS_NONE,
            _ => ANS_NO,
        },
    }
}
