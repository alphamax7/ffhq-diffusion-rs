//! R2-07 — the learned systems: a message-passing encoder over the causal graph, plus the
//! simple baselines.
//!
//! ## What the model sees
//!
//! Only the model and the query, encoded as
//!
//! * one feature vector per variable (role in the query, degree, depth, relation to the
//!   target, the truth table of its equation, the query kind),
//! * the directed edges of the graph (parent slots and children).
//!
//! No feature is an answer, an enumeration result, a split name or a generator label, and
//! no feature is computed by enumerating the noise. The encoder is a pure function of
//! `(Scm, Query)`.
//!
//! The encoder is a two-layer message-passing network: `h_i = tanh(W_s x_i +
//! sum_s W_p[s] x_{parent_s(i)} + W_c sum_{child} x_child + b)`, with a read-out
//! `[h_target ; mean_i h_i] -> softmax over the 17 answer classes j = 16 * P(Y = 1)`.
//! Because the aggregation is a sum and the read-out is anchored at the target node, the
//! model is **permutation equivariant**: relabelling the variables permutes the node
//! embeddings and leaves the output unchanged (tested).
//!
//! ## Baselines
//!
//! * `prior` — the most frequent answer class of the training split.
//! * `local_heuristic` — forward propagation of marginal probabilities under an
//!   independence assumption, with conditioning treated as an intervention and the
//!   counterfactual read off the observed state with no abduction (the two classic
//!   shortcuts).
//! * `marginal_only` — the exact observational marginal `P(Y = 1)`, ignoring the query
//!   semantics.
//! * `oracle` — the exact enumeration of `cf::evaluate`.

use crate::data::sampler::SplitMix64;

use super::cf::{Kind, Query, Scm, ANS_HALF, N_ANS};
use super::cf_gen::Instance;

/// Width of the per-node feature vector.
pub const D_IN: usize = 27;
/// Hidden width of the message-passing network.
pub const D_H: usize = 24;

// ---------------------------------------------------------------------------------
// encoding
// ---------------------------------------------------------------------------------

/// The encoded instance: node features, the graph, and the target node.
#[derive(Clone, Debug)]
pub struct Enc {
    /// Node features, one row per variable.
    pub x: Vec<Vec<f64>>,
    /// Parent lists (in truth-table slot order).
    pub parents: Vec<Vec<usize>>,
    /// Children lists.
    pub children: Vec<Vec<usize>>,
    /// The queried variable.
    pub target: usize,
    /// Number of variables.
    pub n: usize,
}

/// Encode `(scm, query)`. A pure function of the model and the query.
pub fn encode(scm: &Scm, q: &Query) -> Enc {
    let n = scm.n();
    let ch = scm.children();
    let depths = scm.depths();
    let anc = scm.ancestors(q.target);
    let desc = scm.descendants(q.target);
    let mut x = Vec::with_capacity(n);
    for i in 0..n {
        let mut f = vec![0.0f64; D_IN];
        let nd = &scm.nodes[i];
        f[0] = 1.0;
        f[1] = if i == q.target { 1.0 } else { 0.0 };
        if let Some((d, v)) = q.do_var {
            if d == i {
                f[2] = 1.0;
                f[3] = v as f64;
            }
        }
        for (ev, val) in &q.evidence {
            if *ev == i {
                f[4] = 1.0;
                f[5] = *val as f64;
            }
        }
        f[6] = nd.parents.len() as f64 / 2.0;
        f[7] = ch[i].len() as f64 / 3.0;
        f[8] = depths[i] as f64 / 4.0;
        f[9] = if nd.parents.contains(&q.target) { 1.0 } else { 0.0 };
        f[10] = if ch[q.target].contains(&i) { 1.0 } else { 0.0 };
        f[11] = if anc[i] { 1.0 } else { 0.0 };
        f[12] = if desc[i] { 1.0 } else { 0.0 };
        for (j, t) in nd.table.iter().enumerate() {
            f[13 + j] = *t as f64;
        }
        f[21] = nd.parents.len() as f64 / 2.0;
        f[22 + q.kind.id()] = 1.0;
        f[26] = n as f64 / 5.0;
        x.push(f);
    }
    Enc {
        x,
        parents: scm.nodes.iter().map(|nd| nd.parents.clone()).collect(),
        children: ch,
        target: q.target,
        n,
    }
}

// ---------------------------------------------------------------------------------
// the model
// ---------------------------------------------------------------------------------

/// The message-passing network. All parameters are dense row-major matrices.
#[derive(Clone, Debug)]
pub struct Gnn {
    /// `D_H x D_IN`, own features (layer 1).
    pub ws1: Vec<f64>,
    /// `D_H x D_IN`, parent slot 0 (layer 1).
    pub wp1a: Vec<f64>,
    /// `D_H x D_IN`, parent slot 1 (layer 1).
    pub wp1b: Vec<f64>,
    /// `D_H x D_IN`, children (layer 1).
    pub wc1: Vec<f64>,
    /// Layer-1 bias.
    pub b1: Vec<f64>,
    /// `D_H x D_H`, own features (layer 2).
    pub ws2: Vec<f64>,
    /// `D_H x D_H`, parent slot 0 (layer 2).
    pub wp2a: Vec<f64>,
    /// `D_H x D_H`, parent slot 1 (layer 2).
    pub wp2b: Vec<f64>,
    /// `D_H x D_H`, children (layer 2).
    pub wc2: Vec<f64>,
    /// Layer-2 bias.
    pub b2: Vec<f64>,
    /// `N_ANS x 2*D_H`, read-out.
    pub wr: Vec<f64>,
    /// Read-out bias.
    pub br: Vec<f64>,
    /// Auxiliary head over each node's final embedding: the per-variable probability
    /// `P(X_i = 1 | context)`, the explicit intermediate quantity.
    pub wu: Vec<f64>,
    /// Auxiliary head bias.
    pub bu: f64,
}

fn randmat(rng: &mut SplitMix64, rows: usize, cols: usize, scale: f64) -> Vec<f64> {
    (0..rows * cols)
        .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale)
        .collect()
}

impl Gnn {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Gnn {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_IN as f64).sqrt();
        let s2 = 1.0 / (D_H as f64).sqrt();
        Gnn {
            ws1: randmat(&mut rng, D_H, D_IN, s1),
            wp1a: randmat(&mut rng, D_H, D_IN, s1),
            wp1b: randmat(&mut rng, D_H, D_IN, s1),
            wc1: randmat(&mut rng, D_H, D_IN, s1),
            b1: vec![0.0; D_H],
            ws2: randmat(&mut rng, D_H, D_H, s2),
            wp2a: randmat(&mut rng, D_H, D_H, s2),
            wp2b: randmat(&mut rng, D_H, D_H, s2),
            wc2: randmat(&mut rng, D_H, D_H, s2),
            b2: vec![0.0; D_H],
            wr: randmat(&mut rng, N_ANS, 2 * D_H, s2),
            br: vec![0.0; N_ANS],
            wu: randmat(&mut rng, 1, D_H, s2),
            bu: 0.0,
        }
    }

    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.ws1.len()
            + self.wp1a.len()
            + self.wp1b.len()
            + self.wc1.len()
            + self.b1.len()
            + self.ws2.len()
            + self.wp2a.len()
            + self.wp2b.len()
            + self.wc2.len()
            + self.b2.len()
            + self.wr.len()
            + self.br.len()
            + self.wu.len()
            + 1
    }

    fn layer(
        &self,
        inp: &[Vec<f64>],
        parents: &[Vec<usize>],
        children: &[Vec<usize>],
        d: usize,
        ws: &[f64],
        wpa: &[f64],
        wpb: &[f64],
        wc: &[f64],
        b: &[f64],
    ) -> Vec<Vec<f64>> {
        let n = inp.len();
        let mut out = vec![vec![0.0; D_H]; n];
        for i in 0..n {
            for r in 0..D_H {
                let mut z = b[r];
                let row = r * d;
                for c in 0..d {
                    z += ws[row + c] * inp[i][c];
                }
                for (slot, &p) in parents[i].iter().enumerate() {
                    let w = if slot == 0 { wpa } else { wpb };
                    for c in 0..d {
                        z += w[row + c] * inp[p][c];
                    }
                }
                for &ch in &children[i] {
                    for c in 0..d {
                        z += wc[row + c] * inp[ch][c];
                    }
                }
                out[i][r] = z.tanh();
            }
        }
        out
    }

    /// Forward pass: returns `(probabilities, h1, h2)`.
    pub fn forward(&self, e: &Enc) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let h1 = self.layer(
            &e.x,
            &e.parents,
            &e.children,
            D_IN,
            &self.ws1,
            &self.wp1a,
            &self.wp1b,
            &self.wc1,
            &self.b1,
        );
        let h2 = self.layer(
            &h1,
            &e.parents,
            &e.children,
            D_H,
            &self.ws2,
            &self.wp2a,
            &self.wp2b,
            &self.wc2,
            &self.b2,
        );
        let mut r = vec![0.0; 2 * D_H];
        for j in 0..D_H {
            r[j] = h2[e.target][j];
            let mut s = 0.0;
            for i in 0..e.n {
                s += h2[i][j];
            }
            r[D_H + j] = s / e.n as f64;
        }
        let mut logits = vec![0.0; N_ANS];
        for k in 0..N_ANS {
            let mut z = self.br[k];
            for j in 0..2 * D_H {
                z += self.wr[k * 2 * D_H + j] * r[j];
            }
            logits[k] = z;
        }
        let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<f64> = logits.iter().map(|z| (z - mx).exp()).collect();
        let s: f64 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= s;
        }
        (p, h1, h2)
    }

    /// The auxiliary head: `P(X_i = 1 | context)` for every node, from `h2`.
    pub fn node_probs(&self, h2: &[Vec<f64>]) -> Vec<f64> {
        h2.iter()
            .map(|h| {
                let mut z = self.bu;
                for j in 0..D_H {
                    z += self.wu[j] * h[j];
                }
                1.0 / (1.0 + (-z).exp())
            })
            .collect()
    }

    /// One SGD step on one labelled instance; returns the cross-entropy loss.
    pub fn update(&mut self, e: &Enc, label: usize, lr: f64) -> f64 {
        self.update_aux(e, label, None, 0.0, lr)
    }

    /// One SGD step with the optional auxiliary per-variable target `aux[i] = P(X_i = 1 |
    /// context)` weighted by `w_aux`.
    pub fn update_aux(
        &mut self,
        e: &Enc,
        label: usize,
        aux: Option<&[f64]>,
        w_aux: f64,
        lr: f64,
    ) -> f64 {
        let (p, h1, h2) = self.forward(e);
        let mut loss = -(p[label].max(1e-12)).ln();
        let n = e.n;
        // ---- read-out
        let mut dlog = p.clone();
        dlog[label] -= 1.0;
        let mut r = vec![0.0; 2 * D_H];
        for j in 0..D_H {
            r[j] = h2[e.target][j];
            let mut s = 0.0;
            for i in 0..n {
                s += h2[i][j];
            }
            r[D_H + j] = s / n as f64;
        }
        let mut dr = vec![0.0; 2 * D_H];
        for k in 0..N_ANS {
            self.br[k] -= lr * dlog[k];
            for j in 0..2 * D_H {
                dr[j] += self.wr[k * 2 * D_H + j] * dlog[k];
                self.wr[k * 2 * D_H + j] -= lr * dlog[k] * r[j];
            }
        }
        let mut dh2 = vec![vec![0.0; D_H]; n];
        for j in 0..D_H {
            dh2[e.target][j] += dr[j];
            for i in 0..n {
                dh2[i][j] += dr[D_H + j] / n as f64;
            }
        }
        // ---- auxiliary head: predict P(X_i = 1 | context) for every node
        if let Some(y) = aux {
            if w_aux > 0.0 {
                let q = self.node_probs(&h2);
                let mut dwu = vec![0.0; D_H];
                let mut dbu = 0.0;
                for i in 0..n {
                    let yi = y[i];
                    let qi = q[i].max(1e-9).min(1.0 - 1e-9);
                    loss += -w_aux / n as f64 * (yi * qi.ln() + (1.0 - yi) * (1.0 - qi).ln());
                    let dz = w_aux * (qi - yi) / n as f64;
                    for j in 0..D_H {
                        dwu[j] += dz * h2[i][j];
                        dh2[i][j] += dz * self.wu[j];
                    }
                    dbu += dz;
                }
                for j in 0..D_H {
                    self.wu[j] -= lr * dwu[j];
                }
                self.bu -= lr * dbu;
            }
        }
        // ---- layer 2 (h1 -> h2)
        let mut dh1 = vec![vec![0.0; D_H]; n];
        for i in 0..n {
            let mut dz = vec![0.0; D_H];
            for r2 in 0..D_H {
                dz[r2] = dh2[i][r2] * (1.0 - h2[i][r2] * h2[i][r2]);
            }
            // gradients into h1 first (with the pre-update weights)
            for r2 in 0..D_H {
                for c in 0..D_H {
                    dh1[i][c] += self.ws2[r2 * D_H + c] * dz[r2];
                }
            }
            for (slot, &pp) in e.parents[i].iter().enumerate() {
                let w = if slot == 0 { &self.wp2a } else { &self.wp2b };
                for r2 in 0..D_H {
                    for c in 0..D_H {
                        dh1[pp][c] += w[r2 * D_H + c] * dz[r2];
                    }
                }
            }
            for &ch in &e.children[i] {
                for r2 in 0..D_H {
                    for c in 0..D_H {
                        dh1[ch][c] += self.wc2[r2 * D_H + c] * dz[r2];
                    }
                }
            }
            // parameter gradients
            for r2 in 0..D_H {
                self.b2[r2] -= lr * dz[r2];
                for c in 0..D_H {
                    self.ws2[r2 * D_H + c] -= lr * dz[r2] * h1[i][c];
                }
            }
            for (slot, &pp) in e.parents[i].iter().enumerate() {
                let target = if slot == 0 {
                    &mut self.wp2a
                } else {
                    &mut self.wp2b
                };
                for r2 in 0..D_H {
                    for c in 0..D_H {
                        target[r2 * D_H + c] -= lr * dz[r2] * h1[pp][c];
                    }
                }
            }
            for &ch in &e.children[i] {
                for r2 in 0..D_H {
                    for c in 0..D_H {
                        self.wc2[r2 * D_H + c] -= lr * dz[r2] * h1[ch][c];
                    }
                }
            }
        }
        // ---- layer 1 (x -> h1)
        for i in 0..n {
            let mut dz = vec![0.0; D_H];
            for r2 in 0..D_H {
                dz[r2] = dh1[i][r2] * (1.0 - h1[i][r2] * h1[i][r2]);
            }
            for r2 in 0..D_H {
                let row = r2 * D_IN;
                self.b1[r2] -= lr * dz[r2];
                for c in 0..D_IN {
                    self.ws1[row + c] -= lr * dz[r2] * e.x[i][c];
                }
            }
            for (slot, &pp) in e.parents[i].iter().enumerate() {
                let target = if slot == 0 {
                    &mut self.wp1a
                } else {
                    &mut self.wp1b
                };
                for r2 in 0..D_H {
                    let row = r2 * D_IN;
                    for c in 0..D_IN {
                        target[row + c] -= lr * dz[r2] * e.x[pp][c];
                    }
                }
            }
            for &ch in &e.children[i] {
                for r2 in 0..D_H {
                    let row = r2 * D_IN;
                    for c in 0..D_IN {
                        self.wc1[row + c] -= lr * dz[r2] * e.x[ch][c];
                    }
                }
            }
        }
        loss
    }

    /// The predicted class and the full probability vector for an instance.
    pub fn predict(&self, e: &Enc) -> (usize, Vec<f64>) {
        let (p, _, _) = self.forward(e);
        let mut best = 0;
        for k in 1..N_ANS {
            if p[k] > p[best] {
                best = k;
            }
        }
        (best, p)
    }
}

/// The expected answer class of a probability vector: `sum_j (j/16) * p_j`, times 16.
pub fn expected_class(p: &[f64]) -> f64 {
    let mut s = 0.0;
    for (j, pj) in p.iter().enumerate() {
        s += (j as f64 / 16.0) * pj;
    }
    s
}

// ---------------------------------------------------------------------------------
// training
// ---------------------------------------------------------------------------------

/// Train on `insts` (the training split only). Returns the model and the loss history.
pub fn train(insts: &[Instance], epochs: usize, lr: f64, seed: u64) -> (Gnn, Vec<f64>) {
    train_aux(insts, epochs, lr, seed, 0.0)
}

/// Train with the auxiliary per-variable target weighted by `w_aux` (0 = direct
/// prediction only).
pub fn train_aux(
    insts: &[Instance],
    epochs: usize,
    lr: f64,
    seed: u64,
    w_aux: f64,
) -> (Gnn, Vec<f64>) {
    let encs: Vec<(Enc, usize, Vec<f64>)> = insts
        .iter()
        .map(|i| (encode(&i.scm, &i.query), i.class, i.node_p.clone()))
        .collect();
    let mut m = Gnn::init(seed);
    let mut rng = SplitMix64::new(seed ^ 0x9e37_79b9);
    let mut order: Vec<usize> = (0..encs.len()).collect();
    let mut history = Vec::new();
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &idx in &order {
            let (e, l, aux) = &encs[idx];
            total += m.update_aux(e, *l, Some(aux), w_aux, lr);
        }
        history.push(total / encs.len() as f64);
    }
    (m, history)
}

// ---------------------------------------------------------------------------------
// baselines
// ---------------------------------------------------------------------------------

/// Forward propagation of marginal probabilities under the independence assumption.
///
/// `fixed[i] = Some(v)` cuts the edges into node `i` and sets it to `v` (an intervention).
fn propagate(scm: &Scm, fixed: &[Option<u8>]) -> Vec<f64> {
    let n = scm.n();
    let mut p = vec![0.0f64; n];
    for &v in &scm.topo {
        if let Some(val) = fixed[v] {
            p[v] = val as f64;
            continue;
        }
        let nd = &scm.nodes[v];
        let k = nd.parents.len();
        let mut acc = 0.0;
        for bits in 0..(1usize << k) {
            let mut w = 1.0;
            for (s, &par) in nd.parents.iter().enumerate() {
                let on = (bits >> s) & 1 == 1;
                w *= if on { p[par] } else { 1.0 - p[par] };
            }
            acc += w * (nd.one_count(bits) as f64 / 2.0);
        }
        p[v] = acc;
    }
    p
}

/// The **local graph heuristic**: forward propagation with independence, conditioning
/// treated as an intervention, and a counterfactual read off the observed state with no
/// abduction.
pub fn local_heuristic(scm: &Scm, q: &Query) -> (usize, f64) {
    let n = scm.n();
    let mut fixed: Vec<Option<u8>> = vec![None; n];
    match q.kind {
        Kind::ObsMarginal => {}
        Kind::ObsConditional => {
            // the shortcut: treat the observed values as if they were intervened on
            for (v, val) in &q.evidence {
                fixed[*v] = Some(*val);
            }
        }
        Kind::Interventional => {
            if let Some((d, val)) = q.do_var {
                fixed[d] = Some(val);
            }
        }
        Kind::Counterfactual => {
            // the shortcut: read the observed unit off directly, no abduction
            for (v, val) in &q.evidence {
                fixed[*v] = Some(*val);
            }
            if let Some((d, val)) = q.do_var {
                fixed[d] = Some(val);
            }
        }
    }
    let p = propagate(scm, &fixed);
    let pv = p[q.target];
    let class = (pv * 16.0).round() as usize;
    (class.min(N_ANS - 1), pv)
}

/// The **marginal-only** baseline: the exact observational marginal of the target,
/// ignoring the query semantics.
pub fn marginal_baseline(scm: &Scm, q: &Query) -> (usize, f64) {
    let (c, d) = scm.marginal(q.target);
    let pv = c as f64 / d as f64;
    let class = (pv * 16.0).round() as usize;
    (class.min(N_ANS - 1), pv)
}

// ---------------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------------

/// The score of one predictor on a list of instances.
#[derive(Clone, Debug, Default)]
pub struct Score {
    /// Instances scored.
    pub n: usize,
    /// Exact answer-class matches.
    pub exact: usize,
    /// Instances whose true class is not 8 (a non-tie), the denominator of `value`.
    pub value_n: usize,
    /// Non-tie instances whose predicted class is on the right side of 8.
    pub value_ok: usize,
    /// Sum of squared probability errors.
    pub brier_sum: f64,
    /// Number of instances with a calibrated probability.
    pub prob_n: usize,
}

impl Score {
    /// Exact-class accuracy.
    pub fn exact_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.exact as f64 / self.n as f64
        }
    }
    /// Majority-value accuracy on the non-tie instances.
    pub fn value_rate(&self) -> f64 {
        if self.value_n == 0 {
            0.0
        } else {
            self.value_ok as f64 / self.value_n as f64
        }
    }
    /// Mean squared probability error.
    pub fn brier(&self) -> f64 {
        if self.prob_n == 0 {
            0.0
        } else {
            self.brier_sum / self.prob_n as f64
        }
    }
    /// Add another score in place.
    pub fn add(&mut self, o: &Score) {
        self.n += o.n;
        self.exact += o.exact;
        self.value_n += o.value_n;
        self.value_ok += o.value_ok;
        self.brier_sum += o.brier_sum;
        self.prob_n += o.prob_n;
    }
}

/// Score a predictor that returns `(class, probability)` for one instance.
pub fn score_one(s: &mut Score, inst: &Instance, class: usize, p_hat: f64) {
    s.n += 1;
    if class == inst.class {
        s.exact += 1;
    }
    if inst.class != ANS_HALF {
        s.value_n += 1;
        let truth_hi = inst.class > ANS_HALF;
        let pred_hi = class > ANS_HALF;
        if truth_hi == pred_hi {
            s.value_ok += 1;
        }
    }
    let p_true = inst.answer.p();
    s.brier_sum += (p_hat - p_true) * (p_hat - p_true);
    s.prob_n += 1;
}

/// Score a predictor over a list of instances.
pub fn evaluate<F: FnMut(&Instance) -> (usize, f64)>(insts: &[Instance], mut f: F) -> Score {
    let mut s = Score::default();
    for i in insts {
        let (c, p) = f(i);
        score_one(&mut s, i, c, p);
    }
    s
}

/// Expected calibration error over `bins` equal-width bins of the predicted probability,
/// comparing the predicted probability `p_hat` with the true probability `p`.
pub fn ece(pairs: &[(f64, f64)], bins: usize) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for b in 0..bins {
        let lo = b as f64 / bins as f64;
        let hi = (b + 1) as f64 / bins as f64;
        let sel: Vec<&(f64, f64)> = pairs
            .iter()
            .filter(|(p, _)| *p >= lo && (*p < hi || (b + 1 == bins && *p <= 1.0)))
            .collect();
        if sel.is_empty() {
            continue;
        }
        let mp: f64 = sel.iter().map(|x| x.0).sum::<f64>() / sel.len() as f64;
        let mt: f64 = sel.iter().map(|x| x.1).sum::<f64>() / sel.len() as f64;
        sum += sel.len() as f64 / pairs.len() as f64 * (mp - mt).abs();
    }
    sum
}

/// Wilson score interval for a proportion.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let z = 1.96;
    let p = k as f64 / n as f64;
    let d = 1.0 + z * z / n as f64;
    let c = p + z * z / (2.0 * n as f64);
    let r = z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * n as f64)).sqrt();
    (((c - r) / d).max(0.0), ((c + r) / d).min(1.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::r2::cf::{Answer, Kind, Node, Query, Scm};

    fn two_node_scm() -> Scm {
        // 0 -> 1, X1 = X0 AND U1, X0 = U0
        Scm {
            nodes: vec![
                Node {
                    parents: vec![],
                    table: vec![0, 1],
                },
                Node {
                    parents: vec![0],
                    table: vec![0, 0, 0, 1],
                },
            ],
            topo: vec![0, 1],
            names: vec!["a".into(), "b".into()],
        }
    }

    #[test]
    fn encoding_is_permutation_equivariant() {
        let scm = two_node_scm();
        let q = Query {
            kind: Kind::Interventional,
            target: 1,
            evidence: vec![],
            do_var: Some((0, 1)),
        };
        let m = Gnn::init(7);
        let e1 = encode(&scm, &q);
        let (p1, _, _) = m.forward(&e1);
        // permute the node labels: 0 <-> 1
        let scm2 = Scm {
            nodes: vec![
                Node {
                    parents: vec![1],
                    table: vec![0, 0, 0, 1],
                },
                Node {
                    parents: vec![],
                    table: vec![0, 1],
                },
            ],
            topo: vec![1, 0],
            names: vec!["b".into(), "a".into()],
        };
        let q2 = Query {
            kind: Kind::Interventional,
            target: 0,
            evidence: vec![],
            do_var: Some((1, 1)),
        };
        let e2 = encode(&scm2, &q2);
        let (p2, _, _) = m.forward(&e2);
        for k in 0..N_ANS {
            assert!((p1[k] - p2[k]).abs() < 1e-9, "class {} differs", k);
        }
        let _ = Answer { numer: 0, denom: 1 };
    }
}
