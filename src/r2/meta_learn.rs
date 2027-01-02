//! R2-13 — the learned metareasoning policy, its features, its baselines and the
//! episode rollout.
//!
//! The policy sees, at every step, the current state (the known facts, whether the
//! question has been decided, the remaining budget), the instance (facts, rules with
//! their costs, the target) and the list of legal affordable actions. It returns one of
//! them. It never receives the value table, the optimal cost, the oracle distance, the
//! truth of the question or the hidden difficulty of the task.
//!
//! ## Features (24 per candidate action)
//!
//! * state block: remaining budget, remaining fraction, known fraction, decided flag,
//!   step fraction, instance size, number of rules, budget, target known, closed;
//! * candidate block: action-type one-hot (6), cost, affordable, whether the action's
//!   conclusion can reach the target in the rule graph (a static structural property),
//!   the fan-out of the conclusion, how many rules the action would enable, the premise
//!   count, whether the conclusion is the target, whether the action is an answer.
//!
//! ## Baselines
//!
//! `random` (uniform over the legal affordable actions), `fixed_pref` (a fixed operation
//! preference), `greedy` (greedy immediate progress), `fixed_check_first` (always pay for
//! the decisive check when it is affordable — a non-adaptive fixed-budget strategy), and
//! `exact` (the exact dynamic programme).

use crate::data::sampler::SplitMix64;

use super::meta::{act_type, Act, Instance, MState, CHECK_COST, MAX_STEPS};
use super::meta_check::{self, End, Verdict};

/// Width of the candidate feature vector.
pub const D_FEAT: usize = 26;
/// Hidden width of the policy network.
pub const H: usize = 32;

// ---------------------------------------------------------------------------------
// static instance features (computed from the rules alone)
// ---------------------------------------------------------------------------------

/// The facts that can reach the target in the rule graph (a static structural property).
pub fn reaches_target(inst: &Instance) -> u32 {
    let mut set = 1u32 << inst.target;
    loop {
        let mut grew = false;
        for r in inst.rules.iter() {
            if (set >> r.concl) & 1 == 1 {
                for p in r.prem.iter() {
                    if (set >> *p) & 1 == 0 {
                        set |= 1u32 << *p;
                        grew = true;
                    }
                }
            }
        }
        if !grew {
            return set;
        }
    }
}

fn fanout(inst: &Instance, f: u8) -> usize {
    inst.rules
        .iter()
        .filter(|r| r.prem.contains(&f))
        .count()
}

/// How many rules become applicable if fact `f` becomes known.
fn enables(inst: &Instance, known: u32, f: u8) -> usize {
    let nk = known | (1u32 << f);
    inst.rules
        .iter()
        .filter(|r| {
            let pm: u32 = r.prem.iter().map(|&p| 1u32 << p).sum();
            pm & nk == pm && (nk >> r.concl) & 1 == 0
        })
        .count()
}

/// The feature vector of one candidate action.
pub fn cand_features(
    inst: &Instance,
    s: &MState,
    a: &Act,
    step: usize,
    reach: u32,
) -> Vec<f64> {
    let mut f = vec![0.0f64; D_FEAT];
    let rem = inst.remaining(s) as f64;
    let n = inst.n.max(1) as f64;
    let known_count = s.known.count_ones() as f64;
    f[0] = (rem / 16.0).min(2.0);
    f[1] = rem / inst.budget.max(1) as f64;
    f[2] = known_count / n;
    f[3] = s.decided as u8 as f64;
    f[4] = step as f64 / MAX_STEPS as f64;
    f[5] = inst.n as f64 / 12.0;
    f[6] = inst.rules.len() as f64 / 16.0;
    f[7] = inst.budget as f64 / 16.0;
    f[8] = ((s.known >> inst.target) & 1) as f64;
    f[9] = inst.closed(s.known) as u8 as f64;
    f[10 + act_type(a)] = 1.0;
    f[16] = inst.cost(a) as f64 / 8.0;
    f[17] = inst.affordable(s, a) as u8 as f64;
    let (concl, prem_count) = match *a {
        Act::Apply(r) => (Some(inst.rules[r].concl), inst.rules[r].prem.len()),
        Act::Check(x) => (Some(x), 0),
        _ => (None, 0),
    };
    if let Some(c) = concl {
        f[18] = ((reach >> c) & 1) as f64;
        f[19] = fanout(inst, c) as f64 / 4.0;
        f[20] = enables(inst, s.known, c) as f64 / 4.0;
        f[21] = prem_count as f64 / 3.0;
        f[22] = (c == inst.target) as u8 as f64;
    }
    f[23] = matches!(a, Act::AnswerYes | Act::AnswerNo | Act::Abstain) as u8 as f64;
    // static structural context: how many facts on a path to the target are still
    // unknown, and how many rules are applicable right now (both are plain graph
    // properties of the instance, not the optimal cost)
    let unknown_path = (reach & !s.known).count_ones() as f64;
    f[24] = unknown_path / 8.0;
    f[25] = inst
        .rules
        .iter()
        .filter(|r| {
            let pm: u32 = r.prem.iter().map(|&p| 1u32 << p).sum();
            pm & s.known == pm && (s.known >> r.concl) & 1 == 0
        })
        .count() as f64
        / 8.0;
    f
}

// ---------------------------------------------------------------------------------
// the policy network
// ---------------------------------------------------------------------------------

/// One imitation sample: the candidate set of a state and the acceptable indices.
#[derive(Clone, Debug)]
pub struct Sample {
    /// One feature vector per candidate.
    pub feats: Vec<Vec<f64>>,
    /// Acceptable candidate indices.
    pub target: Vec<usize>,
}

/// A one-hidden-layer tanh MLP with a single shared read-out over the candidate set.
#[derive(Clone, Debug)]
pub struct Net {
    /// `H x D_FEAT` first-layer weights.
    pub w1: Vec<f64>,
    /// Hidden bias.
    pub b1: Vec<f64>,
    /// `H` read-out weights.
    pub w2: Vec<f64>,
    /// Read-out bias.
    pub b2: f64,
    vw1: Vec<f64>,
    vb1: Vec<f64>,
    vw2: Vec<f64>,
    vb2: f64,
}

impl Net {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> Net {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_FEAT as f64).sqrt();
        let s2 = 1.0 / (H as f64).sqrt();
        let mut u = |n: usize, s: f64, rng: &mut SplitMix64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        Net {
            vw1: vec![0.0; H * D_FEAT],
            vb1: vec![0.0; H],
            vw2: vec![0.0; H],
            vb2: 0.0,
            w1: u(H * D_FEAT, s1, &mut rng),
            b1: vec![0.0; H],
            w2: u(H, s2, &mut rng),
            b2: 0.0,
        }
    }

    /// Number of trainable parameters.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }

    /// Hidden activations and the score of one candidate.
    pub fn forward(&self, f: &[f64]) -> (Vec<f64>, f64) {
        let mut h = vec![0.0f64; H];
        for r in 0..H {
            let mut z = self.b1[r];
            let row = r * D_FEAT;
            for c in 0..D_FEAT {
                z += self.w1[row + c] * f[c];
            }
            h[r] = z.tanh();
        }
        let mut out = self.b2;
        for r in 0..H {
            out += self.w2[r] * h[r];
        }
        (h, out)
    }

    /// The scores of a candidate set.
    pub fn scores(&self, feats: &[Vec<f64>]) -> Vec<f64> {
        feats.iter().map(|f| self.forward(f).1).collect()
    }

    /// The policy: argmax over the candidate set (ties keep the first).
    pub fn argmax(&self, feats: &[Vec<f64>]) -> usize {
        let z = self.scores(feats);
        let mut best = 0usize;
        for i in 1..z.len() {
            if z[i] > z[best] {
                best = i;
            }
        }
        best
    }

    /// The set-valued cross-entropy loss of one sample.
    pub fn loss(&self, s: &Sample) -> f64 {
        let z = self.scores(&s.feats);
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let mass: f64 = s.target.iter().map(|&j| ex[j] / zsum).sum();
        -((mass / s.target.len().max(1) as f64).max(1e-12)).ln()
    }

    /// One momentum-SGD step on one sample; returns the loss.
    pub fn update(&mut self, s: &Sample, lr: f64, momentum: f64) -> f64 {
        let k = s.feats.len();
        if k == 0 || s.target.is_empty() {
            return 0.0;
        }
        let mut hs: Vec<Vec<f64>> = Vec::with_capacity(k);
        let mut z = Vec::with_capacity(k);
        for f in &s.feats {
            let (h, o) = self.forward(f);
            hs.push(h);
            z.push(o);
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let p: Vec<f64> = ex.iter().map(|v| v / zsum).collect();
        let in_set: Vec<bool> = (0..k).map(|j| s.target.contains(&j)).collect();
        let ssum: f64 = (0..k).filter(|&j| in_set[j]).map(|j| ex[j]).sum();
        if ssum <= 0.0 {
            return 0.0;
        }
        let mass: f64 = (0..k).filter(|&j| in_set[j]).map(|j| p[j]).sum();
        let loss = -((mass / s.target.len() as f64).max(1e-12)).ln();
        let mut dz = vec![0.0f64; k];
        for j in 0..k {
            dz[j] = p[j] - if in_set[j] { ex[j] / ssum } else { 0.0 };
        }
        let mut gw1 = vec![0.0f64; H * D_FEAT];
        let mut gb1 = vec![0.0f64; H];
        let mut gw2 = vec![0.0f64; H];
        let mut gb2 = 0.0f64;
        for j in 0..k {
            if dz[j] == 0.0 {
                continue;
            }
            gb2 += dz[j];
            for r in 0..H {
                gw2[r] += dz[j] * hs[j][r];
                let dh = dz[j] * self.w2[r] * (1.0 - hs[j][r] * hs[j][r]);
                gb1[r] += dh;
                let row = r * D_FEAT;
                for c in 0..D_FEAT {
                    gw1[row + c] += dh * s.feats[j][c];
                }
            }
        }
        for i in 0..self.w1.len() {
            self.vw1[i] = momentum * self.vw1[i] + gw1[i];
            self.w1[i] -= lr * self.vw1[i];
        }
        for r in 0..H {
            self.vb1[r] = momentum * self.vb1[r] + gb1[r];
            self.b1[r] -= lr * self.vb1[r];
            self.vw2[r] = momentum * self.vw2[r] + gw2[r];
            self.w2[r] -= lr * self.vw2[r];
        }
        self.vb2 = momentum * self.vb2 + gb2;
        self.b2 -= lr * self.vb2;
        loss
    }
}

/// Train a network on samples; returns the mean loss per epoch.
pub fn train(net: &mut Net, samples: &[Sample], epochs: usize, lr: f64, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0x51_7cc1_b727_220a);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut hist = Vec::with_capacity(epochs);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &i in &order {
            total += net.update(&samples[i], lr, 0.9);
        }
        hist.push(total / samples.len().max(1) as f64);
    }
    hist
}

// ---------------------------------------------------------------------------------
// episodes
// ---------------------------------------------------------------------------------

/// One finished episode.
#[derive(Clone, Debug)]
pub struct Episode {
    /// The actions submitted, in order.
    pub actions: Vec<Act>,
    /// Cost spent.
    pub spent: u16,
    /// How the episode ended.
    pub end: End,
    /// The checker's verdict.
    pub verdict: Verdict,
    /// The optimal cost of the instance.
    pub optimal: u16,
    /// Whether a decisive check (`Check` or `Decide`) was used.
    pub used_verifier: bool,
    /// Whether the target is derivable.
    pub truth: bool,
    /// The instance budget.
    pub budget: u16,
}

/// Run one episode with a policy that picks a candidate index.
pub fn rollout<F: FnMut(&Instance, &MState, &[Act], usize) -> usize>(
    inst: &Instance,
    mut policy: F,
) -> Episode {
    let mut s = inst.initial();
    let mut actions: Vec<Act> = Vec::new();
    let mut end = End::Stuck;
    for step in 0..MAX_STEPS {
        let cands = inst.candidates(&s);
        if cands.is_empty() {
            break;
        }
        let pick = policy(inst, &s, &cands, step).min(cands.len() - 1);
        let a = cands[pick];
        actions.push(a);
        match a {
            Act::AnswerYes => {
                end = End::AnswerYes;
                break;
            }
            Act::AnswerNo => {
                end = End::AnswerNo;
                break;
            }
            Act::Abstain => {
                end = End::Abstain;
                break;
            }
            _ => {}
        }
        match inst.apply(&s, &a) {
            Ok(ns) => s = ns,
            Err(_) => break,
        }
    }
    let verdict = meta_check::check(inst, &actions);
    let used_verifier = actions
        .iter()
        .any(|a| matches!(a, Act::Check(_) | Act::Decide));
    Episode {
        spent: verdict.spent,
        optimal: meta_check::optimal_cost(inst),
        truth: meta_check::truth(inst),
        budget: inst.budget,
        verdict,
        actions,
        end,
        used_verifier,
    }
}

// ---------------------------------------------------------------------------------
// the policies
// ---------------------------------------------------------------------------------

/// The exact reference policy: the first acceptable action of the value table.
pub fn exact_policy(inst: &Instance, s: &MState, cands: &[Act], v: &[u16]) -> usize {
    // a decided question is answered at once (the decisive check already paid for it)
    if s.decided {
        if let Some(i) = cands
            .iter()
            .position(|a| matches!(a, Act::AnswerYes | Act::AnswerNo))
        {
            return i;
        }
    }
    // when the remaining budget cannot pay for any justified answer, abstain at once
    if v[s.known as usize] > inst.remaining(s) {
        if let Some(i) = cands.iter().position(|a| matches!(a, Act::Abstain)) {
            return i;
        }
    }
    let acc = inst.acceptable(s, v);
    for (i, a) in cands.iter().enumerate() {
        if acc.contains(a) {
            return i;
        }
    }
    0
}

/// Uniform over the legal affordable actions (deterministic given the state).
pub fn random_policy(inst: &Instance, s: &MState, cands: &[Act], step: usize) -> usize {
    if cands.is_empty() {
        return 0;
    }
    let mut rng = SplitMix64::new(
        0x9E37_79B9_7F4A_7C15u64
            ^ (step as u64).wrapping_mul(0x1000_0000_1b3)
            ^ (s.known as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ (inst.budget as u64),
    );
    rng.below(cands.len())
}

/// A fixed operation preference: answer if legal, else the cheapest applicable rule,
/// else the lowest-index check, else the decisive check, else abstain.
pub fn fixed_pref_policy(inst: &Instance, s: &MState, cands: &[Act], _step: usize) -> usize {
    let pos = |a: &Act| cands.iter().position(|x| x == a);
    if let Some(i) = pos(&Act::AnswerYes) {
        return i;
    }
    if let Some(i) = pos(&Act::AnswerNo) {
        return i;
    }
    let mut best: Option<(u16, usize)> = None;
    for (i, a) in cands.iter().enumerate() {
        if let Act::Apply(r) = a {
            let c = inst.rules[*r].cost;
            if best.map(|(bc, bi)| c < bc || (c == bc && i < bi)).unwrap_or(true) {
                best = Some((c, i));
            }
        }
    }
    if let Some((_, i)) = best {
        return i;
    }
    for (i, a) in cands.iter().enumerate() {
        if matches!(a, Act::Check(_)) {
            return i;
        }
    }
    if let Some(i) = pos(&Act::Decide) {
        return i;
    }
    pos(&Act::Abstain).unwrap_or(0)
}

/// A greedy immediate-progress heuristic.
pub fn greedy_policy(inst: &Instance, s: &MState, cands: &[Act], _step: usize) -> usize {
    let reach = reaches_target(inst);
    let mut best_i = 0usize;
    let mut best = f64::NEG_INFINITY;
    for (i, a) in cands.iter().enumerate() {
        let sc = match *a {
            Act::AnswerYes | Act::AnswerNo => 1000.0,
            Act::Abstain => -1000.0,
            Act::Decide => 1.0,
            Act::Apply(r) => {
                let c = inst.rules[r].concl;
                let mut v = 0.0;
                if (reach >> c) & 1 == 1 {
                    v += 3.0;
                }
                v += 0.5 * enables(inst, s.known, c) as f64;
                v += 0.25 * fanout(inst, c) as f64;
                v - inst.rules[r].cost as f64
            }
            Act::Check(f) => {
                let mut v = 0.0;
                if (reach >> f) & 1 == 1 {
                    v += 3.0;
                }
                v += 0.5 * enables(inst, s.known, f) as f64;
                v += 0.25 * fanout(inst, f) as f64;
                v - CHECK_COST as f64
            }
        };
        if sc > best {
            best = sc;
            best_i = i;
        }
    }
    best_i
}

/// A non-adaptive fixed-budget strategy: pay for the decisive check whenever it is
/// affordable, otherwise answer if that is legal, otherwise abstain.
pub fn fixed_check_first_policy(
    inst: &Instance,
    s: &MState,
    cands: &[Act],
    _step: usize,
) -> usize {
    let pos = |a: &Act| cands.iter().position(|x| x == a);
    if let Some(i) = pos(&Act::Decide) {
        return i;
    }
    if let Some(i) = pos(&Act::AnswerYes) {
        return i;
    }
    if let Some(i) = pos(&Act::AnswerNo) {
        return i;
    }
    pos(&Act::Abstain).unwrap_or(0)
}

/// Evaluate the exact reference policy on a suite (it needs its own value table per
/// instance).
pub fn run_exact(insts: &[Instance]) -> Vec<Episode> {
    insts
        .iter()
        .map(|i| {
            let v = i.value();
            rollout(i, |inst, s, c, _| exact_policy(inst, s, c, &v))
        })
        .collect()
}

/// The learned policy.
pub fn net_policy(net: &Net) -> impl FnMut(&Instance, &MState, &[Act], usize) -> usize + '_ {
    move |inst, s, cands, step| {
        if cands.is_empty() {
            return 0;
        }
        let reach = reaches_target(inst);
        let feats: Vec<Vec<f64>> = cands
            .iter()
            .map(|a| cand_features(inst, s, a, step, reach))
            .collect();
        net.argmax(&feats)
    }
}

// ---------------------------------------------------------------------------------
// imitation samples
// ---------------------------------------------------------------------------------

fn sample_at(inst: &Instance, s: &MState, step: usize, v: &[u16], reach: u32) -> Option<Sample> {
    let cands = inst.candidates(s);
    if cands.is_empty() {
        return None;
    }
    let acc = inst.acceptable(s, v);
    let mut target: Vec<usize> = cands
        .iter()
        .enumerate()
        .filter(|(_, a)| acc.contains(a))
        .map(|(j, _)| j)
        .collect();
    if target.is_empty() {
        // the remaining budget cannot pay for any justified answer: at the start of an
        // episode the only successful action is an abstention
        if step == 0 {
            match cands.iter().position(|a| matches!(a, Act::Abstain)) {
                Some(i) => target = vec![i],
                None => return None,
            }
        } else {
            return None;
        }
    }
    Some(Sample {
        feats: cands
            .iter()
            .map(|a| cand_features(inst, s, a, step, reach))
            .collect(),
        target,
    })
}

/// Imitation samples from one instance: the optimal trajectory plus `prefixes` random
/// prefixes followed by the optimal policy.
pub fn samples_from(inst: &Instance, rng: &mut SplitMix64, prefixes: usize, out: &mut Vec<Sample>) {
    let v = inst.value();
    let reach = reaches_target(inst);
    // the optimal trajectory
    let mut s = inst.initial();
    for step in 0..MAX_STEPS {
        if let Some(sm) = sample_at(inst, &s, step, &v, reach) {
            out.push(sm);
        }
        let cands = inst.candidates(&s);
        if cands.is_empty() {
            break;
        }
        let a = cands[exact_policy(inst, &s, &cands, &v)];
        if matches!(a, Act::AnswerYes | Act::AnswerNo | Act::Abstain) {
            break;
        }
        match inst.apply(&s, &a) {
            Ok(ns) => s = ns,
            Err(_) => break,
        }
    }
    // random prefixes, then the optimal policy
    for _ in 0..prefixes {
        let mut s = inst.initial();
        let skip = 1 + rng.below(3);
        for step in 0..MAX_STEPS {
            let cands = inst.candidates(&s);
            if cands.is_empty() {
                break;
            }
            if step >= skip {
                if let Some(sm) = sample_at(inst, &s, step, &v, reach) {
                    out.push(sm);
                }
            }
            let a = if step < skip {
                // a random *non-terminal* action, so the prefix stays informative
                let nonterm: Vec<&Act> = cands
                    .iter()
                    .filter(|a| !matches!(a, Act::AnswerYes | Act::AnswerNo | Act::Abstain))
                    .collect();
                if nonterm.is_empty() {
                    break;
                }
                *nonterm[rng.below(nonterm.len())]
            } else {
                cands[exact_policy(inst, &s, &cands, &v)]
            };
            if matches!(a, Act::AnswerYes | Act::AnswerNo | Act::Abstain) {
                break;
            }
            match inst.apply(&s, &a) {
                Ok(ns) => s = ns,
                Err(_) => break,
            }
        }
    }
}

/// Imitation samples over a suite of instances.
pub fn samples_of(suite: &[Instance], prefixes: usize, seed: u64) -> Vec<Sample> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::new();
    for inst in suite.iter() {
        samples_from(inst, &mut rng, prefixes, &mut out);
    }
    out
}

// ---------------------------------------------------------------------------------
// metrics
// ---------------------------------------------------------------------------------

/// Aggregate metrics over a set of episodes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Agg {
    /// Episodes.
    pub n: usize,
    /// Successful episodes.
    pub success: usize,
    /// Episodes that ended with a justified answer (not an abstention).
    pub answered_ok: usize,
    /// Episodes that abstained.
    pub abstained: usize,
    /// Abstentions that were justified.
    pub abstain_justified: usize,
    /// Episodes whose budget was insufficient (an abstention was the only justified
    /// outcome).
    pub need_abstain: usize,
    /// Of those, the ones that abstained.
    pub abstained_when_needed: usize,
    /// Episodes that used a decisive check.
    pub verifier_use: usize,
    /// Episodes that exceeded the budget.
    pub over_budget: usize,
    /// Sum of the cost spent.
    pub spent: usize,
    /// Sum of the excess over the optimal cost.
    pub wasted: usize,
    /// Sum of the budgets.
    pub budget: usize,
    /// Sum of the optimal costs.
    pub optimal: usize,
}

impl Agg {
    /// Success rate.
    pub fn success_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.success as f64 / self.n as f64
        }
    }
    /// Mean fraction of the budget spent.
    pub fn compute_used(&self) -> f64 {
        if self.budget == 0 {
            0.0
        } else {
            self.spent as f64 / self.budget as f64
        }
    }
    /// Mean waste (cost spent beyond the optimal cost), in cost units.
    pub fn wasted_mean(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.wasted as f64 / self.n as f64
        }
    }
    /// Fraction of episodes that used a decisive check.
    pub fn verifier_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.verifier_use as f64 / self.n as f64
        }
    }
    /// Over-budget rate (must be zero: the environment refuses to overspend).
    pub fn over_budget_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.over_budget as f64 / self.n as f64
        }
    }
    /// Correct abstention rate: of the episodes where the budget was insufficient, the
    /// fraction that abstained.
    pub fn correct_abstention_rate(&self) -> f64 {
        if self.need_abstain == 0 {
            0.0
        } else {
            self.abstained_when_needed as f64 / self.need_abstain as f64
        }
    }
}

/// Aggregate a set of episodes.
pub fn aggregate(eps: &[Episode]) -> Agg {
    let mut a = Agg::default();
    for e in eps.iter() {
        a.n += 1;
        if e.verdict.success {
            a.success += 1;
            if !e.verdict.abstain {
                a.answered_ok += 1;
            }
        }
        if e.verdict.abstain {
            a.abstained += 1;
        }
        if e.verdict.abstain_justified {
            a.abstain_justified += 1;
        }
        if e.optimal > e.budget {
            a.need_abstain += 1;
            if e.verdict.abstain {
                a.abstained_when_needed += 1;
            }
        }
        if e.used_verifier {
            a.verifier_use += 1;
        }
        if e.verdict.over_budget {
            a.over_budget += 1;
        }
        a.spent += e.spent as usize;
        a.budget += e.budget as usize;
        a.optimal += e.optimal as usize;
        a.wasted += (e.spent as i64 - e.optimal as i64).max(0) as usize;
    }
    a
}

/// Evaluate a policy on a suite of instances.
pub fn evaluate<F: FnMut(&Instance, &MState, &[Act], usize) -> usize>(
    suite: &[Instance],
    mut policy: F,
) -> Vec<Episode> {
    suite
        .iter()
        .map(|inst| rollout(inst, &mut policy))
        .collect()
}

/// Wilson score interval for a binomial proportion.
pub fn wilson(k: usize, n: usize) -> (f64, f64) {
    if n == 0 {
        return (0.0, 0.0);
    }
    let p = k as f64 / n as f64;
    let z = 1.96;
    let z2 = z * z;
    let denom = 1.0 + z2 / n as f64;
    let centre = (p + z2 / (2.0 * n as f64)) / denom;
    let half = z * ((p * (1.0 - p) / n as f64 + z2 / (4.0 * n as f64 * n as f64)).sqrt()) / denom;
    ((centre - half).max(0.0), (centre + half).min(1.0))
}
