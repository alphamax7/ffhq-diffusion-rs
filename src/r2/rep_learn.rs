//! R2-06 — the learned systems.
//!
//! Two small models, both trained on the `train` split only, both blind to the
//! generator's fault metadata:
//!
//! 1. **Diagnosis model.** An MLP over *structural and numeric features of one step*
//!    (the rule, its arguments, the claims it cites, the claim it states, the scope
//!    depth, its position). It outputs one distribution per step over
//!    `{valid} ∪ {the seven categories}`. The trace is called invalid when the largest
//!    per-step invalid probability exceeds one half; the error location is the step with
//!    that largest probability and the category is its argmax. No feature is a rule
//!    evaluation: the model sees the numbers of the cited claims, not the result the rule
//!    would produce.
//! 2. **Repair policy.** An MLP over (state, candidate action) features, used to steer a
//!    greedy search that derives the goal claim from the valid prefix. The produced trace
//!    is then judged by the independent checker; nothing in the search calls the checker.
//!
//! Baselines: random localisation, the syntax/rule-shape-only checker
//! (`rep_check::check_shallow`), and the exact checker (`rep_check::check`) together with
//! the exact repair reference (`rep_repair`).

use std::collections::HashSet;

use crate::data::sampler::SplitMix64;

use super::rep::{
    compute, single_var_goal, visibility, Cat, Claim, LinEq, Problem, RuleKind, Step, ALL_CATS,
    LABEL_VALID, N_CATS, N_LABELS, N_VARS, RULE_KINDS,
};
use super::rep_check::{self, Verdict};
use super::rep_gen::Instance;
use super::rep_repair;

// ---------------------------------------------------------------------------------
// features of one step, for the diagnosis model
// ---------------------------------------------------------------------------------

/// Width of the per-step feature vector.
pub const F_DIAG: usize = 34;
/// Hidden width of the diagnosis model.
pub const H_DIAG: usize = 32;

fn clamp1(x: f64) -> f64 {
    x.max(-1.0).min(1.0)
}

/// The feature vector of step `i` of `trace`. It is a pure function of the problem and
/// the trace text — no fault label, no generator state, no rule evaluation.
pub fn diag_features(problem: &Problem, trace: &[Step], i: usize) -> Vec<f64> {
    let mut f = vec![0.0; F_DIAG];
    let st = &trace[i];
    f[st.kind.id()] = 1.0;
    f[9] = if matches!(st.claim, Claim::Neq(_)) { 1.0 } else { 0.0 };
    f[10] = st.prem.len() as f64 / 3.0;
    f[11] = st.args.len() as f64 / 2.0;
    // scope depth of this step and the visibility of the steps before it
    let alive = visibility(&trace[..i]);
    let mut depth = 0i32;
    for s in trace[..i].iter() {
        match s.kind {
            RuleKind::Assume => depth += 1,
            RuleKind::CloseRaa => depth -= 1,
            _ => {}
        }
    }
    f[12] = depth.max(0) as f64 / 3.0;
    let mut not_yet = false;
    let mut outside = false;
    let mut oor = false;
    for &j in st.prem.iter() {
        if st.kind == RuleKind::Given {
            if j >= problem.premises.len() {
                oor = true;
            }
        } else if j >= i {
            not_yet = true;
        } else if !alive[j] {
            outside = true;
        }
    }
    f[13] = if not_yet { 1.0 } else { 0.0 };
    f[14] = if outside { 1.0 } else { 0.0 };
    f[15] = if oor { 1.0 } else { 0.0 };
    let e = st.claim.lin();
    f[16] = e.nz() as f64 / 3.0;
    for k in 0..N_VARS {
        f[17 + k] = clamp1(e.coef[k] as f64 / 4.0);
    }
    f[20] = clamp1(e.rhs as f64 / 8.0);
    f[21] = if e.rhs < 0 { 1.0 } else { 0.0 };
    f[22] = if st.claim.is_contradiction() { 1.0 } else { 0.0 };
    f[23] = clamp1(st.args.first().copied().unwrap_or(0) as f64 / 4.0);
    f[24] = if matches!(st.kind, RuleKind::Subst | RuleKind::Solve) {
        1.0
    } else {
        0.0
    };
    let prem_claim = |k: usize| -> Option<Claim> {
        st.prem
            .get(k)
            .map(|&j| {
                if st.kind == RuleKind::Given {
                    if j < problem.premises.len() {
                        Claim::Eq(problem.premises[j])
                    } else {
                        Claim::Eq(LinEq::zero())
                    }
                } else if j < i {
                    trace[j].claim
                } else {
                    Claim::Eq(LinEq::zero())
                }
            })
    };
    if let Some(c) = prem_claim(0) {
        let pe = c.lin();
        f[25] = pe.nz() as f64 / 3.0;
        for k in 0..N_VARS {
            f[26 + k] = clamp1(pe.coef[k] as f64 / 4.0);
        }
        f[29] = clamp1(pe.rhs as f64 / 8.0);
    }
    if let Some(c) = prem_claim(1) {
        f[30] = c.lin().nz() as f64 / 3.0;
        f[31] = clamp1(c.lin().rhs as f64 / 8.0);
    }
    f[32] = i as f64 / 10.0;
    f[33] = trace.len() as f64 / 10.0;
    f
}

/// The diagnosis model: `F_DIAG -> H_DIAG (tanh) -> N_LABELS`.
#[derive(Clone, Debug)]
pub struct DiagModel {
    /// First layer `H_DIAG x F_DIAG`.
    pub w1: Vec<f64>,
    /// First-layer bias.
    pub b1: Vec<f64>,
    /// Second layer `N_LABELS x H_DIAG`.
    pub w2: Vec<f64>,
    /// Output bias.
    pub b2: Vec<f64>,
}

impl DiagModel {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> DiagModel {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, s: f64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        DiagModel {
            w1: fill(H_DIAG * F_DIAG, 0.25),
            b1: vec![0.0; H_DIAG],
            w2: fill(N_LABELS * H_DIAG, 0.25),
            b2: vec![0.0; N_LABELS],
        }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + self.b2.len()
    }
    fn hidden(&self, f: &[f64]) -> Vec<f64> {
        let mut h = vec![0.0; H_DIAG];
        for r in 0..H_DIAG {
            let mut z = self.b1[r];
            for c in 0..F_DIAG {
                z += self.w1[r * F_DIAG + c] * f[c];
            }
            h[r] = z.tanh();
        }
        h
    }
    /// The label probabilities of one step.
    pub fn probs(&self, f: &[f64]) -> Vec<f64> {
        let h = self.hidden(f);
        let mut z = vec![0.0; N_LABELS];
        for k in 0..N_LABELS {
            let mut s = self.b2[k];
            for r in 0..H_DIAG {
                s += self.w2[k * H_DIAG + r] * h[r];
            }
            z[k] = s;
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<f64> = z.iter().map(|x| (x - mx).exp()).collect();
        let s: f64 = p.iter().sum();
        for x in p.iter_mut() {
            *x /= s;
        }
        p
    }
    /// One SGD update on one labelled step; returns the loss.
    pub fn update(&mut self, f: &[f64], label: usize, lr: f64) -> f64 {
        let h = self.hidden(f);
        let mut z = vec![0.0; N_LABELS];
        for k in 0..N_LABELS {
            let mut s = self.b2[k];
            for r in 0..H_DIAG {
                s += self.w2[k * H_DIAG + r] * h[r];
            }
            z[k] = s;
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<f64> = z.iter().map(|x| (x - mx).exp()).collect();
        let s: f64 = p.iter().sum();
        for x in p.iter_mut() {
            *x /= s;
        }
        let loss = -(p[label].max(1e-12)).ln();
        let mut dz = p.clone();
        dz[label] -= 1.0;
        let mut dh = vec![0.0; H_DIAG];
        for k in 0..N_LABELS {
            self.b2[k] -= lr * dz[k];
            for r in 0..H_DIAG {
                dh[r] += dz[k] * self.w2[k * H_DIAG + r];
                self.w2[k * H_DIAG + r] -= lr * dz[k] * h[r];
            }
        }
        for r in 0..H_DIAG {
            let d = dh[r] * (1.0 - h[r] * h[r]);
            self.b1[r] -= lr * d;
            for c in 0..F_DIAG {
                self.w1[r * F_DIAG + c] -= lr * d * f[c];
            }
        }
        loss
    }
}

/// The model's verdict on one trace.
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    /// The trace is called valid.
    pub says_valid: bool,
    /// The suspected error location.
    pub step: usize,
    /// The suspected category.
    pub cat: Option<Cat>,
}

/// Run the diagnosis model over a trace.
pub fn predict(m: &DiagModel, problem: &Problem, trace: &[Step]) -> Prediction {
    let mut best_step = 0usize;
    let mut best_inv = -1.0f64;
    let mut best_cat = Cat::InvalidOperation;
    for i in 0..trace.len() {
        let f = diag_features(problem, trace, i);
        let p = m.probs(&f);
        let inv: f64 = (0..N_CATS).map(|c| p[c]).sum();
        if inv > best_inv {
            best_inv = inv;
            best_step = i;
            let mut c_best = 0;
            for c in 1..N_CATS {
                if p[c] > p[c_best] {
                    c_best = c;
                }
            }
            best_cat = ALL_CATS[c_best];
        }
    }
    Prediction {
        says_valid: best_inv <= 0.5,
        step: best_step,
        cat: Some(best_cat),
    }
}

/// Train the diagnosis model. Steps after the earliest fault are excluded from the loss
/// (their label is not defined).
pub fn train_diag(
    insts: &[Instance],
    epochs: usize,
    lr: f64,
    seed: u64,
) -> (DiagModel, Vec<f64>) {
    let mut samples: Vec<(Vec<f64>, usize)> = Vec::new();
    for inst in insts {
        let stop = inst.earliest.unwrap_or(inst.trace.len() - 1);
        for i in 0..=stop.min(inst.trace.len() - 1) {
            let label = if Some(i) == inst.earliest {
                inst.cat.map(|c| c.id()).unwrap_or(LABEL_VALID)
            } else if inst.earliest.is_none() {
                LABEL_VALID
            } else if i < inst.earliest.unwrap() {
                LABEL_VALID
            } else {
                continue;
            };
            samples.push((diag_features(&inst.problem, &inst.trace, i), label));
        }
    }
    let mut m = DiagModel::init(seed);
    let mut rng = SplitMix64::new(seed ^ 0x9e37_79b9);
    let mut history = Vec::new();
    for _ in 0..epochs {
        for i in (1..samples.len()).rev() {
            let j = rng.below(i + 1);
            samples.swap(i, j);
        }
        let mut total = 0.0;
        for (f, l) in samples.iter() {
            total += m.update(f, *l, lr);
        }
        history.push(total / samples.len() as f64);
    }
    (m, history)
}

// ---------------------------------------------------------------------------------
// the repair search state and its candidate actions
// ---------------------------------------------------------------------------------

/// One candidate action of the repair search.
#[derive(Clone, Debug)]
pub struct Cand {
    /// Rule kind.
    pub kind: RuleKind,
    /// Premises (step indices in the state).
    pub prem: Vec<usize>,
    /// Arguments.
    pub args: Vec<i32>,
    /// The claim the action derives.
    pub claim: Claim,
}

/// The state of the repair search: the prefix plus the steps derived so far.
#[derive(Clone, Debug)]
pub struct Search {
    /// The trace built so far.
    pub steps: Vec<Step>,
    /// Visibility of every step.
    pub alive: Vec<bool>,
    /// Step index of the `Assume` of each open block.
    pub scope: Vec<usize>,
    /// Whether each open block has derived a contradiction.
    pub contrad: Vec<bool>,
    /// The goal claim.
    pub goal: Claim,
    /// The problem premises.
    pub premises: Vec<LinEq>,
}

impl Search {
    /// Start from a valid prefix.
    pub fn start(problem: &Problem, prefix: &[Step]) -> Search {
        let steps = prefix.to_vec();
        let alive = visibility(&steps);
        let mut scope: Vec<usize> = Vec::new();
        let mut contrad: Vec<bool> = Vec::new();
        for (i, s) in steps.iter().enumerate() {
            match s.kind {
                RuleKind::Assume => {
                    scope.push(i);
                    contrad.push(s.claim.is_contradiction());
                }
                RuleKind::CloseRaa => {
                    scope.pop();
                    contrad.pop();
                }
                _ => {
                    if s.claim.is_contradiction() {
                        for c in contrad.iter_mut() {
                            *c = true;
                        }
                    }
                }
            }
        }
        Search {
            steps,
            alive,
            scope,
            contrad,
            goal: problem.goal,
            premises: problem.premises.clone(),
        }
    }

    /// True when the last step is the goal claim.
    pub fn goal_reached(&self) -> bool {
        self.steps.last().map(|s| s.claim) == Some(self.goal)
    }

    /// All distinct candidate actions from the current state.
    pub fn candidates(&self) -> Vec<Cand> {
        let al: Vec<usize> = (0..self.steps.len()).filter(|&j| self.alive[j]).collect();
        let mut have: HashSet<Claim> = al.iter().map(|&j| self.steps[j].claim).collect();
        let mut out: Vec<Cand> = Vec::new();
        let mut push = |c: Cand, have: &mut HashSet<Claim>, out: &mut Vec<Cand>| {
            if have.insert(c.claim) {
                out.push(c);
            }
        };
        // premises
        for (pi, p) in self.premises.iter().enumerate() {
            push(
                Cand {
                    kind: RuleKind::Given,
                    prem: vec![pi],
                    args: vec![],
                    claim: Claim::Eq(*p),
                },
                &mut have,
                &mut out,
            );
        }
        for &j in al.iter() {
            let cl = self.steps[j].claim;
            for v in 0..N_VARS {
                if let Ok(c) = compute(RuleKind::Solve, &[cl], &[v as i32], &[]) {
                    push(
                        Cand {
                            kind: RuleKind::Solve,
                            prem: vec![j],
                            args: vec![v as i32],
                            claim: c,
                        },
                        &mut have,
                        &mut out,
                    );
                }
            }
            if let Ok(c) = compute(RuleKind::Neg, &[cl], &[], &[]) {
                push(
                    Cand {
                        kind: RuleKind::Neg,
                        prem: vec![j],
                        args: vec![],
                        claim: c,
                    },
                    &mut have,
                    &mut out,
                );
            }
            for f in [-1i32, 2] {
                if let Ok(c) = compute(RuleKind::Scale, &[cl], &[f], &[]) {
                    push(
                        Cand {
                            kind: RuleKind::Scale,
                            prem: vec![j],
                            args: vec![f],
                            claim: c,
                        },
                        &mut have,
                        &mut out,
                    );
                }
            }
        }
        for a in 0..al.len() {
            for b in a + 1..al.len() {
                let (i, j) = (al[a], al[b]);
                let (ci, cj) = (self.steps[i].claim, self.steps[j].claim);
                let (ei, ej) = (ci.lin(), cj.lin());
                if !(0..N_VARS).any(|v| ei.coef[v] != 0 && ej.coef[v] != 0) {
                    continue;
                }
                for kind in [RuleKind::AddEq, RuleKind::SubEq] {
                    if let Ok(c) = compute(kind, &[ci, cj], &[], &[]) {
                        push(
                            Cand {
                                kind,
                                prem: vec![i, j],
                                args: vec![],
                                claim: c,
                            },
                            &mut have,
                            &mut out,
                        );
                    }
                }
                for v in 0..N_VARS {
                    if let Ok(c) = compute(RuleKind::Subst, &[ci, cj], &[v as i32], &[]) {
                        push(
                            Cand {
                                kind: RuleKind::Subst,
                                prem: vec![i, j],
                                args: vec![v as i32],
                                claim: c,
                            },
                            &mut have,
                            &mut out,
                        );
                    }
                }
            }
        }
        // assumption blocks
        if let Claim::Neq(h) = self.goal {
            if self.scope.is_empty() {
                out.push(Cand {
                    kind: RuleKind::Assume,
                    prem: vec![],
                    args: vec![],
                    claim: Claim::Eq(h),
                });
            }
        }
        if let Some(&a) = self.scope.last() {
            if self.contrad.last().copied().unwrap_or(false) {
                let concl = self.steps[a].claim.negate();
                if concl == self.goal {
                    out.push(Cand {
                        kind: RuleKind::CloseRaa,
                        prem: vec![],
                        args: vec![],
                        claim: concl,
                    });
                }
            }
        }
        out
    }

    /// Apply a candidate action.
    pub fn apply(&mut self, c: &Cand) {
        let idx = self.steps.len();
        self.steps.push(Step::new(c.claim, c.kind, c.prem.clone(), c.args.clone()));
        self.alive.push(true);
        match c.kind {
            RuleKind::Assume => {
                self.scope.push(idx);
                self.contrad.push(c.claim.is_contradiction());
            }
            RuleKind::CloseRaa => {
                if let Some(a) = self.scope.pop() {
                    for x in self.alive.iter_mut().take(idx).skip(a) {
                        *x = false;
                    }
                }
                self.contrad.pop();
            }
            _ => {}
        }
        if c.claim.is_contradiction() {
            for x in self.contrad.iter_mut() {
                *x = true;
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// the repair policy
// ---------------------------------------------------------------------------------

/// Width of the (state, candidate) feature vector.
pub const F_POL: usize = 27;
/// Hidden width of the policy.
pub const H_POL: usize = 24;

fn goal_var(goal: &Claim) -> Option<usize> {
    let e = goal.lin();
    (0..N_VARS).find(|&v| e.coef[v] != 0)
}

/// The feature vector of a candidate action in a state.
pub fn pol_features(st: &Search, c: &Cand) -> Vec<f64> {
    let mut f = vec![0.0; F_POL];
    f[c.kind.id()] = 1.0;
    match c.kind {
        RuleKind::Subst | RuleKind::Solve => {
            let v = c.args.first().copied().unwrap_or(0) as usize;
            if v < N_VARS {
                f[9 + v] = 1.0;
            }
            f[12] = 0.0;
        }
        RuleKind::Scale => {
            f[12] = clamp1(c.args.first().copied().unwrap_or(0) as f64 / 4.0);
        }
        _ => {}
    }
    let e = c.claim.lin();
    f[13] = e.nz() as f64 / 3.0;
    for k in 0..N_VARS {
        f[14 + k] = clamp1(e.coef[k] as f64 / 4.0);
    }
    f[17] = clamp1(e.rhs as f64 / 8.0);
    f[18] = if c.claim == st.goal { 1.0 } else { 0.0 };
    f[19] = if c.claim.is_contradiction() { 1.0 } else { 0.0 };
    let alive: Vec<usize> = (0..st.steps.len()).filter(|&j| st.alive[j]).collect();
    f[20] = alive.len() as f64 / 12.0;
    let singles = alive
        .iter()
        .filter(|&&j| st.steps[j].claim.lin().nz() == 1)
        .count();
    f[21] = singles as f64 / 6.0;
    let p0 = c
        .prem
        .first()
        .map(|&j| if j < st.steps.len() { st.steps[j].claim } else { Claim::Eq(LinEq::zero()) })
        .unwrap_or(Claim::Eq(LinEq::zero()));
    let p1 = c
        .prem
        .get(1)
        .map(|&j| if j < st.steps.len() { st.steps[j].claim } else { Claim::Eq(LinEq::zero()) })
        .unwrap_or(Claim::Eq(LinEq::zero()));
    f[22] = if e.nz() < p0.lin().nz() { 1.0 } else { 0.0 };
    f[23] = match goal_var(&st.goal) {
        Some(v) if e.coef[v] != 0 => 1.0,
        _ => 0.0,
    };
    f[24] = st.scope.len() as f64 / 2.0;
    f[25] = p0.lin().nz() as f64 / 3.0;
    f[26] = p1.lin().nz() as f64 / 3.0;
    f
}

/// The repair policy: `F_POL -> H_POL (tanh) -> 1`.
#[derive(Clone, Debug)]
pub struct PolModel {
    /// First layer.
    pub w1: Vec<f64>,
    /// First-layer bias.
    pub b1: Vec<f64>,
    /// Output weights.
    pub w2: Vec<f64>,
    /// Output bias.
    pub b2: f64,
}

impl PolModel {
    /// Deterministic initialisation.
    pub fn init(seed: u64) -> PolModel {
        let mut rng = SplitMix64::new(seed);
        let mut fill = |n: usize, s: f64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        PolModel {
            w1: fill(H_POL * F_POL, 0.25),
            b1: vec![0.0; H_POL],
            w2: fill(H_POL, 0.25),
            b2: 0.0,
        }
    }
    /// Parameter count.
    pub fn parameters(&self) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1
    }
    /// Score of one feature vector.
    pub fn score(&self, f: &[f64]) -> f64 {
        let mut s = self.b2;
        for r in 0..H_POL {
            let mut z = self.b1[r];
            for c in 0..F_POL {
                z += self.w1[r * F_POL + c] * f[c];
            }
            s += self.w2[r] * z.tanh();
        }
        s
    }
    /// One softmax update over the candidates of a state; `target` is the index of the
    /// action taken in the data.
    pub fn update(&mut self, feats: &[Vec<f64>], target: usize, lr: f64) -> f64 {
        let n = feats.len();
        let scores: Vec<f64> = feats.iter().map(|f| self.score(f)).collect();
        let mx = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut p: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = p.iter().sum();
        for x in p.iter_mut() {
            *x /= z;
        }
        let loss = -(p[target].max(1e-12)).ln();
        let mut d = p.clone();
        d[target] -= 1.0;
        // accumulate the gradient over all candidates, then apply it once
        let mut gw1 = vec![0.0; H_POL * F_POL];
        let mut gb1 = vec![0.0; H_POL];
        let mut gw2 = vec![0.0; H_POL];
        let mut gb2 = 0.0;
        for j in 0..n {
            if d[j] == 0.0 {
                continue;
            }
            let f = &feats[j];
            let mut hs = vec![0.0; H_POL];
            for r in 0..H_POL {
                let mut zz = self.b1[r];
                for c in 0..F_POL {
                    zz += self.w1[r * F_POL + c] * f[c];
                }
                hs[r] = zz.tanh();
            }
            gb2 += d[j];
            for r in 0..H_POL {
                gw2[r] += d[j] * hs[r];
                let dz = d[j] * self.w2[r] * (1.0 - hs[r] * hs[r]);
                gb1[r] += dz;
                for c in 0..F_POL {
                    gw1[r * F_POL + c] += dz * f[c];
                }
            }
        }
        self.b2 -= lr * gb2;
        for r in 0..H_POL {
            self.w2[r] -= lr * gw2[r];
            self.b1[r] -= lr * gb1[r];
        }
        for i in 0..self.w1.len() {
            self.w1[i] -= lr * gw1[i];
        }
        loss
    }
}

/// Greedy, model-guided derivation of the goal claim from a valid prefix. Returns the
/// repaired trace when the goal claim is reached within `budget` steps.
pub fn search_repair(
    m: &PolModel,
    problem: &Problem,
    prefix: &[Step],
    budget: usize,
) -> Option<Vec<Step>> {
    let mut st = Search::start(problem, prefix);
    for _ in 0..budget {
        if st.goal_reached() {
            return Some(st.steps);
        }
        let cands = st.candidates();
        if cands.is_empty() {
            return None;
        }
        let mut best = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for (k, c) in cands.iter().enumerate() {
            let s = m.score(&pol_features(&st, c));
            if s > best_s {
                best_s = s;
                best = k;
            }
        }
        st.apply(&cands[best]);
    }
    if st.goal_reached() {
        Some(st.steps)
    } else {
        None
    }
}

/// Training states for the policy: every valid prefix of every training trace, with the
/// next step of that trace as the target claim.
pub fn train_policy(
    insts: &[Instance],
    epochs: usize,
    lr: f64,
    seed: u64,
) -> (PolModel, Vec<f64>) {
    struct Sample {
        feats: Vec<Vec<f64>>,
        target: usize,
    }
    let mut samples: Vec<Sample> = Vec::new();
    for inst in insts {
        let stop = inst.earliest.unwrap_or(inst.trace.len() - 1);
        for k in 0..stop.min(inst.trace.len()) {
            let st = Search::start(&inst.problem, &inst.trace[..k]);
            let cands = st.candidates();
            if cands.is_empty() {
                continue;
            }
            let want = inst.trace[k].claim;
            if let Some(t) = cands.iter().position(|c| c.claim == want) {
                let feats: Vec<Vec<f64>> = cands.iter().map(|c| pol_features(&st, c)).collect();
                samples.push(Sample { feats, target: t });
            }
        }
    }
    let mut m = PolModel::init(seed);
    let mut rng = SplitMix64::new(seed ^ 0x517c_c1b7);
    let mut history = Vec::new();
    for _ in 0..epochs {
        for i in (1..samples.len()).rev() {
            let j = rng.below(i + 1);
            samples.swap(i, j);
        }
        let mut total = 0.0;
        for s in samples.iter() {
            total += m.update(&s.feats, s.target, lr);
        }
        history.push(total / samples.len().max(1) as f64);
    }
    (m, history)
}

// ---------------------------------------------------------------------------------
// evaluation
// ---------------------------------------------------------------------------------

/// Counts for one split and one system.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    /// Instances.
    pub n: usize,
    /// Instances whose trace is valid.
    pub n_valid: usize,
    /// Instances whose trace is invalid.
    pub n_invalid: usize,
    /// Invalid called invalid.
    pub tp: usize,
    /// Valid called invalid (false alarm).
    pub fp: usize,
    /// Valid called valid.
    pub tn: usize,
    /// Invalid called valid (missed).
    pub fn_: usize,
    /// Location exactly right (over all invalid instances).
    pub loc_correct: usize,
    /// Category right (over all invalid instances).
    pub cat_correct: usize,
    /// The output trace is accepted by the independent checker.
    pub accepted: usize,
    /// The output trace is accepted and ends with the goal claim.
    pub full: usize,
    /// Instances the repair reference cannot repair, where no accepted repair was
    /// produced (a correct "cannot repair").
    pub unrepairable: usize,
    /// Of those, the ones where no accepted full trace was produced.
    pub unrepairable_correct: usize,
}

impl Metrics {
    /// Detection precision.
    pub fn precision(&self) -> f64 {
        if self.tp + self.fp == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fp) as f64
        }
    }
    /// Detection recall.
    pub fn recall(&self) -> f64 {
        if self.tp + self.fn_ == 0 {
            0.0
        } else {
            self.tp as f64 / (self.tp + self.fn_) as f64
        }
    }
    /// False alarm rate on clean traces.
    pub fn false_alarm(&self) -> f64 {
        if self.n_valid == 0 {
            0.0
        } else {
            self.fp as f64 / self.n_valid as f64
        }
    }
    /// Fraction of invalid traces localised exactly.
    pub fn loc_rate(&self) -> f64 {
        if self.n_invalid == 0 {
            0.0
        } else {
            self.loc_correct as f64 / self.n_invalid as f64
        }
    }
    /// Fraction of invalid traces diagnosed with the right category.
    pub fn cat_rate(&self) -> f64 {
        if self.n_invalid == 0 {
            0.0
        } else {
            self.cat_correct as f64 / self.n_invalid as f64
        }
    }
    /// Fraction of all instances whose output trace is accepted.
    pub fn accepted_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.accepted as f64 / self.n as f64
        }
    }
    /// Fraction of all instances with a full repair (accepted and reaching the goal).
    pub fn full_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.full as f64 / self.n as f64
        }
    }
    /// Fraction of repairable instances fully repaired.
    pub fn full_rate_repairable(&self) -> f64 {
        let rep = self.n - self.unrepairable;
        if rep == 0 {
            0.0
        } else {
            (self.full - (self.unrepairable - self.unrepairable_correct)) as f64 / rep as f64
        }
    }
}

/// What a system outputs for one instance.
pub struct Outcome {
    /// The diagnosis.
    pub pred: Prediction,
    /// The trace the system outputs (the repaired trace, or the input trace).
    pub out: Vec<Step>,
}

fn score_one(m: &mut Metrics, inst: &Instance, o: &Outcome) {
    m.n += 1;
    if inst.valid {
        m.n_valid += 1;
        if o.pred.says_valid {
            m.tn += 1;
        } else {
            m.fp += 1;
        }
    } else {
        m.n_invalid += 1;
        if o.pred.says_valid {
            m.fn_ += 1;
        } else {
            m.tp += 1;
            if o.pred.step == inst.earliest.unwrap_or(usize::MAX) {
                m.loc_correct += 1;
                if o.pred.cat == inst.cat {
                    m.cat_correct += 1;
                }
            }
        }
    }
    let v: Verdict = rep_check::check(&inst.problem, &o.out);
    let full = v.valid && o.out.last().map(|s| s.claim) == Some(inst.problem.goal);
    if v.valid {
        m.accepted += 1;
    }
    if full {
        m.full += 1;
    }
    if !inst.repairable {
        m.unrepairable += 1;
        if !full {
            m.unrepairable_correct += 1;
        }
    }
}

/// Evaluate a system given as a closure over instances.
pub fn evaluate<F: FnMut(&Instance) -> Outcome>(insts: &[Instance], mut f: F) -> Metrics {
    let mut m = Metrics::default();
    for inst in insts {
        let o = f(inst);
        score_one(&mut m, inst, &o);
    }
    m
}

/// The learned system: diagnosis model, then the model-guided repair search.
pub fn learned_outcome(diag: &DiagModel, pol: &PolModel, inst: &Instance, budget: usize) -> Outcome {
    let pred = predict(diag, &inst.problem, &inst.trace);
    if pred.says_valid {
        return Outcome {
            pred,
            out: inst.trace.clone(),
        };
    }
    let loc = pred.step.min(inst.trace.len());
    let out = search_repair(pol, &inst.problem, &inst.trace[..loc], budget)
        .unwrap_or_else(|| inst.trace[..loc].to_vec());
    Outcome { pred, out }
}

/// Random localisation baseline: the trace is called invalid with probability one half,
/// the location is uniform over the steps and the category uniform over the seven.
pub fn random_outcome(rng: &mut SplitMix64, inst: &Instance) -> Outcome {
    let n = inst.trace.len().max(1);
    let says_valid = rng.below(2) == 0;
    let step = rng.below(n);
    let cat = ALL_CATS[rng.below(N_CATS)];
    Outcome {
        pred: Prediction {
            says_valid,
            step,
            cat: Some(cat),
        },
        out: inst.trace.clone(),
    }
}

/// The syntax / rule-shape-only baseline: detection and localisation from
/// `rep_check::check_shallow`, no arithmetic, no repair.
pub fn shallow_outcome(inst: &Instance) -> Outcome {
    let v = rep_check::check_shallow(&inst.problem, &inst.trace);
    let pred = if v.valid {
        Prediction {
            says_valid: true,
            step: inst.trace.len(),
            cat: None,
        }
    } else {
        Prediction {
            says_valid: false,
            step: v.step,
            cat: v.cat,
        }
    };
    Outcome {
        pred,
        out: inst.trace.clone(),
    }
}

/// The exact checker: perfect detection, localisation and category (the upper bound).
pub fn exact_outcome(inst: &Instance) -> Outcome {
    let v = rep_check::check(&inst.problem, &inst.trace);
    let pred = if v.valid {
        Prediction {
            says_valid: true,
            step: inst.trace.len(),
            cat: None,
        }
    } else {
        Prediction {
            says_valid: false,
            step: v.step,
            cat: v.cat,
        }
    };
    Outcome {
        pred,
        out: inst.trace.clone(),
    }
}

/// The exact checker plus the exact repair reference.
pub fn exact_repair_outcome(inst: &Instance) -> Outcome {
    let mut o = exact_outcome(inst);
    let v = rep_check::check(&inst.problem, &inst.trace);
    if !v.valid {
        if let Some(t) = rep_repair::repair(&inst.problem, &inst.trace, v.step) {
            o.out = t;
        }
    }
    o
}

/// Per-category detection counts: for each category, the number of instances whose
/// earliest fault has that category, how many were flagged invalid, and how many were
/// localised exactly.
pub fn category_breakdown<F: FnMut(&Instance) -> Prediction>(
    insts: &[Instance],
    mut f: F,
) -> Vec<(usize, usize, usize)> {
    let mut out = vec![(0usize, 0usize, 0usize); N_CATS];
    for inst in insts {
        let c = match inst.cat {
            Some(c) => c,
            None => continue,
        };
        let p = f(inst);
        let e = &mut out[c.id()];
        e.0 += 1;
        if !p.says_valid {
            e.1 += 1;
            if p.step == inst.earliest.unwrap_or(usize::MAX) {
                e.2 += 1;
            }
        }
    }
    out
}

/// Wilson 95 % interval.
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

/// True when the goal claim is a single-variable equation (used by the report).
pub fn goal_is_single_var(goal: &Claim) -> bool {
    single_var_goal(goal).is_some()
}

/// The number of distinct rule kinds (re-exported for the report tables).
pub const N_RULES: usize = RULE_KINDS;
