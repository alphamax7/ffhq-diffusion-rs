//! R2-09 — cross-domain transfer over a common typed interface.
//!
//! Three previously established R2 domains are exposed through one typed interface and
//! one shared candidate encoder:
//!
//! | domain | R2 task | state | operation | goal |
//! | --- | --- | --- | --- | --- |
//! | `Algo` | R2-08 | a walk / a string / a partial colouring | `goto` / `rewrite` / `assign` / `stop` | the task goal of the instance |
//! | `Proof` | R2-04 | an open sequent of a proof frontier | a sequent-calculus rule | every goal closed |
//! | `Algebra` | R2-03 | an equation state `lhs = rhs` | a sound rewrite `ActD` | the solved form `var = const` |
//!
//! ## The common typed interface
//!
//! Every domain is a `Task`, a `World` (the current state) and an `Op` (an operation).
//! The three payload types are **enums with domain-specific payloads**, so no type
//! information is erased: an `Op::Proof(Rule)` cannot be applied to an `Algo` world —
//! [`step`] returns `Err`. What is shared is the *description* of a candidate operation
//! ([`Candidate`]) and the model that scores it.
//!
//! ## The shared candidate encoding (`D_IN = 58`)
//!
//! * slots `0..3` — the domain one-hot (explicit, never inferred);
//! * slots `3..13` — the **common typed block**: legality of the candidate in the
//!   current state, the candidate-list length, the step budget fraction, whether the
//!   operation leaves the state unchanged, whether it discharges the current goal,
//!   whether the state is already solved, the state size, the candidate's position in
//!   the canonical candidate order, the operation-kind index and whether the operation
//!   is the terminal `stop`;
//! * slots `13..58` — the **domain block**, the domain's own feature vector from the
//!   task that established it (`alg_learn::features`, 45 slots; `proof_learn::features`,
//!   39 slots; `expr_d_learn::features`, 30 slots), zero-padded. The three domains share
//!   the same 45 slots, so a shared weight has to serve all three; the domain one-hot is
//!   the only thing that tells them apart.
//!
//! No slot holds an oracle distance, an acceptable-action flag, a split name or a
//! generator label: the encoder's only inputs are the instance, the state and the
//! candidate operation.
//!
//! ## The model
//!
//! A one-hidden-layer tanh MLP `D_IN -> D_H -> 1` scores every candidate; a softmax over
//! the candidate set is the policy. With `tied = true` a single read-out serves every
//! domain (the **shared** model, and the **specialist** when trained on one domain);
//! with `tied = false` each domain has its own read-out head over the shared trunk
//! (**shared trunk + domain heads**).

use crate::data::sampler::SplitMix64;

use super::alg::{self, Action, Instance as AlgInstance, Oracle as AlgOracle, State as AlgState};
use super::alg_check;
use super::alg_learn;
use super::expr_d::{self, ActD, StateD};
use super::expr_d_gen::InstanceD;
use super::expr_d_learn;
use super::proof::{self, Rule, Seq};
use super::proof_gen::InstanceP;
use super::proof_learn;

/// Number of domains.
pub const NDOM: usize = 3;
/// Width of the common typed block.
pub const D_COMMON: usize = 10;
/// Width of the domain block.
pub const D_BLOCK: usize = 45;
/// Width of the candidate feature vector.
pub const D_IN: usize = NDOM + D_COMMON + D_BLOCK;
/// Hidden width of the shared trunk.
pub const D_H: usize = 48;
/// Step bound of a proof rollout (the R2-04 bound).
pub const PROOF_BOUND: usize = 40;
/// Step bound of an algebra rollout (the R2-03 bound).
pub const ALGEBRA_BOUND: usize = 12;

/// The three domains.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Domain {
    /// R2-08 algorithmic traces.
    Algo = 0,
    /// R2-04 propositional sequent calculus.
    Proof = 1,
    /// R2-03 algebraic derivation.
    Algebra = 2,
}

/// All domains in a fixed order.
pub const DOMAINS: [Domain; NDOM] = [Domain::Algo, Domain::Proof, Domain::Algebra];

impl Domain {
    /// Index of the domain (the one-hot slot).
    pub fn id(self) -> usize {
        self as usize
    }
    /// Name used in the reports.
    pub fn name(self) -> &'static str {
        match self {
            Domain::Algo => "algo",
            Domain::Proof => "proof",
            Domain::Algebra => "algebra",
        }
    }
}

// ---------------------------------------------------------------------------------
// the typed interface: task, world, operation
// ---------------------------------------------------------------------------------

/// An instance of one of the three domains.
#[derive(Clone)]
pub enum Task {
    /// An R2-08 algorithmic instance.
    Algo(AlgInstance),
    /// An R2-04 proof instance.
    Proof(InstanceP),
    /// An R2-03 algebra instance.
    Algebra(InstanceD),
}

/// The current state of a task.
#[derive(Clone, Debug)]
pub enum World {
    /// An R2-08 state.
    Algo(AlgState),
    /// An R2-04 proof frontier: the open goals in depth-first order.
    Proof(Vec<Seq>),
    /// An R2-03 equation state.
    Algebra(StateD),
}

/// An operation, typed by the domain that owns it.
#[derive(Clone, Debug)]
pub enum Op {
    /// An R2-08 operation.
    Algo(Action),
    /// An R2-04 rule application.
    Proof(Rule),
    /// An R2-03 rewrite.
    Algebra(ActD),
}

impl Op {
    /// The domain that owns this operation.
    pub fn domain(&self) -> Domain {
        match self {
            Op::Algo(_) => Domain::Algo,
            Op::Proof(_) => Domain::Proof,
            Op::Algebra(_) => Domain::Algebra,
        }
    }
    /// A short textual form (for the trace records).
    pub fn text(&self) -> String {
        match self {
            Op::Algo(a) => a.text(),
            Op::Proof(r) => r.to_text(),
            Op::Algebra(a) => a.text(),
        }
    }
}

impl Task {
    /// The domain of the task.
    pub fn domain(&self) -> Domain {
        match self {
            Task::Algo(_) => Domain::Algo,
            Task::Proof(_) => Domain::Proof,
            Task::Algebra(_) => Domain::Algebra,
        }
    }
    /// The stable instance id.
    pub fn id(&self) -> String {
        match self {
            Task::Algo(i) => format!("algo/{}", i.key),
            Task::Proof(i) => i.id.clone(),
            Task::Algebra(i) => i.id.clone(),
        }
    }
    /// The split name.
    pub fn split(&self) -> &str {
        match self {
            Task::Algo(i) => &i.split,
            Task::Proof(i) => &i.split,
            Task::Algebra(i) => &i.split,
        }
    }
    /// The step budget of a rollout.
    pub fn budget(&self) -> usize {
        match self {
            Task::Algo(i) => i.budget,
            Task::Proof(_) => PROOF_BOUND,
            Task::Algebra(_) => ALGEBRA_BOUND,
        }
    }
    /// The initial world.
    pub fn start(&self) -> World {
        match self {
            Task::Algo(i) => World::Algo(alg::initial_state(i)),
            Task::Proof(i) => World::Proof(vec![i.seq.clone()]),
            Task::Algebra(i) => World::Algebra(i.state.clone()),
        }
    }
    /// Whether the goal is satisfied in this world.
    pub fn solved(&self, w: &World) -> bool {
        match (self, w) {
            (Task::Algo(i), World::Algo(s)) => alg::is_goal(i, s),
            (Task::Proof(_), World::Proof(f)) => f.is_empty(),
            (Task::Algebra(_), World::Algebra(s)) => expr_d::is_solved(s),
            _ => false,
        }
    }
}

/// The legal candidate operations of a world, in the domain's canonical order, each with
/// its common-interface feature vector. This is the one encoder all three domains share.
pub fn encode(task: &Task, w: &World, step: usize) -> (Vec<Op>, Vec<Vec<f64>>) {
    match (task, w) {
        (Task::Algo(inst), World::Algo(st)) => {
            let (ops, rows) = encode_algo(inst, st, step);
            (ops.into_iter().map(Op::Algo).collect(), rows)
        }
        (Task::Proof(_), World::Proof(frontier)) => {
            let seq = match frontier.first() {
                Some(s) => s,
                None => return (Vec::new(), Vec::new()),
            };
            let (ops, rows) = encode_proof(seq, step, PROOF_BOUND);
            (ops.into_iter().map(Op::Proof).collect(), rows)
        }
        (Task::Algebra(_), World::Algebra(st)) => {
            let (ops, rows) = encode_algebra(st, step);
            (ops.into_iter().map(Op::Algebra).collect(), rows)
        }
        _ => (Vec::new(), Vec::new()),
    }
}

/// Whether an operation is legal in a world. A typed operation of the wrong domain is
/// never legal: that is the type check of the interface.
pub fn is_legal(task: &Task, w: &World, op: &Op) -> bool {
    match (task, w, op) {
        (Task::Algo(i), World::Algo(s), Op::Algo(a)) => alg::is_legal(i, s, *a),
        (Task::Proof(_), World::Proof(f), Op::Proof(r)) => match f.first() {
            Some(seq) => proof::is_legal(seq, r),
            None => false,
        },
        (Task::Algebra(_), World::Algebra(s), Op::Algebra(a)) => expr_d::is_legal(s, a),
        _ => false,
    }
}

/// Apply one operation. Returns the resulting world, or the reason it cannot be applied
/// (including a domain mismatch).
pub fn step(task: &Task, w: &World, op: &Op) -> Result<World, String> {
    match (task, w, op) {
        (Task::Algo(i), World::Algo(s), Op::Algo(a)) => match alg::apply(i, s, *a) {
            Ok(ns) => Ok(World::Algo(ns)),
            Err(e) => Err(e),
        },
        (Task::Proof(_), World::Proof(f), Op::Proof(r)) => {
            // the frontier of the common interface is the list of open goals in
            // depth-first order; a rule works on the first one and its subgoals take
            // that goal's place
            let first = match f.first() {
                Some(s) => s.clone(),
                None => return Err("no open goal".to_string()),
            };
            if !proof::is_legal(&first, r) {
                return Err("the rule is not legal in the active goal".to_string());
            }
            let mut next = proof::apply_rule(&first, r)?;
            next.extend_from_slice(&f[1..]);
            Ok(World::Proof(next))
        }
        (Task::Algebra(_), World::Algebra(s), Op::Algebra(a)) => match expr_d::apply(s, a) {
            Ok(ns) => Ok(World::Algebra(ns)),
            Err(e) => Err(format!("{e}")),
        },
        (t, _, o) => Err(format!(
            "typed operation {:?} cannot be applied in the {} domain",
            o.domain(),
            t.domain().name()
        )),
    }
}

/// The oracle's set of acceptable operations in a world (training targets only).
pub fn acceptable(task: &Task, w: &World) -> Vec<Op> {
    match (task, w) {
        (Task::Algo(i), World::Algo(s)) => {
            let orc = AlgOracle::build(i);
            orc.acceptable(s).into_iter().map(Op::Algo).collect()
        }
        (Task::Proof(i), World::Proof(f)) => {
            let seq = match f.first() {
                Some(s) => s,
                None => return Vec::new(),
            };
            let d = match i.dist {
                Some(d) => d,
                None => return Vec::new(),
            };
            proof::optimal_rules(seq, d).into_iter().map(Op::Proof).collect()
        }
        (Task::Algebra(_), World::Algebra(s)) => match expr_d::oracle(s) {
            Some(o) => expr_d::optimal_actions(&o, s)
                .into_iter()
                .map(Op::Algebra)
                .collect(),
            None => Vec::new(),
        },
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------------
// the common typed candidate description
// ---------------------------------------------------------------------------------

/// The typed description of one candidate operation, in the common interface.
#[derive(Clone, Debug)]
pub struct Candidate {
    /// The domain the candidate belongs to.
    pub domain: Domain,
    /// Position of the candidate in the domain's canonical candidate order.
    pub index: usize,
    /// Number of candidates in the state.
    pub count: usize,
    /// Domain-specific operation-kind index.
    pub kind: usize,
    /// Whether the operation is legal in the current state.
    pub legal: bool,
    /// Whether applying it leaves the state unchanged.
    pub no_op: bool,
    /// Whether applying it discharges the current goal.
    pub closes: bool,
    /// Whether it is the terminal `stop` operation.
    pub stop: bool,
    /// Whether the state already satisfies the goal.
    pub solved: bool,
    /// A domain state-size measure.
    pub size: usize,
    /// The domain block (the domain's own features).
    pub block: Vec<f64>,
}

impl Candidate {
    /// The full feature vector of this candidate.
    pub fn vector(&self, step: usize, budget: usize) -> Vec<f64> {
        let mut v = vec![0.0f64; D_IN];
        v[self.domain.id()] = 1.0;
        let c = NDOM;
        v[c] = self.legal as u8 as f64;
        v[c + 1] = self.count as f64 / 32.0;
        v[c + 2] = step as f64 / budget.max(1) as f64;
        v[c + 3] = self.no_op as u8 as f64;
        v[c + 4] = self.closes as u8 as f64;
        v[c + 5] = self.solved as u8 as f64;
        v[c + 6] = self.size as f64 / 32.0;
        v[c + 7] = if self.count > 0 {
            self.index as f64 / self.count as f64
        } else {
            0.0
        };
        v[c + 8] = self.kind as f64 / 16.0;
        v[c + 9] = self.stop as u8 as f64;
        for (i, x) in self.block.iter().take(D_BLOCK).enumerate() {
            v[NDOM + D_COMMON + i] = *x;
        }
        v
    }
}

/// The candidate list and common-interface feature vectors of an R2-08 state.
pub fn encode_algo(
    inst: &AlgInstance,
    st: &AlgState,
    step: usize,
) -> (Vec<Action>, Vec<Vec<f64>>) {
    let vocab = alg::vocabulary(inst, st);
    let n = vocab.len();
    let frac = step as f64 / inst.budget.max(1) as f64;
    let solved = alg::is_goal(inst, st);
    let size = alg::size_of(inst);
    let mut ops = Vec::with_capacity(n);
    let mut rows = Vec::with_capacity(n);
    for (i, a) in vocab.iter().enumerate() {
        let legal = alg::is_legal(inst, st, *a);
        let mut no_op = false;
        let mut closes = false;
        if legal {
            if let Ok(ns) = alg::apply(inst, st, *a) {
                no_op = ns == *st;
                closes = alg::is_goal(inst, &ns);
            }
        }
        let kind = match a {
            Action::Goto(_) => 0,
            Action::Rewrite(..) => 1,
            Action::Assign(..) => 2,
            Action::Stop => 3,
        };
        let cand = Candidate {
            domain: Domain::Algo,
            index: i,
            count: n,
            kind,
            legal,
            no_op,
            closes,
            stop: *a == Action::Stop,
            solved,
            size,
            block: alg_learn::features(inst, st, frac, *a),
        };
        rows.push(cand.vector(step, inst.budget));
        ops.push(*a);
    }
    (ops, rows)
}

/// The candidate list and common-interface feature vectors of an R2-04 sequent.
pub fn encode_proof(seq: &Seq, step: usize, budget: usize) -> (Vec<Rule>, Vec<Vec<f64>>) {
    let cands = proof_learn::candidates(seq);
    let n = cands.len();
    let solved = seq.ctx.iter().any(|f| f == &seq.goal);
    let size = seq.ctx.len() + seq.goal.size();
    let mut rows = Vec::with_capacity(n);
    for (i, r) in cands.iter().enumerate() {
        let closes = proof::subgoal_count(seq, r) == 0;
        let cand = Candidate {
            domain: Domain::Proof,
            index: i,
            count: n,
            kind: r.kind(),
            legal: true,
            no_op: false,
            closes,
            stop: false,
            solved,
            size,
            block: proof_learn::features(seq, r, n).to_vec(),
        };
        rows.push(cand.vector(step, budget));
    }
    (cands, rows)
}

/// The candidate list and common-interface feature vectors of an R2-03 equation state.
pub fn encode_algebra(st: &StateD, step: usize) -> (Vec<ActD>, Vec<Vec<f64>>) {
    let cands = expr_d_learn::legal(st);
    let n = cands.len();
    let solved = expr_d::is_solved(st);
    let size = st.size();
    let mut rows = Vec::with_capacity(n);
    for (i, a) in cands.iter().enumerate() {
        let applied = expr_d::apply(st, a).ok();
        let no_op = match &applied {
            Some(ns) => ns.to_text() == st.to_text(),
            None => false,
        };
        let closes = match &applied {
            Some(ns) => expr_d::is_solved(ns),
            None => false,
        };
        let cand = Candidate {
            domain: Domain::Algebra,
            index: i,
            count: n,
            kind: a.kind(),
            legal: true,
            no_op,
            closes,
            stop: false,
            solved,
            size,
            block: expr_d_learn::features(st, a).to_vec(),
        };
        rows.push(cand.vector(step, ALGEBRA_BOUND));
    }
    (cands, rows)
}

// ---------------------------------------------------------------------------------
// the model
// ---------------------------------------------------------------------------------

/// One training sample: the common-interface features of a candidate set and the indices
/// of the oracle's acceptable operations.
#[derive(Clone, Debug)]
pub struct Sample {
    /// The domain of the sample.
    pub domain: Domain,
    /// One feature vector per candidate.
    pub feats: Vec<Vec<f64>>,
    /// Acceptable candidate indices.
    pub target: Vec<usize>,
}

/// A one-hidden-layer tanh MLP over the common candidate encoding.
///
/// `w2`/`b2` hold one read-out per domain. With `tied = true` only read-out row 0 is
/// used for every domain (a single shared read-out); with `tied = false` each domain
/// uses its own read-out head over the shared trunk.
#[derive(Clone, Debug)]
pub struct Net {
    /// `D_H x D_IN` first-layer weights (the shared trunk).
    pub w1: Vec<f64>,
    /// Trunk bias.
    pub b1: Vec<f64>,
    /// `NDOM x D_H` read-out weights.
    pub w2: Vec<Vec<f64>>,
    /// Per-domain read-out bias.
    pub b2: Vec<f64>,
    /// Whether one read-out is shared by every domain.
    pub tied: bool,
    vw1: Vec<f64>,
    vb1: Vec<f64>,
    vw2: Vec<Vec<f64>>,
    vb2: Vec<f64>,
}

impl Net {
    /// Deterministic initialisation.
    pub fn init(seed: u64, tied: bool) -> Net {
        let mut rng = SplitMix64::new(seed);
        let s1 = 1.0 / (D_IN as f64).sqrt();
        let s2 = 1.0 / (D_H as f64).sqrt();
        let u = |n: usize, s: f64, rng: &mut SplitMix64| -> Vec<f64> {
            (0..n)
                .map(|_| (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * s)
                .collect()
        };
        let w1 = u(D_H * D_IN, s1, &mut rng);
        let b1 = vec![0.0; D_H];
        let w2: Vec<Vec<f64>> = (0..NDOM).map(|_| u(D_H, s2, &mut rng)).collect();
        Net {
            vw1: vec![0.0; D_H * D_IN],
            vb1: vec![0.0; D_H],
            vw2: vec![vec![0.0; D_H]; NDOM],
            vb2: vec![0.0; NDOM],
            w1,
            b1,
            w2,
            b2: vec![0.0; NDOM],
            tied,
        }
    }

    /// Number of trainable parameters.
    pub fn parameters(&self) -> usize {
        let heads = if self.tied { 1 } else { NDOM };
        self.w1.len() + self.b1.len() + heads * (D_H + 1)
    }

    fn row(&self, dom: Domain) -> usize {
        if self.tied {
            0
        } else {
            dom.id()
        }
    }

    /// Hidden activations and the scalar score of one candidate.
    pub fn forward_one(&self, dom: Domain, f: &[f64]) -> (Vec<f64>, f64) {
        let mut h = vec![0.0f64; D_H];
        let out = self.forward_into(dom, f, &mut h);
        (h, out)
    }

    /// The scalar score of one candidate, writing the hidden activations into `h`.
    /// Same arithmetic, same order of operations as [`Net::forward_one`].
    fn forward_into(&self, dom: Domain, f: &[f64], h: &mut [f64]) -> f64 {
        for r in 0..D_H {
            let mut z = self.b1[r];
            let row = r * D_IN;
            for c in 0..D_IN {
                z += self.w1[row + c] * f[c];
            }
            h[r] = z.tanh();
        }
        let rr = self.row(dom);
        let mut out = self.b2[rr];
        for r in 0..D_H {
            out += self.w2[rr][r] * h[r];
        }
        out
    }

    /// The score of one candidate without allocating the hidden vector.
    pub fn forward_score(&self, dom: Domain, f: &[f64]) -> f64 {
        let mut h = [0.0f64; D_H];
        self.forward_into(dom, f, &mut h)
    }

    /// The scores of a candidate set.
    pub fn scores(&self, dom: Domain, feats: &[Vec<f64>]) -> Vec<f64> {
        let mut h = [0.0f64; D_H];
        feats
            .iter()
            .map(|f| self.forward_into(dom, f, &mut h))
            .collect()
    }

    /// The policy: argmax over the candidate set (ties keep the first).
    pub fn argmax(&self, dom: Domain, feats: &[Vec<f64>]) -> usize {
        let z = self.scores(dom, feats);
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
        let z = self.scores(s.domain, &s.feats);
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
        let zsum: f64 = ex.iter().sum();
        let mass: f64 = s.target.iter().map(|&j| ex[j] / zsum).sum();
        -((mass / s.target.len().max(1) as f64).max(1e-12)).ln()
    }

    /// One momentum-SGD step on one sample; returns the loss.
    ///
    /// With `p = softmax(z)` over the whole candidate set and `q` the softmax restricted
    /// to the acceptable set `S`, the loss is `-log(sum_{a in S} p_a / |S|)` and its
    /// gradient in the scores is `p_j - [j in S] q_j`.
    pub fn update(&mut self, s: &Sample, lr: f64, momentum: f64) -> f64 {
        let mut scr = Scratch::new();
        self.update_with(s, lr, momentum, &mut scr)
    }

    /// The same update as [`Net::update`], reusing the caller's scratch buffers so that a
    /// training loop does not allocate a hidden matrix and three gradient vectors per
    /// sample. The arithmetic and its order are unchanged.
    pub fn update_with(
        &mut self,
        s: &Sample,
        lr: f64,
        momentum: f64,
        scr: &mut Scratch,
    ) -> f64 {
        let k = s.feats.len();
        if k == 0 || s.target.is_empty() {
            return 0.0;
        }
        let rr = self.row(s.domain);
        scr.hs.clear();
        scr.hs.resize(k * D_H, 0.0);
        scr.z.clear();
        scr.z.resize(k, 0.0);
        for (j, f) in s.feats.iter().enumerate() {
            let h = &mut scr.hs[j * D_H..(j + 1) * D_H];
            let mut o = 0.0;
            for r in 0..D_H {
                let mut z = self.b1[r];
                let row = r * D_IN;
                for c in 0..D_IN {
                    z += self.w1[row + c] * f[c];
                }
                h[r] = z.tanh();
            }
            let mut out = self.b2[rr];
            for r in 0..D_H {
                out += self.w2[rr][r] * h[r];
            }
            o += out;
            scr.z[j] = o;
        }
        let mx = scr.z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        scr.ex.clear();
        scr.ex.extend(scr.z.iter().map(|v| (v - mx).exp()));
        let zsum: f64 = scr.ex.iter().sum();
        scr.p.clear();
        scr.p.extend(scr.ex.iter().map(|v| v / zsum));
        scr.in_set.clear();
        scr.in_set.extend((0..k).map(|j| s.target.contains(&j)));
        let ssum: f64 = (0..k).filter(|&j| scr.in_set[j]).map(|j| scr.ex[j]).sum();
        if ssum <= 0.0 {
            return 0.0;
        }
        let mass: f64 = (0..k).filter(|&j| scr.in_set[j]).map(|j| scr.p[j]).sum();
        let loss = -((mass / s.target.len() as f64).max(1e-12)).ln();
        scr.dz.clear();
        scr.dz.resize(k, 0.0);
        for j in 0..k {
            scr.dz[j] = scr.p[j] - if scr.in_set[j] { scr.ex[j] / ssum } else { 0.0 };
        }

        scr.gw1.clear();
        scr.gw1.resize(D_H * D_IN, 0.0);
        scr.gb1.clear();
        scr.gb1.resize(D_H, 0.0);
        scr.gw2.clear();
        scr.gw2.resize(D_H, 0.0);
        let mut gb2 = 0.0f64;
        for j in 0..k {
            if scr.dz[j] == 0.0 {
                continue;
            }
            gb2 += scr.dz[j];
            for r in 0..D_H {
                let hj = scr.hs[j * D_H + r];
                scr.gw2[r] += scr.dz[j] * hj;
                let dh = scr.dz[j] * self.w2[rr][r] * (1.0 - hj * hj);
                scr.gb1[r] += dh;
                let row = r * D_IN;
                for c in 0..D_IN {
                    scr.gw1[row + c] += dh * s.feats[j][c];
                }
            }
        }
        for i in 0..self.w1.len() {
            self.vw1[i] = momentum * self.vw1[i] + scr.gw1[i];
            self.w1[i] -= lr * self.vw1[i];
        }
        for r in 0..D_H {
            self.vb1[r] = momentum * self.vb1[r] + scr.gb1[r];
            self.b1[r] -= lr * self.vb1[r];
            self.vw2[rr][r] = momentum * self.vw2[rr][r] + scr.gw2[r];
            self.w2[rr][r] -= lr * self.vw2[rr][r];
        }
        self.vb2[rr] = momentum * self.vb2[rr] + gb2;
        self.b2[rr] -= lr * self.vb2[rr];
        loss
    }
}

/// Reusable buffers for [`Net::update_with`].
pub struct Scratch {
    hs: Vec<f64>,
    z: Vec<f64>,
    ex: Vec<f64>,
    p: Vec<f64>,
    dz: Vec<f64>,
    in_set: Vec<bool>,
    gw1: Vec<f64>,
    gb1: Vec<f64>,
    gw2: Vec<f64>,
}

impl Scratch {
    /// Empty scratch buffers.
    pub fn new() -> Scratch {
        Scratch {
            hs: Vec::new(),
            z: Vec::new(),
            ex: Vec::new(),
            p: Vec::new(),
            dz: Vec::new(),
            in_set: Vec::new(),
            gw1: Vec::new(),
            gb1: Vec::new(),
            gw2: Vec::new(),
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Scratch::new()
    }
}

/// Train `net` on `samples` by imitation; returns the mean loss per epoch.
pub fn train_into(net: &mut Net, samples: &[Sample], epochs: usize, lr: f64, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed ^ 0x51_7cc1_b727_220a);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut history = Vec::with_capacity(epochs);
    let mut scr = Scratch::new();
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        let mut total = 0.0;
        for &i in &order {
            total += net.update_with(&samples[i], lr, 0.9, &mut scr);
        }
        history.push(total / samples.len().max(1) as f64);
    }
    history
}

/// Initialise and train a fresh network.
pub fn train(
    samples: &[Sample],
    epochs: usize,
    lr: f64,
    seed: u64,
    tied: bool,
) -> (Net, Vec<f64>) {
    let mut net = Net::init(seed, tied);
    let hist = train_into(&mut net, samples, epochs, lr, seed);
    (net, hist)
}

// ---------------------------------------------------------------------------------
// training data (imitation of the exact reference; training splits only)
// ---------------------------------------------------------------------------------

fn algo_collect(orc: &AlgOracle, mut st: AlgState, mut step: usize, out: &mut Vec<Sample>) {
    let inst = &orc.inst;
    for _ in 0..inst.budget + 2 {
        let acc = orc.acceptable(&st);
        if acc.is_empty() {
            return;
        }
        let (vocab, rows) = encode_algo(inst, &st, step);
        let target: Vec<usize> = acc
            .iter()
            .filter_map(|a| vocab.iter().position(|x| x == a))
            .collect();
        if target.is_empty() {
            return;
        }
        let is_stop = acc.iter().any(|a| *a == Action::Stop);
        out.push(Sample {
            domain: Domain::Algo,
            feats: rows,
            target,
        });
        if is_stop {
            return;
        }
        // the deterministic reference step: the acceptable operation with the closest
        // successor
        let mut best = acc[0];
        let mut bd = u32::MAX;
        for &a in &acc {
            if let Ok(ns) = alg::apply(inst, &st, a) {
                let d = orc.dist(&ns);
                if d < bd {
                    bd = d;
                    best = a;
                }
            }
        }
        match alg::apply(inst, &st, best) {
            Ok(ns) => {
                st = ns;
                step += 1;
            }
            Err(_) => return,
        }
    }
}

/// Imitation samples from R2-08 training instances.
pub fn algo_samples(insts: &[AlgInstance], prefixes: usize, seed: u64) -> Vec<Sample> {
    let mut rng = SplitMix64::new(seed);
    let mut out = Vec::new();
    for inst in insts {
        let orc = AlgOracle::build(inst);
        let st0 = alg::initial_state(inst);
        algo_collect(&orc, st0.clone(), 0, &mut out);
        for _ in 0..prefixes {
            let vocab = alg::vocabulary(inst, &st0);
            let legal: Vec<Action> = vocab
                .iter()
                .copied()
                .filter(|a| *a != Action::Stop && alg::is_legal(inst, &st0, *a))
                .collect();
            if legal.is_empty() {
                break;
            }
            let a = legal[rng.below(legal.len())];
            let ns = match alg::apply(inst, &st0, a) {
                Ok(ns) => ns,
                Err(_) => continue,
            };
            if orc.dist(&ns) == alg::INF {
                continue;
            }
            algo_collect(&orc, ns, 1, &mut out);
        }
    }
    out
}

/// Imitation samples from R2-04 training instances (the optimal-rule sets of R2-04).
pub fn proof_samples(insts: &[InstanceP], cap: usize) -> Vec<Sample> {
    let mut out = Vec::new();
    let mut states: Vec<(Seq, Vec<Rule>)> = Vec::new();
    for inst in insts {
        if out.len() >= cap {
            break;
        }
        states.clear();
        proof_learn::states_of(inst, &mut states);
        for (seq, opt) in states.iter() {
            let (cands, rows) = encode_proof(seq, 0, PROOF_BOUND);
            let target: Vec<usize> = opt
                .iter()
                .filter_map(|r| cands.iter().position(|c| c == r))
                .collect();
            if target.is_empty() {
                continue;
            }
            out.push(Sample {
                domain: Domain::Proof,
                feats: rows,
                target,
            });
        }
    }
    out.truncate(cap);
    out
}

/// Imitation samples from R2-03 algebra instances (the optimal-action sets of R2-03).
pub fn algebra_samples(insts: &[InstanceD], cap: usize) -> Vec<Sample> {
    let mut out = Vec::new();
    let mut states: Vec<(StateD, Vec<ActD>)> = Vec::new();
    for inst in insts {
        if out.len() >= cap {
            break;
        }
        states.clear();
        expr_d_learn::states_of(inst, &mut states);
        for (st, opt) in states.iter() {
            let (cands, rows) = encode_algebra(st, 0);
            let target: Vec<usize> = opt
                .iter()
                .filter_map(|a| cands.iter().position(|c| c == a))
                .collect();
            if target.is_empty() {
                continue;
            }
            out.push(Sample {
                domain: Domain::Algebra,
                feats: rows,
                target,
            });
        }
    }
    out.truncate(cap);
    out
}

// ---------------------------------------------------------------------------------
// evaluation (each domain through its own exact checker)
// ---------------------------------------------------------------------------------

/// Measurements of one model on one domain split.
#[derive(Clone, Copy, Debug, Default)]
pub struct DomainMetrics {
    /// Instances evaluated.
    pub n: usize,
    /// Rollouts that completed the task within the step bound.
    pub success: usize,
    /// Completed rollouts accepted by the domain's independent checker.
    pub checker_ok: usize,
    /// Operations attempted.
    pub steps: usize,
    /// Legal operations.
    pub valid_ops: usize,
}

impl DomainMetrics {
    /// Complete-rollout success rate.
    pub fn success_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.success as f64 / self.n as f64
        }
    }
    /// Fraction of attempted operations that were legal.
    pub fn validity(&self) -> f64 {
        if self.steps == 0 {
            0.0
        } else {
            self.valid_ops as f64 / self.steps as f64
        }
    }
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

/// Evaluate an R2-08 policy: rollout + the independent R2-08 trace checker.
pub fn eval_algo_policy<F: FnMut(&AlgInstance, &AlgState, usize) -> Action>(
    insts: &[&AlgInstance],
    mut policy: F,
) -> DomainMetrics {
    let mut m = DomainMetrics::default();
    for inst in insts {
        m.n += 1;
        let mut st = alg::initial_state(inst);
        let mut trace: Vec<Action> = Vec::new();
        let mut stopped = false;
        for step in 0..inst.budget {
            let a = policy(inst, &st, step);
            m.steps += 1;
            if !alg::is_legal(inst, &st, a) {
                break;
            }
            m.valid_ops += 1;
            trace.push(a);
            if a == Action::Stop {
                stopped = true;
                break;
            }
            st = match alg::apply(inst, &st, a) {
                Ok(ns) => ns,
                Err(_) => break,
            };
        }
        let goal = alg::is_goal(inst, &st);
        if stopped && goal {
            m.success += 1;
            if let Ok(rep) = alg_check::check(&alg::serialise_instance(inst), &alg::trace_text(&trace))
            {
                if rep.accepted() {
                    m.checker_ok += 1;
                }
            }
        }
    }
    m
}

/// Evaluate the shared model on R2-08 instances.
pub fn eval_algo(net: &Net, insts: &[&AlgInstance]) -> DomainMetrics {
    eval_algo_policy(insts, |inst, st, step| {
        let (vocab, rows) = encode_algo(inst, st, step);
        if vocab.is_empty() {
            Action::Stop
        } else {
            vocab[net.argmax(Domain::Algo, &rows)]
        }
    })
}

/// Evaluate an R2-04 policy: the R2-04 rollout + the independent proof checker.
pub fn eval_proof_policy<F: FnMut(&Seq) -> Option<Rule>>(
    insts: &[&InstanceP],
    mut policy: F,
) -> DomainMetrics {
    let owned: Vec<InstanceP> = insts.iter().map(|i| (*i).clone()).collect();
    let mm = proof_learn::evaluate(&owned, &mut policy, PROOF_BOUND);
    DomainMetrics {
        n: mm.instances,
        success: mm.completed,
        checker_ok: mm.checker_accepted,
        steps: mm.steps_total,
        valid_ops: mm.steps_total.saturating_sub(mm.invalid_steps),
    }
}

/// Evaluate the shared model on R2-04 instances.
pub fn eval_proof(net: &Net, insts: &[&InstanceP]) -> DomainMetrics {
    eval_proof_policy(insts, |seq| {
        let (cands, rows) = encode_proof(seq, 0, PROOF_BOUND);
        if cands.is_empty() {
            None
        } else {
            Some(cands[net.argmax(Domain::Proof, &rows)].clone())
        }
    })
}

/// Evaluate an R2-03 policy: the R2-03 rollout + the independent derivation checker.
pub fn eval_algebra_policy<F: FnMut(&StateD) -> Option<ActD>>(
    insts: &[&InstanceD],
    mut policy: F,
) -> DomainMetrics {
    let owned: Vec<InstanceD> = insts.iter().map(|i| (*i).clone()).collect();
    let mm = expr_d_learn::evaluate(&owned, &mut policy, ALGEBRA_BOUND);
    DomainMetrics {
        n: mm.instances,
        success: mm.success,
        checker_ok: mm.verified,
        steps: mm.steps_total,
        valid_ops: mm.steps_total.saturating_sub(mm.illegal),
    }
}

/// Evaluate the shared model on R2-03 instances.
pub fn eval_algebra(net: &Net, insts: &[&InstanceD]) -> DomainMetrics {
    eval_algebra_policy(insts, |s| {
        let (cands, rows) = encode_algebra(s, 0);
        if cands.is_empty() {
            None
        } else {
            Some(cands[net.argmax(Domain::Algebra, &rows)].clone())
        }
    })
}
