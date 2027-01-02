//! R2-10 — the integrated composition suite (ICS).
//!
//! One composite task is a small **dependency graph of stages**.  A stage is a bounded
//! problem of an established R2 domain and its exact answer is a small integer.  The
//! answer of a stage *selects* which instance of the next stage is the active one, so a
//! task can only be finished by solving the stages in dependency order and carrying the
//! intermediate answers forward.
//!
//! | kind | capability (R2 milestone) | instance | exact answer |
//! | --- | --- | --- | --- |
//! | `Wm` | working memory (R2-05) | an event stream + one query | the query answer `0..6` |
//! | `Algebra` | mathematical derivation (R2-03) | an equation state | the solution value (integer) |
//! | `Proof` | logic (R2-04) | a sequent | `1` provable / `0` not provable |
//! | `Causal` | causal reasoning (R2-07) | a Boolean SCM + a query | the answer class `0..16` |
//! | `Algo` | algorithmic procedure (R2-08) | a graph instance (`reach`/`shortest`) | the walk length |
//! | `Plan` | planning (R2-02) | a blocks-world state + goal | the plan length |
//! | `Repair` | verification / repair (R2-06) | a derivation trace | earliest invalid step (`n` = valid) |
//!
//! ## Composition semantics
//!
//! A [`Stage`] carries `4^deps.len()` **variants**.  When every dependency `d_j` of the
//! stage has been answered, the active variant is
//!
//! ```text
//! idx = Σ_j class(answer(d_j)) · 4^j ,   class(a) = a mod 4
//! ```
//!
//! A stage with no dependency has exactly one variant (index 0).  The answers are produced
//! by the agent itself: a wrong upstream answer sends the agent down a different branch
//! and the final answer then differs from the reference's.  No oracle answer, no future
//! state and no variant index is part of the observation: [`IcsTask`] holds only the stage
//! instances, and the reference answers live in the separate [`IcsKey`] that only the
//! checker and the metrics ever read.
//!
//! ## The agent's action
//!
//! [`candidates`] enumerates, for every **ready and unfinished** stage, its typed
//! operations in a canonical order; [`apply`] performs one of them on one stage.  The agent
//! therefore has to *select* which sub-problem to advance (there can be several ready
//! stages in a join task) and *which operation* of that sub-problem to use.

use crate::reasoning::rational::Rational;

use super::alg::{self, Action, Instance as AlgInstance, Oracle as AlgOracle, State as AlgState};
use super::alg_learn;
use super::cf::{self, Query, Scm};
use super::cf_gen;
use super::expr_d::{self, ActD, ExprD, StateD};
use super::expr_d_learn;
use super::plan::{self, Act as PlanAct, Goal as PlanGoal, State as PlanState};
use super::plan_gen;
use super::plan_learn;
use super::proof::{self, Rule, Seq};
use super::proof_learn;
use super::rep::{self, Problem, Step};
use super::rep_gen;
use super::wm::{self, Ans, Ev};
use super::wm_gen;

/// Number of stage kinds.
pub const NKIND: usize = 7;
/// Step bound of an algebra stage (the R2-03 bound).
pub const ALGEBRA_BOUND: usize = 12;
/// Step bound of a proof stage (the R2-04 bound).
pub const PROOF_BOUND: usize = 40;
/// Number of dependency classes: `class(a) = a mod NCLASS`.
pub const NCLASS: usize = 4;

/// The seven stage kinds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Kind {
    /// R2-05 working memory.
    Wm = 0,
    /// R2-03 algebraic derivation.
    Algebra = 1,
    /// R2-04 propositional proof / entailment.
    Proof = 2,
    /// R2-07 causal and counterfactual queries.
    Causal = 3,
    /// R2-08 algorithmic procedures.
    Algo = 4,
    /// R2-02 blocks-world planning.
    Plan = 5,
    /// R2-06 verification of a derivation trace.
    Repair = 6,
}

/// All kinds, in report order.
pub const KINDS: [Kind; NKIND] = [
    Kind::Wm,
    Kind::Algebra,
    Kind::Proof,
    Kind::Causal,
    Kind::Algo,
    Kind::Plan,
    Kind::Repair,
];

impl Kind {
    /// The index of the kind (its one-hot slot).
    pub fn id(self) -> usize {
        self as usize
    }
    /// The report name.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Wm => "wm",
            Kind::Algebra => "algebra",
            Kind::Proof => "proof",
            Kind::Causal => "causal",
            Kind::Algo => "algo",
            Kind::Plan => "plan",
            Kind::Repair => "repair",
        }
    }
}

/// A short textual form of a blocks-world action.
pub fn plan_act_text(a: PlanAct) -> String {
    match a {
        PlanAct::PickUp(x) => format!("pickup({x})"),
        PlanAct::PutDown(x) => format!("putdown({x})"),
        PlanAct::Stack(x, y) => format!("stack({x},{y})"),
        PlanAct::Unstack(x, y) => format!("unstack({x},{y})"),
    }
}

/// The dependency class of an exact answer.
pub fn class(a: i64) -> usize {
    a.rem_euclid(NCLASS as i64) as usize
}

// ---------------------------------------------------------------------------------
// instances
// ---------------------------------------------------------------------------------

/// An R2-05 working-memory stage: the stream and the ordinal of the query to answer.
#[derive(Clone)]
pub struct WmInst {
    /// The event sequence.
    pub events: Vec<Ev>,
    /// Ordinal of the query among the stream's queries.
    pub qpos: usize,
}

impl WmInst {
    /// The event index of the query.
    pub fn query_event(&self) -> usize {
        wm::replay(&self.events).1[self.qpos]
    }
}

/// An R2-07 causal stage.
#[derive(Clone)]
pub struct CfInst {
    /// The structural causal model.
    pub scm: Scm,
    /// The query.
    pub query: Query,
}

/// An R2-02 planning stage.
#[derive(Clone)]
pub struct PlanInst {
    /// The initial blocks-world state.
    pub state: PlanState,
    /// The goal.
    pub goal: PlanGoal,
}

/// An R2-06 verification stage: the problem and the trace handed to the agent.
#[derive(Clone)]
pub struct RepInst {
    /// The problem (premises and goal).
    pub problem: Problem,
    /// The trace to verify.
    pub trace: Vec<Step>,
}

/// One stage instance, typed by the kind that owns it.
#[derive(Clone)]
pub enum Inst {
    /// R2-05.
    Wm(WmInst),
    /// R2-03.
    Algebra(StateD),
    /// R2-04: the sequent to decide.
    Proof(Seq),
    /// R2-07.
    Causal(CfInst),
    /// R2-08.
    Algo(AlgInstance),
    /// R2-02.
    Plan(PlanInst),
    /// R2-06.
    Repair(RepInst),
}

impl Inst {
    /// The kind of the instance.
    pub fn kind(&self) -> Kind {
        match self {
            Inst::Wm(_) => Kind::Wm,
            Inst::Algebra(_) => Kind::Algebra,
            Inst::Proof(_) => Kind::Proof,
            Inst::Causal(_) => Kind::Causal,
            Inst::Algo(_) => Kind::Algo,
            Inst::Plan(_) => Kind::Plan,
            Inst::Repair(_) => Kind::Repair,
        }
    }
}

// ---------------------------------------------------------------------------------
// the composite task
// ---------------------------------------------------------------------------------

/// One stage of a composite task.
#[derive(Clone)]
pub struct Stage {
    /// The kind of the stage.
    pub kind: Kind,
    /// Indices of the stages whose answers select this stage's variant (all `< self`).
    pub deps: Vec<usize>,
    /// The `NCLASS^deps.len()` candidate instances; the active one is selected by the
    /// dependency classes.
    pub variants: Vec<Inst>,
}

/// A composite task: the only object the policy ever sees.
#[derive(Clone)]
pub struct IcsTask {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Family name.
    pub family: String,
    /// The stages, in topological order.
    pub stages: Vec<Stage>,
    /// The total step budget of a rollout.
    pub budget: usize,
}

/// The hidden key: the exact reference answer of every stage. Never read by the policy.
#[derive(Clone, Debug)]
pub struct IcsKey {
    /// Reference answer per stage, in stage order.
    pub answers: Vec<i64>,
}

impl IcsTask {
    /// Number of stages.
    pub fn n_stages(&self) -> usize {
        self.stages.len()
    }
    /// The variant index of stage `i` given the answers so far, or `None` when a
    /// dependency is still unanswered.
    ///
    /// `idx = (Σ_j class(answer(d_j)) · (j + 1)) mod 4` — a deterministic function of the
    /// dependency classes, so every dependency of a join stage matters.
    pub fn variant_index(&self, answers: &[Option<i64>], i: usize) -> Option<usize> {
        let st = &self.stages[i];
        let mut idx = 0usize;
        for (j, &d) in st.deps.iter().enumerate() {
            let a = answers[d]?;
            idx += class(a) * (j + 1);
        }
        let idx = idx % NCLASS;
        if idx < st.variants.len() {
            Some(idx)
        } else {
            None
        }
    }
    /// The active instance of stage `i`, or `None` when the stage is not ready.
    pub fn active<'a>(&'a self, answers: &[Option<i64>], i: usize) -> Option<&'a Inst> {
        let idx = self.variant_index(answers, i)?;
        self.stages[i].variants.get(idx)
    }
}

// ---------------------------------------------------------------------------------
// the world
// ---------------------------------------------------------------------------------

/// The state of one stage.
#[derive(Clone, Debug)]
pub enum StageState {
    /// Working memory: the chosen answer.
    Wm(Option<usize>),
    /// Algebra: the current equation state.
    Algebra(StateD),
    /// Proof: the open goals and whether the agent declared the sequent unprovable.
    Proof {
        /// Open goals, depth first.
        frontier: Vec<Seq>,
        /// True once the agent declared the sequent unprovable.
        unprovable: bool,
    },
    /// Causal: the chosen answer class.
    Causal(Option<usize>),
    /// Algo: the current algorithmic state.
    Algo(AlgState),
    /// Plan: the current blocks-world state and the number of actions used.
    Plan {
        /// The blocks-world state.
        state: PlanState,
        /// Actions used so far.
        steps: usize,
    },
    /// Repair: the chosen label (a step index, or the trace length for "valid").
    Repair(Option<usize>),
}

/// The composite world: one state per stage plus the answers produced so far.
#[derive(Clone)]
pub struct World {
    /// The state of each stage (absent until the stage is ready).
    pub states: Vec<Option<StageState>>,
    /// The answer of each finished stage.
    pub answers: Vec<Option<i64>>,
    /// Whether the stage is finished.
    pub done: Vec<bool>,
}

/// One typed operation of the composite interface.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Choose a working-memory answer.
    Wm(Ans),
    /// Apply an algebraic rewrite.
    Algebra(ActD),
    /// Apply a sequent-calculus rule.
    ProofRule(Rule),
    /// Declare the sequent unprovable.
    ProofUnprovable,
    /// Choose a causal answer class.
    Causal(usize),
    /// Apply an algorithmic operation.
    Algo(Action),
    /// Apply a blocks-world action.
    Plan(PlanAct),
    /// Choose a verification label (a step index, or the trace length for "valid").
    Repair(usize),
}

impl Op {
    /// The kind that owns the operation.
    pub fn kind(&self) -> Kind {
        match self {
            Op::Wm(_) => Kind::Wm,
            Op::Algebra(_) => Kind::Algebra,
            Op::ProofRule(_) | Op::ProofUnprovable => Kind::Proof,
            Op::Causal(_) => Kind::Causal,
            Op::Algo(_) => Kind::Algo,
            Op::Plan(_) => Kind::Plan,
            Op::Repair(_) => Kind::Repair,
        }
    }
    /// A short textual form for the trace records.
    pub fn text(&self) -> String {
        match self {
            Op::Wm(a) => format!("wm:{}", wm::ans_text(*a)),
            Op::Algebra(a) => format!("algebra:{}", a.text()),
            Op::ProofRule(r) => format!("proof:{}", r.to_text()),
            Op::ProofUnprovable => "proof:unprovable".to_string(),
            Op::Causal(c) => format!("causal:{c}"),
            Op::Algo(a) => format!("algo:{}", a.text()),
            Op::Plan(a) => format!("plan:{}", plan_act_text(*a)),
            Op::Repair(i) => format!("repair:step{i}"),
        }
    }
    /// The operation-kind index used by the common feature block.
    pub fn op_kind(&self) -> usize {
        match self {
            Op::Wm(_) => 0,
            Op::Algebra(a) => 1 + a.kind(),
            Op::ProofRule(r) => 12 + r.kind(),
            Op::ProofUnprovable => 26,
            Op::Causal(_) => 27,
            Op::Algo(a) => match a {
                Action::Goto(_) => 28,
                Action::Rewrite(..) => 29,
                Action::Assign(..) => 30,
                Action::Stop => 31,
            },
            Op::Plan(a) => 32 + a.kind() as usize,
            Op::Repair(_) => 36,
        }
    }
}

/// The initial world: every root stage is initialised, the others wait.
pub fn init(task: &IcsTask) -> World {
    let n = task.stages.len();
    let answers = vec![None; n];
    let mut states: Vec<Option<StageState>> = vec![None; n];
    for i in 0..n {
        if task.stages[i].deps.is_empty() {
            if let Some(inst) = task.active(&answers, i) {
                states[i] = Some(initial_state(inst));
            }
        }
    }
    let mut w = World {
        states,
        answers,
        done: vec![false; n],
    };
    ensure_ready(task, &mut w);
    w
}

/// Initialise the state of every stage whose dependencies are now answered.
pub fn ensure_ready(task: &IcsTask, w: &mut World) {
    let answers = w.answers.clone();
    for i in 0..task.stages.len() {
        if w.done[i] || w.states[i].is_some() {
            continue;
        }
        if task.stages[i].deps.iter().all(|&d| answers[d].is_some()) {
            if let Some(inst) = task.active(&answers, i) {
                w.states[i] = Some(initial_state(inst));
            }
        }
    }
}

/// The initial state of one stage instance.
pub fn initial_state(inst: &Inst) -> StageState {
    match inst {
        Inst::Wm(_) => StageState::Wm(None),
        Inst::Algebra(s) => StageState::Algebra(s.clone()),
        Inst::Proof(s) => StageState::Proof {
            frontier: vec![s.clone()],
            unprovable: false,
        },
        Inst::Causal(_) => StageState::Causal(None),
        Inst::Algo(i) => StageState::Algo(alg::initial_state(i)),
        Inst::Plan(p) => StageState::Plan {
            state: p.state.clone(),
            steps: 0,
        },
        Inst::Repair(_) => StageState::Repair(None),
    }
}

/// Whether the goal of a stage state is reached (the state is finished).
pub fn stage_goal_reached(st: &StageState) -> bool {
    match st {
        StageState::Wm(a) | StageState::Causal(a) | StageState::Repair(a) => a.is_some(),
        StageState::Algebra(s) => expr_d::is_solved(s),
        StageState::Proof { frontier, unprovable } => *unprovable || frontier.is_empty(),
        StageState::Algo(_) => false,
        StageState::Plan { .. } => false,
    }
}

/// A ready stage: all dependencies answered and the stage not finished.
fn is_ready(task: &IcsTask, w: &World, i: usize) -> bool {
    if w.done[i] {
        return false;
    }
    task.stages[i].deps.iter().all(|&d| w.answers[d].is_some())
}

/// The number of ready, unfinished stages.
pub fn ready_count(task: &IcsTask, w: &World) -> usize {
    (0..task.stages.len())
        .filter(|&i| is_ready(task, w, i))
        .count()
}

/// Whether every stage is finished.
pub fn finished(task: &IcsTask, w: &World) -> bool {
    (0..task.stages.len()).all(|i| w.done[i])
}

// ---------------------------------------------------------------------------------
// stage transitions
// ---------------------------------------------------------------------------------

/// The candidate operations of one stage, in the domain's canonical order.
pub fn stage_ops(kind: Kind, inst: &Inst, st: &StageState) -> Vec<Op> {
    match (kind, inst, st) {
        (Kind::Wm, _, StageState::Wm(None)) => (0..wm::N_ANS).map(Op::Wm).collect(),
        (Kind::Causal, _, StageState::Causal(None)) => (0..cf::N_ANS).map(Op::Causal).collect(),
        (Kind::Repair, Inst::Repair(r), StageState::Repair(None)) => {
            (0..=r.trace.len()).map(Op::Repair).collect()
        }
        (Kind::Algebra, _, StageState::Algebra(s)) => {
            expr_d_learn::legal(s).into_iter().map(Op::Algebra).collect()
        }
        (Kind::Proof, _, StageState::Proof { frontier, .. }) => {
            let seq = match frontier.first() {
                Some(s) => s,
                None => return Vec::new(),
            };
            let mut v: Vec<Op> = proof_learn::candidates(seq)
                .into_iter()
                .map(Op::ProofRule)
                .collect();
            v.push(Op::ProofUnprovable);
            v
        }
        (Kind::Algo, Inst::Algo(i), StageState::Algo(s)) => alg::vocabulary(i, s)
            .into_iter()
            .map(Op::Algo)
            .collect(),
        (Kind::Plan, Inst::Plan(p), StageState::Plan { state, .. }) => plan::candidates(state)
            .into_iter()
            .map(Op::Plan)
            .collect(),
        _ => Vec::new(),
    }
}

/// Apply one operation to one stage. Returns the new world and whether the stage finished.
pub fn apply(task: &IcsTask, w: &World, stage: usize, op: &Op) -> Result<World, String> {
    if stage >= task.stages.len() {
        return Err("no such stage".to_string());
    }
    if !is_ready(task, w, stage) {
        return Err("the stage is not ready".to_string());
    }
    let inst = match task.active(&w.answers, stage) {
        Some(i) => i,
        None => return Err("the stage has no active instance".to_string()),
    };
    let st = match &w.states[stage] {
        Some(s) => s.clone(),
        None => return Err("the stage has no state".to_string()),
    };
    if op.kind() != task.stages[stage].kind {
        return Err(format!(
            "operation {:?} does not belong to a {} stage",
            op.kind(),
            task.stages[stage].kind.name()
        ));
    }
    let mut next = w.clone();
    match (inst, &st, op) {
        (Inst::Wm(wi), StageState::Wm(None), Op::Wm(a)) => {
            if *a >= wm::N_ANS {
                return Err("answer out of range".to_string());
            }
            next.states[stage] = Some(StageState::Wm(Some(*a)));
            next.answers[stage] = Some(*a as i64);
            next.done[stage] = true;
            let _ = wi;
        }
        (Inst::Causal(ci), StageState::Causal(None), Op::Causal(c)) => {
            if *c >= cf::N_ANS {
                return Err("answer class out of range".to_string());
            }
            next.states[stage] = Some(StageState::Causal(Some(*c)));
            next.answers[stage] = Some(*c as i64);
            next.done[stage] = true;
            let _ = ci;
        }
        (Inst::Repair(ri), StageState::Repair(None), Op::Repair(i)) => {
            if *i > ri.trace.len() {
                return Err("label out of range".to_string());
            }
            next.states[stage] = Some(StageState::Repair(Some(*i)));
            next.answers[stage] = Some(*i as i64);
            next.done[stage] = true;
        }
        (_, StageState::Algebra(s), Op::Algebra(a)) => {
            if !expr_d::is_legal(s, a) {
                return Err("illegal algebra rewrite".to_string());
            }
            let ns = expr_d::apply(s, a).map_err(|e| format!("{e}"))?;
            let solved = expr_d::is_solved(&ns);
            next.states[stage] = Some(StageState::Algebra(ns.clone()));
            if solved {
                let v = solved_value(&ns)?;
                next.answers[stage] = Some(v);
                next.done[stage] = true;
            }
        }
        (_, StageState::Proof { frontier, .. }, Op::ProofRule(r)) => {
            let first = match frontier.first() {
                Some(s) => s.clone(),
                None => return Err("no open goal".to_string()),
            };
            if !proof::is_legal(&first, r) {
                return Err("the rule is not legal in the active goal".to_string());
            }
            let mut nf = proof::apply_rule(&first, r)?;
            nf.extend_from_slice(&frontier[1..]);
            let done = nf.is_empty();
            next.states[stage] = Some(StageState::Proof {
                frontier: nf,
                unprovable: false,
            });
            if done {
                next.answers[stage] = Some(1);
                next.done[stage] = true;
            }
        }
        (_, StageState::Proof { frontier, .. }, Op::ProofUnprovable) => {
            if frontier.is_empty() {
                return Err("the proof is already closed".to_string());
            }
            next.states[stage] = Some(StageState::Proof {
                frontier: Vec::new(),
                unprovable: true,
            });
            next.answers[stage] = Some(0);
            next.done[stage] = true;
        }
        (Inst::Algo(i), StageState::Algo(s), Op::Algo(a)) => {
            if !alg::is_legal(i, s, *a) {
                return Err("illegal algorithm operation".to_string());
            }
            let ns = alg::apply(i, s, *a)?;
            let done = *a == Action::Stop;
            let answer = walk_len(&ns);
            next.states[stage] = Some(StageState::Algo(ns));
            if done {
                next.answers[stage] = Some(answer);
                next.done[stage] = true;
            }
        }
        (Inst::Plan(p), StageState::Plan { state, steps }, Op::Plan(a)) => {
            if !plan::is_legal(state, a) {
                return Err("illegal blocks-world action".to_string());
            }
            let ns = plan::apply(state, a).ok_or_else(|| "the action is not applicable".to_string())?;
            let steps = steps + 1;
            let done = p.goal.holds(&ns);
            next.states[stage] = Some(StageState::Plan {
                state: ns,
                steps,
            });
            if done {
                next.answers[stage] = Some(steps as i64);
                next.done[stage] = true;
            }
        }
        _ => return Err("the operation does not fit the stage state".to_string()),
    }
    ensure_ready(task, &mut next);
    Ok(next)
}

/// The solution value of a solved algebra state (`var = const`), as an integer.
pub fn solved_value(s: &StateD) -> Result<i64, String> {
    match (&s.lhs, &s.rhs) {
        (ExprD::Var(v), ExprD::Const(c)) if *v == s.var => c
            .as_int()
            .map_err(|_| "the solution is not an integer".to_string()),
        _ => Err("the state is not in solved form".to_string()),
    }
}

/// The walk length of a graph state (number of edges walked).
pub fn walk_len(s: &AlgState) -> i64 {
    match s {
        AlgState::Graph(g) => g.path.len().saturating_sub(1) as i64,
        _ => 0,
    }
}

// ---------------------------------------------------------------------------------
// the exact reference answers
// ---------------------------------------------------------------------------------

/// The exact answer of a stage instance, from the domain's own reference. Never called
/// on the policy path.
pub fn reference_answer(inst: &Inst) -> Option<i64> {
    match inst {
        Inst::Wm(w) => {
            let (answers, _) = wm::replay(&w.events);
            answers.get(w.qpos).map(|a| *a as i64)
        }
        Inst::Algebra(s) => algebra_solution(s),
        Inst::Proof(s) => Some(if proof::entails(s) { 1 } else { 0 }),
        Inst::Causal(c) => cf::evaluate(&c.scm, &c.query)
            .and_then(|a| a.class())
            .map(|k| k as i64),
        Inst::Algo(i) => {
            let o = AlgOracle::build(i);
            let d = o.dist(&alg::initial_state(i));
            Some(if d == alg::INF { -1 } else { d as i64 })
        }
        Inst::Plan(p) => plan::bfs(&p.state, &p.goal, plan_gen::BOUND)
            .map(|(d, _)| d as i64)
            .or(Some(-1)),
        Inst::Repair(r) => Some(match rep::replay(&r.problem, &r.trace) {
            Ok(()) => r.trace.len() as i64,
            Err((i, _)) => i as i64,
        }),
    }
}

/// The exact solution value of an equation state (the affine difference is solved in
/// exact rational arithmetic). `None` when the state has more than one variable or the
/// solution is not an integer.
pub fn algebra_solution(s: &StateD) -> Option<i64> {
    let (terms, c0) = expr_d::diff(s).ok()?;
    let mut coef: Option<Rational> = None;
    for (v, c) in terms.iter() {
        if c.num() == 0 {
            continue;
        }
        if *v != s.var {
            return None;
        }
        coef = Some(*c);
    }
    let cv = coef?;
    let x = Rational::from_int(0).sub(c0).ok()?.div(cv).ok()?;
    x.as_int().ok()
}

// ---------------------------------------------------------------------------------
// the exact reference policy
// ---------------------------------------------------------------------------------

/// The lowest-index ready stage.
pub fn first_ready(task: &IcsTask, w: &World) -> Option<usize> {
    (0..task.stages.len()).find(|&i| is_ready(task, w, i))
}

/// The exact reference operation for a ready stage.
pub fn reference_op(task: &IcsTask, w: &World, stage: usize) -> Option<Op> {
    let inst = task.active(&w.answers, stage)?;
    let st = w.states[stage].as_ref()?;
    match (inst, st) {
        (Inst::Wm(wi), StageState::Wm(None)) => {
            let (answers, _) = wm::replay(&wi.events);
            answers.get(wi.qpos).map(|a| Op::Wm(*a))
        }
        (Inst::Causal(c), StageState::Causal(None)) => cf::evaluate(&c.scm, &c.query)
            .and_then(|a| a.class())
            .map(Op::Causal),
        (Inst::Repair(r), StageState::Repair(None)) => {
            Some(Op::Repair(match rep::replay(&r.problem, &r.trace) {
                Ok(()) => r.trace.len(),
                Err((i, _)) => i,
            }))
        }
        (_, StageState::Algebra(s)) => algebra_reference(s).map(Op::Algebra),
        (Inst::Proof(seq), StageState::Proof { frontier, .. }) => {
            let cur = match frontier.first() {
                Some(s) => s,
                None => return None,
            };
            let _ = seq;
            match proof::dist(cur) {
                Some(d) => proof::optimal_rules(cur, d).into_iter().next().map(Op::ProofRule),
                None => Some(Op::ProofUnprovable),
            }
        }
        (Inst::Algo(i), StageState::Algo(s)) => {
            let o = AlgOracle::build(i);
            o.acceptable(s).into_iter().next().map(Op::Algo)
        }
        (Inst::Plan(p), StageState::Plan { state, .. }) => {
            plan::bfs_plan(state, &p.goal, plan_gen::BOUND)
                .and_then(|plan| plan.into_iter().next())
                .map(Op::Plan)
        }
        _ => None,
    }
}

/// The R2-03 reference action for an equation state, memoised by the state text.
///
/// The reference is the R2-03 oracle (`expr_d::oracle` + `optimal_actions`); building
/// that oracle once per state is expensive, and the states of a derivation are visited
/// in sequence, so the first call for a state also records the action of every state on
/// its optimal derivation. The returned action is exactly the R2-03 reference's.
pub fn algebra_reference(s: &StateD) -> Option<ActD> {
    use std::cell::RefCell;
    use std::collections::HashMap;
    thread_local! {
        static CACHE: RefCell<HashMap<String, ActD>> = RefCell::new(HashMap::new());
    }
    // A state whose affine difference has no term in the solved variable is either
    // unsolvable (0 = c) or underdetermined (0 = 0). Every rewrite preserves the affine
    // difference up to a nonzero factor, so no solved form `x = const` is reachable and
    // the oracle would exhaust its search and return None. Skipping the search is
    // therefore the same answer, without the 7-10 s of search it costs.
    if let Ok((terms, _)) = expr_d::diff(s) {
        let has_var = terms.iter().any(|(v, c)| *v == s.var && c.num() != 0);
        if !has_var {
            return None;
        }
    }
    let key = s.to_text();
    if let Some(a) = CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Some(a);
    }
    let o = expr_d::oracle(s)?;
    let plan = expr_d::oracle_plan(&o, s)?;
    let mut cur = s.clone();
    for a in plan.iter() {
        CACHE.with(|c| c.borrow_mut().insert(cur.to_text(), a.clone()));
        cur = expr_d::apply(&cur, a).ok()?;
    }
    CACHE.with(|c| c.borrow().get(&key).cloned())
}

/// The acceptable operation set of a ready stage: the domain's own set-valued target.
pub fn acceptable_ops(task: &IcsTask, w: &World, stage: usize) -> Vec<Op> {
    let inst = match task.active(&w.answers, stage) {
        Some(i) => i,
        None => return Vec::new(),
    };
    let st = match &w.states[stage] {
        Some(s) => s,
        None => return Vec::new(),
    };
    match (inst, st) {
        (Inst::Wm(wi), StageState::Wm(None)) => {
            let (answers, _) = wm::replay(&wi.events);
            answers.get(wi.qpos).map(|a| vec![Op::Wm(*a)]).unwrap_or_default()
        }
        (Inst::Causal(c), StageState::Causal(None)) => cf::evaluate(&c.scm, &c.query)
            .and_then(|a| a.class())
            .map(|k| vec![Op::Causal(k)])
            .unwrap_or_default(),
        (Inst::Repair(r), StageState::Repair(None)) => {
            vec![Op::Repair(match rep::replay(&r.problem, &r.trace) {
                Ok(()) => r.trace.len(),
                Err((i, _)) => i,
            })]
        }
        (_, StageState::Algebra(s)) => match expr_d::oracle(s) {
            Some(o) => expr_d::optimal_actions(&o, s).into_iter().map(Op::Algebra).collect(),
            None => Vec::new(),
        },
        (_, StageState::Proof { frontier, .. }) => {
            let cur = match frontier.first() {
                Some(s) => s,
                None => return Vec::new(),
            };
            match proof::dist(cur) {
                Some(d) => proof::optimal_rules(cur, d).into_iter().map(Op::ProofRule).collect(),
                None => vec![Op::ProofUnprovable],
            }
        }
        (Inst::Algo(i), StageState::Algo(s)) => {
            let o = AlgOracle::build(i);
            o.acceptable(s).into_iter().map(Op::Algo).collect()
        }
        (Inst::Plan(p), StageState::Plan { state, .. }) => {
            plan::bfs_plan(state, &p.goal, plan_gen::BOUND)
                .and_then(|plan| plan.into_iter().next())
                .map(|a| vec![Op::Plan(a)])
                .unwrap_or_default()
        }
        _ => Vec::new(),
    }
}

// ---------------------------------------------------------------------------------
// candidate enumeration with the common feature vector
// ---------------------------------------------------------------------------------

/// Number of slots of the common typed block.
pub const D_COMMON: usize = 10;
/// Number of slots of the domain block.
pub const D_BLOCK: usize = 45;
/// Number of slots of the task block.
pub const D_TASK: usize = 8;
/// Width of the common candidate feature vector.
pub const D_IN: usize = NKIND + D_COMMON + D_BLOCK + D_TASK;
/// Hidden width of the integrated model.
pub const D_H: usize = 48;

/// One candidate: a typed operation on one stage, with its common feature vector.
#[derive(Clone, Debug)]
pub struct Cand {
    /// The stage the candidate belongs to.
    pub stage: usize,
    /// The operation.
    pub op: Op,
    /// The common block of the candidate (also mirrored inside `feat`).
    pub info: CandInfo,
    /// The common feature vector (width [`D_IN`]).
    pub feat: Vec<f64>,
}

/// One candidate without its feature vector (the common block).
#[derive(Clone, Debug)]
pub struct CandInfo {
    /// Position in the stage's canonical candidate order.
    pub index: usize,
    /// Number of candidates of the stage.
    pub count: usize,
    /// Whether the operation is legal.
    pub legal: bool,
    /// Whether the operation leaves the state unchanged.
    pub no_op: bool,
    /// Whether the operation finishes the stage.
    pub closes: bool,
    /// Whether the operation is the terminal `stop`.
    pub stop: bool,
    /// A state-size measure of the stage.
    pub size: usize,
}

/// The common block of one candidate of one stage.
pub fn cand_info(task: &IcsTask, w: &World, stage: usize, ops: &[Op]) -> Vec<CandInfo> {
    let inst = task.active(&w.answers, stage);
    let st = match &w.states[stage] {
        Some(s) => s,
        None => return Vec::new(),
    };
    let n = ops.len();
    let mut out = Vec::with_capacity(n);
    for (i, op) in ops.iter().enumerate() {
        let mut legal = true;
        let mut no_op = false;
        let mut closes = false;
        let mut size = 0usize;
        match (inst, st, op) {
            (Some(Inst::Algo(ii)), StageState::Algo(s), Op::Algo(a)) => {
                legal = alg::is_legal(ii, s, *a);
                size = alg::size_of(ii);
                if legal {
                    if let Ok(ns) = alg::apply(ii, s, *a) {
                        no_op = ns == *s;
                        closes = alg::is_goal(ii, &ns);
                    }
                }
            }
            (Some(Inst::Plan(p)), StageState::Plan { state, .. }, Op::Plan(a)) => {
                legal = plan::is_legal(state, a);
                size = state.n as usize;
                if legal {
                    if let Some(ns) = plan::apply(state, a) {
                        no_op = ns == *state;
                        closes = p.goal.holds(&ns);
                    }
                }
            }
            (Some(Inst::Proof(seq)), StageState::Proof { frontier, .. }, Op::ProofRule(r)) => {
                legal = frontier
                    .first()
                    .map(|s| proof::is_legal(s, r))
                    .unwrap_or(false);
                size = seq.goal.size() + seq.ctx.len();
                if legal {
                    if let Some(cur) = frontier.first() {
                        closes = proof::subgoal_count(cur, r) == 0;
                    }
                }
            }
            (Some(Inst::Proof(seq)), StageState::Proof { frontier, .. }, Op::ProofUnprovable) => {
                legal = !frontier.is_empty();
                size = seq.goal.size() + seq.ctx.len();
            }
            (Some(Inst::Algebra(_)), StageState::Algebra(s), Op::Algebra(a)) => {
                legal = expr_d::is_legal(s, a);
                size = s.size();
                if legal {
                    if let Ok(ns) = expr_d::apply(s, a) {
                        no_op = ns.to_text() == s.to_text();
                        closes = expr_d::is_solved(&ns);
                    }
                }
            }
            (Some(Inst::Wm(wi)), StageState::Wm(_), Op::Wm(_)) => {
                legal = true;
                size = wi.events.len();
            }
            (Some(Inst::Causal(c)), StageState::Causal(_), Op::Causal(_)) => {
                legal = true;
                size = c.scm.n();
            }
            (Some(Inst::Repair(r)), StageState::Repair(_), Op::Repair(_)) => {
                legal = true;
                size = r.trace.len();
            }
            _ => {
                legal = false;
            }
        }
        out.push(CandInfo {
            index: i,
            count: n,
            legal,
            no_op,
            closes,
            stop: matches!(op, Op::Algo(Action::Stop)),
            size,
        });
    }
    out
}

/// The domain block (45 slots) of one candidate.
pub fn domain_block(
    task: &IcsTask,
    w: &World,
    stage: usize,
    op: &Op,
    step: usize,
    frac: f64,
) -> Vec<f64> {
    let mut b = vec![0.0f64; D_BLOCK];
    let inst = match task.active(&w.answers, stage) {
        Some(i) => i,
        None => return b,
    };
    let st = match &w.states[stage] {
        Some(s) => s,
        None => return b,
    };
    let put = |b: &mut Vec<f64>, v: &[f64]| {
        for (i, x) in v.iter().take(D_BLOCK).enumerate() {
            b[i] = *x;
        }
    };
    match (inst, st, op) {
        (Inst::Algo(i), StageState::Algo(s), Op::Algo(a)) => {
            put(&mut b, &alg_learn::features(i, s, frac, *a));
        }
        (Inst::Proof(seq), StageState::Proof { frontier, .. }, Op::ProofRule(r)) => {
            let cur = frontier.first().unwrap_or(seq);
            let n = proof_learn::candidates(cur).len().max(1);
            put(&mut b, &proof_learn::features(cur, r, n));
        }
        (_, StageState::Algebra(s), Op::Algebra(a)) => {
            put(&mut b, &expr_d_learn::features(s, a));
        }
        (Inst::Plan(p), StageState::Plan { state, .. }, Op::Plan(a)) => {
            put(&mut b, &plan_learn::features(state, &p.goal, a));
        }
        (Inst::Wm(wi), _, Op::Wm(a)) => {
            b[*a % D_BLOCK] = 1.0;
            b[16] = wi.qpos as f64 / 4.0;
            b[17] = wi.events.len() as f64 / 32.0;
            b[18] = frac;
        }
        (Inst::Causal(c), _, Op::Causal(k)) => {
            b[c.query.kind.id()] = 1.0;
            b[4 + (*k % 16)] = 1.0;
            b[20] = c.query.target as f64 / 8.0;
            b[21] = c.query.evidence.len() as f64 / 8.0;
            b[22] = if c.query.do_var.is_some() { 1.0 } else { 0.0 };
            b[23] = c.scm.n() as f64 / 8.0;
            b[24] = c.scm.edges() as f64 / 8.0;
            b[25] = frac;
        }
        (Inst::Repair(r), _, Op::Repair(i)) => {
            b[(*i).min(D_BLOCK - 1)] = 1.0;
            b[30] = r.trace.len() as f64 / 16.0;
            b[31] = if *i == r.trace.len() { 1.0 } else { 0.0 };
            b[32] = frac;
        }
        _ => {
            let _ = step;
        }
    }
    b
}

/// Enumerate every candidate of every ready stage with its feature vector.
pub fn candidates(task: &IcsTask, w: &World, step: usize, budget: usize) -> Vec<Cand> {
    let n_ready = ready_count(task, w).max(1);
    let solved = (0..task.stages.len()).filter(|&i| w.done[i]).count();
    let frac = step as f64 / budget.max(1) as f64;
    let mut out: Vec<Cand> = Vec::new();
    let mut ridx = 0usize;
    for i in 0..task.stages.len() {
        if !is_ready(task, w, i) {
            continue;
        }
        let inst = match task.active(&w.answers, i) {
            Some(x) => x,
            None => continue,
        };
        let st = match &w.states[i] {
            Some(s) => s,
            None => continue,
        };
        let kind = task.stages[i].kind;
        let ops = stage_ops(kind, inst, st);
        let infos = cand_info(task, w, i, &ops);
        let solved_here = stage_goal_reached(st);
        for (op, info) in ops.iter().zip(infos.iter()) {
            let mut v = vec![0.0f64; D_IN];
            v[kind.id()] = 1.0;
            let c = NKIND;
            v[c] = info.legal as u8 as f64;
            v[c + 1] = info.count as f64 / 32.0;
            v[c + 2] = frac;
            v[c + 3] = info.no_op as u8 as f64;
            v[c + 4] = info.closes as u8 as f64;
            v[c + 5] = solved_here as u8 as f64;
            v[c + 6] = info.size as f64 / 32.0;
            v[c + 7] = if info.count > 0 {
                info.index as f64 / info.count as f64
            } else {
                0.0
            };
            v[c + 8] = op.op_kind() as f64 / 32.0;
            v[c + 9] = info.stop as u8 as f64;
            let blk = domain_block(task, w, i, op, step, frac);
            for (k, x) in blk.iter().enumerate() {
                v[NKIND + D_COMMON + k] = *x;
            }
            let t = NKIND + D_COMMON + D_BLOCK;
            v[t] = n_ready as f64 / NKIND as f64;
            v[t + 1] = ridx as f64 / NKIND as f64;
            v[t + 2] = i as f64 / NKIND as f64;
            v[t + 3] = task.stages.len() as f64 / NKIND as f64;
            v[t + 4] = solved as f64 / NKIND as f64;
            v[t + 5] = task.stages[i].deps.len() as f64 / NKIND as f64;
            v[t + 6] = if task.stages[i].deps.is_empty() { 1.0 } else { 0.0 };
            v[t + 7] = frac;
            out.push(Cand {
                stage: i,
                op: op.clone(),
                info: info.clone(),
                feat: v,
            });
        }
        ridx += 1;
    }
    out
}

/// The exact reference solution of a task: the list of `(stage, op)` pairs.
pub fn reference_plan(task: &IcsTask) -> Vec<(usize, Op)> {
    let mut w = init(task);
    let mut out = Vec::new();
    for _ in 0..task.budget * 4 + 64 {
        if finished(task, &w) {
            break;
        }
        let i = match first_ready(task, &w) {
            Some(i) => i,
            None => break,
        };
        let op = match reference_op(task, &w, i) {
            Some(o) => o,
            None => break,
        };
        match apply(task, &w, i, &op) {
            Ok(nw) => {
                w = nw;
                out.push((i, op));
            }
            Err(_) => break,
        }
    }
    out
}

/// The exact reference answers of a task (computed from the reference plan).
pub fn reference_key(task: &IcsTask) -> IcsKey {
    let mut w = init(task);
    for _ in 0..task.budget * 4 + 64 {
        if finished(task, &w) {
            break;
        }
        let i = match first_ready(task, &w) {
            Some(i) => i,
            None => break,
        };
        let op = match reference_op(task, &w, i) {
            Some(o) => o,
            None => break,
        };
        match apply(task, &w, i, &op) {
            Ok(nw) => w = nw,
            Err(_) => break,
        }
    }
    let answers = w
        .answers
        .iter()
        .map(|a| a.unwrap_or(i64::MIN))
        .collect::<Vec<i64>>();
    IcsKey { answers }
}

/// True when the stage kind's instances can carry a dependency class.
pub fn stage_answer_ok(inst: &Inst) -> bool {
    reference_answer(inst).is_some()
}

/// A deterministic textual fingerprint of a task (used for the leakage audit).
pub fn fingerprint(task: &IcsTask) -> String {
    let mut s = String::new();
    s.push_str(&task.family);
    s.push('|');
    for st in task.stages.iter() {
        s.push_str(st.kind.name());
        s.push('[');
        for d in st.deps.iter() {
            s.push_str(&d.to_string());
            s.push(',');
        }
        s.push(']');
        s.push_str(&format!("v{};", st.variants.len()));
    }
    format!("{:016x}", alg::fnv1a(&s))
}

/// Unused import guard: keeps `cf_gen` / `plan_gen` / `rep_gen` / `wm_gen` reachable for
/// the generator module through this one.
pub fn _generator_anchor() {
    let _ = cf_gen::SPLITS.len();
    let _ = rep_gen::SPLITS.len();
    let _ = wm_gen::SIZES_W.len();
    let _ = plan_gen::BOUND;
}
