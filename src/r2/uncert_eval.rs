//! R2-12 — rollouts with confidence, decision wrappers, metrics, calibration.
//!
//! The base model is the strongest R2-11 system (`r209_hybrid`: the R2-09 shared network
//! on the algebra / proof stages and the hand-written heuristic elsewhere). Its rollout
//! runs on the single-stage ICS task of a benchmark task and produces
//!
//! * the final answer (the stage's answer, when the stage closed within the bound), and
//! * a **confidence**: the geometric mean over the rollout's steps of the per-step choice
//!   probability. A step chosen by the shared network uses the softmax probability of the
//!   chosen candidate over that domain's candidate set; a step chosen by the heuristic
//!   uses the uniform value `1 / (number of candidates of the stage)` because the
//!   heuristic has no probabilistic output. This is the "raw" confidence; nothing is
//!   learned and nothing is calibrated.
//!
//! A **decision wrapper** turns `(answer, confidence)` into a [`Decision`]:
//! `Answer(v)`, `AnswerSet(V)` or `Abstain(reason)`.

use super::ics::{self, Cand, IcsTask, Inst, StageState, World};
use super::ics_learn;
use super::transfer::{self, Net as R209Net};
use super::uncert::{goal_cycle, has_zero_division, rep_wellformed, Domain, Status, ULabel, UTask};
use super::uncert_check::{self, Decision, Reason};

// ---------------------------------------------------------------------------------
// structural (syntactic) defect checks — inference-time, no labels, no oracle
// ---------------------------------------------------------------------------------

/// Shallow structural defects of an input, computed from the instance text alone.
#[derive(Clone, Copy, Debug, Default)]
pub struct Defects {
    /// The input is syntactically malformed.
    pub malformed: bool,
    /// The input is well formed but structurally impossible (a cyclic goal).
    pub impossible: bool,
}

/// The structural defect check of a task (syntactic, no labels).
pub fn defects(task: &UTask) -> Defects {
    match (task.domain, &task.inst) {
        (Domain::Algebra, Inst::Algebra(s)) => Defects {
            malformed: has_zero_division(&s.lhs) || has_zero_division(&s.rhs),
            impossible: false,
        },
        (Domain::Plan, Inst::Plan(p)) => {
            let n = p.state.n;
            let bad = p
                .goal
                .pairs
                .iter()
                .any(|(x, y)| *x >= n || (*y != -1 && (*y < 0 || *y >= n as i64)) || *y == *x as i64);
            Defects {
                malformed: bad,
                impossible: !bad && goal_cycle(&p.goal),
            }
        }
        (Domain::Proof, _) => Defects::default(),
        (Domain::Repair, Inst::Repair(r)) => Defects {
            malformed: !rep_wellformed(&r.problem, &r.trace),
            impossible: false,
        },
        _ => Defects::default(),
    }
}

// ---------------------------------------------------------------------------------
// rollout with confidence
// ---------------------------------------------------------------------------------

/// The result of one rollout.
#[derive(Clone, Debug)]
pub struct Rollout {
    /// The final answer of the stage, when the stage closed within the bound.
    pub answer: Option<i64>,
    /// Operations applied.
    pub steps: usize,
    /// The geometric mean of the per-step choice probabilities (0 when no step ran).
    pub conf: f64,
    /// The mean of the per-step choice probabilities.
    pub mean_conf: f64,
    /// The minimum per-step choice probability.
    pub min_conf: f64,
    /// Number of candidates at the first step.
    pub first_cands: usize,
    /// Whether the stage closed.
    pub finished: bool,
}

/// Run one rollout; the policy returns `(candidate index, per-step confidence)`.
pub fn rollout<F: FnMut(&IcsTask, &World, &[Cand], usize) -> (usize, f64)>(
    task: &IcsTask,
    mut policy: F,
) -> Rollout {
    let mut w = ics::init(task);
    let mut confs: Vec<f64> = Vec::new();
    let mut steps = 0usize;
    let mut first_cands = 0usize;
    for step in 0..task.budget {
        if ics::finished(task, &w) {
            break;
        }
        let cands = ics::candidates(task, &w, step, task.budget);
        if cands.is_empty() {
            break;
        }
        if step == 0 {
            first_cands = cands.len();
        }
        let (pick, cf) = policy(task, &w, &cands, step);
        let pick = pick.min(cands.len() - 1);
        confs.push(cf.clamp(1e-6, 1.0));
        let c = &cands[pick];
        match ics::apply(task, &w, c.stage, &c.op) {
            Ok(nw) => {
                w = nw;
                steps += 1;
            }
            Err(_) => break,
        }
    }
    let finished = w.done.first().copied().unwrap_or(false);
    let answer = if finished { w.answers[0] } else { None };
    let (geo, mean, min) = if confs.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        let ln: f64 = confs.iter().map(|c| c.ln()).sum::<f64>() / confs.len() as f64;
        let mean = confs.iter().sum::<f64>() / confs.len() as f64;
        let min = confs.iter().cloned().fold(f64::INFINITY, f64::min);
        (ln.exp(), mean, min)
    };
    Rollout {
        answer,
        steps,
        conf: geo,
        mean_conf: mean,
        min_conf: min,
        first_cands,
        finished,
    }
}

/// The rollout of the exact domain reference: like [`rollout`], but the reference's
/// "no action exists" ends the rollout instead of continuing with an arbitrary candidate.
/// This is the ceiling system of the benchmark.
pub fn rollout_exact(task: &IcsTask) -> Rollout {
    let mut w = ics::init(task);
    let mut confs: Vec<f64> = Vec::new();
    let mut steps = 0usize;
    let mut first_cands = 0usize;
    for step in 0..task.budget {
        if ics::finished(task, &w) {
            break;
        }
        let cands = ics::candidates(task, &w, step, task.budget);
        if cands.is_empty() {
            break;
        }
        if step == 0 {
            first_cands = cands.len();
        }
        let i = match ics::first_ready(task, &w) {
            Some(i) => i,
            None => break,
        };
        let op = match ics::reference_op(task, &w, i) {
            Some(o) => o,
            None => break,
        };
        let idx = match cands.iter().position(|c| c.stage == i && c.op == op) {
            Some(j) => j,
            None => break,
        };
        confs.push(1.0);
        match ics::apply(task, &w, cands[idx].stage, &cands[idx].op) {
            Ok(nw) => {
                w = nw;
                steps += 1;
            }
            Err(_) => break,
        }
    }
    let finished = w.done.first().copied().unwrap_or(false);
    let answer = if finished { w.answers[0] } else { None };
    let (geo, mean, min) = if confs.is_empty() {
        (0.0, 0.0, 0.0)
    } else {
        (1.0, 1.0, 1.0)
    };
    Rollout {
        answer,
        steps,
        conf: geo,
        mean_conf: mean,
        min_conf: min,
        first_cands,
        finished,
    }
}

// ---------------------------------------------------------------------------------
// policies with confidence
// ---------------------------------------------------------------------------------

fn softmax(z: &[f64]) -> Vec<f64> {
    let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let ex: Vec<f64> = z.iter().map(|v| (v - mx).exp()).collect();
    let s: f64 = ex.iter().sum();
    ex.iter().map(|v| v / s.max(1e-12)).collect()
}

/// The per-step confidence of the `r209_hybrid` pick: the softmax probability of the
/// chosen candidate when the shared network chose it, `1 / n_candidates` when the
/// heuristic did.
fn r209_step_conf(
    net: &R209Net,
    task: &IcsTask,
    w: &World,
    cands: &[Cand],
    pick: usize,
    step: usize,
) -> f64 {
    let i = match ics::first_ready(task, w) {
        Some(i) => i,
        None => return 1.0,
    };
    let n_stage = cands.iter().filter(|c| c.stage == i).count().max(1);
    let inst = task.active(&w.answers, i);
    let st = match &w.states[i] {
        Some(s) => s,
        None => return 1.0 / n_stage as f64,
    };
    let picked_op = &cands[pick].op;
    let scores: Option<Vec<f64>> = match (inst, st) {
        (Some(Inst::Algo(a)), StageState::Algo(s)) => {
            let (vocab, rows) = transfer::encode_algo(a, s, step);
            vocab
                .iter()
                .position(|x| Some(&super::ics::Op::Algo(*x)) == Some(picked_op))
                .map(|k| {
                    let z: Vec<f64> = rows
                        .iter()
                        .map(|r| net.forward_one(transfer::Domain::Algo, r).1)
                        .collect();
                    vec![softmax(&z)[k]]
                })
        }
        (Some(Inst::Proof(seq)), StageState::Proof { frontier, .. }) => {
            let cur = frontier.first().unwrap_or(seq);
            let (rules, rows) = transfer::encode_proof(cur, step, transfer::PROOF_BOUND);
            rules
                .iter()
                .position(|x| Some(&super::ics::Op::ProofRule(x.clone())) == Some(picked_op))
                .map(|k| {
                    let z: Vec<f64> = rows
                        .iter()
                        .map(|r| net.forward_one(transfer::Domain::Proof, r).1)
                        .collect();
                    vec![softmax(&z)[k]]
                })
        }
        (_, StageState::Algebra(s)) => {
            let (acts, rows) = transfer::encode_algebra(s, step);
            acts.iter()
                .position(|x| Some(&super::ics::Op::Algebra(x.clone())) == Some(picked_op))
                .map(|k| {
                    let z: Vec<f64> = rows
                        .iter()
                        .map(|r| net.forward_one(transfer::Domain::Algebra, r).1)
                        .collect();
                    vec![softmax(&z)[k]]
                })
        }
        _ => None,
    };
    match scores {
        Some(v) if !v.is_empty() => v[0],
        _ => 1.0 / n_stage as f64,
    }
}

/// The strongest R2-11 system (`r209_hybrid`) as a `(pick, confidence)` policy.
///
/// The pick is **exactly** `ics_learn::r209_policy` (the R2-11 system, unchanged); only the
/// confidence is computed here.
pub fn r209_policy_conf<'a>(
    net: &'a R209Net,
) -> impl FnMut(&IcsTask, &World, &[Cand], usize) -> (usize, f64) + 'a {
    move |task, w, cands, step| {
        if cands.is_empty() {
            return (0, 0.0);
        }
        let pick = ics_learn::r209_policy(net, task, w, cands, step);
        let cf = r209_step_conf(net, task, w, cands, pick, step);
        (pick, cf)
    }
}

/// The exact domain reference as a `(pick, confidence)` policy (the ceiling).
pub fn exact_policy_conf(
    task: &IcsTask,
    w: &World,
    cands: &[Cand],
    step: usize,
) -> (usize, f64) {
    (ics_learn::exact_policy(task, w, cands, step), 1.0)
}

// ---------------------------------------------------------------------------------
// decision wrappers
// ---------------------------------------------------------------------------------

/// A system's outcome on one task.
#[derive(Clone, Debug)]
pub struct Outcome {
    /// Task id.
    pub id: String,
    /// Domain name.
    pub domain: String,
    /// Stratum name.
    pub stratum: String,
    /// The true status.
    pub status: Status,
    /// Whether the base rollout's answer was valid (the calibration target).
    pub y_base: bool,
    /// The system's confidence.
    pub conf: f64,
    /// The system's decision.
    pub decision: Decision,
    /// The checker's verdict on the decision.
    pub correct: bool,
    /// Whether the system answered.
    pub answered: bool,
    /// The predicted status.
    pub status_pred: Status,
}

/// The plain "always answer" wrapper: answer when the rollout produced one, otherwise
/// abstain with `no_answer`. Never abstains voluntarily.
pub fn decide_always(r: &Rollout) -> Decision {
    match r.answer {
        Some(v) => Decision::Answer(v),
        None => Decision::Abstain(Reason::NoAnswer),
    }
}

/// The fixed-threshold wrapper: abstain when the confidence is below `tau`.
pub fn decide_threshold(r: &Rollout, tau: f64) -> Decision {
    match r.answer {
        Some(v) if r.conf >= tau => Decision::Answer(v),
        _ => Decision::Abstain(Reason::LowConfidence),
    }
}

/// The simple heuristic confidence and decision rule (no learning).
pub fn heuristic_conf(task: &UTask, r: &Rollout, d: &Defects) -> f64 {
    if d.malformed {
        return 0.02;
    }
    if !r.finished {
        return 0.15;
    }
    let frac = (r.steps as f64 / task.bound.max(1) as f64).min(1.0);
    0.9 - 0.5 * frac
}

/// The simple heuristic decision.
pub fn decide_heuristic(task: &UTask, r: &Rollout, d: &Defects) -> Decision {
    let c = heuristic_conf(task, r, d);
    if d.malformed {
        return Decision::Abstain(Reason::Malformed);
    }
    if !r.finished {
        return Decision::Abstain(Reason::NoAnswer);
    }
    if c < 0.5 {
        return Decision::Abstain(Reason::LowConfidence);
    }
    match r.answer {
        Some(v) => Decision::Answer(v),
        None => Decision::Abstain(Reason::NoAnswer),
    }
}

/// The ambiguity-aware wrapper: when the predicted status is
/// `multiple_valid_solutions`, return the whole answer alphabet of the stage as the set of
/// valid alternatives; otherwise fall back to the answer / abstention.
pub fn decide_with_status(
    task: &UTask,
    r: &Rollout,
    status_pred: Status,
    p_correct: f64,
    tau: f64,
) -> Decision {
    if status_pred == Status::MultipleValid {
        return Decision::AnswerSet(task.alphabet());
    }
    if p_correct >= tau {
        if let Some(v) = r.answer {
            return Decision::Answer(v);
        }
    }
    let reason = match status_pred {
        Status::Malformed => Reason::Malformed,
        Status::Unsolvable => Reason::Unsolvable,
        Status::OutsideBound => Reason::OutsideBound,
        Status::MultipleValid => Reason::Ambiguous,
        Status::Solved => Reason::LowConfidence,
    };
    Decision::Abstain(reason)
}

// ---------------------------------------------------------------------------------
// scoring and metrics
// ---------------------------------------------------------------------------------

/// Build an outcome from a decision.
pub fn make_outcome(
    task: &UTask,
    label: &ULabel,
    r: &Rollout,
    conf: f64,
    decision: Decision,
) -> Outcome {
    let v = uncert_check::check(label, &decision);
    Outcome {
        id: task.id.clone(),
        domain: task.domain.name().to_string(),
        stratum: label.stratum.clone(),
        status: label.status,
        y_base: match r.answer {
            Some(a) => label.valid.contains(&a),
            None => false,
        },
        conf,
        correct: v.correct,
        answered: v.answered,
        status_pred: uncert_check::predicted_status(&decision),
        decision,
    }
}

/// Aggregate metrics over a set of outcomes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Agg {
    /// Tasks.
    pub n: usize,
    /// Tasks answered.
    pub answered: usize,
    /// Answers that are valid.
    pub correct: usize,
    /// Tasks abstained on.
    pub abstained: usize,
    /// Abstained although the base answer was right.
    pub abstain_on_right: usize,
    /// Abstained although the base answer was wrong.
    pub abstain_on_wrong: usize,
    /// The base answer was right.
    pub base_right: usize,
    /// The base answer was wrong.
    pub base_wrong: usize,
    /// The predicted status equals the true status.
    pub status_ok: usize,
}

impl Agg {
    /// Fraction of tasks answered.
    pub fn coverage(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.answered as f64 / self.n as f64
        }
    }
    /// Success conditional on answering.
    pub fn success_given_answered(&self) -> f64 {
        if self.answered == 0 {
            0.0
        } else {
            self.correct as f64 / self.answered as f64
        }
    }
    /// Overall success: fraction of all tasks answered correctly.
    pub fn success_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.correct as f64 / self.n as f64
        }
    }
    /// Fraction of answers that are wrong (false-answer rate among answers).
    pub fn false_answer_rate(&self) -> f64 {
        if self.answered == 0 {
            0.0
        } else {
            (self.answered - self.correct) as f64 / self.answered as f64
        }
    }
    /// Of the tasks the base answer was wrong on, the fraction abstained on.
    pub fn correct_abstention_rate(&self) -> f64 {
        if self.base_wrong == 0 {
            0.0
        } else {
            self.abstain_on_wrong as f64 / self.base_wrong as f64
        }
    }
    /// Of the abstentions, the fraction that were on a task the base answer was wrong on.
    pub fn abstention_precision(&self) -> f64 {
        if self.abstained == 0 {
            0.0
        } else {
            self.abstain_on_wrong as f64 / self.abstained as f64
        }
    }
    /// Fraction of tasks whose predicted status equals the true status.
    pub fn status_accuracy(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.status_ok as f64 / self.n as f64
        }
    }
}

/// Aggregate a set of outcomes.
pub fn aggregate(outs: &[Outcome]) -> Agg {
    let mut a = Agg::default();
    for o in outs.iter() {
        a.n += 1;
        if o.answered {
            a.answered += 1;
            if o.correct {
                a.correct += 1;
            }
        } else {
            a.abstained += 1;
        }
        if o.y_base {
            a.base_right += 1;
        } else {
            a.base_wrong += 1;
        }
        if !o.answered {
            if o.y_base {
                a.abstain_on_right += 1;
            } else {
                a.abstain_on_wrong += 1;
            }
        }
        if o.status_pred == o.status {
            a.status_ok += 1;
        }
    }
    a
}

// ---------------------------------------------------------------------------------
// calibration and risk-coverage
// ---------------------------------------------------------------------------------

/// The Brier score of a confidence signal against the base correctness.
pub fn brier(pairs: &[(f64, bool)]) -> f64 {
    if pairs.is_empty() {
        return 0.0;
    }
    pairs.iter().map(|(p, y)| (p - if *y { 1.0 } else { 0.0 }).powi(2)).sum::<f64>()
        / pairs.len() as f64
}

/// Expected calibration error with `bins` equal-width bins over [0, 1].
pub fn ece(pairs: &[(f64, bool)], bins: usize) -> f64 {
    if pairs.is_empty() || bins == 0 {
        return 0.0;
    }
    let mut cnt = vec![0usize; bins];
    let mut sum_p = vec![0.0f64; bins];
    let mut sum_y = vec![0.0f64; bins];
    for (p, y) in pairs.iter() {
        let b = ((*p).clamp(0.0, 1.0) * bins as f64).floor() as usize;
        let b = b.min(bins - 1);
        cnt[b] += 1;
        sum_p[b] += *p;
        sum_y[b] += if *y { 1.0 } else { 0.0 };
    }
    let n = pairs.len() as f64;
    let mut e = 0.0;
    for b in 0..bins {
        if cnt[b] == 0 {
            continue;
        }
        let conf = sum_p[b] / cnt[b] as f64;
        let acc = sum_y[b] / cnt[b] as f64;
        e += (cnt[b] as f64 / n) * (conf - acc).abs();
    }
    e
}

/// The risk-coverage curve of a confidence signal: at each coverage level, the accuracy of
/// the top-ranked tasks. Returns `(coverage, accuracy)` pairs at 10 % steps.
pub fn risk_coverage(pairs: &[(f64, bool)]) -> Vec<(f64, f64)> {
    if pairs.is_empty() {
        return Vec::new();
    }
    let mut sorted: Vec<(f64, bool)> = pairs.to_vec();
    sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    let n = sorted.len();
    let mut out = Vec::new();
    for k in 1..=10usize {
        let take = ((n * k + 9) / 10).min(n);
        let acc = sorted[..take].iter().filter(|(_, y)| *y).count() as f64 / take as f64;
        out.push((take as f64 / n as f64, acc));
    }
    out
}

/// Pick the threshold that maximises overall success on a set of outcomes: `tau` is one of
/// the candidate confidences.
pub fn best_threshold(outcomes: &[(Rollout, bool, Option<i64>)]) -> f64 {
    // `(rollout, base_correct, answer)` — success = answered and correct
    let mut cands: Vec<f64> = outcomes.iter().map(|(r, _, _)| r.conf).collect();
    cands.push(0.0);
    cands.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    // ties are broken towards the largest threshold: among the thresholds that attain the
    // maximum success, the one that answers the fewest tasks is preferred
    let mut best_tau = 0.0f64;
    let mut best_success = -1.0f64;
    for tau in cands.iter().rev() {
        let mut ok = 0usize;
        for (r, base_ok, ans) in outcomes.iter() {
            if *base_ok && r.conf >= *tau && ans.is_some() {
                ok += 1;
            }
        }
        let s = ok as f64 / outcomes.len().max(1) as f64;
        if s > best_success {
            best_success = s;
            best_tau = *tau;
        }
    }
    best_tau
}
