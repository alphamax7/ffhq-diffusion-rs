//! R2-11 — evaluation helpers for the robustness experiment.
//!
//! One [`Outcome`] is the result of one rollout of a system on one task, scored by the
//! independent composite checker (`ics_check::check`). The helpers here never touch a
//! task's perturbation metadata: they only receive the task, the key and a policy.

use super::ics::{Cand, IcsKey, IcsTask, World};
use super::ics_check;
use super::ics_learn::{self, Metrics};

/// The outcome of one rollout on one task.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    /// The independent checker accepted the whole submission.
    pub accepted: bool,
    /// The final answer equalled the reference's.
    pub answer_ok: bool,
    /// Every stage was finished.
    pub finished: bool,
    /// Stages accepted by their own checker.
    pub stages_ok: usize,
    /// Stages in total.
    pub stages_total: usize,
    /// Operations submitted.
    pub steps: usize,
    /// Legal operations submitted.
    pub legal_steps: usize,
    /// The system's predicted final answer (the answer of the last stage).
    pub predicted: Option<i64>,
    /// The reference final answer.
    pub reference: Option<i64>,
}

/// Run one policy on one task and score it with the independent checker.
pub fn run_task<F: FnMut(&IcsTask, &World, &[Cand], usize) -> usize>(
    task: &IcsTask,
    key: &IcsKey,
    mut policy: F,
) -> Outcome {
    let (sub, w) = ics_learn::rollout(task, &mut policy);
    let v = ics_check::check(task, key, &sub);
    let last = task.stages.len().saturating_sub(1);
    let predicted = if task.stages.is_empty() {
        None
    } else {
        w.answers.get(last).cloned().flatten()
    };
    let reference = key.answers.get(last).copied();
    Outcome {
        accepted: v.accepted,
        answer_ok: v.answer_ok,
        finished: v.stages_ok == v.stages_total,
        stages_ok: v.stages_ok,
        stages_total: v.stages_total,
        steps: v.steps,
        legal_steps: v.legal_steps,
        predicted,
        reference,
    }
}

/// Run one policy over a suite, aligned by index.
pub fn run_suite<F: FnMut(&IcsTask, &World, &[Cand], usize) -> usize>(
    tasks: &[(IcsTask, IcsKey)],
    mut policy: F,
) -> Vec<Outcome> {
    tasks
        .iter()
        .map(|(t, k)| run_task(t, k, &mut policy))
        .collect()
}

/// Aggregate outcomes into the `Metrics` shape used by R2-10.
pub fn aggregate(outcomes: &[Outcome]) -> Metrics {
    let mut m = Metrics::default();
    for o in outcomes {
        m.n += 1;
        if o.accepted {
            m.success += 1;
        }
        if o.finished {
            m.finished += 1;
        }
        if o.answer_ok {
            m.answer_ok += 1;
        }
        m.stages_ok += o.stages_ok;
        m.stages_total += o.stages_total;
        m.steps += o.steps;
        m.legal_steps += o.legal_steps;
    }
    m
}

/// Paired statistics over clean and perturbed outcomes of the same system.
#[derive(Clone, Debug, Default)]
pub struct PairStats {
    /// Number of paired tasks with a perturbed version.
    pub n: usize,
    /// Invariant: prediction preserved. Semantic: prediction changed.
    pub prediction_preserved: usize,
    /// Prediction differs between clean and perturbed.
    pub prediction_changed: usize,
    /// The perturbed prediction is correct (the perturbed answer).
    pub correct_new: usize,
    /// Prediction changed **and** is correct (semantic pairs).
    pub changed_to_correct: usize,
    /// Paired tasks on which the clean prediction was correct.
    pub clean_correct: usize,
    /// Among those, the prediction changed under the perturbation.
    pub clean_correct_changed: usize,
    /// Among those, the prediction changed **and** matches the perturbed answer.
    pub clean_correct_changed_correct: usize,
}

impl PairStats {
    /// Preserved fraction.
    pub fn preserved_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.prediction_preserved as f64 / self.n as f64
        }
    }
    /// Changed fraction.
    pub fn changed_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.prediction_changed as f64 / self.n as f64
        }
    }
    /// Changed-and-correct fraction.
    pub fn changed_to_correct_rate(&self) -> f64 {
        if self.n == 0 {
            0.0
        } else {
            self.changed_to_correct as f64 / self.n as f64
        }
    }
    /// Fraction of clean-correct pairs whose prediction changed.
    pub fn clean_correct_changed_rate(&self) -> f64 {
        if self.clean_correct == 0 {
            0.0
        } else {
            self.clean_correct_changed as f64 / self.clean_correct as f64
        }
    }
    /// Fraction of clean-correct pairs whose prediction changed to the new correct answer.
    pub fn clean_correct_changed_correct_rate(&self) -> f64 {
        if self.clean_correct == 0 {
            0.0
        } else {
            self.clean_correct_changed_correct as f64 / self.clean_correct as f64
        }
    }
}

/// Compare clean and perturbed outcomes, aligned by index (`None` = not perturbable).
pub fn pair_stats(clean: &[Outcome], pert: &[Option<Outcome>]) -> PairStats {
    let mut s = PairStats::default();
    for (i, po) in pert.iter().enumerate() {
        let po = match po {
            Some(o) => o,
            None => continue,
        };
        let co = match clean.get(i) {
            Some(o) => o,
            None => continue,
        };
        s.n += 1;
        let changed = co.predicted != po.predicted;
        if changed {
            s.prediction_changed += 1;
        } else {
            s.prediction_preserved += 1;
        }
        if po.answer_ok {
            s.correct_new += 1;
        }
        if changed && po.answer_ok {
            s.changed_to_correct += 1;
        }
        if co.answer_ok {
            s.clean_correct += 1;
            if changed {
                s.clean_correct_changed += 1;
                if po.answer_ok {
                    s.clean_correct_changed_correct += 1;
                }
            }
        }
    }
    s
}
