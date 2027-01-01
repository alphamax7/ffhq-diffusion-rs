//! F14 — the domain-specific evaluation and the measured-cost helper.
//!
//! [`evaluate`] runs the model forward on a list of encoded examples (no backward, one
//! fresh graph per example) and reports the metrics the task asks for, overall and per
//! domain and per template family:
//!
//! * `exact_match` — the decoded argmax answer, exactly normalised, equals the
//!   normalised oracle answer;
//! * `well_formed` — the decoded argmax slots are a well-formed answer string;
//! * `slot_accuracy` — the fraction of non-pad answer slots predicted correctly;
//! * `mean_steps` — the mean number of refinement steps the passes used (the compute
//!   actually spent, which is how an early-exit policy is measured).
//!
//! [`measure_forward_millis`] is the only timing in the layer: it times an actual
//! forward pass on the host and returns the measured milliseconds per example. It is
//! a measurement of this machine, not a hardware-independent claim.

use std::time::Instant;

use crate::autograd::Graph;
use crate::core::{Error, Result};
use crate::nn::module::{ForwardCtx, Mode};
use crate::nn::set_mode;
use crate::reasoning::schema::Domain;

use super::encoding::{decode_answer, normalize_answer, EncodedExample};
use super::model::ReasoningNet;
use super::task::argmax_classes;

/// The metrics of one group of examples.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupMetrics {
    /// The group's name (a domain name or a template name).
    pub name: String,
    /// How many examples are in the group.
    pub n: usize,
    /// Exact-match accuracy.
    pub exact_match: f64,
    /// Well-formed answer rate.
    pub well_formed: f64,
    /// Per-slot accuracy over the non-pad slots.
    pub slot_accuracy: f64,
    /// Mean refinement steps used per example.
    pub mean_steps: f64,
}

/// The evaluation of one example set.
#[derive(Clone, Debug, PartialEq)]
pub struct EvalReport {
    /// How many examples were evaluated.
    pub n: usize,
    /// Exact-match accuracy over all examples.
    pub exact_match: f64,
    /// Well-formed answer rate over all examples.
    pub well_formed: f64,
    /// Per-slot accuracy over the non-pad slots.
    pub slot_accuracy: f64,
    /// Mean refinement steps used per example.
    pub mean_steps: f64,
    /// The same metrics per domain, in first-seen order.
    pub by_domain: Vec<GroupMetrics>,
    /// The same metrics per template family, in first-seen order.
    pub by_template: Vec<GroupMetrics>,
}

struct Tally {
    n: usize,
    exact: usize,
    well_formed: usize,
    slots_right: usize,
    slots_total: usize,
    steps: usize,
}

impl Tally {
    fn new() -> Tally {
        Tally { n: 0, exact: 0, well_formed: 0, slots_right: 0, slots_total: 0, steps: 0 }
    }

    fn add(&mut self, exact: bool, well_formed: bool, right: usize, total: usize, steps: usize) {
        self.n += 1;
        if exact {
            self.exact += 1;
        }
        if well_formed {
            self.well_formed += 1;
        }
        self.slots_right += right;
        self.slots_total += total;
        self.steps += steps;
    }

    fn finish(&self, name: &str) -> GroupMetrics {
        let n = self.n.max(1) as f64;
        GroupMetrics {
            name: name.to_string(),
            n: self.n,
            exact_match: self.exact as f64 / n,
            well_formed: self.well_formed as f64 / n,
            slot_accuracy: if self.slots_total == 0 {
                0.0
            } else {
                self.slots_right as f64 / self.slots_total as f64
            },
            mean_steps: self.steps as f64 / n,
        }
    }
}

/// Evaluate `model` on `examples`.
pub fn evaluate(model: &ReasoningNet, examples: &[EncodedExample]) -> Result<EvalReport> {
    if examples.is_empty() {
        return Err(Error::Shape("evaluate: no example to evaluate".to_string()));
    }
    set_mode(model, Mode::Eval)?;
    let mut all = Tally::new();
    let mut domains: Vec<(String, Tally)> = Vec::new();
    let mut templates: Vec<(String, Tally)> = Vec::new();

    for ex in examples {
        let mut graph = Graph::new();
        let out = {
            let mut ctx = ForwardCtx::new(&mut graph);
            model.forward_problem(&mut ctx, &ex.problem)?
        };
        let classes = argmax_classes(&out.logits)?;
        let mut right = 0usize;
        let mut total = 0usize;
        for (s, &c) in classes.iter().enumerate() {
            if let Some(t) = ex.target.get(s) {
                if *t != super::encoding::PAD_CLASS {
                    total += 1;
                    if *t == c {
                        right += 1;
                    }
                }
            }
        }
        let (exact, well_formed) = match decode_answer(&classes) {
            Ok(text) => {
                let exact = matches!(normalize_answer(&text), Ok(n) if n == ex.answer);
                (exact, true)
            }
            Err(_) => (false, false),
        };
        all.add(exact, well_formed, right, total, out.steps_used);
        add_group(&mut domains, ex.problem.domain.name(), exact, well_formed, right, total, out.steps_used);
        add_group(&mut templates, &ex.template, exact, well_formed, right, total, out.steps_used);
    }

    let overall = all.finish("all");
    let by_domain = domains.iter().map(|(n, t)| t.finish(n)).collect();
    let by_template = templates.iter().map(|(n, t)| t.finish(n)).collect();
    Ok(EvalReport {
        n: overall.n,
        exact_match: overall.exact_match,
        well_formed: overall.well_formed,
        slot_accuracy: overall.slot_accuracy,
        mean_steps: overall.mean_steps,
        by_domain,
        by_template,
    })
}

fn add_group(
    groups: &mut Vec<(String, Tally)>,
    name: &str,
    exact: bool,
    well_formed: bool,
    right: usize,
    total: usize,
    steps: usize,
) {
    if let Some((_, t)) = groups.iter_mut().find(|(n, _)| n == name) {
        t.add(exact, well_formed, right, total, steps);
    } else {
        let mut t = Tally::new();
        t.add(exact, well_formed, right, total, steps);
        groups.push((name.to_string(), t));
    }
}

/// The domains that appear in `examples`, in first-seen order.
pub fn domains_in(examples: &[EncodedExample]) -> Vec<Domain> {
    let mut out: Vec<Domain> = Vec::new();
    for ex in examples {
        if !out.contains(&ex.problem.domain) {
            out.push(ex.problem.domain);
        }
    }
    out
}

/// Measure the wall-clock milliseconds of one forward pass per example on this host.
///
/// `repeats` passes over `examples` are timed; the result is the mean milliseconds per
/// example over all timed passes. The timing is a measurement of the machine it ran on
/// and is reported as such — no hardware-independent claim is made from it.
pub fn measure_forward_millis(
    model: &ReasoningNet,
    examples: &[EncodedExample],
    repeats: usize,
) -> Result<f64> {
    if examples.is_empty() {
        return Err(Error::Shape("measure_forward_millis: no example".to_string()));
    }
    if repeats == 0 {
        return Err(Error::Shape(
            "measure_forward_millis: repeats must be >= 1".to_string(),
        ));
    }
    set_mode(model, Mode::Eval)?;
    // One warm-up pass so the first allocation is not in the measurement.
    for ex in examples {
        let mut graph = Graph::new();
        let mut ctx = ForwardCtx::new(&mut graph);
        let _ = model.forward_problem(&mut ctx, &ex.problem)?;
    }
    let start = Instant::now();
    let mut count = 0usize;
    for _ in 0..repeats {
        for ex in examples {
            let mut graph = Graph::new();
            let mut ctx = ForwardCtx::new(&mut graph);
            let _ = model.forward_problem(&mut ctx, &ex.problem)?;
            count += 1;
        }
    }
    let elapsed = start.elapsed();
    if count == 0 {
        return Err(Error::State("measure_forward_millis: no pass timed".to_string()));
    }
    Ok(elapsed.as_secs_f64() * 1000.0 / count as f64)
}
