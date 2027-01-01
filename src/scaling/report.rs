//! F15 — the resource report and the evidence-based next-scale-step decision.
//!
//! The acceptance criteria are: *produce scaling curves and a resource report; justify
//! the next scale step from evidence. Do not claim improvement unless uncertainty and
//! matched compute support it.*
//!
//! [`next_scale_step`] is the second half of that sentence written as code. It reads the
//! measured curve and the measured sweeps and decides, by the stated rule and not by
//! taste, whether the evidence supports scaling anything up:
//!
//! 1. a step is **justified** only when a measured point is distinguishable from its
//!    reference (its 95 % paired bootstrap interval excludes zero) **and** the effect is
//!    positive **and** the point does not cost more compute than the reference per unit
//!    of accuracy gained — a larger model at matched steps that is only bigger is not an
//!    improvement, and at matched compute it is a pay cut;
//! 2. when no point qualifies, the verdict says so in those words and names the
//!    measurement that would settle it (more seeds, or a larger volume), rather than
//!    inventing a reason to scale;
//! 3. the evidence list carries the exact interval that decided each statement.
//!
//! Nothing in this module trains anything; it only reads the numbers the sweeps
//! produced.

use crate::core::{Error, Result};

use super::hardware::HostCapabilities;
use super::stats::Interval;
use super::sweep::{AxisReport, VolumeRow};

/// The resource report of one measured configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceRow {
    /// The point's label.
    pub label: String,
    /// Trainable scalars.
    pub params: usize,
    /// Parameter memory in bytes (f32).
    pub parameter_bytes: u64,
    /// Optimizer and gradient memory in bytes (AdamW moments + gradient buffer).
    pub optimizer_bytes: u64,
    /// Estimated activation bytes of one forward pass.
    pub activation_bytes_per_example: u64,
    /// Estimated multiply-accumulates of one forward pass.
    pub macs_per_example: u64,
    /// The sequence length the estimates assume.
    pub seq_len: usize,
    /// Measured training seconds.
    pub train_seconds: f64,
    /// Measured examples per second of training.
    pub examples_per_second: f64,
    /// Measured milliseconds per optimizer step.
    pub step_millis: f64,
    /// Measured milliseconds per forward pass (inference latency).
    pub inference_millis: f64,
}

/// The resource report: the host, and one row per measured configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ResourceReport {
    /// The detected host capabilities.
    pub host: HostCapabilities,
    /// One row per measured configuration, in report order.
    pub rows: Vec<ResourceRow>,
    /// Peak GPU memory in bytes — `None` whenever it could not be measured; see
    /// [`HostCapabilities::peak_gpu_memory_reason`].
    pub peak_gpu_memory_bytes: Option<u64>,
}

impl ResourceReport {
    /// Build a resource report from the host and the axis reports.
    pub fn from_axes(host: HostCapabilities, axes: &[AxisReport]) -> ResourceReport {
        let mut rows: Vec<ResourceRow> = Vec::new();
        for a in axes {
            for r in &a.rows {
                // the same configuration can appear on several axes (the base point), so
                // the label is prefixed with the axis it was measured on
                let label = format!("{}:{}", a.axis, r.label);
                if rows.iter().any(|x| x.label == label) {
                    continue;
                }
                rows.push(ResourceRow {
                    label,
                    params: r.params,
                    parameter_bytes: r.parameter_bytes,
                    optimizer_bytes: r.optimizer_bytes,
                    activation_bytes_per_example: r.activation_bytes_per_example,
                    macs_per_example: r.macs_per_example,
                    seq_len: 0,
                    train_seconds: r.train_seconds,
                    examples_per_second: r.examples_per_second,
                    step_millis: r.step_millis,
                    inference_millis: r.inference_millis,
                });
            }
        }
        let peak = host.peak_gpu_memory_bytes;
        ResourceReport { host, rows, peak_gpu_memory_bytes: peak }
    }

    /// The report as text.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        s.push_str(&format!("host: {}\n", self.host.to_text()));
        s.push_str(&format!(
            "peak_gpu_memory_bytes: {}\n",
            match self.peak_gpu_memory_bytes {
                Some(b) => b.to_string(),
                None => format!("not measured ({})", self.host.peak_gpu_memory_reason),
            }
        ));
        s.push_str("point\tparams\tparam_bytes\toptimizer_bytes\tactivation_bytes\tmacs/ex\ttrain_s\tex/s\tstep_ms\tinfer_ms\n");
        for r in &self.rows {
            s.push_str(&format!(
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{:.1}\t{:.4}\t{:.4}\n",
                r.label,
                r.params,
                r.parameter_bytes,
                r.optimizer_bytes,
                r.activation_bytes_per_example,
                r.macs_per_example,
                r.train_seconds,
                r.examples_per_second,
                r.step_millis,
                r.inference_millis
            ));
        }
        s
    }
}

/// The evidence-based decision about the next scale step.
#[derive(Clone, Debug, PartialEq)]
pub struct NextScaleStep {
    /// True when a measured point is a supported improvement over its reference.
    pub justified: bool,
    /// The axis of the supported improvement, when there is one.
    pub axis: Option<String>,
    /// The point that is supported, when there is one.
    pub point: Option<String>,
    /// The one-sentence verdict, in the words of the measurements.
    pub statement: String,
    /// The exact intervals the verdict rests on.
    pub evidence: Vec<String>,
}

fn describe(axis: &str, label: &str, diff: &Interval, cost_ratio: f64) -> String {
    format!(
        "{axis} {label}: paired difference {:.3} [{:.3}, {:.3}] vs the reference, cost {:.2}x",
        diff.mean, diff.lo, diff.hi, cost_ratio
    )
}

/// Decide the next scale step from the measured curve and sweeps.
///
/// The rule is stated in the module documentation: a point is a supported improvement
/// only when its paired 95 % interval against the reference excludes zero **and** its
/// mean difference is positive **and** its compute per example is no larger than the
/// reference's. Otherwise the verdict is that the evidence does not support a scale step
/// and says which measurement would settle it.
pub fn next_scale_step(
    curve: &[VolumeRow],
    axes: &[AxisReport],
    matched_compute_axes: &[AxisReport],
) -> Result<NextScaleStep> {
    let mut evidence: Vec<String> = Vec::new();
    let mut best: Option<(String, String, f64)> = None;

    // 1. the dataset curve: does more data help?
    for row in curve.iter().skip(1) {
        if let Some(d) = &row.vs_smallest {
            evidence.push(format!(
                "dataset {} ({} train examples): paired difference {} vs the smallest stage",
                row.stage,
                row.train_examples,
                d.to_text()
            ));
            if d.excludes_zero() && d.mean > 0.0 {
                if best.is_none() || d.mean > best.as_ref().map(|b| b.2).unwrap_or(f64::MIN) {
                    best = Some(("dataset".to_string(), row.stage.clone(), d.mean));
                }
            }
        }
    }

    // 2. the model sweeps at matched steps and at matched compute
    for (report_set, tag) in [(axes, "matched steps"), (matched_compute_axes, "matched compute")] {
        for a in report_set {
            let base_macs = a
                .base_row()
                .map(|r| r.macs_per_example.max(1))
                .unwrap_or(1) as f64;
            for r in &a.rows {
                if let Some(d) = &r.vs_base {
                    let cost_ratio = r.macs_per_example as f64 / base_macs;
                    evidence.push(format!(
                        "{tag} {}",
                        describe(&a.axis, &r.label, d, cost_ratio)
                    ));
                    if d.excludes_zero() && d.mean > 0.0 && cost_ratio <= 1.0 {
                        if best.is_none() || d.mean > best.as_ref().map(|b| b.2).unwrap_or(f64::MIN)
                        {
                            best = Some((a.axis.clone(), r.label.clone(), d.mean));
                        }
                    }
                }
            }
        }
    }

    if evidence.is_empty() {
        return Err(Error::State(
            "next_scale_step: no paired comparison was measured".to_string(),
        ));
    }

    Ok(match best {
        Some((axis, point, gain)) => NextScaleStep {
            justified: true,
            axis: Some(axis.clone()),
            point: Some(point.clone()),
            statement: format!(
                "the evidence supports one scale step: {axis} {point}, a paired gain of {gain:.3} \
                 whose 95 % interval excludes zero at no more compute per example than the \
                 reference. One run on this machine is not a law: the step is the next thing \
                 to test, not a claimed capability."
            ),
            evidence,
        },
        None => NextScaleStep {
            justified: false,
            axis: None,
            point: None,
            statement: "no measured point is a supported improvement: every paired 95 % interval \
                        against its reference contains zero (or the point costs more compute per \
                        example than the reference). The evidence therefore does not justify a \
                        larger model or a larger dataset yet; the next measurement that would \
                        settle it is more seeds on the same curve, or a volume large enough that \
                        the held-out accuracy leaves zero."
                .to_string(),
            evidence,
        },
    })
}
