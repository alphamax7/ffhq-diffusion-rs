//! Phase profiling for the training loop (F09).
//!
//! The trainer times its own phases (batch, forward, loss, backward, clip, step,
//! validation) with a [`PhaseProfiler`]. The profiler is **off by default** and costs
//! one predictable branch when it is off:
//!
//! ```text
//! if !self.enabled { return f(); }        // no clock read, no allocation
//! ```
//!
//! When it is on, a phase reads the monotonic clock twice around the closure and adds
//! the elapsed milliseconds to a pre-existing `f64` slot — no allocation, no formatting
//! and **no device synchronization** happens in the measured region. That matters: a
//! `cuCtxSynchronize` inside a hot path would serialize the launch queue and change the
//! very timing it measures (the legacy `prof` module does synchronize, which is why
//! this is a separate, opt-in profiler rather than a call into that one).
//!
//! The numbers are wall-clock milliseconds for the whole run, per phase, plus the call
//! count — enough to see which phase dominates. They are **not** a kernel-level
//! breakdown and nothing in this crate claims they are.

use std::time::Instant;

/// The accumulated time of one phase.
#[derive(Clone, Debug, PartialEq)]
pub struct PhaseStat {
    /// The phase name (`"forward"`, `"backward"`, …).
    pub phase: &'static str,
    /// Total wall-clock milliseconds spent in the phase.
    pub total_ms: f64,
    /// How many times the phase ran.
    pub calls: usize,
}

impl PhaseStat {
    /// The mean milliseconds of one call (`0.0` when the phase never ran).
    pub fn mean_ms(&self) -> f64 {
        if self.calls == 0 {
            0.0
        } else {
            self.total_ms / self.calls as f64
        }
    }
}

/// An opt-in per-phase timer.
pub struct PhaseProfiler {
    enabled: bool,
    stats: Vec<PhaseStat>,
}

impl PhaseProfiler {
    /// A profiler that is off (`enabled == false`) or on.
    pub fn new(enabled: bool) -> PhaseProfiler {
        PhaseProfiler { enabled, stats: Vec::new() }
    }

    /// Whether timing is on.
    pub fn enabled(&self) -> bool {
        self.enabled
    }

    /// Run `f`, timing it into `phase` when the profiler is on.
    ///
    /// When the profiler is off this is `f()` plus one branch: no clock is read and
    /// nothing is allocated. When it is on, the closure's return value is unchanged —
    /// the profiler observes, it never alters what the loop computes.
    pub fn measure<T>(&mut self, phase: &'static str, f: impl FnOnce() -> T) -> T {
        if !self.enabled {
            return f();
        }
        let start = Instant::now();
        let out = f();
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        self.record(phase, ms);
        out
    }

    /// Record `ms` milliseconds into `phase` (creates the slot on first use).
    pub fn record(&mut self, phase: &'static str, ms: f64) {
        if !self.enabled {
            return;
        }
        match self.stats.iter_mut().find(|s| s.phase == phase) {
            Some(s) => {
                s.total_ms += ms;
                s.calls += 1;
            }
            None => self.stats.push(PhaseStat { phase, total_ms: ms, calls: 1 }),
        }
    }

    /// The stat of `phase`, when it ran.
    pub fn stat(&self, phase: &str) -> Option<&PhaseStat> {
        self.stats.iter().find(|s| s.phase == phase)
    }

    /// Every stat, in first-measured order.
    pub fn stats(&self) -> &[PhaseStat] {
        &self.stats
    }

    /// A copy of every stat (for a report that outlives the trainer).
    pub fn snapshot(&self) -> Vec<PhaseStat> {
        self.stats.clone()
    }

    /// The total measured milliseconds of every phase.
    pub fn total_ms(&self) -> f64 {
        self.stats.iter().map(|s| s.total_ms).sum()
    }

    /// Forget every stat, keeping the on/off setting.
    pub fn reset(&mut self) {
        self.stats.clear();
    }

    /// A one-line-per-phase table, largest total first (empty when nothing was timed).
    pub fn report(&self) -> String {
        if self.stats.is_empty() {
            return String::new();
        }
        let mut v: Vec<&PhaseStat> = self.stats.iter().collect();
        v.sort_by(|a, b| {
            b.total_ms
                .partial_cmp(&a.total_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let total = self.total_ms().max(1e-9);
        let mut out = format!(
            "profile: {:.1} ms over {} phases\n",
            self.total_ms(),
            self.stats.len()
        );
        for s in v {
            out.push_str(&format!(
                "  {:<10} {:9.2} ms  {:5} calls  {:8.3} ms/call  {:5.1} %\n",
                s.phase,
                s.total_ms,
                s.calls,
                s.mean_ms(),
                100.0 * s.total_ms / total
            ));
        }
        out
    }
}

impl Default for PhaseProfiler {
    fn default() -> PhaseProfiler {
        PhaseProfiler::new(false)
    }
}
