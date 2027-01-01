//! F15 — the statistical discipline the task requires.
//!
//! *use multiple seeds; paired examples; confidence intervals; no test-driven tuning.
//! Keep exploratory runs clearly labelled. Report all failures and resource limits.*
//!
//! This module is the arithmetic behind those sentences and nothing else:
//!
//! * [`bootstrap_ci`] — a deterministic percentile bootstrap of the mean of a list of
//!   measurements (one measurement per seed, or one per example). The resampling RNG is
//!   `data::sampler::SplitMix64`, so the interval is reproducible from the seed alone.
//! * [`paired_bootstrap`] — the same for the **paired** difference `a[i] − b[i]` of two
//!   measurements taken on the same seeds (or the same examples). Pairing is what makes
//!   a small effect measurable at all; comparing two independent means would throw the
//!   pairing away.
//! * [`wilson_interval`] — the Wilson score interval of a proportion `k / n`, used for
//!   the exact-match accuracy of one run (an exact interval on a binomial count, no
//!   resampling).
//! * [`distinguishable`] — a difference is called distinguishable only when its 95 %
//!   interval excludes zero. Everything else is reported as "not distinguishable from
//!   noise", which is the honest reading of a small-sample comparison.
//!
//! No p-value is claimed and no multiple-comparison correction is invented: the report
//! says which intervals exclude zero and leaves the reading to the reader.

use crate::core::{Error, Result};
use crate::data::sampler::SplitMix64;

/// A mean with its confidence interval.
#[derive(Clone, Debug, PartialEq)]
pub struct Interval {
    /// How many measurements the mean is over.
    pub n: usize,
    /// The sample mean.
    pub mean: f64,
    /// The lower end of the interval.
    pub lo: f64,
    /// The upper end of the interval.
    pub hi: f64,
    /// The interval's confidence level (0.95 for a 95 % interval).
    pub level: f64,
}

impl Interval {
    /// True when the interval excludes zero — the only case in which this layer calls a
    /// difference distinguishable.
    pub fn excludes_zero(&self) -> bool {
        self.lo > 0.0 || self.hi < 0.0
    }

    /// `mean [lo, hi]` as text.
    pub fn to_text(&self) -> String {
        format!("{:.3} [{:.3}, {:.3}]", self.mean, self.lo, self.hi)
    }
}

/// The mean of `values`; an empty list is [`Error::Shape`].
pub fn mean(values: &[f64]) -> Result<f64> {
    if values.is_empty() {
        return Err(Error::Shape("stats::mean: no value".to_string()));
    }
    let mut sum = 0.0f64;
    for v in values {
        if !v.is_finite() {
            return Err(Error::Shape(format!("stats::mean: non-finite value {v}")));
        }
        sum += *v;
    }
    Ok(sum / values.len() as f64)
}

/// The sample standard deviation (`n − 1` denominator) of `values`.
pub fn std_dev(values: &[f64]) -> Result<f64> {
    if values.len() < 2 {
        return Err(Error::Shape(
            "stats::std_dev: at least two values are needed".to_string(),
        ));
    }
    let m = mean(values)?;
    let mut ss = 0.0f64;
    for v in values {
        let d = v - m;
        ss += d * d;
    }
    Ok((ss / (values.len() - 1) as f64).sqrt())
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return f64::NAN;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = p * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        return sorted[lo];
    }
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn check_level(level: f64) -> Result<()> {
    if !(level > 0.0 && level < 1.0) {
        return Err(Error::Shape(format!(
            "stats: confidence level {level} must be in (0, 1)"
        )));
    }
    Ok(())
}

/// The percentile bootstrap of the mean of `values`.
///
/// `resamples` resamples of size `n = values.len()` are drawn with replacement from a
/// `SplitMix64` seeded with `seed`; the interval is the `(1−level)/2` and
/// `1 − (1−level)/2` percentiles of the resampled means. Deterministic in `seed`.
pub fn bootstrap_ci(
    values: &[f64],
    level: f64,
    resamples: usize,
    seed: u64,
) -> Result<Interval> {
    check_level(level)?;
    if values.is_empty() {
        return Err(Error::Shape("stats::bootstrap_ci: no value".to_string()));
    }
    if resamples == 0 {
        return Err(Error::Shape(
            "stats::bootstrap_ci: resamples must be >= 1".to_string(),
        ));
    }
    for v in values {
        if !v.is_finite() {
            return Err(Error::Shape(format!(
                "stats::bootstrap_ci: non-finite value {v}"
            )));
        }
    }
    let m = mean(values)?;
    if values.len() == 1 {
        return Ok(Interval { n: 1, mean: m, lo: m, hi: m, level });
    }
    let n = values.len();
    let mut rng = SplitMix64::new(seed);
    let mut means: Vec<f64> = Vec::with_capacity(resamples);
    for _ in 0..resamples {
        let mut sum = 0.0f64;
        for _ in 0..n {
            sum += values[rng.below(n)];
        }
        means.push(sum / n as f64);
    }
    means.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let alpha = (1.0 - level) / 2.0;
    Ok(Interval {
        n,
        mean: m,
        lo: percentile(&means, alpha),
        hi: percentile(&means, 1.0 - alpha),
        level,
    })
}

/// The paired bootstrap of the difference `a[i] − b[i]` over the same `n` units
/// (seeds, or examples). Both slices must have the same length.
pub fn paired_bootstrap(
    a: &[f64],
    b: &[f64],
    level: f64,
    resamples: usize,
    seed: u64,
) -> Result<Interval> {
    if a.len() != b.len() {
        return Err(Error::Shape(format!(
            "stats::paired_bootstrap: {} and {} measurements do not pair",
            a.len(),
            b.len()
        )));
    }
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(x, y)| x - y).collect();
    bootstrap_ci(&diffs, level, resamples, seed)
}

/// The Wilson score interval of the proportion `k / n` at `z` standard deviations
/// (1.959963985 for 95 %).
///
/// Wilson's interval is used for a single run's exact-match accuracy because it behaves
/// at `k = 0` and `k = n`, where the normal approximation collapses to a point.
pub fn wilson_interval(k: usize, n: usize, z: f64) -> Result<Interval> {
    if n == 0 {
        return Err(Error::Shape("stats::wilson_interval: n is zero".to_string()));
    }
    if k > n {
        return Err(Error::Shape(format!(
            "stats::wilson_interval: {k} successes out of {n} trials"
        )));
    }
    if !z.is_finite() || z <= 0.0 {
        return Err(Error::Shape(format!("stats::wilson_interval: bad z {z}")));
    }
    let nf = n as f64;
    let p = k as f64 / nf;
    let z2 = z * z;
    let denom = 1.0 + z2 / nf;
    let centre = (p + z2 / (2.0 * nf)) / denom;
    let half = z * ((p * (1.0 - p) / nf + z2 / (4.0 * nf * nf)).sqrt()) / denom;
    Ok(Interval {
        n,
        mean: p,
        lo: (centre - half).max(0.0),
        hi: (centre + half).min(1.0),
        level: 0.95,
    })
}

/// The `z` of a 95 % two-sided interval.
pub const Z_95: f64 = 1.959_963_985;

/// True when the 95 % interval of `diff` excludes zero.
pub fn distinguishable(diff: &Interval) -> bool {
    diff.excludes_zero()
}

/// A convenience wrapper: the mean of `values` with its 95 % bootstrap interval.
pub fn mean_with_ci(values: &[f64], resamples: usize, seed: u64) -> Result<Interval> {
    bootstrap_ci(values, 0.95, resamples, seed)
}

/// The default number of bootstrap resamples used by this layer.
pub const DEFAULT_RESAMPLES: usize = 2000;

/// The default 95 % bootstrap interval of a mean.
pub fn ci95(values: &[f64], seed: u64) -> Result<Interval> {
    bootstrap_ci(values, 0.95, DEFAULT_RESAMPLES, seed)
}
