//! F15 — staged dataset volumes, their statistics and the frozen benchmark suite.
//!
//! The task says: *use staged volumes and track unique canonical problems, template
//! families, domain balance, difficulty distribution, generator rejection rates and
//! contamination. Split by template/family where applicable, not only random rows. Keep a
//! frozen benchmark suite.*
//!
//! ## The stages
//!
//! [`stages`] is the staged volume ladder: stage `v1` generates 8 problems per template
//! per split, `v2` 16, `v3` 32, `v4` 64. The F13 generators are deterministic from the
//! profile seed and draw in a fixed order, so the stages are **nested**: the first 8
//! problems of a template in `v4` are the 8 problems of `v1`. A dataset-scaling curve
//! over these stages therefore varies one thing (how much data) with the data itself
//! held fixed — a later stage is a strict superset of an earlier one, not a fresh draw.
//! That property is asserted by `tests/scaling.rs::the_volume_stages_are_nested`.
//!
//! ## The split
//!
//! The split is F13's: template families are **partitioned** across splits (train
//! `arith.sum`, `arith.product`, `lin.integer_root`; validation `arith.nested`,
//! `lin.rational_root`; test `arith.exact_div`, `lin.negative_root`), never a random row
//! split. [`stats`] re-measures the contamination on every volume with
//! `reasoning::leakage::check_isolation` and reports it; it does not repair it.
//!
//! ## The frozen benchmark
//!
//! [`frozen_benchmark`] is one fixed held-out suite, independent of the stage: the F13
//! **test** split at 24 problems per template (48 problems over the two held-out
//! template families), with a recorded fingerprint. Every scaling run in this layer is
//! scored on it, so the numbers in a curve are comparable across volumes and across
//! models. The suite is the compositional/difficulty-extrapolation split by
//! construction: its profile has a wider value range (`1..=60`) and a deeper expression
//! (`max_depth = 3`) than the training profile, and it uses the exact-division operator
//! the training split forbids.

use crate::core::{Error, Result};
use crate::data::dataset::{Dataset, Split};
use crate::reasoning::corpus::{self, Corpus};
use crate::reasoning::dataset::ReasoningDataset;
use crate::reasoning::leakage::{self, LeakageReport};
use crate::reasoning::schema::{Domain, ReasoningRecord};

/// How many problems per template one stage generates for every split.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VolumeStage {
    /// The stage's name (`v1`..`v4`).
    pub name: &'static str,
    /// Problems per template per split.
    pub per_template: usize,
}

/// The staged volume ladder, in increasing order.
pub fn stages() -> Vec<VolumeStage> {
    vec![
        VolumeStage { name: "v1", per_template: 8 },
        VolumeStage { name: "v2", per_template: 16 },
        VolumeStage { name: "v3", per_template: 32 },
        VolumeStage { name: "v4", per_template: 64 },
    ]
}

/// The problems per template of the frozen benchmark suite.
pub const FROZEN_BENCHMARK_PER_TEMPLATE: usize = 24;

/// Generate one volume stage with the F13 corpus builder.
pub fn build(stage: VolumeStage) -> Result<Corpus> {
    if stage.per_template == 0 {
        return Err(Error::Shape(format!(
            "volume: stage {} has a zero per-template count",
            stage.name
        )));
    }
    corpus::generate(stage.per_template)
}

/// How many candidates a template's generator drew and how many it rejected.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TemplateRejection {
    /// The template family.
    pub template: String,
    /// The split the batch was generated for.
    pub split: String,
    /// Candidate draws, including the rejected ones.
    pub attempts: usize,
    /// Candidates rejected as duplicates of an earlier draw in the same call.
    pub rejected_duplicates: usize,
    /// Candidates rejected because the template's constraints could not be met.
    pub rejected_unsatisfiable: usize,
    /// Records the call produced.
    pub produced: usize,
}

impl TemplateRejection {
    /// The rejection rate: rejected / attempts, `0` when nothing was attempted.
    pub fn rate(&self) -> f64 {
        if self.attempts == 0 {
            return 0.0;
        }
        (self.rejected_duplicates + self.rejected_unsatisfiable) as f64 / self.attempts as f64
    }
}

/// The measured statistics of one dataset volume.
#[derive(Clone, Debug, PartialEq)]
pub struct DatasetStats {
    /// The stage name.
    pub stage: String,
    /// Problems per template per split the stage asked for.
    pub per_template: usize,
    /// Records in the train split.
    pub train: usize,
    /// Records in the validation split.
    pub validation: usize,
    /// Records in the test split.
    pub test: usize,
    /// Distinct canonical problem forms over all three splits.
    pub unique_canonical: usize,
    /// Distinct canonical problem forms per split: (split, count).
    pub unique_canonical_by_split: Vec<(String, usize)>,
    /// Records per template family: (template, count).
    pub templates: Vec<(String, usize)>,
    /// Records per domain: (domain, count).
    pub domains: Vec<(String, usize)>,
    /// Records per difficulty level 1..=5, in level order.
    pub difficulty: Vec<(u8, usize)>,
    /// Candidate draws over all batches.
    pub attempts: usize,
    /// Rejected duplicates over all batches.
    pub rejected_duplicates: usize,
    /// Rejected unsatisfiable draws over all batches.
    pub rejected_unsatisfiable: usize,
    /// Rejection rate over all batches.
    pub rejection_rate: f64,
    /// Per template family and split.
    pub per_template_rejection: Vec<TemplateRejection>,
    /// The F13 isolation report for the three splits.
    pub isolation: LeakageReport,
    /// Records of the frozen benchmark whose canonical form also occurs in this volume's
    /// train split (0 expected: the template families are partitioned).
    pub contamination_vs_benchmark: usize,
}

impl DatasetStats {
    /// True when no contamination was found anywhere.
    pub fn is_clean(&self) -> bool {
        self.isolation.is_clean() && self.contamination_vs_benchmark == 0
    }
}

/// Count the entries of `values`, keeping first-seen order.
fn count_first_seen(values: &[String]) -> Vec<(String, usize)> {
    let mut out: Vec<(String, usize)> = Vec::new();
    for v in values {
        match out.iter_mut().find(|(n, _)| n == v) {
            Some((_, c)) => *c += 1,
            None => out.push((v.clone(), 1)),
        }
    }
    out
}

fn canonical_of(record: &ReasoningRecord) -> String {
    record.canonical()
}

/// Measure one volume.
pub fn stats(stage: &VolumeStage, corpus: &Corpus) -> Result<DatasetStats> {
    if corpus.train.is_empty() {
        return Err(Error::Shape(format!(
            "volume::stats: stage {} has an empty train split",
            stage.name
        )));
    }
    let all: Vec<&ReasoningRecord> =
        corpus.train.iter().chain(&corpus.validation).chain(&corpus.test).collect();

    let mut canonicals: Vec<String> = Vec::new();
    for r in &all {
        let c = canonical_of(r);
        if !canonicals.contains(&c) {
            canonicals.push(c);
        }
    }

    let mut unique_by_split: Vec<(String, usize)> = Vec::new();
    for (name, records) in [
        ("train", &corpus.train),
        ("validation", &corpus.validation),
        ("test", &corpus.test),
    ] {
        let mut seen: Vec<String> = Vec::new();
        for r in records {
            let c = canonical_of(r);
            if !seen.contains(&c) {
                seen.push(c);
            }
        }
        unique_by_split.push((name.to_string(), seen.len()));
    }

    let templates = count_first_seen(
        &all.iter().map(|r| r.template.name().to_string()).collect::<Vec<_>>(),
    );
    let domains =
        count_first_seen(&all.iter().map(|r| r.domain.name().to_string()).collect::<Vec<_>>());

    let mut difficulty: Vec<(u8, usize)> = (1..=5u8).map(|l| (l, 0usize)).collect();
    for r in &all {
        let level = r.difficulty.level();
        if let Some((_, c)) = difficulty.iter_mut().find(|(l, _)| *l == level) {
            *c += 1;
        }
    }

    let mut attempts = 0usize;
    let mut rejected_duplicates = 0usize;
    let mut rejected_unsatisfiable = 0usize;
    let mut per_template_rejection: Vec<TemplateRejection> = Vec::new();
    for b in &corpus.batches {
        attempts += b.attempts;
        rejected_duplicates += b.rejected_duplicates;
        rejected_unsatisfiable += b.rejected_unsatisfiable;
        per_template_rejection.push(TemplateRejection {
            template: b.template.name().to_string(),
            split: b.split.name().to_string(),
            attempts: b.attempts,
            rejected_duplicates: b.rejected_duplicates,
            rejected_unsatisfiable: b.rejected_unsatisfiable,
            produced: b.records.len(),
        });
    }
    let rejection_rate = if attempts == 0 {
        0.0
    } else {
        (rejected_duplicates + rejected_unsatisfiable) as f64 / attempts as f64
    };

    let benchmark = frozen_benchmark()?;
    let mut contamination = 0usize;
    for r in &benchmark.records {
        let c = canonical_of(r);
        let near = r.near_duplicate_key();
        let hit = corpus
            .train
            .iter()
            .any(|t| canonical_of(t) == c || t.near_duplicate_key() == near);
        if hit {
            contamination += 1;
        }
    }

    Ok(DatasetStats {
        stage: stage.name.to_string(),
        per_template: stage.per_template,
        train: corpus.train.len(),
        validation: corpus.validation.len(),
        test: corpus.test.len(),
        unique_canonical: canonicals.len(),
        unique_canonical_by_split: unique_by_split,
        templates,
        domains,
        difficulty,
        attempts,
        rejected_duplicates,
        rejected_unsatisfiable,
        rejection_rate,
        per_template_rejection,
        isolation: corpus.isolation.clone(),
        contamination_vs_benchmark: contamination,
    })
}

/// The frozen benchmark suite: the F13 test split at a fixed size, with its fingerprint.
#[derive(Clone, Debug)]
pub struct FrozenBenchmark {
    /// A stable name for the suite.
    pub name: String,
    /// Problems per template.
    pub per_template: usize,
    /// The held-out records, in generation order.
    pub records: Vec<ReasoningRecord>,
    /// The F13 dataset fingerprint of the suite (stable across runs).
    pub fingerprint: String,
    /// The templates the suite covers.
    pub templates: Vec<String>,
}

/// Build the frozen benchmark suite.
///
/// It is the F13 **test** split of `corpus::generate(24)` — the two held-out template
/// families, the wider value range and the deeper composition — and it is the same on
/// every run because F13's profiles and seeds are fixed constants. The fingerprint is
/// the F13 dataset fingerprint, so a change to the suite would change it.
pub fn frozen_benchmark() -> Result<FrozenBenchmark> {
    let corpus = corpus::generate(FROZEN_BENCHMARK_PER_TEMPLATE)?;
    let dataset = ReasoningDataset::new(
        "scaling-frozen-benchmark",
        Split::Test,
        corpus.test.clone(),
    )?;
    let fingerprint = dataset.identity().fingerprint;
    let mut templates: Vec<String> = Vec::new();
    for r in &corpus.test {
        let n = r.template.name().to_string();
        if !templates.contains(&n) {
            templates.push(n);
        }
    }
    Ok(FrozenBenchmark {
        name: "f13-test-24-per-template".to_string(),
        per_template: FROZEN_BENCHMARK_PER_TEMPLATE,
        records: corpus.test,
        fingerprint,
        templates,
    })
}

/// The isolation report of a volume against the frozen benchmark's own splits.
///
/// The benchmark is a test-only suite, so the check that matters is the one in
/// [`stats`] (`contamination_vs_benchmark`): a benchmark problem may not occur in the
/// volume's training split. This helper is the same check written as a standalone
/// function, for a caller that holds the two record lists and no corpus.
pub fn contamination_against(
    train: &[ReasoningRecord],
    benchmark: &[ReasoningRecord],
) -> Result<usize> {
    if train.is_empty() || benchmark.is_empty() {
        return Err(Error::Shape(
            "volume::contamination_against: an empty record list".to_string(),
        ));
    }
    let mut hits = 0usize;
    for r in benchmark {
        let c = canonical_of(r);
        let near = r.near_duplicate_key();
        if train
            .iter()
            .any(|t| canonical_of(t) == c || t.near_duplicate_key() == near)
        {
            hits += 1;
        }
    }
    Ok(hits)
}

/// The F13 isolation report of three record lists (a convenience wrapper).
pub fn isolation(
    train: &[ReasoningRecord],
    validation: &[ReasoningRecord],
    test: &[ReasoningRecord],
) -> Result<LeakageReport> {
    leakage::check_isolation(train, validation, test)
}

/// The domains a volume's records cover, in first-seen order.
pub fn domains_of(records: &[ReasoningRecord]) -> Vec<Domain> {
    let mut out: Vec<Domain> = Vec::new();
    for r in records {
        if !out.contains(&r.domain) {
            out.push(r.domain);
        }
    }
    out
}
