//! F13 — the verified generators.
//!
//! A generator turns a [`SplitProfile`] + a [`Template`] + a count into
//! [`ReasoningRecord`]s. Three properties are structural, not conventions:
//!
//! 1. **Determinism.** The RNG is `data::sampler::SplitMix64` seeded from the profile's
//!    per-template seed, so the same `(profile, template, count)` always yields the same
//!    records, in the same order, on any machine.
//! 2. **Oracle verification.** Every record is built through
//!    [`ReasoningRecord::verified`], which recomputes the answer with the independent
//!    oracle. A disagreement aborts the whole call — a wrong answer cannot be emitted.
//! 3. **Deduplication.** A canonical form already produced in the call is rejected and
//!    counted, so one batch never repeats a problem.
//!
//! Two generators exist in F13: [`arithmetic::ArithmeticGenerator`] (four templates) and
//! [`linear_eq::LinearEquationGenerator`] (three templates). No generator exists for the
//! other seven domains — the schema names them, nothing fabricates data for them.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §3.

pub mod arithmetic;
pub mod linear_eq;

use crate::core::{Error, Result};
use crate::data::dataset::Split;

use super::schema::{GeneratorId, ReasoningRecord, Template};
use super::split::SplitProfile;

/// What one generator call produced, with its rejection counters.
#[derive(Clone, Debug)]
pub struct GeneratedBatch {
    /// The split the batch was generated for.
    pub split: Split,
    /// The template family every record belongs to.
    pub template: Template,
    /// The records, in generation order.
    pub records: Vec<ReasoningRecord>,
    /// How many candidate draws were made (including rejected ones).
    pub attempts: usize,
    /// Candidates rejected because the canonical form was already produced in this call.
    pub rejected_duplicates: usize,
    /// Candidates rejected because the template's constraints could not be met.
    pub rejected_unsatisfiable: usize,
}

/// A deterministic, oracle-verified problem generator.
pub trait Generator {
    /// The generator name recorded in every record it produces.
    fn name(&self) -> &'static str;

    /// The generator version recorded in every record it produces.
    fn version(&self) -> u32;

    /// The template families this generator can produce.
    fn templates(&self) -> &'static [Template];

    /// Produce `count` distinct verified records for `template` under `profile`.
    ///
    /// The call is `Err` when the profile does not allow the template, when `count` is
    /// zero, when the oracle disagrees with the generator, or when fewer than `count`
    /// distinct problems could be produced within the attempt budget.
    fn generate(
        &self,
        profile: &SplitProfile,
        template: Template,
        count: usize,
    ) -> Result<GeneratedBatch>;

    /// The generator identity.
    fn id(&self) -> Result<GeneratorId> {
        GeneratorId::new(self.name(), self.version())
    }

    /// Produce `count` records for every template the profile allows, in template order.
    fn generate_profile(
        &self,
        profile: &SplitProfile,
        count: usize,
    ) -> Result<Vec<GeneratedBatch>> {
        profile.validate()?;
        let mut out: Vec<GeneratedBatch> = Vec::new();
        for template in Template::all() {
            if profile.allows(template) && self.templates().contains(&template) {
                out.push(self.generate(profile, template, count)?);
            }
        }
        Ok(out)
    }
}

/// The attempt budget of one generation call: `count * 128 + 512` candidate draws.
/// A call that cannot fill the budget with distinct problems is `Error::Shape`.
pub fn attempt_budget(count: usize) -> usize {
    count.saturating_mul(128).saturating_add(512)
}

/// The shared guard every generator call starts with.
pub(crate) fn check_request(
    generator_name: &str,
    templates: &[Template],
    profile: &SplitProfile,
    template: Template,
    count: usize,
) -> Result<()> {
    profile.validate()?;
    if !templates.contains(&template) {
        return Err(Error::State(format!(
            "generator `{generator_name}` cannot produce template {}",
            template.name()
        )));
    }
    if !profile.allows(template) {
        return Err(Error::State(format!(
            "split `{}` does not allow template {}",
            profile.split.name(),
            template.name()
        )));
    }
    if count == 0 {
        return Err(Error::Shape("generation count is zero".into()));
    }
    Ok(())
}

/// The stable record identifier: `generator:template:split:ordinal`.
pub(crate) fn record_id(
    generator: &str,
    template: Template,
    split: Split,
    ordinal: usize,
) -> String {
    format!(
        "{}:{}:{}:{:06}",
        generator,
        template.name(),
        split.name(),
        ordinal
    )
}
