//! F13 — the curriculum: stages, quotas and the anti-domination rule.
//!
//! Four stages, ordered by difficulty, mirroring the task's "primitives, combine skills
//! progressively, then unseen compositions and difficulty extrapolation":
//!
//! | stage | name | difficulty | skills |
//! | --- | --- | --- | --- |
//! | 0 | `primitives` | 1 | addition, subtraction |
//! | 1 | `single_skill_composition` | 2 | addition, subtraction, multiplication |
//! | 2 | `multi_skill_composition` | 3 | + exact division, linear equation |
//! | 3 | `unseen_composition_and_extrapolation` | 4–5 | all of the above, held-out templates |
//!
//! A record's stage is a pure function of its difficulty ([`stage_of_level`]), so the
//! curriculum never needs a per-record label.
//!
//! [`balanced_schedule`] allocates a budget across domains by weight with the
//! largest-remainder method, then splits each domain evenly across the requested
//! difficulty levels. [`check_difficulty_balance`] is the guard against easy high-volume
//! tasks dominating: it fails when any one difficulty level exceeds a given share of the
//! total.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §5.

use crate::core::{Error, Result};

use super::schema::{Difficulty, Domain, ReasoningRecord, Skill, MAX_DIFFICULTY, MIN_DIFFICULTY};

/// One curriculum stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stage {
    /// The stage index, ascending from 0.
    pub index: u8,
    /// The stable stage name.
    pub name: &'static str,
    /// The difficulty levels this stage covers (inclusive).
    pub difficulty: (u8, u8),
    /// The skills this stage introduces or exercises.
    pub skills: &'static [Skill],
    /// One sentence on what the stage is for.
    pub description: &'static str,
}

/// The four stages, in order.
pub const STAGES: [Stage; 4] = [
    Stage {
        index: 0,
        name: "primitives",
        difficulty: (1, 1),
        skills: &[Skill::Addition, Skill::Subtraction],
        description: "one-step arithmetic on small integers; the first skills only",
    },
    Stage {
        index: 1,
        name: "single_skill_composition",
        difficulty: (2, 2),
        skills: &[Skill::Addition, Skill::Subtraction, Skill::Multiplication],
        description: "two-step expressions that combine one new skill with the primitives",
    },
    Stage {
        index: 2,
        name: "multi_skill_composition",
        difficulty: (3, 3),
        skills: &[
            Skill::Addition,
            Skill::Subtraction,
            Skill::Multiplication,
            Skill::ExactDivision,
            Skill::Nesting,
            Skill::LinearEquation,
        ],
        description: "nested expressions and one-variable equations that chain several skills",
    },
    Stage {
        index: 3,
        name: "unseen_composition_and_extrapolation",
        difficulty: (4, 5),
        skills: &[
            Skill::Addition,
            Skill::Subtraction,
            Skill::Multiplication,
            Skill::ExactDivision,
            Skill::Nesting,
            Skill::LinearEquation,
            Skill::IntegerSolution,
            Skill::RationalSolution,
            Skill::NegativeSolution,
        ],
        description: "held-out templates, wider value ranges and deeper compositions",
    },
];

/// The stages, in order.
pub fn stages() -> &'static [Stage] {
    &STAGES
}

/// The stage a difficulty level belongs to: a pure function of the level.
pub fn stage_of_level(level: u8) -> Result<&'static Stage> {
    for stage in STAGES.iter() {
        if level >= stage.difficulty.0 && level <= stage.difficulty.1 {
            return Ok(stage);
        }
    }
    Err(Error::Shape(format!(
        "difficulty {level} is outside {MIN_DIFFICULTY}..={MAX_DIFFICULTY}"
    )))
}

/// The stage a record belongs to.
pub fn stage_of(record: &ReasoningRecord) -> Result<&'static Stage> {
    stage_of_level(record.difficulty.level())
}

/// One quota of the schedule: `count` examples of `difficulty` in `domain`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Quota {
    /// The domain.
    pub domain: Domain,
    /// The difficulty level, in `1..=5`.
    pub difficulty: u8,
    /// How many examples to draw.
    pub count: usize,
}

/// Distribute `total` across `weights` by the largest-remainder method.
///
/// Every share is `floor(total * w / sum_w)`; the leftover units go one each to the
/// entries with the largest fractional remainder, ties broken by earlier index. The
/// shares therefore always sum to exactly `total`, and every entry with a positive
/// weight gets at least one unit when `total >= weights.len()`.
pub fn largest_remainder(total: usize, weights: &[u32]) -> Result<Vec<usize>> {
    if weights.is_empty() {
        return Err(Error::Shape("no weight to distribute over".into()));
    }
    let sum: u64 = weights.iter().map(|w| *w as u64).sum();
    if sum == 0 {
        return Err(Error::Shape("weights sum to zero".into()));
    }
    let mut shares: Vec<usize> = Vec::with_capacity(weights.len());
    let mut remainders: Vec<(usize, u64)> = Vec::with_capacity(weights.len());
    let mut assigned = 0usize;
    for (i, w) in weights.iter().enumerate() {
        let num = total as u64 * *w as u64;
        let share = (num / sum) as usize;
        shares.push(share);
        assigned += share;
        remainders.push((i, num % sum));
    }
    let mut leftover = total.saturating_sub(assigned);
    remainders.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut k = 0usize;
    while leftover > 0 && k < remainders.len() {
        shares[remainders[k].0] += 1;
        leftover -= 1;
        k += 1;
    }
    Ok(shares)
}

/// A balanced schedule: `total` examples spread over `domains` by weight, and inside each
/// domain spread evenly over `difficulties`.
///
/// The result contains only quotas with a non-zero count, in domain order and then
/// difficulty order. The counts always sum to `total`.
pub fn balanced_schedule(
    total: usize,
    domains: &[(Domain, u32)],
    difficulties: &[u8],
) -> Result<Vec<Quota>> {
    if total == 0 {
        return Err(Error::Shape("schedule total is zero".into()));
    }
    if domains.is_empty() {
        return Err(Error::Shape("schedule has no domain".into()));
    }
    if difficulties.is_empty() {
        return Err(Error::Shape("schedule has no difficulty level".into()));
    }
    for (i, (d, _)) in domains.iter().enumerate() {
        if domains[..i].iter().any(|(other, _)| other == d) {
            return Err(Error::State(format!(
                "schedule lists domain {} twice",
                d.name()
            )));
        }
    }
    for level in difficulties {
        if !(MIN_DIFFICULTY..=MAX_DIFFICULTY).contains(level) {
            return Err(Error::Shape(format!(
                "difficulty {level} is outside {MIN_DIFFICULTY}..={MAX_DIFFICULTY}"
            )));
        }
    }
    let weights: Vec<u32> = domains.iter().map(|(_, w)| *w).collect();
    let domain_shares = largest_remainder(total, &weights)?;
    let even: Vec<u32> = difficulties.iter().map(|_| 1u32).collect();
    let mut quotas: Vec<Quota> = Vec::new();
    for ((domain, _), share) in domains.iter().zip(domain_shares.iter()) {
        let per_level = largest_remainder(*share, &even)?;
        for (level, count) in difficulties.iter().zip(per_level.iter()) {
            if *count > 0 {
                quotas.push(Quota { domain: *domain, difficulty: *level, count: *count });
            }
        }
    }
    Ok(quotas)
}

/// The total number of examples in a schedule.
pub fn quota_total(quotas: &[Quota]) -> usize {
    quotas.iter().map(|q| q.count).sum()
}

/// The share of the schedule that each difficulty level holds, in percent (rounded up).
pub fn difficulty_share_percent(quotas: &[Quota]) -> Vec<(u8, u32)> {
    let total = quota_total(quotas);
    if total == 0 {
        return Vec::new();
    }
    let mut out: Vec<(u8, u32)> = Vec::new();
    for q in quotas {
        match out.iter_mut().find(|(level, _)| *level == q.difficulty) {
            Some((_, count)) => *count += q.count as u32,
            None => out.push((q.difficulty, q.count as u32)),
        }
    }
    out.sort_by_key(|(level, _)| *level);
    out.into_iter()
        .map(|(level, count)| {
            let pct = (count as u64 * 100 + total as u64 - 1) / total as u64;
            (level, pct as u32)
        })
        .collect()
}

/// Fail when any one difficulty level holds more than `max_percent` of the schedule.
///
/// This is the "avoid letting easy high-volume tasks dominate" rule: a schedule where
/// level 1 is 80% of the examples is rejected.
pub fn check_difficulty_balance(quotas: &[Quota], max_percent: u32) -> Result<()> {
    for (level, pct) in difficulty_share_percent(quotas) {
        if pct > max_percent {
            return Err(Error::State(format!(
                "difficulty {level} holds {pct}% of the schedule, above the {max_percent}% cap"
            )));
        }
    }
    Ok(())
}

/// The difficulty level a quota is for, as a validated [`Difficulty`].
pub fn quota_difficulty(q: &Quota) -> Result<Difficulty> {
    Difficulty::new(q.difficulty)
}
