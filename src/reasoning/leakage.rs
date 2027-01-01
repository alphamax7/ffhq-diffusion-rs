//! F13 — leakage and duplication checks.
//!
//! Three defects are checked, and all three are reported rather than silently repaired:
//!
//! 1. **Template-family leakage** — the same [`Template`] family appears in two splits.
//!    The split profiles partition the template families, so this can only happen if a
//!    profile is misconfigured; the check catches it.
//! 2. **Canonical duplication** — the same canonical problem (`Problem::canonical`) occurs
//!    twice, within a split or across splits.
//! 3. **Near-duplicate leakage** — the same template + value multiset
//!    (`ReasoningRecord::near_duplicate_key`) occurs in two splits. `(3+4)` and `(4+3)`
//!    share a key, so a commuted copy of a training problem cannot hide in the test set.
//!
//! [`deduplicate`] removes exact canonical duplicates from a record list (keeping the
//! first) and returns the count removed.
//!
//! See `docs/REASONING_DATA_CONTRACT.md` §4.

use crate::core::{Error, Result};
use crate::data::dataset::Split;

use super::schema::ReasoningRecord;

/// What the isolation check found. An empty report is a clean split.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LeakageReport {
    /// Template families that occur in more than one split.
    pub shared_templates: Vec<String>,
    /// Canonical problem forms that occur in more than one split.
    pub cross_split_canonical: Vec<String>,
    /// Near-duplicate keys that occur in more than one split.
    pub cross_split_near_duplicates: Vec<String>,
    /// Record ids that occur more than once anywhere.
    pub duplicate_ids: Vec<String>,
    /// Canonical problem forms that occur more than once inside one split.
    pub within_split_canonical_duplicates: Vec<String>,
}

impl LeakageReport {
    /// True when nothing was found.
    pub fn is_clean(&self) -> bool {
        self.shared_templates.is_empty()
            && self.cross_split_canonical.is_empty()
            && self.cross_split_near_duplicates.is_empty()
            && self.duplicate_ids.is_empty()
            && self.within_split_canonical_duplicates.is_empty()
    }

    /// A stable multi-line text form for a report or a progress record.
    pub fn to_text(&self) -> String {
        format!(
            "shared_templates={}\ncross_split_canonical={}\ncross_split_near_duplicates={}\n\
             duplicate_ids={}\nwithin_split_canonical_duplicates={}\n",
            self.shared_templates.len(),
            self.cross_split_canonical.len(),
            self.cross_split_near_duplicates.len(),
            self.duplicate_ids.len(),
            self.within_split_canonical_duplicates.len()
        )
    }
}

/// Values that occur in more than one of the per-split lists.
fn shared_between(per_split: &[Vec<String>]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for (i, list) in per_split.iter().enumerate() {
        for v in list {
            let elsewhere = per_split
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && other.contains(v));
            if elsewhere && !out.contains(v) {
                out.push(v.clone());
            }
        }
    }
    out
}

fn collect_unique(values: Vec<String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for v in values {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

/// Check that three splits do not share a template family, a canonical problem, a
/// near-duplicate key or a record id.
///
/// A record whose `split` field disagrees with the list it was passed in is
/// `Error::State` — the check refuses to reason about a mislabelled corpus.
pub fn check_isolation(
    train: &[ReasoningRecord],
    validation: &[ReasoningRecord],
    test: &[ReasoningRecord],
) -> Result<LeakageReport> {
    let parts: [(&[ReasoningRecord], Split); 3] = [
        (train, Split::Train),
        (validation, Split::Validation),
        (test, Split::Test),
    ];

    let mut templates: Vec<Vec<String>> = Vec::new();
    let mut canonicals: Vec<Vec<String>> = Vec::new();
    let mut near: Vec<Vec<String>> = Vec::new();
    let mut all_ids: Vec<String> = Vec::new();
    let mut within_dups: Vec<String> = Vec::new();

    for (records, split) in parts.iter() {
        let mut t: Vec<String> = Vec::new();
        let mut c: Vec<String> = Vec::new();
        let mut n: Vec<String> = Vec::new();
        for r in records.iter() {
            if r.split != *split {
                return Err(Error::State(format!(
                    "record `{}` says split {} but was passed as {}",
                    r.id,
                    r.split.name(),
                    split.name()
                )));
            }
            if !t.contains(&r.template.name().to_string()) {
                t.push(r.template.name().to_string());
            }
            let canonical = r.canonical();
            if c.contains(&canonical) {
                within_dups.push(canonical.clone());
            } else {
                c.push(canonical);
            }
            let key = r.near_duplicate_key();
            if !n.contains(&key) {
                n.push(key);
            }
            all_ids.push(r.id.clone());
        }
        templates.push(t);
        canonicals.push(c);
        near.push(n);
    }

    let shared_templates = shared_between(&templates);
    let cross_split_canonical = shared_between(&canonicals);
    let cross_split_near_duplicates = shared_between(&near);

    let mut duplicate_ids: Vec<String> = Vec::new();
    for (i, id) in all_ids.iter().enumerate() {
        if all_ids[..i].contains(id) && !duplicate_ids.contains(id) {
            duplicate_ids.push(id.clone());
        }
    }

    Ok(LeakageReport {
        shared_templates,
        cross_split_canonical,
        cross_split_near_duplicates,
        duplicate_ids,
        within_split_canonical_duplicates: collect_unique(within_dups),
    })
}

/// Remove records whose canonical form was already seen, keeping the first occurrence.
/// Returns the kept records and the number removed.
pub fn deduplicate(records: Vec<ReasoningRecord>) -> (Vec<ReasoningRecord>, usize) {
    let mut seen: Vec<String> = Vec::new();
    let mut kept: Vec<ReasoningRecord> = Vec::new();
    let mut removed = 0usize;
    for r in records {
        let canonical = r.canonical();
        if seen.contains(&canonical) {
            removed += 1;
        } else {
            seen.push(canonical);
            kept.push(r);
        }
    }
    (kept, removed)
}
