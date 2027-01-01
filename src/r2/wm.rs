//! R2-05 — explicit working memory and state tracking: the symbolic environment.
//!
//! A **world state** is a finite set of records about entities:
//!
//! * an attribute record `(entity, attribute) -> (value, priority)`,
//! * a relation record `(relation, entity, entity) -> (present, priority)`.
//!
//! A **stream** is a sequence of events: writes (`set_attr`, `del_attr`, `add_rel`,
//! `del_rel`), entity renames (`rename`), read-only distractors (`distract`) and queries
//! (`query_attr`, `query_rel`). A query is answered from the state reached by applying
//! every earlier event **in order**, so the answer to a query at position `i` depends on
//! events far earlier than `i` — this is the working-memory demand of the task.
//!
//! ## Semantics (explicit)
//!
//! **Order.** Events apply in stream order.
//!
//! **Precedence.** Every write carries a priority in `0..N_PRIO`. A write to a key whose
//! current record has a *strictly higher* priority is ignored. An equal or higher priority
//! replaces the record, so an equal-priority later write wins. A deletion writes a
//! tombstone under the same rule: it erases the value but leaves a priority behind that
//! later lower-priority writes cannot override.
//!
//! **Rename.** `rename(from, to)` moves every record whose entity is `from` to `to`. On a
//! collision the higher-priority record survives and an equal-priority collision keeps the
//! record that was already at `to`. The name `from` is left with no records. (Generated
//! streams only rename to an unused name, so no collision arises there; the merge rule is
//! still implemented and unit-tested.)
//!
//! **Closed world.** `query_attr` answers `NONE` when the entity has no *current* value
//! for that attribute — whether it was never written or it was deleted. `query_rel`
//! answers `NO` when the relation does not hold. Absence of a record is a definite
//! negative; the evaluator never answers "unknown". [`State::query_open_world`] shows the
//! open-world reading of the same state (no record at all ⇒ unknown), which is *not* used
//! for labels.
//!
//! The reference is this module: [`replay`] applies the stream and evaluates every query.
//! It never sees a learned model. `wm_check` re-derives the same answers by a different
//! method (a backward scan for the decisive write) as an independent checker.

use std::collections::BTreeMap;

/// Number of entity slots in the identifier space.
pub const N_ENT: usize = 8;
/// Number of attribute names.
pub const N_ATTR: usize = 3;
/// Number of attribute values.
pub const N_VAL: usize = 4;
/// Number of relation names.
pub const N_REL: usize = 4;
/// Number of priority levels (`0..N_PRIO`).
pub const N_PRIO: usize = 3;

/// The answer alphabet: the values `0..N_VAL`, then `NONE`, `YES`, `NO`.
pub const N_ANS: usize = N_VAL + 3;
/// The "no current value" answer.
pub const ANS_NONE: usize = N_VAL;
/// The relation-holds answer.
pub const ANS_YES: usize = N_VAL + 1;
/// The relation-does-not-hold answer.
pub const ANS_NO: usize = N_VAL + 2;

/// An answer, as an index into the answer alphabet.
pub type Ans = usize;

/// The canonical text of an answer.
pub fn ans_text(a: Ans) -> String {
    match a {
        0..=3 => format!("v{a}"),
        ANS_NONE => "none".to_string(),
        ANS_YES => "yes".to_string(),
        _ => "no".to_string(),
    }
}

/// One event of a stream. Entity fields hold *slots* in `0..N_ENT`, attribute fields hold
/// attribute names in `0..N_ATTR`, value fields hold values in `0..N_VAL`, relation fields
/// hold relation names in `0..N_REL` and priority fields hold priorities in `0..N_PRIO`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ev {
    /// `set_attr(ent, attr, val, prio)`.
    SetAttr {
        /// Entity slot.
        ent: usize,
        /// Attribute name.
        attr: usize,
        /// New value.
        val: usize,
        /// Write priority.
        prio: usize,
    },
    /// `del_attr(ent, attr, prio)`.
    DelAttr {
        /// Entity slot.
        ent: usize,
        /// Attribute name.
        attr: usize,
        /// Write priority.
        prio: usize,
    },
    /// `add_rel(rel, a, b, prio)`.
    AddRel {
        /// Relation name.
        rel: usize,
        /// First entity slot.
        a: usize,
        /// Second entity slot.
        b: usize,
        /// Write priority.
        prio: usize,
    },
    /// `del_rel(rel, a, b, prio)`.
    DelRel {
        /// Relation name.
        rel: usize,
        /// First entity slot.
        a: usize,
        /// Second entity slot.
        b: usize,
        /// Write priority.
        prio: usize,
    },
    /// `rename(from, to)`.
    Rename {
        /// Old entity slot.
        from: usize,
        /// New entity slot.
        to: usize,
    },
    /// `query_attr(ent, attr)` — a read, no state change.
    QueryAttr {
        /// Entity slot.
        ent: usize,
        /// Attribute name.
        attr: usize,
    },
    /// `query_rel(rel, a, b)` — a read, no state change.
    QueryRel {
        /// Relation name.
        rel: usize,
        /// First entity slot.
        a: usize,
        /// Second entity slot.
        b: usize,
    },
    /// A read-only distractor: an event that mentions an entity and changes nothing.
    Distract {
        /// Entity slot.
        ent: usize,
    },
}

/// The eight event kinds, as an index (the first eight features of an event encoding).
pub const EV_KINDS: usize = 8;

impl Ev {
    /// The kind index of the event.
    pub fn kind(&self) -> usize {
        match self {
            Ev::SetAttr { .. } => 0,
            Ev::DelAttr { .. } => 1,
            Ev::AddRel { .. } => 2,
            Ev::DelRel { .. } => 3,
            Ev::Rename { .. } => 4,
            Ev::QueryAttr { .. } => 5,
            Ev::QueryRel { .. } => 6,
            Ev::Distract { .. } => 7,
        }
    }

    /// True when the event is a query.
    pub fn is_query(&self) -> bool {
        matches!(self, Ev::QueryAttr { .. } | Ev::QueryRel { .. })
    }

    /// True when the event can change the state.
    pub fn is_write(&self) -> bool {
        matches!(
            self,
            Ev::SetAttr { .. }
                | Ev::DelAttr { .. }
                | Ev::AddRel { .. }
                | Ev::DelRel { .. }
                | Ev::Rename { .. }
        )
    }

    /// The canonical text of the event, with entity slots printed as `e<slot>`.
    pub fn to_text(&self) -> String {
        match self {
            Ev::SetAttr {
                ent,
                attr,
                val,
                prio,
            } => format!("set e{ent}.a{attr} = v{val} @p{prio}"),
            Ev::DelAttr { ent, attr, prio } => format!("del e{ent}.a{attr} @p{prio}"),
            Ev::AddRel { rel, a, b, prio } => format!("add r{rel}(e{a},e{b}) @p{prio}"),
            Ev::DelRel { rel, a, b, prio } => format!("del r{rel}(e{a},e{b}) @p{prio}"),
            Ev::Rename { from, to } => format!("rename e{from} -> e{to}"),
            Ev::QueryAttr { ent, attr } => format!("? e{ent}.a{attr}"),
            Ev::QueryRel { rel, a, b } => format!("? r{rel}(e{a},e{b})"),
            Ev::Distract { ent } => format!("ping e{ent}"),
        }
    }
}

/// The world state: the records reached by applying the events so far.
///
/// `attr` maps `(entity, attribute) -> (Some(value) | None, priority)`; `None` is a
/// tombstone. `rel` maps `(relation, a, b) -> (present, priority)`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// Attribute records, including tombstones.
    pub attr: BTreeMap<(usize, usize), (Option<usize>, usize)>,
    /// Relation records, including absent ones.
    pub rel: BTreeMap<(usize, usize, usize), (bool, usize)>,
}

impl State {
    /// The empty state.
    pub fn new() -> State {
        State::default()
    }

    /// Apply one event, in order. Queries and distractors do not change the state.
    pub fn apply(&mut self, ev: &Ev) {
        match *ev {
            Ev::SetAttr {
                ent,
                attr,
                val,
                prio,
            } => self.write_attr(ent, attr, Some(val), prio),
            Ev::DelAttr { ent, attr, prio } => self.write_attr(ent, attr, None, prio),
            Ev::AddRel { rel, a, b, prio } => self.write_rel(rel, a, b, true, prio),
            Ev::DelRel { rel, a, b, prio } => self.write_rel(rel, a, b, false, prio),
            Ev::Rename { from, to } => self.rename(from, to),
            Ev::QueryAttr { .. } | Ev::QueryRel { .. } | Ev::Distract { .. } => {}
        }
    }

    /// Apply a whole prefix of events.
    pub fn after(events: &[Ev]) -> State {
        let mut s = State::new();
        for e in events {
            s.apply(e);
        }
        s
    }

    fn write_attr(&mut self, ent: usize, attr: usize, val: Option<usize>, prio: usize) {
        let key = (ent, attr);
        match self.attr.get(&key) {
            // a write below the current record's priority is ignored
            Some(&(_, p)) if p > prio => {}
            _ => {
                self.attr.insert(key, (val, prio));
            }
        }
    }

    fn write_rel(&mut self, rel: usize, a: usize, b: usize, present: bool, prio: usize) {
        let key = (rel, a, b);
        match self.rel.get(&key) {
            Some(&(_, p)) if p > prio => {}
            _ => {
                self.rel.insert(key, (present, prio));
            }
        }
    }

    fn rename(&mut self, from: usize, to: usize) {
        if from == to {
            return;
        }
        let keys: Vec<(usize, usize)> = self.attr.keys().cloned().filter(|k| k.0 == from).collect();
        for k in keys {
            let rec = match self.attr.remove(&k) {
                Some(r) => r,
                None => continue,
            };
            let dst = (to, k.1);
            match self.attr.get(&dst) {
                // the record already at `to` keeps the key on a priority tie
                Some(&(_, p)) if p >= rec.1 => {}
                _ => {
                    self.attr.insert(dst, rec);
                }
            }
        }
        let keys: Vec<(usize, usize, usize)> = self
            .rel
            .keys()
            .cloned()
            .filter(|k| k.1 == from || k.2 == from)
            .collect();
        for k in keys {
            let rec = match self.rel.remove(&k) {
                Some(r) => r,
                None => continue,
            };
            let dst = (
                k.0,
                if k.1 == from { to } else { k.1 },
                if k.2 == from { to } else { k.2 },
            );
            match self.rel.get(&dst) {
                Some(&(_, p)) if p >= rec.1 => {}
                _ => {
                    self.rel.insert(dst, rec);
                }
            }
        }
    }

    /// The **closed-world** answer to a query event: an absent or deleted record is a
    /// definite negative (`NONE` for an attribute, `NO` for a relation).
    pub fn query(&self, ev: &Ev) -> Ans {
        match *ev {
            Ev::QueryAttr { ent, attr } => match self.attr.get(&(ent, attr)) {
                Some(&(Some(v), _)) => v,
                _ => ANS_NONE,
            },
            Ev::QueryRel { rel, a, b } => match self.rel.get(&(rel, a, b)) {
                Some(&(true, _)) => ANS_YES,
                _ => ANS_NO,
            },
            _ => panic!("State::query called on a non-query event"),
        }
    }

    /// The **open-world** answer to a query event: `None` when there is no record at all.
    /// This reading is *not* used for the labels; it is here to make the difference
    /// between the two semantics explicit. A tombstone still answers negatively (the fact
    /// was explicitly deleted).
    pub fn query_open_world(&self, ev: &Ev) -> Option<Ans> {
        match *ev {
            Ev::QueryAttr { ent, attr } => self.attr.get(&(ent, attr)).map(|r| match r.0 {
                Some(v) => v,
                None => ANS_NONE,
            }),
            Ev::QueryRel { rel, a, b } => self.rel.get(&(rel, a, b)).map(|r| {
                if r.0 {
                    ANS_YES
                } else {
                    ANS_NO
                }
            }),
            _ => None,
        }
    }
}

/// The reference: replay the stream and answer every query event, in order.
///
/// Returns the answers and the index of the query events. This is the label source; it
/// uses only the event stream.
pub fn replay(events: &[Ev]) -> (Vec<Ans>, Vec<usize>) {
    let mut st = State::new();
    let mut answers = Vec::new();
    let mut idx = Vec::new();
    for (i, e) in events.iter().enumerate() {
        if e.is_query() {
            answers.push(st.query(e));
            idx.push(i);
        } else {
            st.apply(e);
        }
    }
    (answers, idx)
}

/// The state reached by the prefix `events[..i]` (the online view at step `i`).
pub fn state_at(events: &[Ev], i: usize) -> State {
    State::after(&events[..i])
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn ordering_and_overwrite() {
        let evs = vec![
            Ev::SetAttr {
                ent: 1,
                attr: 0,
                val: 2,
                prio: 1,
            },
            Ev::SetAttr {
                ent: 1,
                attr: 0,
                val: 3,
                prio: 1,
            },
            Ev::QueryAttr { ent: 1, attr: 0 },
        ];
        let (a, _) = replay(&evs);
        assert_eq!(a, vec![3]);
    }

    #[test]
    fn precedence_beats_order() {
        let evs = vec![
            Ev::SetAttr {
                ent: 1,
                attr: 0,
                val: 2,
                prio: 2,
            },
            Ev::SetAttr {
                ent: 1,
                attr: 0,
                val: 3,
                prio: 1,
            },
            Ev::QueryAttr { ent: 1, attr: 0 },
        ];
        assert_eq!(replay(&evs).0, vec![2]);
    }

    #[test]
    fn closed_world_negative() {
        let evs = vec![Ev::QueryAttr { ent: 0, attr: 0 }];
        assert_eq!(replay(&evs).0, vec![ANS_NONE]);
        let s = State::new();
        assert_eq!(s.query_open_world(&evs[0]), None);
    }
}
