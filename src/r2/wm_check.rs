//! R2-05 — the independent checker: it re-derives the answer to a query by scanning the
//! stream **backwards** for the decisive write, instead of replaying a state forward.
//!
//! The backward reading of the forward rule is exact:
//!
//! * a write is applied only when its priority is at least the priority of the record it
//!   meets, so the final record of a key is the *last write to that key among the writes
//!   of maximum priority*;
//! * scanning backwards, the first write seen is the latest, and a later (in the scan,
//!   earlier in the stream) write replaces it only when its priority is strictly higher —
//!   exactly "maximum priority, latest among them";
//! * a rename into the tracked name makes the earlier part of the stream talk about the
//!   old name, so the tracked name follows the rename backwards;
//! * a rename out of the tracked name empties it, so nothing earlier belongs to it.
//!
//! The checker shares no code with the forward engine in `wm.rs` beyond the event type.
//! Generated streams only rename to an unused name and never reuse a retired name, so the
//! last two rules cover every generated stream.

use super::wm::{Ans, Ev, ANS_NO, ANS_NONE, ANS_YES};

/// The answer to the query at index `i` of `events`, by backward scan.
///
/// `events[i]` must be the query event itself.
pub fn answer_backward(events: &[Ev], i: usize, q: &Ev) -> Ans {
    match *q {
        Ev::QueryAttr { ent, attr } => {
            let mut target = ent;
            let mut best: Option<(usize, Ans)> = None;
            let mut j = i;
            while j > 0 {
                j -= 1;
                match events[j] {
                    Ev::SetAttr {
                        ent: e,
                        attr: a,
                        val,
                        prio,
                    } if e == target && a == attr => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, val));
                        }
                    }
                    Ev::DelAttr {
                        ent: e,
                        attr: a,
                        prio,
                    } if e == target && a == attr => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, ANS_NONE));
                        }
                    }
                    Ev::Rename { from, to } => {
                        if to == target {
                            target = from;
                        } else if from == target {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            best.map(|(_, a)| a).unwrap_or(ANS_NONE)
        }
        Ev::QueryRel { rel, a, b } => {
            let mut ta = a;
            let mut tb = b;
            let mut best: Option<(usize, Ans)> = None;
            let mut j = i;
            let mut stop = false;
            while j > 0 && !stop {
                j -= 1;
                match events[j] {
                    Ev::AddRel {
                        rel: r,
                        a: x,
                        b: y,
                        prio,
                    } if r == rel && x == ta && y == tb => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, ANS_YES));
                        }
                    }
                    Ev::DelRel {
                        rel: r,
                        a: x,
                        b: y,
                        prio,
                    } if r == rel && x == ta && y == tb => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, ANS_NO));
                        }
                    }
                    Ev::Rename { from, to } => {
                        if to == ta {
                            ta = from;
                        } else if from == ta {
                            stop = true;
                        }
                        if to == tb {
                            tb = from;
                        } else if from == tb {
                            stop = true;
                        }
                    }
                    _ => {}
                }
            }
            best.map(|(_, a)| a).unwrap_or(ANS_NO)
        }
        _ => panic!("answer_backward called on a non-query event"),
    }
}

/// The index of the write that decides the answer to the query at `i`, if any: the latest
/// write of maximum priority to the queried key (following renames). `None` means the
/// query is answered by the initial (empty) state.
pub fn decisive_write(events: &[Ev], i: usize, q: &Ev) -> Option<usize> {
    match *q {
        Ev::QueryAttr { ent, attr } => {
            let mut target = ent;
            let mut best: Option<(usize, usize)> = None;
            let mut j = i;
            while j > 0 {
                j -= 1;
                match events[j] {
                    Ev::SetAttr {
                        ent: e, attr: a, prio, ..
                    }
                    | Ev::DelAttr {
                        ent: e, attr: a, prio, ..
                    } if e == target && a == attr => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, j));
                        }
                    }
                    Ev::Rename { from, to } => {
                        if to == target {
                            target = from;
                        } else if from == target {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            best.map(|(_, k)| k)
        }
        Ev::QueryRel { rel, a, b } => {
            let mut ta = a;
            let mut tb = b;
            let mut best: Option<(usize, usize)> = None;
            let mut j = i;
            let mut stop = false;
            while j > 0 && !stop {
                j -= 1;
                match events[j] {
                    Ev::AddRel {
                        rel: r,
                        a: x,
                        b: y,
                        prio,
                    }
                    | Ev::DelRel {
                        rel: r,
                        a: x,
                        b: y,
                        prio,
                    } if r == rel && x == ta && y == tb => {
                        if best.map_or(true, |(p, _)| prio > p) {
                            best = Some((prio, j));
                        }
                    }
                    Ev::Rename { from, to } => {
                        if to == ta {
                            ta = from;
                        } else if from == ta {
                            stop = true;
                        }
                        if to == tb {
                            tb = from;
                        } else if from == tb {
                            stop = true;
                        }
                    }
                    _ => {}
                }
            }
            best.map(|(_, k)| k)
        }
        _ => panic!("decisive_write called on a non-query event"),
    }
}

/// Check one stream: recompute every query answer by the backward scan and compare it with
/// the given answers. Returns the number of queries that agreed.
pub fn check_stream(events: &[Ev], queries: &[usize], answers: &[Ans]) -> usize {
    let mut ok = 0;
    for (k, &i) in queries.iter().enumerate() {
        if answer_backward(events, i, &events[i]) == answers[k] {
            ok += 1;
        }
    }
    ok
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn backward_matches_forward_on_a_small_case() {
        let evs = vec![
            Ev::SetAttr {
                ent: 0,
                attr: 1,
                val: 2,
                prio: 0,
            },
            Ev::SetAttr {
                ent: 0,
                attr: 1,
                val: 3,
                prio: 2,
            },
            Ev::SetAttr {
                ent: 0,
                attr: 1,
                val: 1,
                prio: 1,
            },
            Ev::QueryAttr { ent: 0, attr: 1 },
        ];
        let (a, idx) = super::super::wm::replay(&evs);
        assert_eq!(a, vec![3]);
        assert_eq!(answer_backward(&evs, idx[0], &evs[idx[0]]), 3);
        assert_eq!(decisive_write(&evs, idx[0], &evs[idx[0]]), Some(1));
    }
}
