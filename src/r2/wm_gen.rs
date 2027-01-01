//! R2-05 — deterministic stream generator, splits and fingerprints.
//!
//! A stream is built **around one primary query**: the generator picks a delay `d` and a
//! decisive write index `wi = (len - 1) - 1 - d`, writes the queried key at `wi`, fills the
//! `d` positions between `wi` and the query with events that do not touch the queried key
//! (the irrelevant events), and fills the prefix before `wi` with arbitrary writes,
//! distractors and possibly one rename of the queried entity. The decisive write carries a
//! priority; when it is above 0 a *dominated* write to the same key is placed inside the
//! delay window, so the stream contains a conflicting update that must be ignored.
//!
//! Every generated stream is replayed by the reference engine (`wm::replay`) and
//! re-checked by the backward checker (`wm_check`); a stream whose answers disagree, or
//! whose measured delay falls outside the split's range, is regenerated.
//!
//! Splits (generator version [`GENERATOR_VERSION_W`], seed [`SEED_W`]):
//!
//! | split | construction |
//! | --- | --- |
//! | `train` | 6–12 events, 2–4 entities, 1–2 relation names from `{r0,r1,r2}`, delay 0–6 |
//! | `val` | the train distribution, its own seed |
//! | `long_sequence_holdout` | 20–32 events (train: ≤ 12) |
//! | `entity_count_holdout` | 6–8 entities (train: ≤ 4) |
//! | `relation_combination_holdout` | the set of relation names used in the stream contains `r3` and therefore never occurs in train; every query is a relation query |
//! | `delay_holdout` | the decisive write is ≥ 8 events before the query (train: ≤ 6) |
//! | `paired` | pairs of streams that differ in exactly one event — the decisive write — and have different answers |
//!
//! Entity identifiers are randomised per stream: the used slots are a random subset of
//! `0..N_ENT` in a random order, so no slot is privileged. Irrelevant events are placed at
//! random positions in the delay window.

use std::collections::BTreeSet;

use crate::data::sampler::SplitMix64;

use super::wm::{Ans, Ev, ANS_NONE, N_ATTR, N_ENT, N_PRIO, N_VAL};
use super::wm_check::{answer_backward, check_stream, decisive_write};

/// Version of the R2-05 generator.
pub const GENERATOR_VERSION_W: u32 = 1;
/// Seed of the R2-05 stream draw.
pub const SEED_W: u64 = 0x5235_3035_3031;

/// Split names in a fixed order.
pub const SPLITS_W: [&str; 7] = [
    "train",
    "val",
    "long_sequence_holdout",
    "entity_count_holdout",
    "relation_combination_holdout",
    "delay_holdout",
    "paired",
];

/// Number of streams per split (`paired` is generated in pairs, so it holds 400 streams =
/// 200 pairs).
pub const SIZES_W: [usize; 7] = [5000, 400, 300, 300, 300, 300, 400];

/// One stream: the events, the query positions and the exact reference answers.
#[derive(Clone)]
pub struct Stream {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// The event sequence, in stream order.
    pub events: Vec<Ev>,
    /// Indices of the query events, in order.
    pub queries: Vec<usize>,
    /// The exact answer of each query (from the reference replay).
    pub answers: Vec<Ans>,
    /// The delay of each query: the number of events between the decisive write and the
    /// query (the query index itself when no write decides the answer).
    pub delays: Vec<usize>,
    /// The depth of each query: the number of writes strictly between the decisive write
    /// and the query (interference inside the delay window).
    pub depths: Vec<usize>,
    /// Number of entity slots the stream uses.
    pub n_ent: usize,
    /// The relation names the stream uses, sorted.
    pub rels: Vec<usize>,
    /// True when the stream contains a rename.
    pub has_rename: bool,
    /// True when the stream contains a write that is dominated by a higher priority.
    pub has_conflict: bool,
    /// Pair id, for the paired split.
    pub pair: Option<usize>,
    /// Canonical fingerprint.
    pub fp: String,
}

impl Stream {
    /// The canonical text of the stream.
    pub fn to_text(&self) -> String {
        let mut s = String::new();
        for (i, e) in self.events.iter().enumerate() {
            if i > 0 {
                s.push_str(" ; ");
            }
            s.push_str(&e.to_text());
        }
        s
    }
    /// The canonical text of the stream with the answers attached.
    pub fn to_text_with_answers(&self) -> String {
        let mut s = self.to_text();
        for (k, q) in self.queries.iter().enumerate() {
            s.push_str(&format!(
                "  => [{}] {} (delay {}, depth {})",
                q,
                super::wm::ans_text(self.answers[k]),
                self.delays[k],
                self.depths[k]
            ));
        }
        s
    }
}

// ------------------------------------------------------------- helpers ----

fn shuffle(rng: &mut SplitMix64, v: &mut [usize]) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i + 1);
        v.swap(i, j);
    }
}

fn pick(rng: &mut SplitMix64, v: &[usize]) -> usize {
    v[rng.below(v.len())]
}

/// A split configuration.
#[derive(Clone)]
pub struct Cfg {
    /// Stream length range, in events.
    pub len: (usize, usize),
    /// Number of entities in use.
    pub ents: (usize, usize),
    /// Delay range of the primary query.
    pub delay: (usize, usize),
    /// Relation names available to the stream.
    pub rel_pool: &'static [usize],
    /// How many relation names the stream uses.
    pub rel_set: (usize, usize),
    /// Force the primary query to be a relation query.
    pub force_rel_query: bool,
    /// Maximum number of extra (earlier) queries.
    pub extra_queries: usize,
}

/// The configuration of a split.
pub fn cfg_of(split: &str) -> Cfg {
    match split {
        "train" | "val" => Cfg {
            len: (6, 12),
            ents: (2, 4),
            delay: (0, 6),
            rel_pool: &[0, 1, 2],
            rel_set: (1, 2),
            force_rel_query: false,
            extra_queries: 2,
        },
        "long_sequence_holdout" => Cfg {
            len: (20, 32),
            ents: (2, 4),
            delay: (0, 6),
            rel_pool: &[0, 1, 2],
            rel_set: (1, 2),
            force_rel_query: false,
            extra_queries: 2,
        },
        "entity_count_holdout" => Cfg {
            len: (8, 14),
            ents: (6, 8),
            delay: (0, 6),
            rel_pool: &[0, 1, 2],
            rel_set: (1, 2),
            force_rel_query: false,
            extra_queries: 2,
        },
        "relation_combination_holdout" => Cfg {
            len: (6, 12),
            ents: (2, 4),
            delay: (0, 6),
            rel_pool: &[0, 1, 2, 3],
            rel_set: (1, 3),
            force_rel_query: true,
            extra_queries: 1,
        },
        "delay_holdout" => Cfg {
            len: (12, 20),
            ents: (2, 4),
            delay: (8, 9),
            rel_pool: &[0, 1, 2],
            rel_set: (1, 2),
            force_rel_query: false,
            extra_queries: 0,
        },
        "paired" => Cfg {
            len: (8, 14),
            ents: (2, 5),
            delay: (0, 6),
            rel_pool: &[0, 1, 2],
            rel_set: (1, 2),
            force_rel_query: false,
            extra_queries: 0,
        },
        _ => panic!("unknown split {split}"),
    }
}

// ----------------------------------------------------------- generation ----

/// The entity naming of one stream: `perm[l]` is the initial slot of logical entity `l`,
/// and an optional rename moves logical entity `l` to `new_slot` at position `pos`.
#[derive(Clone)]
struct Naming {
    perm: Vec<usize>,
    rename: Option<(usize, usize, usize)>,
}

impl Naming {
    fn slot(&self, logical: usize, pos: usize) -> usize {
        match self.rename {
            Some((r, l, new)) if l == logical && pos > r => new,
            _ => self.perm[logical],
        }
    }
}

/// The queried key, with logical entity indices.
#[derive(Clone, Copy)]
enum Key {
    Attr { ent: usize, attr: usize },
    Rel { rel: usize, a: usize, b: usize },
}

/// The queried key, with entity slots resolved at the query position.
#[derive(Clone, Copy)]
enum KeySlots {
    Attr { ent: usize, attr: usize },
    Rel { rel: usize, a: usize, b: usize },
}

fn resolve(key: &Key, naming: &Naming, pos: usize) -> KeySlots {
    match *key {
        Key::Attr { ent, attr } => KeySlots::Attr {
            ent: naming.slot(ent, pos),
            attr,
        },
        Key::Rel { rel, a, b } => KeySlots::Rel {
            rel,
            a: naming.slot(a, pos),
            b: naming.slot(b, pos),
        },
    }
}

fn touches(ev: &Ev, k: &KeySlots) -> bool {
    match (ev, k) {
        (Ev::SetAttr { ent, attr, .. }, KeySlots::Attr { ent: e, attr: a })
        | (Ev::DelAttr { ent, attr, .. }, KeySlots::Attr { ent: e, attr: a }) => {
            ent == e && attr == a
        }
        (Ev::AddRel { rel, a, b, .. }, KeySlots::Rel { rel: r, a: x, b: y })
        | (Ev::DelRel { rel, a, b, .. }, KeySlots::Rel { rel: r, a: x, b: y }) => {
            rel == r && a == x && b == y
        }
        (Ev::Rename { from, to }, KeySlots::Attr { ent, .. }) => from == ent || to == ent,
        (Ev::Rename { from, to }, KeySlots::Rel { a, b, .. }) => {
            from == a || to == a || from == b || to == b
        }
        (Ev::QueryAttr { ent, attr }, KeySlots::Attr { ent: e, attr: a }) => ent == e && attr == a,
        (Ev::QueryRel { rel, a, b }, KeySlots::Rel { rel: r, a: x, b: y }) => {
            rel == r && a == x && b == y
        }
        _ => false,
    }
}

fn write_event(rng: &mut SplitMix64, key: &Key, naming: &Naming, pos: usize, prio: usize) -> Ev {
    match *key {
        Key::Attr { ent, attr } => {
            let e = naming.slot(ent, pos);
            if rng.below(100) < 15 {
                Ev::DelAttr {
                    ent: e,
                    attr,
                    prio,
                }
            } else {
                Ev::SetAttr {
                    ent: e,
                    attr,
                    val: rng.below(N_VAL),
                    prio,
                }
            }
        }
        Key::Rel { rel, a, b } => {
            let x = naming.slot(a, pos);
            let y = naming.slot(b, pos);
            if rng.below(100) < 15 {
                Ev::DelRel {
                    rel,
                    a: x,
                    b: y,
                    prio,
                }
            } else {
                Ev::AddRel {
                    rel,
                    a: x,
                    b: y,
                    prio,
                }
            }
        }
    }
}

/// A random event that does not touch the queried key.
fn filler_event(
    rng: &mut SplitMix64,
    key: &KeySlots,
    naming: &Naming,
    pos: usize,
    n_ent: usize,
    attrs: &[usize],
    rels: &[usize],
) -> Ev {
    loop {
        let ev = match rng.below(100) {
            0..=14 => Ev::Distract {
                ent: naming.slot(rng.below(n_ent), pos),
            },
            15..=54 => {
                // an attribute write
                let ent = rng.below(n_ent);
                Ev::SetAttr {
                    ent: naming.slot(ent, pos),
                    attr: pick(rng, attrs),
                    val: rng.below(N_VAL),
                    prio: rng.below(N_PRIO),
                }
            }
            55..=69 => {
                let ent = rng.below(n_ent);
                Ev::DelAttr {
                    ent: naming.slot(ent, pos),
                    attr: pick(rng, attrs),
                    prio: rng.below(N_PRIO),
                }
            }
            70..=89 => Ev::AddRel {
                rel: pick(rng, rels),
                a: naming.slot(rng.below(n_ent), pos),
                b: naming.slot(rng.below(n_ent), pos),
                prio: rng.below(N_PRIO),
            },
            _ => Ev::DelRel {
                rel: pick(rng, rels),
                a: naming.slot(rng.below(n_ent), pos),
                b: naming.slot(rng.below(n_ent), pos),
                prio: rng.below(N_PRIO),
            },
        };
        if !touches(&ev, key) {
            return ev;
        }
    }
}

fn query_event(key: &Key, naming: &Naming, pos: usize) -> Ev {
    match *key {
        Key::Attr { ent, attr } => Ev::QueryAttr {
            ent: naming.slot(ent, pos),
            attr,
        },
        Key::Rel { rel, a, b } => Ev::QueryRel {
            rel,
            a: naming.slot(a, pos),
            b: naming.slot(b, pos),
        },
    }
}

/// Build one stream. Retries until the measured delays satisfy the configuration and the
/// backward checker agrees with the reference replay on every query.
pub fn gen_stream(rng: &mut SplitMix64, cfg: &Cfg, split: &str, id: &str) -> Stream {
    for _attempt in 0..400 {
        let s = try_gen(rng, cfg, split, id);
        if let Some(s) = s {
            return s;
        }
    }
    panic!("wm generator: split {split} exceeded 400 attempts");
}

fn try_gen(rng: &mut SplitMix64, cfg: &Cfg, split: &str, id: &str) -> Option<Stream> {
    // --- the identifier space -------------------------------------------------
    let mut perm: Vec<usize> = (0..N_ENT).collect();
    shuffle(rng, &mut perm);
    let n_ent = cfg.ents.0 + rng.below(cfg.ents.1 - cfg.ents.0 + 1);
    let spare: Vec<usize> = perm[n_ent..].to_vec();

    let mut attrs_all: Vec<usize> = (0..N_ATTR).collect();
    shuffle(rng, &mut attrs_all);
    let n_attrs = 1 + rng.below(2);
    let attrs: Vec<usize> = attrs_all[..n_attrs.min(N_ATTR)].to_vec();

    let mut rels_all: Vec<usize> = cfg.rel_pool.to_vec();
    shuffle(rng, &mut rels_all);
    let n_rels = cfg.rel_set.0 + rng.below(cfg.rel_set.1 - cfg.rel_set.0 + 1);
    let rels: Vec<usize> = rels_all[..n_rels].to_vec();

    // --- length and delay -----------------------------------------------------
    let len = cfg.len.0 + rng.below(cfg.len.1 - cfg.len.0 + 1);
    if len < 3 {
        return None;
    }
    let dmax = cfg.delay.1.min(len - 3);
    if dmax < cfg.delay.0 {
        return None;
    }
    let d = cfg.delay.0 + rng.below(dmax - cfg.delay.0 + 1);
    let qi = len - 1;
    let wi = qi - 1 - d;

    // --- the primary query ----------------------------------------------------
    let rel_query = cfg.force_rel_query || rng.below(100) < 30;
    let key = if rel_query {
        Key::Rel {
            rel: pick(rng, &rels),
            a: rng.below(n_ent),
            b: rng.below(n_ent),
        }
    } else {
        Key::Attr {
            ent: rng.below(n_ent),
            attr: pick(rng, &attrs),
        }
    };

    // --- the rename plan ------------------------------------------------------
    let mut naming = Naming {
        perm: perm[..n_ent].to_vec(),
        rename: None,
    };
    let mut rename_pos: Option<usize> = None;
    if !spare.is_empty() && wi >= 3 && rng.below(100) < 35 {
        let r = 1 + rng.below(wi - 1);
        let l = match key {
            Key::Attr { ent, .. } => ent,
            Key::Rel { a, b, .. } => {
                if rng.below(2) == 0 {
                    a
                } else {
                    b
                }
            }
        };
        naming.rename = Some((r, l, spare[0]));
        rename_pos = Some(r);
    }

    let mut events: Vec<Option<Ev>> = vec![None; len];

    // --- the decisive write ---------------------------------------------------
    let pd = rng.below(N_PRIO);
    events[wi] = Some(write_event(rng, &key, &naming, wi, pd));

    // --- the prefix: earlier writes, distractors, the rename ------------------
    let key_at_wi = resolve(&key, &naming, wi);
    for pos in 0..wi {
        if rename_pos == Some(pos) {
            if let Some((_, l, new)) = naming.rename {
                events[pos] = Some(Ev::Rename {
                    from: naming.perm[l],
                    to: new,
                });
            }
            continue;
        }
        // an earlier write to the queried key, at a priority no higher than the decisive one
        if rng.below(100) < 20 {
            let p = if pd == 0 { 0 } else { rng.below(pd + 1) };
            events[pos] = Some(write_event(rng, &key, &naming, pos, p));
            continue;
        }
        let ks = resolve(&key, &naming, pos);
        events[pos] = Some(filler_event(
            rng, &ks, &naming, pos, n_ent, &attrs, &rels,
        ));
    }

    // --- the delay window: events that do not touch the queried key ------------
    for pos in (wi + 1)..qi {
        events[pos] = Some(filler_event(
            rng, &key_at_wi, &naming, pos, n_ent, &attrs, &rels,
        ));
    }
    // a conflicting update inside the delay window: a write to the queried key at a
    // strictly lower priority than the decisive write, so it must be ignored
    let mut has_conflict = false;
    if pd > 0 && qi > wi + 1 && rng.below(100) < 55 {
        let pos = wi + 1 + rng.below(qi - wi - 1);
        let p = rng.below(pd);
        events[pos] = Some(write_event(rng, &key, &naming, pos, p));
        has_conflict = true;
    }

    // --- the primary query ------------------------------------------------------
    events[qi] = Some(query_event(&key, &naming, qi));

    // --- extra earlier queries --------------------------------------------------
    let n_extra = if cfg.extra_queries == 0 || cfg.delay.0 > 0 {
        0
    } else {
        rng.below(cfg.extra_queries + 1)
    };
    for _ in 0..n_extra {
        // pick a position in the prefix that is not the rename and not already a query
        let mut chosen = None;
        for _t in 0..8 {
            let p = rng.below(wi.max(1));
            if rename_pos == Some(p) {
                continue;
            }
            if events[p].as_ref().map_or(false, |e| e.is_query()) {
                continue;
            }
            chosen = Some(p);
            break;
        }
        if let Some(p) = chosen {
            let k2 = if rng.below(100) < 30 {
                Key::Rel {
                    rel: pick(rng, &rels),
                    a: rng.below(n_ent),
                    b: rng.below(n_ent),
                }
            } else {
                Key::Attr {
                    ent: rng.below(n_ent),
                    attr: pick(rng, &attrs),
                }
            };
            events[p] = Some(query_event(&k2, &naming, p));
        }
    }

    let mut evs: Vec<Ev> = match events.into_iter().collect::<Option<Vec<Ev>>>() {
        Some(v) => v,
        None => return None,
    };

    // --- reference replay, independent check, measured delay and depth --------
    let mut answers;
    let mut queries;
    let mut delays;
    let mut depths;
    let mut round = 0usize;
    loop {
        let (a, q) = super::wm::replay(&evs);
        if check_stream(&evs, &q, &a) != q.len() {
            return None;
        }
        answers = a;
        queries = q;
        delays = Vec::with_capacity(queries.len());
        depths = Vec::with_capacity(queries.len());
        for &qq in queries.iter() {
            match decisive_write(&evs, qq, &evs[qq]) {
                Some(k) => {
                    delays.push(qq - k - 1);
                    depths.push(
                        evs[k + 1..qq]
                            .iter()
                            .filter(|e| is_state_write(e))
                            .count(),
                    );
                }
                None => {
                    delays.push(qq);
                    depths.push(evs[..qq].iter().filter(|e| is_state_write(e)).count());
                }
            }
        }
        // the primary query (the last one) must satisfy the split's delay range
        let last = queries.len() - 1;
        if delays[last] < cfg.delay.0 || delays[last] > cfg.delay.1 {
            return None;
        }
        // an extra query outside the range is turned into a read-only distractor
        let mut dropped = false;
        for k in 0..last {
            if delays[k] < cfg.delay.0 || delays[k] > cfg.delay.1 {
                let p = queries[k];
                evs[p] = Ev::Distract { ent: 0 };
                dropped = true;
            }
        }
        if !dropped || round >= 4 {
            break;
        }
        round += 1;
    }

    let fp = fingerprint(&evs);
    let has_rename = evs.iter().any(|e| matches!(e, Ev::Rename { .. }));
    let mut rel_set: BTreeSet<usize> = BTreeSet::new();
    for e in evs.iter() {
        match *e {
            Ev::AddRel { rel, .. } | Ev::DelRel { rel, .. } | Ev::QueryRel { rel, .. } => {
                rel_set.insert(rel);
            }
            _ => {}
        }
    }
    // the relation-combination holdout must use r3, which no train stream uses
    if split == "relation_combination_holdout" && !rel_set.contains(&3) {
        return None;
    }
    Some(Stream {
        id: id.to_string(),
        split: split.to_string(),
        events: evs,
        queries,
        answers,
        delays,
        depths,
        n_ent,
        rels: rel_set.into_iter().collect(),
        has_rename,
        has_conflict,
        pair: None,
        fp,
    })
}

/// True when the event writes a record (an attribute or a relation value).
fn is_state_write(ev: &Ev) -> bool {
    matches!(
        ev,
        Ev::SetAttr { .. } | Ev::DelAttr { .. } | Ev::AddRel { .. } | Ev::DelRel { .. }
    )
}

/// The canonical fingerprint of an event sequence.
pub fn fingerprint(events: &[Ev]) -> String {
    let mut s = String::new();
    for (i, e) in events.iter().enumerate() {
        if i > 0 {
            s.push('|');
        }
        s.push_str(&e.to_text());
    }
    s
}

/// Build the paired split: two streams that share every event but the decisive write, and
/// whose answers differ.
fn gen_pair(rng: &mut SplitMix64, cfg: &Cfg, id_a: &str, id_b: &str, pair: usize) -> (Stream, Stream) {
    for _attempt in 0..400 {
        let a = gen_stream(rng, cfg, "paired", id_a);
        // locate the decisive write of the (single) query
        let q = a.queries[0];
        let k = match decisive_write(&a.events, q, &a.events[q]) {
            Some(k) => k,
            None => continue,
        };
        let mut evb = a.events.clone();
        evb[k] = match a.events[k] {
            Ev::SetAttr {
                ent,
                attr,
                val,
                prio,
            } => Ev::SetAttr {
                ent,
                attr,
                val: (val + 1) % N_VAL,
                prio,
            },
            Ev::DelAttr { ent, attr, prio } => Ev::SetAttr {
                ent,
                attr,
                val: rng.below(N_VAL),
                prio,
            },
            Ev::AddRel { rel, a: x, b: y, prio } => Ev::DelRel {
                rel,
                a: x,
                b: y,
                prio,
            },
            Ev::DelRel { rel, a: x, b: y, prio } => Ev::AddRel {
                rel,
                a: x,
                b: y,
                prio,
            },
            _ => continue,
        };
        let (answers_b, queries_b) = super::wm::replay(&evb);
        if queries_b != a.queries {
            continue;
        }
        if check_stream(&evb, &queries_b, &answers_b) != queries_b.len() {
            continue;
        }
        if answers_b == a.answers {
            continue;
        }
        // exactly one event differs
        let diff = a
            .events
            .iter()
            .zip(evb.iter())
            .filter(|(x, y)| x != y)
            .count();
        if diff != 1 {
            continue;
        }
        let mut b = a.clone();
        b.id = id_b.to_string();
        b.events = evb;
        b.answers = answers_b;
        b.queries = queries_b;
        b.fp = fingerprint(&b.events);
        b.pair = Some(pair);
        let mut a2 = a;
        a2.pair = Some(pair);
        return (a2, b);
    }
    panic!("wm generator: paired split exceeded 400 attempts");
}

/// Build the whole manifest.
pub fn generate_manifest() -> Vec<Stream> {
    let mut out: Vec<Stream> = Vec::new();
    for (si, split) in SPLITS_W.iter().enumerate() {
        let cfg = cfg_of(split);
        let mut rng = SplitMix64::new(SEED_W ^ ((si as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
        if *split == "paired" {
            let pairs = SIZES_W[si] / 2;
            for p in 0..pairs {
                let ida = format!("paired_{p:04}a");
                let idb = format!("paired_{p:04}b");
                let (a, b) = gen_pair(&mut rng, &cfg, &ida, &idb, p);
                out.push(a);
                out.push(b);
            }
        } else {
            for i in 0..SIZES_W[si] {
                let id = format!("{split}_{i:04}");
                let s = gen_stream(&mut rng, &cfg, split, &id);
                out.push(s);
            }
        }
    }
    out
}

/// The number of streams of each split.
pub fn split_counts(m: &[Stream]) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    for s in SPLITS_W {
        out.push((
            s.to_string(),
            m.iter().filter(|x| x.split == s).count(),
        ));
    }
    out
}

/// A 64-bit FNV-1a digest of the fingerprints of a split.
pub fn split_digest(list: &[Stream]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for s in list {
        for b in s.fp.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

/// The set of relation-name sets used by the train split.
pub fn relation_sets(list: &[Stream]) -> BTreeSet<Vec<usize>> {
    list.iter().map(|s| s.rels.clone()).collect()
}

/// The mean of a slice of numbers (0 for an empty slice).
pub fn mean(v: &[usize]) -> f64 {
    if v.is_empty() {
        0.0
    } else {
        v.iter().sum::<usize>() as f64 / v.len() as f64
    }
}

/// The fraction of queries whose answer is the closed-world negative.
pub fn none_rate(list: &[Stream]) -> f64 {
    let total: usize = list.iter().map(|s| s.answers.len()).sum();
    if total == 0 {
        return 0.0;
    }
    let none = list
        .iter()
        .map(|s| s.answers.iter().filter(|&&a| a == ANS_NONE).count())
        .sum::<usize>();
    none as f64 / total as f64
}

/// The answer to a query recomputed by the independent backward checker.
pub fn checked_answer(s: &Stream, k: usize) -> Ans {
    answer_backward(&s.events, s.queries[k], &s.events[s.queries[k]])
}
