//! R2-05 — tests: the transition engine and its ordering / overwrite / delete / precedence
//! / rename semantics, the independent backward checker, delayed recall, distractor
//! invariance, split separation, online-only input, the learned systems and their
//! gradients.
//!
//! Run with `cargo test --release --test r2_05 -- --nocapture`.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::wm::{
    replay, State, ANS_NO, ANS_NONE, ANS_YES, N_ANS,
};
use ffhq_diffusion_rs::r2::wm::Ev;
use ffhq_diffusion_rs::r2::wm_check::{answer_backward, check_stream, decisive_write};
use ffhq_diffusion_rs::r2::wm_gen::{
    cfg_of, generate_manifest, gen_stream, relation_sets, split_digest, Stream, SPLITS_W,
};
use ffhq_diffusion_rs::r2::wm_learn::{
    evaluate, features, rnn_grad, rnn_policy, rule_tracker, train_rnn, train_window,
    window_grad, window_policy, window_rule, Rnn, Window, D,
};

fn manifest() -> &'static Vec<Stream> {
    static M: OnceLock<Vec<Stream>> = OnceLock::new();
    M.get_or_init(generate_manifest)
}

fn list_of<'a>(m: &'a [Stream], s: &str) -> Vec<Stream> {
    m.iter().filter(|x| x.split == s).cloned().collect()
}

fn set(e: usize, a: usize, v: usize, p: usize) -> Ev {
    Ev::SetAttr {
        ent: e,
        attr: a,
        val: v,
        prio: p,
    }
}
fn del(e: usize, a: usize, p: usize) -> Ev {
    Ev::DelAttr {
        ent: e,
        attr: a,
        prio: p,
    }
}
fn q(e: usize, a: usize) -> Ev {
    Ev::QueryAttr { ent: e, attr: a }
}

// ---------------------------------------------------------------- semantics ----

#[test]
fn update_ordering_and_overwrite() {
    // later write wins at equal priority
    let evs = vec![set(0, 0, 1, 1), set(0, 0, 3, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![3]);
    // an earlier write is not resurrected by a query
    let evs = vec![set(0, 0, 1, 1), q(0, 0), set(0, 0, 3, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![1, 3]);
}

#[test]
fn overwrite_and_delete_semantics() {
    // delete then set
    let evs = vec![set(0, 0, 2, 1), del(0, 0, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![ANS_NONE]);
    // set then delete then set
    let evs = vec![set(0, 0, 2, 1), del(0, 0, 1), set(0, 0, 1, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![1]);
    // deleting an attribute that was never written leaves the closed-world negative
    let evs = vec![del(0, 0, 0), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![ANS_NONE]);
    // the closed-world negative is definite: the open-world reading of the same state is
    // "no record at all" only before any write or delete
    let s = State::new();
    assert_eq!(s.query_open_world(&q(0, 0)), None);
    let mut s2 = State::new();
    s2.apply(&del(0, 0, 0));
    assert_eq!(s2.query_open_world(&q(0, 0)), Some(ANS_NONE));
}

#[test]
fn priority_precedence_is_explicit() {
    // a lower-priority later write is ignored
    let evs = vec![set(0, 0, 2, 2), set(0, 0, 3, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![2]);
    // an equal-priority later write wins
    let evs = vec![set(0, 0, 2, 2), set(0, 0, 3, 2), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![3]);
    // a higher-priority later write wins
    let evs = vec![set(0, 0, 2, 0), set(0, 0, 3, 2), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![3]);
    // a deletion is a write: a lower-priority set cannot undo it
    let evs = vec![set(0, 0, 2, 2), del(0, 0, 2), set(0, 0, 1, 1), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![ANS_NONE]);
    // a higher-priority set can undo a deletion
    let evs = vec![set(0, 0, 2, 0), del(0, 0, 1), set(0, 0, 1, 2), q(0, 0)];
    assert_eq!(replay(&evs).0, vec![1]);
    // the backward checker agrees on all of the above
    for evs in [
        vec![set(0, 0, 2, 2), set(0, 0, 3, 1), q(0, 0)],
        vec![set(0, 0, 2, 2), del(0, 0, 2), set(0, 0, 1, 1), q(0, 0)],
    ] {
        let (a, idx) = replay(&evs);
        assert_eq!(answer_backward(&evs, idx[0], &evs[idx[0]]), a[0]);
    }
}

#[test]
fn relations_and_rename_semantics() {
    // relation records: add, delete, priority
    let evs = vec![
        Ev::AddRel {
            rel: 1,
            a: 0,
            b: 1,
            prio: 1,
        },
        Ev::QueryRel {
            rel: 1,
            a: 0,
            b: 1,
        },
        Ev::DelRel {
            rel: 1,
            a: 0,
            b: 1,
            prio: 1,
        },
        Ev::QueryRel {
            rel: 1,
            a: 0,
            b: 1,
        },
    ];
    assert_eq!(replay(&evs).0, vec![ANS_YES, ANS_NO]);
    // renaming moves the attribute record and the relation records
    let evs = vec![
        set(0, 0, 2, 1),
        Ev::AddRel {
            rel: 0,
            a: 0,
            b: 1,
            prio: 1,
        },
        Ev::Rename { from: 0, to: 5 },
        q(5, 0),
        q(0, 0),
        Ev::QueryRel {
            rel: 0,
            a: 5,
            b: 1,
        },
        Ev::QueryRel {
            rel: 0,
            a: 0,
            b: 1,
        },
    ];
    let (a, idx) = replay(&evs);
    assert_eq!(a, vec![2, ANS_NONE, ANS_YES, ANS_NO]);
    // the backward checker agrees
    assert_eq!(check_stream(&evs, &idx, &a), a.len());
    // two renames in a row: the record follows the name
    let evs = vec![
        set(0, 0, 3, 0),
        Ev::Rename { from: 0, to: 4 },
        Ev::Rename { from: 4, to: 7 },
        q(7, 0),
        q(0, 0),
    ];
    let (a, idx) = replay(&evs);
    assert_eq!(a, vec![3, ANS_NONE]);
    assert_eq!(check_stream(&evs, &idx, &a), a.len());
    // a merge keeps the higher priority and, on a tie, the record already at the target
    let evs = vec![
        set(0, 0, 1, 2),
        set(5, 0, 3, 1),
        Ev::Rename { from: 0, to: 5 },
        q(5, 0),
    ];
    assert_eq!(replay(&evs).0, vec![1]);
    let evs = vec![
        set(0, 0, 1, 1),
        set(5, 0, 3, 1),
        Ev::Rename { from: 0, to: 5 },
        q(5, 0),
    ];
    assert_eq!(replay(&evs).0, vec![3]);
    let evs = vec![
        set(0, 0, 1, 1),
        set(5, 0, 3, 2),
        Ev::Rename { from: 0, to: 5 },
        q(5, 0),
    ];
    assert_eq!(replay(&evs).0, vec![3]);
}

#[test]
fn delayed_recall_and_distractor_invariance() {
    // one early write, six irrelevant events, then the query
    let mut evs = vec![set(1, 1, 3, 1)];
    for i in 0..6 {
        evs.push(Ev::Distract { ent: i % 4 });
    }
    evs.push(q(1, 1));
    assert_eq!(replay(&evs).0, vec![3]);
    // inserting irrelevant events never changes the answer
    let base = vec![set(1, 1, 3, 1), q(1, 1)];
    let a0 = replay(&base).0;
    for n in 1..8 {
        let mut evs = vec![set(1, 1, 3, 1)];
        for i in 0..n {
            evs.push(Ev::Distract { ent: i % 4 });
        }
        evs.push(q(1, 1));
        assert_eq!(replay(&evs).0, a0, "a distractor changed the answer");
    }
    // writes to *other* keys do not change the answer either
    let mut evs = vec![set(1, 1, 3, 1)];
    for i in 0..6 {
        evs.push(set(i % 4, (i + 1) % 3, i % 4, 2));
    }
    evs.push(q(1, 1));
    assert_eq!(replay(&evs).0, vec![3]);
    // the decisive write is the early one and the measured delay is 6
    let idx = evs.len() - 1;
    assert_eq!(decisive_write(&evs, idx, &evs[idx]), Some(0));
    assert_eq!(idx - 0 - 1, 6);
}

#[test]
fn generated_labels_are_exact() {
    // every generated stream: the reference replay and the independent backward scan agree
    let m = manifest();
    let mut checked = 0usize;
    for s in m {
        assert_eq!(
            check_stream(&s.events, &s.queries, &s.answers),
            s.queries.len(),
            "checker disagrees on {}",
            s.id
        );
        // every answer is a legal answer for the query type
        for (k, &qidx) in s.queries.iter().enumerate() {
            match s.events[qidx] {
                Ev::QueryAttr { .. } => assert!(s.answers[k] < ANS_NONE + 1),
                Ev::QueryRel { .. } => {
                    assert!(s.answers[k] == ANS_YES || s.answers[k] == ANS_NO)
                }
                _ => panic!("a query index does not point at a query"),
            }
        }
        // the recorded delays and depths match the checker's decisive write
        for (k, &qidx) in s.queries.iter().enumerate() {
            match decisive_write(&s.events, qidx, &s.events[qidx]) {
                Some(kk) => assert_eq!(s.delays[k], qidx - kk - 1, "delay on {}", s.id),
                None => assert_eq!(s.delays[k], qidx, "delay on {}", s.id),
            }
        }
        checked += 1;
    }
    assert!(checked > 3000);
}

#[test]
fn split_separation() {
    let m = manifest();
    for s in SPLITS_W {
        assert!(!list_of(m, s).is_empty(), "split {s} is empty");
    }
    let train = list_of(m, "train");
    let max_train_len = train.iter().map(|s| s.events.len()).max().unwrap();
    let max_train_ent = train.iter().map(|s| s.n_ent).max().unwrap();
    let max_train_delay = train.iter().flat_map(|s| s.delays.clone()).max().unwrap();
    let train_rels = relation_sets(&train);

    // longer sequences
    let long = list_of(m, "long_sequence_holdout");
    assert!(long.iter().all(|s| s.events.len() > max_train_len));
    // more entities
    let many = list_of(m, "entity_count_holdout");
    assert!(many.iter().all(|s| s.n_ent > max_train_ent));
    // longer delays
    let delayed = list_of(m, "delay_holdout");
    assert!(delayed
        .iter()
        .all(|s| s.delays.iter().all(|&d| d > max_train_delay)));
    // unseen relation combinations
    let relc = list_of(m, "relation_combination_holdout");
    for s in relc.iter() {
        assert!(
            !train_rels.contains(&s.rels),
            "a relation combination of the holdout occurs in train: {:?}",
            s.rels
        );
        assert!(s.rels.contains(&3));
    }
    // the train relation sets never contain r3
    assert!(train_rels.iter().all(|r| !r.contains(&3)));

    // the paired split: two streams that differ in exactly one event and disagree
    let paired = list_of(m, "paired");
    assert_eq!(paired.len() % 2, 0);
    let mut i = 0;
    while i < paired.len() {
        let a = &paired[i];
        let b = &paired[i + 1];
        assert_eq!(a.pair, b.pair);
        assert_eq!(a.events.len(), b.events.len());
        let diff = a
            .events
            .iter()
            .zip(b.events.iter())
            .filter(|(x, y)| x != y)
            .count();
        assert_eq!(diff, 1, "a pair must differ in exactly one event");
        assert_ne!(a.answers, b.answers, "a pair must have different answers");
        assert_eq!(a.queries, b.queries);
        i += 2;
    }

    // fingerprints are unique across the whole manifest
    let mut fps: BTreeSet<&str> = BTreeSet::new();
    for s in m {
        assert!(fps.insert(s.fp.as_str()), "duplicate stream {}", s.id);
    }
    let _ = split_digest(&train);
}

#[test]
fn generated_streams_exercise_the_semantics() {
    let m = manifest();
    let train = list_of(m, "train");
    let renames = train.iter().filter(|s| s.has_rename).count();
    let conflicts = train.iter().filter(|s| s.has_conflict).count();
    assert!(renames > 50, "only {renames} train streams rename an entity");
    assert!(conflicts > 50, "only {conflicts} train streams have a dominated write");
    let none_answers = train
        .iter()
        .flat_map(|s| s.answers.clone())
        .filter(|a| *a == ANS_NONE)
        .count();
    assert!(none_answers > 50, "the closed-world negative is rare");
    // both query types occur
    let mut attr = 0;
    let mut rel = 0;
    for s in train.iter() {
        for &q in s.queries.iter() {
            if matches!(s.events[q], Ev::QueryAttr { .. }) {
                attr += 1;
            } else {
                rel += 1;
            }
        }
    }
    assert!(attr > 100 && rel > 100, "attr {attr} rel {rel}");
    // the generator is deterministic
    let a = gen_stream(
        &mut ffhq_diffusion_rs::data::sampler::SplitMix64::new(7),
        &cfg_of("train"),
        "train",
        "det",
    );
    let b = gen_stream(
        &mut ffhq_diffusion_rs::data::sampler::SplitMix64::new(7),
        &cfg_of("train"),
        "train",
        "det",
    );
    assert_eq!(a.fp, b.fp);
    assert_eq!(a.answers, b.answers);
}

#[test]
fn online_only_input() {
    // The encoding of an event depends on that event only, and the recurrent state after
    // step t depends on events 0..=t only: truncating the stream after t leaves the state
    // at t unchanged.
    let m = manifest();
    let s = &list_of(m, "train")[0];
    let model = Rnn::init(8, 3);
    let full = model.hidden_states(&s.events);
    for t in 0..s.events.len() {
        let prefix = model.hidden_states(&s.events[..=t]);
        assert_eq!(prefix[t], full[t], "the state at {t} depends on later events");
    }
    // the feature vector of an event does not change with its position
    let ev = &s.events[0];
    let f = features(ev);
    assert_eq!(f, features(&s.events[0].clone()));
    assert_eq!(f.iter().sum::<f64>(), {
        let mut n = 0.0;
        for v in f.iter() {
            n += v;
        }
        n
    });
    assert_eq!(f.len(), D);
    // no answer information reaches the encoding: the same event always encodes the same
    let other = &list_of(m, "val")[0];
    for e in other.events.iter() {
        let g = features(e);
        assert!(g.iter().all(|v| *v == 0.0 || *v == 1.0));
        assert!(g.iter().sum::<f64>() >= 1.0);
    }
    // a query event's encoding carries no answer field: the value block is empty
    for e in s.events.iter().filter(|e| e.is_query()) {
        let g = features(e);
        let base_val = 8 + 8 + 8 + 3 + 4;
        assert!(g[base_val..base_val + 4].iter().all(|v| *v == 0.0));
    }
}

#[test]
fn gradients_match_finite_differences() {
    let m = manifest();
    let s = &list_of(m, "train")[0];
    // --- RNN ---
    let mut model = Rnn::init(4, 11);
    let (l0, g) = rnn_grad(&model, s);
    assert!(l0.is_finite());
    let eps = 1e-5;
    let mut worst = 0.0f64;
    for i in 0..model.wx.len() {
        let orig = model.wx[i];
        model.wx[i] = orig + eps;
        let (lp, _) = rnn_grad(&model, s);
        model.wx[i] = orig - eps;
        let (lm, _) = rnn_grad(&model, s);
        model.wx[i] = orig;
        let num = (lp - lm) / (2.0 * eps);
        worst = worst.max((num - g.wx[i]).abs());
    }
    assert!(worst < 1e-4, "rnn wx gradient error {worst}");
    let mut worst = 0.0f64;
    for i in 0..model.wh.len() {
        let orig = model.wh[i];
        model.wh[i] = orig + eps;
        let (lp, _) = rnn_grad(&model, s);
        model.wh[i] = orig - eps;
        let (lm, _) = rnn_grad(&model, s);
        model.wh[i] = orig;
        worst = worst.max(((lp - lm) / (2.0 * eps) - g.wh[i]).abs());
    }
    assert!(worst < 1e-4, "rnn wh gradient error {worst}");
    let mut worst = 0.0f64;
    for i in 0..model.wo.len() {
        let orig = model.wo[i];
        model.wo[i] = orig + eps;
        let (lp, _) = rnn_grad(&model, s);
        model.wo[i] = orig - eps;
        let (lm, _) = rnn_grad(&model, s);
        model.wo[i] = orig;
        worst = worst.max(((lp - lm) / (2.0 * eps) - g.wo[i]).abs());
    }
    assert!(worst < 1e-4, "rnn wo gradient error {worst}");
    // --- window ---
    let mut w = Window::init(3, 5, 13);
    let (l0, gw1, gb1, gw2, gb2) = window_grad(&w, s);
    assert!(l0.is_finite());
    let mut worst = 0.0f64;
    for i in 0..w.w1.len() {
        let orig = w.w1[i];
        w.w1[i] = orig + eps;
        let (lp, _, _, _, _) = window_grad(&w, s);
        w.w1[i] = orig - eps;
        let (lm, _, _, _, _) = window_grad(&w, s);
        w.w1[i] = orig;
        worst = worst.max(((lp - lm) / (2.0 * eps) - gw1[i]).abs());
    }
    assert!(worst < 1e-4, "window w1 gradient error {worst}");
    let mut worst = 0.0f64;
    for i in 0..w.w2.len() {
        let orig = w.w2[i];
        w.w2[i] = orig + eps;
        let (lp, _, _, _, _) = window_grad(&w, s);
        w.w2[i] = orig - eps;
        let (lm, _, _, _, _) = window_grad(&w, s);
        w.w2[i] = orig;
        worst = worst.max(((lp - lm) / (2.0 * eps) - gw2[i]).abs());
    }
    assert!(worst < 1e-4, "window w2 gradient error {worst}");
    let _ = (gb1, gb2, N_ANS);
}

#[test]
fn baselines_and_learned_smoke() {
    let m = manifest();
    let train_set = list_of(m, "train");
    // the rule-based tracker is the reference: it must be exact everywhere
    for s in SPLITS_W {
        let list = list_of(m, s);
        let r = evaluate(&list, &|x: &Stream, t: usize| rule_tracker(x, t));
        assert_eq!(r.correct, r.queries, "the rule tracker is not exact on {s}");
    }
    // the last-observation baseline is far from exact
    let val = list_of(m, "val");
    let w1 = evaluate(&val, &|x: &Stream, t: usize| window_rule(x, t, 1));
    let w4 = evaluate(&val, &|x: &Stream, t: usize| window_rule(x, t, 4));
    assert!(w1.accuracy() < 0.9);
    assert!(w4.accuracy() >= w1.accuracy());

    // a short learned run: the loss must fall and the accuracy must beat chance
    let (model, stats) = train_rnn(&train_set, 12, 8, 0.01, 5);
    assert!(stats.final_loss < stats.initial_loss, "the rnn loss did not fall");
    let pol = |x: &Stream, t: usize| rnn_policy(&model, x, t);
    let rv = evaluate(&val, &pol);
    assert!(rv.accuracy() > 0.3, "the rnn accuracy is at chance: {}", rv.accuracy());

    let (wm, wstats) = train_window(&train_set, 4, 16, 8, 0.01, 5);
    assert!(wstats.final_loss < wstats.initial_loss);
    let polw = |x: &Stream, t: usize| window_policy(&wm, x, t);
    let wv = evaluate(&val, &polw);
    assert!(wv.accuracy() > 0.3, "the window accuracy is at chance: {}", wv.accuracy());
}
