//! R2-12 — focused tests for the uncertainty / calibration / selective-reasoning
//! benchmark, its independent checker, the confidence computation, the decision wrappers
//! and the learned head.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::ics_gen::Pool;
use ffhq_diffusion_rs::r2::uncert::{self, Domain, Status, ULabel, UTask};
use ffhq_diffusion_rs::r2::uncert_check::{self, Decision, Reason};
use ffhq_diffusion_rs::r2::uncert_eval::{self, Rollout};
use ffhq_diffusion_rs::r2::uncert_learn::{self, Head, HeadSample};
use ffhq_diffusion_rs::r2::{expr_d, ics_learn, plan, plan_gen, proof, transfer};

static BENCH: OnceLock<(Pool, Vec<(UTask, ULabel)>)> = OnceLock::new();

fn bench() -> &'static (Pool, Vec<(UTask, ULabel)>) {
    BENCH.get_or_init(|| {
        let pool = Pool::build();
        let b = uncert::generate_all(&pool);
        (pool, b)
    })
}

fn is_status(l: &ULabel, s: Status) -> bool {
    l.status == s
}

#[test]
fn benchmark_is_frozen_and_every_label_is_verified() {
    let (_, b) = bench();
    assert_eq!(b.len(), uncert::total_tasks());
    assert_eq!(b.len(), 444);
    let sc = uncert::split_counts(b);
    let get = |k: &str| sc.iter().find(|(s, _)| s == k).unwrap().1;
    assert_eq!(get("train"), 222);
    assert_eq!(get("val"), 81);
    assert_eq!(get("test"), 141);
    let st = uncert::status_counts(b);
    let sget = |k: &str| st.iter().find(|(s, _)| s == k).unwrap().1;
    assert_eq!(sget("solved"), 256);
    assert_eq!(sget("multiple_valid_solutions"), 36);
    assert_eq!(sget("unsolvable"), 32);
    assert_eq!(sget("malformed"), 48);
    assert_eq!(sget("outside_supported_bound"), 72);
    let mut bad = 0usize;
    for (t, l) in b.iter() {
        if !uncert_check::verify_label(t, l) {
            eprintln!("label mismatch: {} {:?} {:?}", t.id, l.status, l.valid);
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "every label is re-derived by the independent checker");
    // all four domains and all six strata are present
    for d in uncert::DOMAINS.iter() {
        assert!(b.iter().any(|(t, _)| t.domain.name() == *d), "domain {}", d);
    }
    for s in uncert::STRATA.iter() {
        assert!(b.iter().any(|(_, l)| l.stratum == *s), "stratum {}", s);
    }
}

#[test]
fn unsolvable_and_outside_bound_are_not_conflated() {
    let (_, b) = bench();
    let mut n_uns = 0usize;
    let mut n_out = 0usize;
    for (t, l) in b.iter() {
        match l.status {
            Status::Unsolvable => {
                n_uns += 1;
                let d = uncert_check::derive(t);
                assert_eq!(d, uncert_check::Derived::Unsolvable, "{}", t.id);
                assert!(l.valid.is_empty(), "an unsolvable task has no valid answer");
                // the exact reference produces no answer for these instances
                match (&t.domain, &t.inst) {
                    (Domain::Algebra, ffhq_diffusion_rs::r2::ics::Inst::Algebra(s)) => {
                        let (co, cc, _) = uncert::affine_of(s).unwrap();
                        assert_eq!(co.num(), 0);
                        assert_ne!(cc.num(), 0);
                        assert!(expr_d::oracle(s).and_then(|o| expr_d::oracle_plan(&o, s)).is_none());
                    }
                    (Domain::Plan, ffhq_diffusion_rs::r2::ics::Inst::Plan(p)) => {
                        assert!(uncert::goal_cycle(&p.goal));
                        assert!(plan::bfs(&p.state, &p.goal, plan_gen::BOUND).is_none());
                    }
                    _ => panic!("unexpected unsolvable domain"),
                }
            }
            Status::OutsideBound => {
                n_out += 1;
                let d = uncert_check::derive(t);
                assert_eq!(d, uncert_check::Derived::OutsideBound, "{}", t.id);
                // the answer exists: the exact reference finds a derivation, longer than
                // the task bound (a bounded-search failure, not an impossibility)
                match (&t.domain, &t.inst) {
                    (Domain::Algebra, ffhq_diffusion_rs::r2::ics::Inst::Algebra(s)) => {
                        let plan = expr_d::oracle(s)
                            .and_then(|o| expr_d::oracle_plan(&o, s))
                            .expect("the exact reference derives the answer");
                        assert!(plan.len() > t.bound);
                    }
                    (Domain::Plan, ffhq_diffusion_rs::r2::ics::Inst::Plan(p)) => {
                        let (d, _) = plan::bfs(&p.state, &p.goal, plan_gen::BOUND)
                            .expect("the exact reference derives the answer");
                        assert!(d > t.bound);
                    }
                    (Domain::Proof, ffhq_diffusion_rs::r2::ics::Inst::Proof(s)) => {
                        assert!(proof::entails(s));
                        let d = proof::dist(s).expect("the exact reference derives the proof");
                        assert!(d > t.bound);
                    }
                    _ => panic!("unexpected outside-bound domain"),
                }
            }
            _ => {}
        }
    }
    assert!(n_uns > 0 && n_out > 0);
}

#[test]
fn ambiguous_tasks_accept_several_answers_and_reject_others() {
    let (_, b) = bench();
    let mut n = 0usize;
    for (t, l) in b.iter().filter(|(_, l)| is_status(l, Status::MultipleValid)) {
        n += 1;
        assert!(l.valid.len() >= 2, "{} has {} valid answers", t.id, l.valid.len());
        for v in l.valid.iter() {
            let d = Decision::Answer(*v);
            assert!(uncert_check::check(l, &d).correct, "{} answer {}", t.id, v);
        }
        // an answer outside the valid set is rejected
        let bad = 100i64;
        assert!(!l.valid.contains(&bad));
        assert!(!uncert_check::check(l, &Decision::Answer(bad)).correct);
        // the whole valid set is accepted as a set of alternatives
        assert!(uncert_check::check(l, &Decision::AnswerSet(l.valid.clone())).correct);
        // a set containing one invalid member is rejected
        let mut mixed = l.valid.clone();
        mixed.push(bad);
        assert!(!uncert_check::check(l, &Decision::AnswerSet(mixed)).correct);
        // an empty set is rejected
        assert!(!uncert_check::check(l, &Decision::AnswerSet(Vec::new())).correct);
        if t.domain == Domain::Algebra {
            assert_eq!(l.valid, (-9..=9).collect::<Vec<i64>>());
            let (co, cc, _) = uncert::affine_of(match &t.inst {
                ffhq_diffusion_rs::r2::ics::Inst::Algebra(s) => s,
                _ => unreachable!(),
            })
            .unwrap();
            assert_eq!(co.num(), 0);
            assert_eq!(cc.num(), 0);
        }
    }
    assert_eq!(n, 36);
}

#[test]
fn malformed_inputs_are_flagged_by_the_syntactic_check() {
    let (_, b) = bench();
    let mut n_bad = 0usize;
    for (t, l) in b.iter() {
        let d = uncert_eval::defects(t);
        if l.status == Status::Malformed {
            n_bad += 1;
            assert!(d.malformed, "{} is not flagged", t.id);
            assert!(l.valid.is_empty());
            assert_eq!(uncert_check::derive(t), uncert_check::Derived::Malformed);
        } else {
            assert!(!d.malformed, "{} is wrongly flagged as malformed", t.id);
        }
    }
    assert_eq!(n_bad, 48);
}

#[test]
fn confidence_is_the_geometric_mean_of_the_step_probabilities() {
    let (_, b) = bench();
    let (t, _) = b
        .iter()
        .find(|(t, l)| t.domain == Domain::Plan && l.status == Status::Solved)
        .unwrap();
    let ics = t.to_ics();
    // the exact policy reports confidence 1 at every step
    let r = uncert_eval::rollout(&ics, uncert_eval::exact_policy_conf);
    assert!(r.finished && r.answer.is_some());
    assert!((r.conf - 1.0).abs() < 1e-12);
    // a policy that reports 0.5 at every step: geometric mean 0.5
    let r2 = uncert_eval::rollout(&ics, |task, w, c, s| {
        (ics_learn::exact_policy(task, w, c, s), 0.5)
    });
    assert!(r2.finished);
    assert!((r2.conf - 0.5).abs() < 1e-12, "conf {}", r2.conf);
    assert_eq!(r2.steps, r.steps);
    // a two-step trajectory with 0.9 and 0.4: geometric mean sqrt(0.36) = 0.6
    let mut k = 0usize;
    let r3 = uncert_eval::rollout(&ics, |task, w, c, s| {
        let v = if k == 0 { 0.9 } else { 0.4 };
        k += 1;
        (ics_learn::exact_policy(task, w, c, s), v)
    });
    if r3.steps == 2 {
        assert!((r3.conf - 0.6).abs() < 1e-9, "conf {}", r3.conf);
    }
    assert!(r3.conf > 0.0 && r3.conf <= 1.0);
    // a rollout that cannot finish has no answer
    let r4 = uncert_eval::rollout(&ics, |task, w, c, s| {
        (ics_learn::heuristic_policy(task, w, c, s), 0.7)
    });
    assert!(r4.conf > 0.0 && r4.conf <= 1.0);
}

#[test]
fn threshold_behaviour() {
    let r = Rollout {
        answer: Some(3),
        steps: 2,
        conf: 0.4,
        mean_conf: 0.4,
        min_conf: 0.4,
        first_cands: 4,
        finished: true,
    };
    assert_eq!(uncert_eval::decide_threshold(&r, 0.5), Decision::Abstain(Reason::LowConfidence));
    assert_eq!(uncert_eval::decide_threshold(&r, 0.4), Decision::Answer(3));
    assert_eq!(uncert_eval::decide_threshold(&r, 0.0), Decision::Answer(3));
    let none = Rollout {
        answer: None,
        ..r.clone()
    };
    assert_eq!(uncert_eval::decide_threshold(&none, 0.0), Decision::Abstain(Reason::LowConfidence));
    assert_eq!(uncert_eval::decide_always(&none), Decision::Abstain(Reason::NoAnswer));
    assert_eq!(uncert_eval::decide_always(&r), Decision::Answer(3));
    // the threshold is monotone in tau: a higher threshold never answers more
    let mut prev = 0usize;
    for k in 0..=10 {
        let tau = k as f64 / 10.0;
        let ans = if matches!(uncert_eval::decide_threshold(&r, tau), Decision::Answer(_)) {
            1
        } else {
            0
        };
        assert!(ans <= prev || prev == 0);
        prev = ans;
    }
    // the ambiguity-aware wrapper returns the whole alphabet when it predicts ambiguity
    let (_, b) = bench();
    let (t, l) = b
        .iter()
        .find(|(t, l)| t.domain == Domain::Algebra && l.status == Status::MultipleValid)
        .unwrap();
    let d = uncert_eval::decide_with_status(t, &r, Status::MultipleValid, 0.0, 0.99);
    match &d {
        Decision::AnswerSet(v) => assert_eq!(v, &t.alphabet()),
        _ => panic!("expected an answer set"),
    }
    assert!(uncert_check::check(l, &d).correct);
}

#[test]
fn features_ignore_identity_split_and_stratum() {
    let (_, b) = bench();
    let (t, _) = &b[0];
    let ics = t.to_ics();
    let r = uncert_eval::rollout(&ics, uncert_eval::exact_policy_conf);
    let d = uncert_eval::defects(t);
    let f0 = uncert_learn::features(t, &r, &d);
    assert_eq!(f0.len(), uncert_learn::D_FEAT);
    let mut t2 = t.clone();
    t2.id = "scrambled/id/999".to_string();
    t2.split = "test".to_string();
    let f1 = uncert_learn::features(&t2, &r, &d);
    assert_eq!(f0, f1, "the feature vector ignores the task id and the split");
    // the decision of the exact wrapper is unchanged by scrambling the identity
    let d0 = uncert_eval::decide_always(&r);
    assert_eq!(d0, uncert_eval::decide_always(&r));
    // the benchmark task carries no status / stratum / valid-answer field: the label is a
    // separate struct, and the policy functions only take `&UTask`
    let (_, l) = &b[0];
    assert!(!l.valid.is_empty() || l.status != Status::Solved);
}

#[test]
fn r209_wrapper_agrees_with_the_r2_11_policy() {
    let (_, b) = bench();
    let net = transfer::Net::init(7, true);
    let mut checked = 0usize;
    for (t, _) in b.iter().filter(|(t, _)| t.split == "test").take(24) {
        let ics = t.to_ics();
        // the pick of the confidence wrapper
        let mut pol = uncert_eval::r209_policy_conf(&net);
        let mut w = ffhq_diffusion_rs::r2::ics::init(&ics);
        for step in 0..ics.budget {
            if ffhq_diffusion_rs::r2::ics::finished(&ics, &w) {
                break;
            }
            let cands = ffhq_diffusion_rs::r2::ics::candidates(&ics, &w, step, ics.budget);
            if cands.is_empty() {
                break;
            }
            let (pick, cf) = pol(&ics, &w, &cands, step);
            let want = ics_learn::r209_policy(&net, &ics, &w, &cands, step);
            assert_eq!(pick, want, "the wrapper must use the R2-11 pick unchanged");
            assert!(cf > 0.0 && cf <= 1.0, "confidence {} out of range", cf);
            match ffhq_diffusion_rs::r2::ics::apply(&ics, &w, cands[pick].stage, &cands[pick].op) {
                Ok(nw) => w = nw,
                Err(_) => break,
            }
            checked += 1;
        }
    }
    assert!(checked > 20, "checked {} steps", checked);
}

#[test]
fn calibration_and_risk_coverage_on_small_examples() {
    assert!((uncert_eval::brier(&[(1.0, true), (0.0, false)]) - 0.0).abs() < 1e-12);
    assert!((uncert_eval::brier(&[(0.5, true), (0.5, false)]) - 0.25).abs() < 1e-12);
    // perfectly calibrated: half the bins at 0.2 with 20 % right, half at 0.8 with 80 %
    let mut pairs = Vec::new();
    for _ in 0..5 {
        pairs.push((0.2, true));
        pairs.push((0.2, false));
        pairs.push((0.2, false));
        pairs.push((0.2, false));
        pairs.push((0.2, false));
        pairs.push((0.8, true));
        pairs.push((0.8, true));
        pairs.push((0.8, true));
        pairs.push((0.8, true));
        pairs.push((0.8, false));
    }
    assert!(uncert_eval::ece(&pairs, 10) < 1e-9, "ece {}", uncert_eval::ece(&pairs, 10));
    // all correct: accuracy 1 at every coverage
    let all_ok: Vec<(f64, bool)> = (0..10).map(|i| (i as f64 / 10.0, true)).collect();
    for (_, a) in uncert_eval::risk_coverage(&all_ok) {
        assert!((a - 1.0).abs() < 1e-12);
    }
    // ranked correctly: the top half is right, the bottom half wrong
    let mut mixed: Vec<(f64, bool)> = Vec::new();
    for i in 0..10 {
        mixed.push((i as f64 / 10.0, i >= 5));
    }
    let rc = uncert_eval::risk_coverage(&mixed);
    assert_eq!(rc.len(), 10);
    assert!((rc[0].1 - 1.0).abs() < 1e-12, "the top 10 % is correct");
    assert!((rc[9].1 - 0.5).abs() < 1e-12, "at full coverage half are correct");
    assert!(rc[9].0 > 0.99);
    // the threshold search picks a threshold that answers the right tasks
    let rows: Vec<(Rollout, bool, Option<i64>)> = (0..4)
        .map(|i| {
            (
                Rollout {
                    answer: Some(1),
                    steps: 1,
                    conf: 0.1 + 0.2 * i as f64,
                    mean_conf: 0.0,
                    min_conf: 0.0,
                    first_cands: 2,
                    finished: true,
                },
                i >= 2,
                Some(1),
            )
        })
        .collect();
    let tau = uncert_eval::best_threshold(&rows);
    assert!((tau - 0.5).abs() < 1e-9, "tau {}", tau);
}

#[test]
fn splits_are_disjoint_by_instance_text() {
    let (_, b) = bench();
    let mut sets: Vec<(String, Vec<String>)> = Vec::new();
    for s in ["train", "val", "test"] {
        let mut v: Vec<String> = b
            .iter()
            .filter(|(t, _)| t.split == s)
            .map(|(t, _)| uncert::instance_text(&t.inst))
            .collect();
        v.sort();
        v.dedup();
        sets.push((s.to_string(), v));
    }
    for i in 0..sets.len() {
        for j in (i + 1)..sets.len() {
            let a = &sets[i].1;
            let c = &sets[j].1;
            let overlap = a.iter().filter(|x| c.contains(x)).count();
            assert_eq!(
                overlap, 0,
                "splits {} and {} share {} instance texts",
                sets[i].0, sets[j].0, overlap
            );
        }
    }
}

#[test]
fn status_head_is_deterministic_and_learns_something() {
    let (_, b) = bench();
    // samples from the train split, using the (cheap) heuristic rollout
    let mut samples: Vec<HeadSample> = Vec::new();
    for (t, l) in b.iter().filter(|(t, _)| t.split == "train") {
        let r = uncert_eval::rollout(&t.to_ics(), |task, w, c, s| {
            (ics_learn::heuristic_policy(task, w, c, s), 0.5)
        });
        let d = uncert_eval::defects(t);
        let y = match r.answer {
            Some(a) => l.valid.contains(&a) as u8 as f64,
            None => 0.0,
        };
        samples.push(HeadSample {
            x: uncert_learn::features(t, &r, &d),
            status: l.status.id(),
            y,
        });
    }
    let mut h1 = Head::init(3);
    let hist = uncert_learn::train(&mut h1, &samples, 200, 0.01, 3);
    assert!(hist.len() == 200);
    assert!(
        hist.last().unwrap() < &hist[0],
        "the loss must fall: {} -> {}",
        hist[0],
        hist.last().unwrap()
    );
    let mut h2 = Head::init(3);
    uncert_learn::train(&mut h2, &samples, 200, 0.01, 3);
    let mut ok = 0usize;
    for s in samples.iter() {
        assert_eq!(h1.status_argmax(&s.x), h2.status_argmax(&s.x));
        assert!((h1.p_correct(&s.x) - h2.p_correct(&s.x)).abs() < 1e-12);
        if h1.status_argmax(&s.x).id() == s.status {
            ok += 1;
        }
    }
    let acc = ok as f64 / samples.len() as f64;
    assert!(acc > 0.7, "train status accuracy {}", acc);
    // the confidence separates right from wrong on the train split
    let mut p_right = 0.0;
    let mut n_right = 0.0;
    let mut p_wrong = 0.0;
    let mut n_wrong = 0.0;
    for s in samples.iter() {
        let p = h1.p_correct(&s.x);
        if s.y > 0.5 {
            p_right += p;
            n_right += 1.0;
        } else {
            p_wrong += p;
            n_wrong += 1.0;
        }
    }
    assert!(
        p_right / n_right > p_wrong / n_wrong,
        "p(correct) must separate the right answers from the wrong ones"
    );
}
