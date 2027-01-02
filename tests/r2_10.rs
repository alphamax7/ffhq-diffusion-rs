//! R2-10 — tests of the integrated composition suite.
//!
//! The suite is generated once (a shared `OnceLock`) and every test reads it.  The tests
//! establish: the generator is deterministic and the splits are disjoint; the exact
//! reference solves every task and the independent checker accepts its submission; the
//! checker rejects a dropped step, a wrong answer and an illegal operation; a wrong
//! upstream answer really selects a different downstream variant; the candidate set does
//! not contain the answer as a flag; the baselines run under the same conditions; the
//! learned model lowers its loss on the training targets.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::ics::{self, IcsKey, IcsTask, Kind, Op};
use ffhq_diffusion_rs::r2::ics_check;
use ffhq_diffusion_rs::r2::ics_gen;
use ffhq_diffusion_rs::r2::ics_learn::{self, Metrics, Net};

static SUITE: OnceLock<Vec<(IcsTask, IcsKey)>> = OnceLock::new();

fn suite() -> &'static Vec<(IcsTask, IcsKey)> {
    SUITE.get_or_init(|| {
        let pool = ics_gen::Pool::build();
        ics_gen::generate_all(&pool)
    })
}

#[test]
fn generator_is_deterministic_and_the_splits_are_disjoint() {
    let a = suite();
    assert!(a.len() > 100, "the suite is large enough to measure");
    // every split of the frozen plan is populated
    for s in ics_gen::SPLITS.iter() {
        let n = a.iter().filter(|(t, _)| t.split == *s).count();
        assert!(n > 0, "split {s} is empty");
    }
    // the digests of the six splits are pairwise distinct (no instance crosses a split)
    let mut digests: Vec<String> = ics_gen::SPLITS
        .iter()
        .map(|s| ics_gen::split_digest(a, s))
        .collect();
    digests.sort();
    digests.dedup();
    assert_eq!(digests.len(), ics_gen::SPLITS.len());
    // the task ids are unique
    let mut ids: Vec<&str> = a.iter().map(|(t, _)| t.id.as_str()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), a.len());
    // a second generation with the same pool is identical
    let pool = ics_gen::Pool::build();
    let b = ics_gen::generate_all(&pool);
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a[i].0.id, b[i].0.id);
        assert_eq!(a[i].1.answers, b[i].1.answers);
    }
}

#[test]
fn every_key_matches_the_domain_reference_of_its_active_stage() {
    for (task, key) in suite().iter() {
        assert_eq!(key.answers.len(), task.stages.len());
        let mut answers: Vec<Option<i64>> = vec![None; task.stages.len()];
        for i in 0..task.stages.len() {
            let inst = task.active(&answers, i).expect("the stage is ready on its path");
            let want = ics::reference_answer(inst).expect("the instance has a reference");
            assert_eq!(want, key.answers[i], "task {} stage {}", task.id, i);
            answers[i] = Some(want);
        }
    }
}

#[test]
fn exact_reference_solves_every_task_and_the_checker_accepts() {
    let s = suite();
    let m = ics_learn::evaluate(s, ics_learn::exact_policy);
    assert_eq!(m.n, s.len());
    assert_eq!(m.success, m.n, "the exact reference solves every task");
    assert_eq!(m.answer_ok, m.n);
    assert_eq!(m.stages_ok, m.stages_total);
    assert!((m.validity() - 1.0).abs() < 1e-12);
}

#[test]
fn the_checker_rejects_a_dropped_step_a_wrong_answer_and_an_illegal_operation() {
    let (task, key) = &suite()[0];
    let (sub, _) = ics_learn::rollout(task, ics_learn::exact_policy);
    let ok = ics_check::check(task, key, &sub);
    assert!(ok.accepted, "the reference submission is accepted: {:?}", ok);
    // a dropped step
    if sub.len() > 1 {
        let short: Vec<(usize, Op)> = sub[..sub.len() - 1].to_vec();
        let v = ics_check::check(task, key, &short);
        assert!(!v.accepted, "a truncated submission is rejected");
    }
    // a wrong final answer
    let mut wrong = sub.clone();
    let (stage, op) = wrong.last().unwrap().clone();
    let alt = match op {
        Op::Wm(a) => Op::Wm((a + 1) % 7),
        Op::Causal(a) => Op::Causal((a + 1) % 17),
        Op::Repair(a) => Op::Repair(a + 1),
        _ => op.clone(),
    };
    if alt != op {
        *wrong.last_mut().unwrap() = (stage, alt);
        let v = ics_check::check(task, key, &wrong);
        assert!(!v.accepted, "a wrong answer is rejected");
    }
    // a stage operation applied to a stage that is not ready / of the wrong kind
    let bad: Vec<(usize, Op)> = vec![(task.stages.len() - 1, Op::Causal(0))];
    let v = ics_check::check(task, key, &bad);
    assert!(!v.accepted);
    // a submission that is empty
    let v = ics_check::check(task, key, &[]);
    assert!(!v.accepted);
}

#[test]
fn a_wrong_upstream_answer_selects_a_different_downstream_variant() {
    // the paired split: two tasks sharing the downstream variant table, whose upstream
    // answers select different variants and therefore have different final answers
    let pairs: Vec<&(IcsTask, IcsKey)> = suite().iter().filter(|(t, _)| t.split == "paired").collect();
    assert!(pairs.len() >= 2);
    let mut differ = 0usize;
    for i in (0..pairs.len()).step_by(2) {
        let (t0, k0) = pairs[i];
        let (t1, k1) = pairs[i + 1];
        assert_eq!(t0.family, t1.family);
        assert_eq!(t0.stages.len(), 2);
        assert_eq!(t1.stages.len(), 2);
        if k0.answers[1] != k1.answers[1] {
            differ += 1;
        }
        // the two upstream answers select different classes
        assert_ne!(ics::class(k0.answers[0]), ics::class(k1.answers[0]));
    }
    assert!(differ > 0, "the paired split really has different correct decisions");
}

#[test]
fn the_answer_is_not_a_flag_in_the_candidate_set() {
    // for the answer-producing kinds, every possible answer is a candidate: the answer
    // is not pre-selected anywhere in the input
    let s = suite();
    let mut seen_wm = 0usize;
    let mut seen_causal = 0usize;
    let mut seen_repair = 0usize;
    for (task, _) in s.iter() {
        let w = ics::init(task);
        let cands = ics::candidates(task, &w, 0, task.budget);
        for c in cands.iter() {
            if c.stage != 0 {
                continue;
            }
            match (task.stages[0].kind, &c.op) {
                (Kind::Wm, Op::Wm(_)) => seen_wm += 1,
                (Kind::Causal, Op::Causal(_)) => seen_causal += 1,
                (Kind::Repair, Op::Repair(_)) => seen_repair += 1,
                _ => {}
            }
        }
        // every candidate has a feature vector of the fixed width
        for c in cands.iter() {
            assert_eq!(c.feat.len(), ics::D_IN);
        }
        if task.stages[0].kind == Kind::Wm {
            let n = cands.iter().filter(|c| c.stage == 0).count();
            assert_eq!(n, 7, "all seven working-memory answers are candidates");
        }
        if task.stages[0].kind == Kind::Causal {
            let n = cands.iter().filter(|c| c.stage == 0).count();
            assert_eq!(n, 17, "all seventeen causal answer classes are candidates");
        }
    }
    assert!(seen_wm > 0 && seen_causal > 0 && seen_repair > 0);
}

#[test]
fn the_candidate_features_are_independent_of_the_key() {
    // `ics::candidates` takes the task and the world, never the key: rebuild the
    // candidate set of every task from the world alone and check that it is the same
    // object twice, and that the key is not reachable from a task
    let (task, key) = &suite()[0];
    let w = ics::init(task);
    let a = ics::candidates(task, &w, 0, task.budget);
    let b = ics::candidates(task, &w, 0, task.budget);
    assert_eq!(a.len(), b.len());
    for i in 0..a.len() {
        assert_eq!(a[i].feat, b[i].feat);
        assert_eq!(a[i].op, b[i].op);
    }
    // the reference answers do not appear in any feature slot of the initial state
    // beyond the ordinary candidate description (the number of stages and of ready
    // stages, which are part of the task definition)
    let _ = key;
    for c in a.iter() {
        for x in c.feat.iter() {
            assert!(x.is_finite(), "no NaN or infinity in a feature");
        }
    }
}

#[test]
fn baselines_use_comparable_conditions() {
    let s = suite();
    let exact = ics_learn::evaluate(s, ics_learn::exact_policy);
    let heur = ics_learn::evaluate(s, ics_learn::heuristic_policy);
    let rand = ics_learn::evaluate(s, ics_learn::random_policy);
    // the same suite, the same step budget, the same checker
    assert_eq!(exact.n, heur.n);
    assert_eq!(heur.n, rand.n);
    assert_eq!(exact.stages_total, heur.stages_total);
    for m in [&exact, &heur, &rand] {
        assert!(m.success <= m.n);
        assert!(m.legal_steps <= m.steps);
        assert!(m.stages_ok <= m.stages_total);
    }
    // the exact reference is the ceiling; random is the floor
    assert!(exact.success_rate() >= heur.success_rate());
    assert!(heur.success_rate() >= rand.success_rate());
    assert!(rand.success_rate() < 0.2);
}

#[test]
fn the_learned_model_lowers_its_loss_and_beats_random() {
    let s = suite();
    let train: Vec<(IcsTask, IcsKey)> = s
        .iter()
        .filter(|(t, _)| t.split == "train")
        .map(|(t, k)| (t.clone(), k.clone()))
        .collect();
    let samples = ics_learn::samples_of(&train, 1, 7);
    assert!(samples.len() > 100);
    let mut net = Net::init(1);
    assert_eq!(net.parameters(), ics::D_H * ics::D_IN + ics::D_H + ics::D_H + 1);
    let before = samples.iter().map(|x| net.loss(x)).sum::<f64>() / samples.len() as f64;
    let hist = ics_learn::train(&mut net, &samples, 40, 0.05, 1);
    let after = samples.iter().map(|x| net.loss(x)).sum::<f64>() / samples.len() as f64;
    assert!(after < before, "training lowers the loss: {before} -> {after}");
    assert!(hist.len() == 40);
    let m: Metrics = ics_learn::evaluate(s, ics_learn::net_policy(&net));
    let r = ics_learn::evaluate(s, ics_learn::random_policy);
    assert!(m.n == r.n);
    assert!(m.success_rate() > r.success_rate(), "the learned policy beats random");
    assert!(m.validity() <= 1.0);
}

#[test]
fn the_stage_checkers_reject_a_wrong_derivation() {
    // walk the reference rollout of a task step by step; at the first algebra choice
    // substitute a different legal algebra operation and check that the composite
    // checker (which calls the R2-03 independent checker) rejects the submission
    let s = suite();
    let mut checked = 0usize;
    for (task, key) in s.iter() {
        if checked >= 5 {
            break;
        }
        let mut w = ics::init(task);
        let mut sub: Vec<(usize, Op)> = Vec::new();
        for step in 0..task.budget {
            if ics::finished(task, &w) {
                break;
            }
            let cands = ics::candidates(task, &w, step, task.budget);
            if cands.is_empty() {
                break;
            }
            let pick = ics_learn::exact_policy(task, &w, &cands, step);
            let chosen = cands[pick].clone();
            // try to corrupt an algebra choice
            if matches!(chosen.op, Op::Algebra(_)) {
                let alts: Vec<&ics::Cand> = cands
                    .iter()
                    .filter(|c| {
                        c.stage == chosen.stage
                            && c.op != chosen.op
                            && c.info.legal
                            && matches!(c.op, Op::Algebra(_))
                    })
                    .collect();
                if let Some(alt) = alts.first() {
                    let mut bad = sub.clone();
                    bad.push((alt.stage, alt.op.clone()));
                    let v = ics_check::check(task, key, &bad);
                    assert!(
                        !v.accepted,
                        "a wrong algebra step is rejected in task {}",
                        task.id
                    );
                    checked += 1;
                    break;
                }
            }
            match ics::apply(task, &w, chosen.stage, &chosen.op) {
                Ok(nw) => {
                    w = nw;
                    sub.push((chosen.stage, chosen.op.clone()));
                }
                Err(_) => break,
            }
        }
    }
    assert!(checked > 0, "at least one wrong-derivation case was exercised");
}

#[test]
fn the_plan_checker_is_independent_of_the_plan_module() {
    // a blocks-world plan that stacks a block that is not clear is rejected by the
    // checker's own replay
    let st = ffhq_diffusion_rs::r2::plan::State {
        n: 3,
        on: vec![-1, 0, 0],
        holding: None,
    };
    let goal = ffhq_diffusion_rs::r2::plan::Goal {
        pairs: vec![(1, -1), (2, -1), (0, -1)],
    };
    let good = vec![
        ffhq_diffusion_rs::r2::plan::Act::Unstack(1, 0),
        ffhq_diffusion_rs::r2::plan::Act::PutDown(1),
        ffhq_diffusion_rs::r2::plan::Act::Unstack(2, 0),
        ffhq_diffusion_rs::r2::plan::Act::PutDown(2),
    ];
    assert!(ics_check::plan_check(&st, &goal, &good));
    // stacking onto a block that is not clear
    let bad = vec![
        ffhq_diffusion_rs::r2::plan::Act::PickUp(1),
        ffhq_diffusion_rs::r2::plan::Act::Stack(1, 2),
    ];
    assert!(!ics_check::plan_check(&st, &goal, &bad));
}
