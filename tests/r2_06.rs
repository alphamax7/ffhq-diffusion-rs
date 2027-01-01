//! R2-06 — tests: rule semantics, the independent checker, the fault labels, the splits,
//! the repair reference, leakage, gradient checks and the learned/baseline smoke run.
//!
//! The manifest-dependent tests build the R2-06 manifest once; run them with
//! `cargo test --release --test r2_06 -- --nocapture`.

use std::sync::OnceLock;

use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r2::rep::{
    compute, parse_trace, replay, sign_variants, trace_text, visibility, Cat, Claim, LinEq,
    Problem, RuleKind, Step, N_VARS,
};
use ffhq_diffusion_rs::r2::rep_check::{self, Verdict};
use ffhq_diffusion_rs::r2::rep_gen::{
    generate_manifest, Instance, CLASSES_ALL, CLASSES_PLAIN, SPLITS,
};
use ffhq_diffusion_rs::r2::rep_learn::{
    diag_features, evaluate, exact_outcome, exact_repair_outcome, learned_outcome, predict,
    random_outcome, shallow_outcome, train_diag, train_policy, DiagModel, PolModel, Search,
};
use ffhq_diffusion_rs::r2::rep_repair;

fn manifest() -> &'static Vec<Instance> {
    static M: OnceLock<Vec<Instance>> = OnceLock::new();
    M.get_or_init(generate_manifest)
}

fn list_of<'a>(m: &'a [Instance], s: &str) -> Vec<&'a Instance> {
    m.iter().filter(|i| i.split == s).collect()
}

fn eq(c: [i32; N_VARS], rhs: i32) -> LinEq {
    LinEq::new(c, rhs)
}

fn e(x: i32, y: i32, z: i32, rhs: i32) -> Claim {
    Claim::Eq(eq([x, y, z], rhs))
}

// ---------------------------------------------------------------------------------
// 1. rule semantics, hand-checked
// ---------------------------------------------------------------------------------

#[test]
fn rule_semantics_hand_checked() {
    // equation arithmetic and text round trip
    let a = eq([1, 2, 0], 5);
    assert_eq!(a.add(&eq([0, 1, 1], 2)), eq([1, 3, 1], 7));
    assert_eq!(a.sub(&eq([0, 1, 1], 2)), eq([1, 1, -1], 3));
    assert_eq!(a.scale(-1), eq([-1, -2, 0], -5));
    assert_eq!(a.nz(), 2);
    assert!(eq([0, 0, 0], 1).is_contradiction());
    assert!(!eq([0, 0, 0], 0).is_contradiction());
    assert!(Claim::Neq(eq([0, 0, 0], 0)).is_contradiction());
    assert_eq!(LinEq::parse(&a.to_text()), Some(a));
    assert_eq!(Claim::parse(&e(1, 0, 0, 3).to_text()), Some(e(1, 0, 0, 3)));
    assert_eq!(e(1, 0, 0, 3).negate(), Claim::Neq(eq([1, 0, 0], 3)));

    // Scale: by zero is not applicable; by -1 flips every sign
    assert!(compute(RuleKind::Scale, &[e(1, 0, 0, 3)], &[0], &[]).is_err());
    assert_eq!(
        compute(RuleKind::Scale, &[e(1, 0, 0, 3)], &[-1], &[]).unwrap(),
        e(-1, 0, 0, -3)
    );
    // AddEq / SubEq
    assert_eq!(
        compute(RuleKind::AddEq, &[e(1, 1, 0, 5), e(0, 1, 0, 2)], &[], &[]).unwrap(),
        e(1, 2, 0, 7)
    );
    assert_eq!(
        compute(RuleKind::SubEq, &[e(1, 1, 0, 5), e(0, 1, 0, 2)], &[], &[]).unwrap(),
        e(1, 0, 0, 3)
    );
    // Subst: a·p − b·q with a = q[v], b = p[v]; eliminates v
    // p: x + 2y = 5, q: y = 2  ->  x = 1
    let r = compute(
        RuleKind::Subst,
        &[e(1, 2, 0, 5), e(0, 1, 0, 2)],
        &[1],
        &[],
    )
    .unwrap();
    assert_eq!(r, e(1, 0, 0, 1));
    // substituting a variable the second equation does not contain is not applicable
    assert!(compute(RuleKind::Subst, &[e(1, 2, 0, 5), e(0, 1, 0, 2)], &[2], &[]).is_err());
    // Solve: only for a single-variable equation with an integer solution
    assert_eq!(
        compute(RuleKind::Solve, &[e(0, 2, 0, 6)], &[1], &[]).unwrap(),
        e(0, 1, 0, 3)
    );
    assert!(compute(RuleKind::Solve, &[e(1, 2, 0, 5)], &[0], &[]).is_err());
    assert!(compute(RuleKind::Solve, &[e(0, 2, 0, 5)], &[1], &[]).is_err());
    // Neg
    assert_eq!(
        compute(RuleKind::Neg, &[e(1, 0, 0, 3)], &[], &[]).unwrap(),
        e(-1, 0, 0, -3)
    );
    // the three sign-slip variants
    let v = sign_variants(&e(1, 2, 0, 5));
    assert_eq!(v.len(), 3);
    assert!(v.contains(&e(-1, -2, 0, -5)));
    assert!(v.contains(&e(1, 2, 0, -5)));
    assert!(v.contains(&e(-1, -2, 0, 5)));

    // step text round trip
    let s = Step::new(e(1, 0, 0, 1), RuleKind::Subst, vec![2, 1], vec![1]);
    assert_eq!(Step::parse(&s.to_text()), Some(s.clone()));
    let t = vec![
        Step::new(Claim::Eq(eq([1, 0, 0], 3)), RuleKind::Given, vec![0], vec![]),
        s.clone(),
    ];
    assert_eq!(parse_trace(&trace_text(&t)), Some(t));
}

#[test]
fn reference_replay_and_checker_hand_cases() {
    // problem: 2x = 6, y = 2, x + y + z = 8   goal: x = 3
    let problem = Problem {
        premises: vec![eq([2, 0, 0], 6), eq([0, 1, 0], 2), eq([1, 1, 1], 8)],
        goal: e(1, 0, 0, 3),
    };
    let good = vec![
        Step::new(e(2, 0, 0, 6), RuleKind::Given, vec![0], vec![]),
        Step::new(e(1, 0, 0, 3), RuleKind::Solve, vec![0], vec![0]),
        Step::new(e(1, 0, 0, 3), RuleKind::Solve, vec![1], vec![0]), // duplicated but valid
    ];
    assert!(replay(&problem, &good).is_ok());
    assert!(rep_check::check(&problem, &good).valid);
    assert!(rep_check::check_text(&problem, &trace_text(&good)).valid);

    // sign slip at step 1
    let mut bad = good.clone();
    bad[1].claim = e(-1, 0, 0, -3);
    assert!(replay(&problem, &bad).is_err());
    let v = rep_check::check(&problem, &bad);
    assert!(!v.valid);
    assert_eq!(v.step, 1);
    assert_eq!(v.cat, Some(Cat::SignError));

    // wrong premise index for a Given
    let mut bad = good.clone();
    bad[0].prem[0] = 1;
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (0, Some(Cat::IllegalInference)));

    // dropped premise
    let mut bad = good.clone();
    bad[1].prem.clear();
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (1, Some(Cat::DroppedPremise)));

    // invalid operation: scale by zero
    let mut bad = good.clone();
    bad.push(Step::new(e(1, 0, 0, 3), RuleKind::Scale, vec![1], vec![0]));
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (3, Some(Cat::InvalidOperation)));

    // arithmetic slip
    let mut bad = good.clone();
    bad[1].claim = e(1, 0, 0, 4);
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (1, Some(Cat::ArithmeticError)));

    // a premise that is not derived yet
    let mut bad = good.clone();
    bad[0] = Step::new(e(2, 0, 0, 6), RuleKind::Neg, vec![5], vec![]);
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (0, Some(Cat::IllegalInference)));

    // assumption block: assume x = 4 (false), derive 0 = -1 from x = 3, close
    let mut scoped = good.clone();
    scoped.push(Step::new(e(1, 0, 0, 4), RuleKind::Assume, vec![], vec![]));
    scoped.push(Step::new(
        Claim::Eq(eq([0, 0, 0], -1)),
        RuleKind::SubEq,
        vec![1, 3],
        vec![],
    ));
    scoped.push(Step::new(Claim::Neq(eq([1, 0, 0], 4)), RuleKind::CloseRaa, vec![], vec![]));
    assert!(replay(&problem, &scoped).is_ok());
    assert!(rep_check::check(&problem, &scoped).valid);
    let vis = visibility(&scoped);
    assert!(!vis[3] && !vis[4] && vis[5]);

    // citing the closed hypothesis afterwards is a scope violation
    let mut bad = scoped.clone();
    bad.push(Step::new(e(-1, 0, 0, -4), RuleKind::Neg, vec![3], vec![]));
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (6, Some(Cat::ScopeViolation)));

    // closing without a contradiction is a scope violation
    let mut bad = good.clone();
    bad.push(Step::new(e(1, 0, 0, 4), RuleKind::Assume, vec![], vec![]));
    bad.push(Step::new(Claim::Neq(eq([1, 0, 0], 4)), RuleKind::CloseRaa, vec![], vec![]));
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (4, Some(Cat::ScopeViolation)));

    // discharging the hypothesis instead of its negation
    let mut bad = scoped.clone();
    bad[5].claim = e(1, 0, 0, 4);
    let v = rep_check::check(&problem, &bad);
    assert_eq!((v.step, v.cat), (5, Some(Cat::ScopeViolation)));
}

// ---------------------------------------------------------------------------------
// 2. the checker against the whole manifest
// ---------------------------------------------------------------------------------

#[test]
fn checker_agrees_with_the_reference_on_every_instance() {
    let m = manifest();
    assert_eq!(m.len(), 3300);
    for inst in m.iter() {
        let refv = replay(&inst.problem, &inst.trace);
        let v: Verdict = rep_check::check(&inst.problem, &inst.trace);
        let vt = rep_check::check_text(&inst.problem, &trace_text(&inst.trace));
        assert_eq!(v, vt, "text and parsed verdicts differ");
        assert_eq!(refv.is_ok(), v.valid, "reference and checker disagree");
        if let Err((step, _)) = refv {
            assert_eq!(step, v.step, "earliest invalid step differs");
        }
        assert_eq!(inst.valid, v.valid);
        if !v.valid {
            assert_eq!(inst.earliest, Some(v.step));
            assert_eq!(inst.cat, v.cat);
        } else {
            assert!(inst.earliest.is_none());
        }
    }
}

#[test]
fn every_fault_class_occurs_with_its_category() {
    let m = manifest();
    for class in CLASSES_ALL.iter() {
        let n = m
            .iter()
            .filter(|i| i.faults.iter().any(|f| f.class == *class))
            .count();
        assert!(n > 0, "fault class {class} never occurs");
    }
    // each class maps to exactly one category, and every injected fault is labelled
    // with the checker's verdict
    for inst in m.iter() {
        for f in inst.faults.iter() {
            if f.class != "false_goal" {
                let want = match f.class {
                    "invalid_operation" => Cat::InvalidOperation,
                    "sign_error" => Cat::SignError,
                    "arithmetic_error" => Cat::ArithmeticError,
                    "illegal_inference" => Cat::IllegalInference,
                    "dropped_premise" => Cat::DroppedPremise,
                    "wrong_substitution" => Cat::WrongSubstitution,
                    "scope_violation" => Cat::ScopeViolation,
                    other => panic!("unknown class {other}"),
                };
                assert_eq!(f.cat, want);
            }
        }
        if !inst.valid {
            let first = inst.faults.iter().map(|f| f.step).min().unwrap();
            assert_eq!(inst.earliest, Some(first));
            assert_eq!(inst.cat, Some(inst.faults.iter().find(|f| f.step == first).unwrap().cat));
        }
    }
}

#[test]
fn split_separation() {
    let m = manifest();
    let train = list_of(m, "train");
    let len_train: Vec<usize> = train.iter().map(|i| i.n_steps).collect();
    let min_train = *len_train.iter().min().unwrap();
    let max_train = *len_train.iter().max().unwrap();

    // the train split never contains a block, a multi-fault trace or a scope fault
    for inst in train.iter() {
        assert_eq!(inst.family, "plain");
        assert!(inst.faults.len() <= 1);
        assert!(inst.trace.iter().all(|s| s.kind != RuleKind::Assume));
    }
    // fault combinations: at least two faults, never one
    for inst in list_of(m, "fault_combo_holdout").iter() {
        assert!(inst.faults.len() >= 2, "combo split has a single fault");
        assert!(!inst.valid);
    }
    // lengths outside the train range
    for inst in list_of(m, "length_holdout").iter() {
        assert!(
            inst.n_steps < min_train || inst.n_steps > max_train,
            "length holdout length {} is inside the train range {}..{}",
            inst.n_steps,
            min_train,
            max_train
        );
    }
    // structure holdout: every trace has an assumption block, no train trace has one
    for inst in list_of(m, "structure_holdout").iter() {
        assert_eq!(inst.family, "raa");
        assert!(inst.trace.iter().any(|s| s.kind == RuleKind::Assume));
    }
    assert!(m
        .iter()
        .filter(|i| i.split == "structure_holdout")
        .any(|i| i.faults.iter().any(|f| f.class == "scope_violation")));
    // position holdout: the fault is at the first or the last step
    for inst in list_of(m, "position_holdout").iter() {
        let f = &inst.faults[0];
        assert!(f.step == 0 || f.step + 1 == inst.n_steps);
    }
    // unrecoverable: the repair reference finds nothing; every other split is repairable
    for inst in list_of(m, "unrecoverable").iter() {
        assert!(!inst.repairable);
        assert!(!inst.valid);
    }
    for inst in m.iter().filter(|i| i.split != "unrecoverable") {
        assert!(inst.repairable, "a repairable split has an unrepairable instance");
    }
    // clean_hard: valid only, all with unusual (hard negative) steps
    let clean = list_of(m, "clean_hard");
    assert!(clean.iter().all(|i| i.valid && i.hard));
    assert!(clean.iter().any(|i| i.family == "raa"));
    assert!(clean.iter().any(|i| i.family == "plain"));

    // fingerprints are unique over the whole manifest
    let mut fps: Vec<&String> = m.iter().map(|i| &i.fingerprint).collect();
    fps.sort();
    fps.dedup();
    assert_eq!(fps.len(), m.len(), "duplicate fingerprints");

    // both split families carry clean traces
    assert!(train.iter().any(|i| i.valid));
    assert!(list_of(m, "val").iter().any(|i| i.valid));
    // the splits are all non-empty
    for s in SPLITS {
        assert!(!list_of(m, s).is_empty(), "split {s} is empty");
    }
}

#[test]
fn fault_classes_are_split_as_intended() {
    let m = manifest();
    let classes_in_train: Vec<&str> = CLASSES_PLAIN
        .iter()
        .filter(|c| {
            m.iter()
                .filter(|i| i.split == "train")
                .any(|i| i.faults.iter().any(|f| f.class == **c))
        })
        .copied()
        .collect();
    assert_eq!(classes_in_train.len(), 6, "a plain class is missing from train");
    // scope violations occur only in the structure holdout
    let scope_elsewhere = m
        .iter()
        .filter(|i| i.split != "structure_holdout")
        .filter(|i| i.faults.iter().any(|f| f.class == "scope_violation"))
        .count();
    assert_eq!(scope_elsewhere, 0);
}

#[test]
fn repair_reference_is_sound_and_independent() {
    let m = manifest();
    let mut repaired = 0usize;
    for inst in m.iter() {
        if inst.valid {
            continue;
        }
        let loc = inst.earliest.unwrap();
        let out = rep_repair::repair(&inst.problem, &inst.trace, loc);
        assert_eq!(out.is_some(), inst.repairable);
        if let Some(t) = out {
            let v = rep_check::check(&inst.problem, &t);
            assert!(v.valid, "the reference repair is not accepted: {:?}", v);
            assert_eq!(t.last().unwrap().claim, inst.problem.goal);
            // the repaired trace keeps the valid prefix unchanged
            assert_eq!(&t[..loc], &inst.trace[..loc]);
            repaired += 1;
        }
    }
    assert!(repaired > 2000, "too few repaired traces: {repaired}");
    // a corrupted trace is never accepted, so a "copy" repair cannot count
    for inst in m.iter().filter(|i| !i.valid).take(50) {
        assert!(!rep_check::check(&inst.problem, &inst.trace).valid);
    }
}

// ---------------------------------------------------------------------------------
// 3. leakage: the learned input is the trace text only
// ---------------------------------------------------------------------------------

#[test]
fn no_hidden_labels_in_the_input() {
    let m = manifest();
    for inst in m.iter().take(400) {
        // the trace text carries no fault metadata
        let text = trace_text(&inst.trace);
        for class in CLASSES_ALL.iter() {
            assert!(!text.contains(class), "the trace text names a fault class");
        }
        assert!(!text.contains("fault"));
        assert!(!text.contains("valid"));
        // the features are a function of (problem, trace text) only
        let back = parse_trace(&text).unwrap();
        for i in 0..inst.trace.len() {
            assert_eq!(
                diag_features(&inst.problem, &inst.trace, i),
                diag_features(&inst.problem, &back, i)
            );
        }
        // a problem round-trips through its text
        assert_eq!(
            inst.problem.to_text(),
            Problem {
                premises: inst.problem.premises.clone(),
                goal: inst.problem.goal
            }
            .to_text()
        );
    }
    // the diagnosis prediction is a function of the text, not of the labels
    let model = DiagModel::init(7);
    for inst in m.iter().take(200) {
        let p1 = predict(&model, &inst.problem, &inst.trace);
        let p2 = predict(&model, &inst.problem, &parse_trace(&trace_text(&inst.trace)).unwrap());
        assert_eq!(p1, p2);
    }
}

// ---------------------------------------------------------------------------------
// 4. gradients and the learned smoke run
// ---------------------------------------------------------------------------------

#[test]
fn gradients_match_finite_differences() {
    let m = manifest();
    let inst = &m[0];
    let f = diag_features(&inst.problem, &inst.trace, 1);
    let label = 2usize;
    let mut model = DiagModel::init(3);
    let base = model.clone();
    // analytic step on one weight
    let loss = |mo: &DiagModel| -> f64 { -(mo.probs(&f)[label].max(1e-12)).ln() };
    model.update(&f, label, 1.0);
    for idx in [0usize, 17, 500, 1087] {
        let mut mp = base.clone();
        mp.w1[idx] += 1e-5;
        let mut mm = base.clone();
        mm.w1[idx] -= 1e-5;
        let num = (loss(&mp) - loss(&mm)) / 2e-5;
        let analytic = -(model.w1[idx] - base.w1[idx]);
        assert!(
            (num - analytic).abs() < 1e-4,
            "diag w1[{idx}]: numeric {num} analytic {analytic}"
        );
    }
    // policy model
    let st = Search::start(&inst.problem, &inst.trace[..2]);
    let cands = st.candidates();
    let feats: Vec<Vec<f64>> = cands.iter().map(|c| {
        ffhq_diffusion_rs::r2::rep_learn::pol_features(&st, c)
    }).collect();
    let mut pol = PolModel::init(5);
    let pol0 = pol.clone();
    pol.update(&feats, 0, 1.0);
    let ploss = |mo: &PolModel| -> f64 {
        let sc: Vec<f64> = feats.iter().map(|f| mo.score(f)).collect();
        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        -(e[0] / z).max(1e-12).ln()
    };
    for idx in [0usize, 5, 300] {
        let mut pp = pol0.clone();
        pp.w1[idx] += 1e-5;
        let mut pm = pol0.clone();
        pm.w1[idx] -= 1e-5;
        let num = (ploss(&pp) - ploss(&pm)) / 2e-5;
        let analytic = -(pol.w1[idx] - pol0.w1[idx]);
        assert!(
            (num - analytic).abs() < 1e-4,
            "policy w1[{idx}]: numeric {num} analytic {analytic}"
        );
    }
}

#[test]
fn baselines_use_comparable_conditions() {
    let m = manifest();
    for s in SPLITS {
        let list: Vec<Instance> = list_of(m, s).into_iter().cloned().collect();
        // the exact checker is perfect at detection, localisation and diagnosis
        let ex = evaluate(&list, exact_outcome);
        assert_eq!(ex.fp, 0, "exact false alarms on {s}");
        if ex.n_invalid > 0 {
            assert_eq!(ex.precision(), 1.0, "exact precision on {s}");
            assert_eq!(ex.recall(), 1.0, "exact recall on {s}");
            assert_eq!(ex.loc_rate(), 1.0, "exact localisation on {s}");
            assert_eq!(ex.cat_rate(), 1.0, "exact category on {s}");
        }
        // the exact checker plus the exact repair reference repairs every repairable trace
        let er = evaluate(&list, exact_repair_outcome);
        for inst in list.iter() {
            if inst.repairable {
                let o = exact_repair_outcome(inst);
                let v = rep_check::check(&inst.problem, &o.out);
                assert!(v.valid);
                assert_eq!(o.out.last().unwrap().claim, inst.problem.goal);
            }
        }
        assert!(er.full >= er.n - er.unrepairable);
        // the shallow baseline never flags an arithmetic or sign slip
        let sh = evaluate(&list, shallow_outcome);
        assert!(sh.fp == 0, "the shallow checker raises a false alarm on {s}");
        assert_eq!(sh.n, list.len());
        // the random baseline is drawn from the same instances and the same metric code
        let mut rng = SplitMix64::new(11);
        let rnd = evaluate(&list, |i| random_outcome(&mut rng, i));
        assert_eq!(rnd.n, list.len());
        assert!(rnd.loc_rate() < 0.35);
    }
    // the shallow baseline detects every dropped premise and no arithmetic slip
    let mut shallow_dropped = 0usize;
    let mut dropped = 0usize;
    let mut shallow_arith = 0usize;
    let mut arith = 0usize;
    for inst in m.iter().filter(|i| !i.valid) {
        let sh = shallow_outcome(inst);
        match inst.cat.unwrap() {
            Cat::DroppedPremise => {
                dropped += 1;
                if !sh.pred.says_valid && sh.pred.step == inst.earliest.unwrap() {
                    shallow_dropped += 1;
                }
            }
            Cat::ArithmeticError | Cat::SignError => {
                arith += 1;
                if !sh.pred.says_valid {
                    shallow_arith += 1;
                }
            }
            _ => {}
        }
    }
    assert_eq!(shallow_dropped, dropped);
    // the shallow checker catches only the arithmetic faults that break a discharge
    assert!(
        shallow_arith * 20 < arith,
        "the shallow checker caught {shallow_arith} of {arith} arithmetic/sign faults"
    );
    assert!(arith > 100);
}

#[test]
fn learned_smoke_run() {
    let m = manifest();
    let train: Vec<Instance> = list_of(m, "train").into_iter().cloned().collect();
    let small: Vec<Instance> = train.iter().take(300).cloned().collect();
    let (diag, hist) = train_diag(&small, 4, 0.05, 1);
    assert!(hist.last().unwrap() < &hist[0], "the diagnosis loss does not fall");
    let (pol, phist) = train_policy(&small, 4, 0.05, 1);
    assert!(phist.last().unwrap() < &phist[0], "the policy loss does not fall");

    let val: Vec<Instance> = list_of(m, "val").into_iter().cloned().collect();
    let learned = evaluate(&val, |i| learned_outcome(&diag, &pol, i, 10));
    let mut rng = SplitMix64::new(99);
    let rnd = evaluate(&val, |i| random_outcome(&mut rng, i));
    // the learned system must at least localise better than chance
    assert!(
        learned.loc_rate() > 3.0 * rnd.loc_rate().max(0.01),
        "learned localisation {} is not above chance {}",
        learned.loc_rate(),
        rnd.loc_rate()
    );
    // and its repairs are only counted when the checker accepts them
    assert!(learned.full <= learned.accepted);
    assert!(learned.accepted <= learned.n);
    // the learned system is far from the exact checker (a bounded, weak result)
    let ex = evaluate(&val, exact_outcome);
    assert!(learned.recall() <= ex.recall());
    assert!(learned.false_alarm() >= 0.0 && learned.false_alarm() <= 1.0);
}

#[test]
fn repair_counts_only_when_the_checker_accepts() {
    let m = manifest();
    let mut seen_invalid = 0usize;
    let mut seen_valid = 0usize;
    for inst in m.iter() {
        if inst.valid {
            seen_valid += 1;
            // a clean trace needs no repair: the output trace is accepted as it stands
            let o = exact_repair_outcome(inst);
            assert_eq!(o.out, inst.trace);
            continue;
        }
        seen_invalid += 1;
        if seen_invalid > 200 {
            break;
        }
        // "copy the corrupted trace" is rejected by the checker
        let copy = exact_outcome(inst);
        assert!(!rep_check::check(&inst.problem, &copy.out).valid);
        // the reference repair is accepted and ends with the goal claim
        let o = exact_repair_outcome(inst);
        let v = rep_check::check(&inst.problem, &o.out);
        if inst.repairable {
            assert!(v.valid);
            assert_eq!(o.out.last().unwrap().claim, inst.problem.goal);
        } else {
            assert!(!v.valid || o.out.last().unwrap().claim != inst.problem.goal);
        }
    }
    assert!(seen_valid > 0 && seen_invalid > 0);
}
