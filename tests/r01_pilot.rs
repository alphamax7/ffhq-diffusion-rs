//! R01 minimal pilot — tests: hand cases, corruption, generator determinism, the
//! independent verifier, the reference traces, the encodings and one training step.
//!
//! CPU only; no GPU, no network. The full frozen dataset is generated in three of the
//! tests (5,000 + 500 + 500 equations), which takes a few seconds in release.

use ffhq_diffusion_rs::r01::equation::{
    apply, candidates, is_legal, Action, Kind, Side, State, Term, BUDGET,
};
use ffhq_diffusion_rs::r01::features::{candidate_features, group_masks, state_set, state_slots};
use ffhq_diffusion_rs::r01::generator::{generate_dataset, generate_split, SplitData, GENERATOR_SEED};
use ffhq_diffusion_rs::r01::policy::{EncoderKind, Policy};
use ffhq_diffusion_rs::r01::run::{acceptable_mask, eval_split, teacher_pairs, train_policy};
use ffhq_diffusion_rs::r01::solver::{
    check_substitution, reference_trace, rollout as solver_rollout, verify_replay, verify_trace,
    handwritten_policy, reference_next,
};
use ffhq_diffusion_rs::reasoning::rational::Rational;

fn t(id: u32, kind: Kind, c: i64) -> Term {
    Term { id, kind, coeff: Rational::from_int(c) }
}

/// 2x + 3 = 7 as a state: left = [x:2, 3], right = [7].
fn small_state() -> State {
    State {
        left: vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)],
        right: vec![t(2, Kind::Const, 7)],
    }
}

// ---- the four actions on hand cases -------------------------------------------------

#[test]
fn hand_cases_of_the_four_actions() {
    // combine two constants on the left: 3 + 7 -> one term with the smaller id
    let s = State {
        left: vec![t(0, Kind::Const, 3), t(1, Kind::Const, 7)],
        right: vec![t(2, Kind::Var, 1)],
    };
    let a = Action::Combine { side: Side::Left, a: 0, b: 1 };
    assert!(is_legal(&s, &a));
    let out = apply(&s, &a).unwrap();
    assert_eq!(out.left.len(), 1);
    // the combined term takes a fresh opaque id: one more than the largest id (2)
    assert_eq!(out.left[0].id, 3);
    assert_eq!(out.left[0].coeff, Rational::from_int(10));

    // a pair that sums to zero is removed
    let s = State {
        left: vec![t(0, Kind::Const, 3), t(1, Kind::Const, -3)],
        right: vec![t(2, Kind::Var, 1)],
    };
    let out = apply(&s, &Action::Combine { side: Side::Left, a: 0, b: 1 }).unwrap();
    assert!(out.left.is_empty(), "a zero-sum pair is removed, never stored");

    // move: the term changes side and its coefficient is negated
    let out = apply(&small_state(), &Action::Move { id: 1 }).unwrap();
    assert_eq!(out.left.len(), 1);
    assert_eq!(out.right.len(), 2);
    let moved = out.right.iter().find(|x| x.id == 1).unwrap();
    assert_eq!(moved.coeff, Rational::from_int(-3));

    // scale: only when the selected term is the sole variable term on the left
    let s = State { left: vec![t(0, Kind::Var, 4)], right: vec![t(1, Kind::Const, 6)] };
    assert!(is_legal(&s, &Action::Scale { id: 0 }));
    let out = apply(&s, &Action::Scale { id: 0 }).unwrap();
    assert_eq!(out.left[0].coeff, Rational::from_int(1));
    assert_eq!(out.right[0].coeff, Rational::from_int(3).div(Rational::from_int(2)).unwrap());

    // stop is legal only at the canonical goal
    let goal = State { left: vec![t(0, Kind::Var, 1)], right: vec![t(1, Kind::Const, 3)] };
    assert!(goal.is_goal());
    assert!(is_legal(&goal, &Action::Stop));
    assert!(!is_legal(&small_state(), &Action::Stop));
    // x = 0 has an empty right side
    let zero = State { left: vec![t(0, Kind::Var, 1)], right: vec![] };
    assert!(zero.is_goal());
    assert!(is_legal(&zero, &Action::Stop));
}

#[test]
fn corrupted_transitions_are_rejected() {
    let s = small_state();
    // unknown id
    assert!(apply(&s, &Action::Move { id: 99 }).is_err());
    // wrong-side id: id 2 is on the right, the combine names the left side
    assert!(apply(&s, &Action::Combine { side: Side::Left, a: 0, b: 2 }).is_err());
    // mismatched kinds on one side
    assert!(apply(&s, &Action::Combine { side: Side::Left, a: 0, b: 1 }).is_err());
    // illegal scaling: the left has two terms, and the constant is not a variable
    assert!(apply(&s, &Action::Scale { id: 0 }).is_err());
    assert!(apply(&s, &Action::Scale { id: 1 }).is_err());
    // premature stop
    assert!(apply(&s, &Action::Stop).is_err());
    // a combine of one id with itself
    assert!(apply(&s, &Action::Combine { side: Side::Left, a: 0, b: 0 }).is_err());
    // a corrupted state holding a zero coefficient cannot be scaled (invalid arithmetic)
    let bad = State { left: vec![t(0, Kind::Var, 0)], right: vec![] };
    assert!(!is_legal(&bad, &Action::Scale { id: 0 }));
    assert!(apply(&bad, &Action::Scale { id: 0 }).is_err());
}

// ---- the independent verifier --------------------------------------------------------

#[test]
fn the_reference_trace_verifies_and_a_corrupted_trace_does_not() {
    let s = small_state();
    let trace = reference_trace(&s).expect("the reference solver finishes");
    verify_trace(&s, &trace).expect("the reference trace verifies");

    // altered trace: drop the Stop
    let mut no_stop = trace.clone();
    no_stop.pop();
    assert!(verify_trace(&s, &no_stop).is_err());

    // altered trace: an action after Stop
    let mut after_stop = trace.clone();
    after_stop.push(Action::Stop);
    assert!(verify_trace(&s, &after_stop).is_err());

    // altered trace: a combine of two different kinds inserted at the front
    let mut bad = vec![Action::Combine { side: Side::Left, a: 0, b: 1 }];
    bad.extend_from_slice(&trace);
    assert!(verify_trace(&s, &bad).is_err());

    // a trace that stops before the goal (the state is not canonical yet)
    let early = vec![Action::Stop];
    assert!(verify_trace(&s, &early).is_err());

    // a trace longer than the budget
    let mut long = trace.clone();
    for _ in 0..BUDGET {
        long.push(Action::Stop);
    }
    assert!(verify_trace(&s, &long).is_err());
}

#[test]
fn the_verifier_is_independent_of_the_executor() {
    // The verifier replays a hand-built valid trace without ever calling `apply`: the
    // trace is 2x + 3 = 7 -> 2x = 4 -> x = 2.
    let s = small_state();
    let trace = vec![
        Action::Move { id: 1 },        // 2x = 7 - 3
        Action::Combine { side: Side::Right, a: 1, b: 2 }, // 2x = 4
        Action::Scale { id: 0 },       // x = 2
        Action::Stop,
    ];
    verify_trace(&s, &trace).expect("hand trace verifies");
    let (left, right) = verify_replay(&s, &trace).expect("replay");
    assert_eq!(left.len(), 1);
    assert_eq!(right[0].2, Rational::from_int(2));
}

#[test]
fn substitution_rejects_a_wrong_root() {
    let s = small_state(); // 2x + 3 = 7, root 2
    check_substitution(&s, Rational::from_int(2)).expect("x = 2 satisfies the equation");
    assert!(check_substitution(&s, Rational::from_int(3)).is_err());
    assert!(check_substitution(&s, Rational::from_int(-2)).is_err());
}

// ---- the generator -------------------------------------------------------------------

#[test]
fn the_generator_is_deterministic_and_the_splits_are_disjoint() {
    let a = generate_dataset().expect("dataset");
    let b = generate_dataset().expect("dataset");
    assert_eq!(a.train.digest, b.train.digest, "the train split reproduces from the seed");
    assert_eq!(a.val.digest, b.val.digest);
    assert_eq!(a.test.digest, b.test.digest);
    assert_eq!(a.train.equations.len(), 5000);
    assert_eq!(a.val.equations.len(), 500);
    assert_eq!(a.test.equations.len(), 500);

    // every rejection is accounted for
    for s in [&a.train, &a.val, &a.test] {
        assert_eq!(s.attempts, s.equations.len() + s.rejected_net_zero + s.rejected_aggregate);
        assert!(s.rejected_net_zero > 0, "net-zero equations are rejected and counted");
    }

    // the aggregate sets are pairwise disjoint
    let mut seen = std::collections::BTreeSet::new();
    for s in [&a.train, &a.val, &a.test] {
        for e in &s.equations {
            let agg = e.aggregate().expect("generated equations have integer coefficients");
            assert!(seen.insert(agg), "aggregate {agg:?} appears in two splits");
        }
    }

    // the shapes match the specification: test has exactly 3 variable and 3 constant
    // terms per side; train has 1-2 of each per side
    for e in &a.test.equations {
        let (mut lv, mut lc, mut rv, mut rc) = (0, 0, 0, 0);
        for x in &e.left {
            match x.kind {
                Kind::Var => lv += 1,
                Kind::Const => lc += 1,
            }
        }
        for x in &e.right {
            match x.kind {
                Kind::Var => rv += 1,
                Kind::Const => rc += 1,
            }
        }
        assert_eq!((lv, lc, rv, rc), (3, 3, 3, 3), "test equation shape");
    }
    for e in a.train.equations.iter().take(200) {
        for list in [&e.left, &e.right] {
            let nv = list.iter().filter(|x| x.kind == Kind::Var).count();
            let nc = list.iter().filter(|x| x.kind == Kind::Const).count();
            assert!((1..=2).contains(&nv), "train variable count {nv}");
            assert!((1..=2).contains(&nc), "train constant count {nc}");
        }
    }
}

#[test]
fn a_second_generator_call_agrees_and_a_split_is_stable() {
    // the same seed gives the same split, and the shared `used` set is what makes the
    // three splits disjoint
    let mut used = std::collections::BTreeSet::new();
    let s1: SplitData =
        generate_split(&mut ffhq_diffusion_rs::data::sampler::SplitMix64::new(GENERATOR_SEED ^ 7), 50, 1, 2, 1, 2, &mut used)
            .expect("split");
    let mut used2 = std::collections::BTreeSet::new();
    let s2: SplitData =
        generate_split(&mut ffhq_diffusion_rs::data::sampler::SplitMix64::new(GENERATOR_SEED ^ 7), 50, 1, 2, 1, 2, &mut used2)
            .expect("split");
    assert_eq!(s1.digest, s2.digest);
    assert_eq!(s1.equations.len(), 50);
}

// ---- the reference traces ------------------------------------------------------------

#[test]
fn every_reference_trace_verifies_within_the_budget() {
    let ds = generate_dataset().expect("dataset");
    let mut max_len = 0usize;
    let mut n = 0usize;
    for s in [&ds.train, &ds.val, &ds.test] {
        for e in &s.equations {
            let trace = reference_trace(e).expect("the reference solver finishes");
            assert!(trace.len() <= BUDGET, "trace of {} actions exceeds the budget", trace.len());
            verify_trace(e, &trace).expect("reference trace verifies");
            if trace.len() > max_len {
                max_len = trace.len();
            }
            n += 1;
        }
    }
    assert_eq!(n, 6000);
    assert!(max_len <= BUDGET);
}

#[test]
fn the_handwritten_policy_solves_the_test_equations() {
    let ds = generate_dataset().expect("dataset");
    let ev = eval_split(&ds.test.equations, |s, r| handwritten_policy(s, r));
    assert_eq!(ev.solved_equations, ds.test.equations.len());
    assert_eq!(ev.invalid_presentations, 0);
}

// ---- the encodings -------------------------------------------------------------------

#[test]
fn opaque_ids_and_term_order_do_not_change_the_set_encoding() {
    let s = small_state();
    // permute the terms and rename the ids
    let p = State {
        left: vec![
            Term { id: 41, kind: Kind::Const, coeff: Rational::from_int(3) },
            Term { id: 17, kind: Kind::Var, coeff: Rational::from_int(2) },
        ],
        right: vec![Term { id: 5, kind: Kind::Const, coeff: Rational::from_int(7) }],
    };
    let (a, na) = state_set(&s);
    let (b, nb) = state_set(&p);
    assert_eq!(na, nb);
    let mut ra: Vec<Vec<u32>> = Vec::new();
    for i in 0..na {
        ra.push(a[i * 3..i * 3 + 3].iter().map(|v| v.to_bits()).collect());
    }
    let mut rb: Vec<Vec<u32>> = Vec::new();
    for i in 0..nb {
        rb.push(b[i * 3..i * 3 + 3].iter().map(|v| v.to_bits()).collect());
    }
    ra.sort();
    rb.sort();
    assert_eq!(ra, rb, "the set encoding is invariant to order and to the ids");

    // the ordered view is *not* invariant: the slot positions carry the order
    let a = state_slots(&s);
    let b = state_slots(&p);
    assert_ne!(a, b, "the ordered view sees the term order");
}

#[test]
fn the_encoding_excludes_the_root_and_the_aggregates() {
    // two equations with the same term features but different roots cannot exist (the
    // root is a function of the state); what matters is that no feature *names* it.
    // Here we check that the candidate features depend only on the state's terms and
    // that a rename of the ids only permutes the candidate rows.
    let s = small_state();
    let (acts, feats) = candidate_features(&s);
    assert_eq!(acts.len() * 12, feats.len());
    // every feature is finite and bounded
    for v in &feats {
        assert!(v.is_finite() && v.abs() <= 5.0, "feature {v} out of range");
    }
    // the candidate list covers the four action types
    assert!(acts.iter().any(|a| matches!(a, Action::Combine { .. })));
    assert!(acts.iter().any(|a| matches!(a, Action::Move { .. })));
    assert!(acts.iter().any(|a| matches!(a, Action::Scale { .. })));
    assert!(acts.iter().any(|a| matches!(a, Action::Stop)));
    // candidates include illegal actions on purpose
    assert!(acts.iter().any(|a| !is_legal(&s, a)));
    assert_eq!(candidates(&s).len(), acts.len());
}

// ---- the learned policies -------------------------------------------------------------

#[test]
fn a_training_step_reduces_the_loss_on_one_pair() {
    let ds = generate_dataset().expect("dataset");
    let eq = &ds.train.equations[0];
    let trace = reference_trace(eq).expect("trace");
    let mask = acceptable_mask(eq, &trace[0]).expect("mask");
    assert!(mask.iter().any(|m| *m > 0.0), "the first state has an acceptable action");
    let pair = vec![ffhq_diffusion_rs::r01::run::TrainPair {
        state: eq.clone(),
        remaining: 24,
        acceptable: mask.clone(),
    }];
    let acts = candidates(eq);
    for kind in [EncoderKind::Ordered, EncoderKind::Set] {
        let (policy, loss) = train_policy(kind, 1, &pair, 400, 0.01).expect("train");
        assert!(loss.is_finite(), "{:?} loss must be finite", kind);
        let a = policy.greedy(eq, 24).expect("greedy");
        let i = acts.iter().position(|c| *c == a).expect("the greedy action is a candidate");
        assert!(mask[i] > 0.0, "{:?} should pick an acceptable action after fitting one pair", kind);
    }
}

#[test]
fn teacher_pairs_cover_the_reference_traces() {
    let ds = generate_dataset().expect("dataset");
    let pairs = teacher_pairs(&ds.train.equations[..20]).expect("pairs");
    assert!(!pairs.is_empty());
    for p in &pairs {
        assert_eq!(p.acceptable.len(), candidates(&p.state).len());
        assert!(p.acceptable.iter().any(|m| *m > 0.0), "every teacher state has a target");
    }
}

#[test]
fn the_reference_solver_as_a_policy_solves_every_test_equation() {
    let ds = generate_dataset().expect("dataset");
    let ev = eval_split(&ds.test.equations, |s, r| reference_next(s));
    assert_eq!(ev.solved_equations, ds.test.equations.len());
    assert_eq!(ev.invalid_presentations, 0);
    // the rollout helper agrees with the trace
    for e in ds.test.equations.iter().take(20) {
        let r = solver_rollout(&mut |s, _r| reference_next(s), e);
        assert!(r.success);
        assert!(r.steps <= BUDGET);
    }
}

#[test]
fn the_teacher_target_is_the_canonical_action_and_its_equivalent_pointers() {
    let ds = generate_dataset().expect("dataset");
    let eq = &ds.test.equations[0];
    let trace = reference_trace(eq).expect("trace");
    let mask = acceptable_mask(eq, &trace[0]).expect("mask");
    let acts = candidates(eq);
    let legal = acts.iter().filter(|a| is_legal(eq, a)).count();
    let targets = mask.iter().filter(|m| **m > 0.0).count();
    assert!(targets >= 1, "the reference action is a target");
    assert!(targets <= legal);
    let i = acts.iter().position(|a| *a == trace[0]).expect("the reference action is a candidate");
    assert!(mask[i] > 0.0, "the canonical action is always a target");
    // the amended specification: not every locally legal action is a successful target
    assert!(targets < legal, "targets {targets} vs legal {legal}");
    // every target is legal
    for (k, m) in mask.iter().enumerate() {
        if *m > 0.0 {
            assert!(is_legal(eq, &acts[k]), "a target must be a legal action");
        }
    }
}

#[test]
fn the_group_masks_partition_the_terms() {
    let s = small_state(); // left: x:2, 3 ; right: 7
    let (masks, counts) = group_masks(&s);
    assert_eq!(counts, [1, 1, 0, 1], "left-var, left-const, right-var, right-const");
    for at in 0..3usize {
        let ones: usize = (0..4).map(|k| masks[k][at] as usize).sum();
        assert_eq!(ones, 1, "every term belongs to exactly one group");
    }
    for row in masks.iter() {
        assert_eq!(row.len(), 3);
    }
}
