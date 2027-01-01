//! R2-03 — tests: expression semantics, transformation soundness, invalid operations,
//! checker independence, derivation replay, split separation, invariance, baselines.
//!
//! The manifest-dependent tests build the R2-03 manifest once; run them with
//! `cargo test --release --test r2_03 -- --nocapture`.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::expr_d::{
    affine, apply, candidates, check_d, is_legal, is_solved, optimal_actions, oracle,
    oracle_plan, reference, ActD, ExprD, StateD, BOUND_D,
};
use ffhq_diffusion_rs::r2::expr_d_gen::{
    generate_manifest, kinds_of, same_skeleton, state_has_holdout_pair, InstanceD, SPLITS_D,
};
use ffhq_diffusion_rs::r2::expr_d_learn::{
    best_action, evaluate, features, greedy, kind_preference, train, RandomLegal,
};
use ffhq_diffusion_rs::reasoning::rational::Rational;

fn c(n: i64) -> ExprD {
    ExprD::Const(Rational::from_int(n))
}
fn v(i: u32) -> ExprD {
    ExprD::Var(i)
}
fn add(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Add(Box::new(a), Box::new(b))
}
fn sub(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Sub(Box::new(a), Box::new(b))
}
fn mul(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Mul(Box::new(a), Box::new(b))
}
fn div(a: ExprD, b: ExprD) -> ExprD {
    ExprD::Div(Box::new(a), Box::new(b))
}
fn st(lhs: ExprD, rhs: ExprD, var: u32) -> StateD {
    StateD { lhs, rhs, var }
}
fn rat(n: i64, d: i64) -> Rational {
    Rational::new(n, d).expect("rational")
}

fn manifest() -> &'static Vec<InstanceD> {
    static M: OnceLock<Vec<InstanceD>> = OnceLock::new();
    M.get_or_init(|| generate_manifest().expect("manifest"))
}

fn list_of<'a>(m: &'a [InstanceD], s: &str) -> Vec<&'a InstanceD> {
    m.iter().filter(|i| i.split == s).collect()
}

fn rename(e: &ExprD, from: u32, to: u32) -> ExprD {
    match e {
        ExprD::Const(x) => ExprD::Const(*x),
        ExprD::Var(x) => ExprD::Var(if *x == from { to } else { *x }),
        ExprD::Add(a, b) => ExprD::Add(Box::new(rename(a, from, to)), Box::new(rename(b, from, to))),
        ExprD::Sub(a, b) => ExprD::Sub(Box::new(rename(a, from, to)), Box::new(rename(b, from, to))),
        ExprD::Mul(a, b) => ExprD::Mul(Box::new(rename(a, from, to)), Box::new(rename(b, from, to))),
        ExprD::Div(a, b) => ExprD::Div(Box::new(rename(a, from, to)), Box::new(rename(b, from, to))),
    }
}

#[test]
fn expression_semantics() {
    // canonical text
    assert_eq!(add(v(0), c(3)).to_text(), "(add (v 0) (c 3))");
    assert_eq!(div(c(1), c(2)).to_text(), "(div (c 1) (c 2))");
    // exact affine form: 2*(x + 3) = 2x + 6
    let e = mul(c(2), add(v(0), c(3)));
    let (m, k) = affine(&e).expect("affine");
    assert_eq!(m.len(), 1);
    assert_eq!(m[0].0, 0);
    assert_eq!(m[0].1, rat(2, 1));
    assert_eq!(k, rat(6, 1));
    // (x + 1)/2 = (1/2)x + 1/2, exactly
    let e = div(add(v(0), c(1)), c(2));
    let (m, k) = affine(&e).expect("affine");
    assert_eq!(m[0].1, rat(1, 2));
    assert_eq!(k, rat(1, 2));
    // 3x - 6 at x = 5 is 9
    let e = sub(mul(c(3), v(0)), c(6));
    let (m, k) = affine(&e).expect("affine");
    let at5 = m[0].1.mul(Rational::from_int(5)).expect("mul").add(k).expect("add");
    assert_eq!(at5, Rational::from_int(9));
    // size and depth
    assert_eq!(add(v(0), c(3)).size(), 3);
    assert_eq!(add(v(0), c(3)).depth(), 1);
    // the solved form
    assert!(is_solved(&st(v(0), c(5), 0)));
    assert!(!is_solved(&st(v(1), c(5), 0)));
    assert!(!is_solved(&st(v(0), add(c(2), c(3)), 0)));
}

#[test]
fn transformation_soundness() {
    let states = vec![
        st(mul(c(2), add(v(0), c(3))), c(10), 0),
        st(add(mul(c(2), v(0)), c(4)), c(10), 0),
        st(sub(mul(c(3), v(0)), c(6)), c(9), 0),
        st(div(add(v(0), c(1)), c(2)), c(3), 0),
        st(add(mul(c(2), v(0)), mul(c(2), v(0))), c(8), 0),
        st(sub(add(mul(c(4), v(0)), c(5)), mul(c(3), v(0))), c(9), 0),
    ];
    let mut checked = 0usize;
    for s in states.iter() {
        let cands = candidates(s);
        assert!(!cands.is_empty(), "a non-solved state has candidates");
        for a in cands.iter() {
            let next = apply(s, a).expect("a candidate is applicable");
            assert!(
                check_d::sound_step(s, &next),
                "unsound transformation {} at {}",
                a.text(),
                s.to_text()
            );
            checked += 1;
        }
    }
    assert!(checked > 20, "checked {checked} transformations");
}

#[test]
fn invalid_operations() {
    let s = st(mul(c(2), add(v(0), c(3))), c(10), 0);
    // scale by zero
    assert!(apply(&s, &ActD::Scale { k: Rational::from_int(0) }).is_err());
    assert!(!is_legal(&s, &ActD::Scale { k: Rational::from_int(0) }));
    // commute at a leaf (the left side root is a Mul, so the left child 2 is a leaf)
    assert!(apply(&s, &ActD::Commute { side: 0, path: vec![0] }).is_err());
    // move a term that does not exist
    assert!(apply(&s, &ActD::MoveTerm { side: 0, index: 99 }).is_err());
    // a path that does not exist
    assert!(apply(&s, &ActD::FoldConst { side: 1, path: vec![0, 1, 1] }).is_err());
    // fold a constant at a node that is not a constant operation
    assert!(apply(&s, &ActD::FoldConst { side: 0, path: vec![] }).is_err());
    // division by zero is never a value
    let bad = st(div(v(0), c(0)), c(1), 0);
    assert!(affine(&bad.lhs).is_err());
    // division by a variable is not in the language
    let bad = st(div(v(0), v(0)), c(1), 0);
    assert!(affine(&bad.lhs).is_err());
    // a product of two variables is not linear
    let bad = st(mul(v(0), v(0)), c(1), 0);
    assert!(affine(&bad.lhs).is_err());
    // a candidate action is always legal
    for a in candidates(&s) {
        assert!(is_legal(&s, &a));
    }
}

#[test]
fn bfs_optimality_and_derivation_replay() {
    // hand-checkable cases
    let s = st(mul(c(2), v(0)), c(6), 0);
    let o = oracle(&s).expect("oracle");
    assert_eq!(o.opt, 1, "2x = 6 is one scaling step");
    let s = st(add(v(0), c(1)), c(4), 0);
    assert_eq!(oracle(&s).expect("oracle").opt, 2, "x + 1 = 4");
    let s = st(mul(c(2), add(v(0), c(3))), c(10), 0);
    assert_eq!(oracle(&s).expect("oracle").opt, 3, "2(x + 3) = 10");
    let s = st(add(mul(c(2), v(0)), c(4)), c(10), 0);
    assert_eq!(oracle(&s).expect("oracle").opt, 3, "2x + 4 = 10");
    let s = st(v(0), c(5), 0);
    assert_eq!(oracle(&s).expect("oracle").opt, 0, "x = 5 is already solved");

    // the optimal first-action set: every member is legal and leads to a state at
    // forward distance 1 whose remaining distance is opt - 1
    let s = st(add(mul(c(2), v(0)), c(4)), c(10), 0);
    let o = oracle(&s).expect("oracle");
    let first = optimal_actions(&o, &s);
    assert!(!first.is_empty());
    for a in first.iter() {
        assert!(is_legal(&s, a));
        let n = apply(&s, a).expect("legal");
        assert_eq!(o.dist.get(&n), Some(&1));
        assert_eq!(o.rem.get(&n), Some(&(o.opt - 1)));
    }
    // no non-optimal action leads to a state with remaining distance opt - 1
    for a in candidates(&s) {
        let n = apply(&s, &a).expect("legal");
        assert_eq!(
            o.rem.get(&n) == Some(&(o.opt - 1)),
            first.iter().any(|x| *x == a),
            "the optimal set is exactly the actions that decrease the remaining distance"
        );
    }
    // a plan from the oracle replays to a solved state and the checker accepts it
    let plan = oracle_plan(&o, &s).expect("plan");
    assert_eq!(plan.len(), o.opt);
    let mut trace = Vec::new();
    let mut cur = s.clone();
    for a in plan.iter() {
        cur = apply(&cur, a).expect("legal plan step");
        trace.push(cur.clone());
    }
    assert!(is_solved(&cur));
    check_d::check_derivation(&s, &trace).expect("the checker accepts an oracle plan");
    // the reference planner is the first optimal action
    let r = reference(&s).expect("reference");
    assert!(first.iter().any(|x| *x == r));
}

#[test]
fn checker_independence() {
    let s0 = st(mul(c(2), add(v(0), c(3))), c(10), 0);
    let o = oracle(&s0).expect("oracle");
    let plan = oracle_plan(&o, &s0).expect("plan");
    let mut trace = Vec::new();
    let mut cur = s0.clone();
    for a in plan.iter() {
        cur = apply(&cur, a).expect("legal");
        trace.push(cur.clone());
    }
    check_d::check_derivation(&s0, &trace).expect("a valid derivation is accepted");

    // a corrupted intermediate state is rejected
    let mut bad = trace.clone();
    let last = bad.len() - 1;
    bad[last] = st(v(0), c(99), 0);
    assert!(check_d::check_derivation(&s0, &bad).is_err());
    // a derivation that stops before the solved form is rejected
    let short: Vec<StateD> = trace[..trace.len() - 1].to_vec();
    assert!(check_d::check_derivation(&s0, &short).is_err());
    // a step that changes the value of the equation is rejected
    let mut bad2 = trace.clone();
    if bad2.len() > 1 {
        bad2[1] = st(add(mul(c(2), v(0)), c(5)), c(10), 0);
        assert!(check_d::check_derivation(&s0, &bad2).is_err());
    }
    // a solved form of the wrong variable is rejected
    let wrong = vec![st(v(1), c(2), 0)];
    assert!(check_d::check_derivation(&s0, &wrong).is_err());
    // the checker's own solved-form test agrees on a plain solved state
    assert!(check_d::solved_form(&st(v(3), c(7), 3)).is_some());
    assert!(check_d::solved_form(&st(v(3), add(c(1), c(6)), 3)).is_none());
}

#[test]
fn derivation_replay_and_checker_on_the_manifest() {
    let m = manifest();
    let train = list_of(m, "train");
    assert!(!train.is_empty());
    let mut plans = 0usize;
    for inst in train.iter().take(15) {
        let o = oracle(&inst.state).expect("oracle");
        assert_eq!(o.opt, inst.optimal_len);
        let plan = oracle_plan(&o, &inst.state).expect("plan");
        assert_eq!(plan.len(), inst.optimal_len);
        let mut trace = Vec::new();
        let mut cur = inst.state.clone();
        for a in plan.iter() {
            assert!(is_legal(&cur, a));
            cur = apply(&cur, a).expect("legal");
            trace.push(cur.clone());
        }
        assert!(is_solved(&cur));
        check_d::check_derivation(&inst.state, &trace).expect("checker accepts the plan");
        plans += 1;
    }
    assert_eq!(plans, 15);
}

#[test]
fn split_separation() {
    let m = manifest();
    // unique fingerprints across the whole manifest
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for i in m.iter() {
        assert!(seen.insert(i.fp.clone()), "duplicate fingerprint {}", i.fp);
        assert!(i.optimal_len >= 1, "an instance must not start solved");
    }
    // train and val contain no held-out composition; the compositional split always does
    for s in ["train", "val"] {
        for i in list_of(m, s) {
            assert!(!state_has_holdout_pair(&i.state), "{} has a held-out composition", i.id);
            assert!(i.state.size() <= 9);
            assert!(i.state.depth() <= 3);
            assert!(i.state.var == 0);
            assert!(i.optimal_len >= 3 && i.optimal_len <= 5);
        }
    }
    for i in list_of(m, "composition_holdout") {
        assert!(state_has_holdout_pair(&i.state), "{} has no held-out composition", i.id);
    }
    for i in list_of(m, "depth_holdout") {
        assert!(i.state.depth() >= 4, "{} is not deeper than train", i.id);
    }
    for i in list_of(m, "rename_holdout") {
        assert_eq!(i.state.var, 5, "{} must use a different variable id", i.id);
    }
    for i in list_of(m, "length_holdout") {
        assert!(i.optimal_len >= 6, "{} is not longer than train", i.id);
    }
    // state pairs share the skeleton and differ in their optimal first-action kinds
    let pairs = list_of(m, "state_pair");
    assert!(pairs.len() % 2 == 0);
    for k in 0..pairs.len() / 2 {
        let a = pairs[2 * k];
        let b = pairs[2 * k + 1];
        assert!(same_skeleton(&a.state, &b.state));
        assert_ne!(a.state, b.state);
        assert_ne!(kinds_of(&a.optimal_first), kinds_of(&b.optimal_first));
    }
    // every split name is represented
    for s in SPLITS_D {
        assert!(!list_of(m, s).is_empty(), "split {s} is empty");
    }
}

#[test]
fn permutation_invariance() {
    let m = manifest();
    let train = list_of(m, "train");
    for inst in train.iter().take(5) {
        let s = inst.state.clone();
        let s2 = StateD {
            lhs: rename(&s.lhs, s.var, 5),
            rhs: rename(&s.rhs, s.var, 5),
            var: 5,
        };
        let c1 = candidates(&s);
        let c2 = candidates(&s2);
        assert_eq!(c1.len(), c2.len(), "the candidate sets must correspond");
        for (a, b) in c1.iter().zip(c2.iter()) {
            assert_eq!(a.kind(), b.kind());
            let f1 = features(&s, a);
            let f2 = features(&s2, b);
            for j in 0..f1.len() {
                assert!(
                    (f1[j] - f2[j]).abs() < 1e-12,
                    "feature {j} changed under renaming: {} vs {}",
                    f1[j],
                    f2[j]
                );
            }
        }
        // the optimal first-action kinds are invariant too
        let o1 = oracle(&s).expect("oracle");
        let o2 = oracle(&s2).expect("oracle");
        assert_eq!(o1.opt, o2.opt);
        assert_eq!(
            kinds_of(&optimal_actions(&o1, &s)),
            kinds_of(&optimal_actions(&o2, &s2))
        );
    }
}

#[test]
fn learned_policy_and_baselines_smoke() {
    let m = manifest();
    let train_list: Vec<InstanceD> = list_of(m, "train").into_iter().take(12).cloned().collect();
    let (model, stats) = train(&train_list, 3, 0.1, 1).expect("train");
    assert!(stats.states >= train_list.len());
    assert!(stats.parameters > 0);
    let met = evaluate(&train_list, |s| best_action(&model, s), BOUND_D);
    assert_eq!(met.instances, train_list.len());
    assert_eq!(met.illegal, 0, "the policy only proposes legal actions");
    assert_eq!(met.check_failed, 0, "every successful rollout passes the checker");

    let val: Vec<InstanceD> = list_of(m, "val").into_iter().take(20).cloned().collect();
    let mut rnd = RandomLegal::new(7);
    let r = evaluate(&val, |s| rnd.next(s), BOUND_D);
    assert_eq!(r.instances, val.len());
    assert_eq!(r.illegal, 0);
    assert_eq!(r.check_failed, 0);
    let k = evaluate(&val, kind_preference, BOUND_D);
    assert_eq!(k.instances, val.len());
    assert_eq!(k.check_failed, 0);
    let g = evaluate(&val, greedy, BOUND_D);
    assert_eq!(g.instances, val.len());
    assert_eq!(g.check_failed, 0);

    // every non-solved state has at least one legal candidate
    for inst in val.iter() {
        if !is_solved(&inst.state) {
            assert!(!candidates(&inst.state).is_empty());
            assert!(best_action(&model, &inst.state).is_some());
        }
    }
}
