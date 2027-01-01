//! R2-00 — Gates A–E tests: schemas and semantics, executor vs independent checker,
//! invariance, dataset integrity, baseline reproducibility.

use std::collections::BTreeMap;

use ffhq_diffusion_rs::r2::baseline::{
    eval_entail_reference, eval_math, eval_proof, proof_rollout, reference_math,
    reference_proof_next, rule_based_math, rule_based_proof_next, RandomLegal,
};
use ffhq_diffusion_rs::r2::generator::{
    entail_split_digest, generate_manifest, leakage_audit, math_split_digest, replay, ENTAIL_SPLITS,
    MATH_SPLITS,
};
use ffhq_diffusion_rs::r2::logic::{
    self, check as lcheck, counterexample, entails, is_legal as p_legal, reference_proof, Formula,
    ProofAction, ProofState, Rule,
};
use ffhq_diffusion_rs::r2::math::{
    self, check as mcheck, Action, Kind, Side, State, Terminal, Term,
};
use ffhq_diffusion_rs::reasoning::rational::Rational;

fn t(id: u32, kind: Kind, c: i64) -> Term {
    Term { id, kind, coeff: Rational::from_int(c) }
}

fn eq(left: Vec<Term>, right: Vec<Term>) -> State {
    State { left, right }
}

// ---- Gate A: schema and semantics ----------------------------------------------------

#[test]
fn rational_normalization_and_equation_classification() {
    // normalized rationals: 2/4 -> 1/2, sign on the numerator, zero is 0/1
    let half = Rational::new(2, 4).expect("rational");
    assert_eq!(half.num(), 1);
    assert_eq!(half.den(), 2);
    let neg = Rational::new(1, -2).expect("rational");
    assert_eq!(neg.num(), -1);
    assert_eq!(neg.den(), 2);
    assert_eq!(Rational::from_int(0).num(), 0);
    assert_eq!(Rational::from_int(0).den(), 1);
    assert!(Rational::new(1, 0).is_err(), "a zero denominator is rejected");

    // unique solution: 2x + 3 = 7 -> x = 2
    let s = eq(vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)], vec![t(2, Kind::Const, 7)]);
    assert_eq!(s.classify().unwrap(), Terminal::Unique(Rational::from_int(2)));
    // no solution: 0x = 3  (x - x = 3)
    let s = eq(
        vec![t(0, Kind::Var, 1), t(1, Kind::Var, -1)],
        vec![t(2, Kind::Const, 3)],
    );
    assert_eq!(s.classify().unwrap(), Terminal::NoSolution);
    // infinitely many: x + 1 = x + 1
    let s = eq(
        vec![t(0, Kind::Var, 1), t(1, Kind::Const, 1)],
        vec![t(2, Kind::Var, 1), t(3, Kind::Const, 1)],
    );
    assert_eq!(s.classify().unwrap(), Terminal::InfinitelyMany);

    // the canonical solved form is the goal; a solved form with the wrong coefficient is not
    let goal = eq(vec![t(0, Kind::Var, 1)], vec![t(1, Kind::Const, 2)]);
    assert!(goal.is_goal());
    let not_goal = eq(vec![t(0, Kind::Var, 2)], vec![t(1, Kind::Const, 2)]);
    assert!(!not_goal.is_goal());
    // x = 0 has an empty right side
    assert!(eq(vec![t(0, Kind::Var, 1)], vec![]).is_goal());
}

#[test]
fn action_schema_validation_and_legality() {
    let s = eq(vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)], vec![t(2, Kind::Const, 7)]);
    // combine two same-kind terms on one side
    let two = eq(
        vec![t(0, Kind::Const, 3), t(1, Kind::Const, 4)],
        vec![t(2, Kind::Var, 1)],
    );
    assert!(math::is_legal(&two, &Action::CombineLikeTerms { side: Side::Left, a: 0, b: 1 }));
    assert!(!math::is_legal(&two, &Action::CombineLikeTerms { side: Side::Left, a: 0, b: 0 }));
    assert!(!math::is_legal(&two, &Action::CombineLikeTerms { side: Side::Left, a: 0, b: 9 }));
    assert!(!math::is_legal(&two, &Action::CombineLikeTerms { side: Side::Right, a: 0, b: 1 }));
    // mismatched kinds
    assert!(!math::is_legal(&s, &Action::CombineLikeTerms { side: Side::Left, a: 0, b: 1 }));
    // move: any existing id
    assert!(math::is_legal(&s, &Action::MoveTerm { id: 0 }));
    assert!(!math::is_legal(&s, &Action::MoveTerm { id: 9 }));
    // scale: the only variable term, on the left, nonzero
    assert!(math::is_legal(&s, &Action::ScaleBothSides { id: 0 }));
    let two_vars = eq(
        vec![t(0, Kind::Var, 2)],
        vec![t(1, Kind::Var, 1), t(2, Kind::Const, 3)],
    );
    assert!(!math::is_legal(&two_vars, &Action::ScaleBothSides { id: 0 }));
    let right_var = eq(vec![t(0, Kind::Const, 3)], vec![t(1, Kind::Var, 2)]);
    assert!(!math::is_legal(&right_var, &Action::ScaleBothSides { id: 1 }));
    let with_consts = eq(
        vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)],
        vec![t(2, Kind::Const, 7), t(3, Kind::Const, 4)],
    );
    assert!(math::is_legal(&with_consts, &Action::ScaleBothSides { id: 0 }));
    // stop only at the goal
    assert!(!math::is_legal(&s, &Action::Stop));
    assert!(math::is_legal(&eq(vec![t(0, Kind::Var, 1)], vec![]), &Action::Stop));
}

#[test]
fn formula_semantics_and_serialization_roundtrip() {
    let a = Formula::Atom(0);
    let b = Formula::Atom(1);
    let f = Formula::Implies(
        Box::new(Formula::And(Box::new(a.clone()), Box::new(b.clone()))),
        Box::new(Formula::Not(Box::new(b.clone()))),
    );
    let mut m = BTreeMap::new();
    m.insert(0u32, true);
    m.insert(1u32, true);
    assert!(!f.eval(&m), "true and true implies not true is false");
    m.insert(1, false);
    assert!(f.eval(&m));

    // round trip
    let text = f.to_text();
    let back = Formula::parse(&text).expect("parse");
    assert_eq!(back, f);
    assert_eq!(back.to_text(), text);
    assert!(Formula::parse("(and (atom 1)").is_err());
    assert!(Formula::parse("(nope (atom 1))").is_err());

    // atoms and depth
    assert_eq!(f.atoms().len(), 2);
    assert_eq!(Formula::Atom(3).depth(), 0);
    assert_eq!(f.depth(), 2, "implies(and(a,b), not b) has depth 2");

    // atom renaming preserves semantics and the renaming fingerprint
    let mut map = BTreeMap::new();
    map.insert(0u32, 7u32);
    map.insert(1u32, 4u32);
    let g = f.rename(&map);
    assert_eq!(g.rename_fingerprint(), f.rename_fingerprint());
    for va in [false, true] {
        for vb in [false, true] {
            let mut x = BTreeMap::new();
            x.insert(0u32, va);
            x.insert(1u32, vb);
            let mut y = BTreeMap::new();
            y.insert(7u32, va);
            y.insert(4u32, vb);
            assert_eq!(f.eval(&x), g.eval(&y));
        }
    }

    // entailment: modus ponens is entailed, its converse is not
    let p = Formula::Atom(0);
    let q = Formula::Atom(1);
    let imp = Formula::Implies(Box::new(p.clone()), Box::new(q.clone()));
    assert!(entails(&[imp.clone(), p.clone()], &q));
    assert!(!entails(&[imp, q.clone()], &p));
    assert!(entails(&[], &Formula::Implies(Box::new(p.clone()), Box::new(p))));
}

// ---- Gate B: executor and independent checker ----------------------------------------

#[test]
fn reference_traces_verify_and_substitution_holds() {
    let s = eq(vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)], vec![t(2, Kind::Const, 7)]);
    let trace = math::reference_trace(&s, 24).expect("trace");
    let root = mcheck::verify_trace(&s, &trace).expect("the checker accepts the reference trace");
    assert_eq!(root, Rational::from_int(2));
    assert!(mcheck::substitute(&s, root));
    assert!(!mcheck::substitute(&s, Rational::from_int(3)));
    // the executor agrees step by step with the checker
    let mut cur = s.clone();
    for a in &trace {
        let next = math::apply(&cur, a).expect("legal step");
        mcheck::check_transition(&cur, a, &next).expect("checker agrees with the executor");
        cur = next;
    }
    assert!(cur.is_goal());
}

#[test]
fn checker_rejects_corrupted_transitions_and_traces() {
    let s = eq(vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3)], vec![t(2, Kind::Const, 7)]);
    let good = math::reference_trace(&s, 24).expect("trace");

    // a trace without Stop
    let mut no_stop = good.clone();
    no_stop.pop();
    assert!(mcheck::verify_trace(&s, &no_stop).is_err());
    // an action after Stop
    let mut after = good.clone();
    after.push(Action::Stop);
    assert!(mcheck::verify_trace(&s, &after).is_err());
    // an unknown id
    let bad = vec![Action::MoveTerm { id: 99 }, Action::Stop];
    assert!(mcheck::verify_trace(&s, &bad).is_err());
    // a combine of mismatched kinds
    let bad = vec![
        Action::CombineLikeTerms { side: Side::Left, a: 0, b: 1 },
        Action::Stop,
    ];
    assert!(mcheck::verify_trace(&s, &bad).is_err());
    // a premature Stop
    assert!(mcheck::verify_trace(&s, &[Action::Stop]).is_err());
    // a scale while a second variable remains (2x = x + 3)
    let two = eq(
        vec![t(0, Kind::Var, 2)],
        vec![t(1, Kind::Var, 1), t(2, Kind::Const, 3)],
    );
    let bad = vec![
        Action::ScaleBothSides { id: 0 },
        Action::MoveTerm { id: 1 },
        Action::CombineLikeTerms { side: Side::Left, a: 0, b: 1 },
        Action::ScaleBothSides { id: 0 },
        Action::Stop,
    ];
    assert!(mcheck::verify_trace(&two, &bad).is_err());
    // a corrupted successor: the checker recomputes the successor itself
    let next = math::apply(&s, &Action::MoveTerm { id: 1 }).expect("legal");
    let mut altered = next.clone();
    altered.right[0].coeff = Rational::from_int(99);
    assert!(mcheck::check_transition(&s, &Action::MoveTerm { id: 1 }, &altered).is_err());
    mcheck::check_transition(&s, &Action::MoveTerm { id: 1 }, &next).expect("the true successor");
}

#[test]
fn the_checker_is_independent_of_the_executor() {
    // source-level check: the `check` module must not call the production path
    let src = std::fs::read_to_string("src/r2/math.rs").expect("read src/r2/math.rs");
    let at = src.find("pub mod check").expect("the check module");
    let body = &src[at..];
    for forbidden in ["reference_next", "super::apply", "super::is_legal", "reference_trace"] {
        assert!(!body.contains(forbidden), "the checker calls `{forbidden}`");
    }
    let src = std::fs::read_to_string("src/r2/logic.rs").expect("read src/r2/logic.rs");
    let at = src.find("pub mod check").expect("the logic check module");
    let body = &src[at..];
    for forbidden in ["rule_conclusion", "super::is_legal", "super::apply", "reference_proof"] {
        assert!(!body.contains(forbidden), "the proof checker calls `{forbidden}`");
    }
}

#[test]
fn proof_executor_and_checker_agree_and_reject_corruption() {
    let a = Formula::Atom(0);
    let b = Formula::Atom(1);
    let state = ProofState::new(
        vec![a.clone(), b.clone()],
        Formula::And(Box::new(a.clone()), Box::new(b.clone())),
    );
    let trace = reference_proof(&state, 6).expect("reference proof");
    lcheck::verify_proof(&state, &trace).expect("the checker accepts the reference proof");

    // illegal: index out of range
    assert!(!p_legal(&state, &ProofAction::Derive { rule: Rule::AndElimLeft, a: 5, b: 5 }));
    // illegal: AndElimLeft on a non-conjunction
    assert!(!p_legal(&state, &ProofAction::Derive { rule: Rule::AndElimLeft, a: 0, b: 0 }));
    // illegal: Finish before the goal is proved
    assert!(!p_legal(&state, &ProofAction::Finish));
    assert!(lcheck::verify_proof(&state, &[ProofAction::Finish]).is_err());

    // a corrupted proof: AndElimLeft applied to an atom
    let bad = vec![
        ProofAction::Derive { rule: Rule::AndElimLeft, a: 0, b: 0 },
        ProofAction::Finish,
    ];
    assert!(lcheck::verify_proof(&state, &bad).is_err());

    // modus ponens
    let imp = Formula::Implies(Box::new(a.clone()), Box::new(b.clone()));
    let s2 = ProofState::new(vec![imp.clone(), a.clone()], b.clone());
    let tr = reference_proof(&s2, 6).expect("proof");
    lcheck::verify_proof(&s2, &tr).expect("checker accepts modus ponens");
    // wrong premise for modus ponens: index 0 is the implication, index 1 the antecedent;
    // swapping them must be rejected
    let swapped = vec![
        ProofAction::Derive { rule: Rule::ImpElim, a: 1, b: 0 },
        ProofAction::Finish,
    ];
    assert!(lcheck::verify_proof(&s2, &swapped).is_err());
}

// ---- Gate C: invariance ---------------------------------------------------------------

#[test]
fn opaque_id_reassignment_preserves_legality_and_successor_signature() {
    let base = eq(
        vec![t(0, Kind::Var, 2), t(1, Kind::Const, 3), t(2, Kind::Var, 1)],
        vec![t(3, Kind::Const, 7)],
    );
    // rename ids 0->4, 1->2, 2->0, 3->1 (a permutation) and reorder the lists
    let renamed = eq(
        vec![t(0, Kind::Var, 1), t(4, Kind::Var, 2), t(2, Kind::Const, 3)],
        vec![t(1, Kind::Const, 7)],
    );
    // the same semantic action on each side: combine the two variables on the left
    let a1 = Action::CombineLikeTerms { side: Side::Left, a: 0, b: 2 };
    let a2 = Action::CombineLikeTerms { side: Side::Left, a: 0, b: 4 };
    assert!(math::is_legal(&base, &a1));
    assert!(math::is_legal(&renamed, &a2));
    let s1 = math::apply(&base, &a1).expect("apply");
    let s2 = math::apply(&renamed, &a2).expect("apply");
    assert_eq!(s1.signature(), s2.signature(), "the successor is the same equation up to ids");
    // a scale is illegal on both (two variables remain)
    assert!(!math::is_legal(&base, &Action::ScaleBothSides { id: 0 }));
    assert!(!math::is_legal(&renamed, &Action::ScaleBothSides { id: 4 }));
    // the reference trace of the renamed state has the same length
    let t1 = math::reference_trace(&base, 24).expect("trace");
    let t2 = math::reference_trace(&renamed, 24).expect("trace");
    assert_eq!(t1.len(), t2.len());
    assert_eq!(
        base.classify().unwrap(),
        renamed.classify().unwrap(),
        "the terminal classification is invariant"
    );
}

#[test]
fn atom_renaming_preserves_entailment() {
    let a = Formula::Atom(0);
    let b = Formula::Atom(1);
    let c = Formula::Atom(2);
    let premises = vec![
        Formula::Implies(Box::new(a.clone()), Box::new(b.clone())),
        Formula::Implies(Box::new(b.clone()), Box::new(c.clone())),
        a.clone(),
    ];
    let query = c.clone();
    assert!(entails(&premises, &query));
    let mut map = BTreeMap::new();
    map.insert(0u32, 5u32);
    map.insert(1u32, 9u32);
    map.insert(2u32, 2u32);
    let ps: Vec<Formula> = premises.iter().map(|f| f.rename(&map)).collect();
    assert!(entails(&ps, &query.rename(&map)));
    // the renaming fingerprint is the same
    assert_eq!(premises[0].rename_fingerprint(), ps[0].rename_fingerprint());
}

// ---- Gate D: dataset integrity --------------------------------------------------------

#[test]
fn the_manifest_is_deterministic_and_leak_free() {
    let m1 = generate_manifest().expect("manifest");
    let m2 = generate_manifest().expect("manifest");
    for s in MATH_SPLITS {
        let a: Vec<_> = m1.math.iter().filter(|e| e.split == s).cloned().collect();
        let b: Vec<_> = m2.math.iter().filter(|e| e.split == s).cloned().collect();
        assert_eq!(math_split_digest(&a), math_split_digest(&b), "math/{s} digest reproduces");
    }
    for s in ENTAIL_SPLITS {
        let a: Vec<_> = m1.entail.iter().filter(|e| e.split == s).cloned().collect();
        let b: Vec<_> = m2.entail.iter().filter(|e| e.split == s).cloned().collect();
        assert_eq!(entail_split_digest(&a), entail_split_digest(&b), "entail/{s} digest reproduces");
    }
    let l = leakage_audit(&m1);
    assert_eq!(l.duplicate_ids, 0, "duplicate ids");
    assert_eq!(l.semantic_cross_split, 0, "a semantic fingerprint crosses splits");
    assert_eq!(l.semantic_duplicates, 0, "a semantic fingerprint repeats inside a split");
    assert_eq!(l.structural_holdout_overlap, 0, "a structural-holdout shape appears in train");
    assert_eq!(l.visible_root_leaks, 0, "a visible state carries the root");
    assert_eq!(l.visible_trace_leaks, 0, "a visible state carries the trace");

    // every math example has a verified reference trace and the root matches
    for e in m1.math.iter().take(60) {
        let root = mcheck::verify_trace(&e.state, &e.trace).expect("trace verifies");
        assert_eq!(root, e.root, "the recorded root matches the verified trace");
        assert!(mcheck::substitute(&e.state, e.root));
        let end = replay(e).expect("replay");
        assert!(end.is_goal());
    }
    // the depth holdout really is deeper: 3 var + 3 const per side
    for e in m1.math.iter().filter(|e| e.split == "depth_holdout").take(20) {
        let lv = e.state.left.iter().filter(|t| t.kind == Kind::Var).count();
        let lc = e.state.left.iter().filter(|t| t.kind == Kind::Const).count();
        let rv = e.state.right.iter().filter(|t| t.kind == Kind::Var).count();
        let rc = e.state.right.iter().filter(|t| t.kind == Kind::Const).count();
        assert_eq!((lv, lc, rv, rc), (3, 3, 3, 3));
    }
    // the structural holdout has no variable term on the right
    for e in m1.math.iter().filter(|e| e.split == "structural_holdout").take(20) {
        assert!(e.state.right.iter().all(|t| t.kind == Kind::Const));
    }
    // the entailment labels are the truth table
    for e in m1.entail.iter().take(40) {
        assert_eq!(e.label, entails(&e.premises, &e.query));
    }
}

// ---- Gate E: baseline reproducibility --------------------------------------------------

#[test]
fn the_baselines_run_on_the_smoke_manifest() {
    let m = generate_manifest().expect("manifest");
    let train: Vec<_> = m.math.iter().filter(|e| e.split == "train").cloned().collect();
    let r = eval_math(&train, |s, rem| reference_math(s, rem), 24);
    assert_eq!(r.solved, r.equations, "the reference solver solves the math train split");
    assert_eq!(r.invalid, 0);
    let rb = eval_math(&train, |s, rem| rule_based_math(s, rem), 24);
    assert_eq!(rb.solved, rb.equations, "the rule-based policy solves the math train split");
    let mut rnd = RandomLegal::new(7);
    let rl = eval_math(&train, |s, _rem| rnd.math_next(s), 24);
    assert!(rl.solved < rl.equations, "the random policy does not solve the train split");

    // every split: the reference solver solves all its equations
    for s in MATH_SPLITS {
        let ex: Vec<_> = m.math.iter().filter(|e| e.split == s).cloned().collect();
        let r = eval_math(&ex, |st, rem| reference_math(st, rem), 24);
        assert_eq!(r.solved, r.equations, "the reference solver solves math/{s}");
    }

    // entailment: the truth table is the label by construction
    let e = eval_entail_reference(&m.entail);
    assert_eq!(e.correct, e.tasks);

    // proof tasks: reference and rule-based policies prove all, random does not
    let pr = eval_proof(&m.proof, |st| reference_proof_next(st), 8);
    assert_eq!(pr.proved, pr.tasks, "the reference proof constructor proves the proof tasks");
    let prb = eval_proof(&m.proof, |st| rule_based_proof_next(st), 8);
    assert_eq!(prb.proved, prb.tasks, "the rule-based proof policy proves the proof tasks");
    let mut rnd = RandomLegal::new(11);
    let prl = eval_proof(&m.proof, |st| rnd.proof_next(st), 8);
    assert!(prl.proved < prl.tasks, "the random proof policy does not prove everything");

    // the independent checker accepts a proof the policy produces
    let first = &m.proof[0];
    let o = proof_rollout(&mut |st| rule_based_proof_next(st), first, 8);
    assert!(o.success, "the rule-based proof rollout is accepted by the independent checker");
    let _ = logic::proof_candidates(&first.state);
}

#[test]
fn entailment_splits_are_balanced_and_carry_counterexamples() {
    let m = generate_manifest().expect("manifest");
    for s in ENTAIL_SPLITS {
        let ex: Vec<_> = m.entail.iter().filter(|e| e.split == s).collect();
        assert!(!ex.is_empty(), "split {s} is empty");
        let yes = ex.iter().filter(|e| e.label).count();
        let no = ex.len() - yes;
        // every split holds both labels, and the split is balanced (exactly half)
        assert!(yes > 0 && no > 0, "split {s} has one label only ({yes}/{no})");
        assert!(
            (yes as f64 - no as f64).abs() <= 1.0,
            "split {s} is unbalanced: {yes} entailed vs {no} not"
        );
        // the label must not be predictable from the position in the split
        let first = &ex[..ex.len() / 2];
        assert!(
            first.iter().any(|e| e.label) && first.iter().any(|e| !e.label),
            "split {s}: the first half has one label only"
        );
        for e in &ex {
            assert_eq!(e.label, entails(&e.premises, &e.query), "label is the truth table");
            match (&e.witness, e.label) {
                (None, true) => {}
                (Some(w), false) => {
                    assert!(
                        e.premises.iter().all(|p| p.eval(w)),
                        "the witness must satisfy every premise"
                    );
                    assert!(!e.query.eval(w), "the witness must falsify the query");
                    assert_eq!(counterexample(&e.premises, &e.query), Some(w.clone()));
                }
                (w, l) => panic!("split {s}: witness/label mismatch: witness {w:?}, label {l}"),
            }
        }
    }
    // depth: the depth holdout asks deeper questions than the train split on average
    let mean_depth = |split: &str| -> f64 {
        let ex: Vec<_> = m.entail.iter().filter(|e| e.split == split).collect();
        ex.iter().map(|e| e.difficulty as f64).sum::<f64>() / ex.len() as f64
    };
    assert!(
        mean_depth("depth_holdout") > mean_depth("train"),
        "depth_holdout mean query depth {} vs train {}",
        mean_depth("depth_holdout"),
        mean_depth("train")
    );
    // the adversarial split carries more premises than the train split
    let mean_premises = |split: &str| -> f64 {
        let ex: Vec<_> = m.entail.iter().filter(|e| e.split == split).collect();
        ex.iter().map(|e| e.premises.len() as f64).sum::<f64>() / ex.len() as f64
    };
    assert!(mean_premises("adversarial") > mean_premises("train"));
    // a validation split exists and is balanced too
    assert_eq!(m.entail.iter().filter(|e| e.split == "val").count(), 100);
}
