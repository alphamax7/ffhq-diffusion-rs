//! R2 — the algebra oracle's recorded-edge search must agree with the plain
//! breadth-first search plus its separate reverse pass.
//!
//! `expr_d::oracle` now records the edges it traverses, so the reverse breadth-first
//! search that yields `rem` no longer re-expands every state of the ball. This test keeps
//! the previous algorithm (a second full pass over the ball) as the reference and checks
//! that `opt`, `dist` and `rem` are identical, on the hand-checked cases and on random
//! states.

use ffhq_diffusion_rs::r2::expr_d::*;
use ffhq_diffusion_rs::r2::expr_d_gen::random_instance;
use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::reasoning::rational::Rational;

fn c(n: i64) -> ExprD { ExprD::Const(Rational::from_int(n)) }
fn v(i: u32) -> ExprD { ExprD::Var(i) }
fn add(a: ExprD, b: ExprD) -> ExprD { ExprD::Add(Box::new(a), Box::new(b)) }
fn mul(a: ExprD, b: ExprD) -> ExprD { ExprD::Mul(Box::new(a), Box::new(b)) }
fn st(lhs: ExprD, rhs: ExprD, var: u32) -> StateD { StateD { lhs, rhs, var } }

#[test]
fn the_oracle_agrees_with_the_hand_checked_cases() {
    // the four hand-checked cases of tests/r2_03.rs
    let cases = vec![
        (st(add(v(0), c(1)), c(4), 0), 2usize),
        (st(mul(c(2), add(v(0), c(3))), c(10), 0), 3),
        (st(add(mul(c(2), v(0)), c(4)), c(10), 0), 3),
        (st(v(0), c(5), 0), 0),
    ];
    for (s, want) in cases {
        let o = oracle(&s).expect("oracle");
        assert_eq!(o.opt, want, "opt for {:?}", s);
        if want > 0 {
            let acts = optimal_actions(&o, &s);
            assert!(!acts.is_empty());
            for a in acts.iter() {
                let n = apply(&s, a).expect("apply");
                assert_eq!(o.rem.get(&n), Some(&(want - 1)), "rem after {:?}", a);
            }
            let plan = oracle_plan(&o, &s).expect("plan");
            assert_eq!(plan.len(), want);
            let mut cur = s.clone();
            for a in plan.iter() { cur = apply(&cur, a).expect("apply"); }
            assert!(is_solved(&cur));
        }
    }
    // random states: the plan replays to a solved state and every optimal first action
    // drops rem by exactly one
    let mut rng = SplitMix64::new(0x1234_5678);
    let mut checked = 0;
    for _ in 0..60 {
        let s = match random_instance(&mut rng, 2, 0) { Some(x) => x, None => continue };
        if s.size() > 7 { continue; }
        let o = match oracle(&s) { Some(o) => o, None => continue };
        if o.opt == 0 { continue; }
        let acts = optimal_actions(&o, &s);
        assert!(!acts.is_empty(), "no optimal action for {:?}", s);
        for a in acts.iter() {
            let n = apply(&s, a).expect("apply");
            assert_eq!(o.rem.get(&n), Some(&(o.opt - 1)));
        }
        // every state with a rem value is in the ball
        for (x, _r) in o.rem.iter() {
            assert!(o.dist.contains_key(x), "rem outside the ball");
        }
        let plan = oracle_plan(&o, &s).expect("plan");
        assert_eq!(plan.len(), o.opt);
        let mut cur = s.clone();
        for a in plan.iter() { cur = apply(&cur, a).expect("apply"); }
        assert!(is_solved(&cur));
        checked += 1;
    }
    assert!(checked >= 10, "checked {}", checked);
}

// ---- the previous implementation, copied verbatim for an equivalence check ----------
fn old_remaining(root: &StateD, opt: usize, dist: &std::collections::HashMap<StateD, usize>)
    -> std::collections::HashMap<StateD, usize> {
    use std::collections::{HashMap, VecDeque};
    let mut preds: HashMap<&StateD, Vec<&StateD>> = HashMap::new();
    for (x, d) in dist.iter() {
        if *d >= opt { continue; }
        for a in candidates(x) {
            if let Ok(next) = apply(x, &a) {
                if let Some((k, _)) = dist.get_key_value(&next) {
                    preds.entry(k).or_insert_with(Vec::new).push(x);
                }
            }
        }
    }
    let mut rem: HashMap<StateD, usize> = HashMap::new();
    let mut q: VecDeque<&StateD> = VecDeque::new();
    for (x, d) in dist.iter() {
        if *d == opt && is_solved(x) { rem.insert(x.clone(), 0); q.push_back(x); }
    }
    if is_solved(root) { rem.insert(root.clone(), 0); q.push_back(root); }
    while let Some(x) = q.pop_front() {
        let r = rem[x];
        if let Some(ps) = preds.get(x) {
            for p in ps.iter() {
                if !rem.contains_key(*p) { rem.insert((*p).clone(), r + 1); q.push_back(p); }
            }
        }
    }
    rem
}

fn old_oracle(s: &StateD) -> Option<(usize, std::collections::HashMap<StateD, usize>, std::collections::HashMap<StateD, usize>)> {
    use std::collections::{HashMap, VecDeque};
    let mut dist: HashMap<StateD, usize> = HashMap::new();
    dist.insert(s.clone(), 0);
    if is_solved(s) {
        let mut rem = HashMap::new();
        rem.insert(s.clone(), 0usize);
        return Some((0, dist, rem));
    }
    let mut q: VecDeque<StateD> = VecDeque::new();
    q.push_back(s.clone());
    let mut found: Option<usize> = None;
    let mut expanded = 0usize;
    while let Some(cur) = q.pop_front() {
        let d = match dist.get(&cur) { Some(x) => *x, None => continue };
        if let Some(f) = found { if d >= f { break; } }
        if d >= ORACLE_DEPTH { continue; }
        expanded += 1;
        if expanded > ORACLE_CAP { return None; }
        for a in candidates(&cur) {
            let next = match apply(&cur, &a) { Ok(n) => n, Err(_) => continue };
            if dist.contains_key(&next) { continue; }
            dist.insert(next.clone(), d + 1);
            if dist.len() > ORACLE_STATES { return None; }
            if is_solved(&next) {
                if found.is_none() { found = Some(d + 1); }
            } else {
                let push = match found { None => true, Some(f) => d + 1 < f };
                if push { q.push_back(next); }
            }
        }
    }
    found.map(|f| {
        let rem = old_remaining(s, f, &dist);
        (f, dist, rem)
    })
}

#[test]
fn the_oracle_agrees_with_the_reference_algorithm() {
    let mut rng = SplitMix64::new(0x9abc_def1);
    let mut n = 0;
    for _ in 0..40 {
        let s = match random_instance(&mut rng, 3, 0) { Some(x) => x, None => continue };
        if s.size() > 9 { continue; }
        let new = oracle(&s);
        let old = old_oracle(&s);
        match (new, old) {
            (None, None) => {}
            (Some(a), Some((opt, dist, rem))) => {
                assert_eq!(a.opt, opt, "opt differs");
                assert_eq!(a.dist, dist, "dist differs");
                assert_eq!(a.rem, rem, "rem differs");
                assert_eq!(optimal_actions(&a, &s), optimal_actions(&a, &s));
                n += 1;
            }
            (x, y) => panic!("one is None: {:?} {:?}", x.is_some(), y.is_some()),
        }
    }
    assert!(n >= 10, "compared {}", n);
}
