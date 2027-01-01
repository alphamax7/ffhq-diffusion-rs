//! R2-01C — tests: constrained-task semantics, the independent checker, the anti-shortcut
//! gate and the encoder-vs-bias-only comparison.

use std::sync::OnceLock;

use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r2::expr;
use ffhq_diffusion_rs::r2::expr_b::ActionB;
use ffhq_diffusion_rs::r2::expr_b_audit::rerandomize_ids;
use ffhq_diffusion_rs::r2::expr_c::{
    apply_c, check_c, cost_of, is_legal_c, ops, optimal_cost, reference_c,
    target_actions, StateC,
};
use ffhq_diffusion_rs::r2::expr_gen_c::{
    generate_manifest_c, split_digest_c, ManifestC, SPLITS_C,
};
use ffhq_diffusion_rs::r2::expr_learn::D;
use ffhq_diffusion_rs::r2::expr_learn_c::{
    best_action_c, bias_only_c, evaluate_c, first_legal_policy_c, heuristic_policy_c,
    prefer_reduce_policy_c, reference_policy_c, train_c, RandomLegalC,
};

fn manifest() -> &'static ManifestC {
    static M: OnceLock<ManifestC> = OnceLock::new();
    M.get_or_init(|| generate_manifest_c().expect("manifest"))
}

fn tasks(m: &ManifestC, s: &str) -> Vec<ffhq_diffusion_rs::r2::expr_gen_c::TaskC> {
    m.tasks.iter().filter(|t| t.example.split == s).cloned().collect()
}

fn state_of(expr_text: &str, budget: i64) -> StateC {
    let e = expr::Expr::parse(expr_text).expect("parse");
    let ids: Vec<u32> = (0..e.size() as u32).rev().collect();
    let tree = expr::state_from_expr(&e, &ids).expect("state");
    StateC { tree, left: budget }
}

#[test]
fn prices_budgets_and_goal() {
    // (add (const 1) (const 2)): one operator, op_cost(Add)=2, ops=1 -> price 2*(1+1)=4
    let s = state_of("(add (const 1) (const 2))", 10);
    let root = s.tree.root;
    let reduce = ActionB::ReduceNode { id: root };
    assert_eq!(ops(&s.tree), 1);
    assert_eq!(cost_of(&s.tree, &reduce), 4);
    assert!(is_legal_c(&s, &reduce));
    let next = apply_c(&s, &reduce).expect("apply");
    assert_eq!(next.left, 6, "the budget is debited by the price");
    assert!(next.tree.is_const_root());
    assert_eq!(cost_of(&next.tree, &ActionB::Stop), 0);
    assert!(is_legal_c(&next, &ActionB::Stop));
    // an unaffordable action is illegal
    let poor = StateC { tree: s.tree.clone(), left: 3 };
    assert!(!is_legal_c(&poor, &reduce));
    assert!(apply_c(&poor, &reduce).is_err());
    // a swap costs 1 and changes neither value nor operator count
    let m = state_of("(mul (const 2) (const 3))", 10);
    let sw = ActionB::SwapCommutativeChildren { id: m.tree.root };
    assert_eq!(cost_of(&m.tree, &sw), 1);
    let after = apply_c(&m, &sw).expect("swap");
    assert_eq!(after.left, 9);
    assert_eq!(after.tree.value().unwrap(), m.tree.value().unwrap());
    assert_eq!(ops(&after.tree), ops(&m.tree));
    // optimal cost is the exact minimum
    let t = state_of("(add (const 1) (mul (const 2) (const 3)))", 100);
    let opt = optimal_cost(&t.tree);
    let target = target_actions(&t);
    assert!(!target.is_empty());
    // following the reference planner reaches a constant root within the optimum
    let mut cur = t.clone();
    let mut spent = 0;
    while !cur.tree.is_const_root() {
        let a = reference_c(&cur).expect("planner action");
        spent += cost_of(&cur.tree, &a);
        cur = apply_c(&cur, &a).expect("apply");
    }
    assert_eq!(spent, opt, "the reference planner pays exactly the optimum");
}

#[test]
fn checker_c_accepts_valid_traces_and_rejects_corruption() {
    let m = manifest();
    let ts = tasks(m, "val");
    let t = &ts[0];
    // build the reference trace
    let mut cur = StateC { tree: t.example.state.clone(), left: t.budget };
    let mut steps: Vec<check_c::Step> = Vec::new();
    while !cur.tree.is_const_root() {
        let a = reference_c(&cur).expect("planner");
        let next = apply_c(&cur, &a).expect("apply");
        steps.push(check_c::Step { action: a, successor: next.tree.clone(), left_after: next.left });
        cur = next;
    }
    steps.push(check_c::Step { action: ActionB::Stop, successor: cur.tree.clone(), left_after: cur.left });
    assert_eq!(check_c::verify_trace(&t.example.state, t.budget, &steps).expect("valid"), t.example.answer);

    // 1. wrong budget accounting
    let mut bad = steps.clone();
    bad[0].left_after += 1;
    assert!(check_c::verify_trace(&t.example.state, t.budget, &bad).is_err());

    // 2. an action that costs more than the budget left
    assert!(check_c::verify_trace(&t.example.state, 0, &steps).is_err());

    // 3. premature Stop (the root is not a constant yet)
    let bad = vec![check_c::Step { action: ActionB::Stop, successor: t.example.state.clone(), left_after: t.budget }];
    assert!(check_c::verify_trace(&t.example.state, t.budget, &bad).is_err());

    // 4. action after Stop
    let mut bad = steps.clone();
    bad.push(bad.last().unwrap().clone());
    assert!(check_c::verify_trace(&t.example.state, t.budget, &bad).is_err());

    // 5. a successor that changed the value
    let mut bad = steps.clone();
    let mut altered = bad[0].successor.clone();
    if let Some(n) = altered.nodes.iter_mut().find(|n| n.id == t.example.state.root) {
        n.kind = expr::NodeKind::Const(ffhq_diffusion_rs::reasoning::rational::Rational::from_int(999));
        n.args = Vec::new();
    }
    bad[0].successor = altered;
    assert!(check_c::verify_trace(&t.example.state, t.budget, &bad).is_err());

    // 6. an illegal action (a swap on a sub node)
    let sub = state_of("(sub (const 3) (const 1))", 10);
    let sw = ActionB::SwapCommutativeChildren { id: sub.tree.root };
    assert!(!is_legal_c(&sub, &sw));
    let bad = vec![check_c::Step { action: sw, successor: sub.tree.clone(), left_after: 9 }];
    assert!(check_c::verify_trace(&sub.tree, 10, &bad).is_err());

    // 7. a false exhaustion claim: the trace stops without Stop while a reduction is affordable
    let two = state_of("(add (const 1) (const 2))", 10);
    assert!(check_c::verify_trace(&two.tree, 10, &[]).is_err());

    // 8. a trace that stops without Stop when nothing is affordable IS accepted as an
    //    honest budget-exhaustion claim (it returns an error of the "no goal" kind)
    let poor = state_of("(add (const 1) (const 2))", 1);
    assert!(check_c::verify_trace(&poor.tree, 1, &[]).is_err());
}

#[test]
fn checker_c_is_independent_of_executor_and_planner() {
    let src = include_str!("../src/r2/expr_c.rs");
    let start = src.find("pub mod check_c {").expect("check_c");
    let body = &src[start..];
    for forbidden in [
        "apply_c(", "candidates_c(", "target_actions(", "reference_c", "heuristic_c", "is_legal_c",
        "optimal_cost(", "cost_of(", "op_cost(", "first_legal_c", "prefer_reduce_c", "best_action",
    ] {
        assert!(!body.contains(forbidden), "the checker must not call {forbidden}");
    }
    assert!(body.contains("struct Frac"));
    assert!(body.contains("fn gcd"));
    assert!(body.contains("fn price"));
}

#[test]
fn manifest_c_is_deterministic_and_budgeted() {
    let m = manifest();
    let again = generate_manifest_c().expect("again");
    for s in SPLITS_C {
        let a = tasks(m, s);
        let b = tasks(&again, s);
        assert_eq!(split_digest_c(&a), split_digest_c(&b), "split {s} is not deterministic");
        assert!(!a.is_empty());
        for t in a.iter() {
            assert_eq!(t.budget, t.optimal + t.slack, "the budget is the optimum plus the slack");
            assert_eq!(t.example.operators, t.example.state.nodes.iter().filter(|n| !matches!(n.kind, expr::NodeKind::Const(_))).count());
        }
    }
}

#[test]
fn anti_shortcut_gate_and_encoder_vs_bias_only() {
    let m = manifest();
    let val = tasks(m, "val");
    let sub: Vec<_> = val.iter().take(120).cloned().collect();

    // baselines on the same tasks
    let r = evaluate_c(&sub, reference_policy_c);
    let h = evaluate_c(&sub, heuristic_policy_c);
    let f = evaluate_c(&sub, first_legal_policy_c);
    let p = evaluate_c(&sub, prefer_reduce_policy_c);
    let mut rnd = RandomLegalC::new(11);
    let q = evaluate_c(&sub, |st| rnd.next(st));
    assert_eq!(r.success, r.tasks, "the reference planner solves the slice");
    assert!(f.success < r.success, "first-legal must not solve it");
    assert!(p.success < r.success, "a constant reduce preference must not solve it");
    assert!(q.success * 3 < r.success * 2, "random legal must be materially worse than the reference");
    assert!(h.success < r.success, "the greedy heuristic is not exact either");

    // learned encoder vs bias-only on the same slice, trained on a slice of train
    let train: Vec<_> = tasks(m, "train").into_iter().take(300).collect();
    let (model, stats) = train_c(&train, 3, 0.05, 1, D, true).expect("train");
    assert!(stats.final_loss < stats.initial_loss);
    let e = evaluate_c(&sub, |st| best_action_c(&model, st));
    let b = evaluate_c(&sub, |st| bias_only_c(&model, st));
    assert!(b.success < b.tasks, "the bias-only policy must not be perfect");
    assert!(
        e.success > b.success,
        "the encoder must beat bias-only on the same tasks: {} vs {}",
        e.success,
        b.success
    );
    assert_eq!(e.invalid, 0);
    assert_eq!(e.rejected, 0);
}

#[test]
fn opaque_ids_and_candidate_order_do_not_change_the_outcome() {
    let m = manifest();
    let val: Vec<_> = tasks(m, "val").into_iter().take(80).collect();
    let train: Vec<_> = tasks(m, "train").into_iter().take(200).collect();
    let (model, _) = train_c(&train, 2, 0.05, 1, D, true).expect("train");
    let base = evaluate_c(&val, |st| best_action_c(&model, st));

    // re-randomise the opaque ids of every state
    let mut rng = SplitMix64::new(0xABCD);
    let reval: Vec<_> = val
        .iter()
        .map(|t| {
            let mut c = t.clone();
            c.example.state = rerandomize_ids(&t.example.state, &mut rng);
            c
        })
        .collect();
    let re = evaluate_c(&reval, |st| best_action_c(&model, st));
    assert_eq!(re.success, base.success, "re-randomised ids must not change the outcome");

    // the target set is not biased to the front of the candidate order: the rate at which
    // the first candidate is a target should match the overall target rate
    let mut first_is_target = 0usize;
    let mut total = 0usize;
    let mut all_targets = 0usize;
    let mut all_legal = 0usize;
    for t in val.iter() {
        let s = StateC { tree: t.example.state.clone(), left: t.budget };
        let legal: Vec<ActionB> = ffhq_diffusion_rs::r2::expr_learn_c::legal_candidates_c(&s);
        let tgt = target_actions(&s);
        all_legal += legal.len();
        all_targets += tgt.len();
        if let Some(first) = legal.first() {
            total += 1;
            if tgt.iter().any(|x| x == first) {
                first_is_target += 1;
            }
        }
    }
    assert!(total > 0);
    let first_rate = first_is_target as f64 / total as f64;
    let all_rate = all_targets as f64 / all_legal.max(1) as f64;
    assert!(
        (first_rate - all_rate).abs() < 0.2,
        "the first candidate is a target {first_rate:.2} of the time vs {all_rate:.2} overall"
    );
}
