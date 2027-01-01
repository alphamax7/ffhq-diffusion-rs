//! R2-01B — Gates A–E tests for the non-saturated expression action-selection task.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::expr::{self, Action, State};
use ffhq_diffusion_rs::r2::expr_b::{
    apply_b, candidates_b, check_b, heuristic_b, is_legal_b, progress, reference_b,
    target_set, ActionB,
};
use ffhq_diffusion_rs::r2::expr_gen::ExprExample;
use ffhq_diffusion_rs::r2::expr_gen_b::{
    budget_for, generate_manifest_b, leakage_audit_b, split_digest_b, ManifestB, SLACK,
};
use ffhq_diffusion_rs::r2::expr_learn_b::{
    best_action_b, evaluate_b, heuristic_policy_b, legal_candidates_b, reference_policy_b,
    setvalued_loss, step_loss_b, train_b, ModelB, RandomLegalB,
};

fn manifest() -> &'static ManifestB {
    static M: OnceLock<ManifestB> = OnceLock::new();
    M.get_or_init(|| generate_manifest_b().expect("manifest"))
}

fn tasks_of<'a>(m: &'a ManifestB, s: &str) -> Vec<&'a ExprExample> {
    m.tasks.iter().filter(|t| t.example.split == s).map(|t| &t.example).collect()
}

fn budgets_of(m: &ManifestB, s: &str) -> Vec<usize> {
    m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.budget).collect()
}

fn state_of(expr: &str) -> State {
    let e = expr::Expr::parse(expr).expect("parse");
    let ids: Vec<u32> = (0..e.size() as u32).rev().collect();
    expr::state_from_expr(&e, &ids).expect("state")
}

// ---- Gate A/B: swap semantics, progress measure, target set, checker ------------------

#[test]
fn swap_semantics_preserve_value_and_operator_count() {
    // (add (const 1/2) (const 3)) -> swap -> (add (const 3) (const 1/2))
    let st = state_of("(add (const 1/2) (const 3))");
    let root = st.root;
    let a = ActionB::SwapCommutativeChildren { id: root };
    assert!(is_legal_b(&st, &a), "an add node admits a swap");
    let next = apply_b(&st, &a).expect("swap");
    assert_eq!(next.value().unwrap(), st.value().unwrap(), "a swap preserves the exact value");
    assert_eq!(progress(&next), progress(&st), "a swap does not change the progress measure");
    let before = st.node(root).unwrap().args.clone();
    let after = next.node(root).unwrap().args.clone();
    assert_eq!(before.len(), 2);
    assert_eq!(before[0], after[1]);
    assert_eq!(before[1], after[0]);
    // swapping twice returns to the original state (a reversible no-op cycle)
    let back = apply_b(&next, &a).expect("swap back");
    assert_eq!(back, st);
    // mul is commutative too; sub and div are not
    assert!(is_legal_b(&state_of("(mul (const 2) (const 3))"), &ActionB::SwapCommutativeChildren { id: state_of("(mul (const 2) (const 3))").root }));
    let sub = state_of("(sub (const 2) (const 3))");
    assert!(!is_legal_b(&sub, &ActionB::SwapCommutativeChildren { id: sub.root }));
    let div = state_of("(div (const 2) (const 3))");
    assert!(!is_legal_b(&div, &ActionB::SwapCommutativeChildren { id: div.root }));
    // a constant is not swappable
    let c = state_of("(const 5)");
    assert!(!is_legal_b(&c, &ActionB::SwapCommutativeChildren { id: c.root }));
    // a reduction strictly lowers the progress measure
    let red = ActionB::ReduceNode { id: root };
    assert!(is_legal_b(&st, &red));
    let after_red = apply_b(&st, &red).expect("reduce");
    assert_eq!(progress(&after_red) + 1, progress(&st));
    assert_eq!(after_red.value().unwrap(), st.value().unwrap());
    assert!(after_red.is_const_root());
}

#[test]
fn target_set_is_all_progress_actions_and_never_a_swap() {
    let m = manifest();
    let mut saw_swap_candidate = 0usize;
    for e in tasks_of(m, "train").iter().take(60) {
        let mut cur = e.state.clone();
        loop {
            let legal = legal_candidates_b(&cur);
            let target = target_set(&cur);
            // every legal reduction is a target, every swap is not
            for a in legal.iter() {
                let expected = if cur.is_const_root() {
                    *a == ActionB::Stop
                } else {
                    matches!(a, ActionB::ReduceNode { .. })
                };
                assert_eq!(
                    target.iter().any(|t| t == a),
                    expected,
                    "target membership must be exactly the progress actions"
                );
            }
            if cur.is_const_root() {
                assert_eq!(target, vec![ActionB::Stop]);
                break;
            }
            // the target is not the whole legal candidate set: swaps exist
            if legal.len() > target.len() {
                saw_swap_candidate += 1;
            }
            assert!(!target.is_empty(), "a non-terminal state has a progress action");
            for a in target.iter() {
                let next = apply_b(&cur, a).expect("a target action applies");
                assert!(progress(&next) < progress(&cur), "a target action must strictly decrease progress");
            }
            let a = reference_b(&cur).expect("reference action");
            cur = apply_b(&cur, &a).expect("apply");
        }
    }
    assert!(saw_swap_candidate > 0, "states with swap candidates must occur");
}

#[test]
fn checker_b_accepts_both_orders_and_valid_swaps() {
    let m = manifest();
    for e in tasks_of(m, "train").iter().take(40) {
        // reference order
        let mut cur = e.state.clone();
        let mut steps = Vec::new();
        while let Some(a) = reference_b(&cur) {
            let next = apply_b(&cur, &a).unwrap();
            steps.push(check_b::Step { action: a, successor: next.clone() });
            let done = a == ActionB::Stop;
            cur = next;
            if done {
                break;
            }
        }
        assert_eq!(check_b::verify_trace(&e.state, &steps, steps.len()).expect("reference verifies"), e.answer);
        // heuristic order (a different valid reduction order)
        let mut cur = e.state.clone();
        let mut steps = Vec::new();
        while let Some(a) = heuristic_b(&cur) {
            let next = apply_b(&cur, &a).unwrap();
            steps.push(check_b::Step { action: a, successor: next.clone() });
            let done = a == ActionB::Stop;
            cur = next;
            if done {
                break;
            }
        }
        assert_eq!(check_b::verify_trace(&e.state, &steps, steps.len()).expect("heuristic verifies"), e.answer);
        // a valid trace that wastes one action on a swap, under the frozen budget
        if e.operators + 2 <= budget_for(e) {
            let mut cur = e.state.clone();
            let mut steps = Vec::new();
            if let Some(sw) = candidates_b(&cur)
                .into_iter()
                .find(|a| matches!(a, ActionB::SwapCommutativeChildren { .. }) && is_legal_b(&cur, a))
            {
                let next = apply_b(&cur, &sw).unwrap();
                steps.push(check_b::Step { action: sw, successor: next.clone() });
                cur = next;
                while let Some(a) = reference_b(&cur) {
                    let n2 = apply_b(&cur, &a).unwrap();
                    steps.push(check_b::Step { action: a, successor: n2.clone() });
                    let done = a == ActionB::Stop;
                    cur = n2;
                    if done {
                        break;
                    }
                }
                assert_eq!(
                    check_b::verify_trace(&e.state, &steps, budget_for(e)).expect("a swap then progress verifies"),
                    e.answer
                );
            }
        }
    }
}

#[test]
fn checker_b_rejects_corrupted_traces() {
    let m = manifest();
    let list = tasks_of(m, "train");
    let e = list.iter().find(|e| e.operators >= 3).expect("example");
    let a0 = reference_b(&e.state).expect("action");
    let s0 = apply_b(&e.state, &a0).unwrap();
    let good = check_b::Step { action: a0, successor: s0.clone() };

    // 1. unknown node id
    let bad = check_b::Step { action: ActionB::ReduceNode { id: 9999 }, successor: s0.clone() };
    assert!(check_b::verify_trace(&e.state, &[bad], 10).is_err());

    // 2. stale id (removed by the first reduction)
    let removed: Vec<u32> = e.state.nodes.iter().map(|n| n.id).filter(|id| s0.node(*id).is_none()).collect();
    assert!(!removed.is_empty());
    let stale = check_b::Step { action: ActionB::ReduceNode { id: removed[0] }, successor: s0.clone() };
    assert!(check_b::verify_trace(&e.state, &[good.clone(), stale], 10).is_err());

    // 3. a swap on a node that is not Add/Mul
    let sub_state = state_of("(sub (const 3) (const 1))");
    let sw = ActionB::SwapCommutativeChildren { id: sub_state.root };
    assert!(!is_legal_b(&sub_state, &sw));
    let bad = check_b::Step { action: sw, successor: sub_state.clone() };
    assert!(check_b::verify_trace(&sub_state, &[bad], 10).is_err());

    // 4. a swap that claims to have changed a constant instead
    let add_state = state_of("(add (const 1) (const 2))");
    let mut altered = add_state.clone();
    if let Some(n) = altered.nodes.iter_mut().find(|n| n.id == add_state.root) {
        n.kind = expr::NodeKind::Sub;
    }
    let bad = check_b::Step { action: ActionB::SwapCommutativeChildren { id: add_state.root }, successor: altered };
    assert!(check_b::verify_trace(&add_state, &[bad], 10).is_err());

    // 5. corrupted value in the successor of a reduction
    let mut altered = s0.clone();
    if let ActionB::ReduceNode { id } = a0 {
        if let Some(n) = altered.nodes.iter_mut().find(|n| n.id == id) {
            n.kind = expr::NodeKind::Const(ffhq_diffusion_rs::reasoning::rational::Rational::from_int(4242));
        }
    }
    let bad = check_b::Step { action: a0, successor: altered };
    assert!(check_b::verify_trace(&e.state, &[bad], 10).is_err());

    // 6. altered sibling
    let mut altered = s0.clone();
    if let Some(n) = altered.nodes.iter_mut().find(|n| matches!(n.kind, expr::NodeKind::Const(_)) && n.id != e.state.root) {
        if let expr::NodeKind::Const(c) = n.kind {
            n.kind = expr::NodeKind::Const(c.add(ffhq_diffusion_rs::reasoning::rational::Rational::from_int(1)).unwrap());
        }
        let bad = check_b::Step { action: a0, successor: altered };
        assert!(check_b::verify_trace(&e.state, &[bad], 10).is_err());
    }

    // 7. premature Stop
    let bad = check_b::Step { action: ActionB::Stop, successor: e.state.clone() };
    assert!(check_b::verify_trace(&e.state, &[bad], 10).is_err());

    // 8. action after Stop
    let one = list.iter().find(|e| e.operators == 1).unwrap();
    let a = reference_b(&one.state).unwrap();
    let s = apply_b(&one.state, &a).unwrap();
    let stop = check_b::Step { action: ActionB::Stop, successor: s.clone() };
    assert!(check_b::verify_trace(&one.state, &[check_b::Step { action: a, successor: s.clone() }, stop.clone(), stop.clone()], 10).is_err());

    // 9. budget overrun: one swap too many under the frozen budget
    let mut cur = e.state.clone();
    let mut steps = Vec::new();
    if let Some(sw) = legal_candidates_b(&cur).into_iter().find(|a| matches!(a, ActionB::SwapCommutativeChildren { .. })) {
        for _ in 0..2 {
            let next = apply_b(&cur, &sw).unwrap();
            steps.push(check_b::Step { action: sw, successor: next.clone() });
            cur = next;
        }
        while let Some(a) = reference_b(&cur) {
            let next = apply_b(&cur, &a).unwrap();
            steps.push(check_b::Step { action: a, successor: next.clone() });
            let done = a == ActionB::Stop;
            cur = next;
            if done {
                break;
            }
        }
        // the trace is valid but longer than the frozen budget (operators + 1 + SLACK)
        assert!(steps.len() > budget_for(e), "two swaps must exceed the frozen budget");
        assert!(check_b::verify_trace(&e.state, &steps, budget_for(e)).is_err());
        assert!(check_b::verify_trace(&e.state, &steps, steps.len()).is_ok());
    }

    // 10. division by zero is never legal
    let dz = state_of("(div (const 1) (const 0))");
    assert!(!is_legal_b(&dz, &ActionB::ReduceNode { id: dz.root }));
    assert!(apply_b(&dz, &ActionB::ReduceNode { id: dz.root }).is_err());

    // 11. trace without Stop
    assert!(check_b::verify_trace(&e.state, &[good], 10).is_err());

    // 12. malformed state (duplicate id)
    let mut broken = e.state.clone();
    if broken.nodes.len() > 1 {
        broken.nodes[1].id = broken.nodes[0].id;
        assert!(check_b::validate(&broken).is_err());
    }
}

#[test]
fn checker_b_is_independent_of_executor_policies_and_targets() {
    let src = include_str!("../src/r2/expr_b.rs");
    let start = src.find("pub mod check_b {").expect("checker module");
    let body = &src[start..];
    for forbidden in [
        "apply_b(", "candidates_b(", "reference_b", "heuristic_b", "target_set", "is_legal_b",
        "reduction_value_b", "progress(", "state_from_expr", "best_action", "legal_candidates",
    ] {
        assert!(!body.contains(forbidden), "the checker must not call {forbidden}");
    }
    assert!(body.contains("struct Frac"));
    assert!(body.contains("fn gcd"));
}

// ---- Gate C: invariance and information boundary -------------------------------------

#[test]
fn opaque_ids_and_candidate_order_do_not_encode_the_target() {
    let m = manifest();
    let perm = |id: u32| -> u32 { 4000 - id };
    for e in tasks_of(m, "train").iter().take(25) {
        let mut nodes: Vec<expr::Node> = e
            .state
            .nodes
            .iter()
            .map(|n| expr::Node { id: perm(n.id), kind: n.kind.clone(), args: n.args.iter().map(|a| perm(*a)).collect() })
            .collect();
        nodes.sort_by_key(|n| n.id);
        let renamed = State { nodes, root: perm(e.state.root) };
        assert_eq!(renamed.value().unwrap(), e.state.value().unwrap());
        assert_eq!(progress(&renamed), progress(&e.state));
        // the same number of legal candidates and the same number of targets
        let la = legal_candidates_b(&e.state).len();
        let lb = legal_candidates_b(&renamed).len();
        assert_eq!(la, lb);
        assert_eq!(target_set(&renamed).len(), target_set(&e.state).len());
        // the target position in the candidate order is spread out
        let legal = legal_candidates_b(&e.state);
        let tgt = target_set(&e.state);
        let pos: Vec<usize> = legal.iter().enumerate().filter(|(_, a)| tgt.iter().any(|t| t == *a)).map(|(i, _)| i).collect();
        assert!(!pos.is_empty());
    }
    // the reference action is not always the first candidate
    let mut positions = Vec::new();
    for e in tasks_of(m, "train").iter().take(400) {
        let legal = legal_candidates_b(&e.state);
        let tgt = target_set(&e.state);
        let first = legal.iter().position(|a| tgt.iter().any(|t| t == a)).expect("a target exists");
        positions.push(first);
    }
    let mut distinct = positions.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() >= 2, "the target sits at {distinct:?} positions only");
    let at_zero = positions.iter().filter(|p| **p == 0).count();
    assert!(at_zero * 4 < positions.len() * 3, "the target is first in {at_zero}/{} states", positions.len());
}

#[test]
fn model_inputs_exclude_answer_and_trace() {
    let m = manifest();
    let e = tasks_of(m, "train")[0].clone();
    let model = ModelB::init(ffhq_diffusion_rs::r2::expr_learn::D, 5);
    let a = best_action_b(&model, &e.state).expect("an action");
    assert!(is_legal_b(&e.state, &a));
    let mut other = e.clone();
    other.answer = ffhq_diffusion_rs::reasoning::rational::Rational::from_int(987654);
    other.trace = vec![Action::Stop];
    other.id = "expr/other/00000".to_string();
    let enc_a = ffhq_diffusion_rs::r2::expr_learn::encode(&model.base, &e.state);
    let enc_b = ffhq_diffusion_rs::r2::expr_learn::encode(&model.base, &other.state);
    let sa: Vec<f64> = legal_candidates_b(&e.state).iter().map(|x| ffhq_diffusion_rs::r2::expr_learn_b::action_score(&model, &enc_a, &e.state, x)).collect();
    let sb: Vec<f64> = legal_candidates_b(&other.state).iter().map(|x| ffhq_diffusion_rs::r2::expr_learn_b::action_score(&model, &enc_b, &other.state, x)).collect();
    assert_eq!(sa, sb, "the hidden answer and trace are not model inputs");
    assert!(!e.visible_text().contains('='));
}

// ---- Gate D: dataset ------------------------------------------------------------------

#[test]
fn manifest_b_is_deterministic_leak_free_and_budgeted() {
    let m = manifest();
    let again = generate_manifest_b().expect("again");
    for s in ["train", "val", "structural_holdout", "compositional_holdout", "depth_holdout", "adversarial"] {
        let a: Vec<_> = m.tasks.iter().filter(|t| t.example.split == s).cloned().collect();
        let b: Vec<_> = again.tasks.iter().filter(|t| t.example.split == s).cloned().collect();
        assert_eq!(split_digest_b(&a), split_digest_b(&b), "split {s} is not deterministic");
    }
    let l = leakage_audit_b(m);
    assert_eq!(l.duplicate_ids, 0);
    assert_eq!(l.canonical_cross_split, 0);
    assert_eq!(l.canonical_duplicates, 0);
    assert_eq!(l.structural_holdout_overlap, 0);
    assert_eq!(l.compositional_overlap, 0);
    assert_eq!(l.depth_overlap, 0);
    assert_eq!(l.visible_answer_leaks, 0);
    assert_eq!(l.visible_trace_leaks, 0);
    // every task has a swap opportunity and a budget that fits the reference trace
    for t in m.tasks.iter() {
        assert!(t.example.state.nodes.iter().any(|n| matches!(n.kind, expr::NodeKind::Add | expr::NodeKind::Mul)));
        assert_eq!(t.budget, t.example.operators + 1 + SLACK);
        assert_eq!(t.example.trace.len(), t.example.operators + 1);
        assert!(t.budget >= t.example.trace.len());
    }
    assert!(m.dropped > 0, "the swap filter must have dropped some tasks");
}

// ---- Gate E: set-valued objective, gradients, discriminability ------------------------

#[test]
fn setvalued_loss_is_nonzero_with_a_gradient_on_a_mixed_state() {
    // (add (const 1) (add (const 2) (const 3))): the root add is swappable and the inner
    // add is both reducible and swappable, so the legal set mixes targets and non-targets
    let st = state_of("(add (const 1) (add (const 2) (const 3)))");
    let model = ModelB::init(ffhq_diffusion_rs::r2::expr_learn::D, 1);
    let legal = legal_candidates_b(&st);
    let target = target_set(&st);
    assert!(legal.len() > target.len(), "the state must mix target and non-target candidates");
    let (loss, dscore, mass) = setvalued_loss(&model, &st).expect("loss");
    assert!(loss > 0.0, "the set-valued loss must be nonzero, got {loss}");
    assert!(mass < 1.0, "target probability mass must be below 1 at initialisation, got {mass}");
    assert!(dscore.iter().any(|d| d.abs() > 0.0), "the gradient must be nonzero");
    // a state with only target candidates (a reducible node without a swap) has zero loss
    let only = state_of("(sub (const 3) (const 1))");
    let (l2, _, m2) = setvalued_loss(&model, &only).expect("loss");
    assert!(l2 < 1e-9 && (m2 - 1.0).abs() < 1e-9, "a target-only state has zero loss");
    // the gradient is finite and the loss decreases after one step
    let (l0, g, gb_r, gb_s) = step_loss_b(&model, &st).expect("step");
    assert!(l0 > 0.0);
    let mut m2 = model.clone();
    m2.base.sgd(&g, 0.5);
    m2.bias_reduce -= 0.5 * gb_r;
    m2.bias_swap -= 0.5 * gb_s;
    let (l1, _, _) = setvalued_loss(&m2, &st).expect("loss");
    assert!(l1 < l0, "one gradient step must lower the set-valued loss ({l0} -> {l1})");
}

fn param_mut_b(m: &mut ModelB, i: usize) -> &mut f64 {
    if i < m.base.parameters() {
        let d = m.base.d;
        let mut i = i;
        macro_rules! walk {
            ($f:ident) => {
                if i < m.base.$f.len() {
                    return &mut m.base.$f[i];
                }
                i -= m.base.$f.len();
            };
        }
        walk!(wc);
        walk!(bc);
        walk!(wneg);
        walk!(bneg);
        walk!(wop);
        walk!(bop);
        walk!(wtdneg);
        walk!(btdneg);
        walk!(wtdop);
        walk!(btdop);
        walk!(ws);
        walk!(bs);
        if i < m.base.v.len() {
            return &mut m.base.v[i];
        }
        let _ = d;
        panic!("parameter index out of range");
    } else if i == m.base.parameters() {
        &mut m.bias_reduce
    } else {
        &mut m.bias_swap
    }
}

fn grad_at_b(g: &ffhq_diffusion_rs::r2::expr_learn::Grads, gb_r: f64, gb_s: f64, i: usize, n_base: usize) -> f64 {
    if i >= n_base {
        return if i == n_base { gb_r } else { gb_s };
    }
    let mut i = i;
    macro_rules! walk {
        ($f:ident) => {
            if i < g.$f.len() {
                return g.$f[i];
            }
            i -= g.$f.len();
        };
    }
    walk!(wc);
    walk!(bc);
    walk!(wneg);
    walk!(bneg);
    walk!(wop);
    walk!(bop);
    walk!(wtdneg);
    walk!(btdneg);
    walk!(wtdop);
    walk!(btdop);
    walk!(ws);
    walk!(bs);
    if i < g.v.len() {
        return g.v[i];
    }
    panic!("gradient index out of range");
}

#[test]
fn gradients_b_match_finite_differences() {
    let st = state_of("(add (const 1/2) (mul (const 3) (const 4)))");
    let model = ModelB::init(ffhq_diffusion_rs::r2::expr_learn::D, 2);
    let (loss0, g, gb_r, gb_s) = step_loss_b(&model, &st).expect("step");
    assert!(loss0 > 0.0, "a mixed state has a nonzero set-valued loss");
    let n_base = model.base.parameters();
    let eps = 1e-5;
    let mut max_rel = 0.0f64;
    for i in 0..model.parameters() {
        let mut mp = model.clone();
        let mut mm = model.clone();
        *param_mut_b(&mut mp, i) += eps;
        *param_mut_b(&mut mm, i) -= eps;
        let lp = step_loss_b(&mp, &st).expect("step").0;
        let lm = step_loss_b(&mm, &st).expect("step").0;
        let numeric = (lp - lm) / (2.0 * eps);
        let analytic = grad_at_b(&g, gb_r, gb_s, i, n_base);
        let denom = numeric.abs().max(analytic.abs()).max(1e-3);
        let rel = (numeric - analytic).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
        }
    }
    assert!(max_rel < 2e-2, "gradient mismatch: max relative error {max_rel}");
}

#[test]
fn discriminability_gate_random_is_worse_and_learned_beats_it() {
    let m = manifest();
    // the sealed evaluation split for the gate
    let split = "val";
    let ex: Vec<ExprExample> = tasks_of(m, split).into_iter().cloned().collect();
    let budgets = budgets_of(m, split);

    let r = evaluate_b(&ex, &budgets, reference_policy_b);
    let h = evaluate_b(&ex, &budgets, heuristic_policy_b);
    let mut rnd = RandomLegalB::new(0x5231_0001);
    let q = evaluate_b(&ex, &budgets, |st| rnd.next(st));
    assert_eq!(r.solved, r.examples, "the reference policy solves every task");
    assert_eq!(h.solved, h.examples, "the heuristic solves every task");
    assert!(
        q.solved * 2 < r.solved,
        "random legal must be materially worse than the reference: {}/{} vs {}/{}",
        q.solved, q.examples, r.solved, r.examples
    );
    assert!(q.nonprogress > 0, "random legal must waste actions on swaps");

    // the learned policy trained on a slice of train, evaluated on the same split
    let train: Vec<ExprExample> = tasks_of(m, "train").into_iter().take(1500).cloned().collect();
    let (model, stats) = train_b(&train, 3, 0.05, 1, ffhq_diffusion_rs::r2::expr_learn::D).expect("train");
    assert!(stats.final_loss < stats.initial_loss, "the set-valued loss must decrease");
    let l = evaluate_b(&ex, &budgets, |st| best_action_b(&model, st));
    assert_eq!(l.invalid, 0);
    assert_eq!(l.rejected, 0);
    assert!(
        l.solved > q.solved,
        "the learned policy must beat random legal: learned {}/{} vs random {}/{}",
        l.solved, l.examples, q.solved, q.examples
    );
    assert!(l.target_accuracy() > q.target_accuracy());
}
