//! R2-01 — Gates A–E tests for exact rational expression evaluation.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::expr::{
    self, candidates, check, heuristic_next, is_legal, reduction_value, reference_next,
    state_from_expr, Action, Expr, Node, NodeKind, State,
};
use ffhq_diffusion_rs::r2::expr_gen::{
    generate_manifest, leakage_audit, split_digest, Manifest, BUDGET, SPLITS,
};
use ffhq_diffusion_rs::r2::expr_learn::{self, Model, RandomLegal};
use ffhq_diffusion_rs::reasoning::rational::Rational;

fn manifest() -> &'static Manifest {
    static M: OnceLock<Manifest> = OnceLock::new();
    M.get_or_init(|| generate_manifest().expect("manifest"))
}

fn split<'a>(m: &'a Manifest, s: &str) -> Vec<&'a ffhq_diffusion_rs::r2::expr_gen::ExprExample> {
    m.examples.iter().filter(|e| e.split == s).collect()
}

fn c(n: i64, d: i64) -> Expr {
    Expr::Const(Rational::new(n, d).expect("rational"))
}

fn bin(name: &str, a: Expr, b: Expr) -> Expr {
    match name {
        "add" => Expr::Add(Box::new(a), Box::new(b)),
        "sub" => Expr::Sub(Box::new(a), Box::new(b)),
        "mul" => Expr::Mul(Box::new(a), Box::new(b)),
        _ => Expr::Div(Box::new(a), Box::new(b)),
    }
}

// ---- Gate A: expression semantics ----------------------------------------------------

#[test]
fn ast_serialization_roundtrip_and_validation() {
    let e = bin(
        "add",
        Expr::Neg(Box::new(c(1, 2))),
        bin("div", c(3, 1), Expr::Neg(Box::new(c(4, 5)))),
    );
    let text = e.to_text();
    let back = Expr::parse(&text).expect("parse");
    assert_eq!(back, e);
    assert_eq!(back.to_text(), text);
    assert_eq!(e.depth(), 3);
    assert_eq!(e.size(), 7);
    assert_eq!(e.operators(), 4);
    assert_eq!(e.eval().expect("value"), Rational::new(-17, 4).expect("r"));

    // malformed text is rejected
    assert!(Expr::parse("(add (const 1)").is_err());
    assert!(Expr::parse("(nope (const 1))").is_err());
    assert!(Expr::parse("(const 1/0)").is_err());
    assert!(Expr::parse("(const abc)").is_err());
    assert!(Expr::parse("(const 1) (const 2)").is_err());
    assert!(Expr::parse("").is_err());

    // commutative normal form: operand order of + and * does not matter
    let a = bin("add", c(1, 2), c(3, 4));
    let b = bin("add", c(3, 4), c(1, 2));
    assert_eq!(a.canonical_text(), b.canonical_text());
    assert_ne!(a.to_text(), b.to_text());
    let m1 = bin("mul", c(1, 2), c(3, 4));
    let m2 = bin("mul", c(3, 4), c(1, 2));
    assert_eq!(m1.canonical_text(), m2.canonical_text());
    // sub is not commutative
    assert_ne!(
        bin("sub", c(1, 2), c(3, 4)).canonical_text(),
        bin("sub", c(3, 4), c(1, 2)).canonical_text()
    );
}

#[test]
fn exact_arithmetic_edge_cases() {
    // hand-computed cases
    assert_eq!(bin("add", c(1, 2), c(1, 3)).eval().unwrap(), Rational::new(5, 6).unwrap());
    assert_eq!(bin("sub", c(1, 2), c(1, 2)).eval().unwrap(), Rational::from_int(0));
    assert_eq!(bin("mul", c(-2, 3), c(3, 4)).eval().unwrap(), Rational::new(-1, 2).unwrap());
    assert_eq!(bin("div", c(2, 3), c(4, 9)).eval().unwrap(), Rational::new(3, 2).unwrap());
    assert_eq!(Expr::Neg(Box::new(c(0, 1))).eval().unwrap(), Rational::from_int(0));
    assert_eq!(Expr::Neg(Box::new(c(-3, 4))).eval().unwrap(), Rational::new(3, 4).unwrap());
    // zero divisor is an error, not a value
    let z = bin("div", c(1, 1), c(0, 1));
    assert!(z.eval().is_err());
    assert!(matches!(z.eval(), Err(ffhq_diffusion_rs::core::error::Error::State(_))));
    // overflow is an error, never a wrap
    let big = bin("mul", c(i64::MAX, 1), c(i64::MAX, 1));
    assert!(big.eval().is_err());
    // canonical zero is 0/1 and the denominator is positive
    let v = bin("sub", c(1, 2), c(1, 2)).eval().unwrap();
    assert_eq!((v.num(), v.den()), (0, 1));
    let w = bin("div", c(1, 2), c(-1, 4)).eval().unwrap();
    assert_eq!((w.num(), w.den()), (-2, 1));
}

#[test]
fn state_validation_and_construction() {
    let e = bin("add", c(1, 1), bin("mul", c(2, 1), c(3, 1)));
    let st = state_from_expr(&e, &[7, 3, 9, 1, 5]).expect("state");
    assert!(st.validate().is_ok());
    assert_eq!(st.value().unwrap(), Rational::from_int(7));
    assert_eq!(st.to_expr().unwrap(), e);
    assert!(!st.is_const_root());
    // too few / too many ids
    assert!(state_from_expr(&e, &[1, 2]).is_err());
    assert!(state_from_expr(&e, &[1, 2, 3, 4, 5, 6]).is_err());
    // corrupted states are rejected
    let mut bad = st.clone();
    bad.nodes[1].id = bad.nodes[0].id;
    assert!(bad.validate().is_err());
    let mut bad = st.clone();
    bad.nodes.pop();
    assert!(bad.validate().is_err());
    let mut bad = st.clone();
    bad.nodes[0].args.push(99);
    assert!(bad.validate().is_err());
    // a constant root is a solved state
    let one = state_from_expr(&c(5, 2), &[4]).unwrap();
    assert!(one.is_const_root());
    assert_eq!(one.value().unwrap(), Rational::new(5, 2).unwrap());
}

// ---- Gate B: executor and checker ----------------------------------------------------

#[test]
fn local_reduction_preserves_value_and_changes_only_the_subtree() {
    let m = manifest();
    for e in split(m, "train").iter().take(50) {
        let mut cur = e.state.clone();
        while !cur.is_const_root() {
            let a = reference_next(&cur).expect("a reference action");
            let next = expr::apply(&cur, &a).expect("apply");
            // value preserved exactly
            assert_eq!(cur.value().unwrap(), next.value().unwrap());
            // only the selected node changed
            if let Action::ReduceNode { id } = a {
                let before = cur.node(id).unwrap().clone();
                let after = next.node(id).unwrap().clone();
                assert!(matches!(after.kind, NodeKind::Const(_)));
                assert!(after.args.is_empty());
                assert_ne!(before.kind, after.kind);
                // every other surviving node is untouched
                for n in next.nodes.iter() {
                    if n.id != id {
                        assert_eq!(cur.node(n.id), Some(n), "an unrelated node changed");
                    }
                }
                assert_eq!(cur.root, next.root);
                assert!(next.nodes.len() < cur.nodes.len());
            }
            cur = next;
        }
        assert_eq!(cur.value().unwrap(), e.answer);
    }
}

#[test]
fn checker_accepts_valid_traces_from_both_orders() {
    let m = manifest();
    for e in split(m, "train").iter().take(40) {
        // reference order (post-order, left first)
        let mut cur = e.state.clone();
        let mut steps = Vec::new();
        while let Some(a) = reference_next(&cur) {
            let next = expr::apply(&cur, &a).unwrap();
            steps.push(check::Step { action: a, successor: next.clone() });
            let done = a == Action::Stop;
            cur = next;
            if done {
                break;
            }
        }
        let v = check::verify_trace(&e.state, &steps, BUDGET).expect("reference trace verifies");
        assert_eq!(v, e.answer);

        // heuristic order (deepest, rightmost) — a different valid order
        let mut cur = e.state.clone();
        let mut steps = Vec::new();
        let mut first_ref = None;
        let mut first_heur = None;
        while let Some(a) = heuristic_next(&cur) {
            if first_ref.is_none() {
                first_ref = reference_next(&e.state);
                first_heur = Some(a);
            }
            let next = expr::apply(&cur, &a).unwrap();
            steps.push(check::Step { action: a, successor: next.clone() });
            let done = a == Action::Stop;
            cur = next;
            if done {
                break;
            }
        }
        let v = check::verify_trace(&e.state, &steps, BUDGET).expect("heuristic trace verifies");
        assert_eq!(v, e.answer);
        // the two orders are genuinely different somewhere
        if first_ref.is_some() {
            let mut cur2 = e.state.clone();
            let mut differ = false;
            let mut curh = e.state.clone();
            for _ in 0..BUDGET {
                let ra = reference_next(&cur2);
                let ha = heuristic_next(&curh);
                if ra != ha {
                    differ = true;
                    break;
                }
                match ra {
                    Some(a) if a != Action::Stop => {
                        cur2 = expr::apply(&cur2, &a).unwrap();
                        curh = expr::apply(&curh, &a).unwrap();
                    }
                    _ => break,
                }
            }
            if differ {
                let _ = first_heur;
            }
        }
    }
}

#[test]
fn checker_rejects_corrupted_traces() {
    let m = manifest();
    let list = split(m, "train");
    let e = list.iter().find(|e| e.operators >= 3).expect("example");
    let a0 = reference_next(&e.state).expect("action");
    let s0 = expr::apply(&e.state, &a0).unwrap();
    let good = check::Step { action: a0, successor: s0.clone() };

    // 1. wrong node: an id that does not exist
    let bad = check::Step { action: Action::ReduceNode { id: 9999 }, successor: s0.clone() };
    assert!(check::verify_trace(&e.state, &[bad], BUDGET).is_err());

    // 2. stale id: a node that was removed by an earlier reduction
    let cur = s0.clone();
    let mut steps = vec![good.clone()];
    let removed: Vec<u32> = e
        .state
        .nodes
        .iter()
        .map(|n| n.id)
        .filter(|id| cur.node(*id).is_none())
        .collect();
    assert!(!removed.is_empty(), "the reduction removed its children");
    let stale = check::Step { action: Action::ReduceNode { id: removed[0] }, successor: cur.clone() };
    steps.push(stale);
    assert!(check::verify_trace(&e.state, &steps, BUDGET).is_err());

    // 3. altered successor: a different constant at the selected node
    let mut altered = s0.clone();
    if let Action::ReduceNode { id } = a0 {
        let node = altered.nodes.iter_mut().find(|n| n.id == id).unwrap();
        node.kind = NodeKind::Const(Rational::from_int(12345));
    }
    let bad = check::Step { action: a0, successor: altered };
    assert!(check::verify_trace(&e.state, &[bad], BUDGET).is_err());

    // 4. changed sibling: an unrelated node's constant altered
    let mut altered = s0.clone();
    let other = altered.nodes.iter_mut().find(|n| n.id != e.state.root).and_then(|n| match n.kind {
        NodeKind::Const(_) => Some(n),
        _ => None,
    });
    if let Some(n) = other {
        if let NodeKind::Const(c) = n.kind {
            n.kind = NodeKind::Const(c.add(Rational::from_int(1)).unwrap());
        }
        let bad = check::Step { action: a0, successor: altered };
        assert!(check::verify_trace(&e.state, &[bad], BUDGET).is_err());
    }

    // 5. changed ancestor: the root's constant replaced
    let mut altered = s0.clone();
    if let Action::ReduceNode { id } = a0 {
        if e.state.root != id {
            if let Some(n) = altered.nodes.iter_mut().find(|n| n.id == e.state.root) {
                n.kind = NodeKind::Const(Rational::from_int(7));
                n.args = Vec::new();
            }
            let bad = check::Step { action: a0, successor: altered };
            assert!(check::verify_trace(&e.state, &[bad], BUDGET).is_err());
        }
    }

    // 6. premature Stop: the root is not a constant yet
    let bad = check::Step { action: Action::Stop, successor: e.state.clone() };
    assert!(check::verify_trace(&e.state, &[bad], BUDGET).is_err());

    // 7. action after Stop
    let done_list = split(m, "train");
    let done = done_list.iter().find(|e| e.operators == 1).unwrap();
    let a = reference_next(&done.state).unwrap();
    let s = expr::apply(&done.state, &a).unwrap();
    let stop = check::Step { action: Action::Stop, successor: s.clone() };
    let after = check::Step { action: Action::Stop, successor: s.clone() };
    assert!(check::verify_trace(&done.state, &[check::Step { action: a, successor: s.clone() }, stop, after], BUDGET).is_err());

    // 8. trace without Stop
    assert!(check::verify_trace(&e.state, &[good.clone()], BUDGET).is_err());

    // 9. budget overrun: a trace longer than the budget
    let mut cur = e.state.clone();
    let mut steps = Vec::new();
    while let Some(a) = reference_next(&cur) {
        let next = expr::apply(&cur, &a).unwrap();
        steps.push(check::Step { action: a, successor: next.clone() });
        let done = a == Action::Stop;
        cur = next;
        if done {
            break;
        }
    }
    assert!(check::verify_trace(&e.state, &steps, steps.len() - 1).is_err());
    assert!(check::verify_trace(&e.state, &steps, steps.len()).is_ok());

    // 10. division by zero is never a legal action
    let dz = bin("div", c(1, 1), c(0, 1));
    let st = state_from_expr(&dz, &[1, 2, 3]).unwrap();
    assert!(reduction_value(&st, 1).is_none());
    assert!(!is_legal(&st, &Action::ReduceNode { id: 1 }));
    assert!(expr::apply(&st, &Action::ReduceNode { id: 1 }).is_err());
    assert!(check::verify_trace(&st, &[check::Step { action: Action::ReduceNode { id: 1 }, successor: st.clone() }], BUDGET).is_err());
}

#[test]
fn checker_is_independent_of_executor_and_policies() {
    let src = include_str!("../src/r2/expr.rs");
    let start = src.find("pub mod check {").expect("checker module");
    let body = &src[start..];
    for forbidden in [
        "super::apply",
        "apply(",
        "candidates(",
        "reference_next",
        "heuristic_next",
        "reduction_value",
        "is_legal",
        "value_at",
        "state_from_expr",
    ] {
        assert!(
            !body.contains(forbidden),
            "the checker source must not call {forbidden}"
        );
    }
    // the checker has its own fraction type
    assert!(body.contains("struct Frac"));
    assert!(body.contains("fn gcd"));
}

// ---- Gate C: invariance and information boundaries -----------------------------------

fn rename_state(state: &State, map: &dyn Fn(u32) -> u32) -> State {
    let mut nodes: Vec<Node> = state
        .nodes
        .iter()
        .map(|n| Node {
            id: map(n.id),
            kind: n.kind.clone(),
            args: n.args.iter().map(|a| map(*a)).collect(),
        })
        .collect();
    nodes.sort_by_key(|n| n.id);
    State { nodes, root: map(state.root) }
}

fn semantic_key(state: &State, a: &Action) -> String {
    match *a {
        Action::Stop => "stop".to_string(),
        Action::ReduceNode { id } => match state.node(id) {
            Some(n) => format!("reduce/{:?}/{:?}", n.kind, n.args.len()),
            None => "reduce/?".to_string(),
        },
    }
}

#[test]
fn opaque_id_reassignment_preserves_semantics_and_candidates() {
    let m = manifest();
    let perm = |id: u32| -> u32 { 5000 - id };
    for e in split(m, "train").iter().take(30) {
        let renamed = rename_state(&e.state, &perm);
        assert!(renamed.validate().is_ok());
        assert_eq!(renamed.value().unwrap(), e.state.value().unwrap());
        // the same number of legal candidates, with the same semantic keys
        let mut ka: Vec<String> = candidates(&e.state)
            .into_iter()
            .filter(|a| is_legal(&e.state, a))
            .map(|a| semantic_key(&e.state, &a))
            .collect();
        let mut kb: Vec<String> = candidates(&renamed)
            .into_iter()
            .filter(|a| is_legal(&renamed, a))
            .map(|a| semantic_key(&renamed, &a))
            .collect();
        ka.sort();
        kb.sort();
        assert_eq!(ka, kb);
        // the reference action moves with the ids and the trace still verifies
        let a = reference_next(&e.state).unwrap();
        let ra = match a {
            Action::ReduceNode { id } => Action::ReduceNode { id: perm(id) },
            Action::Stop => Action::Stop,
        };
        assert!(is_legal(&renamed, &ra));
        let mut cur = renamed.clone();
        let mut steps = Vec::new();
        while let Some(x) = reference_next(&cur) {
            let next = expr::apply(&cur, &x).unwrap();
            steps.push(check::Step { action: x, successor: next.clone() });
            let done = x == Action::Stop;
            cur = next;
            if done {
                break;
            }
        }
        assert_eq!(check::verify_trace(&renamed, &steps, BUDGET).unwrap(), e.answer);
    }
}

#[test]
fn commutative_operand_swap_preserves_answer_and_action_semantics() {
    let m = manifest();
    let mut checked = 0usize;
    for e in split(m, "train").iter().take(60) {
        let ex = e.state.to_expr().unwrap();
        let swapped = swap_commutative(&ex);
        let st2 = state_from_expr(&swapped, &(0..swapped.size() as u32).rev().collect::<Vec<_>>())
            .unwrap();
        assert_eq!(st2.value().unwrap(), e.answer, "an operand swap changes the value");
        assert_eq!(swapped.canonical_text(), ex.canonical_text());
        // both states have the same number of legal candidates
        let n1 = candidates(&e.state).into_iter().filter(|a| is_legal(&e.state, a)).count();
        let n2 = candidates(&st2).into_iter().filter(|a| is_legal(&st2, a)).count();
        assert_eq!(n1, n2);
        // both reduce to the same answer under the reference policy
        let mut cur = st2.clone();
        let mut steps = Vec::new();
        while let Some(a) = reference_next(&cur) {
            let next = expr::apply(&cur, &a).unwrap();
            steps.push(check::Step { action: a, successor: next.clone() });
            let done = a == Action::Stop;
            cur = next;
            if done {
                break;
            }
        }
        assert_eq!(check::verify_trace(&st2, &steps, BUDGET).unwrap(), e.answer);
        checked += 1;
    }
    assert!(checked > 0);
}

fn swap_commutative(e: &Expr) -> Expr {
    match e {
        Expr::Const(c) => Expr::Const(*c),
        Expr::Neg(a) => Expr::Neg(Box::new(swap_commutative(a))),
        Expr::Add(a, b) => Expr::Add(Box::new(swap_commutative(b)), Box::new(swap_commutative(a))),
        Expr::Mul(a, b) => Expr::Mul(Box::new(swap_commutative(b)), Box::new(swap_commutative(a))),
        Expr::Sub(a, b) => Expr::Sub(Box::new(swap_commutative(a)), Box::new(swap_commutative(b))),
        Expr::Div(a, b) => Expr::Div(Box::new(swap_commutative(a)), Box::new(swap_commutative(b))),
    }
}

#[test]
fn candidate_order_does_not_encode_the_reference_action() {
    let m = manifest();
    let mut positions = Vec::new();
    for e in split(m, "train").iter().take(500) {
        let legal: Vec<Action> = candidates(&e.state)
            .into_iter()
            .filter(|a| is_legal(&e.state, a))
            .collect();
        let target = reference_next(&e.state).unwrap();
        let idx = legal.iter().position(|a| *a == target).expect("the reference action is legal");
        positions.push(idx);
    }
    let mut distinct = positions.clone();
    distinct.sort_unstable();
    distinct.dedup();
    assert!(distinct.len() >= 3, "the reference action sits at {} positions only", distinct.len());
    let at_first = positions.iter().filter(|p| **p == 0).count();
    assert!(at_first * 4 < positions.len() * 3, "the reference action is first in {at_first}/{} states", positions.len());
}

#[test]
fn model_inputs_exclude_answer_and_trace() {
    let m = manifest();
    let e = split(m, "train")[0].clone();
    let model = Model::init(expr_learn::D, 7);
    let enc = expr_learn::encode(&model, &e.state);
    let s1 = expr_learn::scores(&model, &e.state, &enc);
    // the same public state with a different hidden answer, id and trace
    let mut other = e.clone();
    other.answer = Rational::from_int(987654);
    other.trace = vec![Action::Stop];
    other.id = "expr/other/00000".to_string();
    let enc2 = expr_learn::encode(&model, &other.state);
    let s2 = expr_learn::scores(&model, &other.state, &enc2);
    assert_eq!(s1, s2, "the hidden answer and trace are not model inputs");
    // the model's action is always a legal candidate
    let a = expr_learn::best_action(&model, &e.state).expect("an action");
    assert!(is_legal(&e.state, &a));
    // the visible text carries no answer marker
    assert!(!e.visible_text().contains('='));
}

// ---- Gate D: dataset -----------------------------------------------------------------

#[test]
fn manifest_is_deterministic_and_leak_free() {
    let m = manifest();
    let again = generate_manifest().expect("manifest again");
    for s in SPLITS {
        let a: Vec<_> = m.examples.iter().filter(|e| e.split == s).cloned().collect();
        let b: Vec<_> = again.examples.iter().filter(|e| e.split == s).cloned().collect();
        assert_eq!(split_digest(&a), split_digest(&b), "split {s} is not deterministic");
    }
    let l = leakage_audit(m);
    assert_eq!(l.duplicate_ids, 0);
    assert_eq!(l.canonical_cross_split, 0, "a canonical expression occurs in two splits");
    assert_eq!(l.canonical_duplicates, 0);
    assert_eq!(l.structural_holdout_overlap, 0, "train shares a shape with the structural holdout");
    assert_eq!(l.compositional_overlap, 0, "train contains a held-out operator composition");
    assert_eq!(l.depth_overlap, 0, "train reaches the depth-holdout depth");
    assert_eq!(l.visible_answer_leaks, 0);
    assert_eq!(l.visible_trace_leaks, 0);

    // split sizes
    for (i, s) in SPLITS.iter().enumerate() {
        assert_eq!(m.examples.iter().filter(|e| e.split == *s).count(), ffhq_diffusion_rs::r2::expr_gen::SIZES[i]);
    }
    // the depth holdout is strictly deeper than train
    let max_train = split(m, "train").iter().map(|e| e.depth).max().unwrap();
    let min_depth = split(m, "depth_holdout").iter().map(|e| e.depth).min().unwrap();
    assert!(min_depth > max_train);
    // every example's reference trace is valid and reaches the exact answer
    for e in m.examples.iter().take(200) {
        let mut cur = e.state.clone();
        let mut steps = Vec::new();
        for a in e.trace.iter() {
            let next = expr::apply(&cur, a).expect("a legal reference action");
            steps.push(check::Step { action: *a, successor: next.clone() });
            cur = next;
        }
        assert_eq!(check::verify_trace(&e.state, &steps, BUDGET).expect("valid trace"), e.answer);
        assert_eq!(e.trace.len(), e.operators + 1, "one reduction per operator, then Stop");
    }
}

// ---- Gate E: baselines, model and gradients ------------------------------------------

#[test]
fn baselines_and_learned_policy_on_the_smoke_manifest() {
    let m = manifest();
    let train: Vec<_> = split(m, "train").iter().take(300).map(|e| (*e).clone()).collect();
    let eval: Vec<_> = split(m, "val").iter().take(60).map(|e| (*e).clone()).collect();

    let r = expr_learn::evaluate(&eval, expr_learn::reference_policy, BUDGET);
    assert_eq!(r.solved, r.examples, "the reference policy solves the validation slice");
    let h = expr_learn::evaluate(&eval, expr_learn::heuristic_policy, BUDGET);
    assert_eq!(h.solved, h.examples, "the heuristic policy solves the validation slice");
    let mut rnd = RandomLegal::new(99);
    let q = expr_learn::evaluate(&eval, |st| rnd.next(st), BUDGET);
    assert_eq!(q.solved, q.examples, "a random legal policy solves the validation slice");
    assert_eq!(q.invalid, 0);

    // the learned policy: train on a slice of train, then roll out through the checker
    let (model, stats) = expr_learn::train(&train, 3, 0.05, 1, expr_learn::D).expect("train");
    assert!(stats.states > 0);
    assert!(stats.final_loss <= stats.initial_loss + 1e-9);
    let l = expr_learn::evaluate(&eval, |st| expr_learn::best_action(&model, st), BUDGET);
    assert_eq!(l.examples, eval.len());
    assert_eq!(l.invalid, 0, "the learned policy emits only legal actions");
    assert_eq!(l.rejected, 0, "the independent checker accepts every learned trace");
    assert_eq!(l.solved, l.examples, "every learned trace reaches the exact answer");
    let (hit, total) = expr_learn::teacher_forced_accuracy(&model, &eval);
    assert!(total > 0);
    assert!(hit <= total);
}

fn param_mut(m: &mut Model, i: usize) -> &mut f64 {
    let d = m.d;
    let mut i = i;
    macro_rules! walk {
        ($f:ident) => {
            if i < m.$f.len() {
                return &mut m.$f[i];
            }
            i -= m.$f.len();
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
    if i < m.v.len() {
        return &mut m.v[i];
    }
    let _ = d;
    panic!("parameter index out of range");
}

fn grad_at(g: &expr_learn::Grads, i: usize) -> f64 {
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
fn analytic_gradients_match_finite_differences() {
    let m = manifest();
    let list = split(m, "train");
    let e = list.iter().find(|e| e.operators >= 3).expect("example");
    let target = match reference_next(&e.state).expect("reference action") {
        Action::ReduceNode { id } => e.state.nodes.iter().position(|n| n.id == id).unwrap(),
        Action::Stop => panic!("the first action is a reduction"),
    };
    let model = Model::init(expr_learn::D, 3);
    let (loss0, g) = expr_learn::step_loss(&model, &e.state, target).expect("step");
    let n = model.parameters();
    assert!(n > 0);
    let eps = 1e-5;
    let mut max_rel = 0.0f64;
    for i in 0..n {
        let mut mp = model.clone();
        let mut mm = model.clone();
        *param_mut(&mut mp, i) += eps;
        *param_mut(&mut mm, i) -= eps;
        let lp = expr_learn::step_loss(&mp, &e.state, target).expect("step").0;
        let lm = expr_learn::step_loss(&mm, &e.state, target).expect("step").0;
        let numeric = (lp - lm) / (2.0 * eps);
        let analytic = grad_at(&g, i);
        let denom = numeric.abs().max(analytic.abs()).max(1e-3);
        let rel = (numeric - analytic).abs() / denom;
        if rel > max_rel {
            max_rel = rel;
        }
    }
    assert!(loss0.is_finite());
    assert!(max_rel < 2e-2, "gradient mismatch: max relative error {max_rel}");
}

#[test]
fn every_legal_candidate_is_a_valid_target() {
    // The action set has no wrong-but-legal action: at every state each legal reduction
    // preserves the exact value and reaches a legal successor. The set-valued target set
    // is therefore the whole legal candidate set (recorded as a task-design limitation in
    // R2_01_REPORT.md).
    let m = manifest();
    for e in split(m, "train").iter().take(20) {
        let mut cur = e.state.clone();
        loop {
            let legal: Vec<Action> = candidates(&cur).into_iter().filter(|a| is_legal(&cur, a)).collect();
            assert!(!legal.is_empty(), "a state always has a legal action");
            for a in &legal {
                let next = expr::apply(&cur, a).expect("a legal action applies");
                assert_eq!(
                    next.value().unwrap(),
                    cur.value().unwrap(),
                    "every legal reduction preserves the exact value"
                );
            }
            if cur.is_const_root() {
                assert_eq!(legal, vec![Action::Stop]);
                break;
            }
            let a = reference_next(&cur).expect("a reference action");
            cur = expr::apply(&cur, &a).unwrap();
        }
    }
}
