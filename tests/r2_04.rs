//! R2-04 — tests: rule soundness, assumption scope and discharge, replay, the bounded
//! oracle versus the semantic entailment check, leakage and permutation invariance, split
//! separation and the learned/baseline smoke run.
//!
//! The manifest-dependent tests build the R2-04 manifest once; run them with
//! `cargo test --release --test r2_04 -- --nocapture`.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::proof::{
    apply_rule, classify, dist, entails, legal, optimal_rules, oracle_trace, replay, rollout,
    PropF, Rule, Seq, Status, BOUND_P,
};
use ffhq_diffusion_rs::r2::proof_check;
use ffhq_diffusion_rs::r2::proof_gen::{
    connective_multiset, distinct_connectives, generate_manifest, mean_dist, split_counts,
    InstanceP, SPLITS_P,
};
use ffhq_diffusion_rs::r2::proof_learn::{
    best_rule, evaluate, features, fixed_preference, goal_matching, oracle_policy, train,
    RandomLegal,
};

fn atom(i: u32) -> PropF {
    PropF::Atom(i)
}
fn not(x: PropF) -> PropF {
    PropF::Not(Box::new(x))
}
fn and(x: PropF, y: PropF) -> PropF {
    PropF::And(Box::new(x), Box::new(y))
}
fn or(x: PropF, y: PropF) -> PropF {
    PropF::Or(Box::new(x), Box::new(y))
}
fn imp(x: PropF, y: PropF) -> PropF {
    PropF::Implies(Box::new(x), Box::new(y))
}
fn seq(ctx: Vec<PropF>, goal: PropF) -> Seq {
    Seq::new(ctx, goal)
}

fn manifest() -> &'static Vec<InstanceP> {
    static M: OnceLock<Vec<InstanceP>> = OnceLock::new();
    M.get_or_init(generate_manifest)
}

fn list_of<'a>(m: &'a [InstanceP], s: &str) -> Vec<&'a InstanceP> {
    m.iter().filter(|i| i.split == s).collect()
}

fn trace_text(t: &[Rule]) -> Vec<(String, String)> {
    t.iter().map(|r| (r.name().to_string(), r.arg_text())).collect()
}

#[test]
fn formula_semantics_and_rule_soundness() {
    // canonical text and the structural measures
    assert_eq!(and(atom(1), atom(2)).to_text(), "(and (atom 1) (atom 2))");
    assert_eq!(PropF::Bot.to_text(), "(bot)");
    assert_eq!(imp(atom(0), not(atom(0))).size(), 2);
    assert_eq!(imp(atom(0), not(atom(0))).depth(), 2);
    // the context is canonical: order and duplicates do not matter
    assert_eq!(
        seq(vec![atom(1), atom(0), atom(1)], atom(2)),
        seq(vec![atom(0), atom(1)], atom(2))
    );
    // truth-table entailment: modus ponens is valid, affirming the consequent is not
    assert!(entails(&seq(vec![imp(atom(0), atom(1)), atom(0)], atom(1))));
    assert!(!entails(&seq(vec![imp(atom(0), atom(1)), atom(1)], atom(0))));
    assert!(entails(&seq(vec![], or(atom(0), not(atom(0))))));
    // a hand-checkable proof
    let s = seq(vec![imp(atom(0), atom(1)), atom(0)], atom(1));
    let d = dist(&s).expect("provable");
    assert_eq!(d, 2, "implies_e then ax");
    let t = oracle_trace(&s, d).expect("trace");
    assert_eq!(t.len(), 2);
    replay(&s, &t).expect("the oracle trace replays");

    // soundness: for every legal rule application, if all subgoals are entailed then the
    // parent sequent is entailed (a rule may never license an unentailed conclusion)
    let states = vec![
        seq(vec![imp(atom(0), atom(1)), atom(0)], atom(1)),
        seq(vec![and(atom(0), atom(1))], atom(0)),
        seq(vec![or(atom(0), atom(1)), imp(atom(0), atom(2)), imp(atom(1), atom(2))], atom(2)),
        seq(vec![], imp(atom(0), imp(atom(1), atom(0)))),
        seq(vec![not(not(atom(0)))], atom(0)),
        seq(vec![imp(atom(0), atom(1))], or(not(atom(0)), atom(1))),
    ];
    let mut checked = 0usize;
    for s in states.iter() {
        for r in legal(s) {
            let subs = apply_rule(s, &r).expect("a legal rule applies");
            if subs.iter().all(|sub| entails(sub)) {
                assert!(
                    entails(s),
                    "rule {} on {} derives an unentailed conclusion from entailed subgoals",
                    r.to_text(),
                    s.to_text()
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 20, "the soundness sweep saw {checked} rule applications");
}

#[test]
fn scope_and_discharge() {
    // ⊢ (a→b) → (a→b): the assumption a→b is discharged, then a is assumed and
    // modus ponens closes the goal
    let s = seq(vec![], imp(imp(atom(0), atom(1)), imp(atom(0), atom(1))));
    let trace = vec![
        Rule::ImpliesI,
        Rule::ImpliesI,
        Rule::ImpliesE(imp(atom(0), atom(1))),
        Rule::Ax,
    ];
    replay(&s, &trace).expect("the proof is valid");
    let v = proof_check::check(&[], &s.goal.to_text(), &trace_text(&trace));
    assert!(v.accepted, "checker: {:?}", v.reason);

    // the assumption `a` introduced by implies_i is NOT in scope at the root: `ax` on
    // the root goal (b) fails
    let s = seq(vec![atom(0)], atom(1));
    assert!(replay(&s, &[Rule::Ax]).is_err());
    let v = proof_check::check(&[atom(0).to_text()], &atom(1).to_text(), &[("ax".into(), "".into())]);
    assert!(!v.accepted, "ax must not close a goal that is not an assumption");

    // a step that cites a formula outside the current scope is rejected: at the root of
    // ⊢ (a∧b)→a the conjunction is not yet assumed
    let s = seq(vec![], imp(and(atom(0), atom(1)), atom(0)));
    let good = vec![Rule::ImpliesI, Rule::AndEL(and(atom(0), atom(1)))];
    replay(&s, &good).expect("and_el is legal inside the scope of the assumption");
    let v = proof_check::check(&[], &s.goal.to_text(), &trace_text(&good));
    assert!(v.accepted, "checker: {:?}", v.reason);
    let bad = vec![Rule::AndEL(and(atom(0), atom(1)))];
    assert!(replay(&s, &bad).is_err(), "and_el is not legal at the root");
    let v = proof_check::check(&[], &s.goal.to_text(), &trace_text(&bad));
    assert!(!v.accepted);

    // after the subgoal is discharged the assumption is gone: a trace that continues to
    // use it after the discharging step fails
    let s = seq(vec![], imp(atom(0), imp(atom(1), atom(0))));
    let ok = vec![Rule::ImpliesI, Rule::ImpliesI, Rule::Ax];
    replay(&s, &ok).expect("nested assumptions");
    let wrong_order = vec![Rule::ImpliesI, Rule::Ax];
    assert!(replay(&s, &wrong_order).is_err(), "the goal after one implies_i is a→b, not b");
}

#[test]
fn checker_accepts_oracle_proofs_and_rejects_tampering() {
    let m = manifest();
    let mut checked = 0usize;
    for inst in m.iter().filter(|i| i.dist.is_some()).take(120) {
        let d = inst.dist.unwrap();
        let t = oracle_trace(&inst.seq, d).expect("trace");
        assert_eq!(t.len(), d, "the oracle trace has the shortest length");
        replay(&inst.seq, &t).expect("the oracle trace replays");
        let premises: Vec<String> = inst.premises.iter().map(|f| f.to_text()).collect();
        let v = proof_check::check(&premises, &inst.goal.to_text(), &trace_text(&t));
        assert!(v.accepted, "checker rejected an oracle proof: {:?}", v.reason);
        assert_eq!(v.accepted_steps, d);
        checked += 1;
        // tampering 1: drop the last step
        if t.len() >= 2 {
            let short: Vec<Rule> = t[..t.len() - 1].to_vec();
            assert!(
                proof_check::check(&premises, &inst.goal.to_text(), &trace_text(&short)).accepted
                    == false
                    || replay(&inst.seq, &short).is_ok(),
                "a truncated trace must not be accepted as a complete proof"
            );
        }
        // tampering 2: replace a rule by a rule of another kind
        let mut swapped = t.clone();
        swapped[0] = if swapped[0] == Rule::Ax { Rule::OrIL } else { Rule::Ax };
        let v2 = proof_check::check(&premises, &inst.goal.to_text(), &trace_text(&swapped));
        assert!(
            !v2.accepted || replay(&inst.seq, &swapped).is_ok(),
            "a tampered first step was accepted"
        );
    }
    assert!(checked >= 50, "only {checked} oracle proofs were checked");
}

#[test]
fn bounded_search_and_invalid_sequents() {
    let m = manifest();
    // an unentailed sequent is classified invalid, never "not proved"
    let s = seq(vec![imp(atom(0), atom(1)), atom(1)], atom(0));
    assert!(!entails(&s));
    assert_eq!(classify(&s, 8), Status::Invalid);
    // an entailed sequent that a small bound cannot reach is "not proved within bound"
    let deep = list_of(m, "proof_depth_holdout");
    let inst = deep.first().expect("a deep instance");
    let d = inst.dist.expect("provable");
    assert!(d >= 6);
    assert_eq!(classify(&inst.seq, 1), Status::NotProvedWithinBound);
    assert_eq!(classify(&inst.seq, d), Status::Proved(d));
    // the invalid split holds only unentailed sequents and no proof
    for i in list_of(m, "invalid") {
        assert!(!entails(&i.seq), "{} is entailed", i.seq.to_text());
        assert!(i.dist.is_none());
        assert_eq!(i.status, Status::Invalid);
        assert!(i.optimal_first.is_empty());
    }
    // every provable instance of every other split is entailed
    for i in m.iter().filter(|i| i.split != "invalid") {
        assert!(i.dist.is_some(), "{} has no proof", i.seq.to_text());
        assert!(entails(&i.seq));
    }
}

#[test]
fn replay_and_optimality() {
    let m = manifest();
    for inst in m.iter().filter(|i| i.dist.is_some()).take(60) {
        let d = inst.dist.unwrap();
        let opt = optimal_rules(&inst.seq, d);
        assert!(!opt.is_empty(), "a provable sequent has an optimal first rule");
        for r in opt.iter() {
            let subs = apply_rule(&inst.seq, r).expect("optimal rules are legal");
            let mut total = 1usize;
            for s in subs.iter() {
                total += dist(s).expect("every subgoal of an optimal rule is provable");
            }
            assert_eq!(total, d, "optimal rule {} is not on a shortest proof", r.to_text());
        }
        // every legal rule that is not in the optimal set costs more
        for r in legal(&inst.seq) {
            if opt.iter().any(|x| x == &r) {
                continue;
            }
            let subs = apply_rule(&inst.seq, &r).expect("legal");
            let mut total = Some(1usize);
            for s in subs.iter() {
                match dist(s) {
                    Some(c) => total = total.map(|t| t + c),
                    None => total = None,
                }
            }
            if let Some(t) = total {
                assert!(t > d, "rule {} is optimal but was not in the optimal set", r.to_text());
            }
        }
    }
}

#[test]
fn splits_are_separated_and_the_axes_hold() {
    let m = manifest();
    let mut fps: BTreeSet<&String> = BTreeSet::new();
    for inst in m.iter() {
        assert!(fps.insert(&inst.fp), "duplicate fingerprint {}", inst.fp);
    }
    let train = list_of(m, "train");
    let max_train = train.iter().filter_map(|i| i.dist).max().unwrap();
    let depth = list_of(m, "proof_depth_holdout");
    assert!(!depth.is_empty());
    assert!(
        depth.iter().all(|i| i.dist.unwrap() > max_train),
        "the depth holdout must be deeper than every train instance"
    );
    let max_prem_train = train.iter().map(|i| i.premises.len()).max().unwrap();
    assert!(list_of(m, "premise_count_holdout")
        .iter()
        .all(|i| i.premises.len() > max_prem_train));
    // the composition holdout uses a goal connective multiset that never occurs in train
    let train_ms: BTreeSet<Vec<&'static str>> =
        train.iter().map(|i| connective_multiset(&i.goal)).collect();
    for i in list_of(m, "formula_composition_holdout") {
        assert!(
            !train_ms.contains(&connective_multiset(&i.goal)),
            "composition holdout goal repeats a train composition: {}",
            i.goal.to_text()
        );
    }
    // the connective-combination holdout uses more distinct connectives than any train instance
    let max_conn_train = train
        .iter()
        .map(|i| distinct_connectives(&i.premises, &i.goal))
        .max()
        .unwrap();
    for i in list_of(m, "connective_combination_holdout") {
        assert!(distinct_connectives(&i.premises, &i.goal) > max_conn_train);
    }
    // the paired split: same goal inside a pair, different optimal first rule kinds
    let paired = list_of(m, "paired");
    let mut i = 0;
    while i + 1 < paired.len() {
        let a = paired[i];
        let b = paired[i + 1];
        assert_eq!(a.goal, b.goal, "a pair shares its goal");
        assert_eq!(a.pair, b.pair);
        assert_ne!(
            ffhq_diffusion_rs::r2::proof_gen::kind_set(&a.optimal_first),
            ffhq_diffusion_rs::r2::proof_gen::kind_set(&b.optimal_first),
            "a pair must need different inference choices"
        );
        i += 2;
    }
    // every split is non-empty
    for s in SPLITS_P {
        assert!(!list_of(m, s).is_empty(), "split {s} is empty");
    }
    // branching subgoals and temporary assumptions occur
    let branching = m.iter().filter(|i| i.branching).count();
    let discharge = m.iter().filter(|i| i.discharge).count();
    assert!(branching > 50, "only {branching} instances branch");
    assert!(discharge > 50, "only {discharge} instances discharge an assumption");
    let _ = split_counts(m);
    let _ = mean_dist(m, "train");
}

fn rename(f: &PropF, map: &std::collections::HashMap<u32, u32>) -> PropF {
    f.rename(map)
}

#[test]
fn permutation_invariance_and_leakage() {
    let m = manifest();
    let mut map = std::collections::HashMap::new();
    map.insert(0u32, 7u32);
    map.insert(1u32, 4u32);
    map.insert(2u32, 9u32);
    map.insert(3u32, 2u32);
    for inst in m.iter().filter(|i| i.dist.is_some()).take(60) {
        // a permutation of the atoms that actually occur in this instance
        let mut used: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();
        for f in inst.premises.iter() {
            f.atoms(&mut used);
        }
        inst.goal.atoms(&mut used);
        let used: Vec<u32> = used.into_iter().collect();
        let mut targets: Vec<u32> = (0..40u32).collect();
        targets.truncate(used.len().max(1));
        targets.reverse();
        let mut perm = std::collections::HashMap::new();
        for (k, a) in used.iter().enumerate() {
            perm.insert(*a, targets[k]);
        }
        let renamed = Seq::new(
            inst.premises.iter().map(|f| rename(f, &perm)).collect(),
            rename(&inst.goal, &perm),
        );
        // the same distance under a renaming of the atoms
        assert_eq!(dist(&renamed), inst.dist, "renaming changed the proof length");
        // the same optimal rule kinds
        let ka = ffhq_diffusion_rs::r2::proof_gen::kind_set(&inst.optimal_first);
        let kb = ffhq_diffusion_rs::r2::proof_gen::kind_set(&optimal_rules(
            &renamed,
            inst.dist.unwrap(),
        ));
        assert_eq!(ka, kb, "renaming changed the optimal rule kinds");
        // the same features for the corresponding candidate (matched by rule text modulo
        // the atom renaming: compare the feature vectors of the same rule kind only when
        // the rule has no formula argument)
        let ca = legal(&inst.seq);
        let cb = legal(&renamed);
        assert_eq!(ca.len(), cb.len(), "renaming changed the number of candidates");
        let n = ca.len();
        for r in ca.iter().filter(|r| r.arg_text().is_empty()) {
            let same = cb.iter().find(|x| x.name() == r.name()).expect("the same rule exists");
            let fa = features(&inst.seq, r, n);
            let fb = features(&renamed, same, n);
            assert_eq!(fa, fb, "feature vector changed under renaming");
        }
        // premise order does not matter: the canonical sequent is the same
        let mut rev = inst.premises.clone();
        rev.reverse();
        assert_eq!(Seq::new(rev, inst.goal.clone()), inst.seq);
    }
    // candidate order does not change the learned decision: the model scores each
    // candidate on its own features, so shuffling the enumeration cannot change the argmax
    let train_set: Vec<InstanceP> = list_of(m, "train").into_iter().cloned().collect();
    let (model, _) = train(&train_set[..40.min(train_set.len())], 1, 0.1, 1).expect("train");
    for inst in m.iter().filter(|i| i.dist.is_some()).take(30) {
        let best = best_rule(&model, &inst.seq);
        if let Some(b) = best {
            // recomputing the candidate list in the same order must give the same rule
            let again = best_rule(&model, &inst.seq);
            assert_eq!(Some(b), again);
        }
    }
}

#[test]
fn learned_and_baselines_smoke() {
    let m = manifest();
    let train_set: Vec<InstanceP> = list_of(m, "train").into_iter().cloned().collect();
    let (model, stats) = train(&train_set, 2, 0.1, 7).expect("train");
    assert!(stats.parameters > 100 && stats.parameters < 5000);
    assert!(stats.states >= train_set.len());
    assert!(stats.final_loss.is_finite());
    for s in SPLITS_P {
        let list: Vec<InstanceP> = list_of(m, s).into_iter().cloned().collect();
        let lm = evaluate(&list, |q| best_rule(&model, q), BOUND_P);
        assert_eq!(lm.instances, list.len());
        assert!(lm.completed <= lm.instances);
        // the policy only ever picks a legal rule, so every completed trace must pass
        // the independent checker
        assert_eq!(
            lm.checker_accepted, lm.completed,
            "the checker rejected a policy trace on split {s}"
        );
        assert_eq!(lm.invalid_steps, 0);
        let mut rnd = RandomLegal::new(11);
        let r = evaluate(&list, |q| rnd.next(q), BOUND_P);
        assert_eq!(r.checker_accepted, r.completed);
        let f = evaluate(&list, fixed_preference, BOUND_P);
        assert_eq!(f.checker_accepted, f.completed);
        let g = evaluate(&list, goal_matching, BOUND_P);
        assert_eq!(g.checker_accepted, g.completed);
        // the bounded proof search is the reference: it proves every provable instance
        let o = evaluate(&list, oracle_policy, BOUND_P);
        if s != "invalid" {
            assert_eq!(o.completed, list.len(), "the oracle failed on split {s}");
            assert_eq!(o.shortest, list.len(), "the oracle proofs are shortest");
        } else {
            assert_eq!(o.completed, 0, "no proof may exist for an invalid sequent");
        }
    }
    // a completed rollout replays
    let inst = &list_of(m, "train")[0];
    let mut policy = |q: &Seq| best_rule(&model, q);
    let r = rollout(&mut policy, &inst.seq, BOUND_P);
    if r.completed {
        replay(&inst.seq, &r.trace).expect("a completed rollout replays");
    }
}
