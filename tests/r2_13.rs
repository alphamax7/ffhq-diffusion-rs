//! R2-13 — focused tests for the budgeted metareasoning environment, its cost model,
//! the independent budget-accounting checker, the learned policy and the baselines.

use ffhq_diffusion_rs::r2::meta::{self, Act, Instance, MState, CHECK_COST, DECIDE_COST, MAX_STEPS};
use ffhq_diffusion_rs::r2::meta_check::{self, End};
use ffhq_diffusion_rs::r2::meta_learn::{self as ml, Net};

fn suite() -> Vec<Instance> {
    meta::generate_all()
}

fn find(suite: &[Instance], family: &str, slack_sign: i32) -> Instance {
    suite
        .iter()
        .find(|i| {
            let opt = i.value()[i.initial().known as usize] as i32;
            i.family == family && (i.budget as i32 - opt).signum() == slack_sign.signum()
        })
        .cloned()
        .unwrap()
}

#[test]
fn budget_accounting_never_exceeds_the_budget() {
    let suite = suite();
    // an adversarial policy that always picks the most expensive affordable action
    let spendthrift = |inst: &Instance, _s: &MState, c: &[Act], _step: usize| -> usize {
        let mut best = 0usize;
        for (i, a) in c.iter().enumerate() {
            if inst.cost(a) > inst.cost(&c[best]) {
                best = i;
            }
        }
        best
    };
    for (name, eps) in [
        ("exact", ml::run_exact(&suite)),
        ("random", ml::evaluate(&suite, ml::random_policy)),
        ("fixed_pref", ml::evaluate(&suite, ml::fixed_pref_policy)),
        ("greedy", ml::evaluate(&suite, ml::greedy_policy)),
        (
            "check_first",
            ml::evaluate(&suite, ml::fixed_check_first_policy),
        ),
        ("spendthrift", ml::evaluate(&suite, spendthrift)),
    ] {
        for e in eps.iter() {
            assert!(
                e.spent <= e.budget,
                "{} spent {} of budget {}",
                name,
                e.spent,
                e.budget
            );
            assert!(!e.verdict.over_budget, "{} went over budget", name);
        }
    }
    // the environment refuses an unaffordable action outright
    let inst = find(&suite, "chain", -1);
    let s = inst.initial();
    let a = Act::Decide;
    assert!(inst.legal(&s, &a));
    assert!(!inst.affordable(&s, &a), "budget {} < decide cost", inst.budget);
    assert!(inst.apply(&s, &a).is_err(), "an over-budget action must be refused");
    assert!(inst.candidates(&s).iter().all(|x| inst.cost(x) <= inst.remaining(&s)));
}

#[test]
fn action_legality() {
    let suite = suite();
    let inst = find(&suite, "chain", 1);
    let s0 = inst.initial();
    let t = inst.target;
    // an answer is illegal before the agent knows anything
    assert!(!inst.legal(&s0, &Act::AnswerYes));
    assert!(!inst.legal(&s0, &Act::AnswerNo));
    // checking the question itself is not a subgoal check
    assert!(!inst.legal(&s0, &Act::Check(t)));
    // a rule whose premises are not all known is illegal
    let bad = inst
        .rules
        .iter()
        .position(|r| r.prem.iter().any(|p| (s0.known >> p) & 1 == 0));
    if let Some(r) = bad {
        assert!(!inst.legal(&s0, &Act::Apply(r)));
    }
    // every candidate is legal and affordable
    for a in inst.candidates(&s0).iter() {
        assert!(inst.legal(&s0, a));
        assert!(inst.affordable(&s0, a));
    }
    // applying a legal rule makes its conclusion known
    let r = inst
        .rules
        .iter()
        .position(|r| r.prem.iter().all(|p| (s0.known >> p) & 1 == 1))
        .unwrap();
    let s1 = inst.apply(&s0, &Act::Apply(r)).unwrap();
    assert_eq!((s1.known >> inst.rules[r].concl) & 1, 1);
    assert!(s1.spent as u32 == inst.rules[r].cost as u32);
    // Decide is legal once, then not again
    let mut s = inst.initial();
    s.spent = 0;
    let big = Instance {
        budget: 100,
        ..inst.clone()
    };
    let sd = big.apply(&s, &Act::Decide).unwrap();
    assert!(sd.decided);
    assert!(!big.legal(&sd, &Act::Decide));
    // after Decide the truth may be answered directly
    assert!(big.legal(&sd, &Act::AnswerYes) || big.legal(&sd, &Act::AnswerNo));
    // a closed set without the target justifies "no"
    let closed = inst.closure();
    let under = suite
        .iter()
        .find(|i| i.family == "underivable")
        .cloned()
        .unwrap();
    assert!(!under.target_derivable());
    let sc = MState {
        known: closed,
        decided: false,
        spent: 0,
    };
    let su = MState {
        known: under.closure(),
        decided: false,
        spent: 0,
    };
    assert!(under.closed(su.known));
    assert!(under.legal(&su, &Act::AnswerNo));
    let _ = sc;
}

#[test]
fn the_exact_solver_is_optimal_and_the_checker_agrees() {
    let suite = suite();
    for inst in suite.iter() {
        let v = inst.value();
        let dp = v[inst.initial().known as usize];
        let dj = meta_check::optimal_cost(inst);
        assert_eq!(dp, dj, "DP and Dijkstra disagree on {}", inst.id);
        assert_eq!(inst.target_derivable(), meta_check::truth(inst), "{}", inst.id);
    }
    // the exact policy succeeds on every instance and spends exactly the optimal cost
    let eps = ml::run_exact(&suite);
    for (e, inst) in eps.iter().zip(suite.iter()) {
        assert!(e.verdict.success, "the exact policy fails on {}", inst.id);
        if e.verdict.abstain {
            assert_eq!(e.spent, 0, "the exact policy abstains at once on {}", inst.id);
        } else {
            assert_eq!(e.spent, e.optimal, "the exact policy must be optimal on {}", inst.id);
        }
        assert!(!e.verdict.over_budget);
    }
}

#[test]
fn verification_justifies_an_answer() {
    let suite = suite();
    let inst = find(&suite, "chain", 1);
    let big = Instance {
        budget: 100,
        ..inst.clone()
    };
    // deciding the question justifies an immediate answer
    let ep = ml::rollout(&big, |_i, s, c, _| {
        let pos = |a: &Act| c.iter().position(|x| x == a);
        if s.decided {
            pos(&Act::AnswerYes).or_else(|| pos(&Act::AnswerNo)).unwrap()
        } else {
            pos(&Act::Decide).unwrap()
        }
    });
    assert!(ep.verdict.success, "a decided answer is justified");
    assert!(ep.used_verifier);
    // a derivation justifies the answer too, without any decisive check
    let ep2 = ml::rollout(&inst, |i, s, c, _| {
        let v = i.value();
        ml::exact_policy(i, s, c, &v)
    });
    assert!(ep2.verdict.success);
    // an answer with no derivation and no decisive check is not justified
    let truth = inst.target_derivable();
    let fake = if truth {
        vec![Act::AnswerYes]
    } else {
        vec![Act::AnswerNo]
    };
    let v = meta_check::check(&inst, &fake);
    assert!(!v.legal, "the answer is illegal in the initial state");
    assert!(!v.success);
    // after Decide the same answer becomes legal and justified
    let mut acts = vec![Act::Decide];
    acts.extend(fake.iter().cloned());
    let v2 = meta_check::check(&big, &acts);
    assert!(v2.legal && v2.justified && v2.success, "decided answer accepted");
    // the wrong answer after Decide is rejected
    let wrong = if truth { Act::AnswerNo } else { Act::AnswerYes };
    let mut acts = vec![Act::Decide, wrong];
    acts.truncate(2);
    let v3 = meta_check::check(&big, &acts);
    assert!(!v3.success, "a wrong answer must be rejected");
}

#[test]
fn abstention_is_justified_only_when_the_budget_is_insufficient() {
    let suite = suite();
    let tight = find(&suite, "chain", -1);
    let loose = find(&suite, "chain", 1);
    assert!(meta_check::optimal_cost(&tight) > tight.budget);
    assert!(meta_check::optimal_cost(&loose) <= loose.budget);
    // abstaining on a tight instance is justified
    let v = meta_check::check(&tight, &[Act::Abstain]);
    assert!(v.abstain && v.abstain_justified && v.success);
    // abstaining on a loose instance is not
    let v2 = meta_check::check(&loose, &[Act::Abstain]);
    assert!(v2.abstain && !v2.abstain_justified && !v2.success);
    // and the exact policy abstains exactly on the tight ones
    let eps = ml::run_exact(&suite);
    let mut need = 0usize;
    let mut ok = 0usize;
    for (e, inst) in eps.iter().zip(suite.iter()) {
        if e.optimal > inst.budget {
            need += 1;
            if e.verdict.abstain {
                ok += 1;
            }
        }
    }
    assert!(need > 0, "the suite must contain insufficient budgets");
    assert_eq!(ok, need, "the exact policy must abstain exactly when it must");
}

#[test]
fn termination() {
    let suite = suite();
    // a policy that always picks the cheapest non-terminal action still terminates
    let staller = |inst: &Instance, _s: &MState, c: &[Act], _step: usize| -> usize {
        let mut best: Option<(u16, usize)> = None;
        for (i, a) in c.iter().enumerate() {
            if matches!(a, Act::AnswerYes | Act::AnswerNo | Act::Abstain) {
                continue;
            }
            let cost = inst.cost(a);
            if best.map(|(bc, _)| cost < bc).unwrap_or(true) {
                best = Some((cost, i));
            }
        }
        match best {
            Some((_, i)) => i,
            None => c.len() - 1,
        }
    };
    for inst in suite.iter() {
        let e = ml::rollout(inst, staller);
        assert!(e.actions.len() <= MAX_STEPS);
        assert!(
            e.end != End::Stuck || e.spent + 1 >= inst.budget || inst.candidates(&inst.initial()).is_empty(),
            "{} stalled with budget left",
            inst.id
        );
    }
    for e in ml::run_exact(&suite) {
        assert!(e.verdict.terminated);
        assert!(e.actions.len() <= MAX_STEPS);
    }
}

#[test]
fn hidden_labels_are_not_in_the_features() {
    let suite = suite();
    let inst = find(&suite, "decoy", 1);
    let s = inst.initial();
    let reach = ml::reaches_target(&inst);
    let cands = inst.candidates(&s);
    let f0: Vec<Vec<f64>> = cands
        .iter()
        .map(|a| ml::cand_features(&inst, &s, a, 0, reach))
        .collect();
    assert_eq!(f0[0].len(), ml::D_FEAT);
    // the id and the split are not features
    let mut j = inst.clone();
    j.id = "scrambled/zzz".to_string();
    j.split = "test".to_string();
    let f1: Vec<Vec<f64>> = cands
        .iter()
        .map(|a| ml::cand_features(&j, &s, a, 0, reach))
        .collect();
    assert_eq!(f0, f1, "the feature vector must ignore the id and the split");
    // every feature is finite and bounded
    for row in f0.iter() {
        for x in row.iter() {
            assert!(x.is_finite());
        }
    }
    // the truth of the question and the optimal cost are not features: two instances
    // that share the rules and the target but differ in the budget differ only through
    // the budget slots (0, 1, 7)
    let mut b1 = inst.clone();
    b1.budget = inst.budget + 5;
    let f2: Vec<Vec<f64>> = cands
        .iter()
        .map(|a| ml::cand_features(&b1, &s, a, 0, reach))
        .collect();
    for (r0, r2) in f0.iter().zip(f2.iter()) {
        for (k, (x, y)) in r0.iter().zip(r2.iter()).enumerate() {
            if ![0usize, 1, 7].contains(&k) {
                assert!((x - y).abs() < 1e-12, "feature {} changed with the budget", k);
            }
        }
    }
}

#[test]
fn deterministic_evaluation() {
    let suite = suite();
    let a = ml::evaluate(&suite, ml::greedy_policy);
    let b = ml::evaluate(&suite, ml::greedy_policy);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.actions, y.actions);
        assert_eq!(x.spent, y.spent);
        assert_eq!(x.end, y.end);
    }
    let r1 = ml::evaluate(&suite, ml::random_policy);
    let r2 = ml::evaluate(&suite, ml::random_policy);
    for (x, y) in r1.iter().zip(r2.iter()) {
        assert_eq!(x.actions, y.actions, "the random baseline is deterministic");
    }
    // the suite itself is deterministic
    let s2 = meta::generate_all();
    assert_eq!(suite.len(), s2.len());
    for (x, y) in suite.iter().zip(s2.iter()) {
        assert_eq!(x.id, y.id);
        assert_eq!(x.budget, y.budget);
        assert_eq!(meta::fingerprint(x), meta::fingerprint(y));
    }
}

#[test]
fn the_learned_policy_is_deterministic_and_beats_random() {
    let suite = suite();
    let train: Vec<Instance> = suite
        .iter()
        .filter(|i| i.split == "train")
        .cloned()
        .collect();
    let test: Vec<Instance> = suite
        .iter()
        .filter(|i| i.split == "test")
        .cloned()
        .collect();
    let samples = ml::samples_of(&train, 2, 0x5231_3300);
    assert!(!samples.is_empty());
    let mut n1 = Net::init(7);
    let h1 = ml::train(&mut n1, &samples, 40, 0.05, 7);
    assert!(h1.len() == 40);
    let mut n2 = Net::init(7);
    ml::train(&mut n2, &samples, 40, 0.05, 7);
    let mut p1 = ml::net_policy(&n1);
    let mut p2 = ml::net_policy(&n2);
    let e1: Vec<_> = test.iter().map(|i| ml::rollout(i, &mut p1)).collect();
    let e2: Vec<_> = test.iter().map(|i| ml::rollout(i, &mut p2)).collect();
    for (a, b) in e1.iter().zip(e2.iter()) {
        assert_eq!(a.actions, b.actions, "training is deterministic");
    }
    let learned = ml::aggregate(&e1).success_rate();
    let rand = ml::aggregate(&ml::evaluate(&test, ml::random_policy)).success_rate();
    assert!(
        learned > rand + 0.2,
        "the learned policy ({:.3}) must beat random ({:.3})",
        learned,
        rand
    );
}

#[test]
fn decoys_are_cheap_and_never_reach_the_target() {
    let suite = suite();
    for inst in suite.iter() {
        let reach = ml::reaches_target(inst);
        let on_path = reach.count_ones() as usize;
        // only the target, the chain facts and the two axioms can reach the target
        assert!(
            on_path <= 7,
            "{}: {} facts reach the target",
            inst.id,
            on_path
        );
        if inst.target_derivable() {
            for r in inst.rules.iter() {
                // a rule that leaves the path is a cheap decoy
                if (reach >> r.concl) & 1 == 0 {
                    assert_eq!(r.cost, 1, "{}: a decoy rule must be cheap", inst.id);
                }
            }
        }
        // on a derivable instance every axiom is on a path to the target
        if inst.target_derivable() {
            for a in inst.axioms.iter() {
                assert!((reach >> *a) & 1 == 1, "{}: axiom off the path", inst.id);
            }
        }
    }
    // an underivable instance has no rule that derives the target
    for inst in suite.iter().filter(|i| i.family == "underivable") {
        assert!(!inst.target_derivable());
        assert!(inst.rules.iter().all(|r| r.concl != inst.target));
    }
}

#[test]
fn the_checker_rejects_illegal_and_over_budget_episodes() {
    let suite = suite();
    let inst = find(&suite, "chain", 1);
    // an illegal action
    let v = meta_check::check(&inst, &[Act::Check(inst.target)]);
    assert!(!v.legal && !v.success);
    // an action sequence that is longer than the budget allows
    let mut acts: Vec<Act> = Vec::new();
    for _ in 0..40 {
        acts.push(Act::Decide);
    }
    let v2 = meta_check::check(&inst, &acts);
    assert!(!v2.legal || !v2.within_budget, "a repeated decide is rejected");
    // an empty episode is not terminated
    let v3 = meta_check::check(&inst, &[]);
    assert!(!v3.terminated && !v3.success);
    // the checker agrees with the environment on the cost of an episode
    let ep = ml::rollout(&inst, ml::greedy_policy);
    let v4 = meta_check::check(&inst, &ep.actions);
    assert_eq!(v4.spent, ep.spent);
    assert_eq!(v4.success, ep.verdict.success);
    // the constants of the cost model are the documented ones
    assert_eq!(CHECK_COST, 4);
    assert_eq!(DECIDE_COST, 10);
}
