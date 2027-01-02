//! R2-11 — tests of the robustness / adversarial-generalization perturbations.
//!
//! The frozen R2-10 suite is generated once (`OnceLock`) and the five perturbation suites
//! over the `test` split are built once. The tests establish: the perturbation generator
//! is deterministic; every invariant perturbation preserves the reference answer of every
//! stage variant and the task key; every semantic perturbation changes only the final
//! answer and changes it genuinely; the exact reference solves every perturbed task and
//! the independent checker accepts its submission (label correctness); renaming is a
//! bijection / involution; no perturbation metadata reaches the task or the candidate
//! features; the checker rejects a wrong answer label on a perturbed task.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::ics::{self, IcsKey, IcsTask, Inst, Op};
use ffhq_diffusion_rs::r2::ics_check;
use ffhq_diffusion_rs::r2::ics_gen;
use ffhq_diffusion_rs::r2::ics_learn;
use ffhq_diffusion_rs::r2::robust::{self, PerturbMeta};
use ffhq_diffusion_rs::r2::robust_eval;

type Perturbed = Vec<Option<(IcsTask, IcsKey, PerturbMeta)>>;

static SUITE: OnceLock<Vec<(IcsTask, IcsKey)>> = OnceLock::new();

fn suite() -> &'static Vec<(IcsTask, IcsKey)> {
    SUITE.get_or_init(|| {
        let pool = ics_gen::Pool::build();
        ics_gen::generate_all(&pool)
    })
}

fn clean() -> Vec<(IcsTask, IcsKey)> {
    suite()
        .iter()
        .filter(|(t, _)| t.split == "test")
        .cloned()
        .collect()
}

static PERTS: OnceLock<Vec<(String, Perturbed)>> = OnceLock::new();

fn perts() -> &'static Vec<(String, Perturbed)> {
    PERTS.get_or_init(|| {
        let c = clean();
        robust::FAMILIES
            .iter()
            .map(|f| (f.to_string(), robust::perturb_suite(&c, f, 0x5231_3011)))
            .collect()
    })
}

/// A small sample of clean test tasks: two per test family.
fn sample() -> Vec<(IcsTask, IcsKey)> {
    let c = clean();
    let mut seen: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let mut out = Vec::new();
    for (t, k) in c.iter() {
        let n = seen.entry(t.family.clone()).or_insert(0);
        if *n < 2 {
            out.push((t.clone(), k.clone()));
            *n += 1;
        }
    }
    out
}

#[test]
fn perturbations_are_deterministic() {
    let s = sample();
    for fam in robust::FAMILIES.iter() {
        for (task, key) in s.iter() {
            let a = robust::perturb_task(task, key, fam, 0x5231_3011);
            let b = robust::perturb_task(task, key, fam, 0x5231_3011);
            match (a, b) {
                (Some((ta, ka, ma)), Some((tb, kb, mb))) => {
                    assert_eq!(robust::instances_fingerprint(&ta), robust::instances_fingerprint(&tb));
                    assert_eq!(ka.answers, kb.answers);
                    assert_eq!(ma, mb);
                }
                (None, None) => {}
                _ => panic!("perturbation determinism mismatch on {} {}", task.id, fam),
            }
        }
    }
}

#[test]
fn invariant_perturbations_preserve_every_reference_answer_and_the_key() {
    let s = sample();
    for fam in robust::FAMILIES.iter().filter(|f| robust::is_invariant(f)) {
        for (task, key) in s.iter() {
            let (pt, pk, meta) = robust::perturb_task(task, key, fam, 0x5231_3011)
                .unwrap_or_else(|| panic!("{} not perturbable for {}", task.id, fam));
            assert!(!meta.answer_changed);
            assert_eq!(pk.answers, key.answers, "the key is unchanged for {}", fam);
            assert_eq!(pt.stages.len(), task.stages.len());
            for (si, (st, cst)) in pt.stages.iter().zip(task.stages.iter()).enumerate() {
                assert_eq!(st.variants.len(), cst.variants.len());
                for (vi, (inst, cinst)) in st.variants.iter().zip(cst.variants.iter()).enumerate() {
                    let a = ics::reference_answer(inst);
                    let b = ics::reference_answer(cinst);
                    assert_eq!(a, b, "answer preserved: {} stage {} variant {}", task.id, si, vi);
                    assert!(
                        robust::exact_solvable_inst(inst),
                        "the exact reference solves the perturbed variant: {} stage {} variant {}",
                        task.id,
                        si,
                        vi
                    );
                }
            }
        }
    }
}

#[test]
fn semantic_perturbations_change_the_answer_and_are_minimal() {
    let s = sample();
    for (task, key) in s.iter() {
        let (pt, pk, meta) = robust::perturb_task(task, key, "semantic", 0x5231_3011)
            .unwrap_or_else(|| panic!("{} has no semantic partner", task.id));
        assert!(meta.answer_changed);
        let last = task.stages.len() - 1;
        assert_ne!(
            pk.answers[last], key.answers[last],
            "the final answer genuinely changes: {}",
            task.id
        );
        for i in 0..last {
            assert_eq!(pk.answers[i], key.answers[i], "upstream answers unchanged");
        }
        // minimal: exactly one stage variant differs
        let mut diffs = 0usize;
        for (st, cst) in pt.stages.iter().zip(task.stages.iter()) {
            for (a, b) in st.variants.iter().zip(cst.variants.iter()) {
                if !instances_equal(a, b) {
                    diffs += 1;
                }
            }
        }
        assert_eq!(diffs, 1, "the semantic edit is a single stage variant: {}", task.id);
    }
}

fn instances_equal(a: &Inst, b: &Inst) -> bool {
    match (a, b) {
        (Inst::Wm(x), Inst::Wm(y)) => x.events == y.events && x.qpos == y.qpos,
        (Inst::Algebra(x), Inst::Algebra(y)) => x == y,
        (Inst::Proof(x), Inst::Proof(y)) => x == y,
        (Inst::Causal(x), Inst::Causal(y)) => x.scm == y.scm && x.query == y.query,
        (Inst::Algo(x), Inst::Algo(y)) => x == y,
        (Inst::Plan(x), Inst::Plan(y)) => x.state == y.state && x.goal == y.goal,
        (Inst::Repair(x), Inst::Repair(y)) => x.problem == y.problem && x.trace == y.trace,
        _ => false,
    }
}

#[test]
fn exact_reference_solves_perturbed_tasks_and_the_checker_accepts() {
    let s = sample();
    for fam in robust::FAMILIES.iter() {
        for (task, key) in s.iter() {
            let (pt, pk, _) = robust::perturb_task(task, key, fam, 0x5231_3011)
                .unwrap_or_else(|| panic!("{} not perturbable for {}", task.id, fam));
            let (sub, _) = ics_learn::rollout(&pt, ics_learn::exact_policy);
            let v = ics_check::check(&pt, &pk, &sub);
            assert!(
                v.accepted,
                "the exact reference is accepted on {} [{}]: {:?}",
                task.id, fam, v.reason
            );
            assert!(v.answer_ok);
        }
    }
}

#[test]
fn all_five_families_cover_the_whole_test_split() {
    let c = clean();
    for (fam, suite) in perts().iter() {
        let n_ok = suite.iter().filter(|o| o.is_some()).count();
        assert_eq!(
            n_ok,
            c.len(),
            "every clean test task has a {} partner",
            fam
        );
        for (i, o) in suite.iter().enumerate() {
            let (pt, pk, meta) = o.as_ref().expect("present");
            if robust::is_invariant(fam) {
                assert_eq!(pk.answers, c[i].1.answers, "semantics preserved: {}", fam);
                assert!(!meta.answer_changed);
            } else {
                assert_ne!(
                    pk.answers.last(),
                    c[i].1.answers.last(),
                    "semantic answer changed: {}",
                    c[i].0.id
                );
                assert!(meta.answer_changed);
            }
            // the perturbed task differs from the clean task (non-trivial)
            assert_ne!(
                robust::instances_fingerprint(pt),
                robust::instances_fingerprint(&c[i].0),
                "the perturbation is non-trivial: {} {}",
                c[i].0.id,
                fam
            );
        }
    }
}

#[test]
fn rename_is_a_bijection_and_an_involution_on_the_identifier_set() {
    let s = sample();
    for (task, _) in s.iter() {
        let inst = &task.stages[0].variants[0];
        // identifier-preserving kinds: a permutation of the same identifier set
        let same_set = matches!(
            inst,
            Inst::Wm(_) | Inst::Causal(_) | Inst::Algo(_) | Inst::Plan(_) | Inst::Repair(_)
        );
        if !same_set {
            continue;
        }
        let mut rng1 = robust::rng_for(&task.id, "rename", 7);
        let r1 = robust::perturb_inst(inst, "rename", &mut rng1).expect("rename applies");
        // the rename maps the identifier set bijectively: the multiplicity multiset of
        // identifiers is preserved (checked through the kind-specific count below)
        assert!(same_id_multiset(inst, &r1));
        // an involution: applying the same permutation twice is the identity
        let mut rng2 = robust::rng_for(&task.id, "rename", 7);
        let r2 = robust::perturb_inst(&r1, "rename", &mut rng2).expect("rename applies twice");
        assert!(
            instances_equal(&r2, inst),
            "rename is an involution on {}",
            task.id
        );
    }
}

/// Coarse bijection check: the number of distinct identifier values and the count of
/// identifier occurrences are preserved by a renaming.
fn same_id_multiset(a: &Inst, b: &Inst) -> bool {
    match (a, b) {
        (Inst::Wm(x), Inst::Wm(y)) => {
            fn counts(evs: &[ffhq_diffusion_rs::r2::wm::Ev]) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
                use ffhq_diffusion_rs::r2::wm::Ev;
                let mut ent = vec![0usize; 8];
                let mut attr = vec![0usize; 3];
                let mut rel = vec![0usize; 4];
                for e in evs {
                    match e {
                        Ev::SetAttr { ent: a, attr: b, .. } => {
                            ent[*a] += 1;
                            attr[*b] += 1;
                        }
                        Ev::DelAttr { ent: a, attr: b, .. } => {
                            ent[*a] += 1;
                            attr[*b] += 1;
                        }
                        Ev::AddRel { rel: r, a, b, .. } | Ev::DelRel { rel: r, a, b, .. } => {
                            rel[*r] += 1;
                            ent[*a] += 1;
                            ent[*b] += 1;
                        }
                        Ev::Rename { from, to } => {
                            ent[*from] += 1;
                            ent[*to] += 1;
                        }
                        Ev::QueryAttr { ent: a, attr: b } => {
                            ent[*a] += 1;
                            attr[*b] += 1;
                        }
                        Ev::QueryRel { rel: r, a, b } => {
                            rel[*r] += 1;
                            ent[*a] += 1;
                            ent[*b] += 1;
                        }
                        Ev::Distract { ent: a } => ent[*a] += 1,
                    }
                }
                (ent, attr, rel)
            }
            let ca = counts(&x.events);
            let cb = counts(&y.events);
            let mut a1 = ca.0.clone();
            let mut b1 = cb.0.clone();
            a1.sort();
            b1.sort();
            let mut a2 = ca.1.clone();
            let mut b2 = cb.1.clone();
            a2.sort();
            b2.sort();
            let mut a3 = ca.2.clone();
            let mut b3 = cb.2.clone();
            a3.sort();
            b3.sort();
            a1 == b1 && a2 == b2 && a3 == b3
        }
        (Inst::Plan(x), Inst::Plan(y)) => {
            // number of blocks on the table and in the hand is invariant under renaming
            let ta = x.state.on.iter().filter(|&&v| v == -1).count();
            let tb = y.state.on.iter().filter(|&&v| v == -1).count();
            ta == tb && x.state.holding.is_some() == y.state.holding.is_some()
        }
        (Inst::Algo(x), Inst::Algo(y)) => {
            use ffhq_diffusion_rs::r2::alg::Payload;
            match (&x.payload, &y.payload) {
                (Payload::Graph(g1), Payload::Graph(g2)) => {
                    let mut d1: Vec<usize> = g1.adj.iter().map(|r| r.len()).collect();
                    let mut d2: Vec<usize> = g2.adj.iter().map(|r| r.len()).collect();
                    d1.sort();
                    d2.sort();
                    d1 == d2 && g1.waypoints.len() == g2.waypoints.len()
                }
                _ => false,
            }
        }
        (Inst::Causal(x), Inst::Causal(y)) => {
            x.scm.n() == y.scm.n()
                && x.scm.edges() == y.scm.edges()
                && x.query.kind == y.query.kind
                && x.query.evidence.len() == y.query.evidence.len()
                && x.query.do_var.is_some() == y.query.do_var.is_some()
        }
        (Inst::Repair(x), Inst::Repair(y)) => {
            let nz = |c: &ffhq_diffusion_rs::r2::rep::Claim| {
                c.lin().coef.iter().filter(|&&v| v != 0).count()
            };
            x.trace.len() == y.trace.len()
                && x.problem.premises.len() == y.problem.premises.len()
                && x.trace.iter().zip(y.trace.iter()).all(|(a, b)| {
                    nz(&a.claim) == nz(&b.claim) && a.claim.lin().rhs == b.claim.lin().rhs
                })
        }
        _ => false,
    }
}

#[test]
fn perturbed_tasks_carry_no_perturbation_metadata() {
    let s = sample();
    for fam in robust::FAMILIES.iter() {
        for (task, key) in s.iter() {
            let (pt, _, meta) = robust::perturb_task(task, key, fam, 0x5231_3011).expect("perturbed");
            // the perturbed task keeps the clean metadata; only the stage instances differ
            assert_eq!(pt.id, task.id);
            assert_eq!(pt.split, task.split);
            assert_eq!(pt.family, task.family);
            assert_eq!(pt.budget, task.budget);
            assert_eq!(pt.stages.len(), task.stages.len());
            for (a, b) in pt.stages.iter().zip(task.stages.iter()) {
                assert_eq!(a.kind, b.kind);
                assert_eq!(a.deps, b.deps);
            }
            assert_eq!(meta.task_id, task.id);
            // the candidate features do not depend on id / split / family (no metadata
            // channel at inference)
            let w = ics::init(&pt);
            let c1 = ics::candidates(&pt, &w, 0, pt.budget);
            let mut t2 = pt.clone();
            t2.id = "scrambled".to_string();
            t2.split = "scrambled".to_string();
            t2.family = "scrambled".to_string();
            let w2 = ics::init(&t2);
            let c2 = ics::candidates(&t2, &w2, 0, t2.budget);
            assert_eq!(c1.len(), c2.len());
            for (a, b) in c1.iter().zip(c2.iter()) {
                assert_eq!(a.op, b.op);
                assert_eq!(a.feat, b.feat, "features independent of metadata: {}", task.id);
            }
        }
    }
}

#[test]
fn checker_rejects_a_wrong_answer_label_on_a_perturbed_task() {
    // pick a perturbed task whose first stage is an answer-kind stage (Wm / Causal / Repair)
    let c = clean();
    let mut found = false;
    for (i, (task, _key)) in c.iter().enumerate() {
        let (pt, pk, _) = match &perts()[0].1[i] {
            Some(x) => x.clone(),
            None => continue,
        };
        let (sub, _) = ics_learn::rollout(&pt, ics_learn::exact_policy);
        let pos = sub.iter().position(|(_, op)| {
            matches!(op, Op::Wm(_) | Op::Causal(_) | Op::Repair(_))
        });
        let pos = match pos {
            Some(p) => p,
            None => continue,
        };
        let mut wrong = sub.clone();
        let (st, op) = wrong[pos].clone();
        let alt = match &op {
            Op::Wm(a) => Op::Wm((a + 1) % 7),
            Op::Causal(a) => Op::Causal((a + 1) % 17),
            Op::Repair(a) => Op::Repair(a + 1),
            other => other.clone(),
        };
        if alt == op {
            continue;
        }
        wrong[pos] = (st, alt);
        let v = ics_check::check(&pt, &pk, &wrong);
        assert!(!v.accepted, "a wrong answer label is rejected on {}", task.id);
        found = true;
        break;
    }
    assert!(found, "at least one answer-kind perturbed task exists");
}

#[test]
fn invariant_predictions_are_preserved_for_the_exact_system() {
    // The exact reference must map a clean task and every invariant perturbation to the
    // same final answer (a mapped prediction with the identity map).
    let s = sample();
    for (task, key) in s.iter() {
        let clean_out = robust_eval::run_task(task, key, ics_learn::exact_policy);
        assert!(clean_out.accepted);
        for fam in robust::FAMILIES.iter().filter(|f| robust::is_invariant(f)) {
            let (pt, pk, _) = robust::perturb_task(task, key, fam, 0x5231_3011).expect("perturbed");
            let out = robust_eval::run_task(&pt, &pk, ics_learn::exact_policy);
            assert!(out.accepted);
            assert_eq!(
                out.predicted, clean_out.predicted,
                "invariant prediction preserved: {} {}",
                task.id, fam
            );
        }
    }
}
