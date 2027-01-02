//! R2-09 — focused tests for the cross-domain transfer interface and models.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::alg;
use ffhq_diffusion_rs::r2::alg::Instance as AlgInstance;
use ffhq_diffusion_rs::r2::alg_gen;
use ffhq_diffusion_rs::r2::expr_d;
use ffhq_diffusion_rs::r2::expr_d_gen::InstanceD;
use ffhq_diffusion_rs::r2::proof;
use ffhq_diffusion_rs::r2::proof_gen;
use ffhq_diffusion_rs::r2::transfer::{
    acceptable, encode, encode_algebra, eval_algebra, eval_algo,
    eval_proof, is_legal, step, train, Domain, Net, Op, Task, World, D_BLOCK, D_COMMON, D_H,
    D_IN, NDOM,
};
use ffhq_diffusion_rs::r2::transfer_gen::{
    algebra_digest, algebra_keys, algebra_manifest, algo_split, proof_split,
};

fn algo() -> &'static Vec<AlgInstance> {
    static M: OnceLock<Vec<AlgInstance>> = OnceLock::new();
    M.get_or_init(alg_gen::generate_manifest)
}

fn proofm() -> &'static Vec<proof_gen::InstanceP> {
    static M: OnceLock<Vec<proof_gen::InstanceP>> = OnceLock::new();
    M.get_or_init(proof_gen::generate_manifest)
}

fn algem() -> &'static ffhq_diffusion_rs::r2::transfer_gen::AlgebraManifest {
    static M: OnceLock<ffhq_diffusion_rs::r2::transfer_gen::AlgebraManifest> = OnceLock::new();
    M.get_or_init(algebra_manifest)
}

// ---------------------------------------------------------------------------
// 1. the common typed interface
// ---------------------------------------------------------------------------

#[test]
fn encoder_is_common_and_typed() {
    assert_eq!(D_IN, NDOM + D_COMMON + D_BLOCK);
    // one instance of every domain, in the first available split
    let a = &algo()[0];
    let p = &proofm()[0];
    let g = &algem().train[0];

    let cases: Vec<(Task, World)> = vec![
        (Task::Algo(a.clone()), Task::Algo(a.clone()).start()),
        (Task::Proof(p.clone()), Task::Proof(p.clone()).start()),
        (Task::Algebra(g.clone()), Task::Algebra(g.clone()).start()),
    ];
    for (t, w) in cases.iter() {
        let dom = t.domain();
        let (ops, rows) = encode(t, w, 0);
        assert!(!ops.is_empty(), "{} has no candidate", dom.name());
        assert_eq!(ops.len(), rows.len());
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), D_IN);
            // exactly the domain one-hot, nothing else
            for d in 0..NDOM {
                assert_eq!(r[d], if d == dom.id() { 1.0 } else { 0.0 });
            }
            // the legality slot is the measured legality of the operation
            let legal = is_legal(t, w, &ops[i]);
            assert_eq!(r[NDOM], if legal { 1.0 } else { 0.0 });
            // a candidate is always of its own domain
            assert_eq!(ops[i].domain(), dom);
        }
        assert!(t.budget() > 0);
    }
}

#[test]
fn typed_operations_do_not_cross_domains() {
    let a = &algo()[0];
    let p = &proofm()[0];
    let g = &algem().train[0];
    let ta = Task::Algo(a.clone());
    let wa = ta.start();
    let tp = Task::Proof(p.clone());
    let wp = tp.start();
    let tg = Task::Algebra(g.clone());
    let wg = tg.start();

    let (ops_a, _) = encode(&ta, &wa, 0);
    let (ops_p, _) = encode(&tp, &wp, 0);
    let (ops_g, _) = encode(&tg, &wg, 0);

    // a proof rule is not an algorithmic operation and vice versa
    assert!(!is_legal(&ta, &wa, &ops_p[0]));
    assert!(step(&ta, &wa, &ops_p[0]).is_err());
    assert!(!is_legal(&tp, &wp, &ops_a[0]));
    assert!(step(&tp, &wp, &ops_a[0]).is_err());
    assert!(!is_legal(&tg, &wg, &ops_a[0]));
    assert!(step(&tg, &wg, &ops_a[0]).is_err());
    assert!(!is_legal(&ta, &wa, &ops_g[0]));
    assert!(step(&ta, &wa, &ops_g[0]).is_err());
    // the owning domain accepts its own operation type
    assert!(step(&tp, &wp, &ops_p[0]).is_ok());
    assert!(step(&tg, &wg, &ops_g[0]).is_ok());
}

#[test]
fn step_matches_the_domain_transition() {
    // the common interface's `step` reproduces the domain transition exactly
    let a = &algo()[0];
    let ta = Task::Algo(a.clone());
    let wa = ta.start();
    let (ops, _) = encode(&ta, &wa, 0);
    for op in ops.iter() {
        if let (Op::Algo(act), World::Algo(st)) = (op, &wa) {
            if alg::is_legal(a, st, *act) {
                match step(&ta, &wa, op) {
                    Ok(w) => match w {
                        World::Algo(ns) => assert_eq!(ns, alg::apply(a, st, *act).unwrap()),
                        other => panic!("unexpected world {other:?}"),
                    },
                    Err(e) => panic!("{e}"),
                }
            }
        }
    }
    let g = &algem().train[0];
    let tg = Task::Algebra(g.clone());
    let wg = tg.start();
    let (opsg, _) = encode(&tg, &wg, 0);
    for op in opsg.iter() {
        if let (Op::Algebra(act), World::Algebra(st)) = (op, &wg) {
            match step(&tg, &wg, op) {
                Ok(w) => match w {
                    World::Algebra(ns) => {
                        assert_eq!(ns.to_text(), expr_d::apply(st, act).unwrap().to_text())
                    }
                    other => panic!("unexpected world {other:?}"),
                },
                Err(e) => panic!("{e}"),
            }
        }
    }
    // a proof rule applied to the root sequent
    let p = &proofm()[0];
    let tp = Task::Proof(p.clone());
    let wp = tp.start();
    let (opsp, _) = encode(&tp, &wp, 0);
    if let (Op::Proof(r), World::Proof(f)) = (&opsp[0], &wp) {
        let subs = proof::apply_rule(&f[0], r).unwrap();
        match step(&tp, &wp, &opsp[0]) {
            Ok(w) => match w {
                World::Proof(nf) => assert_eq!(nf.len(), subs.len()),
                other => panic!("unexpected world {other:?}"),
            },
            Err(e) => panic!("{e}"),
        }
    }
}

#[test]
fn encoder_does_not_depend_on_the_split_label() {
    // the encoding is a function of the instance, the state and the operation only
    let a = &algo()[0];
    let mut b = a.clone();
    b.split = "some_other_split".to_string();
    b.key = "other".to_string();
    let ta = Task::Algo(a.clone());
    let tb = Task::Algo(b);
    let (_, ra) = encode(&ta, &ta.start(), 0);
    let (_, rb) = encode(&tb, &tb.start(), 0);
    assert_eq!(ra, rb);

    let g = &algem().train[0];
    let mut h: InstanceD = g.clone();
    h.split = "other".to_string();
    h.id = "other".to_string();
    let (_, rg) = encode_algebra(&g.state, 0);
    let (_, rh) = encode_algebra(&h.state, 0);
    assert_eq!(rg, rh);
}

#[test]
fn the_oracle_set_is_inside_the_candidate_list() {
    // training targets are always candidates the policy can actually score
    let a = &algo()[0];
    let ta = Task::Algo(a.clone());
    let wa = ta.start();
    let (ops, _) = encode(&ta, &wa, 0);
    let acc = acceptable(&ta, &wa);
    assert!(!acc.is_empty());
    for x in acc.iter() {
        assert!(ops.iter().any(|o| std::mem::discriminant(o) == std::mem::discriminant(x)));
    }

    let g = &algem().train[0];
    let tg = Task::Algebra(g.clone());
    let wg = tg.start();
    let (opsg, _) = encode(&tg, &wg, 0);
    let accg = acceptable(&tg, &wg);
    assert!(!accg.is_empty());
    let texts: Vec<String> = opsg.iter().map(|o| o.text()).collect();
    for x in accg.iter() {
        assert!(texts.contains(&x.text()));
    }
}

// ---------------------------------------------------------------------------
// 2. the model and the parameter accounting
// ---------------------------------------------------------------------------

#[test]
fn equal_budget_accounting() {
    let tied = Net::init(1, true);
    let heads = Net::init(1, false);
    assert_eq!(tied.parameters(), D_H * D_IN + D_H + D_H + 1);
    assert_eq!(heads.parameters(), tied.parameters() + (NDOM - 1) * (D_H + 1));
    // the specialist and the shared model have exactly the same architecture
    let specialist = Net::init(7, true);
    assert_eq!(specialist.parameters(), tied.parameters());
}

#[test]
fn scores_are_a_function_of_the_domain_and_the_features() {
    let net = Net::init(3, false);
    let f = vec![0.1; D_IN];
    let a = net.scores(Domain::Algo, &[f.clone()]);
    let b = net.scores(Domain::Algo, &[f.clone()]);
    assert_eq!(a, b);
    assert_eq!(a.len(), 1);
    // with untied heads the three domains have different read-outs
    let sa = net.scores(Domain::Algo, &[f.clone()])[0];
    let sp = net.scores(Domain::Proof, &[f.clone()])[0];
    assert_ne!(sa, sp);
    // with a tied read-out the score depends on the features only
    let tied = Net::init(3, true);
    assert_eq!(
        tied.scores(Domain::Algo, &[f.clone()])[0],
        tied.scores(Domain::Proof, &[f])[0]
    );
}

// ---------------------------------------------------------------------------
// 3. split hygiene
// ---------------------------------------------------------------------------

#[test]
fn splits_do_not_leak() {
    // algo: the train and test keys are disjoint
    let m = algo();
    let train: std::collections::BTreeSet<String> = algo_split(m, "train")
        .iter()
        .map(|i| i.key.clone())
        .collect();
    let test: std::collections::BTreeSet<String> = algo_split(m, "test")
        .iter()
        .map(|i| i.key.clone())
        .collect();
    assert!(train.is_disjoint(&test));
    assert!(!train.is_empty() && !test.is_empty());

    // proof: the train and val fingerprints are disjoint
    let p = proofm();
    let ptr: std::collections::BTreeSet<String> = proof_split(p, "train")
        .iter()
        .map(|i| i.fp.clone())
        .collect();
    let pva: std::collections::BTreeSet<String> = proof_split(p, "val")
        .iter()
        .map(|i| i.fp.clone())
        .collect();
    assert!(ptr.is_disjoint(&pva));
    assert!(!ptr.is_empty() && !pva.is_empty());

    // algebra: the R2-09 train and test fingerprints are disjoint
    let g = algem();
    let ktr = algebra_keys(&g.train);
    let kte = algebra_keys(&g.test);
    assert!(ktr.is_disjoint(&kte));
    assert!(!ktr.is_empty() && !kte.is_empty());
    assert_ne!(algebra_digest(&g.train), algebra_digest(&g.test));
    // the harder algebra subset is a subset of the test split
    let hard = ffhq_diffusion_rs::r2::transfer_gen::algebra_hard_subset(&g.test);
    assert!(!hard.is_empty() && hard.len() <= g.test.len());
    assert!(hard.iter().all(|i| i.optimal_len >= 4));
    let kt: std::collections::BTreeSet<String> = g.test.iter().map(|i| i.fp.clone()).collect();
    assert!(hard.iter().all(|i| kt.contains(&i.fp)));
}

// ---------------------------------------------------------------------------
// 4. the checkers accept the reference traces
// ---------------------------------------------------------------------------

#[test]
fn reference_traces_are_accepted_by_the_domain_checkers() {
    // algo: the oracle trace of the first instances
    let mut n_ok = 0usize;
    for inst in algo_split(algo(), "test").iter().take(20) {
        let orc = ffhq_diffusion_rs::r2::alg::Oracle::build(inst);
        if let Some(tr) = orc.trace() {
            let rep = ffhq_diffusion_rs::r2::alg_check::check(
                &ffhq_diffusion_rs::r2::alg::serialise_instance(inst),
                &ffhq_diffusion_rs::r2::alg::trace_text(&tr),
            )
            .expect("checker parses");
            assert!(rep.accepted());
            n_ok += 1;
        }
    }
    assert!(n_ok > 0);

    // algebra: the oracle's optimal derivation
    let mut n_ok = 0usize;
    for inst in algem().test.iter().take(10) {
        let o = expr_d::oracle(&inst.state).expect("oracle");
        if let Some(plan) = expr_d::oracle_plan(&o, &inst.state) {
            let mut cur = inst.state.clone();
            let mut steps = Vec::new();
            for a in plan.iter() {
                cur = expr_d::apply(&cur, a).expect("apply");
                steps.push(cur.clone());
            }
            expr_d::check_d::check_derivation(&inst.state, &steps).expect("checker accepts");
            n_ok += 1;
        }
    }
    assert!(n_ok > 0);
}

#[test]
fn evaluation_uses_the_independent_checker() {
    let net = Net::init(11, true);
    let a: Vec<&AlgInstance> = algo_split(algo(), "test").into_iter().take(15).collect();
    let ma = eval_algo(&net, &a);
    assert_eq!(ma.n, a.len());
    assert!(ma.checker_ok <= ma.success);
    assert!(ma.valid_ops <= ma.steps);

    let p: Vec<&proof_gen::InstanceP> = proof_split(proofm(), "val").into_iter().take(10).collect();
    let mp = eval_proof(&net, &p);
    assert_eq!(mp.n, p.len());
    assert!(mp.checker_ok <= mp.success);

    let g: Vec<&InstanceD> = algem().test.iter().take(10).collect();
    let mg = eval_algebra(&net, &g);
    assert_eq!(mg.n, g.len());
    assert!(mg.checker_ok <= mg.success);
}

// ---------------------------------------------------------------------------
// 5. training
// ---------------------------------------------------------------------------

#[test]
fn a_shared_model_learns_its_targets() {
    // a small joint training run: the loss must fall on all three domains
    use ffhq_diffusion_rs::r2::transfer::{algebra_samples, algo_samples, proof_samples};
    let a: Vec<AlgInstance> = algo_split(algo(), "train")
        .into_iter()
        .take(8)
        .cloned()
        .collect();
    let mut samples = algo_samples(&a, 0, 5);
    samples.truncate(40);
    let p: Vec<proof_gen::InstanceP> = proof_split(proofm(), "train")
        .into_iter()
        .take(4)
        .cloned()
        .collect();
    let ps = proof_samples(&p, 40);
    let gs = algebra_samples(&algem().train[..4.min(algem().train.len())].to_vec(), 40);
    assert!(!ps.is_empty() && !gs.is_empty());
    samples.extend(ps);
    samples.extend(gs);
    let (net, hist) = train(&samples, 12, 0.05, 1, true);
    assert_eq!(net.parameters(), D_H * D_IN + D_H + D_H + 1);
    assert!(hist.len() == 12);
    assert!(
        hist.last().unwrap() < hist.first().unwrap(),
        "loss did not fall: {:?}",
        hist
    );
}
