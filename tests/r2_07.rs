//! R2-07 — focused tests for the causal / counterfactual task.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::cf::{
    canonical_key, consistent_noise, evaluate, Answer, Kind, Node, Query, Scm, N_ANS,
};
use ffhq_diffusion_rs::r2::cf::N_ANS as N_CLASSES;
use ffhq_diffusion_rs::r2::cf_check;
use ffhq_diffusion_rs::r2::cf_gen::{
    generate_manifest, is_monotone, skeleton_is_held_out, Instance, CFG_TRAIN,
};
use ffhq_diffusion_rs::r2::cf_learn::{
    encode, evaluate as score, expected_class, local_heuristic, marginal_baseline, Gnn, D_H, D_IN,
};

fn mk(nodes: Vec<(Vec<usize>, Vec<u8>)>, topo: Vec<usize>) -> Scm {
    let n = nodes.len();
    Scm {
        nodes: nodes
            .into_iter()
            .map(|(p, t)| Node { parents: p, table: t })
            .collect(),
        topo,
        names: (0..n).map(|i| format!("v{}", i)).collect(),
    }
}

fn q(kind: Kind, target: usize) -> Query {
    Query {
        kind,
        target,
        evidence: vec![],
        do_var: None,
    }
}

/// X -> Y, X -> Z, with Y = X AND u_Y and Z = X.
fn confounder() -> Scm {
    mk(
        vec![
            (vec![], vec![0, 1]),
            (vec![0], vec![0, 0, 0, 1]),
            (vec![0], vec![0, 1, 0, 1]),
        ],
        vec![0, 1, 2],
    )
}

// ---------------------------------------------------------------------------------
// semantics
// ---------------------------------------------------------------------------------

#[test]
fn reference_matches_hand_computed_values() {
    let s = confounder();
    // P(Y = 1) = P(X=1) P(u_Y=1) = 1/4
    let a = evaluate(&s, &q(Kind::ObsMarginal, 1)).unwrap();
    assert_eq!((a.numer, a.denom), (2, 8));
    assert_eq!(a.class(), Some(4));
    // P(Y = 1 | Z = 1): Z = X, so X = 1 and Y = u_Y -> 1/2
    let mut qq = q(Kind::ObsConditional, 1);
    qq.evidence = vec![(2, 1)];
    let a = evaluate(&s, &qq).unwrap();
    assert_eq!(a.class(), Some(8));
    // P(Y = 1 | do(Z = 1)) = P(Y = 1) = 1/4: intervening on the effect leaves the cause alone
    let mut qd = q(Kind::Interventional, 1);
    qd.do_var = Some((2, 1));
    let a = evaluate(&s, &qd).unwrap();
    assert_eq!(a.class(), Some(4));
    // P(Y = 1 | do(X = 0)) = 0
    let mut qx = q(Kind::Interventional, 1);
    qx.do_var = Some((0, 0));
    assert_eq!(evaluate(&s, &qx).unwrap().numer, 0);
}

#[test]
fn intervention_cuts_incoming_edges_and_keeps_outgoing_ones() {
    // 0 -> 1 -> 2, 1 = u1, 2 = 1 AND u2 (so do(1 = 0) forces 2 to 0)
    let s = mk(
        vec![
            (vec![], vec![0, 1]),
            (vec![], vec![0, 1]),
            (vec![1], vec![0, 0, 0, 1]),
        ],
        vec![0, 1, 2],
    );
    let mut d = q(Kind::Interventional, 2);
    d.do_var = Some((1, 0));
    assert_eq!(evaluate(&s, &d).unwrap().numer, 0);
    let mut d1 = q(Kind::Interventional, 2);
    d1.do_var = Some((1, 1));
    // 1 fixed to 1, 2 = 1 AND u2 -> half of the 8 noise assignments
    let a = evaluate(&s, &d1).unwrap();
    assert_eq!(a.class(), Some(8));
    // an intervention on a node does not change its parents
    let mut dp = q(Kind::Interventional, 0);
    dp.do_var = Some((1, 1));
    assert_eq!(evaluate(&s, &dp).unwrap().class(), Some(8));
}

#[test]
fn conditioning_differs_from_intervention_on_a_matched_pair() {
    let s = confounder();
    let mut qo = q(Kind::ObsConditional, 1);
    qo.evidence = vec![(0, 1)];
    let mut qi = q(Kind::Interventional, 1);
    qi.do_var = Some((0, 1));
    let a = evaluate(&s, &qo).unwrap();
    let b = evaluate(&s, &qi).unwrap();
    // P(Y|X=1) = 1/2, P(Y|do(X=1)) = 1/2 here (X is a root) -- compare with Z instead
    assert_eq!(a.class(), Some(8));
    assert_eq!(b.class(), Some(8));
    // conditioning on the *effect* differs from intervening on it
    let mut qo = q(Kind::ObsConditional, 1);
    qo.evidence = vec![(2, 1)];
    let mut qi = q(Kind::Interventional, 1);
    qi.do_var = Some((2, 1));
    let a = evaluate(&s, &qo).unwrap();
    let b = evaluate(&s, &qi).unwrap();
    assert_ne!(a.class(), b.class());
}

#[test]
fn counterfactual_abduction_action_prediction() {
    // 0 = u0, 1 = 0 AND u1, 2 = 1 XOR u2
    let s = mk(
        vec![
            (vec![], vec![0, 1]),
            (vec![0], vec![0, 0, 0, 1]),
            (vec![1], vec![0, 1, 1, 0]),
        ],
        vec![0, 1, 2],
    );
    // unit: X=1, Y=1, Z=1 -> u = (1, 1, 0) is the unique consistent noise
    let x = vec![1u8, 1, 1];
    let consistent = consistent_noise(&s, &x);
    assert_eq!(consistent.len(), 1);
    assert_eq!(consistent[0], vec![1u8, 1, 0]);
    // abduction + action do(X = 0) + prediction: Y = 0 AND 1 = 0, Z = 0
    let mut qc = Query {
        kind: Kind::Counterfactual,
        target: 1,
        evidence: vec![(0, 1), (1, 1), (2, 1)],
        do_var: Some((0, 0)),
    };
    let a = evaluate(&s, &qc).unwrap();
    assert_eq!((a.numer, a.denom), (0, 1));
    assert_eq!(a.class(), Some(0));
    // the same unit with do(X = 1) keeps Y = 1
    qc.do_var = Some((0, 1));
    let a = evaluate(&s, &qc).unwrap();
    assert_eq!((a.numer, a.denom), (1, 1));
    // the counterfactual is not the observational conditional
    let mut qo = q(Kind::ObsConditional, 1);
    qo.evidence = vec![(0, 0)];
    assert_eq!(evaluate(&s, &qo).unwrap().class(), Some(0));
}

#[test]
fn counterfactual_requires_abduction() {
    // 0 = u0, 1 = 0 XOR u1.  Observed unit X=0, Y=1 -> u1 = 1.
    // do(X = 1) gives Y = 1 XOR 1 = 0, while P(Y=1 | X=1) = 1/2.
    let s = mk(
        vec![(vec![], vec![0, 1]), (vec![0], vec![0, 1, 1, 0])],
        vec![0, 1],
    );
    let mut qo = q(Kind::ObsConditional, 1);
    qo.evidence = vec![(0, 1)];
    assert_eq!(evaluate(&s, &qo).unwrap().class(), Some(8));
    let qc = Query {
        kind: Kind::Counterfactual,
        target: 1,
        evidence: vec![(0, 0), (1, 1)],
        do_var: Some((0, 1)),
    };
    let a = evaluate(&s, &qc).unwrap();
    assert_eq!((a.numer, a.denom), (0, 1));
    assert_eq!(a.class(), Some(0));
}

// ---------------------------------------------------------------------------------
// the independent checker
// ---------------------------------------------------------------------------------

#[test]
fn independent_checker_agrees_on_every_manifest_instance() {
    let m = manifest();
    let mut n = 0usize;
    for inst in m {
        let c = cf_check::check(&inst.scm.to_text(), &inst.query.to_text())
            .unwrap_or_else(|e| panic!("checker failed: {} on {}", e, inst.fingerprint));
        assert_eq!(
            (c.numer, c.denom),
            (inst.answer.numer, inst.answer.denom),
            "checker disagrees on {}",
            inst.fingerprint
        );
        assert_eq!(c.class(), Some(inst.class));
        n += 1;
    }
    assert!(n > 3000, "expected a manifest of > 3000 instances, got {}", n);
}

#[test]
fn checker_rejects_malformed_text() {
    assert!(cf_check::check("n 2\nnode 0 a parents - table 0\n", "query kind obs_marginal target 0 evidence - do -").is_err());
    assert!(cf_check::parse_query("query kind nope target 0 evidence - do -").is_ok());
    assert!(cf_check::check("n 1\nnode 0 a parents - table 01\n", "query kind nope target 0 evidence - do -").is_err());
}

// ---------------------------------------------------------------------------------
// invariance and leakage
// ---------------------------------------------------------------------------------

fn permute(inst: &Instance, perm: &[usize]) -> (Scm, Query) {
    let n = inst.scm.n();
    let mut nodes = vec![
        Node {
            parents: vec![],
            table: vec![]
        };
        n
    ];
    let mut names = vec![String::new(); n];
    for i in 0..n {
        nodes[perm[i]] = Node {
            parents: inst.scm.nodes[i].parents.iter().map(|p| perm[*p]).collect(),
            table: inst.scm.nodes[i].table.clone(),
        };
        names[perm[i]] = inst.scm.names[i].clone();
    }
    let topo: Vec<usize> = inst.scm.topo.iter().map(|t| perm[*t]).collect();
    let scm = Scm { nodes, topo, names };
    let query = Query {
        kind: inst.query.kind,
        target: perm[inst.query.target],
        evidence: inst.query.evidence.iter().map(|(v, x)| (perm[*v], *x)).collect(),
        do_var: inst.query.do_var.map(|(v, x)| (perm[v], x)),
    };
    (scm, query)
}

#[test]
fn graph_permutation_preserves_the_answer_and_the_key() {
    let m = manifest();
    let mut rng = ffhq_diffusion_rs::data::sampler::SplitMix64::new(0xabcdef);
    for inst in m.iter().filter(|i| i.split == "test").take(60) {
        let n = inst.scm.n();
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        let (scm2, q2) = permute(inst, &perm);
        let a2 = evaluate(&scm2, &q2).expect("permuted query is still well defined");
        assert_eq!(a2.class(), Some(inst.class), "answer changed under relabelling");
        assert_eq!(
            canonical_key(&scm2, &q2),
            canonical_key(&inst.scm, &inst.query),
            "canonical key changed under relabelling"
        );
    }
}

#[test]
fn encoder_is_permutation_invariant() {
    let m = manifest();
    let model = Gnn::init(11);
    let mut rng = ffhq_diffusion_rs::data::sampler::SplitMix64::new(0x1234);
    for inst in m.iter().filter(|i| i.split == "val").take(25) {
        let n = inst.scm.n();
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        let (scm2, q2) = permute(inst, &perm);
        let (p1, _, _) = model.forward(&encode(&inst.scm, &inst.query));
        let (p2, _, _) = model.forward(&encode(&scm2, &q2));
        for k in 0..N_CLASSES {
            assert!((p1[k] - p2[k]).abs() < 1e-9, "class {} differs after relabelling", k);
        }
    }
}

#[test]
fn the_encoding_never_sees_the_answer() {
    let m = manifest();
    for inst in m.iter().filter(|i| i.split == "val").take(50) {
        let e1 = encode(&inst.scm, &inst.query);
        let mut other = inst.clone();
        other.class = (inst.class + 5) % N_ANS;
        other.answer = Answer {
            numer: 7,
            denom: 16,
        };
        other.split = "elsewhere".to_string();
        let e2 = encode(&other.scm, &other.query);
        assert_eq!(e1.x, e2.x);
        assert_eq!(e1.parents, e2.parents);
        assert_eq!(e1.children, e2.children);
        assert_eq!(e1.target, e2.target);
    }
    // the encoder's signature takes only the model and the query: no label can enter
    let e = encode(&confounder(), &q(Kind::ObsMarginal, 1));
    assert_eq!(e.x[0].len(), D_IN);
    assert_eq!(e.n, 3);
}

#[test]
fn splits_are_disjoint_and_hold_out_their_axes() {
    let m = manifest();
    let mut keys: std::collections::HashMap<&str, std::collections::HashSet<&str>> =
        Default::default();
    for inst in m {
        assert!(
            keys.entry(inst.split.as_str()).or_default().insert(inst.key.as_str()),
            "duplicate instance inside split {}",
            inst.split
        );
    }
    let names: Vec<&str> = keys.keys().cloned().collect();
    for i in 0..names.len() {
        for j in (i + 1)..names.len() {
            if let Some(inter) = keys[names[i]].intersection(&keys[names[j]]).next() {
                panic!("split {} and {} share the instance key {}", names[i], names[j], inter);
            }
        }
    }
    // training distribution
    for inst in m.iter().filter(|i| i.split == "train") {
        assert!((3..=4).contains(&inst.n()));
        assert!(inst.depth() <= CFG_TRAIN.max_depth);
        assert!(inst.scm.nodes.iter().all(|nd| nd.parents.len() <= 2));
        assert!(!skeleton_is_held_out(&inst.scm));
        assert!(inst
            .scm
            .nodes
            .iter()
            .all(|nd| !is_monotone(&nd.table)));
        if let Some((d, _)) = inst.query.do_var {
            assert!(inst.scm.children()[d].len() <= 1);
        }
    }
    // graph holdout: held-out skeleton isomorphism classes, never in training
    let gh: Vec<&Instance> = m.iter().filter(|i| i.split == "graph_holdout").collect();
    assert!(!gh.is_empty());
    assert!(gh.iter().all(|i| skeleton_is_held_out(&i.scm)));
    assert!(m
        .iter()
        .filter(|i| i.split == "train")
        .all(|i| !skeleton_is_held_out(&i.scm)));
    // equation holdout: every equation is monotone
    let eh: Vec<&Instance> = m.iter().filter(|i| i.split == "eqn_holdout").collect();
    assert!(!eh.is_empty());
    assert!(eh
        .iter()
        .all(|i| i.scm.nodes.iter().all(|nd| is_monotone(&nd.table))));
    assert!(m
        .iter()
        .filter(|i| i.split == "train")
        .all(|i| i.scm.nodes.iter().all(|nd| !is_monotone(&nd.table))));
    // size holdout: n = 5
    let sh: Vec<&Instance> = m.iter().filter(|i| i.split == "size_holdout").collect();
    assert!(sh.iter().all(|i| i.n() == 5));
    assert!(m.iter().filter(|i| i.split == "train").all(|i| i.n() != 5));
    // intervention holdout: the intervened variable is a common cause
    let ih: Vec<&Instance> = m.iter().filter(|i| i.split == "interv_holdout").collect();
    assert!(!ih.is_empty());
    for inst in &ih {
        let (d, _) = inst.query.do_var.expect("interv_holdout has an intervention");
        assert!(inst.scm.children()[d].len() >= 2);
    }
    for inst in m.iter().filter(|i| i.split == "train") {
        if let Some((d, _)) = inst.query.do_var {
            assert!(inst.scm.children()[d].len() <= 1);
        }
    }
}

#[test]
fn matched_pairs_really_differ() {
    let m = manifest();
    let mut by_pair: std::collections::HashMap<usize, Vec<&Instance>> = Default::default();
    for inst in m.iter().filter(|i| i.split == "matched_confounding") {
        by_pair.entry(inst.pair.unwrap()).or_default().push(inst);
    }
    assert!(by_pair.len() >= 150);
    for (id, pair) in &by_pair {
        assert_eq!(pair.len(), 2, "pair {} is not a pair", id);
        let kinds: Vec<Kind> = pair.iter().map(|i| i.query.kind).collect();
        assert!(kinds.contains(&Kind::ObsConditional));
        assert!(kinds.contains(&Kind::Interventional));
        assert_ne!(
            pair[0].class, pair[1].class,
            "matched pair {} has equal answers",
            id
        );
        assert_eq!(pair[0].scm.to_text(), pair[1].scm.to_text());
        assert_eq!(pair[0].query.target, pair[1].query.target);
    }
}

#[test]
fn generator_invariants() {
    let m = manifest();
    for inst in m {
        assert_eq!(inst.answer.class(), Some(inst.class));
        assert!(inst.class < N_ANS);
        assert!(inst.scm.topo_valid());
        let mut names = inst.scm.names.clone();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), inst.n(), "duplicate variable names");
        for v in 0..inst.n() {
            let (c, d) = inst.scm.marginal(v);
            assert!(c > 0 && c < d, "degenerate variable in {}", inst.split);
        }
        assert!(inst.scm.edges() >= 1);
        // the recorded answer is the reference answer
        let a = evaluate(&inst.scm, &inst.query).unwrap();
        assert_eq!(a.class(), Some(inst.class));
    }
}

// ---------------------------------------------------------------------------------
// the model and the baselines
// ---------------------------------------------------------------------------------

#[test]
fn gradient_check_of_the_message_passing_network() {
    let inst = manifest()
        .into_iter()
        .find(|i| i.split == "val")
        .expect("val instance");
    let e = encode(&inst.scm, &inst.query);
    let base = Gnn::init(3);
    let lr = 1e-4;
    // analytic step: one update with a small learning rate
    let mut a = base.clone();
    let loss0 = a.update(&e, inst.class, 0.0);
    a.update(&e, inst.class, lr);
    // numeric gradient of every parameter, checked on a random subset
    let mut rng = ffhq_diffusion_rs::data::sampler::SplitMix64::new(99);
    let h = 1e-6;
    let mut checked = 0usize;
    let mut max_err = 0.0f64;
    let mut probe = |get: &dyn Fn(&Gnn) -> f64, set: &dyn Fn(&mut Gnn, f64), analytic: f64| {
        let mut m1 = base.clone();
        set(&mut m1, get(&base) + h);
        let mut m2 = base.clone();
        set(&mut m2, get(&base) - h);
        let l1 = m1.update(&e, inst.class, 0.0);
        let l2 = m2.update(&e, inst.class, 0.0);
        let num = (l1 - l2) / (2.0 * h);
        let err = (num - analytic).abs();
        (num, err)
    };
    // check the read-out bias and a sample of the first-layer weights
    for k in 0..N_CLASSES {
        let get = move |m: &Gnn| m.br[k];
        let set = move |m: &mut Gnn, v: f64| m.br[k] = v;
        let analytic = (a.br[k] - base.br[k]) / (-lr);
        let (_, err) = probe(&get, &set, analytic);
        max_err = max_err.max(err);
        checked += 1;
    }
    for _ in 0..40 {
        let idx = rng.below(D_H * D_IN);
        let get = move |m: &Gnn| m.ws1[idx];
        let set = move |m: &mut Gnn, v: f64| m.ws1[idx] = v;
        let analytic = (a.ws1[idx] - base.ws1[idx]) / (-lr);
        let (_, err) = probe(&get, &set, analytic);
        max_err = max_err.max(err);
        checked += 1;
    }
    for _ in 0..40 {
        let idx = rng.below(N_CLASSES * 2 * D_H);
        let get = move |m: &Gnn| m.wr[idx];
        let set = move |m: &mut Gnn, v: f64| m.wr[idx] = v;
        let analytic = (a.wr[idx] - base.wr[idx]) / (-lr);
        let (_, err) = probe(&get, &set, analytic);
        max_err = max_err.max(err);
        checked += 1;
    }
    assert!(checked > 80);
    assert!(max_err < 1e-4, "gradient check failed: max error {}", max_err);
    assert!(loss0 > 0.0);
}

#[test]
fn baselines_and_oracle_on_the_manifest() {
    let m = manifest();
    let val: Vec<Instance> = m.iter().filter(|i| i.split == "val").cloned().collect();
    let s_oracle = score(&val, |i| (i.class, i.answer.p()));
    assert_eq!(s_oracle.exact_rate(), 1.0);
    let s_marg = score(&val, |i| marginal_baseline(&i.scm, &i.query));
    let s_loc = score(&val, |i| local_heuristic(&i.scm, &i.query));
    assert!(s_marg.exact_rate() < 1.0);
    assert!(s_loc.exact_rate() < 1.0);
    // the local heuristic is exact on observational marginals of trees but wrong on the
    // matched confounding split: conditioning is not intervention
    let matched: Vec<Instance> = m
        .iter()
        .filter(|i| i.split == "matched_confounding")
        .cloned()
        .collect();
    let s_loc_m = score(&matched, |i| local_heuristic(&i.scm, &i.query));
    assert!(s_loc_m.exact_rate() < 0.75);
    // every predictor emits a probability in [0, 1] and a class in 0..16
    for i in &val {
        let (c, p) = local_heuristic(&i.scm, &i.query);
        assert!(c < N_ANS);
        assert!((0.0..=1.0).contains(&p));
    }
}

#[test]
fn expected_class_is_the_probability() {
    let inst = manifest()
        .into_iter()
        .find(|i| i.split == "test")
        .expect("test instance");
    let e = encode(&inst.scm, &inst.query);
    let (c, p) = Gnn::init(5).predict(&e);
    assert!(c < N_CLASSES);
    let s: f64 = p.iter().sum();
    assert!((s - 1.0).abs() < 1e-9);
    let ep = expected_class(&p);
    assert!((0.0..=1.0).contains(&ep));
    assert_eq!(p.len(), N_CLASSES);
}

fn manifest() -> &'static Vec<Instance> {
    static M: OnceLock<Vec<Instance>> = OnceLock::new();
    M.get_or_init(generate_manifest)
}
