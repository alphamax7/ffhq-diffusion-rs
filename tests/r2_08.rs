//! R2-08 — focused tests for the algorithmic-reasoning tasks.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::alg::{
    apply, initial_state, is_goal, is_legal, serialise_instance, size_of, trace_text, vocabulary,
    Action, CspInst, CspState, GraphInst, GraphState, Instance, Oracle, Payload, SeqInst,
    SeqState, State, Task, INF,
};
use ffhq_diffusion_rs::r2::alg_check;
use ffhq_diffusion_rs::r2::alg_gen::{
    generate_manifest, split_counts, split_digest, SPLITS, HELD_OUT_BIGRAM,
};
use ffhq_diffusion_rs::r2::alg_learn::{
    collect_samples, encode_state, features, greedy_action, learned_action, random_legal_action,
    rollout, train, Mlp, Score, D_IN,
};
use ffhq_diffusion_rs::data::sampler::SplitMix64;

fn manifest() -> &'static Vec<Instance> {
    static M: OnceLock<Vec<Instance>> = OnceLock::new();
    M.get_or_init(generate_manifest)
}

fn graph_inst(task: Task, n: usize, edges: &[(usize, usize)], s: usize, t: usize, wp: &[usize]) -> Instance {
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        adj[u].push(v);
    }
    for r in adj.iter_mut() {
        r.sort_unstable();
    }
    Instance {
        task,
        split: "unit".to_string(),
        key: "unit".to_string(),
        payload: Payload::Graph(GraphInst {
            n,
            adj,
            start: s,
            target: t,
            waypoints: wp.to_vec(),
        }),
        budget: 4 * n + 8,
    }
}

fn seq_inst(rules: &[(&str, &str)], start: &str, target: &str, via: Option<&str>) -> Instance {
    let cv = |x: &str| -> Vec<u8> { x.bytes().map(|b| b - b'a').collect() };
    Instance {
        task: Task::Seq,
        split: "unit".to_string(),
        key: "unit".to_string(),
        payload: Payload::Seq(SeqInst {
            rules: rules.iter().map(|(l, r)| (cv(l), cv(r))).collect(),
            start: cv(start),
            target: cv(target),
            via: via.map(cv),
        }),
        budget: 60,
    }
}

fn csp_inst(n: usize, k: usize, edges: &[(usize, usize)]) -> Instance {
    Instance {
        task: Task::Csp,
        split: "unit".to_string(),
        key: "unit".to_string(),
        payload: Payload::Csp(CspInst {
            n,
            k,
            edges: edges.to_vec(),
        }),
        budget: n + 1,
    }
}

// ---------------------------------------------------------------------------------
// the reference on hand-computed instances
// ---------------------------------------------------------------------------------

#[test]
fn reach_accepts_any_walk_shortest_accepts_only_the_minimum() {
    // 0 -> 1 -> 2 and 0 -> 2
    let e = [(0, 1), (1, 2), (0, 2)];
    let reach = graph_inst(Task::Reach, 3, &e, 0, 2, &[]);
    let short = graph_inst(Task::Shortest, 3, &e, 0, 2, &[]);
    let or = Oracle::build(&reach);
    let os = Oracle::build(&short);
    let st = initial_state(&reach);
    assert_eq!(or.dist(&st), 1);
    assert_eq!(os.dist(&st), 1);
    let a = or.acceptable(&st);
    assert!(a.contains(&Action::Goto(1)) && a.contains(&Action::Goto(2)));
    let b = os.acceptable(&st);
    assert_eq!(b, vec![Action::Goto(2)]);
    // the longer walk still reaches the goal for `reach`
    let after1 = apply(&reach, &st, Action::Goto(1)).unwrap();
    assert!(!is_goal(&reach, &after1));
    let after2 = apply(&reach, &after1, Action::Goto(2)).unwrap();
    assert!(is_goal(&reach, &after2));
    assert!(or.acceptable(&after1).contains(&Action::Goto(2)));
}

#[test]
fn waypoints_must_be_visited_in_order() {
    // 0 -> 1 -> 2 -> 3, waypoint 1
    let e = [(0, 1), (1, 2), (2, 3)];
    let inst = graph_inst(Task::Reach, 4, &e, 0, 3, &[1]);
    let orc = Oracle::build(&inst);
    let st = initial_state(&inst);
    assert_eq!(orc.dist(&st), 3);
    let s1 = apply(&inst, &st, Action::Goto(1)).unwrap();
    match &s1 {
        State::Graph(g) => assert_eq!(g.phase, 1),
        _ => panic!(),
    }
    // a waypoint that is the start is satisfied immediately
    let inst2 = graph_inst(Task::Reach, 4, &e, 0, 3, &[0]);
    match initial_state(&inst2) {
        State::Graph(g) => assert_eq!(g.phase, 1),
        _ => panic!(),
    }
    // a waypoint off the only path makes the instance unsolvable
    let e2 = [(0, 2), (2, 3)];
    let inst3 = graph_inst(Task::Reach, 4, &e2, 0, 3, &[1]);
    let o3 = Oracle::build(&inst3);
    assert_eq!(o3.dist(&initial_state(&inst3)), INF);
}

#[test]
fn sequence_transitions_and_goal() {
    let inst = seq_inst(&[("ab", "c"), ("c", "aa")], "ab", "aa", None);
    let st = initial_state(&inst);
    assert!(!is_goal(&inst, &st));
    assert!(is_legal(&inst, &st, Action::Rewrite(0, 0)));
    assert!(!is_legal(&inst, &st, Action::Rewrite(0, 1)));
    assert!(!is_legal(&inst, &st, Action::Rewrite(1, 0)));
    let s1 = apply(&inst, &st, Action::Rewrite(0, 0)).unwrap();
    assert_eq!(
        s1,
        State::Seq(SeqState {
            s: vec![2],
            phase: 0
        })
    );
    let s2 = apply(&inst, &s1, Action::Rewrite(1, 0)).unwrap();
    assert!(is_goal(&inst, &s2));
    let orc = Oracle::build(&inst);
    assert_eq!(orc.dist(&initial_state(&inst)), 2);
    assert_eq!(orc.acceptable(&s2), vec![Action::Stop]);
}

#[test]
fn sequence_via_requires_the_intermediate_string() {
    // a -> bc, and the target can be reached directly or through `via`
    let inst = seq_inst(&[("a", "bc"), ("bc", "d")], "a", "d", Some("bc"));
    let orc = Oracle::build(&inst);
    let st = initial_state(&inst);
    let s1 = apply(&inst, &st, Action::Rewrite(0, 0)).unwrap();
    assert!(is_goal(&inst, &s1) == false);
    let s2 = apply(&inst, &s1, Action::Rewrite(1, 0)).unwrap();
    assert!(is_goal(&inst, &s2));
    assert_eq!(orc.dist(&st), 2);
    // without `via` the same string is reached in the same two steps
    let inst2 = seq_inst(&[("a", "bc"), ("bc", "d")], "a", "d", None);
    assert!(is_goal(&inst2, &apply(&inst2, &initial_state(&inst2), Action::Rewrite(0, 0)).unwrap()) == false);
}

#[test]
fn colouring_propagation_removes_the_colour_from_neighbours() {
    // path 0 - 1 - 2, three colours
    let inst = csp_inst(3, 3, &[(0, 1), (1, 2)]);
    let st = initial_state(&inst);
    let a = Action::Assign(0, 1);
    assert!(is_legal(&inst, &st, a));
    let s1 = apply(&inst, &st, a).unwrap();
    match &s1 {
        State::Csp(c) => {
            assert_eq!(c.assign[0], 1);
            assert_eq!(c.domains[1], 0b101);
            assert_eq!(c.domains[2], 0b111);
        }
        _ => panic!(),
    }
    // 0 and 1 cannot both be colour 1
    assert!(!is_legal(&inst, &s1, Action::Assign(1, 1)));
    // a 2-colouring of a triangle is impossible, a 3-colouring is not
    let tri = csp_inst(3, 2, &[(0, 1), (1, 2), (0, 2)]);
    assert!(!Oracle::build(&tri).solvable(&initial_state(&tri)));
    let tri3 = csp_inst(3, 3, &[(0, 1), (1, 2), (0, 2)]);
    assert!(Oracle::build(&tri3).solvable(&initial_state(&tri3)));
}

#[test]
fn boundary_cases() {
    // a graph instance already at its goal
    let inst = graph_inst(Task::Reach, 2, &[(0, 1)], 0, 0, &[]);
    let orc = Oracle::build(&inst);
    let st = initial_state(&inst);
    assert!(is_goal(&inst, &st));
    assert_eq!(orc.acceptable(&st), vec![Action::Stop]);
    assert_eq!(orc.dist(&st), 0);
    // a sequence instance already at its goal
    let q = seq_inst(&[("ab", "c")], "ab", "ab", None);
    assert!(is_goal(&q, &initial_state(&q)));
    // a one-variable colouring instance
    let c = csp_inst(1, 3, &[]);
    let orc = Oracle::build(&c);
    assert_eq!(orc.dist(&initial_state(&c)), 1);
    // `stop` is legal everywhere and is not a goal outside a goal state
    let st = initial_state(&inst);
    assert!(is_legal(&inst, &st, Action::Stop));
    // the vocabulary of a graph state always contains `stop` last
    let v = vocabulary(&inst, &st);
    assert_eq!(*v.last().unwrap(), Action::Stop);
    // an illegal operation is refused
    assert!(apply(&inst, &st, Action::Goto(0)).is_err());
}

// ---------------------------------------------------------------------------------
// the independent checker
// ---------------------------------------------------------------------------------

#[test]
fn the_independent_checker_accepts_every_reference_trace() {
    let m = manifest();
    let mut n = 0usize;
    for inst in m {
        let orc = Oracle::build(inst);
        let trace = orc.trace().expect("reference trace");
        let rep = alg_check::check(&serialise_instance(inst), &trace_text(&trace)).unwrap();
        assert!(rep.accepted(), "checker rejected {} {}", inst.split, inst.key);
        assert_eq!(rep.task, inst.task.name());
        assert_eq!(rep.steps, trace.len());
        n += 1;
    }
    assert_eq!(n, m.len());
    assert!(n > 1000, "the manifest is too small: {}", n);
}

#[test]
fn checker_rejects_bad_traces() {
    let inst = graph_inst(Task::Reach, 3, &[(0, 1), (1, 2)], 0, 2, &[]);
    let text = serialise_instance(&inst);
    // a legal trace is accepted
    assert!(alg_check::check(&text, "goto 1\ngoto 2\nstop\n").unwrap().accepted());
    // a missing stop
    assert!(!alg_check::check(&text, "goto 1\ngoto 2\n").unwrap().accepted());
    // stopping before the goal
    assert!(!alg_check::check(&text, "goto 1\nstop\n").unwrap().accepted());
    // an edge that does not exist
    assert!(alg_check::check(&text, "goto 2\ngoto 1\nstop\n").is_err());
    // an operation of the wrong task
    assert!(alg_check::check(&text, "assign 0 1\nstop\n").is_err());
    // exceeding the budget
    let long = "goto 1\ngoto 2\nstop\n".repeat(1);
    assert!(alg_check::check(&text, &long).is_ok());
    let huge: String = "goto 1\ngoto 2\n".repeat(100);
    assert!(alg_check::check(&text, &huge).is_err());

    // sequence: a rewrite that does not match
    let q = seq_inst(&[("ab", "c")], "ab", "c", None);
    let qt = serialise_instance(&q);
    assert!(alg_check::check(&qt, "rewrite 0 0\nstop\n").unwrap().accepted());
    assert!(alg_check::check(&qt, "rewrite 0 1\nstop\n").is_err());

    // colouring: an illegal colour
    let c = csp_inst(3, 3, &[(0, 1), (1, 2)]);
    let ct = serialise_instance(&c);
    assert!(alg_check::check(&ct, "assign 0 0\nassign 1 1\nassign 2 0\nstop\n")
        .unwrap()
        .accepted());
    assert!(alg_check::check(&ct, "assign 0 0\nassign 1 0\nassign 2 0\nstop\n").is_err());
}

// ---------------------------------------------------------------------------------
// splits
// ---------------------------------------------------------------------------------

#[test]
fn splits_are_disjoint_and_hold_out_their_axes() {
    let m = manifest();
    let counts = split_counts(m);
    for (name, n) in &counts {
        assert!(*n > 0, "empty split {}", name);
        println!("{}: {}", name, n);
    }
    assert_eq!(counts.len(), SPLITS.len());
    // no instance is duplicated anywhere in the manifest
    let mut keys = std::collections::HashSet::new();
    for i in m {
        assert!(keys.insert(i.key.as_str()), "duplicate key {}", i.key);
    }
    // digests are distinct
    let mut digests = std::collections::HashSet::new();
    for s in SPLITS.iter() {
        assert!(digests.insert(split_digest(m, s)), "duplicate digest {}", s);
    }

    let of = |sp: &str, t: Task| -> Vec<&Instance> {
        m.iter().filter(|i| i.split == sp && i.task == t).collect()
    };

    // size: every held-out size is strictly larger than every training size
    for t in [Task::Reach, Task::Shortest, Task::Seq, Task::Csp] {
        let train_max = of("train", t).iter().map(|i| size_of(i)).max().unwrap();
        let held_min = of("size_holdout", t).iter().map(|i| size_of(i)).min().unwrap();
        assert!(held_min > train_max, "{:?}: {} !> {}", t, held_min, train_max);
    }
    // topology: training graphs are acyclic, held-out graphs contain a cycle
    for i in of("train", Task::Reach) {
        if let Payload::Graph(g) = &i.payload {
            assert!(!has_cycle(g), "training graph has a cycle");
        }
    }
    for i in of("topology_holdout", Task::Reach) {
        if let Payload::Graph(g) = &i.payload {
            assert!(has_cycle(g), "topology holdout graph has no cycle");
        }
    }
    // topology: training colouring graphs are trees, held-out ones contain a cycle
    for i in of("train", Task::Csp) {
        if let Payload::Csp(c) = &i.payload {
            assert_eq!(c.edges.len(), c.n - 1, "training colouring graph is not a tree");
        }
    }
    for i in of("topology_holdout", Task::Csp) {
        if let Payload::Csp(c) = &i.payload {
            assert!(c.edges.len() >= c.n, "topology holdout colouring graph is a tree");
        }
    }
    // topology: training sequence rules all have lhs length 2, held-out ones do not
    for i in of("train", Task::Seq) {
        if let Payload::Seq(q) = &i.payload {
            assert!(q.rules.iter().all(|(l, _)| l.len() == 2));
        }
    }
    for i in of("topology_holdout", Task::Seq) {
        if let Payload::Seq(q) = &i.payload {
            assert!(q.rules.iter().any(|(l, _)| l.len() == 1));
        }
    }
    // pattern: the held-out bigram never occurs in a training initial string
    for i in of("train", Task::Seq) {
        if let Payload::Seq(q) = &i.payload {
            assert!(!has_bigram(&q.start, HELD_OUT_BIGRAM));
        }
    }
    for i in of("pattern_holdout", Task::Seq) {
        if let Payload::Seq(q) = &i.payload {
            assert!(has_bigram(&q.start, HELD_OUT_BIGRAM));
        }
    }
    // composition: training has at most one waypoint and never a `via`; the holdout has
    // two waypoints (graph) or a `via` (sequence)
    for i in of("train", Task::Reach) {
        if let Payload::Graph(g) = &i.payload {
            assert!(g.waypoints.len() <= 1);
        }
    }
    for i in of("composition_holdout", Task::Reach) {
        if let Payload::Graph(g) = &i.payload {
            assert_eq!(g.waypoints.len(), 2);
        }
    }
    for i in of_train_seq(m) {
        if let Payload::Seq(q) = &i.payload {
            assert!(q.via.is_none());
        }
    }
    for i in of("composition_holdout", Task::Seq) {
        if let Payload::Seq(q) = &i.payload {
            assert!(q.via.is_some());
        }
    }
}

fn of_train_seq(m: &[Instance]) -> Vec<&Instance> {
    m.iter()
        .filter(|i| i.split == "train" && i.task == Task::Seq)
        .collect()
}

fn has_cycle(g: &GraphInst) -> bool {
    let mut colour = vec![0u8; g.n];
    fn dfs(v: usize, g: &GraphInst, colour: &mut Vec<u8>) -> bool {
        colour[v] = 1;
        for &u in &g.adj[v] {
            if colour[u] == 1 || (colour[u] == 0 && dfs(u, g, colour)) {
                return true;
            }
        }
        colour[v] = 2;
        false
    }
    (0..g.n).any(|v| colour[v] == 0 && dfs(v, g, &mut colour))
}

fn has_bigram(s: &[u8], b: (u8, u8)) -> bool {
    s.windows(2).any(|w| w[0] == b.0 && w[1] == b.1)
}

#[test]
fn the_held_out_bigram_never_appears_on_a_training_trace() {
    let m = manifest();
    for i in m.iter().filter(|i| i.split == "train" && i.task == Task::Seq) {
        let orc = Oracle::build(i);
        let trace = orc.trace().unwrap();
        let mut st = initial_state(i);
        for a in trace {
            if a == Action::Stop {
                break;
            }
            st = apply(i, &st, a).unwrap();
            if let State::Seq(s) = &st {
                assert!(!has_bigram(&s.s, HELD_OUT_BIGRAM));
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// serialisation invariance
// ---------------------------------------------------------------------------------

#[test]
fn relabelling_nodes_preserves_the_graph_answer() {
    let m = manifest();
    for inst in m
        .iter()
        .filter(|i| i.split == "test" && i.task.is_graph())
        .take(40)
    {
        let g = match &inst.payload {
            Payload::Graph(g) => g,
            _ => continue,
        };
        let n = g.n;
        // a cyclic permutation of the node labels
        let perm: Vec<usize> = (0..n).map(|x| (x + 1) % n).collect();
        let mut adj = vec![Vec::new(); n];
        for u in 0..n {
            for &v in &g.adj[u] {
                adj[perm[u]].push(perm[v]);
            }
        }
        for r in adj.iter_mut() {
            r.sort_unstable();
        }
        let permuted = Instance {
            task: inst.task,
            split: inst.split.clone(),
            key: inst.key.clone(),
            payload: Payload::Graph(GraphInst {
                n,
                adj,
                start: perm[g.start],
                target: perm[g.target],
                waypoints: g.waypoints.iter().map(|w| perm[*w]).collect(),
            }),
            budget: inst.budget,
        };
        let a = Oracle::build(inst).dist(&initial_state(inst));
        let b = Oracle::build(&permuted).dist(&initial_state(&permuted));
        assert_eq!(a, b, "relabelling changed the distance for {}", inst.key);
        let ta = Oracle::build(inst).trace().unwrap().len();
        let tb = Oracle::build(&permuted).trace().unwrap().len();
        assert_eq!(ta, tb);
    }
}

#[test]
fn reordering_the_sequence_rules_preserves_the_answer() {
    let m = manifest();
    for inst in m
        .iter()
        .filter(|i| i.split == "test" && i.task == Task::Seq)
        .take(20)
    {
        let q = match &inst.payload {
            Payload::Seq(q) => q,
            _ => continue,
        };
        let mut rules = q.rules.clone();
        rules.reverse();
        let swapped = Instance {
            task: inst.task,
            split: inst.split.clone(),
            key: inst.key.clone(),
            payload: Payload::Seq(SeqInst {
                rules,
                start: q.start.clone(),
                target: q.target.clone(),
                via: q.via.clone(),
            }),
            budget: inst.budget,
        };
        let a = Oracle::build(inst).dist(&initial_state(inst));
        let b = Oracle::build(&swapped).dist(&initial_state(&swapped));
        assert_eq!(a, b, "rule order changed the distance for {}", inst.key);
    }
}

#[test]
fn renaming_colouring_variables_preserves_solvability() {
    let m = manifest();
    for inst in m
        .iter()
        .filter(|i| i.split == "test" && i.task == Task::Csp)
        .take(20)
    {
        let c = match &inst.payload {
            Payload::Csp(c) => c,
            _ => continue,
        };
        let perm: Vec<usize> = (0..c.n).map(|x| (x + 1) % c.n).collect();
        let mut edges: Vec<(usize, usize)> = c
            .edges
            .iter()
            .map(|&(u, v)| {
                let (a, b) = (perm[u], perm[v]);
                (a.min(b), a.max(b))
            })
            .collect();
        edges.sort_unstable();
        let renamed = Instance {
            task: inst.task,
            split: inst.split.clone(),
            key: inst.key.clone(),
            payload: Payload::Csp(CspInst { n: c.n, k: c.k, edges }),
            budget: inst.budget,
        };
        let a = Oracle::build(inst).solvable(&initial_state(inst));
        let b = Oracle::build(&renamed).solvable(&initial_state(&renamed));
        assert_eq!(a, b);
    }
}

// ---------------------------------------------------------------------------------
// leakage
// ---------------------------------------------------------------------------------

#[test]
fn the_encoding_never_sees_the_answer_or_the_split() {
    let m = manifest();
    for inst in m.iter().filter(|i| i.split == "val").take(40) {
        let st = initial_state(inst);
        let (v1, f1) = encode_state(inst, &st, 0);
        let mut other = inst.clone();
        other.split = "somewhere_else".to_string();
        other.key = "0000000000000000".to_string();
        let (v2, f2) = encode_state(&other, &st, 0);
        assert_eq!(v1, v2);
        assert_eq!(f1, f2);
        for row in &f1 {
            assert_eq!(row.len(), D_IN);
            assert!(row.iter().all(|x| x.is_finite()));
        }
    }
    // the task identity is an explicit one-hot in the first four coordinates
    let g = graph_inst(Task::Shortest, 2, &[(0, 1)], 0, 1, &[]);
    let f = features(&g, &initial_state(&g), 0.0, Action::Stop);
    assert_eq!(f[0..4], [0.0, 1.0, 0.0, 0.0]);
    let q = seq_inst(&[("ab", "c")], "ab", "c", None);
    let f = features(&q, &initial_state(&q), 0.0, Action::Stop);
    assert_eq!(f[0..4], [0.0, 0.0, 1.0, 0.0]);
    let c = csp_inst(2, 2, &[(0, 1)]);
    let f = features(&c, &initial_state(&c), 0.0, Action::Stop);
    assert_eq!(f[0..4], [0.0, 0.0, 0.0, 1.0]);
    let f = features(&g, &initial_state(&g), 0.5, Action::Stop);
    assert_eq!(f[4], 1.0);
    assert!((f[5] - 0.5).abs() < 1e-12);
}

// ---------------------------------------------------------------------------------
// the model and the baselines
// ---------------------------------------------------------------------------------

#[test]
fn the_policy_loss_decreases_under_its_own_updates() {
    let m = manifest();
    let train: Vec<Instance> = m
        .iter()
        .filter(|i| i.split == "train")
        .take(60)
        .cloned()
        .collect();
    let samples = collect_samples(&train, 11, 1);
    assert!(!samples.is_empty());
    let mut model = Mlp::init(3);
    let before: f64 = samples.iter().map(|s| model.loss(s)).sum::<f64>() / samples.len() as f64;
    for _ in 0..15 {
        for s in &samples {
            model.update(s, 0.05, 0.9);
        }
    }
    let after: f64 = samples.iter().map(|s| model.loss(s)).sum::<f64>() / samples.len() as f64;
    assert!(after < before, "loss did not decrease: {} -> {}", before, after);
    assert!(after < 0.5, "loss stayed high: {}", after);
    assert_eq!(model.parameters(), D_IN * 32 + 32 + 32 + 1);
}

#[test]
fn the_reference_beats_random_and_greedy_does_something_in_between() {
    let m = manifest();
    let mut orc_score = Score::default();
    let mut greedy_score = Score::default();
    let mut rand_score = Score::default();
    for inst in m.iter().filter(|i| i.split == "test") {
        let orc = Oracle::build(inst);
        let trace = orc.trace().unwrap();
        let mut k = 0usize;
        let r = rollout(inst, &mut |_, _, _| {
            let a = trace[k.min(trace.len() - 1)];
            k += 1;
            a
        });
        assert!(r.success, "reference failed on {} {}", inst.split, inst.key);
        orc_score.add(&r);
        greedy_score.add(&rollout(inst, &mut |i, st, _| greedy_action(i, st)));
        let mut rng = SplitMix64::new(7);
        rand_score.add(&rollout(inst, &mut |i, st, _| {
            random_legal_action(i, st, &mut rng)
        }));
    }
    assert_eq!(orc_score.success_rate(), 1.0);
    assert!(greedy_score.success_rate() < 1.0, "the greedy baseline never fails");
    assert!(rand_score.success_rate() < greedy_score.success_rate());
}

#[test]
fn the_learned_policy_produces_valid_operations_and_some_successes() {
    let m = manifest();
    let train_insts: Vec<Instance> = m
        .iter()
        .filter(|i| i.split == "train")
        .take(120)
        .cloned()
        .collect();
    let samples = collect_samples(&train_insts, 5, 1);
    let (model, hist) = train(&samples, 12, 0.05, 1);
    assert!(hist.last().unwrap() < &hist[0]);
    let mut s = Score::default();
    for inst in m.iter().filter(|i| i.split == "val") {
        s.add(&rollout(inst, &mut |i, st, step| {
            learned_action(&model, i, st, step)
        }));
    }
    assert!(s.validity() > 0.9, "validity {}", s.validity());
    assert!(s.success_rate() > 0.1, "success {}", s.success_rate());
}

#[test]
fn every_manifest_instance_is_solvable_within_its_budget() {
    let m = manifest();
    for inst in m {
        let orc = Oracle::build(inst);
        assert!(!orc.seq_overflow(), "sequence search overflow on {}", inst.key);
        let d = orc.dist(&initial_state(inst));
        assert!(d < INF, "unsolvable instance {} in {}", inst.key, inst.split);
        let tr = orc.trace().expect("reference trace");
        assert!(tr.len() <= inst.budget, "reference exceeds the budget on {}", inst.key);
        assert_eq!(*tr.last().unwrap(), Action::Stop);
        // every acceptable operation is legal
        let mut st = initial_state(inst);
        for a in &tr {
            assert!(is_legal(inst, &st, *a));
            if *a == Action::Stop {
                break;
            }
            st = apply(inst, &st, *a).unwrap();
        }
        assert!(is_goal(inst, &st));
    }
}

#[test]
fn every_candidate_operation_is_well_formed() {
    let m = manifest();
    for inst in m.iter().take(200) {
        let st = initial_state(inst);
        let (vocab, feats) = encode_state(inst, &st, 0);
        assert_eq!(vocab.len(), feats.len());
        assert_eq!(*vocab.last().unwrap(), Action::Stop);
        for f in &feats {
            assert_eq!(f.len(), D_IN);
            assert!(f.iter().all(|x| x.is_finite()));
        }
        // at least one operation is legal in every state of the manifest
        assert!(vocab.iter().any(|a| is_legal(inst, &st, *a)));
    }
}

#[test]
fn the_graph_state_keeps_the_walk_and_the_phase() {
    let inst = graph_inst(Task::Reach, 4, &[(0, 1), (1, 2), (2, 3)], 0, 3, &[2]);
    let st = initial_state(&inst);
    let s1 = apply(&inst, &st, Action::Goto(1)).unwrap();
    let s2 = apply(&inst, &s1, Action::Goto(2)).unwrap();
    match &s2 {
        State::Graph(g) => {
            assert_eq!(g.path, vec![0, 1, 2]);
            assert_eq!(g.phase, 1);
        }
        _ => panic!(),
    }
    let s3 = apply(&inst, &s2, Action::Goto(3)).unwrap();
    assert!(is_goal(&inst, &s3));
    // a colouring state is only a goal once every variable is assigned
    let c = csp_inst(2, 2, &[(0, 1)]);
    let st = initial_state(&c);
    let s1 = apply(&c, &st, Action::Assign(0, 0)).unwrap();
    assert!(!is_goal(&c, &s1));
    let s2 = apply(&c, &s1, Action::Assign(1, 1)).unwrap();
    assert!(is_goal(&c, &s2));
    match &s2 {
        State::Csp(CspState { assign, .. }) => assert_eq!(assign, &vec![0, 1]),
        _ => panic!(),
    }
    // a graph state is a goal only at the target with every waypoint done
    let g = graph_inst(Task::Reach, 3, &[(0, 1), (1, 2)], 0, 2, &[]);
    let st = State::Graph(GraphState {
        path: vec![0, 1],
        phase: 0,
    });
    assert!(!is_goal(&g, &st));
}
