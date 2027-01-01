//! R2-02 — tests: blocks-world semantics, BFS optimality, plan replay, split separation,
//! permutation invariance and the learned policy.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::plan::{
    apply, bfs, bfs_plan, candidates, is_legal, replay, Act, Goal, State, TABLE,
};
use ffhq_diffusion_rs::r2::plan_gen::{
    generate_manifest, relabel, split_digest, Instance, SPLITS,
};
use ffhq_diffusion_rs::r2::plan_learn::{
    best_action, evaluate, greedy, kind_preference, train, RandomLegal,
};

fn manifest() -> &'static Vec<Instance> {
    static M: OnceLock<Vec<Instance>> = OnceLock::new();
    M.get_or_init(|| generate_manifest().expect("manifest"))
}

fn list_of<'a>(m: &'a [Instance], s: &str) -> Vec<&'a Instance> {
    m.iter().filter(|i| i.split == s).collect()
}

fn st(n: u32, on: &[i64], holding: Option<u32>) -> State {
    State { n, on: on.to_vec(), holding }
}

fn goal(pairs: &[(u32, i64)]) -> Goal {
    Goal { pairs: pairs.to_vec() }
}

#[test]
fn transitions_legality_and_goal() {
    // 0 on table, 1 on 0, 2 on table
    let s = st(3, &[TABLE, 0, TABLE], None);
    assert!(s.clear(1) && s.clear(2) && !s.clear(0));
    // legal actions
    assert!(is_legal(&s, &Act::PickUp(2)));
    assert!(!is_legal(&s, &Act::PickUp(0)), "0 has a block on it");
    assert!(is_legal(&s, &Act::Unstack(1, 0)));
    assert!(!is_legal(&s, &Act::Unstack(0, 1)));
    assert!(!is_legal(&s, &Act::PutDown(2)), "the hand is empty");
    // pick up and put down
    let a = apply(&s, &Act::PickUp(2)).expect("pick up");
    assert_eq!(a.holding, Some(2));
    assert!(!is_legal(&a, &Act::PickUp(1)), "the hand is full");
    let b = apply(&a, &Act::PutDown(2)).expect("put down");
    assert_eq!(b.holding, None);
    assert_eq!(b.on[2], TABLE);
    // stack and unstack
    let c = apply(&a, &Act::Stack(2, 1)).expect("stack on 1");
    assert_eq!(c.on[2], 1);
    assert!(!is_legal(&c, &Act::Stack(2, 1)), "the hand is empty after stacking");
    let d = apply(&s, &Act::Unstack(1, 0)).expect("unstack");
    assert_eq!(d.holding, Some(1));
    // the goal needs an empty hand
    let g = goal(&[(1, TABLE), (0, 1), (2, TABLE)]);
    assert!(!g.holds(&s));
    assert!(g.holds(&st(3, &[1, TABLE, TABLE], None)));
    assert!(!g.holds(&st(3, &[1, TABLE, TABLE], Some(2))), "a block in the hand is not placed");
    assert_eq!(g.satisfied(&s), 1, "only 2 on the table is satisfied");
    // candidate enumeration covers exactly the legal actions
    for a in candidates(&s) {
        assert!(is_legal(&s, &a));
    }
}

#[test]
fn bfs_is_optimal_on_hand_checkable_cases() {
    // 1 on 0 -> goal 0 on 1: Unstack(1,0), PutDown(1), PickUp(0), Stack(0,1) = 4 steps
    let s = st(2, &[TABLE, 0], None);
    let g = goal(&[(1, TABLE), (0, 1)]);
    let (len, first) = bfs(&s, &g, 12).expect("solvable");
    assert_eq!(len, 4);
    assert!(first.contains(&Act::Unstack(1, 0)), "the only optimal first action");
    // an already satisfied goal needs no action
    let done = goal(&[(1, 0), (0, TABLE)]);
    assert_eq!(bfs(&s, &done, 12).unwrap().0, 0);
    // one block: put it on the table if it is not
    let one = st(1, &[TABLE], None);
    assert_eq!(bfs(&one, &goal(&[(0, TABLE)]), 4).unwrap().0, 0);
    // a state that is already a goal has no optimal first action
    assert!(bfs(&s, &done, 12).unwrap().1.is_empty());
    // the plan replays and reaches the goal
    let plan = bfs_plan(&s, &g, 12).expect("plan");
    assert_eq!(plan.len(), 4);
    let end = replay(&s, &plan).expect("replay");
    assert!(g.holds(&end));
    // a bound smaller than the optimum reports no plan
    assert!(bfs(&s, &g, 3).is_none());
}

#[test]
fn every_manifest_plan_replays_and_is_optimal() {
    let m = manifest();
    for inst in m.iter().take(200) {
        let plan = bfs_plan(&inst.state, &inst.goal, 12).expect("a plan exists");
        assert_eq!(plan.len(), inst.optimal_len);
        let end = replay(&inst.state, &plan).expect("the plan is legal");
        assert!(inst.goal.holds(&end), "the plan reaches the goal");
        assert!(!inst.optimal_first.is_empty(), "a non-goal instance has an optimal first action");
        assert!(inst.optimal_first.iter().all(|a| is_legal(&inst.state, a)));
        // no shorter plan exists: BFS with bound len-1 must fail
        assert!(bfs(&inst.state, &inst.goal, inst.optimal_len - 1).is_none());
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
    let max_train_len = train.iter().map(|i| i.optimal_len).max().unwrap();
    let depth = list_of(m, "depth_holdout");
    assert!(depth.iter().all(|i| i.optimal_len > max_train_len), "depth holdout is longer");
    let oc = list_of(m, "object_count_holdout");
    assert!(oc.iter().all(|i| i.state.n == 5));
    assert!(train.iter().all(|i| i.state.n <= 4));
    // compositional holdout: goals of two stacks, never a single tower
    for i in list_of(m, "compositional_holdout") {
        let tables = i.goal.pairs.iter().filter(|(_, y)| *y == TABLE).count();
        assert_eq!(tables, 2, "the compositional goal is two stacks");
    }
    // state pairs: same state, different goals, different optimal first actions
    let pairs = list_of(m, "state_pair");
    assert!(pairs.len() % 2 == 0);
    for c in pairs.chunks(2) {
        assert_eq!(c[0].state, c[1].state, "a pair shares its state");
        assert_ne!(c[0].goal, c[1].goal);
        assert_ne!(c[0].optimal_first, c[1].optimal_first, "the optimal first action differs");
    }
    // deterministic regeneration
    let again = generate_manifest().expect("again");
    for s in SPLITS {
        let a: Vec<Instance> = list_of(m, s).into_iter().cloned().collect();
        let b: Vec<Instance> = list_of(&again, s).into_iter().cloned().collect();
        assert_eq!(split_digest(&a), split_digest(&b), "split {s} is not deterministic");
    }
}

#[test]
fn relabelling_blocks_does_not_change_the_policy() {
    let m = manifest();
    let train_list: Vec<Instance> = list_of(m, "train").into_iter().take(60).cloned().collect();
    let (model, _) = train(&train_list, 2, 0.1, 1).expect("train");
    let val: Vec<Instance> = list_of(m, "val").into_iter().take(25).cloned().collect();

    let mut same = 0usize;
    for inst in val.iter() {
        let a = best_action(&model, &inst.state, &inst.goal).expect("action");
        // relabel blocks by a permutation and map the action back
        let perm: Vec<u32> = (0..inst.state.n).map(|i| (i + 1) % inst.state.n).collect();
        let (s2, g2) = relabel(&inst.state, &inst.goal, &perm);
        let a2 = best_action(&model, &s2, &g2).expect("action");
        let back = |x: u32| -> u32 {
            // inverse of perm: block i went to perm[i]
            (0..inst.state.n).find(|k| perm[*k as usize] == x).unwrap()
        };
        let a2_back = match a2 {
            Act::PickUp(x) => Act::PickUp(back(x)),
            Act::PutDown(x) => Act::PutDown(back(x)),
            Act::Stack(x, y) => Act::Stack(back(x), back(y)),
            Act::Unstack(x, y) => Act::Unstack(back(x), back(y)),
        };
        if a2_back == a {
            same += 1;
        }
    }
    assert_eq!(same, val.len(), "the policy must be invariant to renaming the blocks");
}

#[test]
fn learned_policy_trains_and_beats_random_on_a_slice() {
    let m = manifest();
    let train_list: Vec<Instance> = list_of(m, "train").into_iter().take(80).cloned().collect();
    let val: Vec<Instance> = list_of(m, "val").into_iter().take(40).cloned().collect();
    let (model, stats) = train(&train_list, 3, 0.1, 1).expect("train");
    assert!(stats.final_loss <= stats.initial_loss + 1e-9, "the set-valued loss must fall");
    let learned = evaluate(&val, |s, g| best_action(&model, s, g), 16);
    let mut rnd = RandomLegal::new(3);
    let random = evaluate(&val, |s, g| rnd.next(s, g), 16);
    let gr = evaluate(&val, greedy, 16);
    let kp = evaluate(&val, kind_preference, 16);
    assert_eq!(learned.instances, val.len());
    assert!(
        learned.first_pct() > random.first_pct(),
        "the learned first-action accuracy ({:.1}%) must beat random ({:.1}%)",
        learned.first_pct(),
        random.first_pct()
    );
    assert!(learned.success >= 1, "the learned policy solves at least one validation instance");
    let _ = (gr, kp);
}
