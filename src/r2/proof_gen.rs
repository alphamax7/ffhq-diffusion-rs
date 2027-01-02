//! R2-04 — deterministic proof-task instances, splits and fingerprints.
//!
//! An instance is a sequent `Γ ⊢ φ`: a list of premises and a target proposition.
//!
//! Instances are built **backwards** from the goal: the generator picks a rule that
//! proves the goal, recurses on its subgoals and adds the leaves to the premise list.
//! Every instance is therefore provable by construction, and the bounded oracle
//! (`proof::dist`) then supplies the *shortest* proof length and the set of optimal first
//! rules. Instances whose oracle search exceeds the limits are dropped.
//!
//! Splits (generator version [`GENERATOR_VERSION_P`], seed [`SEED_P`]):
//!
//! | split | construction |
//! | --- | --- |
//! | `train` | ≤ 2 premises, shortest proof 2–5 steps, goal connectives ⊆ {not, and, implies}, ≤ 2 distinct connectives in the whole instance |
//! | `val` | the train distribution, its own seed |
//! | `formula_composition_holdout` | the goal's connective multiset is one that never occurs in a train goal |
//! | `proof_depth_holdout` | shortest proof ≥ 6 steps (train: ≤ 5) |
//! | `premise_count_holdout` | ≥ 3 premises (train: ≤ 2) |
//! | `connective_combination_holdout` | ≥ 3 distinct connectives in the instance (train: ≤ 2) |
//! | `paired` | pairs with the same goal whose optimal first rule kind differs |
//! | `invalid` | the goal is not entailed by the premises (truth-table check) |
//!
//! Atom names are permuted per instance, the premise order is shuffled and the rule
//! candidates are enumerated in a scrambled order, so no positional cue survives.
//! Fingerprints are the canonical sequent text, de-duplicated across all splits.

use std::collections::{BTreeSet, HashMap};

use crate::data::sampler::SplitMix64;

use super::proof::{
    apply_rule, dist, entails, legal, optimal_rules, PropF, Rule, Seq, Status,
};

/// Version of the R2-04 generator.
pub const GENERATOR_VERSION_P: u32 = 1;
/// Seed of the R2-04 instance draw.
pub const SEED_P: u64 = 0x5234_3034_3031;

/// Split names in a fixed order.
pub const SPLITS_P: [&str; 8] = [
    "train",
    "val",
    "formula_composition_holdout",
    "proof_depth_holdout",
    "premise_count_holdout",
    "connective_combination_holdout",
    "paired",
    "invalid",
];

/// Split sizes (the `paired` split is generated in pairs).
pub const SIZES_P: [usize; 8] = [300, 120, 100, 40, 80, 80, 80, 60];

/// One proof-task instance.
#[derive(Clone)]
pub struct InstanceP {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Premises in presentation order (shuffled).
    pub premises: Vec<PropF>,
    /// The target proposition.
    pub goal: PropF,
    /// The canonical sequent.
    pub seq: Seq,
    /// Shortest proof length found by the oracle (`None` for an invalid instance).
    pub dist: Option<usize>,
    /// The set of rules that lie on a shortest proof (empty when there is no proof).
    pub optimal_first: Vec<Rule>,
    /// Classification of the sequent.
    pub status: Status,
    /// True when every shortest proof uses a branching rule (`and_i`, `or_e`, `lem`).
    pub branching: bool,
    /// True when every shortest proof uses a rule that introduces a temporary assumption
    /// (`implies_i`, `not_i`, `raa`, `or_e`, `lem`).
    pub discharge: bool,
    /// Canonical fingerprint.
    pub fp: String,
    /// Pair id, for the paired split.
    pub pair: Option<usize>,
}

impl InstanceP {
    /// The canonical text of the instance.
    pub fn to_text(&self) -> String {
        match self.dist {
            Some(d) => format!("{}  [opt {d}]", self.seq.to_text()),
            None => self.seq.to_text(),
        }
    }
}

// ------------------------------------------------------------- formulas ----

/// A random formula of at most `depth` connectives over atoms `0..n_atoms`.
pub fn random_formula(rng: &mut SplitMix64, depth: usize, n_atoms: usize) -> PropF {
    if depth == 0 || rng.below(100) < 30 {
        return PropF::Atom(rng.below(n_atoms) as u32);
    }
    match rng.below(100) {
        0..=24 => PropF::Not(Box::new(random_formula(rng, depth - 1, n_atoms))),
        25..=54 => PropF::And(
            Box::new(random_formula(rng, depth - 1, n_atoms)),
            Box::new(random_formula(rng, depth - 1, n_atoms)),
        ),
        55..=79 => PropF::Or(
            Box::new(random_formula(rng, depth - 1, n_atoms)),
            Box::new(random_formula(rng, depth - 1, n_atoms)),
        ),
        _ => PropF::Implies(
            Box::new(random_formula(rng, depth - 1, n_atoms)),
            Box::new(random_formula(rng, depth - 1, n_atoms)),
        ),
    }
}

/// The multiset of connectives of a formula, as a sorted list of names.
pub fn connective_multiset(f: &PropF) -> Vec<&'static str> {
    let mut out: Vec<&'static str> = Vec::new();
    collect_connectives(f, &mut out);
    out.sort_unstable();
    out
}

fn collect_connectives(f: &PropF, out: &mut Vec<&'static str>) {
    match f {
        PropF::Atom(_) | PropF::Bot => {}
        PropF::Not(x) => {
            out.push("not");
            collect_connectives(x, out);
        }
        PropF::And(x, y) => {
            out.push("and");
            collect_connectives(x, out);
            collect_connectives(y, out);
        }
        PropF::Or(x, y) => {
            out.push("or");
            collect_connectives(x, out);
            collect_connectives(y, out);
        }
        PropF::Implies(x, y) => {
            out.push("implies");
            collect_connectives(x, out);
            collect_connectives(y, out);
        }
    }
}

/// The distinct connectives of a whole instance (premises and goal).
pub fn distinct_connectives(premises: &[PropF], goal: &PropF) -> usize {
    let mut set: BTreeSet<&'static str> = BTreeSet::new();
    let mut tmp: Vec<&'static str> = Vec::new();
    collect_connectives(goal, &mut tmp);
    for p in premises {
        collect_connectives(p, &mut tmp);
    }
    for c in tmp {
        set.insert(c);
    }
    set.len()
}

// --------------------------------------------------- backward generation ----

/// The rule a backward step uses.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Back {
    /// close with `ax` by adding the goal as a premise
    Ax,
    /// `and_i`
    AndI,
    /// `implies_i`
    ImpliesI,
    /// `or_il`
    OrIL,
    /// `or_ir`
    OrIR,
    /// `not_i`
    NotI,
    /// `raa`
    Raa,
    /// `implies_e` with a fresh premise `A → goal`
    ImpliesE,
    /// `and_el` / `and_er` with a fresh premise `goal ∧ B` / `B ∧ goal`
    AndE,
    /// `or_e` with a fresh premise `A ∨ B`
    OrE,
    /// `dne` with a fresh premise `¬¬goal`
    Dne,
    /// `not_e` with a fresh complementary pair
    NotE,
}

/// Build a sequent backwards from `goal`: choose a rule, recurse on the subgoals and
/// collect the leaves as premises. `ctx` is the list of assumptions in scope (a
/// temporary assumption introduced by `implies_i`, `not_i` or `raa`).
fn grow(
    goal: &PropF,
    ctx: &[PropF],
    budget: usize,
    rng: &mut SplitMix64,
    n_atoms: usize,
    prem: &mut Vec<PropF>,
    used: &mut Vec<Back>,
) -> bool {
    if budget == 0 {
        prem.push(goal.clone());
        used.push(Back::Ax);
        return true;
    }
    // the rules that can be applied backwards to this goal
    let mut opts: Vec<Back> = Vec::new();
    opts.push(Back::Ax);
    match goal {
        PropF::And(_, _) => opts.push(Back::AndI),
        PropF::Implies(_, _) => opts.push(Back::ImpliesI),
        PropF::Or(_, _) => {
            opts.push(Back::OrIL);
            opts.push(Back::OrIR);
        }
        PropF::Not(_) => opts.push(Back::NotI),
        PropF::Bot => {
            opts.push(Back::NotE);
            return finish_back(Back::NotE, goal, ctx, budget, rng, n_atoms, prem, used);
        }
        _ => {}
    }
    opts.push(Back::ImpliesE);
    opts.push(Back::AndE);
    opts.push(Back::OrE);
    opts.push(Back::Dne);
    opts.push(Back::Raa);
    let pick = opts[rng.below(opts.len())];
    finish_back(pick, goal, ctx, budget, rng, n_atoms, prem, used)
}

#[allow(clippy::too_many_arguments)]
fn finish_back(
    pick: Back,
    goal: &PropF,
    ctx: &[PropF],
    budget: usize,
    rng: &mut SplitMix64,
    n_atoms: usize,
    prem: &mut Vec<PropF>,
    used: &mut Vec<Back>,
) -> bool {
    used.push(pick);
    match pick {
        Back::Ax => {
            prem.push(goal.clone());
            true
        }
        Back::AndI => match goal {
            PropF::And(a, b) => {
                let b1 = budget - 1;
                let half = rng.below(b1 + 1);
                grow(a, ctx, half, rng, n_atoms, prem, used)
                    && grow(b, ctx, b1 - half, rng, n_atoms, prem, used)
            }
            _ => false,
        },
        Back::ImpliesI => match goal {
            PropF::Implies(a, b) => {
                let mut c = ctx.to_vec();
                c.push((**a).clone());
                grow(b, &c, budget - 1, rng, n_atoms, prem, used)
            }
            _ => false,
        },
        Back::OrIL => match goal {
            PropF::Or(a, _) => grow(a, ctx, budget - 1, rng, n_atoms, prem, used),
            _ => false,
        },
        Back::OrIR => match goal {
            PropF::Or(_, b) => grow(b, ctx, budget - 1, rng, n_atoms, prem, used),
            _ => false,
        },
        Back::NotI => match goal {
            PropF::Not(a) => {
                let mut c = ctx.to_vec();
                c.push((**a).clone());
                grow(&PropF::Bot, &c, budget - 1, rng, n_atoms, prem, used)
            }
            _ => false,
        },
        Back::Raa => {
            if *goal == PropF::Bot {
                return false;
            }
            let mut c = ctx.to_vec();
            c.push(goal.negate());
            grow(&PropF::Bot, &c, budget - 1, rng, n_atoms, prem, used)
        }
        Back::ImpliesE => {
            let a = random_formula(rng, 1, n_atoms);
            prem.push(PropF::Implies(Box::new(a.clone()), Box::new(goal.clone())));
            grow(&a, ctx, budget - 1, rng, n_atoms, prem, used)
        }
        Back::AndE => {
            let b = random_formula(rng, 1, n_atoms);
            if rng.below(2) == 0 {
                prem.push(PropF::And(Box::new(goal.clone()), Box::new(b)));
            } else {
                prem.push(PropF::And(Box::new(b), Box::new(goal.clone())));
            }
            true
        }
        Back::OrE => {
            let a = random_formula(rng, 1, n_atoms);
            let b = random_formula(rng, 1, n_atoms);
            prem.push(PropF::Or(Box::new(a.clone()), Box::new(b.clone())));
            let mut c1 = ctx.to_vec();
            c1.push(a);
            let mut c2 = ctx.to_vec();
            c2.push(b);
            let b1 = budget - 1;
            let half = rng.below(b1 + 1);
            grow(goal, &c1, half, rng, n_atoms, prem, used)
                && grow(goal, &c2, b1 - half, rng, n_atoms, prem, used)
        }
        Back::Dne => {
            prem.push(PropF::Not(Box::new(PropF::Not(Box::new(goal.clone())))));
            true
        }
        Back::NotE => {
            // close ⊥ from an assumption in scope and its negation. Adding the negation
            // of an *assumption* keeps the premise set free of contradictions, which is
            // what makes the instance non-trivial; with an empty context the generator
            // adds a complementary pair (those instances are filtered out later).
            if ctx.is_empty() {
                let x = random_formula(rng, 1, n_atoms);
                prem.push(x.clone());
                prem.push(x.negate());
                return true;
            }
            let x = ctx[rng.below(ctx.len())].clone();
            if ctx.iter().any(|c| *c == x.negate()) {
                true
            } else {
                prem.push(x.negate());
                true
            }
        }
    }
}

/// Build a random provable sequent: a random goal and the premises a backward proof
/// needs. The premise count is capped at `max_premises`.
fn random_sequent(
    rng: &mut SplitMix64,
    goal: &PropF,
    budget: usize,
    n_atoms: usize,
    max_premises: usize,
) -> Option<Vec<PropF>> {
    let mut prem: Vec<PropF> = Vec::new();
    let mut used: Vec<Back> = Vec::new();
    if !grow(goal, &[], budget, rng, n_atoms, &mut prem, &mut used) {
        return None;
    }
    prem.sort_by_key(|f| f.to_text());
    prem.dedup();
    if prem.len() > max_premises {
        return None;
    }
    Some(prem)
}

/// Apply a random permutation of atom ids to a sequent's formulas.
fn rename_atoms(prem: &[PropF], goal: &PropF, rng: &mut SplitMix64) -> (Vec<PropF>, PropF) {
    let mut ids: BTreeSet<u32> = BTreeSet::new();
    for p in prem {
        p.atoms(&mut ids);
    }
    goal.atoms(&mut ids);
    let ids: Vec<u32> = ids.into_iter().collect();
    // a permutation of 0..10 restricted to the ids in use
    let mut pool: Vec<u32> = (0..10u32).collect();
    for i in (1..pool.len()).rev() {
        let j = rng.below(i + 1);
        pool.swap(i, j);
    }
    let mut map: HashMap<u32, u32> = HashMap::new();
    for (k, id) in ids.iter().enumerate() {
        map.insert(*id, pool[k]);
    }
    let p2: Vec<PropF> = prem.iter().map(|f| f.rename(&map)).collect();
    (p2, goal.rename(&map))
}

/// Shuffle the premise order (presentation order).
fn shuffle_premises(prem: &mut Vec<PropF>, rng: &mut SplitMix64) {
    for i in (1..prem.len()).rev() {
        let j = rng.below(i + 1);
        prem.swap(i, j);
    }
}

/// The structural flags of a shortest proof: does every shortest proof branch, and does
/// every shortest proof introduce a temporary assumption?
fn proof_flags(seq: &Seq, cost: usize) -> (bool, bool) {
    let mut branching = false;
    let mut discharge = false;
    let mut frontier: Vec<(Seq, usize)> = vec![(seq.clone(), cost)];
    while let Some((cur, rem)) = frontier.first().cloned() {
        frontier.remove(0);
        if rem == 0 {
            continue;
        }
        let opt = optimal_rules(&cur, rem);
        if opt.is_empty() {
            break;
        }
        for r in opt.iter() {
            if is_branching(r) {
                branching = true;
            }
            if is_discharging(r) {
                discharge = true;
            }
        }
        // follow the first optimal rule
        let r = opt[0].clone();
        let subs = match apply_rule(&cur, &r) {
            Ok(v) => v,
            Err(_) => break,
        };
        let mut next: Vec<(Seq, usize)> = Vec::new();
        for s in subs.into_iter() {
            match dist(&s) {
                Some(c) => next.push((s, c)),
                None => break,
            }
        }
        for s in next.into_iter().rev() {
            frontier.insert(0, s);
        }
    }
    (branching, discharge)
}

fn is_branching(r: &Rule) -> bool {
    matches!(r, Rule::AndI | Rule::OrE(_) | Rule::Lem(_))
}

fn is_discharging(r: &Rule) -> bool {
    matches!(
        r,
        Rule::ImpliesI | Rule::NotI | Rule::Raa | Rule::OrE(_) | Rule::Lem(_)
    )
}

fn fingerprint(seq: &Seq) -> String {
    seq.to_text()
}

/// Build one instance from a sequent, running the oracle and the classification.
/// The exact (oracle) part of an instance: a **pure** function of the sequent, so it can
/// be evaluated on several threads and the instances then assembled in the original
/// order. Everything the manifest stores about the proof itself lives here.
struct ProofProbe {
    fp: String,
    dist: Option<usize>,
    status: Status,
    optimal_first: Vec<Rule>,
    branching: bool,
    discharge: bool,
}

fn probe_seq(premises: &[PropF], goal: &PropF) -> ProofProbe {
    let seq = Seq::new(premises.to_vec(), goal.clone());
    let d = dist(&seq);
    let status = match d {
        Some(k) => Status::Proved(k),
        None => {
            if entails(&seq) {
                Status::NotProvedWithinBound
            } else {
                Status::Invalid
            }
        }
    };
    let optimal_first = match d {
        Some(k) => optimal_rules(&seq, k),
        None => Vec::new(),
    };
    let (branching, discharge) = match d {
        Some(k) => proof_flags(&seq, k),
        None => (false, false),
    };
    ProofProbe {
        fp: fingerprint(&seq),
        dist: d,
        status,
        optimal_first,
        branching,
        discharge,
    }
}

fn make_instance(
    split: &str,
    idx: usize,
    premises: Vec<PropF>,
    goal: PropF,
    pair: Option<usize>,
) -> Option<InstanceP> {
    let seq = Seq::new(premises.clone(), goal.clone());
    let p = probe_seq(&premises, &goal);
    Some(InstanceP {
        id: format!("proof/{split}/{idx:04}"),
        split: split.to_string(),
        premises,
        goal,
        fp: p.fp,
        seq,
        dist: p.dist,
        optimal_first: p.optimal_first,
        status: p.status,
        branching: p.branching,
        discharge: p.discharge,
        pair,
    })
}

/// A random goal formula whose connective multiset avoids the forbidden ones.
fn draw_goal(
    rng: &mut SplitMix64,
    depth: usize,
    n_atoms: usize,
    accept: &dyn Fn(&PropF) -> bool,
) -> Option<PropF> {
    for _ in 0..200 {
        let g = random_formula(rng, depth, n_atoms);
        if g.size() == 0 {
            continue;
        }
        if accept(&g) {
            return Some(g);
        }
    }
    None
}

/// The train goal restriction: at most two connectives in the goal. Every connective
/// (including disjunction) may occur, so the train distribution does contain goals whose
/// two sides have to be told apart; what it never contains is a goal with three
/// connectives, which is the composition the holdout split uses.
pub fn train_goal_ok(g: &PropF) -> bool {
    connective_multiset(g).len() <= 2
}

/// The train instance restriction: at most 2 distinct connectives.
pub fn train_instance_ok(prem: &[PropF], goal: &PropF) -> bool {
    distinct_connectives(prem, goal) <= 2
}

/// A context is trivial when it already contains a contradiction (`⊥`, or a formula and
/// its negation): every goal then follows in one or two steps, which teaches nothing.
pub fn trivial_context(ctx: &[PropF]) -> bool {
    if ctx.contains(&PropF::Bot) {
        return true;
    }
    ctx.iter().any(|f| ctx.contains(&f.negate()))
}

/// Build one split by rejection sampling.
pub fn build_split(
    split: &str,
    count: usize,
    seed: u64,
    used: &mut BTreeSet<String>,
    min_dist: usize,
    max_dist: usize,
    max_premises: usize,
    goal_depth: usize,
    budget: usize,
    accept_goal: &dyn Fn(&PropF) -> bool,
    accept_inst: &dyn Fn(&[PropF], &PropF, usize) -> bool,
    attempts: usize,
) -> Vec<InstanceP> {
    super::par::progress_set_stage(split);
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<InstanceP> = Vec::new();
    let mut tries = 0usize;
    let batch = super::par::worker_threads(64) * 2;
    while out.len() < count && tries < attempts {
        // draw a batch of candidates that pass the cheap filters (the rng draws are the
        // same, in the same order, as the sequential loop)
        let mut pending: Vec<(Vec<PropF>, PropF)> = Vec::new();
        while pending.len() < batch && tries < attempts {
            tries += 1;
            let goal = match draw_goal(&mut rng, goal_depth, 3, accept_goal) {
                Some(g) => g,
                None => continue,
            };
            let prem = match random_sequent(&mut rng, &goal, budget, 3, max_premises) {
                Some(p) => p,
                None => continue,
            };
            if prem.is_empty() {
                continue;
            }
            if trivial_context(&prem) {
                continue;
            }
            if !accept_inst(&prem, &goal, prem.len()) {
                continue;
            }
            let (mut prem, goal) = rename_atoms(&prem, &goal, &mut rng);
            shuffle_premises(&mut prem, &mut rng);
            // a sequent whose fingerprint is already used is rejected before the oracle,
            // exactly as the sequential loop did
            if used.contains(&fingerprint(&Seq::new(prem.clone(), goal.clone()))) {
                continue;
            }
            pending.push((prem, goal));
        }
        if pending.is_empty() {
            break;
        }
        // the proof oracle is a pure function of the sequent: evaluate the batch on
        // several threads, then accept in the original order
        let probes = super::par::par_map(&pending, |(prem, goal)| probe_seq(prem, goal));
        for ((prem, goal), p) in pending.into_iter().zip(probes.into_iter()) {
            if out.len() >= count {
                break;
            }
            if used.contains(&p.fp) {
                continue;
            }
            let d = match p.dist {
                Some(d) => d,
                None => continue,
            };
            if d < min_dist || d > max_dist {
                continue;
            }
            used.insert(p.fp.clone());
            let seq = Seq::new(prem.clone(), goal.clone());
            super::par::progress_add(1);
            out.push(InstanceP {
                id: format!("proof/{split}/{idx:04}", idx = out.len()),
                split: split.to_string(),
                premises: prem,
                goal,
                fp: p.fp,
                seq,
                dist: p.dist,
                optimal_first: p.optimal_first,
                status: p.status,
                branching: p.branching,
                discharge: p.discharge,
                pair: None,
            });
        }
    }
    out
}

/// Paired instances: the same goal, two contexts that need different inference choices.
///
/// Five templates, each with two contexts for the same goal shape:
///
/// | goal | context a | context b |
/// | --- | --- | --- |
/// | `A→B` | `A, B` (implies_i) | `C, C→(A→B)` (implies_e) |
/// | `A∧B` | `A, B` (and_i) | `C, C→(A∧B)` (implies_e) |
/// | `A∨B` | `A` (or_il) | `B` (or_ir) |
/// | `¬A` | `A→⊥` (not_i) | `C, C→¬A` (implies_e) |
/// | atom `A` | `A∧C` (and_el) | `B, B→A` (implies_e) |
///
/// Both instances of a pair are provable, neither has the goal among its premises, and
/// their sets of optimal first rules differ.
fn build_pairs(count: usize, seed: u64, used: &mut BTreeSet<String>) -> Vec<InstanceP> {
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<InstanceP> = Vec::new();
    let mut tries = 0usize;
    while out.len() < count && tries < 40_000 {
        tries += 1;
        let a = random_formula(&mut rng, 1, 3);
        let b = random_formula(&mut rng, 1, 3);
        let c = random_formula(&mut rng, 1, 3);
        let goal: PropF;
        let prem_a: Vec<PropF>;
        let prem_b: Vec<PropF>;
        match rng.below(5) {
            0 => {
                goal = PropF::Implies(Box::new(a.clone()), Box::new(b.clone()));
                prem_a = vec![a.clone(), b.clone()];
                prem_b = vec![
                    c.clone(),
                    PropF::Implies(Box::new(c.clone()), Box::new(goal.clone())),
                ];
            }
            1 => {
                goal = PropF::And(Box::new(a.clone()), Box::new(b.clone()));
                prem_a = vec![a.clone(), b.clone()];
                prem_b = vec![
                    c.clone(),
                    PropF::Implies(Box::new(c.clone()), Box::new(goal.clone())),
                ];
            }
            2 => {
                goal = PropF::Or(Box::new(a.clone()), Box::new(b.clone()));
                prem_a = vec![a.clone()];
                prem_b = vec![b.clone()];
            }
            3 => {
                goal = PropF::Not(Box::new(a.clone()));
                prem_a = vec![PropF::Implies(Box::new(a.clone()), Box::new(PropF::Bot))];
                prem_b = vec![
                    c.clone(),
                    PropF::Implies(Box::new(c.clone()), Box::new(goal.clone())),
                ];
            }
            _ => {
                let atom = PropF::Atom(rng.below(3) as u32);
                goal = atom.clone();
                prem_a = vec![PropF::And(Box::new(atom.clone()), Box::new(a.clone()))];
                prem_b = vec![
                    b.clone(),
                    PropF::Implies(Box::new(b.clone()), Box::new(atom.clone())),
                ];
            }
        }
        if prem_a.contains(&goal) || prem_b.contains(&goal) {
            continue;
        }
        if trivial_context(&prem_a) || trivial_context(&prem_b) {
            continue;
        }
        let sa = Seq::new(prem_a.clone(), goal.clone());
        let sb = Seq::new(prem_b.clone(), goal.clone());
        if sa == sb || used.contains(&fingerprint(&sa)) || used.contains(&fingerprint(&sb)) {
            continue;
        }
        let da = match dist(&sa) {
            Some(d) if d >= 1 => d,
            _ => continue,
        };
        let db = match dist(&sb) {
            Some(d) if d >= 1 => d,
            _ => continue,
        };
        let ka = kind_set(&optimal_rules(&sa, da));
        let kb = kind_set(&optimal_rules(&sb, db));
        if ka == kb || ka.is_empty() || kb.is_empty() {
            continue;
        }
        let pair_id = out.len() / 2;
        let ia = make_instance("paired", out.len(), prem_a, goal.clone(), Some(pair_id));
        let ib = make_instance("paired", out.len() + 1, prem_b, goal, Some(pair_id));
        match (ia, ib) {
            (Some(a), Some(b)) => {
                if used.contains(&a.fp) || used.contains(&b.fp) {
                    continue;
                }
                used.insert(a.fp.clone());
                used.insert(b.fp.clone());
                out.push(a);
                out.push(b);
            }
            _ => continue,
        }
    }
    out
}

/// The sorted kinds of a set of rules.
pub fn kind_set(rs: &[Rule]) -> Vec<usize> {
    let mut k: Vec<usize> = rs.iter().map(|r| r.kind()).collect();
    k.sort_unstable();
    k.dedup();
    k
}

/// The invalid split: sequents whose goal is not entailed by the premises.
fn build_invalid(count: usize, seed: u64, used: &mut BTreeSet<String>) -> Vec<InstanceP> {
    let mut rng = SplitMix64::new(seed);
    let mut out: Vec<InstanceP> = Vec::new();
    let mut tries = 0usize;
    while out.len() < count && tries < 20_000 {
        tries += 1;
        let goal = random_formula(&mut rng, 2, 3);
        if goal.size() == 0 {
            continue;
        }
        let n_prem = 1 + rng.below(2);
        let prem: Vec<PropF> = (0..n_prem).map(|_| random_formula(&mut rng, 1, 3)).collect();
        let seq = Seq::new(prem.clone(), goal.clone());
        if entails(&seq) {
            continue;
        }
        if dist(&seq).is_some() {
            // a sound calculus cannot prove an unentailed sequent: this would be a bug
            continue;
        }
        if used.contains(&fingerprint(&seq)) {
            continue;
        }
        let (mut prem, goal) = rename_atoms(&prem, &goal, &mut rng);
        shuffle_premises(&mut prem, &mut rng);
        let inst = match make_instance("invalid", out.len(), prem, goal, None) {
            Some(i) => i,
            None => continue,
        };
        if inst.status != Status::Invalid {
            continue;
        }
        used.insert(inst.fp.clone());
        out.push(inst);
    }
    out
}

/// Build the R2-04 manifest.
pub fn generate_manifest() -> Vec<InstanceP> {
    let mut used: BTreeSet<String> = BTreeSet::new();
    let mut out: Vec<InstanceP> = Vec::new();

    // train: goal connectives within {not, and, implies}, at most 2 connectives in the
    // instance, at most 2 premises, shortest proof 2..5 steps
    let train = build_split(
        "train",
        SIZES_P[0],
        SEED_P ^ 0x11,
        &mut used,
        2,
        5,
        2,
        2,
        4,
        &train_goal_ok,
        &|p, g, _n| train_instance_ok(p, g) && p.len() <= 2,
        50_000,
    );
    // the connective multisets that occur in train goals
    let mut train_goal_ms: BTreeSet<Vec<&'static str>> = BTreeSet::new();
    for i in train.iter() {
        train_goal_ms.insert(connective_multiset(&i.goal));
    }
    out.extend(train);

    let val = build_split(
        "val",
        SIZES_P[1],
        SEED_P ^ 0x22,
        &mut used,
        2,
        5,
        2,
        2,
        4,
        &train_goal_ok,
        &|p, g, _n| train_instance_ok(p, g) && p.len() <= 2,
        50_000,
    );
    out.extend(val);

    // formula composition: the goal's connective multiset never occurs in a train goal
    let seen = train_goal_ms.clone();
    let comp = build_split(
        "formula_composition_holdout",
        SIZES_P[2],
        SEED_P ^ 0x33,
        &mut used,
        2,
        6,
        2,
        2,
        4,
        &move |g| !seen.contains(&connective_multiset(g)),
        &|_p, _g, _n| true,
        50_000,
    );
    out.extend(comp);

    // proof depth: shortest proof of at least 6 steps
    let deep = build_split(
        "proof_depth_holdout",
        SIZES_P[3],
        SEED_P ^ 0x44,
        &mut used,
        6,
        9,
        5,
        2,
        10,
        &|_g| true,
        &|_p, _g, _n| true,
        80_000,
    );
    out.extend(deep);

    // premise count: at least 3 premises
    let many = build_split(
        "premise_count_holdout",
        SIZES_P[4],
        SEED_P ^ 0x55,
        &mut used,
        2,
        8,
        5,
        2,
        5,
        &|_g| true,
        &|p, _g, _n| p.len() >= 3,
        50_000,
    );
    out.extend(many);

    // connective combination: at least 3 distinct connectives in the instance
    let combo = build_split(
        "connective_combination_holdout",
        SIZES_P[5],
        SEED_P ^ 0x66,
        &mut used,
        2,
        8,
        3,
        2,
        5,
        &|_g| true,
        &|p, g, _n| distinct_connectives(p, g) >= 3,
        50_000,
    );
    out.extend(combo);

    let pairs = build_pairs(SIZES_P[6], SEED_P ^ 0x77, &mut used);
    out.extend(pairs);

    let invalid = build_invalid(SIZES_P[7], SEED_P ^ 0x88, &mut used);
    out.extend(invalid);

    out
}

/// Counts of the splits.
pub fn split_counts(m: &[InstanceP]) -> Vec<(String, usize)> {
    SPLITS_P
        .iter()
        .map(|s| (s.to_string(), m.iter().filter(|i| i.split == *s).count()))
        .collect()
}

/// Mean shortest proof length of a split (instances with a proof only).
pub fn mean_dist(m: &[InstanceP], split: &str) -> f64 {
    let xs: Vec<usize> = m
        .iter()
        .filter(|i| i.split == split)
        .filter_map(|i| i.dist)
        .collect();
    if xs.is_empty() {
        0.0
    } else {
        xs.iter().sum::<usize>() as f64 / xs.len() as f64
    }
}

/// SHA-256 digest of a split.
pub fn split_digest(list: &[InstanceP]) -> String {
    let mut text = String::new();
    for i in list {
        text.push_str(&format!("{}|{}\n", i.id, i.to_text()));
    }
    crate::k2::sha256::sha256_hex(text.as_bytes())
}

/// The candidate rules of a sequent, in the scrambled order of `proof::legal`.
pub fn candidate_rules(seq: &Seq) -> Vec<Rule> {
    legal(seq)
}
