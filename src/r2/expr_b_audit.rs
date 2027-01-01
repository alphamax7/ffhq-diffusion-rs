//! R2-01B — the generalization audit: overlap statistics, target-position statistics,
//! the bias ablation, and the fresh-seed evaluation sets.
//!
//! Everything here is read-only with respect to the R2-01B benchmark: it measures the
//! frozen manifest, the trained models and freshly generated data; it changes nothing.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::error::Result;
use crate::data::sampler::SplitMix64;

use super::expr::{self, Expr, State};
use super::expr_b::ActionB;
use super::expr_gen::{self, ExprExample};
use super::expr_gen_b::{self, TaskB, SLACK};
use super::expr_learn::encode;
use super::expr_b::target_set;
use super::expr_learn_b::{best_action_b, legal_candidates_b, step_loss_b, ModelB};

/// Unused generation seeds for the fresh evaluation sets (not the frozen manifest seed).
pub const FRESH_SEED: u64 = expr_gen::SEED ^ 0x7A7A_7A7A_7A7A_7A7A;

// ---- overlap audit --------------------------------------------------------------------

/// Overlap between a training set and a test set, at four levels.
#[derive(Clone, Debug, Default)]
pub struct Overlap {
    /// Training examples.
    pub train_n: usize,
    /// Test examples.
    pub test_n: usize,
    /// Example-level: shared example ids.
    pub shared_ids: usize,
    /// Example-level: shared canonical (commutative-normal) expressions.
    pub shared_canonical: usize,
    /// State-level: identical public state text (including opaque ids).
    pub shared_state_text: usize,
    /// Semantic level: test answers that also occur as a training answer.
    pub shared_answer: usize,
    /// Structural level: test structural fingerprints present in training.
    pub shared_structural: usize,
    /// Distinct test structural fingerprints.
    pub test_shapes: usize,
    /// Distinct training structural fingerprints.
    pub train_shapes: usize,
    /// Subtree-level: distinct subtree canonical texts in the test set.
    pub test_subtrees: usize,
    /// Subtree-level: those that also occur somewhere in a training tree.
    pub test_subtrees_seen: usize,
}

fn subtrees(e: &Expr, out: &mut Vec<String>) {
    out.push(e.canonical_text());
    match e {
        Expr::Const(_) => {}
        Expr::Neg(a) => subtrees(a, out),
        Expr::Add(a, b) | Expr::Sub(a, b) | Expr::Mul(a, b) | Expr::Div(a, b) => {
            subtrees(a, out);
            subtrees(b, out);
        }
    }
}

/// Compare a training set and a test set at example, state, structural and subtree level.
pub fn overlap_audit(train: &[ExprExample], test: &[ExprExample]) -> Overlap {
    let mut o = Overlap { train_n: train.len(), test_n: test.len(), ..Overlap::default() };
    let train_ids: BTreeSet<&String> = train.iter().map(|e| &e.id).collect();
    let train_canon: BTreeSet<&String> = train.iter().map(|e| &e.canonical_fp).collect();
    let train_text: BTreeSet<String> = train.iter().map(|e| e.state.to_text()).collect();
    let train_ans: BTreeSet<String> = train.iter().map(|e| e.answer.to_text()).collect();
    let train_shapes: BTreeSet<&String> = train.iter().map(|e| &e.structural_fp).collect();
    let mut train_subtrees: BTreeSet<String> = BTreeSet::new();
    for e in train.iter() {
        if let Ok(ex) = e.state.to_expr() {
            let mut v = Vec::new();
            subtrees(&ex, &mut v);
            for s in v {
                train_subtrees.insert(s);
            }
        }
    }
    let mut test_subtrees: BTreeSet<String> = BTreeSet::new();
    let mut test_shapes: BTreeSet<&String> = BTreeSet::new();
    for e in test.iter() {
        if train_ids.contains(&e.id) {
            o.shared_ids += 1;
        }
        if train_canon.contains(&e.canonical_fp) {
            o.shared_canonical += 1;
        }
        if train_text.contains(&e.state.to_text()) {
            o.shared_state_text += 1;
        }
        if train_ans.contains(&e.answer.to_text()) {
            o.shared_answer += 1;
        }
        if train_shapes.contains(&e.structural_fp) {
            o.shared_structural += 1;
        }
        test_shapes.insert(&e.structural_fp);
        if let Ok(ex) = e.state.to_expr() {
            let mut v = Vec::new();
            subtrees(&ex, &mut v);
            for s in v {
                test_subtrees.insert(s);
            }
        }
    }
    o.train_shapes = train_shapes.len();
    o.test_shapes = test_shapes.len();
    o.test_subtrees = test_subtrees.len();
    o.test_subtrees_seen = test_subtrees.iter().filter(|s| train_subtrees.contains(*s)).count();
    o
}

// ---- target-position and id statistics ------------------------------------------------

/// Where the target sits in the candidate order, and what the opaque ids look like.
#[derive(Clone, Debug, Default)]
pub struct PositionStats {
    /// States examined (along the reference traces).
    pub states: usize,
    /// Legal candidates over those states.
    pub candidates: usize,
    /// Target candidates over those states.
    pub targets: usize,
    /// Target candidates at position 0 of the candidate list.
    pub targets_at_first: usize,
    /// Target candidates at the last position of the candidate list.
    pub targets_at_last: usize,
    /// Sum of the normalised target positions (position / (len - 1)).
    pub normalized_position_sum: f64,
    /// Distinct target positions seen.
    pub distinct_positions: usize,
    /// Mean opaque id of a target node.
    pub mean_id_target: f64,
    /// Mean opaque id of a non-target candidate node.
    pub mean_id_nontarget: f64,
    /// States where the target has the smallest id of all legal candidates.
    pub target_has_min_id: usize,
    /// Expected fraction of targets at position 0 if the order were uniform: sum t/k.
    pub expected_first_mass: f64,
}

/// Walk the reference traces and measure the candidate position and id of the targets.
pub fn target_position_stats(examples: &[ExprExample]) -> PositionStats {
    let mut s = PositionStats::default();
    let mut positions: BTreeSet<usize> = BTreeSet::new();
    let mut id_sum_t = 0.0;
    let mut id_sum_n = 0.0;
    let mut n_t = 0usize;
    let mut n_n = 0usize;
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if matches!(a, expr::Action::Stop) {
                break;
            }
            let legal = legal_candidates_b(&cur);
            let target = target_set(&cur);
            if legal.is_empty() {
                break;
            }
            s.states += 1;
            s.candidates += legal.len();
            s.targets += target.len();
            s.expected_first_mass += target.len() as f64 / legal.len() as f64;
            let last = legal.len() - 1;
            for (i, c) in legal.iter().enumerate() {
                let is_target = target.iter().any(|t| t == c);
                let id = match *c {
                    ActionB::ReduceNode { id } | ActionB::SwapCommutativeChildren { id } => id as f64,
                    ActionB::Stop => 0.0,
                };
                if is_target {
                    if i == 0 {
                        s.targets_at_first += 1;
                    }
                    if i == last {
                        s.targets_at_last += 1;
                    }
                    positions.insert(i);
                    if last > 0 {
                        s.normalized_position_sum += i as f64 / last as f64;
                    }
                    id_sum_t += id;
                    n_t += 1;
                } else {
                    id_sum_n += id;
                    n_n += 1;
                }
            }
            // does the target hold the smallest id among the legal candidates?
            let min_id = legal
                .iter()
                .map(|c| match *c {
                    ActionB::ReduceNode { id } | ActionB::SwapCommutativeChildren { id } => id,
                    ActionB::Stop => u32::MAX,
                })
                .min()
                .unwrap_or(0);
            let target_ids: Vec<u32> = target
                .iter()
                .map(|c| match *c {
                    ActionB::ReduceNode { id } => id,
                    _ => u32::MAX,
                })
                .collect();
            if target_ids.iter().any(|i| *i == min_id) {
                s.target_has_min_id += 1;
            }
            let next = super::expr_b::apply_b(&cur, &to_action_b(a));
            match next {
                Ok(n) => cur = n,
                Err(_) => break,
            }
        }
    }
    s.distinct_positions = positions.len();
    s.mean_id_target = if n_t == 0 { 0.0 } else { id_sum_t / n_t as f64 };
    s.mean_id_nontarget = if n_n == 0 { 0.0 } else { id_sum_n / n_n as f64 };
    s
}

fn to_action_b(a: &expr::Action) -> ActionB {
    match *a {
        expr::Action::ReduceNode { id } => ActionB::ReduceNode { id },
        expr::Action::Stop => ActionB::Stop,
    }
}

// ---- the bias ablation ----------------------------------------------------------------

/// The action that maximises the action-kind bias alone (the encoder ignored).
pub fn bias_only_action(model: &ModelB, state: &State) -> Option<ActionB> {
    let legal = legal_candidates_b(state);
    if legal.is_empty() {
        return None;
    }
    let mut best: Option<(f64, ActionB)> = None;
    for a in legal.iter() {
        let s = match *a {
            ActionB::ReduceNode { .. } => model.bias_reduce,
            ActionB::SwapCommutativeChildren { .. } => model.bias_swap,
            ActionB::Stop => 0.0,
        };
        let better = match best {
            None => true,
            Some((bs, _)) => s > bs,
        };
        if better {
            best = Some((s, *a));
        }
    }
    best.map(|(_, a)| a)
}

/// Train only the two action-kind biases (the encoder stays at its initialisation).
pub fn train_bias_only(
    tasks: &[ExprExample],
    epochs: usize,
    lr: f64,
    seed: u64,
    d: usize,
) -> Result<ModelB> {
    let mut samples: Vec<State> = Vec::new();
    for e in tasks {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if matches!(a, expr::Action::Stop) {
                break;
            }
            if !cur.is_const_root() {
                samples.push(cur.clone());
            }
            cur = super::expr_b::apply_b(&cur, &to_action_b(a))?;
        }
    }
    let mut model = ModelB::init(d, seed);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut rng = SplitMix64::new(seed ^ 0x0B01_B01B);
    for _ in 0..epochs {
        for i in (1..order.len()).rev() {
            let j = rng.below(i + 1);
            order.swap(i, j);
        }
        for &s in order.iter() {
            let (_, _g, gb_r, gb_s) = step_loss_b(&model, &samples[s])?;
            model.bias_reduce -= lr * gb_r;
            model.bias_swap -= lr * gb_s;
        }
    }
    Ok(model)
}

/// How often the full model and the bias-only rule choose the same action.
pub fn agreement(model: &ModelB, examples: &[ExprExample]) -> (usize, usize) {
    let mut same = 0usize;
    let mut total = 0usize;
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if matches!(a, expr::Action::Stop) {
                break;
            }
            total += 1;
            if best_action_b(model, &cur) == bias_only_action(model, &cur) {
                same += 1;
            }
            match super::expr_b::apply_b(&cur, &to_action_b(a)) {
                Ok(n) => cur = n,
                Err(_) => break,
            }
        }
    }
    (same, total)
}

// ---- fresh evaluation sets ------------------------------------------------------------

/// One freshly generated evaluation set.
pub struct FreshSet {
    /// Name of the set.
    pub name: String,
    /// Tasks with their per-example budgets.
    pub tasks: Vec<TaskB>,
}

fn has_chain(e: &Expr) -> bool {
    // a mul node whose child is a div node whose child is a sub node (never in train)
    fn walk(e: &Expr, parent_mul: bool) -> bool {
        match e {
            Expr::Const(_) => false,
            Expr::Neg(a) => walk(a, false),
            Expr::Div(a, b) => {
                let sub_child = matches!(**a, Expr::Sub(_, _)) || matches!(**b, Expr::Sub(_, _));
                (parent_mul && sub_child) || walk(a, false) || walk(b, false)
            }
            Expr::Mul(a, b) => walk(a, true) || walk(b, true),
            Expr::Add(a, b) | Expr::Sub(a, b) => walk(a, false) || walk(b, false),
        }
    }
    walk(e, false)
}

/// Generate the fresh evaluation sets with previously unused seeds.
pub fn build_fresh() -> Result<Vec<FreshSet>> {
    let mut out = Vec::new();

    // 1. same distribution as train, fresh seed
    {
        let mut used = BTreeSet::new();
        let mut rng = SplitMix64::new(FRESH_SEED ^ 0x01);
        let ex = expr_gen::generate_fresh("fresh_val", 1000, 1, 3, &mut used, &mut rng, &|_| true)?;
        out.push(FreshSet {
            name: "fresh_val".to_string(),
            tasks: ex.iter().map(|e| TaskB { example: e.clone(), budget: e.operators + 1 + SLACK }).collect(),
        });
    }
    // 2. deeper than any training tree (depth 7-8)
    {
        let mut used = BTreeSet::new();
        let mut rng = SplitMix64::new(FRESH_SEED ^ 0x02);
        let ex = expr_gen::generate_fresh("fresh_depth78", 500, 7, 8, &mut used, &mut rng, &|_| true)?;
        out.push(FreshSet {
            name: "fresh_depth78".to_string(),
            tasks: ex.iter().map(|e| TaskB { example: e.clone(), budget: e.operators + 1 + SLACK }).collect(),
        });
    }
    // 3. an operator chain that never occurs in train (mul -> div -> sub)
    {
        let mut used = BTreeSet::new();
        let mut rng = SplitMix64::new(FRESH_SEED ^ 0x03);
        let ex = expr_gen::generate_fresh("fresh_combo", 500, 3, 4, &mut used, &mut rng, &has_chain)?;
        out.push(FreshSet {
            name: "fresh_combo".to_string(),
            tasks: ex.iter().map(|e| TaskB { example: e.clone(), budget: e.operators + 1 + SLACK }).collect(),
        });
    }
    // 4. shapes that are not one of the R2-01 structural-holdout templates
    {
        let m = expr_gen_b::generate_manifest_b()?;
        let templates: BTreeSet<String> = m
            .tasks
            .iter()
            .filter(|t| t.example.split == "structural_holdout")
            .map(|t| t.example.structural_fp.clone())
            .collect();
        let mut used = BTreeSet::new();
        let mut rng = SplitMix64::new(FRESH_SEED ^ 0x04);
        let ex = expr_gen::generate_fresh("fresh_shapes", 500, 3, 4, &mut used, &mut rng, &|e: &Expr| {
            !templates.contains(&e.structural_fp())
        })?;
        out.push(FreshSet {
            name: "fresh_shapes".to_string(),
            tasks: ex.iter().map(|e| TaskB { example: e.clone(), budget: e.operators + 1 + SLACK }).collect(),
        });
    }
    Ok(out)
}

/// Re-randomise the opaque node ids of a state with a fresh RNG.
pub fn rerandomize_ids(state: &State, rng: &mut SplitMix64) -> State {
    let n = state.nodes.len();
    let mut perm: Vec<u32> = (0..n as u32).collect();
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        perm.swap(i, j);
    }
    let map = |id: u32| -> u32 {
        let idx = state.nodes.iter().position(|n| n.id == id).unwrap_or(0);
        perm[idx]
    };
    let mut nodes: Vec<expr::Node> = state
        .nodes
        .iter()
        .map(|n| expr::Node { id: map(n.id), kind: n.kind.clone(), args: n.args.iter().map(|a| map(*a)).collect() })
        .collect();
    nodes.sort_by_key(|n| n.id);
    State { nodes, root: map(state.root) }
}

/// The model's action with the legal candidates shuffled by a fresh RNG.
pub fn best_action_shuffled(model: &ModelB, state: &State, rng: &mut SplitMix64) -> Option<ActionB> {
    let mut legal = legal_candidates_b(state);
    if legal.is_empty() {
        return None;
    }
    for i in (1..legal.len()).rev() {
        let j = rng.below(i + 1);
        legal.swap(i, j);
    }
    let enc = encode(&model.base, state);
    let mut best: Option<(f64, ActionB)> = None;
    for a in legal.iter() {
        let s = super::expr_learn_b::action_score(model, &enc, state, a);
        let better = match best {
            None => true,
            Some((bs, _)) => s > bs,
        };
        if better {
            best = Some((s, *a));
        }
    }
    best.map(|(_, a)| a)
}

/// Per-depth success counts of a policy on a set of tasks.
pub fn by_depth(
    tasks: &[TaskB],
    mut policy: impl FnMut(&State) -> Option<ActionB>,
) -> BTreeMap<usize, (usize, usize)> {
    let mut out: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for t in tasks {
        let o = super::expr_learn_b::rollout_b(&mut policy, &t.example, t.budget);
        let e = out.entry(t.example.depth).or_insert((0, 0));
        e.0 += 1;
        if o.success {
            e.1 += 1;
        }
    }
    out
}

/// The examples of a fresh set.
pub fn examples(set: &FreshSet) -> Vec<ExprExample> {
    set.tasks.iter().map(|t| t.example.clone()).collect()
}

/// The budgets of a fresh set.
pub fn budgets(set: &FreshSet) -> Vec<usize> {
    set.tasks.iter().map(|t| t.budget).collect()
}

/// A seeded policy that picks uniformly among the **target** actions (a random progress
/// action). Used by the audit to show what the learned policy has to learn.
pub struct RandomTarget {
    rng: SplitMix64,
}

impl RandomTarget {
    /// A random-target policy with its own seed.
    pub fn new(seed: u64) -> RandomTarget {
        RandomTarget { rng: SplitMix64::new(seed) }
    }

    /// A uniformly random target action.
    pub fn next(&mut self, state: &State) -> Option<ActionB> {
        let t = target_set(state);
        if t.is_empty() {
            return None;
        }
        Some(t[self.rng.below(t.len())])
    }
}

// ---- the bias-only investigation ------------------------------------------------------

/// What the states along the reference traces say about the target-set construction.
#[derive(Clone, Debug, Default)]
pub struct Preference {
    /// States examined (along the reference traces, non-terminal).
    pub states: usize,
    /// States with at least one legal swap candidate.
    pub states_with_swap: usize,
    /// Non-terminal states with no target action (would make a swap necessary).
    pub states_without_target: usize,
    /// States whose target set has more than one action.
    pub states_multiple_targets: usize,
    /// States whose only legal action is a swap (a swap would be forced).
    pub states_only_swap_legal: usize,
    /// Swap actions examined.
    pub swap_actions: usize,
    /// Swaps that changed the operator count (progress measure).
    pub swap_changes_progress: usize,
    /// Swaps that changed the exact value.
    pub swap_changes_value: usize,
    /// Swaps that turned a non-target action into a target action for the next state.
    pub swap_opens_new_targets: usize,
    /// States where a swap is the only action that makes progress.
    pub swap_necessary: usize,
}

/// Walk the reference traces and test the swap/reduce preference hypothesis.
pub fn preference_analysis(examples: &[ExprExample]) -> Preference {
    let mut p = Preference::default();
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if matches!(a, expr::Action::Stop) {
                break;
            }
            let legal = legal_candidates_b(&cur);
            let target = target_set(&cur);
            let swaps: Vec<ActionB> = legal
                .iter()
                .cloned()
                .filter(|c| matches!(c, ActionB::SwapCommutativeChildren { .. }))
                .collect();
            p.states += 1;
            if !swaps.is_empty() {
                p.states_with_swap += 1;
            }
            if target.is_empty() {
                p.states_without_target += 1;
            }
            if target.len() > 1 {
                p.states_multiple_targets += 1;
            }
            if swaps.len() == legal.len() {
                p.states_only_swap_legal += 1;
            }
            for sw in swaps.iter() {
                p.swap_actions += 1;
                if let Ok(next) = super::expr_b::apply_b(&cur, sw) {
                    if super::expr_b::progress(&next) != super::expr_b::progress(&cur) {
                        p.swap_changes_progress += 1;
                    }
                    if next.value().ok() != cur.value().ok() {
                        p.swap_changes_value += 1;
                    }
                    if target_set(&next).len() > target.len() {
                        p.swap_opens_new_targets += 1;
                    }
                }
            }
            if target.is_empty() && swaps.len() == legal.len() && !cur.is_const_root() {
                p.swap_necessary += 1;
            }
            match super::expr_b::apply_b(&cur, &to_action_b(a)) {
                Ok(n) => cur = n,
                Err(_) => break,
            }
        }
    }
    p
}

/// The policy that prefers a reduction: the first legal target action in candidate order,
/// otherwise `Stop`. It ignores the tree content beyond legality.
pub fn prefer_reduce(state: &State) -> Option<ActionB> {
    let t = target_set(state);
    t.into_iter().next()
}

/// States where the full model and the bias-only rule disagree, and whether both still
/// chose a target action there.
pub fn encoder_choice_diffs(model: &ModelB, examples: &[ExprExample]) -> (usize, usize, usize) {
    let mut total = 0usize;
    let mut differ = 0usize;
    let mut differ_both_targets = 0usize;
    for e in examples {
        let mut cur = e.state.clone();
        for a in e.trace.iter() {
            if matches!(a, expr::Action::Stop) {
                break;
            }
            total += 1;
            let full = best_action_b(model, &cur);
            let bias = bias_only_action(model, &cur);
            if full != bias {
                differ += 1;
                let t = target_set(&cur);
                let ft = full.map(|x| t.iter().any(|y| *y == x)).unwrap_or(false);
                let bt = bias.map(|x| t.iter().any(|y| *y == x)).unwrap_or(false);
                if ft && bt {
                    differ_both_targets += 1;
                }
            }
            match super::expr_b::apply_b(&cur, &to_action_b(a)) {
                Ok(n) => cur = n,
                Err(_) => break,
            }
        }
    }
    (total, differ, differ_both_targets)
}
