//! R2-01B — audit tests: overlap, unseen axes, target position, the swap-necessity
//! analysis and the encoder-contribution ablation.

use std::sync::OnceLock;

use ffhq_diffusion_rs::r2::expr::Expr;
use ffhq_diffusion_rs::r2::expr_b_audit::{
    bias_only_action, build_fresh, encoder_choice_diffs, examples, budgets, overlap_audit,
    prefer_reduce, preference_analysis, target_position_stats, train_bias_only,
};
use ffhq_diffusion_rs::r2::expr_gen::ExprExample;
use ffhq_diffusion_rs::r2::expr_gen_b::{generate_manifest_b, ManifestB};
use ffhq_diffusion_rs::r2::expr_learn::D;
use ffhq_diffusion_rs::r2::expr_learn_b::{best_action_b, evaluate_b, train_b};

fn manifest() -> &'static ManifestB {
    static M: OnceLock<ManifestB> = OnceLock::new();
    M.get_or_init(|| generate_manifest_b().expect("manifest"))
}

fn split_examples(m: &ManifestB, s: &str) -> Vec<ExprExample> {
    m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.example.clone()).collect()
}

fn split_budgets(m: &ManifestB, s: &str) -> Vec<usize> {
    m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.budget).collect()
}

#[test]
fn no_state_requires_a_swap() {
    let m = manifest();
    let val = split_examples(m, "val");
    let p = preference_analysis(&val);
    assert!(p.states > 0);
    assert_eq!(p.states_without_target, 0, "every non-terminal state has a progress action");
    assert_eq!(p.states_only_swap_legal, 0, "no state forces a swap");
    assert_eq!(p.swap_necessary, 0, "a swap is never necessary");
    assert_eq!(p.swap_changes_progress, 0, "a swap never changes the progress measure");
    assert_eq!(p.swap_changes_value, 0, "a swap never changes the value");
    assert_eq!(p.swap_opens_new_targets, 0, "a swap never opens a target that did not exist");
    assert!(p.states_with_swap > 0, "swap candidates do occur");
    assert!(p.swap_actions > 0);
}

#[test]
fn prefer_reduce_solves_the_frozen_splits() {
    let m = manifest();
    for s in ["val", "structural_holdout", "compositional_holdout", "depth_holdout", "adversarial"] {
        let ex = split_examples(m, s);
        let bd = split_budgets(m, s);
        let pm = evaluate_b(&ex, &bd, prefer_reduce);
        assert_eq!(pm.solved, pm.examples, "prefer-reduce must solve every {s} task");
        assert_eq!(pm.invalid, 0);
    }
}

#[test]
fn bias_only_and_frozen_encoder_match_the_full_model() {
    let m = manifest();
    let train: Vec<ExprExample> = split_examples(m, "train").into_iter().take(1200).collect();
    let val: Vec<ExprExample> = split_examples(m, "val").into_iter().take(200).collect();
    let bd: Vec<usize> = split_budgets(m, "val").into_iter().take(200).collect();

    let (model, _) = train_b(&train, 3, 0.05, 1, D).expect("train");
    let full = evaluate_b(&val, &bd, |st| best_action_b(&model, st));
    let bias = evaluate_b(&val, &bd, |st| bias_only_action(&model, st));
    assert_eq!(full.solved, full.examples);
    assert_eq!(bias.solved, bias.examples, "the two learned biases alone solve the task");
    assert!(model.bias_reduce > model.bias_swap, "the learned preference is reduce over swap");

    // a model whose encoder stays at its initialisation also solves the task
    let frozen = train_bias_only(&train, 3, 0.05, 1, D).expect("bias only");
    let fm = evaluate_b(&val, &bd, |st| best_action_b(&frozen, st));
    assert_eq!(fm.solved, fm.examples);

    // where the encoder changes the choice, both choices are still targets
    let (total, differ, both) = encoder_choice_diffs(&model, &val);
    assert!(total > 0);
    assert_eq!(differ, both, "the encoder only ever swaps one target for another target");
}

#[test]
fn overlap_audit_finds_no_leakage_on_the_holdout_axes() {
    let m = manifest();
    let train = split_examples(m, "train");
    for s in ["structural_holdout", "compositional_holdout", "depth_holdout"] {
        let test = split_examples(m, s);
        let o = overlap_audit(&train, &test);
        assert_eq!(o.shared_ids, 0, "{s}: shared ids");
        assert_eq!(o.shared_canonical, 0, "{s}: shared canonical expressions");
        assert_eq!(o.shared_state_text, 0, "{s}: shared state text");
        assert_eq!(o.shared_structural, 0, "{s}: shared structural fingerprints");
    }
    // the compositional holdout pair never occurs in train
    let pair = |e: &Expr| e.op_pairs().contains(&(2, 4)) || e.op_pairs().contains(&(4, 2));
    let n = train.iter().filter(|e| e.state.to_expr().map(|x| pair(&x)).unwrap_or(false)).count();
    assert_eq!(n, 0, "train must not contain a sub/div adjacency");
    // depth holdout is strictly deeper
    let max_train = train.iter().map(|e| e.depth).max().unwrap();
    let min_depth = split_examples(m, "depth_holdout").iter().map(|e| e.depth).min().unwrap();
    assert!(min_depth > max_train);
}

#[test]
fn target_position_and_ids_do_not_encode_the_target() {
    let m = manifest();
    let val = split_examples(m, "val");
    let p = target_position_stats(&val);
    assert!(p.states > 0);
    let mean_norm = p.normalized_position_sum / p.targets as f64;
    assert!(mean_norm > 0.4 && mean_norm < 0.6, "mean normalised target position {mean_norm} is near uniform");
    // the opaque id of a target is not systematically smaller than a non-target's
    assert!((p.mean_id_target - p.mean_id_nontarget).abs() < 0.5);
    // the observed number of first-position targets is close to the uniform expectation
    let ratio = p.targets_at_first as f64 / p.expected_first_mass;
    assert!(ratio > 0.75 && ratio < 1.1, "first-position targets ratio {ratio}");
}

#[test]
fn fresh_sets_are_unseen_and_deeper() {
    let m = manifest();
    let train = split_examples(m, "train");
    let max_train_depth = train.iter().map(|e| e.depth).max().unwrap();
    let fresh = build_fresh().expect("fresh sets");
    assert_eq!(fresh.len(), 4);
    for set in fresh.iter() {
        let ex = examples(set);
        assert!(!ex.is_empty());
        let o = overlap_audit(&train, &ex);
        assert_eq!(o.shared_ids, 0, "{}: shared ids", set.name);
        if set.name == "fresh_depth78" || set.name == "fresh_combo" {
            assert_eq!(o.shared_canonical, 0, "{}: canonical overlap with train", set.name);
            assert_eq!(o.shared_structural, 0, "{}: structural overlap with train", set.name);
        }
        if set.name == "fresh_depth78" {
            assert!(ex.iter().all(|e| e.depth > max_train_depth));
        }
        // every fresh task has a budget that fits the reference trace
        for (i, e) in ex.iter().enumerate() {
            assert!(budgets(set)[i] >= e.trace.len());
        }
    }
}
