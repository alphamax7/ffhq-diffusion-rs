//! R2-01B — the generalization audit: overlap, target-position statistics, the bias
//! ablation and the fresh-seed evaluation.
//!
//! ```text
//! cargo run --release --bin r2_01b_audit -- [out.json]
//! ```

use std::collections::BTreeSet;
use std::time::Instant;

use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::data::sampler::SplitMix64;
use ffhq_diffusion_rs::r2::expr::{Expr, State};
use ffhq_diffusion_rs::r2::expr_b::ActionB;
use ffhq_diffusion_rs::r2::expr_b_audit::{
    agreement, bias_only_action, best_action_shuffled, build_fresh, by_depth, encoder_choice_diffs,
    examples, budgets, overlap_audit, prefer_reduce, preference_analysis, rerandomize_ids,
    target_position_stats, train_bias_only, RandomTarget, FRESH_SEED,
};
use ffhq_diffusion_rs::r2::expr_gen::ExprExample;
use ffhq_diffusion_rs::r2::expr_gen_b::{
    generate_manifest_b, leakage_audit_b, split_digest_b, ManifestB, SLACK,
};
use ffhq_diffusion_rs::r2::expr_learn::D;
use ffhq_diffusion_rs::r2::expr_learn_b::{
    best_action_b, evaluate_b, heuristic_policy_b, reference_policy_b, train_b, MetricsB,
    RandomLegalB,
};

const EPOCHS: usize = 6;
const LR: f64 = 0.05;
const SEEDS: [u64; 3] = [1, 2, 3];

fn metrics_json(m: &MetricsB) -> String {
    format!(
        "{{\"examples\": {}, \"solved\": {}, \"solved_pct\": {:.2}, \"actions\": {}, \"invalid\": {}, \"budget_out\": {}, \"rejected\": {}, \"nonprogress\": {}, \"decisions\": {}, \"target_hits\": {}, \"target_accuracy\": {:.4}, \"nonprogress_fraction\": {:.4}, \"mean_steps\": {:.3}}}",
        m.examples, m.solved, m.solved_pct(), m.actions, m.invalid, m.budget_out, m.rejected,
        m.nonprogress, m.decisions, m.target_hits, m.target_accuracy(), m.nonprogress_fraction(),
        m.mean_steps()
    )
}

fn overlap_json(o: &ffhq_diffusion_rs::r2::expr_b_audit::Overlap) -> String {
    format!(
        "{{\"train_n\": {}, \"test_n\": {}, \"shared_ids\": {}, \"shared_canonical\": {}, \"shared_state_text\": {}, \"shared_answer\": {}, \"shared_structural\": {}, \"test_shapes\": {}, \"train_shapes\": {}, \"test_subtrees\": {}, \"test_subtrees_seen\": {}}}",
        o.train_n, o.test_n, o.shared_ids, o.shared_canonical, o.shared_state_text,
        o.shared_answer, o.shared_structural, o.test_shapes, o.train_shapes, o.test_subtrees,
        o.test_subtrees_seen
    )
}

fn pos_json(p: &ffhq_diffusion_rs::r2::expr_b_audit::PositionStats) -> String {
    format!(
        "{{\"states\": {}, \"candidates\": {}, \"targets\": {}, \"targets_at_first\": {}, \"targets_at_last\": {}, \"expected_first_mass\": {:.1}, \"mean_normalized_position\": {:.4}, \"distinct_positions\": {}, \"mean_id_target\": {:.2}, \"mean_id_nontarget\": {:.2}, \"target_has_min_id\": {}}}",
        p.states, p.candidates, p.targets, p.targets_at_first, p.targets_at_last,
        p.expected_first_mass,
        if p.targets == 0 { 0.0 } else { p.normalized_position_sum / p.targets as f64 },
        p.distinct_positions, p.mean_id_target, p.mean_id_nontarget, p.target_has_min_id
    )
}

fn has_heldout_pair(e: &Expr) -> bool {
    let p = e.op_pairs();
    p.contains(&(2, 4)) || p.contains(&(4, 2))
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).unwrap_or_else(|| "r2_01b_audit.json".to_string());
    ffhq_diffusion_rs::print_version();
    let t0 = Instant::now();
    let m: ManifestB = generate_manifest_b()?;

    let train: Vec<ExprExample> = m.tasks.iter().filter(|t| t.example.split == "train").map(|t| t.example.clone()).collect();
    let val: Vec<ExprExample> = m.tasks.iter().filter(|t| t.example.split == "val").map(|t| t.example.clone()).collect();
    let val_budgets: Vec<usize> = m.tasks.iter().filter(|t| t.example.split == "val").map(|t| t.budget).collect();

    // ---- 1. overlap at example, state, structural and subtree level -------------------
    println!("\n== overlap audit (train vs each split) ==");
    let mut overlap_json_parts: Vec<String> = Vec::new();
    for s in ["val", "structural_holdout", "compositional_holdout", "depth_holdout", "adversarial"] {
        let test: Vec<ExprExample> = m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.example.clone()).collect();
        let o = overlap_audit(&train, &test);
        println!(
            "  {s:<22} shared ids={} canonical={} state_text={} structural={} answer={} | subtree seen {}/{} ({:.1}%) | shapes {}/{}",
            o.shared_ids, o.shared_canonical, o.shared_state_text, o.shared_structural,
            o.shared_answer, o.test_subtrees_seen, o.test_subtrees, 100.0 * o.test_subtrees_seen as f64 / o.test_subtrees.max(1) as f64,
            o.shared_structural, o.test_shapes
        );
        overlap_json_parts.push(format!("\"{s}\": {}", overlap_json(&o)));
    }

    // ---- 2. holdout axes are genuinely unseen -----------------------------------------
    let train_with_pair = train
        .iter()
        .filter(|e| e.state.to_expr().map(|x| has_heldout_pair(&x)).unwrap_or(false))
        .count();
    let max_train_depth = train.iter().map(|e| e.depth).max().unwrap_or(0);
    let min_depth_holdout = m.tasks.iter().filter(|t| t.example.split == "depth_holdout").map(|t| t.example.depth).min().unwrap_or(0);
    let train_shapes: BTreeSet<&String> = train.iter().map(|e| &e.structural_fp).collect();
    let structural: Vec<ExprExample> = m.tasks.iter().filter(|t| t.example.split == "structural_holdout").map(|t| t.example.clone()).collect();
    let shared_shapes = structural.iter().filter(|e| train_shapes.contains(&e.structural_fp)).count();
    println!("\n== unseen-axis checks ==");
    println!("  train examples containing a sub/div adjacency (the compositional holdout pair): {train_with_pair}");
    println!("  max train depth {max_train_depth}, min depth-holdout depth {min_depth_holdout}");
    println!("  structural-holdout shapes also present in train: {shared_shapes}");

    // ---- 3. target position and opaque-id statistics -----------------------------------
    println!("\n== target position / opaque id statistics ==");
    let pos_train = target_position_stats(&train.iter().take(2000).cloned().collect::<Vec<_>>());
    let pos_val = target_position_stats(&val);
    for (name, p) in [("train(2000)", &pos_train), ("val", &pos_val)] {
        println!(
            "  {name:<12} states={} targets={} at_first={} (expected {:.1} under a uniform order) at_last={} distinct_positions={} mean_norm_pos={:.3}",
            p.states, p.targets, p.targets_at_first, p.expected_first_mass, p.targets_at_last,
            p.distinct_positions,
            if p.targets == 0 { 0.0 } else { p.normalized_position_sum / p.targets as f64 }
        );
        println!(
            "  {:<12} mean id target {:.2} vs non-target {:.2}; target holds the smallest id in {}/{} states",
            "", p.mean_id_target, p.mean_id_nontarget, p.target_has_min_id, p.states
        );
    }

    // ---- 4. checker independence (source scan) ----------------------------------------
    let src = include_str!("../r2/expr_b.rs");
    let start = src.find("pub mod check_b {").expect("check_b");
    let body = &src[start..];
    let forbidden = [
        "apply_b(", "candidates_b(", "reference_b", "heuristic_b", "target_set", "is_legal_b",
        "reduction_value_b", "progress(", "state_from_expr", "best_action", "legal_candidates",
    ];
    let hits: Vec<&str> = forbidden.iter().cloned().filter(|f| body.contains(f)).collect();
    println!("\n== checker independence ==");
    println!("  forbidden production calls found in check_b: {:?}", hits);
    println!("  check_b has its own Frac type: {}, own gcd: {}", body.contains("struct Frac"), body.contains("fn gcd"));

    // ---- 5. seeds use the same data -----------------------------------------------------
    let digests: Vec<String> = ["train", "val", "structural_holdout", "compositional_holdout", "depth_holdout", "adversarial"]
        .iter()
        .map(|s| {
            let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == *s).cloned().collect();
            format!("\"{s}\": \"{}\"", split_digest_b(&tasks))
        })
        .collect();
    println!("\n== seeds share one frozen manifest ==");
    println!("  all three seeds train on the same train split and are evaluated on the same cases: yes (the manifest digests below are constants)");
    for d in digests.iter() {
        println!("    {d}");
    }
    println!("  leakage audit: {:?}", leakage_audit_b(&m));

    // ---- 6. fresh evaluation sets -------------------------------------------------------
    let fresh = build_fresh()?;
    println!("\n== fresh evaluation sets (fresh seed {FRESH_SEED:#x}) ==");
    let mut fresh_json: Vec<String> = Vec::new();
    for set in fresh.iter() {
        let ex = examples(set);
        let o = overlap_audit(&train, &ex);
        println!(
            "  {:<16} n={:<5} depth {:?}..{:?} mean_ops={:.1} | overlap with train: canonical={} structural={} | subtree seen {:.1}%",
            set.name, ex.len(),
            ex.iter().map(|e| e.depth).min().unwrap_or(0), ex.iter().map(|e| e.depth).max().unwrap_or(0),
            ex.iter().map(|e| e.operators).sum::<usize>() as f64 / ex.len().max(1) as f64,
            o.shared_canonical, o.shared_structural,
            100.0 * o.test_subtrees_seen as f64 / o.test_subtrees.max(1) as f64
        );
        fresh_json.push(format!(
            "{{\"name\": \"{}\", \"n\": {}, \"overlap_with_train\": {}}}",
            set.name, ex.len(), overlap_json(&o)
        ));
    }

    // ---- 6b. why the bias-only rule works ---------------------------------------------
    println!("\n== preference analysis (why a constant action-kind preference solves the task) ==");
    let mut pref_json: Vec<String> = Vec::new();
    {
        let sets: Vec<(String, Vec<ExprExample>)> = {
            let mut v: Vec<(String, Vec<ExprExample>)> = Vec::new();
            for s in ["train", "val", "structural_holdout", "depth_holdout", "adversarial"] {
                let ex: Vec<ExprExample> = m.tasks.iter().filter(|t| t.example.split == s).map(|t| t.example.clone()).collect();
                v.push((s.to_string(), ex));
            }
            for set in fresh.iter() {
                v.push((set.name.clone(), examples(set)));
            }
            v
        };
        for (name, ex) in sets.iter() {
            let p = preference_analysis(ex);
            println!(
                "  {name:<22} states={:<6} with swap={:<6} ({:.1}%) no-target={} only-swap-legal={} multi-target={} | swaps={} change-progress={} change-value={} open-new-targets={} swap-necessary={}",
                p.states, p.states_with_swap,
                100.0 * p.states_with_swap as f64 / p.states.max(1) as f64,
                p.states_without_target, p.states_only_swap_legal, p.states_multiple_targets,
                p.swap_actions, p.swap_changes_progress, p.swap_changes_value,
                p.swap_opens_new_targets, p.swap_necessary
            );
            pref_json.push(format!(
                "{{\"set\": \"{name}\", \"states\": {}, \"states_with_swap\": {}, \"states_without_target\": {}, \"states_only_swap_legal\": {}, \"states_multiple_targets\": {}, \"swap_actions\": {}, \"swap_changes_progress\": {}, \"swap_changes_value\": {}, \"swap_opens_new_targets\": {}, \"swap_necessary\": {}}}",
                p.states, p.states_with_swap, p.states_without_target, p.states_only_swap_legal,
                p.states_multiple_targets, p.swap_actions, p.swap_changes_progress,
                p.swap_changes_value, p.swap_opens_new_targets, p.swap_necessary
            ));
        }
    }
    println!("\n== prefer-reduce policy (first legal target action, else Stop) ==");
    let mut prefer_json: Vec<String> = Vec::new();
    for s in ["train", "val", "structural_holdout", "compositional_holdout", "depth_holdout", "adversarial"] {
        let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == s).cloned().collect();
        let ex: Vec<ExprExample> = tasks.iter().map(|t| t.example.clone()).collect();
        let bd: Vec<usize> = tasks.iter().map(|t| t.budget).collect();
        let pm = evaluate_b(&ex, &bd, prefer_reduce);
        println!("  expr-b/{s:<22} prefer-reduce {}/{}", pm.solved, pm.examples);
        prefer_json.push(format!("\"expr-b/{s}\": {}", metrics_json(&pm)));
    }
    for set in fresh.iter() {
        let ex = examples(set);
        let bd = budgets(set);
        let pm = evaluate_b(&ex, &bd, prefer_reduce);
        println!("  {:<22} prefer-reduce {}/{}", set.name, pm.solved, pm.examples);
        prefer_json.push(format!("\"{}\": {}", set.name, metrics_json(&pm)));
    }

    // ---- 7. train the three seeds and audit the learned policy ---------------------------
    println!("\n== learned policy audit ==");
    let mut run_json: Vec<String> = Vec::new();
    for seed in SEEDS {
        let t = Instant::now();
        let (model, stats) = train_b(&train, EPOCHS, LR, seed, D)?;
        let train_seconds = t.elapsed().as_secs_f64();
        let te = Instant::now();
        let full = evaluate_b(&val, &val_budgets, |st| best_action_b(&model, st));
        let bias_only = evaluate_b(&val, &val_budgets, |st| bias_only_action(&model, st));
        let (same, total) = agreement(&model, &val);
        let (d_total, d_differ, d_both) = encoder_choice_diffs(&model, &val);
        let frozen = train_bias_only(&train, EPOCHS, LR, seed, D)?;
        let frozen_m = evaluate_b(&val, &val_budgets, |st| best_action_b(&frozen, st));
        println!(
            "  seed {seed}: full {}/{}  bias-only {}/{}  agree {same}/{total}  encoder changes the choice {d_differ}/{d_total} (both still a target: {d_both})  frozen-encoder+bias-only-train {}/{}  bias_reduce={:.3} bias_swap={:.3}",
            full.solved, full.examples, bias_only.solved, bias_only.examples,
            frozen_m.solved, frozen_m.examples, model.bias_reduce, model.bias_swap
        );
        // fresh sets
        let mut fresh_rows: Vec<String> = Vec::new();
        for set in fresh.iter() {
            let ex = examples(set);
            let bd = budgets(set);
            let r = evaluate_b(&ex, &bd, reference_policy_b);
            let h = evaluate_b(&ex, &bd, heuristic_policy_b);
            let mut rnd = RandomLegalB::new(0x5231_0000 ^ (set.name.len() as u64) ^ seed);
            let q = evaluate_b(&ex, &bd, |st| rnd.next(st));
            let l = evaluate_b(&ex, &bd, |st| best_action_b(&model, st));
            let bo = evaluate_b(&ex, &bd, |st| bias_only_action(&model, st));
            let mut rt = RandomTarget::new(0x5254_0001 ^ seed);
            let rtarget = evaluate_b(&ex, &bd, |st| rt.next(st));
            println!(
                "    {:<16} reference {}/{}  heuristic {}/{}  random-legal {}/{} ({:.1}%)  random-target {}/{}  learned {}/{} ({:.1}%)  bias-only {}/{}  | learned invalid {} nonprogress {} budget-out {}",
                set.name, r.solved, r.examples, h.solved, h.examples, q.solved, q.examples, q.solved_pct(),
                rtarget.solved, rtarget.examples,
                l.solved, l.examples, l.solved_pct(), bo.solved, bo.examples, l.invalid, l.nonprogress, l.budget_out
            );
            fresh_rows.push(format!(
                "{{\"set\": \"{}\", \"reference\": {}, \"heuristic\": {}, \"random_legal\": {}, \"random_target\": {}, \"learned\": {}, \"bias_only\": {}}}",
                set.name, metrics_json(&r), metrics_json(&h), metrics_json(&q), metrics_json(&rtarget), metrics_json(&l), metrics_json(&bo)
            ));
        }
        // randomized opaque ids and randomized candidate order on val
        let mut rng = SplitMix64::new(FRESH_SEED ^ 0x11 ^ seed);
        let reval: Vec<ExprExample> = val
            .iter()
            .map(|e| {
                let mut c = e.clone();
                c.state = rerandomize_ids(&e.state, &mut rng);
                c
            })
            .collect();
        let re_ids = evaluate_b(&reval, &val_budgets, |st| best_action_b(&model, st));
        let mut rng2 = SplitMix64::new(FRESH_SEED ^ 0x22 ^ seed);
        let shuffled = evaluate_b(&val, &val_budgets, |st| best_action_shuffled(&model, st, &mut rng2));
        println!(
            "    randomized ids: {}/{}   randomized candidate order: {}/{}",
            re_ids.solved, re_ids.examples, shuffled.solved, shuffled.examples
        );
        let eval_seconds = te.elapsed().as_secs_f64();
        // per-depth breakdown of the learned policy on val
        let depth_rows: Vec<String> = {
            let tasks: Vec<_> = m.tasks.iter().filter(|t| t.example.split == "val").cloned().collect();
            let map = by_depth(&tasks, |st| best_action_b(&model, st));
            map.iter().map(|(d, (n, s))| format!("{{\"depth\": {d}, \"n\": {n}, \"solved\": {s}}}")).collect()
        };
        println!("    eval {eval_seconds:.2} s, train {train_seconds:.2} s, parameters {}", stats.parameters);
        run_json.push(format!(
            "{{\"seed\": {seed}, \"parameters\": {}, \"bytes\": {}, \"train_seconds\": {:.3}, \"eval_seconds\": {:.3}, \"val_full\": {}, \"val_bias_only\": {}, \"agreement_hits\": {same}, \"agreement_total\": {total}, \"encoder_choice_diffs\": {d_differ}, \"encoder_choice_diffs_both_targets\": {d_both}, \"frozen_encoder_val\": {}, \"bias_reduce\": {:.4}, \"bias_swap\": {:.4}, \"rerandomized_ids\": {}, \"shuffled_candidates\": {}, \"by_depth_val\": [{}], \"fresh\": [{}]}}",
            stats.parameters, model.bytes(), train_seconds, eval_seconds,
            metrics_json(&full), metrics_json(&bias_only), metrics_json(&frozen_m),
            model.bias_reduce, model.bias_swap, metrics_json(&re_ids), metrics_json(&shuffled),
            depth_rows.join(", "), fresh_rows.join(", ")
        ));
    }

    let mut json = String::from("{\n");
    json.push_str(&format!("\"fresh_seed\": {FRESH_SEED}, \"slack\": {SLACK},\n"));
    json.push_str(&format!("\"manifest_digests\": {{{}}},\n", digests.join(", ")));
    json.push_str(&format!("\"overlap\": {{{}}},\n", overlap_json_parts.join(", ")));
    json.push_str(&format!(
        "\"unseen_axes\": {{\"train_with_sub_div_adjacency\": {train_with_pair}, \"max_train_depth\": {max_train_depth}, \"min_depth_holdout_depth\": {min_depth_holdout}, \"structural_holdout_shapes_in_train\": {shared_shapes}}},\n"
    ));
    json.push_str(&format!("\"position\": {{\"train_2000\": {}, \"val\": {}}},\n", pos_json(&pos_train), pos_json(&pos_val)));
    json.push_str(&format!(
        "\"checker_independence\": {{\"forbidden_calls_found\": {}, \"has_own_frac\": {}, \"has_own_gcd\": {}}},\n",
        hits.len(), body.contains("struct Frac"), body.contains("fn gcd")
    ));
    json.push_str(&format!("\"fresh_sets\": [{}],\n", fresh_json.join(", ")));
    json.push_str(&format!("\"preference\": [{}],\n", pref_json.join(", ")));
    json.push_str(&format!("\"prefer_reduce\": {{{}}},\n", prefer_json.join(", ")));
    json.push_str(&format!("\"runs\": [{}],\n", run_json.join(", ")));
    json.push_str(&format!("\"total_seconds\": {:.3}\n", t0.elapsed().as_secs_f64()));
    json.push_str("}\n");
    std::fs::write(&out_path, &json)
        .map_err(|e| ffhq_diffusion_rs::core::error::Error::Io(format!("{out_path}: {e}")))?;
    println!("\nresults written to {out_path}");
    Ok(())
}

#[allow(dead_code)]
fn _unused(_: &State, _: ActionB) {}
