# R2-01B — Implementation Plan (design note)

**Task:** `reasoning/R2_01B_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `2993a5e`)
**Review:** `reasoning/R2_01_REVIEW_AND_REDESIGN.md` (ai_research `e8b8219`)
**Parent implementation:** R2-01, branch `r2-00` (head before this work `9e99952`)
**Date:** 2027-01-01

## Phase 0 — preserved, not changed

The R2-01 artifacts (`R2_01_REPORT.md`, `R2_01_IMPLEMENTATION_PLAN.md`, `r2_01_results.json`,
`R2_01_TEST_OUTPUT.txt`, `src/r2/expr.rs`, `src/r2/expr_gen.rs`) are kept as historical
evidence. The only change inside `expr_learn.rs` is a refactor that exposes the shared
backward pass (`backward_dscores`, `node_score`, `head_activation`, `zero_grads`, `sgd`);
R2-01's 15 tests still pass unchanged. The R2-01 saturation finding is confirmed:
every legal R2-01 candidate is a valid target.

## The task, stated before coding

**State and semantics.** The R2-01 state and exact evaluator are reused unchanged: a tree
of `Const | Neg | Add | Sub | Mul | Div` nodes with opaque ids, exact reduced rationals,
division by zero and overflow rejected.

**Actions (schema version 2, `expr_b::SCHEMA_VERSION_B`).**

| action | legality | effect | progress |
| --- | --- | --- | --- |
| `ReduceNode(id)` | `id` is an operator whose immediate children are constants and the operation is defined (a zero divisor is illegal) | replaces that node by the constant, drops its children | **−1 operator** |
| `SwapCommutativeChildren(id)` | `id` is an `Add` or `Mul` node with two children | swaps the two children | 0 |
| `Stop` | the root is a constant | none | terminal |

**Progress measure.** The number of operator nodes of the tree (`expr_b::progress`).

**Goal.** A constant root followed by `Stop`.

**Set-valued target.** At a non-terminal state `T(s)` = every legal action that strictly
decreases the progress measure (all legal `ReduceNode` actions); at a constant root
`T(s) = {Stop}`. A swap is never in `T(s)`. No reduction order is privileged.

**Budget.** `budget = operators + 1 + SLACK`, `SLACK = 1`: the reference trace needs
exactly `operators + 1` actions, so a policy can afford one non-progressing action before
the budget runs out. Chosen on train/val design data only: with slack 1 random legal solves
29.9 % of train and 26.4 % of val, while the reference and heuristic solve 100 % (slack 0:
15.4 % / 15.5 %; slack 2: 41.9 % / 38.7 %). The value is frozen before any held-out
evaluation.

**Why it is not saturated.** The legal set now contains actions that are valid but not in
the target set (swaps). The set-valued loss `-log sum_{a in T(s)} p(a)` is strictly positive
whenever the policy gives mass to swaps (0.62 at initialisation on the training states), and
a policy that wastes budget on swaps fails to reach `Stop` in time — random legal loses
74 % of val tasks.

**Hand-worked example.** State `(add@7 (const@2 1) (add@5 (const@4 2) (const@1 3)))`
(1 + (2 + 3), 3 operators, budget 5):

* `SwapCommutativeChildren { id: 5 }` → `(add (const 1) (add (const 3) (const 2)))` — the
  exact value stays 6, the operator count stays 3: a **valid but non-progressing** action.
  Repeating it forever never reaches the goal; two swaps already exceed the budget of 5.
* `ReduceNode { id: 5 }` → `(add (const 1) (const 5))` — value 6, operator count 2: a
  **progress action** and a member of `T(s)`. `ReduceNode { id: 7 }` is not legal yet
  (its right child is not a constant).

## Modules

| file | contents |
| --- | --- |
| `src/r2/expr_b.rs` | `ActionB`, legality, executor, progress measure, `target_set`, reference (post-order, left first) and independent heuristic (deepest, rightmost) policies, scrambled candidate order, and `check_b` — the independent checker (own `i128` fractions, own traversal, own legality, own successor reconstruction, own operator count) |
| `src/r2/expr_gen_b.rs` | generator version 2: the R2-01 manifest filtered to tasks with a swap opportunity, per-example budgets, digests, leakage audit |
| `src/r2/expr_learn_b.rs` | the scorer (R2-01 tree encoder + one bias per action kind), set-valued loss and gradient, training, rollouts, metrics |
| `src/bin/r2_01b.rs` | the run: manifest, digests, audit, baselines, three learned seeds, JSON |
| `tests/r2_01b.rs` | 11 tests for the R2-01B gates |

## Model

The R2-01 tree encoder (width 12: bottom-up child-sum embedding, top-down context pass,
scoring head) plus two learned scalars: `score(node, reduce) = head(node) + bias_reduce`,
`score(node, swap) = head(node) + bias_swap`. 3,110 parameters (24,880 bytes). The action
kind matters because one `Add`/`Mul` node with two constant children is both reducible and
swappable. Training: set-valued loss over the enumerated legal candidates, online SGD,
6 epochs at lr 0.05, deterministic shuffle, seeds 1–3. Gradients are hand-written and
checked against finite differences.

## Resource budget

CPU only, single thread, no network. Measured: manifest 0.3 s, baselines about 2 s, each
learned run 3.9–4.1 s train + 1.25 s evaluate, whole run about 20 s, peak RSS about 60 MiB.

## Test map

| gate | test |
| --- | --- |
| semantics | `swap_semantics_preserve_value_and_operator_count`, `target_set_is_all_progress_actions_and_never_a_swap` |
| checker | `checker_b_accepts_both_orders_and_valid_swaps`, `checker_b_rejects_corrupted_traces`, `checker_b_is_independent_of_executor_policies_and_targets` |
| invariance | `opaque_ids_and_candidate_order_do_not_encode_the_target`, `model_inputs_exclude_answer_and_trace` |
| dataset | `manifest_b_is_deterministic_leak_free_and_budgeted` |
| learning | `setvalued_loss_is_nonzero_with_a_gradient_on_a_mixed_state`, `gradients_b_match_finite_differences`, `discriminability_gate_random_is_worse_and_learned_beats_it` |
