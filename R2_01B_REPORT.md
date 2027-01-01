# R2-01B — Implementation Report

**Task:** `reasoning/R2_01B_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `2993a5e`)
**Repository:** `alphamax7/ffhq-diffusion-rs`, branch `r2-00`
**Date:** 2027-01-01
**Parent:** R2-01 (`890130a`, report `R2_01_REPORT.md`), preserved unchanged as historical
evidence.

## 1. Summary

R2-01's action set had no wrong-but-legal action, so every policy scored 100 %. R2-01B adds
one semantics-preserving, non-progressing action (`SwapCommutativeChildren` on `Add`/`Mul`),
defines a progress measure (the number of operator nodes) and a finite per-example budget,
and trains the scorer on the **set-valued** target (all legal progress actions). The
benchmark is now discriminative: random legal solves **26.4 %** of validation (2.3 % of the
depth holdout) while the reference and independent heuristic solve 100 %, and the learned
policy solves **100 %** of every split on all three seeds with target-set accuracy 1.000.

## 2. Commits, toolchain, provenance

| item | value |
| --- | --- |
| R2-01B implementation | this commit (branch `r2-00`) |
| parent R2-01 head | `9e99952` |
| toolchain | `rustc 1.75.0`, `cargo 1.65.0`, Linux x86_64, CPU only |
| release build | `CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` |
| dependencies | none added |
| schema / generator | `expr_b::SCHEMA_VERSION_B = 2`, `expr_gen_b::GENERATOR_VERSION_B = 2`, `SLACK = 1` |
| provenance | Sarvam-run in this sandbox, **reproduced on the Windows release host run**: `cargo test --release --test r2_01b` 11 passed, 0 failed (1.80 s); `cargo run --release --bin r2_01b` gives the same six digests, the same baselines (random legal 233/882 val, 23/993 depth), the same learned rows (3,110 parameters, loss 0.6167/0.6227/0.6168 -> 0.0000, target accuracy 1.000, val target mass 1.0000); timings differ (train 7.7-14.9 s, eval 2.4-4.2 s) |
| resources | peak RSS 61 MiB, whole run 17.4 s, each learned seed 3.9–4.1 s train + 1.25 s eval |

## 3. Task definition (written before coding, `R2_01B_IMPLEMENTATION_PLAN.md`)

* `ReduceNode(id)` — legal when `id` is an operator whose immediate children are constants
  and the operation is defined; replaces that node by the constant. **Progress −1.**
* `SwapCommutativeChildren(id)` — legal for an `Add` or `Mul` node; swaps its children.
  Preserves the exact value; **progress 0**.
* `Stop` — legal only at a constant root.
* Progress measure: number of operator nodes. Goal: constant root + `Stop`.
* Set-valued target `T(s)`: every legal action that strictly decreases the progress measure
  (all legal reductions); `{Stop}` at a constant root. A swap is never a target.
* Budget: `operators + 1 + SLACK`, `SLACK = 1` (one non-progressing action affordable).
  Chosen on train/val design data: random legal solves 15.4 % / 15.5 % at slack 0,
  29.9 % / 26.4 % at slack 1, 41.9 % / 38.7 % at slack 2; reference and heuristic solve
  100 % at every slack. Frozen before the held-out evaluation.
* Why it is not saturated: the legal set now mixes targets and non-targets, the set-valued
  loss `-log sum_{a in T(s)} p(a)` is 0.62 at initialisation (not 0), and wasting budget on
  swaps fails the goal.

Candidate order: the `ReduceNode` and `SwapCommutativeChildren` candidates are ordered by a
hash of (opaque id, action kind), then `Stop`; the order carries no information about the
action kind or the target set.

## 4. Commands and actual output

```
cargo test --test r2_01b -- --nocapture
cargo run --release --bin r2_01b -- r2_01b_results.json
```

Tests: **11 passed; 0 failed; 0 ignored** (9.6 s, debug). R2-00 (16) and R2-01 (15) tests
still pass. Full output and the run stdout: `R2_01B_TEST_OUTPUT.txt`; results:
`r2_01b_results.json`.

## 5. Dataset (generator version 2)

The R2-01 manifest (same seed and draw order) filtered to tasks with at least one `Add`/`Mul`
node; 2,259 of the 15,000 R2-01 tasks were dropped (no swap opportunity).

| split | n | mean budget | digest (SHA-256) |
| --- | ---: | ---: | --- |
| expr-b/train | 8,277 | 6.82 | `7e585356f71e1a171e837b8f5ac6bcf8524d1c33517b19f70a5ce25ffa3c3d8b` |
| expr-b/val | 882 | 7.15 | `0d43fb7fc226773a4c08d121eb1c6daaac189ee2902fe7f3a803c7a8b14e6f76` |
| expr-b/structural_holdout | 862 | 4.66 | `24fe3eab46adc718d1d9f2495600f43ddfb83bbc3288fd31606c17567d27c4c2` |
| expr-b/compositional_holdout | 769 | 7.94 | `b0f2206953cbc7c62fbef803573f1b16ef8a778c0534be26c24299febd46a3f6` |
| expr-b/depth_holdout | 993 | 23.65 | `9e38448953d4a6f9e565e136b9f37c045f991e36c1118eb81376f0e3a3c06244` |
| expr-b/adversarial | 958 | 11.34 | `491595b83b31e8675a43d460e3fc9cbd8da0935b932aaffd5838c030974c6ee2` |

Leakage audit: all eight counters 0 (duplicate ids, canonical cross-split, canonical
duplicates, structural/compositional/depth overlap, visible answer and trace leaks).
Regeneration is deterministic (`manifest_b_is_deterministic_leak_free_and_budgeted` compares
every split digest). Histograms are in `r2_01b_results.json` (`histograms`).

## 6. Verifier independence and corruption evidence

`expr_b::check_b` has its own `i128` fractions, its own tree traversal, its own legality
rule, its own successor reconstruction and its own operator count; it never calls `apply_b`,
`candidates_b`, `is_legal_b`, `reduction_value_b`, `progress`, `target_set`, `reference_b`
or `heuristic_b` — asserted by a source scan
(`checker_b_is_independent_of_executor_policies_and_targets`).

`checker_b_rejects_corrupted_traces` feeds 12 corruptions, all rejected: unknown id, stale
id, a swap on a `Sub` node, a swap whose successor altered a constant, a corrupted reduction
value, an altered sibling, a premature `Stop`, an action after `Stop`, a trace one action
over the frozen budget, division by zero, a trace without `Stop`, and a malformed state
(duplicate id). False rejects: 0 — the checker accepted every reference, heuristic, swap
and learned trace in the run.

## 7. Baselines and the learned policy (frozen manifest, per-example budget)

| split | reference | heuristic | random legal | learned (seeds 1–3) |
| --- | ---: | ---: | ---: | ---: |
| expr-b/train (8,277) | 100 % | 100 % | 2,476 (29.9 %) | 100 % each |
| expr-b/val (882) | 100 % | 100 % | 233 (26.4 %) | 100 % each |
| expr-b/structural_holdout (862) | 100 % | 100 % | 377 (43.7 %) | 100 % each |
| expr-b/compositional_holdout (769) | 100 % | 100 % | 287 (37.3 %) | 100 % each |
| expr-b/depth_holdout (993) | 100 % | 100 % | 23 (2.3 %) | 100 % each |
| expr-b/adversarial (958) | 100 % | 100 % | 125 (13.0 %) | 100 % each |

Random legal wastes 46–51 % of its decisions on swaps and exhausts the budget on 649/882
validation tasks (970/993 depth tasks). Every policy has 0 invalid actions and 0 rejected
traces; the learned policy has 0 budget-outs and target-set accuracy 1.000 on every split
(e.g. val: 4,544/4,544 decisions, mean 6.152 steps).

Learned model: 3,110 parameters (24,880 bytes), 39,900 training states, 6 epochs, lr 0.05.

| seed | set-valued loss start → end | val loss / target mass | train s | eval s |
| ---: | --- | --- | ---: | ---: |
| 1 | 0.6167 → 0.0000 | 0.0000 / 1.0000 | 4.05 | 1.24 |
| 2 | 0.6227 → 0.0000 | 0.0000 / 1.0000 | 3.89 | 1.26 |
| 3 | 0.6168 → 0.0000 | 0.0000 / 1.0000 | 3.94 | 1.25 |

## 8. Gate table

| gate | status | evidence |
| --- | --- | --- |
| semantics | **PASS** | swap preserves the exact value and the operator count; reduction lowers it by one; target set = legal progress actions, never a swap, `{Stop}` at a constant root |
| independent checker | **PASS** | 12 corruptions rejected; source-level independence test; both reduction orders and valid swap traces accepted; 0 false rejects |
| invariance / information boundary | **PASS** | opaque-id reassignment preserves the value, the legal-candidate count and the target count; candidate order is a hash of (id, kind) and the target is not biased to the front; model scores are unchanged by a different hidden answer/trace |
| dataset | **PASS** | deterministic regeneration, digests, all-zero leakage, per-example budgets, swap opportunities present |
| set-valued learning | **PASS** | loss is 0.62 (not 0) on the training states and 0 on a target-only state; gradient checked against finite differences; loss falls to 0.0000 |
| discriminability | **PASS** | random legal 26.4 % on val (2.3 % depth) versus reference/heuristic 100 %; learned 100 % on val across all three seeds; the effect holds on the other five splits |

## 9. Limitations

1. The learned task is "separate progress actions from no-op swaps". It is a bounded
   action-selection benchmark, not a reasoning result; the model has 3,110 parameters and
   the loss reaches 0 quickly.
2. The swap is one non-progressing action of many possible ones; a task with actions of
   different *cost* (not only progress / no progress) is still open.
3. `SLACK = 1` is a design choice made on train/val; a different slack changes the random
   baseline (15 % at slack 0, 42 % at slack 2) but not the qualitative gap.
4. The R2-01B manifest is a filtered subset of the R2-01 manifest (2,259 of 15,000 tasks
   dropped), so the two share expressions; the R2-01B digests cover the budgets as well.
5. The heuristic's depth tie-break uses the larger opaque id.
6. R2-01B evidence is Sarvam-run in this sandbox (Linux, rustc 1.75.0) and reproduced on the
   Windows release host run (11 tests passed; identical digests, baselines, losses and
   accuracies; different timings).

## 10. Single next recommended action

Research review of R2-01B: the discriminability gate is met on all six splits and three
seeds, so the R2-01 corrective direction is validated; the next step (R2-02 logic, or a
cost-based extension of this task) is the research owner's decision.
