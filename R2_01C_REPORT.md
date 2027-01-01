# R2-01C — Report: state-dependent constrained expression reduction

**Task:** `reasoning/R2_01C_TASK.md` (ai_research) · **Branch:** `r2-01c` (from `r2-01b` at `1cef9fe`)
**Design:** `R2_01C_DESIGN.md` · **Results:** `r2_01c_results.json` · **Output:** `R2_01C_TEST_OUTPUT.txt`
**Date:** 2027-01-01

## 1. What was built

A small deterministic environment where the useful action depends on the tree and on the
budget (schema version 3):

* state = the R2-01B expression tree + a budget `left`;
* actions = `ReduceNode(id)`, `SwapCommutativeChildren(id)`, `Stop`;
* **price** of a reduction = `op_cost(kind) · (1 + operators in the whole tree)`, with
  `op_cost` Neg 1, Add 2, Sub 3, Mul 5, Div 7; a swap costs 1; `Stop` costs 0;
* an action is legal when structurally legal **and** affordable; the price is debited;
* goal = a constant root followed by `Stop` within the budget;
* budget = `optimal_cost + slack` (slack 2; slack 0 in the budget-holdout split), where
  `optimal_cost` is the exact minimum over all reduction orders;
* set-valued target `T(s)` = legal reductions whose price plus the optimal cost of the
  successor fits in the budget left (swaps are never targets);
* the **price is not a model input** — the policy sees the tree and the legal candidates,
  so the ranking of operator kinds must come from the tree embedding.

## 2. Commands and environment

```
cargo test  --test r2_01c -- --nocapture          # 6 passed, 0 failed (4.4 s, debug)
cargo run   --release --bin r2_01c -- r2_01c_results.json
```

Linux x86_64, `rustc 1.75.0`, `cargo 1.65.0`; release build with
`CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`; whole run 25.7 s.
Provenance: Sarvam-run in the sandbox (no host run yet).

## 3. Anti-shortcut gate (measured before any training)

| # | requirement | evidence |
| --- | --- | --- |
| 1 | first legal action does not solve | `first_legal` 11.5–43.8 % across splits |
| 2 | a constant action-type preference does not solve | `prefer_reduce` 32.2–79.2 % |
| 3 | random legal ≪ reference | random 15.0–59.8 % vs reference 100 % |
| 4 | ids and candidate order carry no target information | order = hash of (opaque id, kind); re-randomised ids give the same success count; first-candidate target rate matches the overall target rate (test) |
| 5 | constant-bias / bias-only learned policy not perfect | bias-only 32.2–79.2 % |
| 6 | correct decisions vary across states | target depends on the operator kinds of the reducible nodes and on the budget left |
| 7 | a locally attractive action is inferior | a swap costs 1 and never helps; the greedy min-price heuristic is still not exact (92.5–99.0 %) |
| 8 | state/tree information is necessary | the price is not an input; only the tree embedding ranks the operator kinds |

**Gate result: PASS.**

## 4. Dataset (generator version 3, seed `0x5232_3031_4331`)

| split | n | mean optimal cost | slack | digest (SHA-256) |
| --- | ---: | ---: | ---: | --- |
| train | 2,000 | 39.92 | 2 | `e4bf0223f88be3ed2cda5671452e40506f53ad6f9ef704b65733cd446188c546` |
| val | 400 | 36.15 | 2 | `471789279835e7f6234304f141522c0eaf2508d4bcc8c8d98921edb6f9ce6640` |
| structural_holdout | 400 | 95.82 | 2 | `9ae2ce2047742ff25b11ad22463473578c6808484e790663f36584040fa6f6de` |
| compositional_holdout | 400 | 87.99 | 2 | `41204df01c914836304baa7570ebe64132771e88e95b471a1e273698b7dd049b` |
| depth_holdout | 400 | 95.60 | 2 | `d544d8cb52ca708da8aca56d0f9f65c093199f423b2f15ff2ab9312cd37fc95e` |
| budget_holdout | 400 | 35.32 | 0 | `e511cccdb4427f6fc93439fbbe8c3f4679afc2b4accbc2533f398c4509fb84c1` |
| adversarial | 400 | 97.10 | 2 | `009505ad36901c5aa69fd0f256b448b7fca3c25abdc05952a72340d54669b4f8` |

Structural holdout = shapes absent from train; compositional holdout = a `sub`/`div`
adjacency never present in train; depth holdout = depth 5–6; budget holdout = the val
distribution with slack 0 (the exact optimum required). Deterministic regeneration is
tested (`manifest_c_is_deterministic_and_budgeted`).

## 5. Results (success %, per split; budget = optimal + slack)

| split | reference | greedy | first-legal | prefer-reduce | random legal | **encoder (3 seeds)** | bias-only | paired diff |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train (2,000) | 100.0 | 97.3 | 36.0 | 73.7 | 52.5 | **100.0 / 100.0 / 100.0** | 73.7 | +26.3 |
| val (400) | 100.0 | 99.0 | 43.8 | 79.2 | 59.8 | **100.0 / 100.0 / 100.0** | 79.2 | +20.8 |
| structural_holdout (400) | 100.0 | 92.5 | 13.0 | 37.2 | 18.0 | **98.8 / 99.2 / 99.0** | 37.2 | +61.5 / +62.0 / +61.8 |
| compositional_holdout (400) | 100.0 | 94.0 | 24.0 | 40.2 | 28.0 | **100.0 / 100.0 / 100.0** | 40.2 | +59.8 |
| depth_holdout (400) | 100.0 | 95.8 | 19.5 | 55.2 | 33.5 | **97.0 / 97.8 / 96.2** | 55.2 | +41.8 / +42.5 / +41.0 |
| budget_holdout (400) | 100.0 | 93.2 | 41.8 | 68.2 | 42.8 | **99.2 / 99.0 / 99.5** | 68.2 | +31.0 / +30.8 / +31.2 |
| adversarial (400) | 100.0 | 94.2 | 11.5 | 32.2 | 15.0 | **99.2 / 99.8 / 99.8** | 32.2 | +67.0 / +67.5 / +67.5 |

Invalid actions 0, checker rejections 0, swaps 0 and budget-outs 0 for the encoder on every
split and seed (e.g. val: 400/400, 1,624 actions, target accuracy 1.000).

Model: tree encoder (R2-01) + two kind biases, **3,110 parameters (24,880 bytes)**;
6 epochs, lr 0.05, 6,665 training states; set-valued loss **0.74 → 0.0005**; train 1.7 s,
eval 0.95 s per seed. The **frozen-encoder** ablation (encoder at initialisation, only the
biases trained) reaches 79.2 % on val — the same as the bias-only policy — so the gain
comes from the encoder, not from the biases.

## 6. What the evidence does and does not establish

**Establishes (within this bounded task):** with a price that depends on the tree and the
remaining budget, a constant action-type preference, the first-legal rule, random play and
a bias-only learned policy all fail on a large fraction of tasks (12–79 % success), while a
small tree encoder trained on the set-valued target reaches 96–100 % on every split
including the structural, compositional, depth and zero-slack budget holdouts, beating
bias-only by 21–68 points on the same tasks and seeds. The encoder must have learned to
rank operator kinds (cheap before expensive) from the tree, because the price is not an
input and a kind-only bias cannot distinguish two reductions.

**Does not establish:** general reasoning. The task is a single scheduling rule — reduce the
cheapest operator kind first — with a small model and a perfect score on a bounded
generator. The greedy heuristic already reaches 92–99 %; the learned policy beats it only
slightly (it learns the same rule plus a tie-break). No claim is made beyond this task.

## 7. Limitations

1. The optimal rule is essentially greedy by operator kind; the benchmark measures whether
   a model can infer a price ordering from tree structure, not planning.
2. The price is deterministic and public (its formula), just not given as a feature.
3. Trees are capped at 8 operators so the exact planner stays cheap.
4. One run, one seed set (1–3), one machine; no host run yet.
5. The `ExprExample.trace` field still carries the R2-01 generator order; the R2-01C
   reference plan is computed by `reference_c`.

## 8. Status

Anti-shortcut gate: **PASS**. Encoder beats bias-only on every split and seed. R2-01C
awaits research review; R2-02 is not started.
