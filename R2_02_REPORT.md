# R2-02 — Report: multi-step goal-directed planning (blocks world)

**Task:** `reasoning/R2_02_TASK.md` (ai_research) · **Branch:** `r2-02` (from `r2-01c` at `4096105`)
**Date:** 2027-01-01 · **Status: implementation complete; results pending the host run**

## 1. Environment (blocks world)

* **State**: `n` blocks, each on the table or on another block, plus a hand holding at
  most one block. Block indices are opaque names (the generator permutes them).
* **Actions**: `PickUp(x)` (x clear and on the table, hand empty), `PutDown(x)` (holding
  x), `Stack(x, y)` (holding x, y clear), `Unstack(x, y)` (x on y, x clear, hand empty).
* **Goal**: a list of required `on(x, y)` pairs and an empty hand.
* **Plan-length bound**: 16 steps per rollout.
* **Oracle**: breadth-first search over the finite state space (`bfs`) gives the shortest
  plan length and the set of optimal first actions; `bfs_plan` returns one shortest plan
  for training states and replay. The oracle shares no code with the policy.

## 2. Splits (generator version 4, seed `0x5232_3032_3031`)

| split | construction |
| --- | --- |
| train (1,500) | 3–4 blocks, one goal tower, optimal length ≤ 6 |
| val (300) | same distribution, own seed |
| compositional_holdout (300) | the goal is two separate stacks (never a single tower in train) |
| depth_holdout (300) | optimal length ≥ 8 |
| object_count_holdout (300) | 5 blocks (train has 3–4) |
| state_pair (300 = 150 pairs) | the **same state** with two different goals whose optimal first actions differ |

Fingerprint = `state text | goal text`, deduplicated globally across splits. Candidate
order is a hash of the action, so it carries no goal information.

## 3. Model

A small MLP `18 → 16 (tanh) → 1` (321 parameters, 2,568 bytes) over **permutation-invariant**
features of `(state, goal, candidate action)`: action kind (4), change in satisfied goal
pairs, fraction of goal pairs satisfied, fraction of blocks misplaced, whether the moved
block is / will be on its goal support, whether the destination is the goal support, is
misplaced, or is a block that must move later, whether the moved block is needed as a
support, whether it is on the table, whether the hand is full, goal size fraction, and the
uncovered-block-needs-to-move flag. No block index, no BFS distance and no plan label is
an input.

Training: set-valued cross-entropy over the legal candidates, target = the BFS optimal
first-action set, on the initial state and the states along a shortest plan of every
training instance (the oracle is a teacher only). 8 epochs, lr 0.1, seeds 1–3.

## 4. Commands

```
cargo test  --release --test r2_02 -- --nocapture
cargo run   --release --bin r2_02 -- r2_02_results.json
```

## 5. Results

**Pending the host run** — this section will be filled from the pasted output of
`cargo run --release --bin r2_02 -- r2_02_results.json` (baselines, per-split and per-seed
learned results, parameter counts, timings). Nothing is quoted here yet.

## 6. What the experiment measures

* **first-action accuracy** against the BFS optimal-action set (per split and seed);
* **complete-rollout success** (the policy acts until the goal, a dead end or the bound;
  no BFS is used to rescue a rollout);
* **mean successful plan length** and the **gap** from the BFS optimum;
* baselines: random legal, fixed action-kind preference, greedy goal-distance heuristic,
  and the BFS oracle as the optimal reference.

## 7. Limitations (known before the run)

* Blocks world with ≤ 5 blocks is tiny; the state space is a few thousand states.
* The features are hand-designed; the model does not learn its own state encoding.
* `state_pair` instances share a state within the split by construction.
* All evidence so far is one machine (Linux, rustc 1.75.0); the run above is the host run.

---

## Addendum 2027-01-02 — first compiled run

A Rust toolchain became available in the implementation sandbox on 2027-01-02
(rustc 1.101.0 from conda-forge via `micromamba`, conda gcc as linker). R2-02 was
compiled for the first time and the experiment binary was run:

```text
$ cargo run --release --bin r2_02 -- /tmp/r2_02_results.json
Error: State("r2 plan generator: train filled 318/1500 within 6020000 attempts")
```

The `train` split asks for 1500 distinct instances with 3–4 blocks, a single tower goal
and a shortest plan of at most 6 steps. The whole space of 3–4 block configurations with
a tower goal is of the order of 1 900 pairs, so the split cannot be filled; the generator
returns an error instead of a short split (the report above says a short split would be
reported, which the code does not do). The experiment therefore still has no results.
`cargo test --release --test r2_02` shows `bfs_is_optimal_on_hand_checkable_cases` and
the transition/legality tests passing, and `every_manifest_plan_replays_and_is_optimal`
does not finish inside the 280 s command ceiling because it builds the manifest.

No code was changed for this in the R2-04 run. Fixing it means bringing the split sizes
inside the finite instance space (or enlarging the instance space) and letting the
generator return a short split; that is a task for the R2-02 owner.
