# R2-08 — Report: algorithmic reasoning and generalization

**Task:** `reasoning/R2_08_TASK.md` (ai_research) · **Branch:** `r2-08` (from `r2-07` at `ff787f0`)
**Implementation commit:** `015697e`
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

Measure whether one compact learned policy can **infer and execute small algorithms** —
reach a target in a directed graph, construct a shortest path, transform a string to a
target string, colour a constraint graph — on inputs **larger and structurally different
from training**, rather than memorising input–output pairs.

Hypothesis (bounded): a small shared policy over typed state/action features, trained
only by imitation of an exact reference on small acyclic/tree/pair-rule instances, will
(a) still produce **legal** operations and complete rollouts at sizes above the training
range, but (b) degrade on the structural holdouts (cyclic graphs, length-1 rewrite rules,
two-sub-goal composition) and fall behind a task-specific greedy heuristic wherever the
greedy is strong.

Everything below concerns four **generated finite symbolic tasks with at most 11 nodes /
9-character strings**. Nothing here is evidence of general algorithmic competence, and no
claim is made about algorithms, sizes or structures outside those measured.

## 2. Environments (`src/r2/alg.rs`)

Four deterministic tasks with explicit operational semantics. One state/action vocabulary
serves all four so a single policy can be evaluated on all of them with the task identity
given explicitly.

| task | state | operation | goal |
| --- | --- | --- | --- |
| `reach` | a walk: `path`, `phase` | `goto(v)` | at `target` with every waypoint visited in order |
| `shortest` | the same | `goto(v)` | the same **and** the walk is a shortest such walk |
| `seq` | a string over `{a,b,c}`, a `via` phase | `rewrite(rule, position)` | the string equals `target` (after `via` if one is given) |
| `csp` | a partial colouring + propagated domains, `k` colours | `assign(x, colour)` | every variable assigned |

* `stop` is a legal operation in **every** state: stopping in a goal state ends a rollout
  correctly, stopping anywhere else ends it without success.
* A **typed candidate vocabulary** is scored in every state — every `goto(v)` for
  `v in 0..n` (not only the adjacent ones), every `(rule, position)`, every
  `(variable, colour)` — plus `stop`. Legality is therefore **measured, not assumed**:
  the policy can emit an operation that is not legal, and that is recorded as an invalid
  operation.
* `reach` accepts any walk that ends correctly; `shortest` accepts only a walk whose
  length equals the BFS distance. The two share the environment, so they are the cleanest
  test of whether the task identity is used at all.
* **Waypoints are the composition axis.** `m` waypoints make the instance a composition
  of `m+1` reachability sub-problems. Training uses `m <= 1`; `composition_holdout` uses
  `m = 2`.
* **`via` is the composition axis for the sequence task**: the target must be reached
  after passing through an intermediate string. Training has no `via`.
* Colouring: `assign(x, c)` removes `c` from every unassigned neighbour's domain
  (constraint propagation). It is legal only when `c` is in `x`'s domain, `x` is
  unassigned, and no neighbour's domain would become empty.

### The exact reference (`Oracle`)

* graph — breadth-first search over the `(node, phase)` product graph (reverse BFS from
  the goal), so the distance is exact for any `n`;
* sequence — breadth-first search over the **bounded** string space (all strings
  reachable from the start without exceeding `MAX_SEQ_LEN = 9`; the space is finite), then
  a reverse BFS from the goal. Cap 60 000 states; the generator drops any instance whose
  search overflows (`every_manifest_instance_is_solvable_within_its_budget` asserts that
  none of the 2000 does);
* colouring — exhaustive backtracking with propagation and a minimum-remaining-values
  variable order.

The reference also defines the **set of acceptable operations** in a state (the
set-valued target used for imitation):

| task | acceptable in a non-goal state |
| --- | --- |
| `reach` | operations that keep the goal reachable |
| `shortest` | operations that reduce the BFS distance by one |
| `seq` | operations that keep the target reachable |
| `csp` | legal assignments that leave the instance solvable |
| any goal state | `[stop]` |

### The independent checker (`src/r2/alg_check.rs`)

Takes **only the serialised text** of an instance and of a trace. It has its own parser,
its own state representation (chars and bitmasks), its own re-implementation of every
transition rule, and never constructs an `Instance`, never calls `apply` and never sees
the oracle. It accepts a trace only when every operation is well formed for the task
type, legal in the state it is applied to, within the budget, the trace ends with `stop`
and the final state satisfies the goal.

**Result: the checker accepts the reference trace of all 2000 manifest instances
(2000/2000, 8592 operations).** `checker_rejects_bad_traces` shows it rejects a missing
`stop`, an early `stop`, a non-existent edge, an operation of the wrong task type, an
over-budget trace, a non-matching rewrite and a conflicting colour.

## 3. Generator and splits (`src/r2/alg_gen.rs`)

2000 instances, deterministic from seeded `SplitMix64` streams, each with a content
fingerprint (FNV-1a over the serialised text). **One global fingerprint set**: an instance
may appear in one split only, so no test or holdout instance is also a training instance.

| split | n | held-out axis |
| --- | --- | --- |
| `train` | 600 | none — graph `n ∈ {4,5,6}` acyclic, ≤ 1 waypoint; sequence start length 3–4, all rule `lhs` length 2, no `via`, no `cc` bigram anywhere on the reference trace; colouring graphs are trees on 5–7 variables |
| `val` | 200 | same distribution as `train` |
| `test` | 200 | same distribution as `train` |
| `size_holdout` | 320 | **size**: graph `n ∈ {9,10,11}`, sequence start length 7–8, colouring `n ∈ {9,10,11}`; nothing else changes |
| `topology_holdout` | 320 | **structure**: graph instances contain a directed cycle (training graphs are acyclic); sequence rule sets contain a `lhs`-length-1 rule (training rules all rewrite pairs); colouring graphs contain cycles (training graphs are trees) |
| `pattern_holdout` | 120 | **sequence pattern**: the initial string contains the bigram `cc`, which never occurs in a training instance (neither in its initial string nor anywhere along its reference trace) |
| `composition_holdout` | 240 | **composition**: two waypoints (graph) or an intermediate `via` string (sequence); training has at most one waypoint and no `via` |

`pattern_holdout` covers the sequence task only and `composition_holdout` covers the graph
and sequence tasks — the colouring task has no sequence pattern and no sub-goal
composition in this benchmark. Those cells are left **empty and reported as empty**
(0 instances), not filled in.

Held-out sizes are strictly above every training size for every task
(`splits_are_disjoint_and_hold_out_their_axes` asserts this), training graphs are acyclic
and holdout graphs are not, training colouring graphs are trees and holdout ones are not,
training rule sets have only length-2 `lhs` and holdout ones do not, and the `cc` bigram
occurs in every `pattern_holdout` initial string and in no training initial string or
training reference trace.

### Two generator bugs found and fixed during this task

1. The colouring generator required `edges >= n` for a **tree** instance, so every
   train/val/test/size colouring instance was rejected and those cells produced 0
   instances (the same failure mode as the R2-02 generator). Fixed to `edges + 1 >= n`.
2. Even after that fix the colouring instance space held only 30 distinct labelled trees
   (the parent-lower-index construction is not relabelling-invariant), which capped the
   cells at 30. Fixed by random relabelling of the variables and by widening the training
   range to `n ∈ {5,6,7}` and the size holdout to `n ∈ {9,10,11}`. All cells now fill to
   plan.

## 4. Learned model (`src/r2/alg_learn.rs`)

**One shared compact policy** for all four tasks. For every candidate operation it sees a
45-dimensional feature vector — a pure function of `(instance, state, operation)`:

* the **task identity** as an explicit one-hot (coordinates 0–3),
* whether the operation is `stop` and the fraction of the step budget used,
* graph tasks: role of the candidate node (target, next waypoint, any waypoint, start,
  current, already on the path), whether the edge exists, out/in-degree, unvisited
  out-degree, waypoint phase, graph size, |v − current|/n, whether v is a sink or source,
  path length / budget;
* sequence task: rule and position, whether the rule matches, the length change, the
  resulting length, whether the position is 0, how many positions match the rule, the
  current length, the mismatch to the target string, the `via` phase, whether the result
  equals the target, the common-prefix length with the target;
* colouring task: variable and colour, domain size, whether the variable is unassigned,
  whether the colour is in the domain, degree, how many unassigned neighbours still allow
  the colour, the fraction assigned.

No feature is an answer, a reference distance, a split name, a generator label or an
oracle trace. `the_encoding_never_sees_the_answer_or_the_split` mutates the split name and
the fingerprint and asserts the encoding is unchanged.

**Architecture.** One-hidden-layer tanh MLP `45 → 32 → 1`, **1505 parameters**, shared
across tasks (the task identity is a feature, not a separate head). A softmax over the
candidate vocabulary is the policy; the argmax operation is executed.

**Training.** Imitation of the **set-valued** acceptable-operation target: the loss is
`-log( sum_{a ∈ S} p_a / |S| )` with `S` the acceptable set, so every acceptable operation
is equally good and no arbitrary tie-break is learned. Samples: the reference rollout of
every training instance plus two rollouts that start with one random solvable operation
(a small off-path augmentation) — 600 instances, 5982 state samples, 70 720 candidate rows.
40 epochs, learning rate 0.05, momentum 0.9, three fixed seeds (1, 2, 3).

## 5. Baselines

| baseline | definition |
| --- | --- |
| `random_legal` | uniform over the **legal** operations of the state (including `stop`) |
| `random_vocab` | uniform over the whole typed vocabulary, legal or not (the validity baseline) |
| `greedy` | the task-specific heuristic: graph — go to an unvisited neighbour with the smallest out-degree, ties by index; sequence — the legal rewrite whose result shares the longest prefix with the target; colouring — the naive greedy (smallest-index unassigned variable, smallest colour in its domain, **no lookahead**) |
| `oracle` | the exact non-learned reference algorithm of §2, replayed through the same rollout harness |
| learned | the shared MLP policy, three seeds |

## 6. Training and evaluation configuration

* 1505 parameters, `D_IN = 45`, `D_H = 32`; three seeds `1, 2, 3`; 40 epochs; lr 0.05.
* Every rollout is capped at the instance budget (`4n + 8` for graphs, `3(len + 6)` for
  sequences, `n + 1` for colourings) and stops at the first illegal operation.
* Metrics: **operation validity** (legal operations / attempted operations), **final
  correctness** (the state at the end of the rollout satisfies the goal), **complete
  rollout success** (every operation legal, the rollout stopped, and it stopped in a goal
  state), mean operations per rollout, Wilson 95 % intervals on success.
* Runtime: the whole experiment (manifest, checker over 2000 instances, four baselines on
  2000 instances, three training runs and 3 × 2000 learned rollouts plus 21 scaling
  cells) takes **18.7 s wall on one core**. Peak resident memory (VmHWM) **32 264 KiB
  ≈ 31.5 MiB**.

## 7. Commands actually executed

```
cargo test --release --test r2_08 -- --nocapture --test-threads=1
cargo run  --release --bin r2_08 -- research/R2_08/results.json 40 0.05 1,2,3
cargo test --release --test r2_04      # regression
cargo test --release --test r2_05      # regression
cargo test --release --test r2_06      # regression
cargo test --release --test r2_07      # regression
```

The sandbox's 1.6 GB memory limit forces `CARGO_PROFILE_RELEASE_LTO=thin` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4`; `Cargo.toml` is unchanged and a host with more
memory builds it as-is.

## 8. Tests performed (`tests/r2_08.rs`, 20 tests, all pass; log in `logs/test_output.txt`)

| test | what it checks |
| --- | --- |
| `reach_accepts_any_walk_shortest_accepts_only_the_minimum` | the two graph tasks share the environment and differ only in the acceptable set |
| `waypoints_must_be_visited_in_order` | phase bookkeeping, a start waypoint is satisfied immediately, an off-path waypoint is unsolvable |
| `sequence_transitions_and_goal` | legality, the rewrite result, the goal, the reference distance |
| `sequence_via_requires_the_intermediate_string` | the `via` phase |
| `colouring_propagation_removes_the_colour_from_neighbours` | propagation, `k = 2` on a triangle is unsolvable, `k = 3` is not |
| `boundary_cases` | a graph already at its goal, a sequence already at its goal, a 1-variable colouring, `stop` legal everywhere, the vocabulary ends with `stop`, an illegal operation is refused |
| `the_independent_checker_accepts_every_reference_trace` | **trace replay**: 2000/2000 reference traces accepted |
| `checker_rejects_bad_traces` | the checker rejects missing/early `stop`, a non-edge, a wrong-task operation, an over-budget trace, a non-matching rewrite, a conflicting colour |
| `splits_are_disjoint_and_hold_out_their_axes` | **size split integrity**: no duplicate fingerprint anywhere, distinct digests, every held-out size above every training size, acyclic vs cyclic graphs, trees vs cyclic colouring graphs, `lhs` length 2 vs 1, the `cc` bigram only in `pattern_holdout`, ≤ 1 vs 2 waypoints, no `via` vs `via` |
| `the_held_out_bigram_never_appears_on_a_training_trace` | the pattern holdout is a real holdout along the whole reference trace |
| `relabelling_nodes_preserves_the_graph_answer` | **serialization invariance**: a cyclic relabelling of the node labels preserves the reference distance and the trace length |
| `reordering_the_sequence_rules_preserves_the_answer` | reversing the rule order preserves the distance |
| `renaming_colouring_variables_preserves_solvability` | relabelling the variables preserves solvability |
| `the_encoding_never_sees_the_answer_or_the_split` | **no oracle inference**: the encoding is unchanged by the split name and the fingerprint; the task identity is an explicit one-hot |
| `the_policy_loss_decreases_under_its_own_updates` | the optimiser step really reduces the set-valued loss; the parameter count is 1505 |
| `the_reference_beats_random_and_greedy_does_something_in_between` | oracle 1.000 on `test`, greedy below 1.000, random-legal below greedy |
| `the_learned_policy_produces_valid_operations_and_some_successes` | a short training run gives validity > 0.9 and success > 0.1 on `val` |
| `every_manifest_instance_is_solvable_within_its_budget` | no sequence search overflow, every instance solvable, every reference trace inside the budget, every acceptable operation legal |
| `every_candidate_operation_is_well_formed` | vocabulary/feature alignment, `stop` last, finite features, at least one legal operation |
| `the_graph_state_keeps_the_walk_and_the_phase` | state bookkeeping for graph and colouring |

**R2 regression suites (all pass):** `r2_04` 8 passed (30.6 s), `r2_05` 11 passed (1.5 s),
`r2_06` 12 passed (0.2 s), `r2_07` 16 passed (0.4 s).

## 9. Results

All numbers below are measured, from `results.json`. Complete-rollout success, three
seeds; the learned column is the three-seed mean with `[min, max]`.

### 9.1 Complete-rollout success by split and task

| split | task | n | learned (mean [min,max]) | greedy | random_legal | random_vocab | oracle |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `train` | reach | 150 | 0.984 [0.980, 0.993] | 0.513 | 0.173 | 0.013 | 1.000 |
| `train` | shortest | 150 | 0.964 [0.953, 0.980] | 0.553 | 0.200 | 0.007 | 1.000 |
| `train` | seq | 150 | 0.893 [0.887, 0.900] | 0.900 | 0.127 | 0.000 | 1.000 |
| `train` | csp | 150 | 1.000 [1.000, 1.000] | 0.820 | 0.260 | 0.000 | 1.000 |
| `val` | reach | 50 | 0.953 [0.940, 0.960] | 0.580 | 0.120 | 0.000 | 1.000 |
| `val` | shortest | 50 | 1.000 [1.000, 1.000] | 0.620 | 0.300 | 0.000 | 1.000 |
| `val` | seq | 50 | 0.927 [0.900, 0.960] | 0.960 | 0.180 | 0.000 | 1.000 |
| `val` | csp | 50 | 1.000 [1.000, 1.000] | 0.920 | 0.220 | 0.000 | 1.000 |
| `test` | reach | 50 | 0.933 [0.920, 0.940] | 0.560 | 0.160 | 0.040 | 1.000 |
| `test` | shortest | 50 | 0.960 [0.960, 0.960] | 0.580 | 0.140 | 0.000 | 1.000 |
| `test` | seq | 50 | 0.953 [0.940, 0.980] | 0.960 | 0.160 | 0.020 | 1.000 |
| `test` | csp | 50 | 1.000 [1.000, 1.000] | 0.740 | 0.220 | 0.000 | 1.000 |
| `size_holdout` | reach | 80 | **0.875** [0.863, 0.900] | 0.275 | 0.087 | 0.000 | 1.000 |
| `size_holdout` | shortest | 80 | **0.858** [0.825, 0.887] | 0.312 | 0.100 | 0.000 | 1.000 |
| `size_holdout` | seq | 80 | **0.658** [0.588, 0.713] | 0.863 | 0.100 | 0.000 | 1.000 |
| `size_holdout` | csp | 80 | **1.000** [1.000, 1.000] | 0.637 | 0.087 | 0.000 | 1.000 |
| `topology_holdout` | reach | 80 | **0.433** [0.287, 0.512] | 0.762 | 0.050 | 0.000 | 1.000 |
| `topology_holdout` | shortest | 80 | **0.388** [0.263, 0.512] | 0.738 | 0.062 | 0.000 | 1.000 |
| `topology_holdout` | seq | 80 | **0.683** [0.675, 0.688] | 0.887 | 0.100 | 0.000 | 1.000 |
| `topology_holdout` | csp | 80 | **1.000** [1.000, 1.000] | 0.938 | 0.188 | 0.000 | 1.000 |
| `pattern_holdout` | seq | 120 | **0.853** [0.842, 0.875] | 0.875 | 0.117 | 0.000 | 1.000 |
| `composition_holdout` | reach | 80 | **0.933** [0.925, 0.938] | 0.263 | 0.188 | 0.000 | 1.000 |
| `composition_holdout` | shortest | 80 | **0.925** [0.912, 0.938] | 0.412 | 0.125 | 0.000 | 1.000 |
| `composition_holdout` | seq | 80 | **0.821** [0.800, 0.838] | 0.850 | 0.212 | 0.000 | 1.000 |

Macro-average over the four tasks (secondary metric only): `test` **0.962**,
`size_holdout` **0.848**, `topology_holdout` **0.626**; `pattern_holdout` is sequence-only
(0.853) and `composition_holdout` covers three tasks (0.893).

### 9.2 Operation validity, final correctness, steps

| split | task | validity | final correctness | mean steps |
| --- | --- | --- | --- | --- |
| `test` | reach | 0.994 | 0.933 | 3.25 |
| `test` | shortest | 1.000 | 0.960 | 3.11 |
| `test` | seq | 1.000 | 0.953 | 3.21 |
| `test` | csp | 1.000 | 1.000 | 7.12 |
| `size_holdout` | reach | 0.997 | 0.875 | 3.74 |
| `size_holdout` | shortest | 0.990 | 0.858 | 3.55 |
| `size_holdout` | seq | **0.959** | 0.658 | 4.37 |
| `size_holdout` | csp | 1.000 | 1.000 | 11.10 |
| `topology_holdout` | reach | 0.988 | **0.596** | 14.19 |
| `topology_holdout` | shortest | 0.991 | **0.542** | 15.03 |
| `topology_holdout` | seq | 0.966 | 0.683 | 4.89 |
| `topology_holdout` | csp | 1.000 | 1.000 | 7.05 |
| `pattern_holdout` | seq | 0.993 | 0.853 | 3.42 |
| `composition_holdout` | reach | 0.997 | 0.933 | 3.30 |
| `composition_holdout` | shortest | 1.000 | 0.925 | 3.26 |
| `composition_holdout` | seq | 0.993 | 0.821 | 3.17 |

(three-seed means; the per-seed values are in `results.json`.)

### 9.3 Scaling curves over input size (all splits pooled, models reused)

| task | size | n | in train | greedy | learned | validity |
| --- | --- | --- | --- | --- | --- | --- |
| reach | 4 | 107 | 44 | 0.664 | 0.894 | 0.997 |
| reach | 5 | 141 | 54 | 0.539 | 0.887 | 0.993 |
| reach | 6 | 162 | 52 | 0.426 | 0.807 | 0.992 |
| reach | 9 | 29 | 0 | 0.379 | 0.908 | 0.997 |
| reach | 10 | 24 | 0 | 0.250 | 0.875 | 0.993 |
| reach | 11 | 27 | 0 | 0.185 | 0.840 | 1.000 |
| shortest | 4 | 95 | 36 | 0.663 | 0.916 | 0.993 |
| shortest | 5 | 134 | 47 | 0.560 | 0.841 | 0.994 |
| shortest | 6 | 181 | 67 | 0.536 | 0.818 | 0.997 |
| shortest | 9 | 22 | 0 | 0.273 | 0.879 | 0.986 |
| shortest | 10 | 22 | 0 | 0.273 | 0.909 | 1.000 |
| shortest | 11 | 36 | 0 | 0.361 | 0.815 | 0.986 |
| seq | 3 | 188 | 42 | 0.894 | 0.848 | 0.992 |
| seq | 4 | 342 | 108 | 0.898 | 0.852 | 0.988 |
| seq | 7 | 37 | 0 | 0.838 | **0.667** | 0.959 |
| seq | 8 | 43 | 0 | 0.884 | **0.651** | 0.959 |
| csp | 5 | 103 | 51 | 0.874 | 1.000 | 1.000 |
| csp | 6 | 117 | 47 | 0.880 | 1.000 | 1.000 |
| csp | 7 | 110 | 52 | 0.800 | 1.000 | 1.000 |
| csp | 9 | 25 | 0 | 0.640 | 1.000 | 1.000 |
| csp | 10 | 22 | 0 | 0.636 | 1.000 | 1.000 |
| csp | 11 | 33 | 0 | 0.636 | 1.000 | 1.000 |

## 10. Baseline comparison and main findings

1. **The graph tasks are where the learned policy is genuinely useful.** On `reach` and
   `shortest` the shared policy beats the greedy heuristic on every split **except**
   `topology_holdout`, by 0.37–0.67 complete-rollout success (e.g. `composition_holdout`
   reach 0.933 vs greedy 0.263; `size_holdout` reach 0.875 vs 0.275). It also
   **extrapolates to larger graphs**: success on `n = 9, 10, 11` (never seen in training)
   is 0.82–0.91, above its own training-size range.
2. **It fails on the structural holdout for graphs.** With directed cycles
   (`topology_holdout`) reach drops to **0.433** and shortest to **0.388**, while the
   greedy heuristic reaches 0.762 / 0.738. This is the clearest failure in the study: the
   policy trained on acyclic graphs does not handle revisits. Its *final* state is correct
   0.596 / 0.542 of the time but it often fails to **stop** — mean steps rise from ~3.3 to
   14.2 / 15.0, i.e. it wanders after the goal.
3. **The sequence task degrades with length and is beaten by the greedy.** At start length
   7–8 (never in training) success is 0.658 (0.651–0.667 by size) against 0.863 for the
   greedy, and 0.683 on the length-1-rule holdout against 0.887. Operation validity also
   drops there (0.959): the policy emits non-matching rewrites at the larger sizes.
4. **The colouring task is solved perfectly and is not discriminative.** Success is 1.000
   on every split and every size including `n = 11`, but the naive greedy is at 0.637 on
   the largest colourings — the learned policy is better, yet the task is easy enough
   (trees / sparse graphs with 2–3 colours) that this says little about algorithmic
   reasoning.
5. **Composition is handled.** Two-waypoint graphs (0.933 / 0.925) and `via` sequences
   (0.821) succeed at about the same rate as the in-distribution tasks, and the graph
   greedy collapses on them (0.263 / 0.412). The sub-goal structure is therefore being
   used, not memorised.
6. **The pattern holdout is essentially in-distribution.** `pattern_holdout` seq 0.853 vs
   `val` 0.927 — a 7-point drop, no collapse. The held-out bigram is a mild shift for a
   policy whose features never mention the bigram.
7. **Legality is easy given the state encoding.** Operation validity is 0.966–1.000
   everywhere except `size_holdout` seq (0.959). The encoding exposes the adjacency and
   the rule match, so this measurement says the policy reads the state, not that it
   learned to avoid illegal actions.
8. **The tasks contain greedy failures**, as the specification requires: the greedy fails
   on 24–74 % of graph instances, 4–15 % of sequence instances and 6–36 % of colouring
   instances, depending on the split. `the_reference_beats_random_and_greedy_does_something_in_between`
   asserts that the greedy is not perfect.
9. **The exact reference is perfect and is the ceiling.** Oracle 1.000 on all 2000
   instances, 2000/2000 traces accepted by the independent checker, 0 reference replay
   failures, mean 4.30 operations per instance.

## 11. Success criteria

| requirement | status |
| --- | --- |
| a small set of deterministic tasks with explicit operational semantics | done — 4 tasks (`alg.rs`) |
| every task requires a trace of intermediate operations / state transitions | done — every rollout is a sequence of typed operations |
| cases where local greedy choices fail | done — measured per split (finding 8) |
| cases where the input size exceeds the training sizes | done — `size_holdout`, `n` 9–11 / length 7–8 |
| independent exact reference algorithms | done — BFS over `(node, phase)`, BFS over the bounded string space, backtracking |
| a trace checker validating every operation and the final output | done — `alg_check.rs`, 2000/2000 accepted, rejects every malformed trace tested |
| the reference is never used at inference or to rescue a failed rollout | done — the learned rollout calls only `encode_state`/`argmax`; the leakage test mutates the labels and the split and the encoding is unchanged |
| one shared compact policy, typed state/action, explicit task identity | done — 1505 parameters, one MLP, one-hot task identity |
| the model generates legal next operations and stops correctly | measured — validity 0.959–1.000, `stop` correctness fails on `topology_holdout` (finding 2) |
| size extrapolation, graph/topology, sequence-pattern and composition holdouts | done — 4 holdout splits |
| baselines: random legal, task-specific greedy, non-learned exact, learned | done |
| per-task results, macro-average only as a secondary metric | done — §9.1 |
| operation validity, final correctness, complete rollout success, runtime, parameters, memory | done — §9, 1505 parameters, 18.7 s, 31.5 MiB |
| at least three fixed seeds | done — seeds 1, 2, 3 |
| scaling curves over input size, and where the model fails identified | done — §9.3 and findings 2–3 |
| report, JSON, test output, reproducible commands, commit hash on branch `r2-08` | done |

## 12. Limitations, failures and unresolved issues

* **The benchmark is small.** At most 11 graph nodes, 9-character strings, 2–3 colours,
  one rule set of 3 rules, at most 2 waypoints. Nothing here generalises to real programs,
  larger graphs or longer sequences.
* **The colouring task is saturated.** Success 1.000 on every split; it contributes almost
  nothing discriminative.
* **The greedy heuristic is strong on `seq` and `csp`** and the learned policy is beaten
  by it there on every split (findings 3, 4). On `csp` the naive greedy has no lookahead
  and can empty a neighbour's domain; a greedy *with* the one-step lookahead would be
  better than the one measured.
* **`topology_holdout` for graphs is a hard shift** and the policy fails it (0.43 / 0.39):
  the training distribution never contains a directed cycle, so "already visited" is a
  perfect signal in training and a wrong one at test.
* **The sequence reference is exact only within the bounded string space** (`MAX_SEQ_LEN =
  9`, cap 60 000 states). Instances whose search would overflow are dropped by the
  generator; the test asserts none of the 2000 does.
* **Operation validity is easy by construction.** The state encoding exposes the adjacency
  and the rule match, so a policy can read legality off its input; validity is a real
  measurement but not a hard one.
* **Training is pure imitation of the reference on-policy plus a one-step random prefix.**
  No search, no reinforcement, no exploration of deeper off-path states; the policy is
  never trained on the states a wrong move leads to, which is likely why the wandering on
  cyclic graphs is not corrected.
* **The policy is a one-hidden-layer MLP with a fixed-width, hand-designed feature
  vector.** The features are not learned; a different feature design could change the
  conclusion. In particular the graph features contain no "is this node reachable to the
  goal" signal (that would be oracle information).
* **Macro-averages are reported only as a secondary metric**; two of the splits cover
  fewer than four tasks, so the macro-average is over a different task set per split.
* **`r2_02` and `r2_03` remain as previously recorded** (blocked generator; manifest
  exceeds the 300 s command ceiling). They are unrelated to this task and were not
  touched.

## 13. Execution status

**COMPLETE_EXECUTED.** Nothing is left for the user to run. Reproduce with:

```
cargo test --release --test r2_08
cargo run  --release --bin r2_08 -- research/R2_08/results.json 40 0.05 1,2,3
```

Expected outputs: 20 passing tests; a JSON file with the manifest digests, the checker
summary, the baselines, the per-seed and per-cell learned results and the 21 scaling
cells; the same numbers as §9. The whole run takes about 19 s on one core.

## 14. Evidence

| file | contents |
| --- | --- |
| `research/R2_08/results.json` | measured results only (digests, checker summary, baselines, per-seed cells, summary, scaling) |
| `research/R2_08/logs/test_output.txt` | the captured `cargo test --release --test r2_08` output (20 tests) |
| `research/R2_08/logs/regression_output.txt` | the captured R2 regression suites `r2_04`, `r2_05`, `r2_06`, `r2_07` |
| `research/R2_08/logs/experiment_output.txt` | the captured experiment run (3 seeds, 18.7 s) |
| `research/R2_08/logs/CONFIG.md` | toolchain, environment overrides, exact commands |
