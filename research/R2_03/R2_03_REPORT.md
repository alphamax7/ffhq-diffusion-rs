# R2-03 — Report: multi-step mathematical derivation

**Task:** `reasoning/R2_03_TASK.md` (ai_research) · **Branch:** `r2-03` (from `r2-02` at `f6988e5`) · **Commit:** `e4a4f0c`
**Date:** 2027-01-01
**Status: COMPLETE_IMPLEMENTATION_ONLY — the experiment has not been executed.**

> No metric in this report is measured. The sandbox that wrote this code has no Rust
> toolchain (`cargo` / `rustc` absent; `static.rust-lang.org` and `sh.rustup.rs` are not
> reachable through the sandbox proxy), so the code below was never compiled here and
> the experiment was never run here. Everything under "what is implemented" is a design
> and code claim; everything under "what was executed" is limited to a Python prototype
> of the same rewrite system (Section 8). Section 12 gives the exact commands for the
> host.

## 1. Objective and hypothesis

R2-02 asked for action selection in a planning toy. R2-03 advances one capability:
**constructing a valid multi-step mathematical derivation** — a chain of sound algebraic
transformations from an equation to the form in which a named variable is isolated.

Hypothesis (bounded): a compact learned policy that scores candidate transformations
from structural features of (equation, candidate) can choose a first transformation that
lies on a shortest valid derivation, and can complete the derivation without search,
better than a random legal, a fixed-preference and a non-search greedy baseline, and it
generalises to held-out compositions, depths, variable renamings, longer chains and
paired states.

This is a bounded algebraic-action benchmark. It does not establish general reasoning.

## 2. Environment (`src/r2/expr_d.rs`)

**Expression language** (schema version 4): a bounded tree over the exact rationals and
variable ids — `Const(Rational)`, `Var(u32)`, `Add`, `Sub`, `Mul`, `Div`.

* `Mul` always has at least one **constant** operand; `Div` always has a **nonzero
  rational constant** divisor. This is exactly the spec's "division by nonzero
  constants"; it also makes every expression affine, so the domain is linear and no
  operation is undefined (no division by zero, no division by a variable, no product of
  two variables — each of those is rejected by `affine`, and tested).
* Domain assumptions, stated explicitly: the generator only builds expressions that
  satisfy the two structural restrictions; the checker rejects anything else.

**State** `StateD { lhs, rhs, var }` — an equation `lhs = rhs` plus the variable to solve
for. **Goal** `is_solved` — the state is exactly `Var(var) = Const(c)`. The value `c` is
not given to the policy: it is whatever the equation determines.

**Actions** (all sound, all local except the three equation-level ones):

| action | effect |
| --- | --- |
| `FoldConst` | fold a constant subexpression (`c op c`, `k*(k'*e)`, `(k*e)/k'`, `k*(e/k')`, ...) |
| `Simplify` | drop a neutral element (`+0`, `-0`, `*1`, `/1`, `0*e`, `0/k`) |
| `Expand` | distribute a constant factor/divisor over `+`/`-` |
| `Factor` | the inverse of `Expand` (distractor) |
| `Commute` | swap the children of `+` or `*` (distractor) |
| `FoldChain` | fold all constants of an additive chain into one constant term |
| `Collect` | combine two like variable terms of an additive chain |
| `MoveTerm` | move one additive term of one side across, negated |
| `Scale` | multiply both sides by a nonzero constant (folded into the term coefficients) |
| `SwapSides` | exchange the two sides (distractor) |

A candidate action is a legal action; `candidates(state)` enumerates all of them in a
deterministic structural order; `apply` is the deterministic transition and returns an
error for an inapplicable action; `is_legal` is `apply(..).is_ok()`.

## 3. Oracle and independent checker

**Oracle** (`oracle`, `optimal_actions`): breadth-first search over the exact state
space, depth limit 16, expansion cap 200 000. It returns the shortest derivation length
and the distance of every state within that depth; `optimal_actions(s)` is the **set**
of legal actions whose successor is at distance `opt - 1`. It shares no code with the
policy and never calls it. `oracle_plan` follows one optimal action at a time;
`reference(s)` is the symbolic reference planner (the first optimal action).

The optimal set is genuinely set-valued: e.g. for `2x + 6 = 10`, both "move the constant
6" and "scale by 1/2" start a shortest derivation.

**Independent checker** (`check_d`): its own `i128` fractions, its own tree traversal,
its own affine arithmetic, its own solved-form test, its own goal test; it never calls
the executor, the candidate enumerator, the policies or the oracle. A derivation is
accepted when

1. every step preserves the solution set — formally the affine difference `lhs - rhs`
   after the step is a **nonzero rational multiple** of the difference before it
   (`sound_step` / `check_derivation`), and
2. the final state is `Var(var) = Const(c)`, the variable is determined by the initial
   equation, and `c` satisfies the initial equation.

## 4. Dataset and splits (`src/r2/expr_d_gen.rs`, generator version 4, seed `0x5233_3033_3031`)

| split | size | construction |
| --- | --- | --- |
| `train` | 1000 | ≤ 9 nodes, depth ≤ 3, optimal length 3–5, variable id 0, no held-out composition |
| `val` | 250 | the train distribution, its own seed |
| `composition_holdout` | 250 | ≥ 1 operator composition that never occurs in train: `{add∘div, sub∘div, mul∘mul, mul∘div, div∘mul, div∘div}` |
| `depth_holdout` | 150 | tree depth ≥ 4 (train ≤ 3), ≤ 13 nodes |
| `rename_holdout` | 250 | variable id 5 and randomly commuted operands; otherwise the train distribution |
| `length_holdout` | 150 | optimal length ≥ 6 (train ≤ 5) |
| `state_pair` | 300 (150 pairs) | same operator skeleton, different constants, **different optimal first-action kinds** |

Fingerprint = `lhs = rhs [vN]`, deduplicated globally across splits, so no exact instance
appears in two splits. The generator is rejection-sampled against the oracle; if a split
cannot be filled within its attempt cap the manifest simply contains fewer instances
(the counts printed by the binary are the truth).

The sizes are targets, not guarantees: a split that runs out of attempts is short, and
that is reported by the run itself.

## 5. Model and baselines (`src/r2/expr_d_learn.rs`)

**Model**: MLP `30 → 24 (tanh) → 1` (30·24 + 24 + 24 + 1 = 769 parameters, 6 152 bytes).
**Features** (per candidate, all structural and invariant to the variable id, the node
ids and the candidate order): action kind one-hot (10), side, solved-after, node-count
change, whether the solve variable appears on the rhs before/after, the number of
additive terms of each side before/after, the number of variable terms on the lhs
before/after, the number of constant terms on the lhs, whether the lhs is exactly the
variable before/after, whether the lhs coefficient of the variable is 1 after, the
change in the structural proxy, the path length of the target node, whether the target
subtree contains the variable, the number of expandable nodes before/after. No oracle
distance, no plan label, no target value, no variable id.

**Training**: set-valued cross-entropy over the legal candidates, target = the BFS
optimal-action **set**, on the initial state of each training instance and every state
along one shortest derivation. 8 epochs, lr 0.1, seeds 1, 2, 3.

**Baselines**: random legal (seeded), fixed transformation preference
(`fold_const > simplify > fold_chain > collect > expand > move_term > scale > factor >
commute > swap_sides`), a non-search greedy that minimises the structural proxy
(`proxy`: terms on the wrong side, uncollected variable terms, unfoldable constants,
expandable nodes), and the BFS oracle as the optimal reference (reported as optimal by
construction, gap 0).

**Metrics** per split and seed: complete-derivation success (count and %), first-action
accuracy against the optimal set, mean successful derivation length, the gap to the
optimal length, dead ends, bound exhausted, and the number of successful derivations the
independent checker verified (a checker failure would be a bug and is counted
separately).

## 6. Files

| file | role |
| --- | --- |
| `src/r2/expr_d.rs` | expression language, state, actions, executor, BFS oracle, checker |
| `src/r2/expr_d_gen.rs` | deterministic generator, splits, fingerprints |
| `src/r2/expr_d_learn.rs` | features, MLP, set-valued training, rollouts, baselines, metrics |
| `src/bin/r2_03.rs` | experiment binary (manifest, baselines, learned runs, JSON) |
| `tests/r2_03.rs` | 9 tests (semantics, soundness, invalid operations, optimality/replay, checker independence, manifest replay, split separation, invariance, learned/baseline smoke) |

## 7. Architecture decisions

* The R2-01 expression type has no variables and R2-02 is a planning domain, so R2-03
  gets its own tree type (`ExprD`) rather than changing the R2-01 types — earlier
  evidence stays untouched.
* Actions address a node by its **path** (`Vec<u8>`) instead of an opaque node id. The
  path is structural, so no id can leak information; the spec's "randomize object
  names/IDs" is met by permuting the **variable id** per instance (split
  `rename_holdout` uses id 5 and commuted operands).
* `Scale` folds the factor into the term coefficients instead of wrapping every term in
  a multiplication: without this, every scaling costs three extra folding steps and the
  optimal derivations become bookkeeping artefacts.
* The oracle is exact BFS with a state cap; instances that exceed the cap are rejected
  by the generator rather than given an approximate label.

## 8. What was actually executed

Nothing was compiled or run in Rust. Two attempts to obtain a toolchain failed:

1. `pip download rustup` (PyPI, reachable) yields a wheel that bundles the `rustup`
   binary, but installing a toolchain requires `static.rust-lang.org`, which the sandbox
   proxy refuses (`not_allowlisted`).
2. PyPI has no `rustc` distribution (`pip index versions rustc` → no matching
   distribution); the PyPI package `cargo` is an unrelated 7 KB Python package.
   `crates.io` is reachable but does not host toolchains.

What *was* executed, in Python, as a design prototype of the same rewrite system
(`/scratch/work/proto`, not committed):

* soundness of every rule: 861 candidate transformations over 120 random equations, all
  preserving the affine difference up to a nonzero multiple (0 violations);
* optimal lengths of hand-checkable cases, used as the test expectations:
  `2x = 6` → 1, `x + 1 = 4` → 2, `2(x + 3) = 10` → 3, `2x + 4 = 10` → 3, `3x - 6 = 9` → 3,
  `(x + 1)/2 = 3` → 5, `x = 5` → 0;
* search cost: for instances of ≤ 9 nodes the BFS expands ~300–1 500 states on average
  (worst ~17 000); larger trees (17 nodes) did not finish within the cap, which is why
  the splits cap the node count.

A tree-sitter Rust parser was used to check that all new files parse without syntax
errors (no type checking is possible without `rustc`).

**No test output exists for `tests/r2_03.rs`.** The test expectations are the values
above.

## 9. Results

**None measured.** No `results.json` is committed for R2-03: the task requires actual
measured results only, and no experiment has run. The JSON will be produced by the
command in Section 12.

## 10. Success criteria

Not yet evaluated. The criteria from the task are: exact checking, multi-step learned
rollout, baselines, held-out splits and reproducible evidence. Implementation covers
all of them; the evidence (test output, JSON, numbers) is pending the host run.

## 11. Limitations and unresolved issues

1. The experiment is unexecuted; every claim about model performance is open.
2. The rewrite system is linear (no variable products) and single-variable; the goal is
   the isolated form `var = c`.
3. `Factor`, `Commute`, `SwapSides` are distractors; the oracle searches all actions
   including them, so "optimal" is optimal over the full action set — at the price of a
   larger search.
4. The oracle is exact only within its cap (200 000 expansions, depth 16); instances
   beyond it are dropped by the generator, which can bias a split towards smaller
   search trees. The drop counts are not recorded in the manifest (only the resulting
   sizes are).
5. `state_pair` pairs share a skeleton, not a state (an equation has no separate
   "state" independent of its goal).
6. Step bound: 12 derivations steps for every rollout; instances with optimal length
   above 12 would be unreachable, but the generator caps optimal length at 10.
7. All evidence would come from one machine.

## 12. Exact manual execution instructions

Requirements: a Rust toolchain (the repository pins no toolchain file; the earlier R2
runs used rustc 1.75.0), no GPU, no network, ~2 GB RAM. Everything is pure host code.

```bash
git checkout r2-03
cargo test --release --test r2_03 -- --nocapture        # R2-03 focused tests
cargo test --release --test r2_02 -- --nocapture        # R2-02 regression
cargo run  --release --bin r2_03 -- r2_03_results.json  # the experiment
```

Expected output files: `r2_03_results.json` (manifest digests, per-split baseline rows,
three learned runs with per-split rows and parameter counts) and the console log
(per-split lines). Expected runtime: manifest generation is the expensive part (a few
oracle searches per accepted instance; minutes on one core), training a few seconds per
seed.

Then: commit `r2_03_results.json`, `R2_03_TEST_OUTPUT.txt` (captured stdout of the three
commands) and replace Section 9 of this report with the measured numbers.

---

## 13. Addendum 2027-01-02 — first compiled run and the oracle repair

The implementation sandbox gained a Rust toolchain on 2027-01-02 (rustc 1.101.0 installed
from conda-forge through `micromamba`, with the conda gcc as linker). R2-03 was compiled
and run for the first time. It did **not** work.

### 13.1 Defect found and fixed

`optimal_actions` compared the successor's *forward* BFS distance with `d - 1`, where `d`
is the forward distance of the state itself. For the initial state `d = 0`, so the
function returned the empty set for every root state, `oracle_plan` therefore returned
`None`, and the generator's `try_accept` rejected every candidate. `tests/r2_03.rs:175`
(`assert!(!first.is_empty())`) failed.

The forward distance from the root cannot answer "is this action on a shortest
derivation": that needs the **remaining** distance. The repair adds a `rem` map to
`Oracle`, computed by a reverse breadth-first search inside the explored ball (the ball
of radius `opt` is closed under every optimal continuation, so the answers are exact for
every state on an optimal path). `optimal_actions` now returns the actions whose
successor has remaining distance `rem[s] - 1`.

Two further changes made the search fit the sandbox:

* `remaining_distances` builds its reverse edges from references into `dist` instead of
  cloning states (the first version roughly doubled peak memory);
* `ORACLE_STATES = 300_000` caps the number of distinct states in the search ball. The
  expansion cap alone does not bound memory: one 9-node instance reached a ball of
  137 038 states and the manifest run died with `memory allocation of 128 bytes failed`
  after 4 minutes at the 1.6 GB sandbox limit.

### 13.2 What ran

* `cargo test --release --test r2_03` after the repair: `bfs_optimality_and_derivation_replay`
  and `checker_independence` **pass**; `derivation_replay_and_checker_on_the_manifest`
  needs the manifest and did not finish inside the 280 s command ceiling.
* `cargo run --release --bin r2_03`: the manifest phase alone runs longer than 280 s on
  one core (703 oracle calls took 60 s in a standalone probe, ≈ 85 ms per call, and the
  manifest needs a few thousand calls). The command ceiling of this sandbox is 300 s, so
  the experiment is still **pending**; it needs a host that can run it in one go
  (≈ 10–20 min).

The expected numbers in Section 9 are still absent. Section 12's commands remain valid.
