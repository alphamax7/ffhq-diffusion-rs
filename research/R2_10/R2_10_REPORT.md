# R2-10 — Report: integrated compositional reasoning evaluation

**Task:** `reasoning/R2_10_TASK.md` (ai_research) · **Branch:** `r2-10` (from `r2-09` at `71aae83`)
**Date:** 2027-01-02 · **Implementation commit:** `cda82c8` (branch `r2-10`)
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

---

## 1. Objective and hypothesis

Evaluate the strongest compact R2 model or model family on an **integrated suite** whose
tasks require the selection and combination of the capabilities established by the
earlier milestones: mathematical derivation (R2-03), logic (R2-04), planning (R2-02),
working memory (R2-05), verification/repair (R2-06), causal reasoning (R2-07) and
algorithmic procedures (R2-08). This is an evaluation and integration milestone: no new
large architecture is introduced, and no benchmark is tuned after seeing results.

Bounded hypothesis, fixed before the run: a *single* shared candidate-scoring model over
a common typed interface can chain several capabilities, but because the seven
capabilities have different state and answer structure, the integrated model should be
**close to** the per-domain heuristics and **below** the exact reference, and it should
degrade on held-out compositions, longer dependency chains and larger structures.

## 2. The benchmark: the Integrated Composition Suite (ICS)

### 2.1 One task = a dependency graph of stages

A stage is a bounded problem of one established R2 domain. Its **exact answer** is a
small integer produced by that domain's own reference:

| kind | capability (milestone) | instance | exact answer |
| --- | --- | --- | --- |
| `Wm` | working memory (R2-05) | an event stream + one query | the query answer `0..6` |
| `Algebra` | mathematical derivation (R2-03) | an equation state `lhs = rhs` | the solution value (integer) |
| `Proof` | logic (R2-04) | a sequent | `1` provable / `0` not provable |
| `Causal` | causal reasoning (R2-07) | a Boolean SCM + a query | the answer class `0..16` |
| `Algo` | algorithmic procedure (R2-08) | a graph instance (`shortest`) | the walk length |
| `Plan` | planning (R2-02) | a blocks-world state + goal | the plan length |
| `Repair` | verification / repair (R2-06) | a derivation trace | earliest invalid step (`n` = valid) |

Each stage carries **four variants**. When every dependency `d_j` of the stage has been
answered, the active variant is

```text
idx = ( Σ_j class(answer(d_j)) · (j + 1) ) mod 4 ,     class(a) = a mod 4
```

so the answer of an upstream stage *selects* the instance of the downstream stage, and in
a join stage both upstream answers matter. The agent produces the answers itself: a wrong
upstream answer sends it down a different branch, and its final answer then differs from
the reference's.

The agent's action is `(stage, typed operation)`. `ics::candidates` enumerates the typed
operations of **every ready and unfinished stage** in a canonical order, so the policy has
to *select which sub-problem to advance* (there are two ready stages in the join family)
and *which operation of it to use*. All operations are typed: a `Proof` rule cannot be
applied to an `Algo` stage (`ics::apply` returns `Err`).

### 2.2 Families

| family | stages | capabilities combined |
| --- | --- | --- |
| `wm_algebra` | Wm → Algebra | working memory + mathematical derivation |
| `proof_plan` | Proof → Plan | logic + planning |
| `repair_algebra` | Repair → Algebra | verification + mathematical derivation |
| `causal_algo` | Causal → Algo | causal reasoning + algorithmic procedure |
| `join_algebra` | Wm ∥ Causal → Algebra | a 3-stage **join**: selection + combination |
| `proof_algebra` | Proof → Algebra | unseen composition |
| `repair_plan` | Repair → Plan | unseen composition |

### 2.3 Splits (frozen; `ics_gen::PLAN`, `GENERATOR_VERSION = 1`, `SEED = 0x5231_3052_3210`)

| split | content | tasks |
| --- | --- | --- |
| `train` | the four training families, small instances | 80 |
| `test` | the four training families, fresh instances | 80 |
| `depth_holdout` | only the 3-stage join family (longer dependency chain) | 15 |
| `combo_holdout` | only the two families never seen in training | 24 |
| `size_holdout` | the four training families, larger instances | 40 |
| `paired` | matched pairs: one downstream variant table, two upstream instances whose answers select **different** variants, so the correct final answer differs | 20 |

259 tasks in total. The six split digests are pairwise distinct (test
`generator_is_deterministic_and_the_splits_are_disjoint`): no instance crosses a split.

### 2.4 Leakage and evaluation controls

* `IcsTask` — the only object the policy sees — contains the stage instances and their
  dependency structure. The **reference answers live in a separate `IcsKey`** that only
  the checker and the metrics read; the policy path never receives it.
* No oracle distance, no acceptable-action flag, no split name, no future state and no
  variant index is a feature. `ics::candidates(task, world, step, budget)` does not even
  take the key as an argument (test `the_candidate_features_are_independent_of_the_key`).
* For the answer-producing kinds the candidate set contains **every** answer (`Wm`: 7,
  `Causal`: 17, `Repair`: `n + 1`) — the answer is not pre-selected anywhere
  (test `the_answer_is_not_a_flag_in_the_candidate_set`).
* Training samples come only from the `train` split.

### 2.5 The independent checker (`src/r2/ics_check.rs`)

The checker never calls the reference planner. It replays the submitted
`(stage, operation)` sequence, then re-verifies **each stage trace with that domain's own
independent checker**:

| kind | independent checker |
| --- | --- |
| `Wm` | `wm_check::answer_backward` (a backward scan of the stream) |
| `Algebra` | `expr_d::check_d::check_derivation` (the affine-difference invariant) |
| `Proof` | `proof_check::check` (its own parser and rule table) |
| `Causal` | `cf_check::check` (joint-assignment enumeration from the text) |
| `Algo` | `alg_check::check` (its own transition rules from the instance text) |
| `Plan` | `ics_check::plan_check` — a self-contained blocks-world replay written for R2-10 |
| `Repair` | `rep_check::check` (its own rule re-implementation) |

Acceptance requires: every operation legal, every stage finished, every stage trace
accepted by its own checker, and the final answer equal to the reference's. **Complete-task
success** = acceptance.

## 3. Models and baselines

| system | what it is | parameters |
| --- | --- | --- |
| `exact` | the exact reference solver of each domain (ceiling) | — |
| `heuristic` | a hand-written per-kind rule: the R2-05 last-observation rule, the R2-07 local forward-propagation heuristic, "the trace is valid" for `Repair`, and otherwise the first legal non-no-op candidate (preferring one that finishes the stage) | — |
| `random` | a uniform choice over the first ready stage's candidates | — |
| `r209_hybrid` | the **R2-09 shared network** (2881 parameters, its own 58-slot encoding, unchanged) on `algo`/`proof`/`algebra` stages, the heuristic on the other four kinds | 2881 |
| `ics_net` | the **integrated model**: one hidden-layer tanh MLP over the 70-slot common candidate encoding (7 kind one-hot + 10 common typed slots + 45 domain-block slots + 8 task-block slots), hidden width 48, one shared read-out, softmax over the whole candidate set | **3457** |

* `ics_net` is trained by imitation of the set-valued oracle target: at a state of the
  reference trajectory, the acceptable candidates are the domain-acceptable operations of
  the **lowest-index ready stage** (this is the R2-09 objective applied to the composite
  candidate set). 1592 training samples from the 80 `train` tasks (the reference
  trajectory plus three random-prefix trajectories per task), 60 epochs, lr 0.05, momentum
  0.9, seeds 1, 2, 3. **No test-split tuning**: the configuration was fixed before the
  final run.
* `r209_hybrid` is the R2-09 shared model *re-trained in this run* with the R2-09 recipe
  (`transfer::algo_samples`, `transfer::proof_samples`, `transfer::algebra_samples`,
  `transfer::train(tied = true)`), with **one documented substitution**: the R2-03 algebra
  manifest (`expr_d_gen::generate_manifest`, 10–20 minutes) is replaced by the same
  per-instance sampler (`expr_d_gen::random_instance`) filtered to states with
  `size <= 7` (80 instances). Its architecture is unchanged.
* The domain blocks of the `ics_net` feature vector reuse the established feature
  functions (`alg_learn::features` 45 slots, `proof_learn::features` 39,
  `expr_d_learn::features` 30, `plan_learn::features` 18, zero-padded to 45); the three
  kinds R2-09 did not cover (`Wm`, `Causal`, `Repair`) have a small block defined in
  `ics.rs` (answer-class one-hot, query kind, stream/SCM/trace size).

## 4. Metrics

* **Primary:** complete-task success — every intermediate step accepted by the
  independent checker.
* **Secondary:** final-answer correctness, stage acceptance rate, trace validity,
  success by capability combination (family), by split (depth / composition / size /
  paired extrapolation), steps, runtime, parameter count.
* Raw counts, Wilson 95 % intervals, per-split and per-family breakdowns and three-seed
  variation are in `results.json`.

## 5. Results (`research/R2_10/results.json`, `logs/experiment_stdout.txt`)

Overall, all 259 tasks, mean over seeds 1, 2, 3 for the learned systems:

| system | success | 95 % CI | finished | final answer correct | stage rate | steps |
| --- | --- | --- | --- | --- | --- | --- |
| `exact` | **1.000** (259/259) | [0.985, 1.000] | 259 | 259 | 1.000 | 1360 |
| `heuristic` | 0.228 (59/259) | [0.181, 0.283] | 62 | 59 | 0.272 | 5327 |
| `random` | 0.035 (9/259) | [0.018, 0.065] | 11 | 9 | 0.047 | 5170 |
| `r209_hybrid` | **0.526** (0.525 / 0.533 / 0.521) | [0.464, 0.585] | 139 | 136 | 0.553 | 4142 |
| `ics_net` | 0.341 (0.347 / 0.313 / 0.363) | [0.292, 0.407] | 94 | 90 | 0.360 | 2188 |

Trace validity is **1.000 for every system**: the candidate enumerator only yields legal
operations, so the legality rate is not discriminative here — the informative secondary
metric is the **stage acceptance rate** (the fraction of stages whose own trace the domain
checker accepted), reported above.

### 5.1 By capability combination (family, all splits)

| family | n | exact | heuristic | random | ics_net (3 seeds) | r209_hybrid (3 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| `wm_algebra` | 70 | 1.000 | 0.314 | 0.029 | 0.229 / 0.157 / 0.343 | 0.857 / 0.857 / 0.829 |
| `proof_plan` | 50 | 1.000 | 0.000 | 0.000 | 0.540 / 0.480 / 0.460 | 0.000 / 0.000 / 0.000 |
| `repair_algebra` | 50 | 1.000 | 0.100 | 0.040 | 0.180 / 0.240 / 0.260 | 0.320 / 0.320 / 0.320 |
| `causal_algo` | 50 | 1.000 | 0.500 | 0.000 | 0.480 / 0.380 / 0.360 | 0.760 / 0.800 / 0.800 |
| `join_algebra` | 15 | 1.000 | 0.333 | 0.000 | 0.067 / 0.067 / 0.200 | 0.933 / 0.867 / 0.867 |
| `proof_algebra` | 12 | 1.000 | 0.167 | 0.417 | 0.833 / 1.000 / 1.000 | 0.667 / 0.750 / 0.667 |
| `repair_plan` | 12 | 1.000 | 0.000 | 0.000 | 0.250 / 0.167 / 0.083 | 0.000 / 0.000 / 0.000 |

### 5.2 By split (extrapolation)

| split | n | exact | heuristic | random | ics_net (3 seeds) | r209_hybrid (3 seeds) |
| --- | --- | --- | --- | --- | --- | --- |
| `train` | 80 | 1.000 | 0.250 | 0.013 | 0.412 / 0.350 / 0.388 | 0.487 / 0.500 / 0.500 |
| `test` | 80 | 1.000 | 0.212 | 0.037 | 0.362 / 0.325 / 0.375 | 0.512 / 0.537 / 0.537 |
| `depth_holdout` | 15 | 1.000 | 0.333 | 0.000 | 0.067 / 0.067 / 0.200 | 0.933 / 0.867 / 0.867 |
| `combo_holdout` | 24 | 1.000 | 0.083 | 0.208 | 0.542 / 0.583 / 0.542 | 0.333 / 0.375 / 0.333 |
| `size_holdout` | 40 | 1.000 | 0.250 | 0.000 | 0.200 / 0.200 / 0.250 | 0.425 / 0.400 / 0.400 |
| `paired` | 20 | 1.000 | 0.250 | 0.000 | 0.300 / 0.200 / 0.350 | 0.850 / 0.850 / 0.750 |

Runtime of the whole experiment: **67.7 s** (pool build 28 s, suite generation 9 s,
evaluation and training the rest) on one core, peak RSS well inside the 1.6 GB sandbox
limit. Test suite: 11 tests, 89 s.

## 6. Findings

**Positive.**
* The composite suite is exact and independently checkable: the reference solves
  **259/259** tasks and every one of its submissions is accepted by the checker, whose
  per-stage verification goes through the seven domain checkers.
* A single 3457-parameter model beats the hand-written per-kind heuristic
  (0.341 vs 0.228) and random (0.035) on the full suite, and it generalises to the two
  compositions it never saw in training (`proof_algebra` 0.833–1.000, `repair_plan`
  0.083–0.250) rather than memorising the training split (`train` 0.35–0.41 against
  `test` 0.33–0.38).
* `ics_net` wins decisively on `proof_plan` (0.46–0.54 against 0.000 for the heuristic
  and for the R2-09 hybrid): the *decision* half of the logic stage ("is this sequent
  provable?") is what the heuristic and the R2-09 interface both lack.

**Negative (reported as measured).**
* **The integrated model does not beat the R2-09 model family.** `r209_hybrid` reaches
  0.526 overall against 0.341 for `ics_net`. Where the R2-09 domains appear, its
  operation scorer is much stronger (`wm_algebra` 0.85, `join_algebra` 0.89,
  `causal_algo` 0.79), because the heuristic answers the `Wm`/`Causal`/`Repair` stages
  almost optimally while the integrated model has to learn all seven kinds from 1592
  samples.
* `ics_net` **collapses on the depth holdout**: 0.067 / 0.067 / 0.200 on the 3-stage join
  family against 0.867–0.933 for `r209_hybrid`. A longer dependency chain is not
  composed from the 2-stage training tasks by this model.
* `ics_net` loses to `r209_hybrid` on the paired split (0.20–0.35 vs 0.75–0.85) and on
  `size_holdout` (0.20–0.25 vs 0.40–0.43): both are extrapolation axes it does not handle.
* The `r209_hybrid` system **scores 0.000 on `proof_plan` and `repair_plan`**: the R2-09
  interface has no "not provable" operation and no planning domain, so its policy loops
  until the budget is exhausted.
* The heuristic is very weak overall (0.228): on `proof_plan` and `repair_plan` it never
  finishes, and on `repair_algebra` it reaches 0.100.
* `random` is not uniformly the worst (0.417 on `proof_algebra`, above the heuristic's
  0.167): with four answer classes and a cheap algebra stage, random guessing sometimes
  lands on the right variant.
* Trace validity is 1.000 everywhere by construction (the candidate enumerator only
  yields legal operations); it is not a discriminative metric on this suite.
* The training loss of `ics_net` only reaches 0.32–0.37 (set-valued cross-entropy over
  the composite candidate set) — the model is far from fitting its own targets.

## 7. Comparison with the earlier R2 milestones

| milestone | what was measured | this milestone's use of it |
| --- | --- | --- |
| R2-03 | multi-step algebraic derivation, oracle-optimal rewrites | `Algebra` stage; 4–5 step derivations on states with `size <= 7` |
| R2-04 | propositional proof traces, bounded oracle | `Proof` stage, extended with the **entailment decision** (provable / not provable) |
| R2-05 | working memory over event streams | `Wm` stage: one query, 7 answer classes |
| R2-06 | detection and localisation of a faulty derivation | `Repair` stage: earliest invalid step, `n + 1` classes |
| R2-07 | causal / counterfactual queries on Boolean SCMs | `Causal` stage: 17 answer classes |
| R2-08 | algorithmic procedures | `Algo` stage: `shortest` graph instances, walk length as the answer |
| R2-02 | blocks-world planning with a BFS oracle | `Plan` stage (used through `plan::bfs`/`plan::bfs_plan`; `plan_gen::generate_manifest` is still broken and is **not** used — instances come from `plan_gen::random_state` + `tower_goal`/`two_stack_goal`) |
| R2-09 | cross-domain transfer over a common interface | the `r209_hybrid` system and the design of the common candidate encoding |

## 8. Tests (`tests/r2_10.rs`, 11 tests, all pass in 89 s; `logs/r2_10_test_output.txt`)

| test | what it establishes |
| --- | --- |
| `generator_is_deterministic_and_the_splits_are_disjoint` | the suite regenerates identically; every split is populated; the six split digests are pairwise distinct; task ids are unique |
| `every_key_matches_the_domain_reference_of_its_active_stage` | each key entry equals the domain reference of the stage instance the key itself selects |
| `exact_reference_solves_every_task_and_the_checker_accepts` | 259/259 exact success, final answer correct, every stage accepted, validity 1.0 |
| `the_checker_rejects_a_dropped_step_a_wrong_answer_and_an_illegal_operation` | a truncated submission, a wrong answer, a wrong-kind operation and the empty submission are all rejected |
| `a_wrong_upstream_answer_selects_a_different_downstream_variant` | the paired split really has different correct decisions and different upstream classes |
| `the_answer_is_not_a_flag_in_the_candidate_set` | all 7 / 17 answer classes are candidates; every feature vector has width `D_IN` |
| `the_candidate_features_are_independent_of_the_key` | the candidate set is a pure function of the task and the world, all features finite |
| `baselines_use_comparable_conditions` | same suite, same budget, same checker; exact ≥ heuristic ≥ random; random < 0.2 |
| `the_learned_model_lowers_its_loss_and_beats_random` | parameter count, loss decreases, the learned policy beats random |
| `the_stage_checkers_reject_a_wrong_derivation` | a substituted legal-but-wrong algebra step is rejected by the composite checker |
| `the_plan_checker_is_independent_of_the_plan_module` | `plan_check` accepts a valid plan and rejects an illegal stack |

R2 regression suites re-run on this branch (all pass, `logs/regression_tests.txt`):
`r2_00` 16, `r2_01` 15, `r2_01b` 11, `r2_01c` 6, `r2_06` 12. `r2_02` (its generator aborts)
and `r2_03` (its manifest test exceeds the 300 s ceiling) are unchanged and still pending,
as recorded in `research/progress.md`.

## 9. Commands actually executed

```text
# toolchain (fresh sandbox): micromamba 2.10.0 from conda-forge, rust 1.101.0,
# gcc_linux-64 16.2.0 as the linker (cc symlinked to x86_64-conda-linux-gnu-gcc)
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
cargo build --release --lib
cargo build --release --bin r2_10
cargo test  --release --test r2_10                              # 11 passed, 0 failed (89 s)
./target/release/r2_10 research/R2_10/results.json              # 67.7 s, 259 tasks, 7 systems
cargo test  --release --test r2_00 r2_01 r2_01b r2_01c r2_06
```

`CARGO_PROFILE_RELEASE_LTO=off` / `CODEGEN_UNITS=16` are needed because the repository's
`lto = "fat"`, `codegen-units = 1` release profile exceeds the sandbox's 1.6 GB memory
limit (`rustc-LLVM ERROR: out of memory`); they change compile settings only.

The binary accepts overrides: `r2_10 out.json epochs lr seeds` (defaults 60, 0.05, 1,2,3).

Evidence: `research/R2_10/results.json` (measured results only),
`research/R2_10/logs/experiment_stdout.txt`, `research/R2_10/logs/r2_10_test_output.txt`,
`research/R2_10/logs/regression_tests.txt`.

## 10. Success criteria

| requirement | status |
| --- | --- |
| tasks that combine two or more established capabilities | met — 7 families over 7 stage kinds; 4 training families, 1 join, 2 unseen compositions |
| explicit semantics, finite bound, deterministic generator, separate exact checker | met — `ics.rs` (semantics and bounds), `ics_gen.rs` (frozen generator), `ics_check.rs` (checker delegating to the seven domain checkers) |
| single-domain controls so failures can be attributed | met — every family has a 2-stage chain whose *upstream* stage is a single-domain problem, and the per-family table isolates each combination; the `paired` split isolates the dependency itself |
| freeze generators, splits, metrics and baselines before final evaluation | met — `GENERATOR_VERSION = 1`, fixed seed, fixed `PLAN`, fixed metric definitions; the learned configurations were fixed before the final run |
| hold out compositions of familiar operations | met — `combo_holdout` (`proof_algebra`, `repair_plan`) |
| hold out longer dependency chains | met — `depth_holdout` (3-stage join) |
| hold out larger structures | met — `size_holdout` (longer WM streams, 5-block plans, `n = 5` SCMs, depth-3 algebra) |
| paired cases with different correct decisions | met — `paired` (10 pairs = 20 tasks) |
| randomize identifiers and serialization order | met — entity / relation / block names are opaque slots drawn by the generators; candidate order is the domain's canonical (hash-scrambled for planning) order; split ids carry no information |
| no oracle answers, future states, hidden templates or test metadata at inference | met — the key is a separate object; the policy signature has no access to it; tests |
| evaluate the best R2-09 shared model and relevant specialists | met — `r209_hybrid` (R2-09 shared architecture, 2881 parameters, unchanged) on its three domains, the heuristic elsewhere |
| simple domain heuristics and exact reference solvers as baselines | met — `heuristic`, `exact` |
| a new integrated model reported separately with all parameters and training data | met — `ics_net` 3457 parameters, 1592 samples from the 80 `train` tasks, 60 epochs, lr 0.05, seeds 1–3 |
| primary metric: complete-task success with every intermediate accepted | met — the checker's `accepted` flag |
| secondary metrics: final answer, trace validity, success by combination, depth/size extrapolation, recovery success, runtime, memory, parameter count | met — §5, `results.json`; "recovery" is the `Repair` stage of `repair_algebra`/`repair_plan` (its acceptance rate is the `repair_*` family rows) |
| raw counts, per-category results, three-seed variation, failure examples | met — counts and intervals in `results.json`; failure modes in §6 |
| frozen benchmark specification, generators, checkers, evaluation code, training commands, tests, report, JSON, test output, commit hash | met — this report, `ics*.rs`, `src/bin/r2_10.rs`, `tests/r2_10.rs`, `results.json`, `logs/`, commit hash in `research/progress.md` |
| comparison with earlier R2 milestones | met — §7 |
| limitations section | met — §11 |
| no benchmark tuning; report failures | met — §6 |

## 11. Limitations and unresolved issues

* **Size.** 259 tasks, at most 25 per cell. A per-family success difference of ±0.15 is
  inside the Wilson interval at these counts; the 3-seed spread of `ics_net` is ±0.05 on
  the overall rate and ±0.09 on `wm_algebra`.
* **The stage answers are small integers.** A dependency class is `answer mod 4`, so
  different answers can select the same variant. The dependency is real but coarse.
* **The `Algo` stage is restricted** to `shortest` graph instances with an optimal
  distance in `1..=10`, and **`Algebra` to states with `size <= 7`** (larger states make
  the exact R2-03 oracle cost seconds per instance). Both are generator filters, not
  changes to the domain semantics, but they narrow the suite.
* **`Plan` instances are drawn directly** from `plan_gen::random_state` +
  `tower_goal`/`two_stack_goal` because `plan_gen::generate_manifest` still aborts
  (R2-02, unresolved). The blocks-world semantics and the BFS oracle are the R2-02 ones.
* **The `Proof` stage adds an entailment decision** (`1` provable / `0` not provable)
  that R2-04's environment did not have; unprovable instances are built by negating the
  goal of a provable sequent and are only kept when the truth-table check and the bounded
  oracle agree.
* **`r209_hybrid` is a reconstruction.** The R2-09 shared model was re-trained in this run
  (its weights are not committed) with the R2-09 recipe, with the algebra manifest
  replaced by its own per-instance sampler. It is therefore "the R2-09 shared model
  family", not a byte-identical artifact of the R2-09 run.
* **Trace validity is not discriminative** (1.000 for every system) because the candidate
  enumerator only yields legal operations — the same design as R2-09.
* **The integrated model is weak.** It beats the heuristic and random but loses to the
  R2-09 hybrid on the overall rate and collapses on the depth holdout. Only one training
  configuration was run (60 epochs, 3 prefixes); no architecture search was performed, by
  design of this milestone.
* **The suite does not establish general reasoning.** It measures performance on the
  defined suite only: seven small, bounded, synthetic, typed domains composed through a
  four-way answer dependency.
