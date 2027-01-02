# R2-11 — Report: robustness and adversarial generalization

**Task:** `reasoning/R2_11_TASK.md` (ai_research) · **Branch:** `r2-11` (from `r2-10`)
**Date:** 2027-01-02 · **Implementation commit:** `PENDING_HASH` (branch `r2-11`)
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

---

## 1. Objective and hypothesis

Determine whether the integrated R2 system relies on brittle serialization, superficial
token patterns, benchmark regularities or distractors, while preserving task semantics.

Bounded hypothesis, fixed before the run: the learned candidate scorer is a function of the
typed feature vector of the candidate set; a semantics-preserving transformation that
changes the *surface* of a task (identifiers, order, irrelevant items, equivalent encoding)
should leave the reference answer unchanged and should mostly leave the system's answer
unchanged, but any sensitivity of the feature vector to surface order (candidate order,
hashed action order) will show up as a small non-invariance. A minimal edit that genuinely
changes the correct answer must change the system's answer.

## 2. Implementation summary

New code (Rust, no new dependencies):

| file | what |
| --- | --- |
| `src/r2/robust.rs` | deterministic perturbation generators for the seven R2-10 stage kinds and the five families, task-level perturbation with reference-verified acceptance, `PerturbMeta`, exact-solvability check, instance fingerprints |
| `src/r2/robust_eval.rs` | rollout/evaluation helpers (`Outcome`, `run_task`, `run_suite`, `aggregate`, `PairStats`, `pair_stats`) |
| `src/bin/r2_11.rs` | the experiment driver (writes `results.json`) |
| `tests/r2_11.rs` | 9 focused tests |
| `src/r2/mod.rs` | registers `robust` and `robust_eval` |

Nothing in the R2-10 task semantics, checkers, models or the clean test split was changed.

### 2.1 Perturbation families

| family | semantics | per-domain operation (all seven kinds) |
| --- | --- | --- |
| `rename` | preserved | a bijection on identifiers: Wm entity/attribute/relation slots; algebra variable ids; proof atom ids; causal node relabelling (a graph isomorphism applied to nodes, topo order, names and query); graph node labels (adjacency, start, target, waypoints); block ids; derivation-trace variable columns (coefficients + `subst`/`solve` variable arguments) |
| `reorder` | preserved | commutative / set-like order: Wm swaps two non-target read-only query events (or moves a `Distract`); algebra commutes an `Add` node (fallback: swap equation sides); proof commutes `And`/`Or` children; causal reverses the evidence set or swaps an adjacent topological pair; algo reverses adjacency rows; plan reverses the goal-pair list; repair permutes premises and remaps `Given` indices |
| `distractor` | preserved | irrelevant but well-formed insertions: a `Distract` event; a `+0` term; a tautology premise `q ∨ ¬q` on a fresh atom; an isolated extra variable (constant table); an isolated extra graph node; an extra block on the table; an extra `0=0` premise |
| `serialize` | preserved | equivalent encodings: duplicate the decisive write; scale both sides of the equation by a nonzero constant (2, −1, 3); rewrite `A → B` as `¬A ∨ B`; an alternative valid topological order (Kahn, largest/smallest first); a duplicate edge; a duplicate goal pair; a duplicate premise |
| `semantic` | **changed** | one minimal edit to the active final-stage variant that changes the correct answer: Wm flips a write value/priority or a relation; algebra adds a constant term or negates one side; proof negates the goal / replaces the goal by a fresh atom / adds or drops an assumption; causal flips a truth-table row or changes the query; algo adds a shortcut / changes start or target / removes an edge; plan changes a goal pair; repair bumps a step claim or truncates the trace |

Every candidate perturbation is **verified** against the domain's own reference before it is
accepted: an invariant perturbation is kept only if `ics::reference_answer` is unchanged for
**every** stage variant and the exact reference still solves the variant within the stage
bound; the task key is then recomputed (`ics_gen::key_of`) and required to equal the clean
key. A semantic perturbation is kept only if the active final-stage answer changes, all
upstream answers stay the same, and only **one** stage variant differs.

### 2.2 Architecture decisions

* **Perturbation metadata is not part of the task.** `IcsTask` is unchanged; the perturbed
  task has the same `id`, `split`, `family`, dependency structure and budget as the clean
  task — only the stage instances differ. `PerturbMeta` is returned beside the task and is
  never passed to any policy (a test verifies that scrambling `id`/`split`/`family` leaves
  the candidate feature vectors bit-identical).
* **Renaming is an involution** (disjoint swaps drawn deterministically from a per-task
  rng); the tests verify that applying the same renaming twice restores the instance and
  that the identifier multiplicity multiset is preserved (a bijection exists).
* **Determinism:** the rng is `SplitMix64(seed ^ hash(family) ^ hash(task.id)·φ)`;
  `PERTURB_SEED = 0x5231_3011`; the same `(task, family, seed)` yields the same task and
  key.
* **No retraining on test perturbations.** The learned systems are trained only on the clean
  `train` split with the fixed R2-10 recipe.

## 3. Clean reference, models and baselines

* **Clean reference:** the frozen R2-10 `test` split, 80 tasks (20 each of `wm_algebra`,
  `proof_plan`, `repair_algebra`, `causal_algo`), digest `0b7ece8d0552c0aa`.
  The suite is regenerated with the frozen R2-10 generator (`GENERATOR_VERSION 1`, `SEED
  0x5231_3052_3210`, 259 tasks in total).
* **Systems** (identical to R2-10):
  * `exact` — the exact reference solver (ceiling);
  * `heuristic` — the hand-written per-kind rule (simple non-neural baseline);
  * `random` — uniform over the first ready stage's candidates;
  * `r209_hybrid` — the **R2-09 shared network** (2881 parameters) on `algo`/`proof`/`algebra`
    stages and the heuristic on the other four kinds — the strongest R2-10 system;
  * `ics_net` — the **integrated model** (3457 parameters), hidden width 48, trained by
    imitation on 1592 samples from the 80 clean `train` tasks, 60 epochs, lr 0.05, seeds 1–3.
* **Metrics:** complete-task success (independent composite checker accepts the whole
  submission), final-answer correctness, stage acceptance, trace validity, steps; per test
  family; three-seed variation for the learned systems.
* **Paired sensitivity:**
  * invariant families — the fraction of tasks whose predicted final answer is **preserved**
    (mapped prediction, identity map, since the answer is unchanged), and the fraction
    changed;
  * semantic family — the fraction whose predicted answer **changed**, and among the tasks
    the system solved correctly on the clean task (`clean_correct`), the fraction whose
    prediction changed and the fraction that changed to the **new correct** answer.

## 4. Commands actually executed

Environment (rustc/cargo 1.101.0 from conda-forge via micromamba; conda gcc as linker; the
sandbox has a 1.6 GB memory limit and a 300 s command ceiling):

```bash
export PATH=/scratch/work/rt/bin:$PATH
export CC=/scratch/work/rt/bin/x86_64-conda-linux-gnu-gcc
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4

cargo build --release --bin r2_11
./target/release/r2_11 research/R2_11/results.json 60 0.05 1,2,3   # 81.3 s
cargo test --release --test r2_11                                   # 9 tests, 81 s
cargo test --release --test r2_10 --test r2_09 --test r2_08         # regression
```

The experiment and the tests are deterministic given the fixed seeds.

## 5. Tests performed and their outputs

`tests/r2_11.rs` — **9 passed, 0 failed** (81.06 s), log
`research/R2_11/logs/r2_11_test_output.txt`:

| test | what it establishes |
| --- | --- |
| `perturbations_are_deterministic` | same `(task, family, seed)` → identical perturbed instances and key |
| `invariant_perturbations_preserve_every_reference_answer_and_the_key` | for all four invariant families: every stage variant's reference answer is preserved, the exact reference solves the variant, the key is unchanged |
| `semantic_perturbations_change_the_answer_and_are_minimal` | the final answer changes, upstream answers do not, exactly one stage variant differs |
| `exact_reference_solves_perturbed_tasks_and_the_checker_accepts` | the independent checker accepts the exact reference on every perturbed task (label correctness) |
| `all_five_families_cover_the_whole_test_split` | every clean test task has a valid partner in each of the five families; the perturbation is non-trivial (instance fingerprint differs) |
| `rename_is_a_bijection_and_an_involution_on_the_identifier_set` | the renaming preserves the identifier multiplicity multiset and applying the same renaming twice is the identity |
| `perturbed_tasks_carry_no_perturbation_metadata` | the perturbed task keeps the clean metadata and its candidate features are invariant to `id`/`split`/`family` (no metadata channel) |
| `checker_rejects_a_wrong_answer_label_on_a_perturbed_task` | the independent checker rejects a wrong answer label on a perturbed task |
| `invariant_predictions_are_preserved_for_the_exact_system` | the exact system maps clean and invariant-perturbed tasks to the same answer |

R2 regression (all passed, log `research/R2_11/logs/regression_tests.txt`):
`r2_10` 11 passed (84.0 s), `r2_09` 11 passed (82.7 s), `r2_08` 20 passed (0.3 s).

## 6. Results

Perturbation coverage on the clean test split (80 tasks): **80/80 for all five families**
(20/20 in every test family); every invariant partner verified to preserve the key, every
semantic partner verified to change the final answer.

### 6.1 Clean reference (test split, 80 tasks)

| system | overall | wm_algebra | proof_plan | repair_algebra | causal_algo |
| --- | --- | --- | --- | --- | --- |
| exact | 1.000 (80/80) | 1.000 | 1.000 | 1.000 | 1.000 |
| heuristic | 0.212 (17/80) | 0.300 | 0.000 | 0.100 | 0.450 |
| random | 0.037 (3/80) | 0.100 | 0.000 | 0.050 | 0.000 |
| `ics_net` (mean of 3 seeds) | 0.354 (29/26/30 of 80) | 0.183 | 0.567 | 0.283 | 0.383 |
| `r209_hybrid` (mean of 3 seeds) | 0.529 (41/43/43 of 80) | 0.900 | 0.000 | 0.350 | 0.867 |

These reproduce the R2-10 ranking (the strongest system is `r209_hybrid`, the integrated
model is weak). No tuning was done after seeing these numbers.

### 6.2 Success under each perturbation family (mean over 3 seeds)

| system | clean | rename | reorder | distractor | serialize | semantic |
| --- | --- | --- | --- | --- | --- | --- |
| exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| heuristic | 0.212 | 0.263 | 0.188 | 0.212 | 0.150 | 0.300 |
| random | 0.037 | 0.037 | 0.037 | 0.025 | 0.000 | 0.025 |
| `ics_net` | 0.354 | 0.367 | 0.354 | 0.350 | 0.342 | 0.317 |
| `r209_hybrid` | 0.529 | 0.542 | 0.529 | 0.521 | 0.542 | 0.546 |

Per seed, `ics_net` complete-task success on the invariant families stays inside the clean
seed spread (0.325–0.375) except seed 2 under `distractor` (0.325 → 0.250, −7.5 points) and
seed 3 under `distractor` (0.375 → 0.425). `r209_hybrid` stays 0.500–0.550. Trace validity
is 1.000 for every system in every cell (by construction of the typed interface).

Per-family breakdown (mean over seeds, success): `ics_net` — wm_algebra 0.18 (all
conditions), proof_plan 0.57 clean / 0.63 rename / 0.57 reorder / 0.53 distractor / 0.52
serialize / 0.40 semantic, repair_algebra 0.28 (all), causal_algo 0.38 clean / 0.42
distractor / 0.42 semantic. `r209_hybrid` — wm_algebra 0.90 (0.88–0.95), proof_plan 0.00
(0.05 rename, 0.05 semantic; its interface has no planning domain), repair_algebra 0.35
(0.33–0.35), causal_algo 0.87 (0.85–0.90).

### 6.3 Paired sensitivity

**Invariant families — prediction preserved rate** (mean over seeds):

| system | rename | reorder | distractor | serialize |
| --- | --- | --- | --- | --- |
| exact | 1.000 | 1.000 | 1.000 | 1.000 |
| heuristic | 0.925 | 0.963 | 1.000 | 0.838 |
| random | 0.925 | 0.963 | 0.725 | 0.838 |
| `ics_net` | 0.954 | 0.971 | 0.925 | 0.946 |
| `r209_hybrid` | 0.983 | 0.983 | 0.992 | 0.967 |

**Semantic family — paired sensitivity:**

| system | success | prediction changed | clean-correct tasks | of those, changed | of those, changed to the new correct answer |
| --- | --- | --- | --- | --- | --- |
| exact | 1.000 | 1.000 | 80 | 1.000 | 1.000 |
| heuristic | 0.300 | 0.263 | 17 | 1.000 | 0.941 |
| random | 0.025 | 0.062 | 3 | 1.000 | 0.667 |
| `ics_net` | 0.317 | 0.575 | 28.3 | 1.000 | 0.763 (0.862 / 0.692 / 0.733) |
| `r209_hybrid` | 0.546 | 0.571 | 42.3 | 1.000 | 0.992 (1.000 / 1.000 / 0.977) |

Reading: whenever a learned system had solved the clean task correctly, the minimal
semantic edit changed its prediction in **every** case (no "invariant to everything"
behaviour); `ics_net` lands on the new correct answer in 69–86 % of those, `r209_hybrid` in
98–100 %.

### 6.4 Brittle cases and failure examples (negative findings)

* **Neither learned model is perfectly invariant.** `ics_net` changes its predicted answer
  on 2.5–7.5 % of semantics-preserving perturbations (worst cell: seed 2, `distractor`,
  where 19.2 % of its clean-correct predictions changed); `r209_hybrid` on 0–3.3 %. The
  sensitivity is real but small and seed-dependent, so it is reported, not hidden.
* **The hand-written heuristic is the least order-invariant baseline.** Its prediction
  changes on 7.5 % (`rename`), 3.7 % (`reorder`) and 16.3 % (`serialize`) of tasks; under
  `serialize`, 35.3 % of its clean-correct predictions change and its success falls from
  0.212 to 0.150. This happens because it picks "the first legal non-no-op candidate", and
  the candidate order of `Plan`/`Algo` is a hash of the action text that renaming changes.
  The learned models are markedly more invariant than this simple baseline.
* **`ics_net` loses 17 points on `proof_plan` under the semantic edit** (0.57 → 0.40) and
  2.6 points overall (0.354 → 0.317): the semantic partner changes the downstream planning
  goal to a different (often harder) goal, which is a genuine change of the task, not a
  robustness failure — but it is the largest measured degradation in the experiment.
* **The integrated model is still weak** (0.354 clean vs 0.529 for `r209_hybrid`), as in
  R2-10; robustness does not change that.
* **`random` is sometimes "invariant" only because it is almost always wrong** (its
  preserved rate under `distractor` is 0.725 while its success is 0.025): the invariance
  metric is only informative together with success.

## 7. Success criteria

| criterion | status |
| --- | --- |
| deterministic perturbation generators for the frozen R2-10 families | met (`src/r2/robust.rs`, `PERTURB_VERSION 1`, fixed seed) |
| semantics-preserving families + controlled semantic-change pairs | met (4 invariant + 1 semantic, coverage 80/80 each) |
| tests: semantics preservation/change, label correctness, permutation mapping, no metadata leakage, deterministic reproduction | met (9 tests passed) |
| evaluation code, reproducible commands, report, JSON metrics, test output | met (`results.json`, `logs/`, this report) |
| compare strongest R2-10 model, specialists and simple baselines; three seeds | met (`r209_hybrid`, `ics_net`, `heuristic`, `random`, `exact`; seeds 1–3) |
| no retraining on test perturbations | met (trained on the clean `train` split only) |
| focused and R2 regression tests | met (`r2_11` 9, `r2_08` 20, `r2_09` 11, `r2_10` 11 passed) |

## 8. Limitations, failures and unresolved issues

* **Small sample.** The clean reference is 80 tasks (20 per test family); every rate has a
  wide Wilson interval (e.g. 0.354 on n = 80 is ±0.10). The paired comparisons are exact
  (same tasks), but family-level differences of 1–2 tasks are not resolvable.
* **One clean split only.** As the specification says, the frozen R2-10 `test` split is the
  clean reference; the `depth_holdout`, `combo_holdout`, `size_holdout` and `paired` splits
  were not perturbed in this task.
* **One perturbation seed.** The perturbation rng seed is fixed (`0x5231_3011`); different
  draws of the renaming/commutation would sample different individual perturbations.
* **The semantic edit touches only the active final-stage variant.** It is a minimal,
  controlled change, not a search over all possible answer-changing edits.
* **Perturbation coverage is 80/80 for every family but is a property of the frozen test
  split**; the generator returns `None` when a family does not apply, and the experiment
  reports coverage rather than forcing a perturbation.
* **Robustness of the learned models is measured at their current (low) accuracy**: a
  system that is wrong on most clean tasks cannot show a large "prediction preserved"
  signal on those tasks. The clean-correct subset is reported separately for that reason.
* **No claim of general reasoning.** The suite is a small synthetic benchmark of 259
  bounded tasks; these measurements describe it only.

## 9. Execution status

**COMPLETE_EXECUTED.** Implementation, focused tests, R2 regression tests and the full
experiment were run in the sandbox (81.3 s experiment, 81 s focused tests). No manual
execution is required.

## 10. Evidence files

* `research/R2_11/results.json` — all measured metrics (per system, per perturbation
  family, per test family, per seed, paired statistics).
* `research/R2_11/logs/experiment_stdout.txt`, `experiment_stderr.txt` — experiment log.
* `research/R2_11/logs/r2_11_test_output.txt` — 9 focused tests.
* `research/R2_11/logs/regression_tests.txt` — R2-08, R2-09, R2-10 regression suites.
* Commit hash on branch `r2-11`: `PENDING_HASH`.
