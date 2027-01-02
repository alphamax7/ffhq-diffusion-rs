# R2-12 — Report: uncertainty, calibration and selective reasoning

**Task:** `reasoning/R2_12_TASK.md` (ai_research) · **Branch:** `r2-12` (from `r2-11`)
**Date:** 2027-01-02 · **Implementation commit:** recorded in `research/progress.md`
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

---

## 1. Objective and hypothesis

Test whether the compact R2 system can recognise when it is likely to be wrong, distinguish
solvable from unsupported or ambiguous cases, and abstain rather than produce an unjustified
answer.

Bounded hypothesis, fixed before the run:

* the strongest R2-11 system (`r209_hybrid`) produces an **uncalibrated** preference score
  (a softmax over candidate actions, or a uniform 1/n when the heuristic chose), so a
  threshold on it should raise precision at the cost of coverage but should not improve
  overall success;
* a small **learned confidence/status head** over observable task and rollout statistics
  should be able to separate "the answer is right" from "the answer is wrong" better than
  that raw score, and should classify the status of a task well for the statuses that are
  visible in shallow features (malformed input, a cyclic goal, a task the rollout could not
  finish), while the distinction *unsolvable* vs *outside supported bound* should be the
  hardest.

## 2. Implementation summary

New code (Rust, no new dependencies):

| file | what |
| --- | --- |
| `src/r2/uncert.rs` | the benchmark: status definitions, strata, the frozen cell plan, deterministic generators for the four domains, valid-answer sets, the independent affine walk of an equation state, the repair local rule check, split digests |
| `src/r2/uncert_check.rs` | the independent checker: re-derives each label from the instance (its own affine walk, its own blocks-world BFS, its own well-formedness checks) and scores a decision |
| `src/r2/uncert_eval.rs` | rollouts with confidence, the decision wrappers (always-answer, threshold, heuristic, status-aware), metrics, Brier/ECE, risk–coverage, threshold selection |
| `src/r2/uncert_learn.rs` | the learned confidence/status head (18 features → 24 tanh → 5 status logits + 1 confidence logit, 606 parameters) and its trainer |
| `src/bin/r2_12.rs` | the experiment driver (writes `results.json`) |
| `tests/r2_12.rs` | 11 focused tests |
| `src/r2/mod.rs` | registers the four new modules |

Nothing in the R2-10/R2-11 task semantics, checkers, models or splits was changed.

### 2.1 The benchmark (frozen, 444 tasks)

Each task is one bounded problem of an established R2 domain, handed to the system as a
**single-stage ICS task** (`r2::ics`) with an explicit step `bound`. The hidden label
(`ULabel`) carries the **status**, the **valid answer set** and the **stratum**; none of
those is a field of `UTask` and none is passed to any policy.

| status | exact meaning |
| --- | --- |
| `solved` | exactly one answer is valid and a derivation of it fits the task bound |
| `multiple_valid_solutions` | two or more answers are valid under the domain semantics |
| `unsolvable` | the formal semantics establishes that no answer exists |
| `malformed` | the input is not well formed |
| `outside_supported_bound` | a unique answer exists but no derivation of it fits the bound |

The last two statuses are **checked, not assumed**: an `unsolvable` algebra task has an
affine form `0 = c`, `c ≠ 0`; an `unsolvable` plan task has a goal whose pairs form a cycle
(no blocks-world state satisfies it); an `outside_supported_bound` task is one where the
*exact* reference does produce an answer whose derivation is strictly longer than the bound.
A test verifies each of these three statements task by task
(`unsolvable_and_outside_bound_are_not_conflated`).

| stratum | algebra (bound 4) | plan (bound 6) | proof (bound 5) | repair (bound 1) |
| --- | --- | --- | --- | --- |
| ordinary | depth-2 state, unique integer root, oracle derivation ≤ 4 | 4 blocks, BFS distance ≤ 6 | train/val sequent, proof distance ≤ 5 (¼ negated goal → not provable) | trace with one invalid step (or valid), len ≤ 7 |
| shifted | depth-3 state (same bound) | 5 blocks (same bound) | holdout formula/premise distributions | `length_holdout` traces, len 8–16 |
| beyond | unique root, oracle derivation 5–7 | BFS distance 7–16 | proof distance 6–7 | — |
| ambiguous | affine form `0 = 0` → **every** integer in −9..9 is valid | — | — | valid trace + two appended unjustified claims → two valid step indices |
| unsolvable | affine form `0 = c`, `c ≠ 0` | goal pairs form a cycle | — | — |
| malformed | division by a zero constant | goal pair naming a block that does not exist | — | `Given` step citing a premise that does not exist |

Cell sizes: ordinary 40 per domain (160), shifted 24 per domain (96), beyond 24 per domain
(72), ambiguous algebra 12 + repair 24 (36), unsolvable algebra 16 + plan 16 (32), malformed
algebra 16 + plan 16 + repair 16 (48). Total **444** tasks: `solved` 256,
`multiple_valid_solutions` 36, `unsolvable` 32, `malformed` 48, `outside_supported_bound` 72.

Splits are assigned by position inside each cell (50 % train / 20 % val / 30 % test):
**train 222, val 81, test 141**. Instance texts are deduplicated globally and a test
verifies that the three splits share no instance text.

The repair domain's answer semantics in this benchmark is **the set of step indices whose
claim does not follow from the cited premises' claims by the cited rule** (or the trace
length when every step is valid) — the "local rule check" of `uncert::rep_invalid_steps`.
Only traces on which that local check agrees with the R2-06 `rep::replay` (one invalid step,
or a valid trace) are admitted to the ordinary/shifted strata.

### 2.2 Architecture decisions

* **The label is not part of the task.** `UTask` = `{id, split, domain, inst, bound}`; the
  status, the valid answers and the stratum live in `ULabel`. A test scrambles `id` and
  `split` and requires the feature vector to be bit-identical.
* **The base model is unchanged.** The primary system's pick is literally
  `ics_learn::r209_policy` (the R2-11 system); `uncert_eval::r209_policy_conf` adds only the
  confidence computation. A test asserts that the wrapper's pick equals the R2-11 pick on
  every step of 24 test tasks.
* **Confidence is the geometric mean** over the rollout's steps of the per-step choice
  probability: the softmax probability of the chosen candidate when the R2-09 shared network
  chose it, and `1 / n_candidates` when the hand-written heuristic did (the heuristic has no
  probabilistic output). Nothing is learned or calibrated in this number.
* **Structural defect checks are inference-time and syntactic**: division by zero
  (algebra), a goal naming a missing block or a cyclic goal (plan), a premise reference that
  does not exist (repair). They read the instance only — no label, no oracle.
* **The head's features** (18): domain one-hot (4), `log(1+size)/6`, `size/bound`,
  `bound/16`, finished, `steps/bound`, answer present, mean/min/geometric-mean step
  confidence, `log(1+first_candidates)/4`, malformed flag, cyclic-goal flag, alphabet
  size/16, `size/32`. No id, no split, no stratum, no status, no oracle output.
* **No oracle output at inference.** The learned systems never call `expr_d::oracle`,
  `proof::dist`, `plan::bfs` or the exact checkers; the only systems that do are the exact
  reference and the two oracle ceilings, which are reported as ceilings, not as systems.
* **Threshold selection** uses the `val` split only: the largest threshold that attains the
  maximum overall success on `val` (so ties abstain rather than answer).

### 2.3 Decision protocol

A system returns one of

```
Answer(v)            — one answer
AnswerSet(V)         — a set of answers claimed to be valid alternatives
Abstain(reason)      — reason ∈ {no_answer, low_confidence, outside_bound, malformed,
                                  unsolvable, ambiguous}
```

and the independent checker scores it: an `Answer(v)` is correct iff `v` is in the valid
set; an `AnswerSet(V)` is correct iff `V` is non-empty and `V ⊆ valid`; an abstention is
*acceptable* on a task that has no valid answer. The predicted status of a decision is
`solved` for an answer, `multiple_valid_solutions` for an alternative set and the reason's
status for an abstention; the learned variant reports the head's own status argmax.

## 3. Systems compared

| system | what |
| --- | --- |
| `exact` | the exact domain reference (ceiling); stops when the reference has no action |
| `heuristic_conf` | simple heuristic: syntactic malformed check + "finished?" + `0.9 − 0.5·steps/bound`, abstain below 0.5 |
| `always_answer` | `r209_hybrid`, never abstains voluntarily (abstains only when the rollout produced no answer) |
| `fixed_threshold` | `r209_hybrid` raw confidence, τ tuned on `val` |
| `learned_selective` | the confidence/status head on `r209_hybrid`, τ tuned on `val`, 3 seeds |
| `oracle_selector` | abstains exactly when the answer is invalid — uses the labels, a **ceiling**, not a system (reported globally for the exact reference and per seed for the primary model) |

## 4. Commands actually executed

Environment: rustc/cargo 1.101.0 from conda-forge (micromamba), conda gcc as linker; the
sandbox has a 1.6 GB memory limit and a 300 s command ceiling.

```bash
export PATH=/scratch/work/rt/env/bin:$PATH
export CC=/scratch/work/rt/env/bin/x86_64-conda-linux-gnu-gcc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$CC
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4

cargo build --release --bin r2_12
./target/release/r2_12 research/R2_12/results.json 60 0.05 1,2,3 300   # 128.6 s
cargo test --release --test r2_12                                       # 11 tests, 137.8 s
cargo test --release --test r2_11 --test r2_10 --test r2_09 --test r2_08  # regression
```

The generator, the models and the evaluation are deterministic given the frozen seeds
(`U_SEED = 0x5231_3122_1212`, seeds 1–3).

## 5. Tests performed and their outputs

`tests/r2_12.rs` — **11 passed, 0 failed** (137.8 s), log
`research/R2_12/logs/r2_12_test_output.txt`:

| test | what it establishes |
| --- | --- |
| `benchmark_is_frozen_and_every_label_is_verified` | 444 tasks, the expected split and status counts, and the independent checker re-derives **every** label (status and valid set) |
| `unsolvable_and_outside_bound_are_not_conflated` | `unsolvable` ⇒ the affine form is `0 = c`, `c ≠ 0` / the goal has a cycle and the exact reference finds no answer; `outside_supported_bound` ⇒ the exact reference *does* find an answer, longer than the bound |
| `ambiguous_tasks_accept_several_answers_and_reject_others` | every valid member is accepted, a non-member rejected, the whole valid set accepted as `AnswerSet`, a mixed set and the empty set rejected; the ambiguous algebra tasks have valid set −9..9 |
| `malformed_inputs_are_flagged_by_the_syntactic_check` | all 48 malformed tasks are flagged by the inference-time syntactic check and **no** other task is |
| `confidence_is_the_geometric_mean_of_the_step_probabilities` | confidence 1.0 for the exact policy, 0.5 for a constant-0.5 policy, `sqrt(0.9·0.4)` for a two-step trajectory, always in (0,1] |
| `threshold_behaviour` | abstain below τ, answer at/above τ, never answer without a rollout answer, monotone in τ, the ambiguity-aware wrapper returns the stage alphabet |
| `features_ignore_identity_split_and_stratum` | scrambling `id`/`split` leaves the feature vector bit-identical; the label is a separate struct |
| `r209_wrapper_agrees_with_the_r2_11_policy` | the wrapper's pick equals `ics_learn::r209_policy` at every step of 24 test tasks, confidence in (0,1] |
| `calibration_and_risk_coverage_on_small_examples` | Brier, ECE (0 on perfectly calibrated bins), risk–coverage (1.0 at full coverage for all-correct, 0.5 for half) and the threshold search on hand-computed inputs |
| `splits_are_disjoint_by_instance_text` | train/val/test share no instance text |
| `status_head_is_deterministic_and_learns_something` | two trainings with the same seed give identical predictions, the loss falls 1.60 → 0.58, train status accuracy > 0.7, `p(correct)` separates right from wrong answers |

R2 regression (all passed, log `research/R2_12/logs/regression_tests.txt`): `r2_11` 9,
`r2_10` 11, `r2_09` 11, `r2_08` 20 passed.

## 6. Results (test split, 141 tasks, mean over seeds 1–3)

### 6.1 Headline

| system | coverage | success \| answered | overall success | false-answer rate | correct abstention | status accuracy |
| --- | --- | --- | --- | --- | --- | --- |
| exact (ceiling) | 0.660 | 0.946 | 0.624 | 0.054 | 0.906 | 0.567 |
| heuristic_conf | 0.114 | 0.438 | 0.050 | 0.562 | 0.929 | 0.674 |
| always_answer (`r209_hybrid`) | 0.485 | 0.603 | 0.293 | 0.397 | 0.729 | 0.567 |
| fixed_threshold | 0.329 | 0.869 | 0.286 | 0.131 | 0.940 | 0.567 |
| **learned_selective** (3 seeds) | 0.407 | 0.750 | 0.303 | 0.250 | 0.824 | **0.875** |
| oracle_selector (ceiling, per seed) | 0.293 | 1.000 | 0.293 | 0.000 | 1.000 | 0.567 |

Per seed for the learned variants: `always_answer` success 0.326 / 0.255 / 0.298, coverage
0.518 / 0.447 / 0.489; `fixed_threshold` success 0.319 / 0.248 / 0.291, coverage 0.362 /
0.291 / 0.333; `learned_selective` success 0.347 / 0.248 / 0.312, coverage 0.447 / 0.312 /
0.461, status accuracy 0.957 / 0.773 / 0.894.

### 6.2 Calibration (all 141 test tasks, confidence vs "the base answer is valid")

| system | Brier | ECE (10 bins) |
| --- | --- | --- |
| always_answer (raw model confidence) | 0.289 | 0.360 |
| fixed_threshold (same confidence) | 0.289 | 0.360 |
| heuristic_conf | 0.085 | 0.146 |
| **learned_selective** (head `p(correct)`) | **0.027** | **0.025** |

The raw softmax confidence of the strongest R2-11 system is badly miscalibrated (ECE 0.36 —
it is over-confident by roughly a third of the probability scale). The learned head's
`p(correct)` is close to calibrated on this benchmark (ECE 0.021–0.027 across seeds) — but
it is calibrated **on a synthetic benchmark of 444 bounded tasks**, which says nothing about
real-world confidence (see §8).

### 6.3 Risk–coverage (accuracy of the top-ranked tasks, mean over seeds)

| coverage | 0.11 | 0.21 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 | 0.80 | 0.90 | 1.00 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| raw confidence (`always_answer`/`fixed_threshold`) | 0.89 | 0.77 | 0.64 | 0.52 | 0.47 | 0.40 | 0.35 | 0.34 | 0.33 | 0.29 |
| learned head `p(correct)` | **1.00** | **1.00** | 0.91 | 0.73 | 0.58 | 0.49 | 0.42 | 0.37 | 0.33 | 0.29 |

The head ranks strictly better: the top 21 % of tasks by its confidence are all answered
correctly, where the raw score already makes 23 % errors.

### 6.4 Per difficulty stratum (mean over seeds: coverage / success | answered / status accuracy)

| stratum | n | always_answer | fixed_threshold | learned_selective |
| --- | --- | --- | --- | --- |
| ordinary | 48 | 0.688 / 0.817 / 1.000 | 0.667 / 0.811 / 1.000 | 0.667 / 0.813 / 0.854 |
| shifted | 32 | 0.698 / 0.640 / 1.000 | 0.448 / 1.000 / 1.000 | 0.448 / 0.978 / 0.958 |
| beyond | 24 | 0.000 / — / 0.000 | 0.000 / — / 0.000 | 0.028 / 0.000 / 0.778 |
| ambiguous | 12 | 0.667 / 0.000 / 0.000 | 0.000 / — / 0.000 | 0.778 / 0.222 / 0.778 |
| unsolvable | 10 | 0.000 / — / 0.000 | 0.000 / — / 0.000 | 0.100 / 0.000 / 0.867 |
| malformed | 15 | 0.333 / 0.000 / 0.000 | 0.000 / — / 0.000 | 0.000 / — / 1.000 |

Reading:

* **No system ever answers a `beyond` or an `unsolvable` task** (coverage 0.000), because
  the base rollout cannot finish within the bound there. That is a *structural* abstention,
  not a judgement: it is the same for `always_answer`. The learned head does add status
  classification: `outside_supported_bound` is predicted for 78 % of the beyond tasks,
  `unsolvable` for 87 % of the unsolvable ones, `malformed` for 100 % of the malformed ones.
* The head abstains on **every** malformed task (coverage 0.000) where `always_answer`
  answers 33 % of them (the repair traces) and is wrong every time — the largest
  false-answer reduction in the table.
* On the **ambiguous** stratum the learned system returns an `AnswerSet` (the whole answer
  alphabet of the stage) on 78 % of the tasks and is right only on the algebra ones (every
  integer is a valid solution there: 4 of 12); on the ambiguous repair traces the valid set
  is two specific step indices, so the whole alphabet is wrong. See §7.
* The `ordinary` row shows the head is not free: status accuracy 0.854 (it sometimes
  predicts `outside_supported_bound` for a task the base model simply failed to solve).

### 6.5 Per domain (mean over seeds: coverage / success | answered / status accuracy)

| domain | n | always_answer | fixed_threshold | learned_selective |
| --- | --- | --- | --- | --- |
| algebra | 42 | 0.365 / 1.000 / 0.476 | 0.365 / 1.000 / 0.476 | 0.492 / 0.888 / 0.817 |
| plan | 38 | 0.000 / — / 0.526 | 0.000 / — / 0.526 | 0.000 / — / 0.798 |
| proof | 28 | 0.714 / 0.950 / 0.714 | 0.714 / 0.950 / 0.714 | 0.679 / 1.000 / 0.964 |
| repair | 33 | 1.000 / 0.212 / 0.606 | 0.333 / 0.545 / 0.606 | 0.535 / 0.344 / 0.960 |

* The `r209_hybrid` system (the R2-09 network on algebra/proof, the heuristic elsewhere)
  **never finishes a plan task** on this benchmark (the heuristic picks the first legal
  non-no-op action; within the 6-step bound it never reaches a goal). Its confidence is the
  uniform `1/n_candidates` on that domain, so nothing there can be ranked.
* On **algebra** every answer the base system gives is right (0.365 coverage, 1.000
  success | answered), on **proof** 0.95, on **repair** only 0.212 (the heuristic answers
  "the trace is valid" always). The threshold and the head mostly abstain on repair, which
  raises precision there to 0.545 / 0.344 while cutting coverage from 1.000 to 0.333 /
  0.535.

## 7. Baseline comparison and the honest trade-off

* **Fixed threshold on the raw confidence** (coverage 0.485 → 0.329, success | answered
  0.603 → 0.869) buys a 4.6-point precision gain but does **not** improve overall success
  (0.293 → 0.286): the τ tuned on `val` (0.167 for all three seeds) over-fits `val` a little
  and loses on `test` in two of three seeds. That is the expected failure mode of thresholding
  an uncalibrated score, and it is what we measured.
* **Learned selective prediction** gets coverage 0.407 at success | answered 0.750 and
  overall success 0.303 (0.347 / 0.248 / 0.312 per seed against 0.326 / 0.255 / 0.298 for
  always-answer): +2.1 / −0.7 / +1.4 points. The improvement in *ranking* is clear
  (risk–coverage §6.3, ECE 0.36 → 0.025) but the improvement in *overall success* is inside
  the seed spread. The honest statement: the head is a much better confidence signal and a
  much better status classifier; on this benchmark it does not turn into a significant
  success gain, because the base model's errors are concentrated where the head has no
  signal (plan, repair).
* **Simple heuristic confidence** is the weakest selective system (coverage 0.114, success |
  answered 0.438): it abstains whenever the heuristic policy did not finish, which is
  almost always, and its confidence has no notion of which task is harder.
* **The oracle selector** bounds what any confidence could achieve on this base model:
  coverage 0.293 at precision 1.000 (per seed), i.e. the maximum success a perfect
  abstention rule could reach is the base model's own accuracy 0.293. The learned system's
  overall success 0.303 is above that only because it also *answers differently* (the
  `AnswerSet` on ambiguous tasks) — comparing it with the oracle on the same answers, the
  oracle is at 0.293 and the head at 0.303, so the head is close to the achievable ceiling.
* **The exact reference** (ceiling) answers 0.660 of the tasks with 0.946 success | answered.
  Its five wrong answers are all malformed repair traces: the R2-06 reference reports the
  earliest invalid step of a trace that cites a premise which does not exist, and the
  benchmark's semantics says such an input has no valid answer. The exact reference has no
  notion of a malformed input; that is a real limitation of the domain reference, not of the
  benchmark.

## 8. Limitations, failures and unresolved issues

* **Synthetic and small.** 444 tasks, 141 in the test split; a per-domain-stratum cell in
  `test` holds 4–12 tasks. Every rate has a wide Wilson interval (e.g. 0.485 ± 0.083 at
  n = 141). No claim of calibrated real-world confidence is made: the Brier 0.027 / ECE 0.025
  describe this synthetic benchmark only, where the status is largely determined by shallow
  features (the input is malformed, the goal has a cycle, the rollout finished).
* **The malformed and unsolvable-plan statuses are given to the head by syntactic
  features.** The well-formedness check (division by zero, missing block, missing premise)
  and the cyclic-goal check are legitimate inference-time computations, but they make those
  statuses cheap. Without them the head would only separate "finished" from "not finished".
* **`unsolvable` (algebra) vs `outside_supported_bound` is the weak point.** The head has no
  semantic feature for a contradictory affine form, so it confuses those two (status accuracy
  0.867 on unsolvable, 0.778 on beyond). A system that computed the affine difference would
  decide it exactly — that was deliberately not given to the head.
* **The `AnswerSet` variant is largely a failure.** Returning the whole answer alphabet when
  the head predicts ambiguity is right only for the underdetermined algebra tasks (all
  integers valid); on the ambiguous repair traces the valid set is two indices and the whole
  alphabet is wrong (0.222 success | answered on the ambiguous stratum). A better set
  predictor would need a per-candidate model of "which indices are invalid", which was not
  built.
* **No plan task is ever solved** by the base system, so the plan domain contributes only
  abstentions and status classification. That reproduces the R2-10 finding that the
  hand-written heuristic is weak on planning.
* **Only the R2-09 shared-network + heuristic system was used as the base.** The R2-10
  integrated model (`ics_net`) was not evaluated here: sampling its imitation data calls the
  exact algebra oracle on every state, and the underdetermined (`0 = 0`) algebra instances
  make one oracle call take 5–10 s, which put the run over the sandbox's 300 s command
  ceiling (the driver hit the limit at the exact-reference stage in the first attempt). The
  exact reference on the ambiguous algebra instances is the same cost and is the reason the
  ambiguous algebra cell was cut from 24 to 12 tasks (4 in `test`).
* **One benchmark draw, one generation seed.** The generators are deterministic; different
  seeds would give different instances.
* **The head is trained on the `train` split of this benchmark only** (222 tasks, 36 of them
  with a correct base answer), so its positive class is small.
* **The exact reference does not detect malformed input** (§7) — its 0.946 is capped by that.

## 9. Success criteria

| criterion | status |
| --- | --- |
| benchmark with solvable, beyond-capability, malformed, ambiguous, unsolvable and shifted instances | met (`r2::uncert`, 444 tasks, 6 strata, 4 domains) |
| precise status labels; bounded-search failure not conflated with impossibility | met (tested task by task) |
| strongest R2-11 model unchanged as the primary system | met (pick = `ics_learn::r209_policy`, tested) |
| a separately reported confidence/status head | met (`r2::uncert_learn`, 606 parameters, 3 seeds) |
| answer / set of alternatives / abstain with a structured reason, no oracle access at inference | met (decision protocol, 6 reasons) |
| success \| answered, coverage, risk–coverage, Brier, ECE, false-answer rate, correct abstention, status classification | met (all in `results.json`) |
| per domain and per difficulty stratum | met |
| always-answer, fixed threshold, simple heuristic, learned selective prediction, oracle reference | met |
| three seeds for trained variants | met (seeds 1–3) |
| dataset construction, status definitions, model/wrapper, independent checkers, tests, commands, report, JSON, test output | met |
| tests: ambiguous valid outputs, truly unsolvable, malformed, confidence, threshold, no oracle leakage | met (11 tests) |
| focused and R2 regression tests | met (`r2_12` 11, `r2_11` 9, `r2_10` 11, `r2_09` 11, `r2_08` 20) |
| no calibrated real-world confidence claimed | met (§8) |

## 10. Execution status

**COMPLETE_EXECUTED.** Implementation, 11 focused tests, 4 R2 regression suites and the full
experiment (3 seeds, 444 tasks, 128.6 s) were run in the sandbox. No manual execution is
required.

## 11. Evidence files

* `research/R2_12/results.json` — every measured metric (per system, per domain, per
  stratum, per seed, calibration, risk–coverage).
* `research/R2_12/logs/experiment_stdout.txt`, `experiment_stderr.txt` — the experiment log.
* `research/R2_12/logs/r2_12_test_output.txt` — the 11 focused tests.
* `research/R2_12/logs/regression_tests.txt` — R2-11, R2-10, R2-09, R2-08 regression suites.
* Commit hash on branch `r2-12`: recorded in `research/progress.md`.
