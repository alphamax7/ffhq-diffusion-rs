# R2-13 — Report: resource-bounded reasoning and metareasoning

**Task:** `reasoning/R2_13_TASK.md` (ai_research) · **Branch:** `r2-13` (from `r2-12`)
**Date:** 2027-01-02 · **Implementation commit:** recorded in `research/progress.md`
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

---

## 1. Objective and hypothesis

Test whether the system can allocate limited computation intelligently: choose when to
continue reasoning, which subproblem to investigate, when to verify, and when to stop or
abstain.

Bounded hypothesis, fixed before the run: on a derivation task with **explicit costs** the
right action depends on the instance's cost structure and on the remaining budget — a
cheap chain derivation, a costly but decisive check of the question, or closing the known
set to justify "no" are each optimal in different instances. A policy that only prefers
"looks like progress" actions (a greedy heuristic) should fail on the deep, expensive
instances where the decisive check is the only affordable route, and a small learned
policy over observable features should do better **if** its features let it estimate how
much work is left.

## 2. Implementation summary

New code (Rust, no new dependencies):

| file | what |
| --- | --- |
| `src/r2/meta.rs` | the environment: instances, rules with costs, the action set, legality, the cost model, the exact value table (a bottom-up DP over the `2^n` subsets of the known facts), the frozen generator and its splits |
| `src/r2/meta_check.rs` | the **independent budget-accounting checker**: its own legality rules, its own closure, its own derivability test and its own optimal cost (Dijkstra over the subset lattice instead of the bottom-up DP) |
| `src/r2/meta_learn.rs` | the 26 candidate features, the policy network (26 → 32 tanh → 1, 897 parameters), imitation training, the episode rollout, the baselines, the metrics |
| `src/bin/r2_13.rs` | the experiment driver (writes `results.json`) |
| `tests/r2_13.rs` | 11 focused tests |
| `src/r2/mod.rs` | registers the three new modules |

### 2.1 The environment and the cost model

A task is `(n facts, axioms, rules with costs, target, budget)`. The agent acts through
four kinds of computation:

| action | cost | effect |
| --- | --- | --- |
| `Apply(r)` | `rule.cost` (1–5) | legal when every premise of `r` is known; the conclusion becomes known |
| `Check(f)` | **4** | a costly but decisive check of one subgoal fact: `f` becomes known if it is derivable at all; never available for the question itself |
| `Decide` | **10** | a costly but decisive check of the whole question: the truth of “is the target derivable” is revealed and may be answered directly |
| `AnswerYes` / `AnswerNo` | 0 | legal only with a justification (see below) |
| `Abstain` | 0 | always legal; **justified exactly when the budget is insufficient** |

*Answer justification.* `AnswerYes` is legal when the target is known (a real derivation)
or after `Decide` when the truth is yes. `AnswerNo` is legal when the known set is **closed
under every rule** and does not contain the target, or after `Decide` when the truth is no.
An abstention is accepted only when the exact optimal cost of the instance exceeds its
budget. The checker re-derives all three conditions itself.

*Costs are primitive and reproducible*: they are integer units of rule applications and
decisive checks, not wall-clock time.

### 2.2 The benchmark (frozen, 660 instances)

Four structural families and five splits:

| family | structure |
| --- | --- |
| `chain` | axioms → `depth-1` subgoals → target, each step one rule |
| `diamond` | the target rule needs **two** subgoals (a join), so both must be obtained |
| `decoy` | the chain plus 4–6 cheap (cost 1) rules whose conclusions never reach the target — the misleading cheap actions |
| `underivable` | the rule that derives the target is removed: the only justified answer is “no”, obtained by closing the set (or by `Decide`) |

| split | instances | what it holds out |
| --- | --- | --- |
| `train` | 230 | the training distribution (depth 2–3, 8 facts, slack 0–2, cheap and expensive chains) |
| `test` | 230 | the same distribution, fresh instances |
| `depth_holdout` | 70 | derivations of depth 5 over 11 facts |
| `composition_holdout` | 50 | 11 facts, 6 decoys **and** a join together |
| `budget_holdout` | 80 | budgets far outside the training range (slack +4, +6 and −1, −2) |

**The budget is set relative to the exact optimal cost**: `budget = max(0, optimal + slack)`.
A slack of 0 means any wasted unit loses the episode; a negative slack means that only an
abstention is justified. 40 instances need an abstention. The optimal cost histogram over
the 660 instances is `[3: 22, 4: 34, 5: 55, 6: 150, 7: 168, 8: 84, 9: 57, 10: 90]`.

### 2.3 The exact solver

`Instance::value()` computes, for every subset `S` of the known facts,
`V[S] = 0` when the target is in `S` (answer yes) or `S` is closed without the target
(answer no), and otherwise
`min(DECIDE_COST, min_r cost(r) + V[S ∪ concl(r)], min_f CHECK_COST + V[S ∪ f] for derivable f ≠ target)`.
`2^n ≤ 4096` states, so the whole table is exact and cheap. The optimal cost of an instance
is `V[axioms]`; an action is *acceptable* at `S` when its cost plus `V` of the next state
equals `V[S]`. The exact reference policy takes the first acceptable action and abstains at
once when `V[S] > remaining`.

The independent checker recomputes the same quantity by **Dijkstra over the subset
lattice**, and re-implements the closure, the derivability test and the legality rules in
its own code. A test asserts the two agree on all 660 instances.

### 2.4 Architecture decisions

* **No oracle information in the policy.** The feature vector is a function of the
  instance's rules and costs, the state, the action and the step. It contains no value
  table entry, no optimal cost, no truth value and no hidden difficulty. A test scrambles
  the id and the split and requires the features to be bit-identical, and checks that
  changing the budget changes only the three budget slots.
* **The static structural features** are plain graph properties the agent can compute from
  the rules: whether a fact can reach the target at all, the fan-out, how many rules an
  action enables, and how many facts on a path to the target are still unknown.
* **Imitation of the exact solver**: the training target is the set of value-preserving
  actions (a set-valued cross-entropy), sampled along the optimal trajectory and after 2
  random prefixes. States whose budget cannot pay for any justified answer are labelled
  with the abstention action.
* **The environment refuses to overspend**: `apply` returns `Err` for an unaffordable
  action and the candidate list only offers affordable ones, so the over-budget rate is 0
  by construction — a test also drives an adversarial "most expensive affordable action"
  policy to confirm it.

## 3. Systems compared

| system | what |
| --- | --- |
| `exact` | the exact dynamic programme (reference) |
| `random` | uniform over the legal affordable actions (deterministic given the state) |
| `fixed_pref` | a fixed operation preference: answer if legal, else the cheapest applicable rule, else a check, else decide, else abstain |
| `greedy` | greedy immediate progress: score = 3·(reaches the target) + 0.5·(rules enabled) + 0.25·fan-out − cost; answers first, `Decide` only as a fallback |
| `fixed_check_first` | a non-adaptive fixed-budget strategy: pay for the decisive check whenever it is affordable |
| `learned` | the 897-parameter policy network, three seeds |

## 4. Commands actually executed

```bash
export PATH=/scratch/work/rt/env/bin:$PATH
export CC=/scratch/work/rt/env/bin/x86_64-conda-linux-gnu-gcc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$CC
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4

cargo build --release --bin r2_13
./target/release/r2_13 research/R2_13/results.json 150 0.03 1,2,3 2   # 4.9 s
cargo test --release --test r2_13                                     # 11 tests, 1.2 s
cargo test --release --test r2_12 --test r2_11 --test r2_10 --test r2_09 --test r2_08
```

Training recipe: 150 epochs, learning rate 0.03, momentum 0.9, 1394 imitation samples from
the `train` split only. The recipe was selected on the **train** split (train success 0.884
at 80 epochs / lr 0.05 against 1.000 at 150 / 0.03); the same settings are used for all
three seeds.

## 5. Tests performed and their outputs

`tests/r2_13.rs` — **11 passed, 0 failed** (1.19 s), log
`research/R2_13/logs/r2_13_test_output.txt`:

| test | what it establishes |
| --- | --- |
| `budget_accounting_never_exceeds_the_budget` | six policies, including an adversarial "most expensive affordable action" one, never spend more than the budget and never trigger the over-budget flag; the environment refuses an unaffordable action outright; the candidate list only holds affordable actions |
| `action_legality` | an answer is illegal before anything is known; `Check(target)` is illegal; a rule with an unknown premise is illegal; every candidate is legal and affordable; applying a rule makes its conclusion known and charges its cost; `Decide` is legal once; after `Decide` an answer is legal; a closed set without the target justifies “no” |
| `the_exact_solver_is_optimal_and_the_checker_agrees` | the DP and the checker's Dijkstra agree on the optimal cost of all 660 instances; the derivability test agrees; the exact policy succeeds everywhere, spends exactly the optimal cost when it answers and abstains at once (cost 0) when the budget is insufficient |
| `verification_justifies_an_answer` | `Decide` followed by an answer is accepted; a derivation with no decisive check is accepted; an answer with neither is rejected as illegal; after `Decide` the wrong answer is rejected |
| `abstention_is_justified_only_when_the_budget_is_insufficient` | abstaining on a tight instance is a success, on a loose one a failure; the exact policy abstains exactly on the 40 instances that need it |
| `termination` | a policy that always picks the cheapest non-terminal action still terminates within `MAX_STEPS`; every exact episode terminates |
| `hidden_labels_are_not_in_the_features` | the feature vector ignores the id and the split; every feature is finite; changing the budget changes only the three budget slots (no cost/value information leaks into the other 23) |
| `deterministic_evaluation` | the same policy gives the same episodes twice (including the random baseline); the generator is deterministic |
| `the_learned_policy_is_deterministic_and_beats_random` | two trainings with the same seed give identical episodes; the learned policy beats random by more than 20 points |
| `decoys_are_cheap_and_never_reach_the_target` | every rule that leaves the path to the target costs 1; only ≤ 7 facts can reach the target; on a derivable instance every axiom is on a path; an underivable instance has no rule deriving the target |
| `the_checker_rejects_illegal_and_over_budget_episodes` | an illegal action, a repeated `Decide` and an empty episode are rejected; the checker's cost agrees with the environment's; the cost constants are the documented 4 and 10 |

R2 regression (all passed, log `research/R2_13/logs/regression_tests.txt`): `r2_12` 11,
`r2_11` 9, `r2_10` 11, `r2_09` 11, `r2_08` 20.

## 6. Results

Success rate per split (a success is a **justified** answer that matches the truth, or a
justified abstention). `wasted` is the mean cost spent beyond the optimal cost.

| system | train (230) | test (230) | depth (70) | composition (50) | budget (80) | all (660) |
| --- | --- | --- | --- | --- | --- | --- |
| exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| random | 0.017 | 0.022 | 0.000 | 0.000 | 0.562 | 0.082 |
| fixed_pref | 0.217 | 0.217 | 0.014 | 0.280 | 1.000 | 0.295 |
| greedy | 0.826 | 0.822 | **0.043** | 0.880 | 1.000 | 0.767 |
| fixed_check_first | 0.161 | 0.170 | 0.500 | 0.840 | 0.912 | 0.342 |
| learned (seed 1) | 1.000 | 1.000 | 0.471 | 0.780 | 1.000 | 0.927 |
| learned (seed 2) | 1.000 | 1.000 | 0.471 | 0.780 | 1.000 | 0.927 |
| learned (seed 3) | 1.000 | 1.000 | 0.471 | 0.880 | 1.000 | 0.935 |

Efficiency and verification, all 660 instances (seed 1 for the learned policy):

| system | compute used (spent / budget) | wasted cost | verifier use | over-budget rate | correct abstention |
| --- | --- | --- | --- | --- | --- |
| exact | 0.815 | 0.000 | 0.345 | 0.000 | 40/40 |
| random | 0.853 | 0.736 | 0.824 | 0.000 | 40/40 |
| fixed_pref | 0.865 | 0.385 | 0.017 | 0.000 | 40/40 |
| greedy | 0.878 | 0.259 | 0.117 | 0.000 | 40/40 |
| fixed_check_first | 0.347 | 0.280 | 0.282 | 0.000 | 40/40 |
| learned | 0.875 | 0.192 | 0.362 | 0.000 | 40/40 |

Per family, overall success (seed 1 for the learned policy): `chain` exact 1.000 /
greedy 0.667 / learned 0.970; `diamond` 1.000 / 0.721 / 0.929; `decoy` 1.000 / 1.000 /
1.000; `underivable` 1.000 / 0.844 / 0.812.

### 6.1 Performance versus budget

The same 230 test instances re-evaluated at `budget = optimal + slack` for eight slack
values (success rate):

| slack | −2 | −1 | 0 | 1 | 2 | 4 | 8 | 16 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| exact | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| random | 1.000 | 1.000 | 0.000 | 0.000 | 0.213 | 0.143 | 0.261 | 0.361 |
| fixed_pref | 1.000 | 1.000 | 0.217 | 0.217 | 0.348 | 0.830 | 1.000 | 1.000 |
| greedy | 1.000 | 1.000 | 0.752 | 0.822 | 0.848 | 0.904 | 1.000 | 1.000 |
| fixed_check_first | 1.000 | 1.000 | 0.087 | 0.148 | 0.287 | 0.787 | 1.000 | 1.000 |
| learned (3 seeds) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

At a negative slack every system “succeeds” because the only affordable action is an
abstention, which is then justified — the curve's interesting region is slack ≥ 0, where
the budget must cover the whole computation. There the learned policy is flat at 1.000
while the greedy heuristic needs a slack of 8 before it stops wasting budget on the chain.

### 6.2 Reading

* **The greedy heuristic is beaten where it matters.** On the training distribution the
  learned policy reaches 1.000 against 0.822 for greedy, and on the depth holdout 0.471
  against 0.043: the greedy heuristic never chooses the decisive check (its immediate
  progress score always favours an `Apply`), so on a depth-5 chain whose derivation costs
  10–14 it burns the budget and fails. The learned policy has learned the cost trade-off
  (its verifier use is 0.36 overall, 0.54 on the depth holdout).
* **The fixed strategies are clearly worse.** The fixed operation preference (0.295),
  the fixed-budget "always pay for the decisive check" strategy (0.342) and random (0.082)
  all fail: one never decides, the other decides too early (it pays 10 out of a budget of
  4–8 and then cannot afford anything else).
* **Abstention is right everywhere.** All systems abstain correctly on the 40 instances
  whose budget cannot pay for a justified answer; `fixed_pref` and `greedy` get their
  budget-holdout score (1.000) almost entirely from those.
* **The learned policy spends less than greedy** (wasted 0.19 vs 0.26 cost units) and uses
  the verifier three times as often (0.36 vs 0.12) — the metareasoning behaviour the task
  asks for.
* **Seed variation is small** on the splits that matter: test 1.000 for all three seeds,
  depth 0.471 for all three, budget 1.000 for all three, composition 0.780 / 0.780 / 0.880.

## 7. Success criteria

| criterion | status |
| --- | --- |
| deterministic tasks with explicit computational budgets, operations with known costs | met (`r2::meta`, 660 instances, costs in rule applications / checks) |
| easy, deeper, misleading cheap actions, costly decisive checks, subgoal dependencies, insufficient budgets | met (families `chain` / `diamond` / `decoy` / `underivable`; `Check` and `Decide`; a join; 40 insufficient budgets) |
| correct output = a valid solution or a justified budget-exhausted status | met (justification is checked, not assumed) |
| exact solvers and a budget-accounting checker independent of the learned policy | met (DP vs Dijkstra; the checker re-implements legality, closure and truth) |
| costs in primitive reproducible units | met (integer units; no wall-clock in the results) |
| every operation verified, no policy exceeds its budget | met (tested, including an adversarial policy; over-budget rate 0.000) |
| the policy sees state, goal, remaining budget and legal actions; no oracle distance, future outcomes or hidden difficulty | met (26 features, tested for id/split/budget leakage) |
| complete episodes without oracle rescue | met (every episode is a full rollout scored by the checker) |
| hold out task compositions, dependency depth, budget ranges, budget-dependent choices | met (`depth_holdout`, `composition_holdout`, `budget_holdout`, the budget curve) |
| random, fixed preference, greedy progress, fixed-budget search, exact, learned | met (6 systems) |
| success at matched budgets, compute consumed, solution quality, verifier use, wasted budget, over-budget rate, correct abstention, curves, three seeds | met (all in `results.json`) |
| solution quality separated from computational efficiency | met (success rate vs compute used / wasted cost / verifier use) |
| focused and R2 regression tests | met (`r2_13` 11, `r2_12` 11, `r2_11` 9, `r2_10` 11, `r2_09` 11, `r2_08` 20) |

## 8. Limitations, failures and unresolved issues

* **Saturated in distribution.** The learned policy reaches 1.000 on `train` and `test`;
  the benchmark is no longer discriminative there (the holdouts and the budget curve are).
  The 26 features include a static count of the unknown facts that lie on a path to the
  target, which is what made the decide-versus-derive trade-off learnable: with the
  24-feature vector without it, the same recipe at 80 epochs / lr 0.05 reached 0.796 on
  test and 0.014–0.043 on the depth holdout, i.e. the result depends on that structural
  feature. This is reported as a finding, not hidden.
* **`depth_holdout` is the only hard split** and the learned policy gets 0.471 there: 33 of
  the 70 deep instances are still failed, mostly by choosing a derivation that is too
  expensive for the remaining budget.
* **`composition_holdout` is 0.780 / 0.780 / 0.880**, below the greedy heuristic's 0.880
  for two of the three seeds — a genuine negative result: on the combined
  (join + 6 decoys + 11 facts) composition the learned policy does not generalise better
  than the simple heuristic.
* **The learned policy is trained by imitation of the exact solver.** It cannot exceed it
  and it inherits its notion of "justified"; the task is not an exploration problem.
* **The cost model is fixed** (`Check` 4, `Decide` 10) and chosen by hand so that all three
  strategies (derive, check a subgoal, decide) are optimal in some instances. Different
  constants would move the decision boundaries.
* **The instances are tiny** (≤ 12 facts, ≤ 10 rules, `2^n` DP); the claim is budget-aware
  control on these defined tasks, not universal efficient reasoning.
* **The budget curve is computed by re-budgeting the same test instances**, so the points
  are paired but not independent.
* **Two early implementation bugs** were found and fixed by the tests during this run: the
  DP allowed a decisive check of the question itself at cost 4 (which made the exact
  reference's value table inconsistent with its legal actions, and dropped the exact
  policy's success to 0.395), and the exact policy abstained after a `Decide` because the
  value table has no decided state. Both are covered by tests now.

## 9. Execution status

**COMPLETE_EXECUTED.** Implementation, 11 focused tests, 5 R2 regression suites and the
full experiment (660 instances, 6 systems, 3 seeds, 4.9 s) were run in the sandbox. No
manual execution is required.

## 10. Evidence files

* `research/R2_13/results.json` — every measured metric (per system, per split, per family,
  per seed, the budget curves).
* `research/R2_13/logs/experiment_stdout.txt`, `experiment_stderr.txt` — the experiment log.
* `research/R2_13/logs/r2_13_test_output.txt` — the 11 focused tests.
* `research/R2_13/logs/regression_tests.txt` — R2-12, R2-11, R2-10, R2-09, R2-08 regression.
* Commit hash on branch `r2-13`: recorded in `research/progress.md`.
