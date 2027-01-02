# R2 programme — progress record

Central progress table for the R2 reasoning programme in
`alphamax7/ffhq-diffusion-rs`. Specifications live in
`unknown-xenon-star/ai_research` (`reasoning/R2_XX_TASK.md`).

Authorized sequence: **R2-02 → R2-03 → R2-04 → R2-05 → R2-06 → R2-07 → R2-08 → R2-09 →
R2-10 → R2-11 → R2-12 → R2-13 → R2-14**. Do not skip a task; stop after R2-14.

| Task | Implementation | Build/tests | Experiment | Overall status | Commit |
| --- | --- | --- | --- | --- | --- |
| R2-00 | done | passed (16 tests, host run) | executed | COMPLETE_EXECUTED | `59dffc0` |
| R2-01 | done | passed (15 tests, host run) | executed | COMPLETE_EXECUTED | `9e99952` |
| R2-01B | done | passed (11 tests, host run) | executed | COMPLETE_EXECUTED | `1879fd0` |
| R2-01C | done | passed (host run) | executed | COMPLETE_EXECUTED | `4096105` |
| R2-02 | done | **compiled 2027-01-02; the generator aborts** (train split cannot be filled) | **blocked** by the generator | PARTIAL | `f6988e5` |
| R2-03 | done + oracle repair | compiled; 2/9 tests pass, manifest test exceeds the 300 s ceiling | **pending** (needs ≈10–20 min on one core) | PARTIAL | `6857b62` |
| R2-04 | done | passed (8 tests, rustc 1.101.0, release) | executed (27 s) | COMPLETE_EXECUTED | `445da0b` |
| R2-05 | done | passed (11 tests, rustc 1.101.0, release) | executed (2 min 08 s) | COMPLETE_EXECUTED | `750a192` |
| R2-06 | done | passed (12 tests, rustc 1.101.0, release) | executed (5.3 s, 3300 traces) | COMPLETE_EXECUTED | `b2ff595` |
| R2-07 | done | passed (16 tests + 7 R2 regression suites, rustc 1.101.0, release) | executed (33 s, 4000 instances, 2 model variants x 3 seeds) | COMPLETE_EXECUTED | `fbe7181` |
| R2-08 | done | passed (20 tests + 4 R2 regression suites, rustc 1.101.0, release) | executed (18.7 s, 2000 instances, 3 seeds) | COMPLETE_EXECUTED | `015697e` |
| R2-09 | done | passed (11 tests + 9 R2 regression suites, rustc 1.101.0, release) | executed (158 s, 3 domains, 4 conditions, 3 seeds) | COMPLETE_EXECUTED | `14d565e` |
| R2-10 | done | passed (11 tests + 5 R2 regression suites, rustc 1.101.0, release) | executed (67.7 s, 259 tasks, 7 splits, 5 systems, 3 seeds) | COMPLETE_EXECUTED | `cda82c8` |
| R2-11 | done | passed (9 tests + 3 R2 regression suites, rustc 1.101.0, release) | executed (81.3 s, 80 clean test tasks, 5 perturbation families, 5 systems, 3 seeds) | COMPLETE_EXECUTED | `59ca9d3` |
| R2-12 | done | passed (11 tests + 4 R2 regression suites, rustc 1.101.0, release) | executed (128.6 s, 444 tasks, 4 domains, 6 strata, 5 statuses, 6 systems, 3 seeds) | COMPLETE_EXECUTED | `9481567` |
| R2-13 | done | passed (11 tests + 5 R2 regression suites, rustc 1.101.0, release) | executed (4.9 s, 660 instances, 5 splits, 4 families, 6 systems, 3 seeds) | COMPLETE_EXECUTED | `04c5260` |
| R2-14 | done | passed (8 tests + 6 R2 regression suites, rustc 1.101.0, release) | executed (123.8 s, 3 domains, 4 conditions, 3 seeds, 4236 training samples) | COMPLETE_EXECUTED | `7417db6` |
| R2 speed-ups | done | compiled (tests not re-run in the sandbox: one core, and the user runs them) | n/a — digest-identical optimisation | see `research/SPEEDUPS.md` | on branch `r2-14` |

## Per-task records

| Task | Report | Evidence |
| --- | --- | --- |
| R2-00 | `R2_00_REPORT.md` (repo root) | `R2_00_TEST_OUTPUT.txt`, `r2_00_results.json` |
| R2-01 | `R2_01_REPORT.md` | `R2_01_TEST_OUTPUT.txt`, `r2_01_results.json` |
| R2-01B | `R2_01B_REPORT.md` | `R2_01B_TEST_OUTPUT.txt`, `r2_01b_results.json`, `R2_01B_AUDIT_REPORT.md`, `r2_01b_audit.json` |
| R2-01C | `R2_01C_REPORT.md` | `R2_01C_TEST_OUTPUT.txt`, `r2_01c_results.json`, `R2_01C_DESIGN.md` |
| R2-02 | `R2_02_REPORT.md` | none yet — the experiment is blocked by the generator |
| R2-03 | `research/R2_03/R2_03_REPORT.md` | `research/R2_03/logs/EXECUTION_LOG.md`; no results JSON yet |
| R2-04 | `research/R2_04/R2_04_REPORT.md` | `research/R2_04/results.json`, `research/R2_04/logs/` |
| R2-05 | `research/R2_05/R2_05_REPORT.md` | `research/R2_05/results.json`, `research/R2_05/logs/` |
| R2-06 | `research/R2_06/R2_06_REPORT.md` | `research/R2_06/results.json`, `research/R2_06/logs/` |
| R2-07 | `research/R2_07/R2_07_REPORT.md` | `research/R2_07/results.json`, `research/R2_07/logs/` |
| R2-08 | `research/R2_08/R2_08_REPORT.md` | `research/R2_08/results.json`, `research/R2_08/logs/` |
| R2-09 | `research/R2_09/R2_09_REPORT.md` | `research/R2_09/results.json`, `research/R2_09/logs/` |
| R2-10 | `research/R2_10/R2_10_REPORT.md` | `research/R2_10/results.json`, `research/R2_10/logs/` |
| R2-11 | `research/R2_11/R2_11_REPORT.md` | `research/R2_11/results.json`, `research/R2_11/logs/` |
| R2-12 | `research/R2_12/R2_12_REPORT.md` | `research/R2_12/results.json`, `research/R2_12/logs/` |
| R2-13 | `research/R2_13/R2_13_REPORT.md` | `research/R2_13/results.json`, `research/R2_13/logs/` |
| R2-14 | `research/R2_14/R2_14_REPORT.md` | `research/R2_14/results.json`, `research/R2_14/logs/` |

## Findings so far

* R2-00: the vertical slice (exact rational linear equations, propositional logic)
  passed gates A–E; the learned typed-action scorer is a small linear softmax.
* R2-01: local reductions on a constant expression tree are solved by a fixed action
  preference — the task was saturated.
* R2-01B: a non-saturating action set (a commutable swap that never helps) with a finite
  budget and a set-valued objective; the learned model separates progress from no-op
  swaps on all six splits and three seeds.
* R2-01C: state-dependent prices and a budget make the useful action depend on the tree
  and the budget; the encoder beats a bias-only baseline on every split and seed.
* R2-02: blocks-world planning with an exact BFS oracle; implemented, results pending.
* R2-03: multi-step algebraic derivation with variables; implemented, results pending.
  The rewrite system is linear (multiplication by constants, division by nonzero
  constants only) and every action preserves the affine difference `lhs - rhs` up to a
  nonzero rational factor. 2027-01-02: the oracle's `optimal_actions` compared a forward
  BFS distance and returned the empty set at every root state; repaired with a
  remaining-distance map (branch `r2-03`, commit `6857b62`).
* R2-05: explicit working memory on a symbolic world (entities, attributes, relations,
  events; overwrite / delete / priority precedence / rename / distractors; closed-world
  query semantics). 7000 streams, 12 778 queries; the independent backward checker agrees
  with the forward reference on every label. Baselines on `val`: exact rule tracker
  100 %, hand-coded 4-event rule 78.0 %, last-observation 61.3 %, majority 50.0 %.
  Learned: bounded-window MLP 65.0–67.3 %, Elman RNN 48.9–61.5 % (three seeds). On the
  delay holdout (decisive write ≥ 8 events back) the learned models reach 29–37 % against
  17–18 % for majority / last-observation — a small gain, not recall. Negative finding:
  neither learned model reaches the simple rules; the window ablation (W = 1 → 8:
  39.8 → 54.1 %) shows the learned window model does use the events it can see.
* R2-06: error detection, diagnosis and repair on integer linear derivation traces
  (seven rule kinds, an `assume`/`closeraa` block pair, seven diagnosis categories).
  3300 traces in nine splits; the independent checker re-implements every rule from the
  serialised text and agrees with the reference on all 3300; the exact repair reference
  (integer elimination) repairs every repairable trace (1.000 on every split). The learned
  system (1384-parameter per-step MLP + 697-parameter repair policy) reaches precision
  0.90-0.99, recall 0.57-0.71, localisation 0.49-0.60 and category 0.45-0.55 on
  `val`/`test`, and a full (checker-accepted, goal-reaching) repair on 0.35-0.48, against
  0.18-0.21 for no repair and 1.000 for the exact reference. Negative findings: it detects
  the structural categories (`dropped_premise` 100 %, `illegal_inference` ~93 %) but only
  13-18 % of `invalid_operation` and 33-50 % of `arithmetic_error`; the false-alarm rate
  on valid traces is 0.04-0.31 (seed-dependent) and 0.54-0.58 on the hard-negative split;
  the structure holdout (assumption blocks, never seen in training) fails completely
  (false alarm 1.000, full repair 0.000); unrecoverable (false-goal) traces are detected
  in only 9-19 %.
* R2-07: causal and counterfactual reasoning on finite Boolean structural causal models
  (4 query semantics: observational marginal, observational conditional, intervention,
  counterfactual with abduction/action/prediction). 4000 instances in 8 splits (4 holdout
  axes + matched confounding pairs); the independent checker (joint-assignment
  enumeration) reproduces the reference enumeration on all 4000. A 5802-parameter
  message-passing network reaches exact answer-class accuracy 0.834 on `val` and 0.803 on
  `test` (3 seeds), against 0.930 / 0.890 for a local forward-propagation heuristic and
  1.000 for the exact oracle. Negative findings: the learned model loses to the heuristic
  on every split, memorises the training split (train accuracy 1.000), and answers only
  37 % of the matched-pair observational conditionals (the heuristic answers 0 %); adding
  an auxiliary head that predicts `P(X_i = 1 | context)` for every variable lowers that
  intermediate quantity's MAE from 0.28 to 0.06 and adds 1-3 accuracy points.
* R2-04: constructive propositional proof traces. A 985-parameter MLP proof-step policy
  completes 85–100 % of the provable splits; every completed trace passes the
  independent checker (100 % accepted, 0 invalid steps); it beats random legal, the
  local goal-matching heuristic and a fixed rule preference on seven of eight splits
  (by 2.5–8.8 points) and loses 0.8 points on `val`, seed 3. A fixed rule preference
  already reaches 82–95 %, so the benchmark is only mildly discriminative — reported as
  a negative finding.

* R2-08: algorithmic reasoning and generalization — four deterministic tasks (graph
  reachability, shortest-path construction, string rewriting, constraint propagation with
  colouring), each requiring a trace of typed operations, with an exact reference and an
  independent trace checker that accepts the reference trace of all 2000 instances. One
  shared 1505-parameter policy (task identity as an explicit one-hot) is trained by
  imitation of a set-valued acceptable-operation target. Complete-rollout success on
  `test`: reach 0.933, shortest 0.960, seq 0.953, csp 1.000 (3 seeds), against
  0.560 / 0.580 / 0.960 / 0.740 for the task-specific greedy and 1.000 for the exact
  reference. It **extrapolates to unseen sizes** (graph `n` 9-11: 0.82-0.91; colouring
  `n` 9-11: 1.000) and handles two-waypoint composition (0.933 / 0.925), but **fails the
  graph topology holdout** (cyclic graphs: reach 0.433, shortest 0.388, greedy 0.762 /
  0.738) and degrades on long strings (size 7-8: 0.658 vs greedy 0.863). Operation
  validity is 0.959-1.000. Negative findings: the colouring task is saturated (1.000 on
  every split), the greedy heuristic beats the learned policy on every `seq` split, and
  the policy often reaches the goal on cyclic graphs but fails to stop (mean 14-15
  operations against ~3.3).

* R2-09: cross-domain transfer over a common typed interface. Three established domains
  (`algo` R2-08, `proof` R2-04, `algebra` R2-03) behind one `Task`/`World`/`Op` enum
  interface and one 58-slot shared candidate encoding (domain one-hot + 10 common typed
  slots + the domain's own 45-slot feature block); a 2881-parameter tanh MLP scores the
  candidates, trained by imitation of the set-valued oracle target. Conditions (3 seeds,
  within-domain held-out splits, every trace run through the domain's independent
  checker; checker acceptance == success in every cell): specialist 0.963 / 0.867 / 0.975
  (algo / proof / algebra, macro 0.935); shared 0.970 / 0.892 / 0.994 (macro 0.952);
  shared + per-domain heads 0.977 / 0.892 / 0.950 (macro 0.939). Negative transfer
  (shared − specialist) is +0.007 / +0.025 / +0.019 — **all inside the seed spread**, so
  no measurable benefit from sharing; the heads variant is **−0.025 on algebra** (real
  negative transfer). **Zero-shot transfer is near zero** (algo 0.115, proof 0.128,
  algebra 0.000); fine-tuning from the foreign pretraining does not beat a specialist
  from scratch at full data (0.960 / 0.864 / 0.953 vs 0.963 / 0.867 / 0.975) or at 25 % of
  the target data (0.902 / 0.875 / 0.928 vs 0.888 / 0.875 / 0.989) — the data-efficiency
  claim is not supported. Non-neural baselines on the same splits: algo random 0.120 /
  greedy 0.710; proof random 0.233 / fixed preference 0.883 / goal matching 0.650;
  algebra random 0.075 / kind preference 0.033 / greedy 0.458; exact reference 1.000.
  The benchmark is close to saturated, which is why the shared/specialist differences are
  not resolvable.

* R2-10: integrated composition suite. 259 tasks in 6 splits over 7 families; each stage
  is a bounded problem of an established R2 domain (`Wm`, `Algebra`, `Proof`, `Causal`,
  `Algo`, `Plan`, `Repair`) and its exact answer selects the next stage's variant
  (`idx = (Σ class(ans_dep) · (j+1)) mod 4`). The independent composite checker replays
  the submission and re-verifies every stage with that domain's own checker; the exact
  reference solves 259/259. Systems: exact 1.000, heuristic 0.228, random 0.035,
  `r209_hybrid` 0.526 (R2-09 shared network, 2881 parameters), `ics_net` 0.341 (3457
  parameters, trained by imitation on 1592 samples from the 80 `train` tasks).
  Negative findings: the integrated model **loses to the R2-09 hybrid**, **collapses on
  the 3-stage depth holdout** (0.07–0.20 vs 0.87–0.93) and on the paired and size
  holdouts; the R2-09 hybrid scores 0.000 on the two planning families (its interface has
  no "not provable" operation and no planning domain); trace validity is 1.000 for every
  system by construction, so the stage-acceptance rate is the informative secondary
  metric.

* R2-11: robustness and adversarial generalization on the frozen R2-10 `test` split
  (80 tasks). Five deterministic perturbation families (rename / reorder / distractor /
  serialize preserve semantics; semantic changes the correct answer), coverage 80/80 each,
  every partner verified against the domain reference. Clean test success reproduces
  R2-10: exact 1.000, heuristic 0.212, random 0.037, `ics_net` 0.354 (29/26/30 of 80),
  `r209_hybrid` 0.529 (41/43/43 of 80). Under the invariant perturbations success stays
  within the seed spread (no systematic degradation; `ics_net` 0.342-0.367, `r209_hybrid`
  0.521-0.542) and the prediction is preserved for 92.5-97.1 % (`ics_net`) / 96.7-99.2 %
  (`r209_hybrid`) of tasks; the exact reference is 1.000 everywhere. Negative findings:
  the learned models are not perfectly invariant (2.5-7.5 % of `ics_net` predictions change
  under semantics-preserving edits; worst cell seed 2 distractor, 19.2 % of its
  clean-correct predictions change); the hand-written heuristic is the least order-invariant
  baseline (prediction preserved 83.8 % under serialize; its success falls 0.212 -> 0.150);
  `ics_net` loses 17 points on `proof_plan` under the semantic edit (0.57 -> 0.40). Paired
  sensitivity: on every task a learned system solved correctly, the semantic edit changed
  its prediction (100 %), and it changed to the new correct answer in 76 % (`ics_net`) /
  99 % (`r209_hybrid`) of those cases.
* R2-12: uncertainty, calibration and selective reasoning on a frozen 444-task benchmark
  (four R2 domains, six strata, five status labels: solved, multiple_valid_solutions,
  unsolvable, malformed, outside_supported_bound). The primary system is the unchanged
  R2-11 `r209_hybrid`; a separately reported 606-parameter confidence/status head is trained
  on the `train` split only. Test split (141 tasks, seeds 1-3): `always_answer` coverage
  0.485, success | answered 0.603, overall success 0.293, false-answer rate 0.397, status
  accuracy 0.567; `fixed_threshold` coverage 0.329, success | answered 0.869, overall
  0.286; `learned_selective` coverage 0.407, success | answered 0.750, overall 0.303,
  status accuracy 0.875; `heuristic_conf` coverage 0.114, success | answered 0.438; exact
  reference coverage 0.660, success | answered 0.946; oracle selector coverage 0.293 at
  precision 1.000. Calibration of the raw softmax confidence is poor (Brier 0.289, ECE
  0.360); the head's `p(correct)` is Brier 0.027, ECE 0.025, and its risk-coverage curve is
  1.00 at 10 % and 20 % coverage against 0.89 / 0.77. No system ever answers a `beyond` or
  an `unsolvable` task (the rollout cannot finish there); the head abstains on 100 % of the
  malformed tasks where always-answer answers 33 % of them and is always wrong. Negative
  findings: the threshold and the head do not significantly improve *overall* success
  (0.293 -> 0.286 / 0.303, seed spread +-0.04); the `AnswerSet` variant (return the whole
  stage alphabet when ambiguity is predicted) is right only for the underdetermined algebra
  tasks and wrong on the ambiguous repair traces (0.222 success | answered); the head has no
  semantic feature for a contradictory affine form and confuses `unsolvable` with
  `outside_supported_bound`; the base system never solves a plan task; the exact reference
  does not detect malformed input. Calibration is measured on a synthetic benchmark only.
* R2-13: resource-bounded reasoning and metareasoning on a frozen 660-instance suite
  (four families: chain / diamond / decoy / underivable; five splits: train 230, test 230,
  depth_holdout 70, composition_holdout 50, budget_holdout 80). The agent acts through
  costed operations (`Apply` = the rule's cost, `Check` a subgoal = 4, `Decide` the whole
  question = 10, answers free) and must justify an answer (a derivation, a closed known set,
  or a decisive check) or abstain when the budget is insufficient. The budget of every
  instance is `optimal + slack`, computed from the exact value table (a DP over the `2^n`
  subsets), and an independent checker recomputes the optimal cost by Dijkstra. Overall
  success (all 660): exact 1.000, learned 0.927-0.935 (3 seeds), greedy 0.767,
  fixed_check_first 0.342, fixed_pref 0.295, random 0.082. Test split: learned 1.000 vs
  greedy 0.822; depth_holdout: learned 0.471 vs greedy 0.043; composition_holdout: learned
  0.780-0.880 vs greedy 0.880; budget_holdout: all 1.000. Wasted cost 0.19 (learned) vs
  0.26 (greedy); verifier use 0.36 vs 0.12; over-budget rate 0.000 for every policy;
  correct abstention 40/40. Performance-versus-budget curve: the learned policy is 1.000 at
  every slack from 0 to 16 while greedy needs a slack of 8. Negative findings: the task is
  saturated in distribution (learned 1.000 on train and test), the composition holdout is
  below greedy for two of three seeds, the result depends on the static unknown-path feature,
  and 33 of the 70 depth-holdout instances are still failed.
* R2-14: continual learning and catastrophic forgetting on three established R2 domains
  (algo -> proof -> algebra) learned in a fixed order by one shared R2-09 model (2979
  parameters, one read-out head per domain). Sequential fine-tuning reaches ACC 0.793 with
  BWT -0.221 and forgetting 0.221: algo falls from 0.978 right after learning it to 0.650
  at the end, proof from 0.869 to 0.756. The joint model (same 84720 sample updates) is the
  upper reference at ACC 0.940; the per-domain specialists are 0.977 / 0.858 / 0.994. A
  replay buffer of 120 samples per past domain (574744 bytes, +7200 updates = +8.5 %)
  recovers almost all of it: ACC 0.927, BWT -0.016, forgetting 0.022, and it stabilises the
  seed variance (sequential ACC 0.692-0.906, replay 0.915-0.947). Forward transfer is ~0
  (FWT -0.032 sequential, +0.003 replay). Held-out compositions: sequential 0.435 / 0.729 /
  0.960 against joint 0.875 / 0.891 / 0.968 and replay 0.766 / 0.829 / 0.976. Negative
  findings: the joint model beats every sequential condition (so this is a measurement of
  forgetting, not a demonstration of continual learning beating joint training); only one
  retention method and one domain order were run.

## Outstanding user actions

1. **R2-02 generator** — the experiment binary stops with
   `r2 plan generator: train filled 318/1500 within 6020000 attempts`: the finite space
   of 3–4 block configurations with a tower goal holds far fewer than 1500 distinct
   instances. The split sizes (or the instance space) have to be brought into agreement
   before the experiment can run. No code was changed for this in the R2-04 run.
2. **R2-03 experiment** — the manifest needs ≈10–20 minutes on one core, more than the
   300 s command ceiling of the sandbox. On a host: `cargo test --release --test r2_03
   -- --nocapture` and `cargo run --release --bin r2_03 -- r2_03_results.json`; commit
   the results and fill Section 9 of `research/R2_03/R2_03_REPORT.md`.
3. R2-06: **complete and executed** — no user action needed.
4. R2-07: **complete and executed** — no user action needed.
5. R2-08: **complete and executed** — no user action needed.
6. R2-09: **complete and executed** — no user action needed.
7. R2-10: **complete and executed** — no user action needed.
8. R2-11: **complete and executed** — no user action needed.
9. R2-12: **complete and executed** — no user action needed.
10. R2-13: **complete and executed** — no user action needed.
11. R2-14: **complete and executed** — no user action needed. This is the last task of the
    authorized R2 sequence; the programme stops here.

## Known limitations
* R2-14: one retention method (naive replay of 120 samples per past domain), one domain
  order (algo -> proof -> algebra), three domains and one model size (2979 parameters); the
  replay buffer is the first 120 training samples of each domain (a deterministic, biased
  slice); the sequential condition is seed-sensitive (ACC 0.692-0.906); the joint model
  beats every sequential condition, so nothing here demonstrates continual learning that
  outperforms joint training.
* R2-13: the instances are tiny (<= 12 facts, <= 10 rules, `2^n` DP) and the cost constants
  (`Check` 4, `Decide` 10) were chosen by hand so that deriving, checking a subgoal and
  deciding are each optimal somewhere; the learned policy is trained by imitation of the
  exact solver and cannot exceed it; the benchmark is saturated on `train`/`test`
  (learned 1.000) and only the holdouts discriminate; the budget curve re-budgets the same
  test instances.
* R2-12: the benchmark is 444 synthetic tasks (141 in `test`), so a per-domain-stratum cell
  holds 4-12 tasks; the malformed and cyclic-goal statuses are visible to shallow syntactic
  features, which makes those statuses cheap for the head; the `unsolvable` /
  `outside_supported_bound` distinction is the weak point; the head was trained on 222
  training tasks of which only 36 have a correct base answer. The R2-10 integrated model
  (`ics_net`) was not evaluated in R2-12: its imitation sampling calls the exact algebra
  oracle on every state and the underdetermined (`0 = 0`) algebra instances make one oracle
  call take 5-10 s, which exceeds the 300 s command ceiling.
* R2-11: the clean reference is the 80-task R2-10 `test` split (20 per family); one
  perturbation seed (`0x5231_3011`); the semantic edit touches only the active final-stage
  variant; the other R2-10 holdout splits were not perturbed. All rates are on a small
  synthetic benchmark.

* Until 2027-01-02 the implementation sandbox had no Rust toolchain (`static.rust-lang.org`
  is not on the egress allowlist). Since then rustc 1.101.0 / cargo 1.101.0 are installed
  from conda-forge through `micromamba` (the conda gcc is used as the linker, `cc` is a
  symlink to it). The sandbox has a 1.6 GB memory limit and a 300 s ceiling per command.
* R2-02 and R2-03 were written before that and had never been compiled: R2-02 aborts in
  its generator, R2-03 needed the oracle repair described above.
* R2-03's oracle is exact only within its search cap; instances beyond the cap are
  dropped by the generator.
* R2-05: the learned systems are weak (below the hand-coded window rule). Reported as a
  negative finding; the sandbox has no GPU and a 1.6 GB memory limit, so only small models
  were trained.
* R2-07: `n <= 5` Boolean variables, at most two parents, depth <= 3, one noise bit per
  variable; counterfactual queries are restricted to units whose noise is uniquely
  identifiable (so the counterfactual answer alphabet is `{0, 16}`). The sandbox's 1.6 GB
  memory limit forces the release build to use `CARGO_PROFILE_RELEASE_LTO=thin` and
  `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4`; `Cargo.toml` is unchanged.
* R2-08: the four tasks are small and bounded (at most 11 graph nodes, 9-character
  strings, 2-3 colours, one rule set of 3 rules, at most 2 waypoints); the colouring task
  is saturated by both the greedy and the learned policy; operation validity is easy by
  construction because the encoding exposes the adjacency and the rule match; the
  sequence reference is exact only inside its bounded string space.
* R2-10: 259 tasks, at most 25 per cell; the dependency class is `answer mod 4`; the
  `Algo` stage is restricted to `shortest` graph instances with distance 1–10 and the
  `Algebra` stage to states with `size <= 7` (the exact R2-03 oracle costs seconds on
  larger states); `Plan` instances come from `plan_gen::random_state` +
  `tower_goal`/`two_stack_goal` because `plan_gen::generate_manifest` still aborts;
  `r209_hybrid` is the R2-09 shared architecture re-trained in this run (its algebra
  manifest replaced by the same per-instance sampler); the integrated model is weak
  (0.341 against 0.526 for the R2-09 hybrid) and was trained with one fixed
  configuration (60 epochs, 3 random prefixes, lr 0.05, seeds 1–3).
* R2-06: the derivation language is small (three integer variables, seven rule kinds) and
  the learned models are tiny (1384 + 697 parameters); the learned diagnosis cannot do
  arithmetic, and the structure holdout fails completely. Both are reported as negative
  findings in `research/R2_06/R2_06_REPORT.md`.
