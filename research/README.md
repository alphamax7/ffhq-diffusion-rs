# R2 reasoning programme — implementation README

This file is maintained by the implementation agent for the R2 programme in
`alphamax7/ffhq-diffusion-rs`. (The MicroMind snapshot that used to be the whole
of this file follows below and is left untouched.)

## Objective

Test, with small and exactly checkable symbolic tasks, whether a compact learned model
can do the reasoning step itself — choose a legal action, a sound rewrite or a sound
inference — without search, and measure it against simple baselines and an exact oracle.

## Authorized sequence

**R2-02 → R2-03 → R2-04 → R2-05 → R2-06 → R2-07 → R2-08 → R2-09 → R2-10 → R2-11 →
R2-12 → R2-13 → R2-14.** Specifications live in `unknown-xenon-star/ai_research`
(`reasoning/R2_XX_TASK.md`); that repository is read-only for this agent.

## Task reports

| task | report | evidence |
| --- | --- | --- |
| R2-00 | `R2_00_REPORT.md` (repo root) | `R2_00_TEST_OUTPUT.txt`, `r2_00_results.json` |
| R2-01 | `R2_01_REPORT.md` | `R2_01_TEST_OUTPUT.txt`, `r2_01_results.json` |
| R2-01B | `R2_01B_REPORT.md` | `R2_01B_TEST_OUTPUT.txt`, `r2_01b_results.json`, `R2_01B_AUDIT_REPORT.md` |
| R2-01C | `R2_01C_REPORT.md` | `R2_01C_TEST_OUTPUT.txt`, `r2_01c_results.json`, `R2_01C_DESIGN.md` |
| R2-02 | `R2_02_REPORT.md` | none — experiment pending (see below) |
| R2-03 | `research/R2_03/R2_03_REPORT.md` | `research/R2_03/logs/EXECUTION_LOG.md` |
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

The per-task status table is in [`progress.md`](progress.md).

## Current progress

* R2-00 … R2-01C: executed, see their reports.
* R2-02: implementation only. On 2027-01-02 it was compiled for the first time and the
  experiment binary stops in the generator (the `train` split cannot be filled: the
  finite 3–4 block instance space holds far fewer than the 1500 requested instances).
  The experiment is still pending.
* R2-03: implementation plus an oracle repair on 2027-01-02 (the optimal-action set was
  empty at the root state). Two of its nine tests pass; the manifest test and the
  experiment need more than the 300 s command ceiling of the sandbox.
* R2-04: **complete and executed** — 8 tests pass, the experiment ran, results and logs
  are committed.
* R2-05: **complete and executed** — 11 tests pass, the experiment ran (2 min 08 s,
  7000 streams, 21 trained models), results and logs are committed.
* R2-06: **complete and executed** — 12 tests pass, the experiment ran (5.3 s, 3300
  traces, nine splits), results and logs are committed.
* R2-07: **complete and executed** — 16 tests pass, the experiment ran (33 s, 4000
  causal instances in 8 splits, two model variants × three seeds), results and logs are
  committed.
* R2-08: **complete and executed** — 20 tests pass, the experiment ran (18.7 s, 2000
  algorithmic instances in 7 splits, one shared 1505-parameter policy, three seeds),
  results and logs are committed.
* R2-09: **complete and executed** — 11 tests pass, the experiment ran (158 s, three
  domains × four conditions × three seeds), results and logs are committed.
* R2-10: **complete and executed** — 11 tests pass, the experiment ran (67.7 s, 259
  composite tasks in 6 splits over 7 families, 5 systems, three seeds), results and logs
  are committed. The exact reference solves 259/259; the integrated 3457-parameter model
  reaches 0.341 complete-task success against 0.228 for the hand-written heuristic, 0.035
  for random and 0.526 for the R2-09 shared network used on the domains it covers. The
  integrated model collapses on the 3-stage depth holdout (0.07–0.20).
* R2-11: **complete and executed** — 9 tests pass (plus R2-08/09/10 regression), the
  experiment ran (81.3 s, the frozen 80-task R2-10 `test` split × 5 perturbation families
  × 5 systems × 3 seeds), results and logs are committed. Coverage 80/80 per family;
  clean test success reproduces R2-10 (exact 1.000, heuristic 0.212, random 0.037,
  `ics_net` 0.354, `r209_hybrid` 0.529). Invariant perturbations leave success within the
  seed spread and preserve the prediction in 92.5–97.1 % (`ics_net`) / 96.7–99.2 %
  (`r209_hybrid`); the exact reference is invariant everywhere. Negative findings: the
  learned models are not perfectly invariant, the heuristic baseline is order-sensitive
  (prediction preserved 83.8 % under serialize; success 0.212 → 0.150), and `ics_net`
  loses 17 points on `proof_plan` under the semantic edit.
* R2-12: **complete and executed** — 11 tests pass (plus R2-11/10/09/08 regression), the
  experiment ran (128.6 s, 444 tasks over 4 domains × 6 strata × 5 status labels, 6 systems,
  3 seeds), results and logs are committed. Test split (141 tasks): always-answer
  coverage 0.485 / success | answered 0.603 / overall 0.293; fixed threshold 0.329 / 0.869
  / 0.286; learned selective prediction 0.407 / 0.750 / 0.303 with status accuracy 0.875;
  heuristic confidence 0.114 / 0.438; exact reference 0.660 / 0.946 / 0.624; oracle selector
  coverage 0.293 at precision 1.000. The raw softmax confidence is badly calibrated (Brier
  0.289, ECE 0.360) while the learned head's `p(correct)` is Brier 0.027 / ECE 0.025 with a
  much better risk–coverage curve. Negative findings: no significant gain in overall success
  from thresholding or from the head, the whole-alphabet `AnswerSet` is wrong on ambiguous
  repair traces, the head cannot separate `unsolvable` from `outside_supported_bound`, and
  the base system never solves a plan task.
* R2-13: **complete and executed** — 11 tests pass (plus R2-12/11/10/09/08 regression), the
  experiment ran (4.9 s, 660 instances over 4 families and 5 splits, 6 systems, 3 seeds),
  results and logs are committed. Overall success: exact 1.000, learned 0.927–0.935,
  greedy 0.767, fixed_check_first 0.342, fixed_pref 0.295, random 0.082. The learned policy
  reaches 1.000 on `test` against 0.822 for the greedy heuristic and 0.471 on the depth
  holdout against 0.043, wastes less budget (0.19 vs 0.26 cost units) and uses the decisive
  check three times as often (0.36 vs 0.12); no policy ever exceeds its budget and all
  abstain correctly on the 40 insufficient-budget instances. Negative findings: the task is
  saturated in distribution, the composition holdout is below greedy for two of three seeds,
  and the result depends on the static unknown-path feature.
* R2-14: **complete and executed** — 8 tests pass (plus R2-13/12/11/10/09/08 regression),
  the experiment ran (123.8 s, three R2 domains learned in the fixed order algo -> proof ->
  algebra by one shared 2979-parameter model, four conditions, three seeds), results and
  logs are committed. Sequential fine-tuning forgets: ACC 0.793, BWT −0.221, forgetting
  0.221 (algo 0.978 → 0.650, proof 0.869 → 0.756). The update-matched joint model is the
  upper reference at 0.940; the specialists are 0.977 / 0.858 / 0.994. Replay of 120
  samples per past domain (574 744 bytes, +8.5 % updates) reaches ACC 0.927, BWT −0.016,
  forgetting 0.022 and stabilises the seed spread. Forward transfer is ≈ 0; the held-out
  compositions show the same gap (algo hard 0.435 sequential vs 0.875 joint). Negative
  findings: the joint model beats every sequential condition, only one retention method and
  one domain order were run.

## Important findings

* R2-01 was saturated by a fixed action preference; R2-01B and R2-01C made the choice
  state-dependent.
* R2-07 (negative): on finite Boolean structural causal models a 5802-parameter
  message-passing network reaches exact answer-class accuracy 0.834 on `val` / 0.803 on
  `test`, below a local forward-propagation heuristic (0.930 / 0.890) and far below the
  exact enumeration oracle (1.000). On matched pairs where conditioning and intervention
  differ, the heuristic answers 0 % of the observational conditionals (it computes the
  interventional answer instead) and the learned model 37 % — both far from correct.
  The model memorises the training split (train accuracy 1.000). An auxiliary head that
  predicts `P(X_i = 1 | context)` for every variable lowers that intermediate quantity's
  MAE from 0.28 to 0.06 and adds 1–3 accuracy points.
* R2-05 (negative): on an explicit working-memory task the learned systems (bounded-window
  MLP 65–67 % on `val`, Elman RNN 49–62 %) do not reach the exact rule-based state tracker
  (100 %) or even a hand-coded 4-event rule (78 %). Across a delay of ≥ 8 events both stay
  near the last-observation baseline. The learned window model does use the events it can
  see (accuracy rises 39.8 → 54.1 % as its window grows from 1 to 8).
* R2-04: a small MLP proof-step policy (985 parameters) completes 85–100 % of the
  provable splits of a classical propositional sequent calculus, and every completed
  trace is accepted by an independent checker (100 % accepted, 0 invalid steps). It beats
  a random-legal policy, a local goal-matching heuristic and a fixed rule preference on
  seven of eight splits, by 2.5–8.8 points. A fixed rule preference already reaches
  82–95 %, so the benchmark is only mildly discriminative.

* R2-06: error detection, diagnosis and repair on derivation traces. The independent
  checker re-implements the rules from the serialised trace and agrees with the reference
  on all 3300 instances; the exact repair reference repairs every repairable trace. The
  learned system localises the earliest fault in 0.49-0.60 of `val`/`test` traces (chance
  0.10, syntax-only 0.27-0.34, exact checker 1.000) and produces a checker-accepted full
  repair on 0.35-0.48 (no repair 0.18-0.21, exact reference 1.000). Negative findings: it
  detects structural faults but almost no `invalid_operation` faults, its false-alarm rate
  is high and seed-dependent, the unseen assumption-block structure fails completely, and
  unrecoverable (false-goal) traces are detected in only 9-19 %.

* R2-08: algorithmic reasoning and generalization. Four deterministic tasks — graph
  reachability, shortest-path construction, string rewriting, constraint propagation on
  colourings — each a trace of typed operations with an exact reference and an
  independent trace checker (2000/2000 reference traces accepted). One shared
  1505-parameter policy with the task identity as an explicit one-hot, trained by
  imitation of a set-valued acceptable-operation target. `test` complete-rollout success:
  reach 0.933, shortest 0.960, seq 0.953, csp 1.000, against 0.560 / 0.580 / 0.960 /
  0.740 for the task-specific greedy and 1.000 for the exact reference. It extrapolates
  to unseen sizes (graph `n` 9-11: 0.82-0.91) and to two-waypoint composition (0.933),
  but fails the cyclic-graph topology holdout (reach 0.433, shortest 0.388, greedy 0.762
  / 0.738) and degrades on long strings (0.658 vs greedy 0.863). Operation validity
  0.959-1.000. Negative findings: the colouring task is saturated (1.000 everywhere), the
  greedy beats the learned policy on every `seq` split, and on cyclic graphs the policy
  reaches the goal but fails to stop (14-15 operations against ~3.3).

* R2-09: cross-domain transfer across `algo` (R2-08), `proof` (R2-04) and `algebra`
  (R2-03) behind one typed interface. Specialists 0.963 / 0.867 / 0.975, shared
  0.970 / 0.892 / 0.994, shared + domain heads 0.977 / 0.892 / 0.950 (macro 0.935 / 0.952
  / 0.939). The shared-minus-specialist differences (+0.007 / +0.025 / +0.019) are inside
  the seed spread; the heads variant loses 0.025 on algebra. Zero-shot transfer is
  ≈ 0 (0.115 / 0.128 / 0.000) and fine-tuning from a foreign pretraining does not beat a
  specialist from scratch at full or at 25 % of the target data. The benchmark is close to
  saturated (specialists at 0.87-0.98), which is the main limitation.

* R2-11: on the frozen R2-10 `test` split, all four semantics-preserving perturbation
  families (rename, reorder, distractor, serialize) leave the exact reference at 1.000 and
  the learned models' complete-task success within the seed spread; the prediction is
  preserved for 92.5–97.1 % of tasks (`ics_net`) and 96.7–99.2 % (`r209_hybrid`). The
  simple heuristic is the least invariant baseline (order-dependent candidate choice).
  A minimal answer-changing edit changes the prediction of every system that solved the
  clean task (100 %), landing on the new correct answer in 76 % (`ics_net`) / 99 %
  (`r209_hybrid`). Reported negative: the learned models still change 2.5–7.5 % of
  predictions under semantics-preserving edits.

## Outstanding experiments

1. **R2-02** — the generator cannot fill its `train` split; the split sizes must be
   brought inside the finite instance space before the experiment can run.
2. **R2-03** — run on a host that can afford the manifest (≈10–20 min, one core):
   `cargo test --release --test r2_03 -- --nocapture` and
   `cargo run --release --bin r2_03 -- r2_03_results.json`.

## Known limitations

* The sandbox that writes the code has a Rust toolchain only since 2027-01-02 (rustc
  1.101.0 from conda-forge via `micromamba`), a 1.6 GB memory limit and a 300 s ceiling
  per command.
* Every benchmark in this programme is small, synthetic and bounded; none of the results
  is evidence of general reasoning.

---

# MicroMind

Research prototype for testing whether recurrent latent-state computation improves
out-of-distribution directed graph reachability at matched inference FLOPs.

## Current status

**Cycle 010 status (2026-12-31):** all three K2 model families, audit tooling,
matched dense-equivalent MAC accounting, and final manifest/pipeline code are present
in the FFHQ implementation. The pasted Windows output reports 70/70 targeted K2 tests
passing, but it predates the latest observed FFHQ main commit. The audit reports
within-split relabelled duplicates, and the statistics script found zero trained seeds
for all three families. No confirmatory model result or architectural advantage has
been demonstrated. See [Cycle 010 evidence review](cycle-010-evidence-review.md).

Cycle 010 is the final planned cycle; no Cycle 011 is planned.

## Setup

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Representation

Each of 32 slots contains 32 adjacency values, a 32-dimensional one-hot node
identity, and source/target/active flags (67 values total). Active node identities
are sampled across all slots. Inactive slots have no active flag.

The identity vector is essential: adjacency column j refers to node identity j.
Without an explicit row-to-node association, a token collection can lose graph
structure when token order is not otherwise meaningful.

See [findings.md](findings.md), [procedure.md](procedure.md), and
[proof/claims-and-proof-status.md](proof/claims-and-proof-status.md).
