# R2-14 — Report: continual learning and catastrophic forgetting

**Task:** `reasoning/R2_14_TASK.md` (ai_research) · **Branch:** `r2-14` (from `r2-13`)
**Date:** 2027-01-02 · **Implementation commit:** recorded in `research/progress.md`
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

---

## 1. Objective and hypothesis

Measure whether a compact R2 model can acquire new formal reasoning domains sequentially
while retaining earlier capabilities under a fixed parameter and memory budget.

Bounded hypothesis, fixed before the run: one shared typed-action scorer trained on three
domains in a fixed order will show clear **catastrophic forgetting** — the accuracy on a
domain learned early falls after later domains are trained — and a small replay buffer will
recover most of it at a counted storage and compute cost, with the joint model as the
upper reference and the specialists as the per-domain reference.

## 2. Implementation summary

New code (Rust, no new dependencies):

| file | what |
| --- | --- |
| `src/r2/continual.rs` | the continual-learning protocol: the fixed domain order, the frozen suite (three domains' training samples + held-out sets), the four conditions (sequential, joint, specialist, replay), the per-step log, the replay buffer and its accounting, the accuracy matrix and the continual-learning metrics |
| `src/bin/r2_14.rs` | the experiment driver (writes `results.json`) |
| `tests/r2_14.rs` | 8 focused tests |
| `src/r2/mod.rs` | registers the new module |

Nothing in the R2-04 / R2-08 / R2-03 domains, their checkers or the R2-09 model was changed.

### 2.1 The domains and their exact checkers

Three established R2 families, each with its own independent checker (all reused, not
re-implemented):

| step | domain | source | checker |
| --- | --- | --- | --- |
| 1 | `algo` (R2-08 algorithmic traces) | `transfer_gen::algo_manifest` | `alg_check` (independent trace checker) |
| 2 | `proof` (R2-04 propositional sequent calculus) | `transfer_gen::proof_manifest` | `proof_check` via `proof_learn::evaluate` |
| 3 | `algebra` (R2-03 equation derivation) | `transfer_gen::algebra_manifest` | `expr_d_learn::evaluate` (independent derivation checker) |

Training data: the imitation samples of the R2-09 recipe from the **training splits only**
— algo 3000, proof 267, algebra 969 samples (4236 in total). Held-out evaluation:
algo `test` 200, proof `val` 120, algebra `test` 120. **Held-out compositions**: algo
`size_holdout + topology_holdout` 640, proof `proof_depth_holdout +
formula_composition_holdout` 140, algebra `hard subset` 84.

### 2.2 The model and the parameter budget

The R2-09 shared typed-action scorer: a 48-unit tanh trunk over the 58-wide candidate
feature vector and **one read-out head per domain** (`tied = false`).

| | parameters |
| --- | --- |
| shared trunk (48 × 58 + 48) | 2832 |
| three read-out heads (3 × (48 + 1)) | 147 |
| **total (every condition)** | **2979** |
| (the single-read-out variant, for reference) | 2881 |

Every condition — sequential, joint, specialist, replay — uses exactly this class and this
parameter count; the specialist also allocates the full 2979 parameters and simply never
trains the other heads.

### 2.3 The conditions

* `sequential` — one shared model: 20 epochs on algo only, then 20 on proof only, then 20 on
  algebra only. **No future-domain sample is read**: the per-step log records the domain of
  every sample used.
* `joint` — one shared model on the union of the three training sets, 20 epochs over the
  union, i.e. **exactly the same number of sample updates** (84 720) as the three sequential
  steps together. The upper reference.
* `specialist` — one fresh model per domain, 20 epochs on that domain only.
* `replay` — the sequential protocol plus a replay buffer of 120 samples per already-seen
  domain (the first 120 training samples of that domain). At step *d* the training set is
  the new domain plus the buffers of the earlier domains. Storage: **574 744 bytes** for
  240 samples (≈ 2.4 kB per sample). Compute: **+7200 sample updates** (+8.5 %).

### 2.4 Metrics

With `R[i][j]` = success on domain `j` after the first `i` domains of the order were
learned (`R[0]` = the untrained model, `T = 3`):

* `ACC = mean_j R[T][j]` — average retained performance;
* `BWT = mean_{j<T-1} (R[T][j] − R[j+1][j])` — backward transfer (negative = forgetting);
* `FWT = mean_{j>0} (R[j][j] − R[0][j])` — forward transfer against the untrained baseline;
* `forgetting = mean_{j<T-1} (max_i R[i][j] − R[T][j])`.

Success is **complete-rollout success** (the task is finished within its step bound and the
independent checker accepts the trace), exactly as in R2-09.

## 3. Commands actually executed

```bash
export PATH=/scratch/work/rt/env/bin:$PATH
export CC=/scratch/work/rt/env/bin/x86_64-conda-linux-gnu-gcc
export CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=$CC
export CARGO_PROFILE_RELEASE_LTO=thin CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4

cargo build --release --bin r2_14
./target/release/r2_14 research/R2_14/results.json 20 0.05 1,2,3 120   # 123.8 s
cargo test --release --test r2_14                                      # 8 tests, 130.3 s
cargo test --release --test r2_13 --test r2_12 --test r2_11 --test r2_10 --test r2_09 --test r2_08
```

The manifests and the imitation samples cost 80 s of the run; the three seeds 45 s.

## 4. Tests performed and their outputs

`tests/r2_14.rs` — **8 passed, 0 failed** (130.3 s), log
`research/R2_14/logs/r2_14_test_output.txt`:

| test | what it establishes |
| --- | --- |
| `domain_order_is_fixed` | the order is `algo → proof → algebra`; the sequential log follows it step by step |
| `no_future_domain_data_in_the_sequential_condition` | at step *i* the sequential condition sees **only** the domain learned at that step; every training sample carries its own domain and the three training sets have different digests |
| `equal_budget_accounting` | the joint model performs exactly the same number of sample updates as the three sequential steps (and the sequential count is the sum over the three domains); every condition has the same 2979 parameters; a specialist sees only its own domain and trains `epochs × |D_d|` updates |
| `replay_accounting` | the replay counts are 0, *r*, 2*r*; no step ever sees a future domain; the extra updates are exactly `epochs × 3r`; the stored bytes equal the bytes of the buffers actually held; a buffer holds one domain only |
| `deterministic_evaluation` | the same seed gives the same accuracy matrix and the same weights; evaluating a fixed model twice gives identical numbers (test and hard splits); a different seed gives a different model |
| `the_untrained_baseline_is_the_same_in_every_condition` | `R[0]` is the same untrained network in all four conditions |
| `metrics_are_correct_on_a_hand_built_matrix` | ACC, BWT, FWT, forgetting and the diagonal are checked against hand-computed values, including a matrix with no forgetting (BWT 0) |
| `the_suite_is_well_formed` | every domain has training samples and held-out sets; every sample has the documented 58-wide feature vector with the domain one-hot in the first three slots and nothing else there |

R2 regression (all passed, log `research/R2_14/logs/regression_tests.txt`): `r2_13` 11,
`r2_12` 11, `r2_11` 9, `r2_10` 11, `r2_09` 11, `r2_08` 20.

## 5. Results (three seeds, mean)

### 5.1 The accuracy matrix of the sequential condition

`R[i][j]` = complete-rollout success on domain `j` after the first `i` domains were learned.

| after learning | algo | proof | algebra | ACC |
| --- | --- | --- | --- | --- |
| nothing (untrained) | 0.000 | 0.064 | 0.197 | — |
| algo | **0.978** | 0.197 | 0.011 | — |
| algo, proof | 0.973 | **0.869** | 0.000 | — |
| algo, proof, algebra | **0.650** | **0.756** | **0.972** | 0.793 |

The model learns each domain well when it is presented (diagonal 0.978 / 0.869 / 0.972) and
then forgets: `algo` drops from 0.978 to 0.650 (**−32.8 points**) and `proof` from 0.869 to
0.756 (−11.3 points) after algebra is added.

### 5.2 Conditions

| condition | ACC | BWT | FWT | forgetting | final algo | final proof | final algebra |
| --- | --- | --- | --- | --- | --- | --- | --- |
| sequential | 0.793 | **−0.221** | −0.032 | **0.221** | 0.650 | 0.756 | 0.972 |
| replay (120/domain) | 0.927 | −0.016 | +0.003 | 0.022 | 0.933 | 0.864 | 0.983 |
| joint (upper reference) | **0.940** | 0.000 | +0.796 | 0.000 | 0.968 | 0.875 | 0.978 |
| specialist (per-domain) | — | — | — | — | 0.977 | 0.858 | 0.994 |

* **Forgetting is real and large** under plain sequential fine-tuning: ACC 0.793 against
  0.940 for the joint model (a 14.7-point gap) and BWT −0.221.
* **Replay recovers almost all of it**: ACC 0.927 (+13.4 points over sequential, within
  1.3 points of the joint upper bound), BWT −0.016, forgetting 0.022 — for 574 744 bytes of
  stored samples and 7200 extra sample updates (+8.5 %).
* **The specialists** bound each domain: 0.977 / 0.858 / 0.994. Sequential fine-tuning ends
  below the specialist on every domain (0.650 / 0.756 / 0.972); replay is at or above the
  specialist on algo and algebra and at it on proof (0.864 vs 0.858).
* **Forward transfer is essentially zero** (FWT −0.032 for sequential, +0.003 for replay):
  learning algo does not help proof, and learning proof does not help algebra. The joint
  model's +0.796 FWT is an artefact of the definition — it is trained on all three domains,
  so its "accuracy on a domain before that domain's step" is already its final accuracy.

### 5.3 Held-out compositions (hard splits, mean over seeds)

| condition | algo hard (640) | proof hard (140) | algebra hard (84) |
| --- | --- | --- | --- |
| sequential | 0.435 | 0.729 | 0.960 |
| replay | 0.766 | 0.829 | 0.976 |
| joint | 0.875 | 0.891 | 0.968 |
| specialist (its own domain) | 0.874 | 0.891 | 0.992 |

The gap is larger on the held-out compositions than on the plain test splits (algo hard
0.435 vs 0.766 vs 0.875): the forgetting is not only on the seen distribution.

### 5.4 Cost accounting

| condition | parameters | sample updates | replay samples used | replay storage |
| --- | --- | --- | --- | --- |
| sequential | 2979 | 84 720 | 0 | 0 bytes |
| joint | 2979 | 84 720 | 0 | 0 bytes |
| specialist (each) | 2979 | 20 × |D_d| | 0 | 0 bytes |
| replay | 2979 | 91 920 | 7200 | 574 744 bytes |

Equal parameter budget in every condition; the joint model is exactly update-matched to the
sequential one; the replay condition pays +8.5 % updates and 0.57 MB of storage.

### 5.5 Seed variation

| seed | sequential ACC | sequential BWT | replay ACC | replay BWT | joint ACC |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.906 | −0.058 | 0.919 | −0.026 | 0.944 |
| 2 | 0.692 | −0.389 | 0.947 | +0.022 | 0.932 |
| 3 | 0.780 | −0.216 | 0.915 | −0.043 | 0.945 |

The sequential condition is highly seed-dependent (ACC 0.692–0.906; the final algo accuracy
ranges 0.285–0.925), while replay is stable (0.915–0.947) — replay removes both the mean
forgetting and most of its variance. The joint model is stable at 0.932–0.945.

## 6. Success criteria

| criterion | status |
| --- | --- |
| at least three established R2 families with independent exact checkers | met (algo / proof / algebra, each scored by its own checker) |
| a fixed order, one domain revealed at a time | met (`ORDER`, tested) |
| sequential fine-tuning of one shared model | met |
| joint training as the upper reference, update-matched | met (84 720 updates in both) |
| specialist models per domain | met |
| one lightweight retention method with its storage and compute counted | met (replay: 574 744 bytes, +7200 updates) |
| explicit architecture and parameter budgets | met (2979 parameters in every condition) |
| the primary sequential condition never uses future-domain data | met (tested: the per-step `domains_seen`) |
| no task identity / split label / oracle answer leaks through metadata | met (the domain one-hot in the first three feature slots is the documented multi-task input; no split or answer feature — tested that those three slots carry only the one-hot) |
| per-domain accuracy before, right after, and after every later domain | met (the 4 × 3 accuracy matrix) |
| average retained performance, backward transfer, forward transfer, forgetting | met (ACC, BWT, FWT, forgetting) |
| parameter count, replay/storage cost, training compute | met |
| held-out compositions | met (hard splits for all three domains) |
| at least three fixed seeds | met (seeds 1–3) |
| tests: domain order, no future-data access, equal-budget accounting, replay accounting, deterministic evaluation | met (8 tests) |
| focused and R2 regression tests | met (`r2_14` 8, `r2_13` 11, `r2_12` 11, `r2_11` 9, `r2_10` 11, `r2_09` 11, `r2_08` 20) |
| a joint model beating sequential training is not claimed as continual learning | met (§7) |

## 7. Limitations, failures and unresolved issues

* **The joint model is the upper reference and it wins** (0.940 vs 0.793). The claim of this
  task is only the measurement: sequential fine-tuning forgets, replay largely prevents it.
  Nothing here shows continual learning that beats joint training.
* **Only one retention method** (naive replay of 120 samples per past domain) was
  implemented; a regularisation method (EWC-like) was not tried.
* **The replay buffer is the first 120 samples of each domain's training set**, not a
  reservoir sample, so it is a biased but deterministic slice.
* **The order is fixed** (algo → proof → algebra) and only one order was run; a different
  order could forget differently (the R2-09 splits were not designed for order effects).
* **Only three domains** and one model size (2979 parameters). Bigger models or a tied
  read-out could forget less; the tied variant was not evaluated here.
* **Forward transfer is ~0** and is measured only on the three fixed splits; the joint
  model's FWT is an artefact of the metric's definition, as noted.
* **The sequential condition is seed-sensitive** (ACC 0.692–0.906), so a single-seed run
  could have shown either "mild" or "severe" forgetting.
* **The domain one-hot is an input feature.** The model is told which domain it is solving
  (a multi-task interface with one head per domain, as in R2-09). That is a design choice of
  the R2-09 interface, not a leak of the answer or of the split; it is stated explicitly and
  tested that no other metadata enters the features.
* **Evaluation is on synthetic bounded tasks** with complete-rollout success; no claim about
  continual learning beyond these three families is made.

## 8. Execution status

**COMPLETE_EXECUTED.** Implementation, 8 focused tests, 6 R2 regression suites and the full
experiment (three seeds, four conditions, 123.8 s) were run in the sandbox. No manual
execution is required.

## 9. Evidence files

* `research/R2_14/results.json` — every measured metric (per condition, per seed, the
  accuracy matrices, the per-step logs, the cost accounting, the hard-split results).
* `research/R2_14/logs/experiment_stdout.txt`, `experiment_stderr.txt` — the experiment log.
* `research/R2_14/logs/r2_14_test_output.txt` — the 8 focused tests.
* `research/R2_14/logs/regression_tests.txt` — R2-13, R2-12, R2-11, R2-10, R2-09, R2-08.
* Commit hash on branch `r2-14`: recorded in `research/progress.md`.
