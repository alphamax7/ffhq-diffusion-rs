# R2-09 — Report: cross-domain transfer and shared representations

**Task:** `reasoning/R2_09_TASK.md` (ai_research) · **Branch:** `r2-09` (from `r2-08` at `58dc916`)
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

Test whether a representation or reasoning procedure learned in one formal domain transfers
to another, and identify when a shared model helps or causes negative transfer.

Three previously established R2 domains are put behind **one typed interface** and **one
shared candidate encoder**, and four conditions are compared:

1. a **specialist** trained and tested inside one domain;
2. one **shared** model trained jointly on all three training domains;
3. the same shared trunk with **domain-specific output heads**;
4. **transfer**: pretrain on the other two domains, then (a) evaluate zero-shot on the
   target and (b) fine-tune on a fraction of the target training split, against a
   specialist trained from scratch on the same fraction.

Bounded hypothesis (fixed before the run): the three domains share operation-selection
structure but differ in semantics, so a shared model should be **close to** the specialists
and may beat them slightly through a larger effective sample, while **zero-shot** transfer
should be near chance and fine-tuning from a foreign pretraining should not clearly beat a
specialist from scratch.

Nothing here is evidence of general transfer: the three domains are small, synthetic and
bounded, and the parameter counts are in the thousands.

## 2. Domains (all established in earlier R2 tasks, semantics unchanged)

| domain | R2 task | state | typed operation | goal | exact reference | independent checker |
| --- | --- | --- | --- | --- | --- | --- |
| `algo` | R2-08 | walk / string / partial colouring | `goto(v)`, `rewrite(r,i)`, `assign(x,c)`, `stop` | the task goal | `alg::Oracle` (BFS over the product graph / bounded string space; backtracking colouring) | `alg_check::check` (own parser, own transitions) |
| `proof` | R2-04 | an open sequent of a proof frontier | a sequent-calculus rule | every goal closed | `proof::dist_bounded` + `optimal_rules` | `proof_check::check` (own formula parser, own rule validation) |
| `algebra` | R2-03 | an equation state `lhs = rhs` | a sound rewrite `ActD` | the solved form `var = const` | `expr_d::oracle` + `optimal_actions` | `expr_d::check_d::check_derivation` (own affine-difference arithmetic) |

No domain semantics, instance format, oracle or checker was changed for this task.

## 3. The common typed interface (`src/r2/transfer.rs`)

```
Task  = Algo(alg::Instance) | Proof(proof_gen::InstanceP) | Algebra(expr_d_gen::InstanceD)
World = Algo(alg::State)    | Proof(Vec<Seq>)            | Algebra(expr_d::StateD)
Op    = Algo(alg::Action)   | Proof(proof::Rule)         | Algebra(expr_d::ActD)
```

* `Task::start`, `Task::solved`, `Task::budget`; `encode(task, world, step)` returns the
  legal candidate operations and their feature vectors; `is_legal`, `step`, `acceptable`.
* The payload types are **domain enums with their own payloads** — no type information is
  erased. `is_legal` is false and `step` returns `Err` when the operation belongs to
  another domain (tested).
* The proof world is the list of open goals in depth-first order, so the same rollout loop
  applies to all three domains; a rule works on the first open goal and its subgoals take
  that goal's place.

### The shared candidate encoding (`D_IN = 58`)

* `0..3` — the **domain one-hot** (explicit, never inferred);
* `3..13` — the **common typed block**, defined identically for all three domains:
  legality of the candidate in the current state, candidate-list length, step-budget
  fraction, "operation leaves the state unchanged", "operation discharges the current
  goal", "state already solved", state size, candidate position in the canonical order,
  operation-kind index, "is the terminal `stop`";
* `13..58` — the **domain block**: the domain's own feature vector from the task that
  established it (`alg_learn::features` 45 slots, `proof_learn::features` 39 slots,
  `expr_d_learn::features` 30 slots), zero-padded to 45.

The three domains share the same 45 domain-block slots, so a shared weight has to serve
all three; the domain one-hot is the only thing that tells them apart. The domain blocks
are the encoders already validated in R2-03/04/08 (all three exclude oracle distances,
acceptable-action flags, split names and generator labels). No new feature was introduced
for this task.

## 4. Model, conditions, parameter budgets

One-hidden-layer tanh MLP `58 -> 48 -> 1`; the softmax over the candidate set is the
policy; training is imitation of the reference's **set-valued** acceptable-operation set
(loss `-log(sum_{a in S} p_a / |S|)`), momentum SGD (0.9), 15 epochs, lr 0.05, seeds 1, 2, 3.

| condition | trunk | read-out | parameters |
| --- | --- | --- | --- |
| specialist (per domain) | `48 x 58` + 48 | one head | **2881** |
| shared | same | one shared head | **2881** |
| shared + domain heads | same | three heads (48 + 1 each) | **2979** |

The specialist and the shared model have **exactly the same architecture and parameter
count**; the shared model sees the union of the three training sets, each specialist sees
one third of it. `equal_budget_accounting` asserts the counts.

Training examples (imitation states, from the **training splits only**):
`algo` 3000 (600 instances, reference rollouts plus one random first-step prefix),
`proof` 267 (120 instances, the R2-04 optimal-rule sets), `algebra` 969 (240 instances,
the R2-03 optimal-action sets) — 4236 in total.

## 5. Data and splits

| domain | manifest | train | held-out evaluation | harder held-out |
| --- | --- | --- | --- | --- |
| `algo` | `alg_gen::generate_manifest()` (R2-08, unchanged, 2000) | 600 | `test` 200 | `size_holdout` + `topology_holdout` 640 |
| `proof` | `proof_gen::generate_manifest()` (R2-04, unchanged, 860) | 300 (120 used for samples) | `val` 120 | `proof_depth_holdout` + `formula_composition_holdout` 140 |
| `algebra` | R2-09 manifest from `expr_d_gen::random_instance` (see below) | 240 | `test` 120 | test instances with optimal length ≥ 4: 84 |

The **algebra manifest is new in this task** and is the one thing that is not literally the
R2-03 manifest: `expr_d_gen::generate_manifest()` needs several minutes of oracle search
on one core (measured: > 170 s in the sandbox, killed by the 300 s command ceiling). R2-09
therefore draws a smaller manifest from the *same generator primitive*
(`expr_d_gen::random_instance`) with the *same acceptance filters* as the R2-03 `train`
split (≤ 9 nodes, not already solved, oracle optimum 3–5 steps, non-empty optimal
first-action set) and its own seed `SEED_ALGEBRA = 0x5239_3039_3031`, disjoint from the
R2-03 seed. Train and test use different seeds and share one global fingerprint set; the
driver prints and asserts a zero fingerprint overlap. The test digest is
`74137190d68e6c1f`.

`tests/r2_09.rs::splits_do_not_leak` asserts that the algo train/test keys, the proof
train/val fingerprints and the algebra train/test fingerprints are pairwise disjoint, and
that the algebra "hard" subset is a subset of the algebra test split.

**No oracle trace, acceptable-action set, test instance or holdout instance enters
training**: the training targets are computed only from the training splits.

## 6. Commands actually executed

```text
cargo build --release --lib
cargo build --release --bin r2_09
cargo test  --release --test r2_09
./target/release/r2_09 research/R2_09/results.json 15 0.05 1,2,3
cargo test  --release --test r2_0{0,1,1b,1c,4,5,6,7,8}
```

Environment: rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0 (conda-forge via
micromamba), `CARGO_PROFILE_RELEASE_LTO=off`, `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`
(the repository's `lto = "fat"`, `codegen-units = 1` release profile exceeds the 1.6 GB
memory limit of this sandbox — rustc aborts with `LLVM ERROR: out of memory`; the flags
change compile settings only, not the code).

## 7. Tests (`tests/r2_09.rs`, 11 tests, all pass in 87.3 s; `logs/test_output.txt`)

| test | what it establishes |
| --- | --- |
| `encoder_is_common_and_typed` | `D_IN = 3 + 10 + 45`; every candidate of every domain produces a vector of that width; the domain one-hot is exactly right; the legality slot equals the measured legality; an operation is always of its own domain |
| `typed_operations_do_not_cross_domains` | a proof rule is not legal in an `algo`/`algebra` world and `step` returns `Err`; same for the other cross pairs; the owning domain accepts its own operation |
| `step_matches_the_domain_transition` | the common `step` reproduces the domain transition exactly (`alg::apply`, `expr_d::apply`, `proof::apply_rule`) |
| `encoder_does_not_depend_on_the_split_label` | renaming the split/id leaves the encoding unchanged (no split or label leakage) |
| `the_oracle_set_is_inside_the_candidate_list` | every training target is a candidate the policy can actually score |
| `equal_budget_accounting` | specialist and shared have identical parameter counts (2881); heads = shared + 2 x 49 = 2979 |
| `scores_are_a_function_of_the_domain_and_the_features` | untied heads differ per domain, tied read-out does not |
| `splits_do_not_leak` | disjoint fingerprints across train/test for all three domains; the algebra hard subset is inside the test split |
| `reference_traces_are_accepted_by_the_domain_checkers` | the exact references' own traces are accepted by `alg_check` and `expr_d::check_d` |
| `evaluation_uses_the_independent_checker` | every evaluation path counts checker-accepted traces (`checker_ok <= success`), and validity ≤ 1 |
| `a_shared_model_learns_its_targets` | a joint training run on all three domains lowers the loss |

R2 regression suites (all pass, `logs/REGRESSION_TESTS.txt`): `r2_00` 16, `r2_01` 15,
`r2_01b` 11, `r2_01c` 6, `r2_04` 8, `r2_05` 11, `r2_06` 12, `r2_07` 16, `r2_08` 20.
`r2_02` (its generator aborts, see `progress.md`) and `r2_03` (its manifest test exceeds
the 300 s ceiling) were not run in this session.

## 8. Results (`research/R2_09/results.json`, `logs/EXPERIMENT_LOG.txt`)

Complete-rollout success (a rollout that finishes the task within the step bound **and**
whose trace the domain's independent checker accepts), mean over seeds 1, 2, 3. Every
successful rollout of the learned policies was accepted by its checker: `checker_ok ==
success` in every cell below.

### 8.1 Non-neural baselines on the same held-out splits

| domain | random legal | domain heuristic | exact reference |
| --- | --- | --- | --- |
| `algo` (`test`, n=200) | 0.120 | greedy 0.710 | 1.000 (by construction) |
| `proof` (`val`, n=120) | 0.233 | fixed rule preference 0.883, goal matching 0.650 | 1.000 |
| `algebra` (`test`, n=120) | 0.075 | kind preference 0.033, greedy 0.458 | 1.000 |

The exact reference is 1.000 by construction: its traces are accepted by the independent
checkers (`reference_traces_are_accepted_by_the_domain_checkers`). The learned models sit
far above the random baseline on every domain and above the domain heuristics on
`algebra` and `algo`; on `proof` the learned model (0.867–0.892) is **at or below** the
fixed rule preference (0.883) — the same negative finding as R2-04.

### 8.2 Within-domain held-out success, per condition (mean of 3 seeds)

| condition | algo | proof | algebra | macro |
| --- | --- | --- | --- | --- |
| specialist (own domain) | 0.963 | 0.867 | 0.975 | 0.935 |
| shared (one read-out) | 0.970 | 0.892 | 0.994 | 0.952 |
| shared + domain heads | 0.977 | 0.892 | 0.950 | 0.939 |

Per seed, shared: algo 0.980 / 0.965 / 0.965, proof 0.875 / 0.908 / 0.892,
algebra 1.000 / 0.983 / 1.000. Specialists: algo 0.960 / 0.970 / 0.960,
proof 0.858 / 0.883 / 0.858, algebra 1.000 / 0.983 / 0.942.

**Negative-transfer difference (shared − specialist)**: algo **+0.007**, proof **+0.025**,
algebra **+0.019**. With heads: algo +0.013, proof +0.025, algebra **−0.025**.

All three differences are within the seed-to-seed spread of the specialists (algo ±0.005,
proof ±0.013, algebra ±0.029): on this benchmark the shared model is **not** measurably
better than the specialists; it is at least not worse, except for the heads variant on
algebra, which is a genuine (small) negative transfer.

### 8.3 Harder within-domain splits (mean of 3 seeds)

| condition | algo hard | proof hard | algebra hard |
| --- | --- | --- | --- |
| specialist | 0.879 | 0.898 | 0.964 |
| shared | 0.904 | 0.862 | 0.992 |
| shared + heads | 0.895 | 0.869 | 0.929 |

The shared model is slightly ahead on `algo` and `algebra` and slightly behind on `proof`
— the same pattern as the main splits, again within seed noise.

### 8.4 Transfer: pretrain on the other two domains, evaluate zero-shot, then fine-tune

| target | zero-shot | fine-tune, full target split | fine-tune, 25 % of it | specialist from scratch, 25 % |
| --- | --- | --- | --- | --- |
| `algo` | **0.115** | 0.960 | 0.902 | 0.888 |
| `proof` | **0.128** | 0.864 | 0.875 | 0.875 |
| `algebra` | **0.000** | 0.953 | 0.928 | 0.989 |

* **Zero-shot transfer is near zero** (algo 0.115, proof 0.128 — both seed-dependent:
  proof is 0.000 / 0.000 / 0.383; algebra 0.000 on every seed). The pretrained policy does
  produce legal operations (validity is high) but it does not choose the right ones in an
  unseen domain.
* **Fine-tuning from the foreign pretraining does not beat a specialist from scratch**:
  at full data 0.960 / 0.864 / 0.953 against specialists 0.963 / 0.867 / 0.975; at 25 % of
  the data 0.902 / 0.875 / 0.928 against 0.888 / 0.875 / 0.989. The only positive cell is
  `algo` at 25 % data (+0.014), which is inside the seed spread (the per-seed values are
  0.910/0.885/0.910 for fine-tuning against 0.875/0.935/0.855 for scratch).
* So the **data-efficiency claim is not supported** by these three domains.

### 8.5 Parameter and data accounting

| condition | parameters | training examples |
| --- | --- | --- |
| specialist | 2881 | 3000 / 267 / 969 (one domain) |
| shared | 2881 | 4236 (all three) |
| shared + heads | 2979 | 4236 |
| transfer pretrain | 2881 | 1236 / 3969 / 3267 (the two source domains) |
| transfer fine-tune | 2881 | 3000 / 267 / 969 (target, full) or 750 / 67 / 242 (25 %) |

## 9. Success criteria

| requirement | status |
| --- | --- |
| at least three previously established R2 domains | met — `algo` (R2-08), `proof` (R2-04), `algebra` (R2-03) |
| common typed interface for state, goal/query, operation, result, without erasing types | met — `Task` / `World` / `Op` enums; cross-domain operations rejected (tested) |
| specialist, shared, shared + heads, transfer conditions | met — all four run |
| explicit parameter budgets and training-data accounting | met — §4, §8.5 |
| zero-shot and limited-data transfer | met — §8.4 (25 % fine-tune vs 25 % scratch) |
| target test examples or oracle traces never in training | met — samples only from training splits; `splits_do_not_leak`; the encoders hold no oracle field |
| within-domain held-out and cross-domain transfer splits, each domain separately, macro-average | met — §8.2–8.4 |
| three fixed seeds | met — 1, 2, 3 |
| exact domain checkers for all generated traces/results | met — every evaluation path runs the domain's independent checker; `checker_ok == success` in every cell |
| tests: domain isolation, typed-action validity, split leakage, equal-budget accounting, checker acceptance | met — §7 |
| focused and R2 regression tests | met — §7 |
| negative transfer reported as a result | met — heads/algebra −0.025; zero-shot ≈ 0; no data-efficiency gain |

## 10. Limitations, failures, unresolved issues

1. **The benchmark is close to saturated.** The specialists already reach 0.87–0.98, so
   the measurement cannot resolve a transfer effect of a few points; every within-domain
   difference in §8.2 is within the seed spread. A harder instance distribution (or fewer
   training examples) would be needed to make the comparison discriminative.
2. **The algebra manifest is not the R2-03 manifest** (§5): it is a smaller manifest drawn
   from the same generator primitive with the same filters and its own seed, because the
   full R2-03 manifest needs more than the 300 s command ceiling here.
3. **Only 120 of the 300 proof training instances were used** for imitation samples
   (`PROOF_INSTANCE_CAP`), because the R2-04 oracle (`optimal_rules`) is expensive per
   state. The proof domain therefore trains on 267 samples — an order of magnitude less
   than `algo` — so the proof numbers are the noisiest.
4. **Only one hidden width (48) and one training length (15 epochs) were tried**; no
   hyperparameter search. The conclusions are about this configuration only.
5. **The shared model's advantage, where it exists, is not explained**: the encoders are
   shared but the domain blocks are disjoint, so "sharing" here means a shared trunk and a
   shared read-out over a common 58-slot space, not shared token embeddings.
6. **Zero-shot transfer is measured only for whole domains**, not for individual
   operation types; the R2-08 `algo` domain itself contains four sub-tasks and its
   sub-task identity is part of the domain block, not of the common block.
7. The JSON written by the first run of the driver had signed `+0.0067` numbers (invalid
   JSON); the format string was fixed in `src/bin/r2_09.rs` and the run re-executed. The
   committed `results.json` is the output of the fixed binary.
8. As everywhere in this programme: three small synthetic domains, thousands of
   parameters, no claim of general transfer or general reasoning.

## 11. Execution status

**COMPLETE_EXECUTED.** Implementation, compilation, the 11 focused tests, the R2
regression suites and the full experiment (158 s wall clock, peak RSS 205.5 MiB) all ran
in this sandbox. No manual step is required to reproduce:

```bash
# with a Rust toolchain (rustc 1.101.0), from the repository root
cargo build --release --bin r2_09
cargo test  --release --test r2_09
./target/release/r2_09 research/R2_09/results.json 15 0.05 1,2,3
```

On a machine with ≥ 4 GB RAM the repository's default release profile works as is; in a
1.6 GB sandbox add `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`.
The run is deterministic (same seeds, same numbers on the two runs performed).

## 12. Evidence

| file | what |
| --- | --- |
| `research/R2_09/R2_09_REPORT.md` | this report |
| `research/R2_09/results.json` | measured results only (no estimates) |
| `research/R2_09/logs/EXPERIMENT_LOG.txt` | the full stdout of the experiment run |
| `research/R2_09/logs/test_output.txt` | the 11 focused tests |
| `research/R2_09/logs/REGRESSION_TESTS.txt` | the R2 regression suites |
| `src/r2/transfer.rs` | common typed interface, shared encoder, model, training, evaluation |
| `src/r2/transfer_gen.rs` | the three manifests (algo, proof reused; algebra drawn here) |
| `src/bin/r2_09.rs` | the experiment driver |
| `tests/r2_09.rs` | the 11 focused tests |
