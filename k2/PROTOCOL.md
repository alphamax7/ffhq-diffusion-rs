# K2 — frozen experiment protocol (Cycle 009)

Pre-registered protocol for the MicroMind K2 experiment. Nothing here was chosen by
running a pilot: every value comes from the code as it stands (Cycle 008 head
`e44e818`) or is marked provisional. The machine-readable twin of this file is
`k2/EXPERIMENT_MANIFEST.json` (schema 1, cycle 9), validated by
`cargo run --release --bin k2 -- manifest --validate k2/EXPERIMENT_MANIFEST.json`.

**Gate:** no pilot, multi-seed training, OOD evaluation or test-set evaluation is
authorized in Cycle 009. `gate.pilot_authorized = false`.

## 1. The question and the three candidates

At a matched inference-compute budget, does repeatedly updating a compact latent state
(CLN-0) improve out-of-distribution directed-graph reachability over a full-sequence
Transformer (deep) and a recurrent full-sequence Transformer (looped)?

The nominal matched-compute candidate set — the triple `k2 match --tol 0.02` selects,
an exact match at 755,216 dense-equivalent MACs per example:

| family | configuration | parameters | MACs / example |
| --- | --- | ---: | ---: |
| CLN-0 | d 16, K 8, heads 2, cycles 14, ff 32, enc_hops 2 | 6,593 | 755,216 |
| Looped Transformer | d 16, heads 2, cycles 7, ff 32, enc_hops 2 | 3,329 | 755,216 |
| Deep Transformer | d 16, heads 2, layers 7, ff 32, enc_hops 2 | 16,257 | 755,216 |

Call this **matched dense-equivalent matrix-product MACs** (1 MAC = 2 nominal FLOPs:
1,510,432 nominal FLOPs per example). It is not matched total inference FLOPs, not
exact executed FLOPs, not equal hardware cost and not equal latency. The
graph-dependent encoder mode is reported separately and its adjacency additions are
never folded into the MAC total. Excluded from both modes: bias and residual
additions, LayerNorm, SiLU, softmax, the key mask, the masked mean readout and memory
movement. Parameter counts, training compute, inference MACs, latency, throughput and
peak memory are separate metrics.

## 2. Data (frozen, `k2-graph-v1`, file format `K2D1`)

A sample is a directed graph on `n <= 32` active nodes (`u32` bitmask rows), a source,
a target and a binary label (is the target reachable from the source).

| split | `n` | positive path lengths | `extra_per_node` | default samples |
| --- | --- | --- | ---: | ---: |
| train | 8–16 | 2, 4, 6, 8 | 0.8 | 10,000 |
| val | 17–23 | 2, 4, 6, 8 | 0.8 | 2,000 |
| test | 24–32 | 2, 4, 6, 8 | 0.8 | 2,000 |
| val_len | 16 | 10 | 0.8 | 2,000 |
| test_len | 16 | 12, 14 | 0.8 | 2,000 |
| stress | 24–32 | 12, 16, 20 | 0.8 | 2,000 |

- positives: a planted simple path of exactly `p` edges plus distractor edges, kept
  only when BFS returns exactly `p`;
- negatives: a degree-preserving two-edge rewire of the paired positive, kept only
  when the target is unreachable;
- samples are emitted in `(positive, negative)` pairs at indices `2i, 2i+1`;
- generation order is `train, val, test, val_len, test_len, stress` from one RNG seeded
  by `k2 gen --seed N`;
- the combined stress slice is scored separately and never merged into the graph-size
  accuracy.

Frozen: the generator recipe, the split definitions and the file format. The seed and
the per-split hashes are not stored in a `K2D1` file; `k2 audit` records them.

## 3. Training protocol

| field | value | status |
| --- | --- | --- |
| seeds | 1, 2, 3, 4, 5 (at least five, one per architecture per seed) | frozen |
| init seed | `--seed` | frozen |
| slot-map RNG | `seed ^ 0x5eed` | frozen |
| data-order RNG | `seed ^ 0x9e3779b97f4a7c15` | frozen |
| optimizer | AdamW, beta1 0.9, beta2 0.999, eps 1e-8, weight decay 0.01 | frozen |
| learning rate | 1e-3, constant (no warmup, no decay) | provisional |
| batch size | 32 | provisional |
| steps | 2000 | provisional |
| evaluation interval | 200 steps | provisional |
| gradient clipping | not implemented | **blocker** |
| early stopping | not implemented | **blocker** |
| checkpoint selection | final step (no validation-based selection) | **blocker** |
| test-set access | off: every pilot run passes `--no-test` | frozen |

All three families receive the same examples, the same slot map per seed and the same
labels; the shuffle order is drawn from the same seed. Training budgets are matched by
steps, batch size and data order — **not** by training compute, since the parameter
counts differ (6,593 / 3,329 / 16,257).

## 4. Evaluation protocol

- **Primary metric:** binary accuracy on the graph-size test slice (24–32 active
  nodes, path lengths 2, 4, 6, 8).
- **Secondary metrics:** reachable accuracy, unreachable accuracy, per-size bucket,
  per-path bucket, path-length extrapolation (`val_len`, `test_len`), combined stress,
  adversarial holdout, accuracy-versus-compute.
- Decision rule: `logit > 0` is reachable; a tie is not resolved in favour of either
  class.
- Aggregation: per-seed accuracy on the same frozen examples, then the mean over
  seeds. Per-seed and per-example predictions are kept so paired analysis can be
  reproduced.
- CLRS-30 is excluded from this cycle.
- The test split is read only after the protocol is frozen and all seeds are trained.

## 5. Statistical decision rule (provisional, from the research protocol)

CLN-0 must beat each neural baseline by at least **+5 percentage points** in mean paired
accuracy, with the 95 % interval of each paired difference entirely above zero, over at
least five independent seeds, and with the generator/oracle, leakage and shortcut checks
passing.

Resampling unit: the seed (cluster), then the example within the seed — a hierarchical
bootstrap, 10,000 resamples, 95 % percentile interval. Seed-example predictions are not
independent and are never pooled as if they were. Raw per-seed scores and intervals are
reported even when the criterion fails.

## 6. Audit obligations before the pilot

`k2 audit --data k2data --seed N --regen --out k2/audit_report.json` must report, for
every split: sample count, class balance, per-`n` and per-path buckets, invalid samples,
label and distance mismatches against the BFS oracle, degree-mismatched pairs,
unpaired samples, duplicate graphs, duplicate queries, relabelled duplicates (1-WL
fingerprint), cross-split leakage, and the degree-only shortcut baseline accuracy
(logistic regression on `n`, edges, density, source out-degree, target in-degree, mean
degree, max out-degree, max in-degree). It also re-derives the splits from the seed and
must report zero mismatches.

## 7. Unresolved blockers

1. `k2 train` evaluates the test split at the end of every run unless `--no-test` is
   passed; the pilot must pass it.
2. No gradient clipping, LR schedule, early stopping or validation-based checkpoint
   selection in `k2 train`.
3. Training budgets are matched by steps only; parameter counts differ.
4. Dataset seed and split hashes are not stored in `K2D1` files — fill `measured.*` from
   the audit report.
5. No adversarial holdout slice (cycles, distractor branches, high-degree endpoints,
   degree-matched graphs with differing reachability) exists in the generator.
6. Per-seed and per-example prediction artifacts are not saved by `k2 train` yet.
7. The audit has not been run in this cycle: the sandbox has no Rust toolchain; the user
   runs it on Windows.
8. Split sample counts are not frozen in the manifest: `k2 gen` defaults are
   10,000/2,000/2,000/2,000/2,000/2,000.

---

# Cycle 010 — final frozen protocol (supersedes §7)

This is the final cycle. **No Cycle 011 is planned.** The machine-readable twin is
`k2/CYCLE010_MANIFEST.json` (schema 2, cycle 10), its SHA-256 is in
`k2/CYCLE010_MANIFEST.sha256`, and the instruction commit is
`7a555fed16e43f5312ef88c1484cbc3f237177a5` on top of FFHQ `c160531`.

## What changed from Cycle 009

| item | Cycle 009 | Cycle 010 |
| --- | --- | --- |
| relabelled duplicates | 1-WL fingerprint only | exact directed colour-preserving isomorphism decides every candidate; the fingerprint only proposes them |
| provenance | command, env, seed | + per-split RNG start states, commit, audit SHA-256 |
| adversarial holdouts | none | four slices: `adv_cycles`, `adv_branch`, `adv_highdeg`, `adv_degmatch` (evaluation-only) |
| shortcut baseline | point accuracy | + fit split, deterministic fit note, 1000-rep example bootstrap 95 % CI |
| checkpoint selection | final step | best validation accuracy, earliest step on ties |
| predictions | not saved | `k2 eval` writes per-example predictions (`k2-pred-v1`) |
| test access | `k2 train --no-test` | + `k2 eval` refuses every held-out split (all but `train` and `val`) without `--allow-test` |
| statistics | described | `tools/k2_stats.py` implements the hierarchical bootstrap |

The frozen candidates are unchanged: CLN-0 d16 K8 heads2 cycles14 ff32 hops2 (6,593
params), Looped d16 heads2 cycles7 ff32 hops2 (3,329), Deep d16 heads2 layers7 ff32
hops2 (16,257) — 755,216 matched dense-equivalent matrix-product MACs per example
(1,510,432 nominal FLOPs at 2 FLOPs per MAC). Never call this matched total inference
FLOPs, equal executed work, equal latency or equal hardware cost.

## Gates

- **Gate A (integrity).** No cross-split duplicate or paired-variant leakage; BFS labels
  and path lengths correct; deterministic regeneration (0 mismatches); the audit report
  carries provenance and the exact verdicts on every 1-WL candidate; the shortcut
  baseline and the four adversarial slices are measured. Any failure stops the cycle as
  inconclusive (Outcome B).
- **Gate B (freeze).** Manifest and protocol hashed; the training fields are the ones in
  the manifest; checkpoint selection is validation-based; the test-access guard works;
  the pipeline is dry-run tested on synthetic data only.

## Order of operations (the commands are in `k2/REPRODUCE.md`)

1. `k2 gen --out k2data --seed 1` — six primary splits, then the four adversarial slices.
2. `k2 audit --data k2data --seed 1 --regen --out k2/audit_report.json --commit <SHA>`.
3. `k2 manifest --final --fill k2/audit_report.json --out k2/CYCLE010_MANIFEST.json`
   (fills `measured.*` from the audit; nothing is invented).
4. Training: 5 seeds × 3 families, `--no-test`, frozen configs
   (`--d 16 --heads 2 --ff 32 --hops 2`, `--k 8 --cycles 14` / `--cycles 7` / `--layers 7`).
5. `k2 eval` once per selected checkpoint on `test` and the secondary slices, with
   `--allow-test` for `test` / `test_len` only.
6. `python tools/k2_stats.py --pred-dir runs/pred --split test --out k2/stats_report.json`.

## Decision rule

CLN-0 must exceed **each** baseline by at least 5 percentage points in mean paired
accuracy on the graph-size test slice, with the 95 % interval of each paired difference
entirely above zero, at least five valid seeds per architecture, and Gate A passed. The
interval is a hierarchical bootstrap (seeds resampled as clusters, then examples within
the drawn seed; 10,000 replicates, seed `0x5eed0101`). A seed-only sensitivity analysis
is reported alongside. If the rule fails, say which component failed; an inconclusive
result is not evidence of equivalence.

## Terminal outcomes

- **A — completed experiment:** gates pass, ≥ 5 valid seeds per model trained and
  evaluated, predictions and statistics preserved, conclusion applies the rule above.
- **B — evidence-based inconclusive closeout:** a concrete blocker prevents valid
  execution; it is documented with evidence and no confirmatory claim is made.

The BPE `tests/bpe.rs` 272-vs-300 failure is unrelated and stays disclosed separately.
