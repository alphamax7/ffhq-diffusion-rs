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
