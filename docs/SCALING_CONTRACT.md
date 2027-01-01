# Scaling and Evaluation Contract (F15)

**Task:** F15 — Evaluation and Scaling
**Module:** `src/scaling/` (6 files)
**Tests:** `tests/scaling.rs` (19 tests)
**Example / experiment:** `examples/scaling_report.rs`

This document records what the evaluation and scaling layer is, what it measured on the
machine that ran it, and what the measurements do and do not support. It is the evidence
half of the task's acceptance criteria ("produce scaling curves and a resource report;
justify the next scale step from evidence; do not claim improvement unless uncertainty
and matched compute support it").

---

## 1. What the layer contains

| file | contents |
| --- | --- |
| `hardware.rs` | `detect` → `HostCapabilities` (CPU threads, host memory, CUDA device or the reason there is none, peak GPU memory and why it is not measured), `safe_defaults`, `optimizer_state_bytes`, `parameter_bytes` |
| `volume.rs` | `stages` (the four dataset volumes), `build`, `stats` → `DatasetStats`, `frozen_benchmark` → `FrozenBenchmark`, `contamination_against` |
| `metrics.rs` | `evaluate_extended` → `ExtendedReport`: exact match, slot accuracy, calibration (ECE + Brier), permutation consistency, paraphrase count, per-domain / per-template / per-difficulty rows, error taxonomy; `permute_problem`, `permuted_examples`, `metadata` |
| `stats.rs` | `bootstrap_ci`, `paired_bootstrap`, `wilson_interval`, `mean`, `std_dev`, `Interval` |
| `sweep.rs` | `Axis` (width, depth, latent iterations, context length, memory slots), `axis_points`, `run_point`, `summarise`, `run_axis` (matched steps and matched compute), `run_dataset_curve`, `train_task`, `train_and_evaluate_extended` |
| `report.rs` | `ResourceReport`, `next_scale_step` → `NextScaleStep` (the evidence-based decision) |

`src/lib.rs` gains one `pub mod scaling;` line and one doc bullet. `src/reasoning_arch/config.rs`
and `model.rs` gain one configuration field, `attention_blocks` (depth), documented in
§2.1 below. No other pre-existing source file is changed.

## 2. What was added to the F14 model: the depth axis

F14's `ReasoningNet` had exactly one attention block, so **depth was not a free axis**.
F15's task asks to sweep "width, depth, latent iterations, context length and parameter
count independently where possible", so depth was made a configuration field:

* `ArchConfig::attention_blocks: usize` — how many `AttentionBlock`s are stacked in the
  same residual stream. Default **1** everywhere (`small`, `medium`, `baseline`,
  `hybrid`), which builds **exactly** the F14 model: block `i` is seeded with
  `seed + 0x200 + i·0x400000`, so block 0 has the F14 seed; with one block the parameter
  names stay `attn.*` (a stack is `attn_0`, `attn_1`, …), so the F14 hybrid is still
  16668 parameters and `tests/reasoning_arch.rs` is unchanged and passing.
* `validate` rejects `attention_blocks == 0` and rejects a depth above 1 with
  `use_attention = false` (the knob would otherwise be silently ignored).
* The config round-trips through the checkpoint `config` section (a new
  `attention_blocks` key, strict like every other key).
* The F14 closed-form estimator now multiplies the attention terms by the block count;
  at `attention_blocks = 1` both formulas are numerically identical to F14's.

This is an addition, not a rewrite: no F14 test was changed, and every F14 number
(16668 / 8670 / 44892 parameters, the MAC formula at depth 1) is unchanged.

## 3. Dataset volumes and the frozen benchmark

`volume::stages()` is the volume ladder `v1 = 8`, `v2 = 16`, `v3 = 32`, `v4 = 64`
problems per template per split. The F13 generators draw in a fixed order from a fixed
per-template seed, so the stages are **nested** (v1's problems are v2's first 8) — the
curve therefore varies only the amount of data. `tests/scaling.rs::the_volume_stages_are_nested`
asserts the nesting.

The split is F13's: template families are partitioned across splits (train
`arith.sum`, `arith.product`, `lin.integer_root`; validation `arith.nested`,
`lin.rational_root`; test `arith.exact_div`, `lin.negative_root`), never a random row
split.

`volume::frozen_benchmark()` is one fixed suite, independent of the stage: the F13
**test** split at 24 problems per template — 48 problems over the two held-out template
families, fingerprint
`5557e7a7aee7ed5a147760a70dfdca3d650d55547a580e6e36fd94943c086730`. It is also the
compositional-OOD / difficulty-extrapolation split by construction: value range `1..=60`
(train: `1..=20`), depth 3 (train: 2), and the exact-division operator the training split
forbids.

### 3.1 Measured volume statistics

Command: `cargo run --release --example scaling_report -- datasets` (the table is printed
by the `all` run too). Every stage: `isolation_clean = true`,
`contamination_vs_benchmark = 0`.

| stage | per template | train | valid | test | unique canonical | template families | domains | attempts | rejected dup | rejected unsat | rejection rate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1 | 8 | 24 | 16 | 16 | 56 | 7 | 2 | 63 | 0 | 7 | 0.1111 |
| v2 | 16 | 48 | 32 | 32 | 112 | 7 | 2 | 129 | 0 | 17 | 0.1318 |
| v3 | 32 | 96 | 64 | 64 | 224 | 7 | 2 | 249 | 0 | 25 | 0.1004 |
| v4 | 64 | 192 | 128 | 128 | 448 | 7 | 2 | 500 | 1 | 51 | 0.1040 |

* **unique canonical problems** — every record of the three splits is a distinct canonical
  form (448 of 448 at v4); the count is measured, not assumed.
* **template families** — 7 distinct families (3 train, 2 validation, 2 test).
* **domain balance** — arithmetic 256 / algebra 192 at v4 (4:3, because two of the three
  train templates are arithmetic).
* **difficulty distribution** at v4 — level 1: 0, 2: 5, 3: 78, 4: 302, 5: 63. Levels 1–2
  are almost empty because F13's `Problem::difficulty` is a deterministic function of the
  expression (depth + literal size) and these templates always reach at least level 3.
  **This is a real imbalance in the data, not a rounding error**, and it is why the
  per-difficulty table (§5.4) has no level-1 or level-2 row.
* **generator rejection rates** — measured per template and split. All rejections are
  *unsatisfiable* draws (`lin.rational_root`: 48 of 113 attempts at v4, rate 0.4336;
  `arith.exact_div`: 3 of 67, 0.0448); duplicates are rare (1 in 500 at v4). The
  rejection counters account for every attempt
  (`attempts = produced + rejected_duplicates + rejected_unsatisfiable`), which
  `tests/scaling.rs::the_volume_statistics_are_measured_from_the_corpus` asserts.
* **contamination** — F13's `check_isolation` is clean on every volume, and no benchmark
  problem (canonical form or near-duplicate key) occurs in any training split.

## 4. Model-scaling sweep: what the axes are

Base configuration: the F14 candidate `ArchConfig::hybrid(seed)` (d=24, 2 heads, 1
attention block, 2 refinement steps, 4 memory slots, per-domain heads) — 16668
parameters, 93456 MACs/example at the corpus's longest problem (23 tokens).

| axis | config field | points |
| --- | --- | --- |
| width | `d_model` (heads scaled to keep the head width even) | 12, 24, 48, 96 |
| depth | `attention_blocks` | 1, 2, 3 |
| latent iterations | `recurrence_steps` | 1, 2, 4, 8 |
| context length | `max_seq` | 23, 24, 31, 47 |
| memory slots | `memory_slots` | 0, 4, 8 |

Each axis changes **one** field; `tests/scaling.rs::every_axis_varies_exactly_one_field_of_the_configuration`
asserts it. The base point appears on every axis, so each axis is read against the same
reference. Every point is trained for 30 epochs (matched steps) and again for the epochs
that fit the base point's total training MACs (matched compute), with 3 seeds, batch 16,
AdamW, lr 0.01, weight decay 0, on the v4 volume (192 training problems) and scored on
the frozen benchmark (48 problems).

## 5. Measured results

**Environment.** Debian 12 (bookworm), x86_64, CPU only, 1 CPU thread, 1.9 GiB host
memory, no CUDA device (`CUDA driver library not found (nvcuda.dll / libcuda.so.1)`),
Rust 1.76.0 (Ubuntu jammy `.deb`s installed into a sysroot; the sandbox has no Rust
toolchain). Release profile with `CARGO_PROFILE_RELEASE_LTO=off
CARGO_PROFILE_RELEASE_OPT_LEVEL=2` (the crate's `lto = "fat"` does not finish inside the
sandbox command limit — unchanged from F02–F14).

**Command** (the whole report, 2 min 14 s wall clock):

```
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2 \
  cargo run --release --example scaling_report
```

Parts: `-- datasets`, `-- sweeps`, `-- metrics`.

### 5.1 Dataset-scaling curve

One fixed model (the base configuration, 16668 parameters), 30 epochs, 3 seeds, scored on
the frozen benchmark. Intervals are 95 % percentile bootstraps over the 3 seeds;
`vs smallest` is the paired bootstrap of the same seeds against v1.

| stage | train examples | train exact | benchmark exact | vs smallest |
| --- | --- | --- | --- | --- |
| v1 | 24 | 0.181 [0.167, 0.208] | 0.000 [0.000, 0.000] | — |
| v2 | 48 | 0.201 [0.146, 0.271] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| v3 | 96 | 0.264 [0.188, 0.333] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |
| v4 | 192 | 0.234 [0.224, 0.250] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] |

**Reading.** More data raises the *training* fit (0.181 → 0.264, then 0.234 at v4 — not
monotone) and moves the held-out exact match not at all: it is 0.000 at every volume.
The 8× data step buys nothing on the held-out template families. This is the same
finding F14 measured at one volume (§7.1–7.3 of `docs/REASONING_ARCH_CONTRACT.md`),
now with a curve and an interval around it.

### 5.2 Width sweep

| point | params | MACs/ex | train exact | benchmark exact | vs base | cost |
| --- | --- | --- | --- | --- | --- | --- |
| width=12 | 6972 | 30600 | 0.186 [0.146, 0.224] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.33× |
| width=24 (base) | 16668 | 93456 | 0.234 [0.224, 0.250] | 0.000 [0.000, 0.000] | — | 1.00× |
| width=48 | 44700 | 315936 | 0.247 [0.208, 0.286] | 0.007 [0.000, 0.021] | 0.007 [0.000, 0.021] | 3.38× |
| width=96 | 135324 | 1147968 | 0.014 [0.005, 0.021] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 12.28× |

At matched compute width=12 gets 95 epochs (train 0.590, benchmark 0.007), width=48 gets
8 epochs (train 0.014) and width=96 gets 2 epochs (train 0.017). The widest model at
matched steps is the worst on the training fit (0.014) — at 30 epochs and 192 examples it
does not even fit the training set.

### 5.3 Depth, latent iterations, context length, memory

Benchmark exact match is 0.000 for every point of these axes except two: `latent
iterations = 4` and `memory slots = 0` each reach 0.007 (and `memory slots = 0` reaches
0.014 at matched compute) — one or two extra correct answers out of 48 problems over 3
seeds, and no interval excludes zero.

| axis | point | params | MACs/ex | train exact (matched steps) | epochs at matched compute | train exact (matched compute) |
| --- | --- | --- | --- | --- | --- | --- |
| depth | 1 (base) | 16668 | 93456 | 0.234 | 30 | 0.234 |
| depth | 2 | 19620 | 171840 | 0.201 | 16 | 0.064 |
| depth | 3 | 22572 | 250224 | 0.116 | 11 | 0.024 |
| latent iterations | 1 | 16668 | 87408 | 0.224 | 32 | 0.285 |
| latent iterations | 2 (base) | 16668 | 93456 | 0.234 | 30 | 0.234 |
| latent iterations | 4 | 16668 | 105552 | 0.177 | 26 | 0.125 |
| latent iterations | 8 | 16668 | 129744 | 0.141 | 21 | 0.059 |
| memory slots | 0 | 14772 | 85968 | 0.257 | 32 | 0.257 |
| memory slots | 4 (base) | 16668 | 93456 | 0.234 | 30 | 0.234 |
| memory slots | 8 | 16764 | 98640 | 0.250 | 28 | 0.193 |
| context length | 23 | 16644 | 93456 | 0.234 | 30 | 0.234 |
| context length | 24 (base) | 16668 | 93456 | 0.234 | 30 | 0.234 |
| context length | 31 | 16836 | 93456 | 0.234 | 30 | 0.234 |
| context length | 47 | 17220 | 93456 | 0.234 | 30 | 0.234 |

**Reading.**

* **depth** does not help at this scale and actively hurts the training fit at matched
  steps (0.234 → 0.201 → 0.116) and at matched compute (0.234 → 0.064 → 0.024): a deeper
  model needs more data and more steps than this budget gives it.
* **latent iterations** beyond the base (2) reduce the training fit; fewer (1) is about
  the same.
* **context length** above the longest problem (23 tokens) changes only the position
  table: parameter count rises (16644 → 17220) and every accuracy number is identical.
  This axis is honest about being a parameter-count axis, not a compute axis.
* **memory slots** 0 / 4 / 8 differ only inside the bootstrap interval: no memory is
  distinguishable from four slots on this data.
* **No point on any axis is distinguishable from the base at the 95 % level**: every
  paired interval contains zero.

### 5.4 Extended reasoning metrics

Base configuration, v4 volume, seed 1 (one training run, 30 epochs), scored on the
48-problem frozen benchmark:

| metric | value |
| --- | --- |
| exact match | 0.000 |
| slot accuracy (non-pad slots) | 0.056 |
| well-formed decoded answers | 1.000 |
| train exact match | 0.250 |
| calibration ECE (10 bins) | 0.3073 |
| Brier score | 0.1058 |
| mean confidence | 0.3073 |
| permutation consistency | n=48, same answer 6 (agreement 0.125), both correct 0 |
| paraphrase | 48 of 48 records have a surface form different from the canonical input |
| per-domain exact | arithmetic 0.000 (n=24), algebra 0.000 (n=24) |
| per-domain slot accuracy | arithmetic 0.117, algebra 0.000 |
| per-difficulty exact | difficulty 3 (n=3) 0.000, 4 (n=21) 0.000, 5 (n=24) 0.000 |
| error taxonomy | correct 0, malformed 1, non_numeric 0, sign_error 0, off_by_one 0, other_wrong_value 47 |

**Reading.**

* **calibration**: the model's mean confidence is 0.307 while its accuracy is 0.000, so
  ECE ≈ 0.307 — it is confidently wrong. Calibration is measured, not claimed.
* **permutation consistency**: on the 48 paired examples the model gives the same answer
  to a problem and to its commutative/algebraic permutation in only 6 cases (0.125), and
  gets both right in none. The model is not permutation-invariant and not correct.
* **paraphrase**: the model reads the canonical form only (F14 §3), so a surface-form
  paraphrase is the same input by construction. The 48/48 count records that every
  benchmark record *has* a differing surface form; it is a property of the encoding, not
  a measured invariance of a model that could see the surface form.
* **difficulty extrapolation**: levels 3, 4 and 5 all score 0.000. Level 1–2 are absent
  from the benchmark (§3.1).
* **error taxonomy**: 47 of 48 wrong answers are well-formed numbers that are simply
  wrong; one is malformed (a non-pad class after a pad class). No sign error, no
  off-by-one — the errors are not a small arithmetic slip, they are unrelated values.
* **no step accuracy is reported**: F13 records carry a derivation trace but F14/F15's
  model predicts only the answer slots, so there is no step prediction to score and no
  valid step rubric. The slot accuracy is a rubric over the answer string.

### 5.5 Resource report

Host: `cpu_threads=1 host_memory=1.9 GiB no cuda device peak_gpu_memory=not measured`.
Safe defaults derived from it for the base configuration: `batch_size=64 seq_len=24
grad_accum_steps=1 activation_budget_bytes=65247872`.

| point | params | param bytes | optimizer bytes | activation bytes | MACs/ex | train s | ex/s | step ms | inference ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| width=12 | 6972 | 27888 | 83664 | 14464 | 30600 | 0.614 | 9378.9 | 1.7060 | 0.0643 |
| width=24 | 16668 | 66672 | 200016 | 20416 | 93456 | 0.895 | 6437.4 | 2.4855 | 0.0714 |
| width=48 | 44700 | 178800 | 536400 | 32320 | 315936 | 1.740 | 3309.7 | 4.8343 | 0.1163 |
| width=96 | 135324 | 541296 | 1623888 | 56128 | 1147968 | 6.470 | 907.3 | 17.9714 | 0.2876 |
| depth=2 | 19620 | 78480 | 235440 | 28880 | 171840 | 1.434 | 4016.5 | 3.9838 | 0.1164 |
| depth=3 | 22572 | 90288 | 270864 | 37344 | 250224 | 1.953 | 2948.7 | 5.4263 | 0.1613 |
| latent=8 | 16668 | 66672 | 200016 | 25120 | 129744 | 1.727 | 3335.3 | 4.7975 | 0.1346 |
| memory=0 | 14772 | 59088 | 177264 | 18880 | 85968 | 0.709 | 8123.7 | 1.9696 | 0.0550 |
| memory=8 | 16764 | 67056 | 201168 | 21952 | 98640 | 0.926 | 6217.1 | 2.5736 | 0.0742 |

Definitions, so each column can be checked:

* `params` — exact, counted from the built module's `named_parameters`;
* `param bytes` — `4 · params` (f32);
* `optimizer bytes` — `12 · params`: F07 `AdamW` keeps two f32 moments per parameter and
  the F07 gradient buffer keeps one f32 per parameter;
* `activation bytes` — the F14 closed-form estimate
  (`docs/REASONING_ARCH_CONTRACT.md` §5) at the corpus's longest problem (23 tokens),
  **an estimate, not a measurement**;
* `MACs/ex` — the F14 closed-form estimate at 23 tokens;
* `train s`, `ex/s`, `step ms`, `inference ms` — **measured** wall clock on this machine:
  the training loop, `epochs · examples / seconds`, `seconds / optimizer steps`, and a
  timed forward pass (`measure_forward_millis`, 3 repeats after a warm-up);
* **peak GPU memory** — `None`, with the reason recorded in
  `HostCapabilities::peak_gpu_memory_reason`: the F14/F15 models are host-only (no
  parameter or activation is ever allocated on the device) and the CUDA backend exposes
  no memory-query binding, so there is no device allocation to measure. It is not
  estimated and not guessed.

### 5.6 The next-scale-step decision

`report::next_scale_step` applies the rule stated in its documentation: a point is a
supported improvement only when its paired 95 % interval against the reference excludes
zero **and** its mean difference is positive **and** it costs no more compute per example
than the reference. On the measured curve and sweeps:

```
justified: false
statement: no measured point is a supported improvement: every paired 95 % interval
against its reference contains zero (or the point costs more compute per example than the
reference). The evidence therefore does not justify a larger model or a larger dataset
yet; the next measurement that would settle it is more seeds on the same curve, or a
volume large enough that the held-out accuracy leaves zero.
```

The evidence list quotes the exact interval and cost ratio of all 25 paired comparisons
(the 3 dataset stages against v1, and the 13 non-base points at matched steps and at
matched compute).

**So the answer to "increase scale" is, on this evidence: not yet, and not this way.**
Widening, deepening, adding refinement steps or adding memory all fail to move the
held-out exact match off zero, and the wider/deeper models cost 3–12× more per example
for a *worse* training fit at matched compute. The one thing the measurements do support
is that the **training** fit grows with data (0.181 → 0.264) while the held-out score
stays at zero, which points at the split (held-out template families) rather than at
capacity as the binding constraint. A next task that wants a non-zero held-out number
has to change the task or the split, not the width — and that is a decision for the
programme, not something this task can claim.

## 6. Statistical discipline: what was done

* **multiple seeds** — every row of the curve and the sweeps is over seeds 1, 2, 3.
* **paired examples / paired seeds** — comparisons use the paired bootstrap over the same
  seeds, never two independent means.
* **confidence intervals** — 95 % percentile bootstrap over the seeds (2000 resamples,
  deterministic from a `SplitMix64` seed); `wilson_interval` is available for a
  proportion on a single run.
* **no test-driven tuning** — the benchmark is frozen and is never used to select a
  configuration; no hyper-parameter was chosen by looking at it. The learning rate, batch
  and epoch budget are the F14 values, fixed before the run.
* **exploratory runs clearly labelled** — every number here is one run of one command on
  one machine; the report labels it as a measurement of that machine.
* **failures and resource limits reported** — the no-improvement verdict (§5.6), the
  empty difficulty levels (§3.1), the 12× compute of the widest point, the
  `lto = "fat"` release profile not fitting the sandbox limit, and the unmeasured peak
  GPU memory are all stated above.

## 7. Hardware

* capabilities are detected at runtime (`hardware::detect`), nothing is hardcoded;
* no VRAM is assumed anywhere: the batch default is derived from the **detected host
  memory** divided by 32 (64 MiB when the host reports none), clamped to `1..=64`;
* the sequence-length default is the configuration's own `max_seq`;
* `grad_accum_steps` is reported as 1 because the derived batch already fits the budget —
  gradient accumulation exists in F09 (`TrainerConfig::grad_accum_steps`) and is used
  only when a batch cannot fit;
* no gradient checkpointing is claimed or implemented (the task says "only when correctly
  implemented" — it is not implemented here, and nothing claims it is).

## 8. Commands

CPU (this sandbox, all run for F15):

```
cargo test --test scaling                       # 19 tests
cargo test --no-fail-fast                       # the whole CPU suite
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2 \
  cargo run --release --example scaling_report  # the experiment above
```

The user's machine (RTX 3050) — **SKIPPED** in the scheduled environment:

```
cargo test --release -- --nocapture
cargo test --release --test scaling -- --nocapture
cargo run --release --example scaling_report
```

F15 touches no device path: the F14/F15 reasoning models are host-only, so there is no
GPU parity check to run for this task and no GPU number is claimed. On a machine with the
RTX 3050 the example would report the device name in `## Host capabilities`; peak GPU
memory would still be `not measured`, for the reason in §5.5.

## 9. Layering and safety

`scaling` imports `core`, `tensor`, `autograd`, `nn`, `optim`, `train`, `data`,
`reasoning`, `reasoning_arch`, the `gpu` shim (capability detection only) and itself. It
contains no `unsafe`, no `std::env`, no `static mut`, no `thread_local`, no `panic!`, no
`.unwrap(` / `.expect(`; `tests/scaling.rs::scaling_source_rules` asserts this over every
file in `src/scaling/`.

## 10. Limitations, stated plainly

1. **No generalisation was found, at any scale measured here.** Held-out exact match is
   0.000 on every volume and every point of every axis. Nothing in this document claims
   reasoning ability, and the ablation/scaling numbers do not support such a claim.
2. **3 seeds.** The bootstrap intervals over 3 seeds are wide and their percentile
   estimate is coarse; a difference that the interval cannot separate is reported as not
   distinguishable, not as "no effect".
3. **One machine, one thread.** All timings are one CPU thread on a 1.9 GiB sandbox host.
   They are not portable performance claims.
4. **Activation bytes and MACs are closed-form estimates**, not measurements; the F14
   formulas are used unchanged (times the block count).
5. **Peak GPU memory is not measured** (host-only models, no memory-query binding).
6. **Context length above the longest problem is only a parameter-count axis** — the
   realised sequence length is set by the data.
7. **Difficulty levels 1–2 are absent** from the corpus (F13's difficulty function), so
   the difficulty-extrapolation table has three rows, not five.
8. **No step/partial rubric** exists (§5.4), so none is reported.
9. **The next-step decision says "not justified"** — the task's acceptance criterion is
   "justify the next scale step from evidence"; the evidence justifies *not* scaling up,
   and that is recorded as the justification rather than manufactured into a "yes".
