# Reasoning Architecture Contract (F14)

**Task:** F14 — General Mathematical and Logical Reasoning Architecture
**Module:** `src/reasoning_arch/` (7 files)
**Tests:** `tests/reasoning_arch.rs` (25 tests)
**Example:** `examples/reasoning_arch.rs`

This document records what the architecture is, what it is not, and the measured
results of the ablation suite. Architecture choices are treated as **hypotheses**: each
component can be switched off in one configuration value, and every claim below is
either a measurement with its command or an explicit limitation.

---

## 1. What the layer contains

| file | contents |
| --- | --- |
| `config.rs` | `ArchConfig` (all component switches), `Preset` (`small`, `medium`), the checkpoint `config` pairs (`to_pairs`/`from_pairs`), `ResourceEstimate`, `estimate` |
| `encoding.rs` | canonical problem text → byte tokens, the structured answer alphabet, exact answer normalisation |
| `model.rs` | `ReasoningNet`: `AttentionBlock`, `RecurrentCell`, `WorkingMemory`, `AnswerHead`, `HEAD_DOMAINS`, `head_index`, `confidence` |
| `task.rs` | F13 records → `EncodedExample`, `answer_loss`, `ReasoningTask` (F09 `Task`), `argmax_classes` |
| `eval.rs` | `evaluate` (domain/template metrics), `measure_forward_millis` |
| `ablation.rs` | `variants`, `matched_epochs`, `run_variant`, `run_ablation` |

`src/lib.rs` gains one `pub mod reasoning_arch;` line and one doc bullet. No other
pre-existing file is changed except the F14 rows in `FRAMEWORK_ARCHITECTURE.md`.

> **F15 addendum.** F15 (evaluation and scaling) added one field to `ArchConfig`,
> `attention_blocks` (depth), because depth was the one scaling axis the F14 model could
> not vary. With `attention_blocks = 1` — the value every F14 preset, baseline and hybrid
> uses — the model, its seeds, its parameter names and its parameter counts are exactly
> the F14 ones, so every number in this document is unchanged. The field is validated
> (`>= 1`, and `1` only when `use_attention = false`) and round-trips through the
> checkpoint config section. See `docs/SCALING_CONTRACT.md` §2.

## 2. The architecture

One model type, `ReasoningNet`, built from an `ArchConfig`. The components the task
asks for are all present and all switchable:

| task requirement | implementation | config field |
| --- | --- | --- |
| token/structured input encoder | byte `Embedding` (`[vocab=256, d]`) + learned position `Embedding` (`[max_seq, d]`), summed; mean + last-position pooling | always on |
| attention for contextual integration | `AttentionBlock`: causal `MultiHeadAttention` (F06, RoPE) + `LayerNorm` + `Linear` projection, residual | `use_attention` |
| depth (added by F15) | how many `AttentionBlock`s are stacked in the same residual stream; default 1 is the F14 model unchanged (same seeds, same `attn.*` parameter names, same 16668 parameters); a stack is named `attn_0`, `attn_1`, … | `attention_blocks` |
| recurrent latent-state refinement | `RecurrentCell`: `h ← h + W2·silu(W1·h + b1)`, applied `recurrence_steps` times | `recurrence_steps` |
| working memory with explicit read/write | `WorkingMemory`: `[memory_slots, d]` state; **read** `α = softmax(h·Kᵀ/√d)`, `r = α·M`; **write** `M ← M + αᵀ ⊗ (silu(Wg·h) ⊙ Wv·h)`; read inside every refinement step | `memory_slots` |
| adaptive compute / halting | confidence early exit inside the refinement loop: stop after the first step whose minimum per-slot softmax confidence is `>= halt_threshold`; `ModelOutput::steps_used` reports the compute spent | `halt_threshold` |
| task/domain heads or shared decoder | `AnswerHead`: one `Linear(d → slots·classes)` shared (`per_domain_heads = false`) or one per domain (`true`) | `per_domain_heads` |

Shape contract (every violation is `Error::Shape`, never a panic):

```
tokens  [L]          1 <= L <= max_seq
embed   [L, d]       attention block keeps [L, d]
pool    [1, d]       mean over L plus the last position
refine  [1, d]       each step
memory  [slots, d]   read [1, d], written once per step
head    [answer_slots, answer_classes]
```

### 2.1 Why the memory is a value, not a parameter

The working memory state lives inside one forward pass: it starts from the trainable
`memory.slots` parameter (a graph leaf) and every write produces a new `Var`. Two
forward passes cannot see each other, the tape is the only place an intermediate lives,
and the F04 rule "no hidden cache" is respected. `memory.slots`, `memory.wk.*`,
`memory.wv.*`, `memory.wg.*` are ordinary parameters of `named_parameters`.

### 2.2 The early exit is inference-time and measured

`halt_threshold` never changes the parameter count: `hybrid` and `hybrid_early_exit`
have identical parameters (16668) and identical initial weights for the same seed. The
only difference is how many refinement steps a forward pass executes, which is reported
as `mean_steps` in every `EvalReport` and in the ablation table. No halting head is
trained and no ponder-cost loss is claimed.

## 3. Data and tasks

* **Input:** `Problem::canonical()` byte-encoded (`reasoning_canonical_utf8_bytes` v1 —
  the same encoding F13's `ReasoningDataset` uses). No subword vocabulary is claimed.
* **Output:** a structured answer of `answer_slots = 6` classes over the 12-character
  alphabet `-/0123456789` plus a pad class (`ANSWER_CLASSES = 13`). An answer that does
  not fit is refused at encoding time, never truncated.
* **Exact answer normalisation** (`encoding::normalize_answer`): whitespace dropped;
  integers in plain decimal (`+07` → `7`, `-0` → `0`); fractions reduced with a positive
  denominator (`6/4` → `3/2`, `4/2` → `2`). No floating point in the comparison.
* **Answers come from the oracle:** `examples_from_records` recomputes the answer with
  `reasoning::oracle::answer_of`; a stale target cannot train.
* **Tasks implemented:** arithmetic (integer `+ - * /`) and linear equations, the two
  domains F13 has generators and oracles for.

### 3.1 What is **not** implemented

* **No logic domain.** The task says "for logic, use validity/consistency tasks with
  generated proofs/counterexamples *where available*". F13 provides no logic generator
  and no logic oracle, so F14 has no logic task, no logic metric and no logic head
  (`HEAD_DOMAINS = [Arithmetic, Algebra]`; `head_index(Domain::Logic)` is an
  `Error::State`). Fabricating logic data here would have been data invention.
* **No graph-reachability benchmark.** F13 has no graph generator; the task's
  "keep graph reachability as a benchmark, not the sole objective" is recorded as not
  applicable to this run.
* **No chain-of-thought text, no search, no tool use, no trained halting head.**

## 4. Loss

`answer_loss` is the **probability-MSE loss** over all slots:

```
L = (1 / (S · C)) · Σ_s Σ_c (softmax(logits)[s, c] − one_hot(target)[s, c])²
```

Bounded in `[0, 2]`, `0` exactly when every slot puts all its probability on its target
class. Pad slots are part of the target: the decoder only stops at a pad class, so a
model that never predicts pad could never produce an exact answer.

**It is not the cross-entropy.** The F03 graph exposes no `log`/`exp` node, so the
log-likelihood form cannot be written on the tape without adding a new autograd op,
which F14 does not do (F03 is another layer's contract). This is a documented
limitation of the loss, not a claim of equivalence.

The first surrogate tried was `1 − p[target]` ("complementary loss"). It saturated:
measured on the probe runs, the loss stalled at 0.625–0.81 with the model confident and
wrong, because its gradient vanishes as `p[target] → 0`. Probability-MSE keeps the
gradient `2(p − y)` against confident mistakes and trains. Both numbers are in §7.

## 5. Resource estimator and presets

`estimate(&ArchConfig, seq_len)` returns a `ResourceEstimate`:

* `params` — **exact**: counted from the built module's `named_parameters`, so the
  estimate cannot drift from the model;
* `macs_per_example` — closed form from the config: `L·d` (embedding) + `4Ld² + 2L²d`
  (attention, if enabled) + `L·d` (pool) + `steps·4d²` (refinement) +
  `steps·(slots·d² + 2d² + 3·slots·d)` (memory, if enabled) + `d·slots·classes` (head);
* `activation_bytes_per_example` — closed form: `(L·d + slots·d + 1 + [L²] +
  [steps·(2d+1)]) · 4 · 4` — f32 elements times the 4 tape buffers per node;
* `seq_len` — the length both estimates assume.

These two are **estimates**, not benchmarks. Real cost is measured, not estimated:
`eval::measure_forward_millis` times an actual forward pass and reports milliseconds
per example on the machine it ran on.

Presets (`Preset`): `small` (d=24, 2 heads, attention, 2 refinement steps, 4 memory
slots, per-domain heads → 16668 parameters, 63888 MACs at seq_len 16) and `medium`
(d=48, 4 heads, 4 steps, 8 slots → 44892 parameters, 310944 MACs).

## 6. Checkpoints and reproducibility

`Checkpoint::from_module(&model)` + `ArchConfig::to_pairs` (the `config` section) round
trips through the F10 `MICROCHK` envelope: `ArchConfig::from_pairs` rebuilds the config,
`ReasoningNet::new` rebuilds the model, `load_state_into(..., strict)` restores every
tensor, and the restored forward is **bit-identical** to the trained one
(`tests/reasoning_arch.rs::a_trained_model_checkpoints_and_restores_bit_for_bit`,
`examples/reasoning_arch.rs`). The same seed rebuilds the same model
(`the_baseline_has_the_documented_shape_and_is_deterministic`), and the training task
is deterministic in `(split, epoch, index)`, so a run is reproducible from the seed
alone.

## 7. Measured results

Environment: Debian 12 (bookworm), x86_64, CPU only, Rust 1.75.0 (Ubuntu jammy debs
installed into a sysroot; the sandbox has no Rust toolchain), release profile with
`CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2` (the crate's
`lto = "fat"` does not finish inside the sandbox command limit — unchanged from
F02–F13).

Command:

```
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2 \
  cargo run --release --example reasoning_arch
```

### 7.1 In-distribution arithmetic

`arith.sum`, operands `1..9`, all 81 ordered pairs generated in one call, grouped by
F13's near-duplicate key and split by key: 53 train / 28 test problems, no shared
canonical form and no shared value multiset. 300 epochs, batch 16, AdamW lr 0.01,
`weight_decay = 0`, seed 7.

| model | params | MACs/example | train exact | test exact | test slot acc | train s |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 8670 | 2400 | 0.604 | 0.000 | 0.234 | 0.34 |
| hybrid | 16668 | 45648 | 0.491 | 0.036 | 0.298 | 2.37 |

**Reading:** both models fit part of the training set (train exact 0.49–0.60 against a
0.012 chance level) and generalise almost not at all to unseen operand pairs (test
exact 0.000–0.036). At this scale the models **memorise**, they do not learn the
addition rule. No claim of reasoning ability is made from these numbers.

### 7.2 Ablation suite (same data, same seed, same optimiser, same lr)

**Matched steps** (300 epochs each):

| variant | params | MACs/ex | train exact | test exact | test slot acc | mean steps | s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 8670 | 2400 | 0.604 | 0.000 | 0.234 | 0.00 | 0.29 |
| attention | 11622 | 33552 | 0.660 | 0.000 | 0.383 | 0.00 | 1.39 |
| recurrence | 9870 | 7008 | 0.679 | 0.000 | 0.298 | 2.00 | 0.48 |
| memory | 11766 | 14496 | 0.736 | 0.000 | 0.277 | 2.00 | 0.99 |
| per_domain_heads | 10620 | 2400 | 0.604 | 0.000 | 0.234 | 0.00 | 0.29 |
| hybrid | 16668 | 45648 | 0.491 | 0.036 | 0.298 | 2.00 | 2.28 |
| hybrid_early_exit | 16668 | 45648 | 0.509 | 0.036 | 0.106 | **1.36** | 2.30 |

**Matched compute** (every variant gets the epochs that fit the baseline's total
training MACs, at least 1):

| variant | epochs | train exact | test exact | test slot acc | mean steps | s |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 300 | 0.604 | 0.000 | 0.234 | 0.00 | 0.28 |
| attention | 21 | 0.000 | 0.000 | 0.404 | 0.00 | 0.10 |
| recurrence | 102 | 0.208 | 0.036 | 0.340 | 2.00 | 0.16 |
| memory | 49 | 0.000 | 0.000 | 0.277 | 2.00 | 0.16 |
| per_domain_heads | 300 | 0.604 | 0.000 | 0.234 | 0.00 | 0.28 |
| hybrid | 15 | 0.000 | 0.036 | 0.383 | 2.00 | 0.10 |
| hybrid_early_exit | 15 | 0.000 | 0.036 | 0.383 | 2.00 | 0.12 |

**Reading (what the numbers support, and nothing more):**

* at **matched steps** the added components raise the training fit
  (attention 0.660, recurrence 0.679, memory 0.736 vs baseline 0.604) but the held-out
  exact match stays at 0.000–0.036 for every variant: no component produces
  generalisation on this task;
* at **matched compute** the components that cost 5–24× more per example do **worse**
  than the baseline, because they get 15–102 epochs instead of 300: extra compute
  spent on a bigger architecture is not free, and on this task it buys nothing;
* `per_domain_heads` is identical to the baseline here because the task has one domain
  — the ablation is only informative on a multi-domain corpus (§7.3);
* the **early exit** reduces the mean steps from 2.00 to 1.36 (32 %) at the same test
  exact match (0.036) on this run — one measurement on one seed, not a general claim.

### 7.3 F13 strict partition (held-out template families)

`reasoning::corpus::generate(60)`: train 180 records over `arith.sum`,
`arith.product`, `lin.integer_root`; validation 120 and test 120 records over template
families that never occur in train; isolation clean. 60 epochs, batch 16, lr 0.01.

| model | train exact | test exact | test slot acc (arith) | test slot acc (algebra) |
| --- | --- | --- | --- | --- |
| baseline | 0.233 | 0.000 | 0.107 | 0.041 |
| hybrid | 0.344 | 0.000 | 0.100 | 0.006 |

**Reading:** held-out-template exact match is 0.000 for both models, as expected: F13
partitions the template families, so a model trained on three templates has never seen
the test templates. This is the honest measure of "generalisation" the F13 split was
designed to give, and the answer is that these models have none.

### 7.4 Measured cost

`measure_forward_millis(hybrid, 28 test examples, 5 repeats)` = **0.057 ms/example**
(one forward pass, no backward) on the sandbox CPU. This is a measurement of this
machine; no hardware-independent claim is made, and no GPU number is claimed.

## 8. Commands

CPU (this sandbox, all run for F14):

```
cargo test --test reasoning_arch                 # 25 tests
cargo test                                       # the whole CPU suite
CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2 \
  cargo run --release --example reasoning_arch   # the experiment above
```

The user's machine (RTX 3050) — **SKIPPED** in the scheduled environment:

```
cargo test --release -- --nocapture
cargo test --release --test reasoning_arch -- --nocapture
cargo run --release --example reasoning_arch
```

F14 touches no device path: every parameter is a host tensor and every layer is
host-only, so there is no GPU-specific parity check for this task; the commands above
are the full release suite the user can run.

## 9. Layering and safety

`reasoning_arch` imports `core`, `tensor`, `autograd`, `nn`, `optim`, `train`, `data`,
`reasoning` and itself. It contains no `unsafe`, no `std::env`, no `static mut`, no
`thread_local`, no `panic!`, no `.unwrap(` / `.expect(`, and names no CUDA symbol;
`tests/reasoning_arch.rs::reasoning_arch_source_rules` asserts this over every file in
`src/reasoning_arch/`.

## 10. Limitations, stated plainly

1. **No logic or graph task** (§3.1) — the task's logic requirement is "where
   available", and it is not available from F13.
2. **No generalisation** at this scale (§7.1–7.3): the models memorise.
3. **The loss is not cross-entropy** (§4), for the stated F03 reason.
4. **One seed, one small corpus.** The ablation numbers are single-seed measurements;
   no variance or significance is claimed.
5. **Host only.** No GPU path, no measured GPU time.
6. **No claim of general intelligence, reasoning ability, or that any component
   "improves reasoning"** — the measurements above do not support such a claim.
