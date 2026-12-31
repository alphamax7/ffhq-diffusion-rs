# Optimizer, clipping and schedule contract (F07)

Status: implemented in `src/optim/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
layer introduced by F07: the named gradient buffer, `AdamW`, the missing/non-finite
gradient policies, global-norm clipping, the learning-rate schedules and the EMA. Design
background: `FRAMEWORK_ARCHITECTURE.md` §3 (`optim` = layer L7), §4.6, §10 and
`research/framework/tasks/F07_OPTIMIZERS_AND_SCHEDULERS.md`.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/optim/mod.rs` | L7 | `Optimizer` trait, re-exports |
| `src/optim/grad.rs` | L7 | `Gradients`, `GradEntry` — named gradients, collection from the graph, accumulation, zeroing |
| `src/optim/adamw.rs` | L7 | `AdamWConfig`, `AdamW`, `AdamWSlot`, `AdamWState`, `StepReport`, `NonFinitePolicy`, `MissingGradPolicy` |
| `src/optim/clip.rs` | L7 | `global_norm`, `clip_grad_norm`, `ClipReport` |
| `src/optim/sched.rs` | L7 | `LrSchedule`, `ConstantLr`, `LinearWarmup`, `CosineDecay`, `WarmupCosine` |
| `src/optim/ema.rs` | L7 | `Ema`, `EmaSlot` |

`optim` imports `crate::core`, `crate::tensor`, `crate::autograd`, `crate::nn` and itself
only (enforced by `tests/optim_framework.rs::optim_source_rules`, a source-text check). It
contains no `unsafe`, no `thread_local!`, no `static mut`, no `std::env`, no
`unwrap`/`expect`/`panic!` and no CUDA symbol. No pre-existing module was rewritten: the
only edits outside `src/optim/` are additive — a leaf **tag** in `src/autograd/graph.rs`
(§2), `Parameter::as_graph_leaf` tagging its leaf with `Parameter::id` (one line), and
`pub mod optim;` in `src/lib.rs`. `gpu.rs`, `kernels.rs`, `unet.rs`, `llm.rs`,
`llm_model.rs`, `jepa/**`, `k2/**`, `data.rs`, `bpe.rs`, `ckpt.rs`, the binaries, `ptx/**`
and every pre-existing test file are untouched.

## 1. One training step

```rust
let named = nn::named_parameters(&model)?;          // once: the stable names, tied weights once
let mut optim = optim::AdamW::new(AdamWConfig::new(1e-3))?;
let sched = optim::WarmupCosine::legacy(1e-3, 10, 100)?;
let mut grads = optim::Gradients::new();

for _ in 0..100 {
    let mut graph = Graph::new();
    let loss = forward_and_loss(&model, &mut graph)?;
    graph.backward(&loss)?;

    optim.zero_grad(&mut grads);                    // zero_grad
    grads.accumulate(&Gradients::from_graph(&graph, &named)?)?;
    optim.step_scheduled(&named, &grads, &sched)?;   // sets lr from the schedule, then updates
}
```

`tests/optim_framework.rs::a_tiny_model_trains_with_the_optimizer_and_scheduler` runs
exactly this on a `Sequential[Linear(2,4), Silu, Linear(4,1)]` and asserts that the loss
falls by more than half in 200 steps.

## 2. Gradients: where they come from, how they accumulate

A gradient has to travel from the tape to the parameter. F03's leaves are owned by the
`Graph`, and a layer (`Linear::forward_var`, …) creates its leaf internally and never
hands the handle out — so the leaf carries an **identity**.

* `Graph::leaf_tagged(tensor, requires_grad, tag)` stores an opaque `usize` on the node
  (`Node::tag()`), and `Graph::grad_at(node_id)` reads a gradient by node id.
  `Graph::leaf` is unchanged and leaves `tag == None`.
* `Parameter::as_graph_leaf` tags its leaf with `Parameter::id()` — the pointer identity
  of the shared cell, the same identity `named_parameters` deduplicates on.
* `Gradients::from_graph(&graph, &named)` walks the nodes once, matches `Op::Leaf` with
  `tag == parameter.id()`, and sums the gradients of every leaf of that parameter. A
  parameter used twice in one forward pass therefore gets the **sum** of both
  contributions (`from_graph_collects_and_sums_the_leaves_of_a_parameter`), and a tied
  weight is updated once because `named_parameters` reports it once.

The tag is metadata only: it changes no value, no shape and no gradient, and every F03/F05
/F06 test passes unchanged. No layer was modified to expose its leaves.

A parameter with no leaf in the graph, a frozen parameter, or a leaf no gradient reached
is simply **absent** from the result — the optimizer's policy decides (§4).

`Gradients` is a sorted (`by name`), host-only value:

| operation | meaning |
| --- | --- |
| `add(name, shape, data)` | create the entry, or **accumulate** elementwise after a shape check |
| `accumulate(&other)` | add every entry of `other` into `self` |
| `zero()` | zero every value, keep the keys and shapes — this is `zero_grad` |
| `clear()` | drop every entry |
| `remove(name)` | drop one entry |
| `get` / `get_entry` / `contains` / `names` / `len` / `numel` / `iter` | read |
| `non_finite()` / `all_finite()` | non-finite detection (sorted names) |

Accumulation is how micro-batching works: collect each micro-batch into a scratch
`Gradients`, `accumulate` it into the step buffer, then step once. `zero_grad` is
`Gradients::zero` (keys kept), so the next accumulation starts from zero.

## 3. AdamW

```text
m ← β₁·m + (1 − β₁)·g
v ← β₂·v + (1 − β₂)·g²
m̂ = m / (1 − β₁ᵗ)          v̂ = v / (1 − β₂ᵗ)
p ← p − lr · ( m̂ / (√v̂ + ε) + λ·p )
```

`t` is the optimizer's own step counter, **1-based on the first step** (the same
convention as `llm_model::adamw_step(…, step, …)`). The weight decay is **decoupled**: it
is added inside the bracket, i.e. applied to the pre-update `p`, not to the gradient —
this is AdamW, not L2. The arithmetic is written in the same order as the legacy host
rule, so the two agree bit for bit (`adamw_matches_the_legacy_update_rule` compares them
over 5 steps, plus the torch anchor the legacy test pins: `p[0] = 0.969703`,
`p[1] = -0.469853` after 3 steps).

`AdamWConfig` defaults are the legacy trainer's: `lr = 1e-3`, `β₁ = 0.9`, `β₂ = 0.999`,
`ε = 1e-8`, `λ = 0.01` (what `src/bin/k2.rs` passes to `llm_model::adamw_step`), no clip,
and the strict policies. `AdamWConfig::validate` rejects a non-finite or negative `lr`, a
`β` outside `[0, 1)`, `ε <= 0`, a negative weight decay and a non-positive clip — a bad
hyperparameter is an `Error::Other`, never `NaN` weights.

**State is keyed by name and shape.** Each updated parameter owns one `AdamWSlot { name,
shape, m, v }`. A slot whose shape no longer matches the parameter is `Error::Shape`; a
gradient for a name that is not in the parameter list is `Error::Other`; a gradient whose
shape differs from the parameter is `Error::Shape`. Slots are created lazily on the first
update of that parameter, in parameter order.

`AdamW::step` never modifies the caller's `Gradients`: the clip works on a private copy.

`StepReport` says what happened: `step` (completed steps), `lr`, `updated`,
`skipped_frozen`, `skipped_missing`, `skipped_non_finite`, `grad_norm` (pre-clip global
norm, `NaN` if non-finite), `clipped`, `applied`.

## 4. Missing and non-finite gradients are a policy

| situation | behaviour |
| --- | --- |
| parameter with `requires_grad == false` | skipped, counted in `skipped_frozen`; no error even under the strict missing policy |
| trainable parameter with no gradient | `MissingGradPolicy::Error` (default) → the step fails; `MissingGradPolicy::Skip` → that parameter is skipped and listed in `skipped_missing` |
| gradient with `NaN`/`inf` | `NonFinitePolicy::Error` (default) → the step fails, nothing written, counter unchanged; `SkipStep` → nothing written, counter unchanged, `applied == false`; `SkipParameter` → that parameter is left untouched (value and moments), the others update, counter advances |

The default is the strict one everywhere: a missing or non-finite gradient is a bug until
the caller says otherwise. `SkipStep` deliberately does **not** advance the step counter,
so the bias correction of the next finite step is the one it would have had. For the same
reason the counter only advances when the step wrote at least one parameter: a step whose
parameters are all frozen or all skipped is not a completed step.

## 5. Global-norm clipping

`global_norm(&grads)` is `√Σ g²` over every value of every parameter, computed in two
passes so it cannot overflow or underflow:

1. `s = max |g|` (exact);
2. `‖g‖ = s · √( Σ (g/s)² )` with every term in `[0, 1]` and the sum in `f64`.

`the_global_norm_survives_extreme_scales` checks `1e30` (a naive sum of squares is `inf`)
and `3e-30, 4e-30` (a naive sum of squares underflows to 0). A non-finite value makes the
norm `NaN`.

`clip_grad_norm(&mut grads, max_norm) -> ClipReport`:

* `max_norm` must be finite and `> 0` (`Error::Other` otherwise);
* norm `<= max_norm` → nothing changes, `scale = 1.0`, `clipped = false`;
* norm `> max_norm` → every value is multiplied by `max_norm / total_norm`
  (`scale`), `clipped = true`;
* a non-finite gradient → the buffer is **not touched**, `total_norm = NaN`,
  `scale = 1.0`, `clipped = false`, and the offending names are in `non_finite`. What a
  non-finite gradient means is the optimizer's policy, not the clipper's.

`AdamWConfig::grad_clip = Some(max)` runs the same clip on the step's private copy of the
gradients, before the update.

## 6. Schedules

A schedule is a pure function of the 0-based step index — `lr_at(step)` — so a run is
reproducible and a resumed run needs no scheduler state. The index counts *completed*
steps: `lr_at(0)` is the rate for the first step, which is the convention
`src/bin/llmtrain.rs` uses.

| type | formula |
| --- | --- |
| `ConstantLr(lr)` | `lr` |
| `LinearWarmup(lr, w)` | `step < w`: `lr·(step+1)/w`; else `lr`. `w == 0` is constant |
| `CosineDecay(lr, total, min_ratio)` | `prog = min(step/total, 1)`, `lr·(min_ratio + (1−min_ratio)·½(1+cos(π·prog)))` |
| `WarmupCosine(lr, w, total, min_ratio)` | `warm = max(w, 1)`; `step < warm`: `lr·(step+1)/warm`; else `total' = max(total−warm, 1)`, `prog = min((step−warm)/total', 1)`, the same cosine |

`WarmupCosine::legacy(lr, warmup, total)` is `min_ratio = 0.05` — the exact closure of
`src/bin/llmtrain.rs`, verified step by step for four configurations
(`the_warmup_cosine_schedule_reproduces_the_legacy_formula`). All rates clamp at the end
of the schedule (`prog` is capped at 1), so a step past `total_steps` keeps the floor.
Constructors reject a non-finite or negative `lr`, `total_steps == 0`, and a `min_ratio`
outside `[0, 1]`.

`Optimizer::step_scheduled(&mut self, params, grads, &dyn LrSchedule)` sets
`lr = schedule.lr_at(self.step_count())` and then steps — the optimizer's own counter is
the only state a resume needs.

## 7. EMA

`Ema::new(decay)` keeps one shadow vector per parameter name, updated as the legacy kernel
does (`ptx/ema.ptx`, `kernels::ema_update`): `shadow ← decay·shadow + (1−decay)·param`.
A parameter seen for the first time is copied into its shadow (a zero shadow would drag
the average towards zero). `Ema::copy_into` writes the shadows back into the parameters;
a shape mismatch is `Error::Shape`.

## 8. Resume state

`AdamW::state()` returns `AdamWState { step, lr, slots }`, `AdamW::load_state(&state)`
restores it strictly:

* `m`/`v` length must equal `shape.numel()`, `lr` must be finite and `>= 0`;
* duplicate slot names are rejected;
* a slot the optimizer already holds with a **different shape** is rejected;
* a state that omits a slot the optimizer already holds is rejected.

All of these are `Error::State` and leave the optimizer unchanged (the state is validated
into a scratch list first). A resume also needs the parameter **values** — that half is
the checkpoint format's job (F10); with both restored the resumed run is bit-identical to
the uninterrupted one (`the_optimizer_state_round_trips_and_resumes_exactly`).

## 9. What F07 does not do

* **No device-resident update path.** Every framework `Parameter` is a host tensor (F04),
  and `nn`/`optim` may not name the CUDA shim, so there is no device parameter type for an
  optimizer to write. The legacy device kernels (`kernels::adamw_step_raw`,
  `kernels::adamw_ema_multi_raw`, `ptx/adamw.ptx`, `ptx/adamw_ema_multi.ptx`) are
  untouched and still drive `src/bin/{train,llmtrain,k2}.rs`. A device path arrives with
  the backend split of F11 and the model migration of F12. Consequently **no CPU-vs-CUDA
  parity is measured and none is claimed**; the GPU checks of this task are SKIPPED (see
  §10).
* **No legacy migration.** No binary, model or hyperparameter was changed: `unet`, `llm`,
  `llm_model`, `jepa`, `k2` and `src/bin/*` keep their inline optimizers and their
  schedule constants. F12 is the migration task; the parity test there is the gate.
* **No SGD, no parameter groups, no per-parameter hyperparameters, no LR finder.**
  AdamW is the one optimizer the task asks for.
* **No training loop, metrics, callbacks or checkpoint format** — F09/F10.
* **No gradient accumulation across graphs on the tape itself**: accumulation is the
  `Gradients::accumulate` of the host buffer; a `Graph` is still single-use (F03).

## 10. Evidence

All of `tests/optim_framework.rs` (33 tests, host-only):

| what | test |
| --- | --- |
| analytic single AdamW step (hand-computed value, moments, report) | `adamw_single_step_matches_the_hand_computed_value` |
| CPU reference against the legacy `llm_model::adamw_step` + torch anchor | `adamw_matches_the_legacy_update_rule` |
| clipping scales by the global norm | `clip_grad_norm_scales_by_the_global_norm` |
| clipping below the threshold is a no-op | `clipping_below_the_threshold_changes_nothing` |
| bad threshold rejected | `clipping_rejects_a_bad_threshold` |
| numerically safe reduction (`1e30`, `3e-30`) | `the_global_norm_survives_extreme_scales` |
| non-finite reported, never scaled | `a_non_finite_gradient_is_reported_and_never_scaled` |
| accumulation + zeroing + shape check | `gradients_accumulate_and_zero`, `gradients_reject_a_mismatched_shape_on_accumulation` |
| leaf tag = parameter id | `a_parameter_leaf_is_tagged_with_the_parameter_id` |
| collection sums the leaves of one parameter | `from_graph_collects_and_sums_the_leaves_of_a_parameter` |
| collection omits a parameter without a gradient | `from_graph_omits_a_parameter_without_a_gradient` |
| missing-gradient policies | `a_missing_gradient_is_an_error_by_default`, `the_skip_missing_policy_skips_only_that_parameter` |
| frozen parameter skipped | `a_frozen_parameter_is_skipped_not_an_error` |
| non-finite policies (Error / SkipStep / SkipParameter) | `non_finite_gradients_follow_the_configured_policy` |
| optimizer clip works on a copy | `the_optimizer_clips_a_copy_of_the_gradients` |
| schedule boundaries | `constant_schedule_returns_the_same_rate_everywhere`, `linear_warmup_boundaries`, `cosine_decay_boundaries`, `warmup_cosine_boundaries` |
| legacy schedule formula reproduced | `the_warmup_cosine_schedule_reproduces_the_legacy_formula` |
| schedule drives the optimizer | `a_schedule_drives_the_optimizer_through_step_scheduled` |
| resume state | `the_optimizer_state_round_trips_and_resumes_exactly` |
| mismatched state rejected | `a_mismatched_optimizer_state_is_rejected`, `a_mismatched_gradient_shape_is_rejected`, `a_gradient_for_an_unknown_parameter_is_rejected` |
| deterministic update | `the_update_is_deterministic` |
| micro-batch accumulation equals one full batch | `micro_batch_accumulation_matches_one_full_batch` |
| a tiny model trains | `a_tiny_model_trains_with_the_optimizer_and_scheduler` |
| EMA | `ema_averages_the_parameters` |
| L7 source rules | `optim_source_rules` |
| `Optimizer` is object safe | `the_optimizer_trait_is_object_safe` |

### GPU checks — SKIPPED

The scheduled environment has **no GPU** (the user's RTX 3050 is not available to it), so
no CUDA/PTX check was attempted. The GPU checks of F07 are **SKIPPED, not passed**:

* the legacy device AdamW/EMA parity test (`tests/optim.rs::m10_adamw_and_ema`) — needs
  the CUDA driver; user command: `cargo test --release --test optim -- --nocapture`;
* a device-path parity of the new optimizer — there is no device implementation of the
  new layers to compare against (§9); user command after F11/F12:
  `cargo test --release --test optim_framework -- --nocapture`.
