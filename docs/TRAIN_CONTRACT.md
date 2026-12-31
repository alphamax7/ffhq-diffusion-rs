# Training engine contract (F09)

Status: implemented in `src/train/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This is the authoritative description of the layer
F09 introduces: the trainer, its configuration, the task interface, the weighted metric
accumulator, the callbacks, the phase profiler and the failure classification. Design
background: `FRAMEWORK_ARCHITECTURE.md` §3 (`train` = layer L9), §4.6,
`research/framework/tasks/F09_TRAINING_ENGINE.md`.

## Modules

| path | contents |
| --- | --- |
| `src/train/mod.rs` | module docs and re-exports |
| `src/train/config.rs` | `TrainerConfig`, `EarlyStopConfig`, `MetricMode`, `RunMetadata` |
| `src/train/task.rs` | the `Task` trait — the task-specific half of a run |
| `src/train/engine.rs` | `Trainer`, `TrainerState`, `BestEpoch`, `StopReason`, `StepInfo`, `ValidationRecord`, `EpochRecord`, `TrainReport` |
| `src/train/metrics.rs` | `MetricSample`, `MetricEntry`, `MetricAccumulator` |
| `src/train/callback.rs` | `Callback`, `TrainBeginInfo`, `EpochBeginInfo`, `EpochEndInfo`, `TrainEndInfo`, `HistoryCallback` |
| `src/train/profiler.rs` | `PhaseProfiler`, `PhaseStat` |
| `src/train/error.rs` | `TrainError`, `TrainFailure`, `TrainFailureKind`, `TrainPhase`, `is_out_of_memory` |

`train` imports `crate::core`, `crate::tensor`, `crate::autograd`, `crate::nn`,
`crate::optim`, `crate::data`, `crate::progress` and itself only — enforced by
`tests/training_engine.rs::train_source_rules`, a source-text check that also rejects
`unsafe`, `std::env`, `thread_local!`, a `static` item, `panic!`, `.unwrap(`, `.expect(`
and any CUDA symbol. There is no global and no thread-local state: the gradient buffer,
the counters and the profiler are fields of one `Trainer`.

Nothing outside `src/train/` was changed except one added line in `src/lib.rs`
(`pub mod train;` plus a doc bullet). `gpu.rs`, `kernels.rs`, `unet.rs`, `llm.rs`,
`llm_model.rs`, `jepa/**`, `k2/**`, `bpe.rs`, `ckpt.rs`, `data.rs`, the `data/`,
`nn/`, `optim/`, `autograd/`, `tensor/`, `functional/` and `core/` modules, `ptx/**`, the
binaries and every pre-existing test file are untouched.

## 1. The split: engine vs task

The engine owns everything generic:

* the loop over epochs and batches;
* the order of one step (§2), gradient accumulation and clipping;
* the train/eval mode transitions;
* the epoch and optimizer-step counters, and the early-stopping state;
* the validation pass and the weighted metric aggregation;
* step/epoch logging, the progress bar, the callbacks;
* the failure policy (§6).

A `Task` supplies only what only the task knows:

| `Task` method | meaning |
| --- | --- |
| `model(&self) -> &dyn Module` | the module tree whose parameters are trained and whose mode is switched |
| `batches_per_epoch(split)` | how many batches one epoch of a split has |
| `batch(split, epoch, index)` | the batch at that triple — **deterministic in the triple** |
| `forward(&self, graph, batch, mode)` | the model forward, recording into the graph |
| `loss(&self, graph, batch, output)` | the scalar loss of one batch |
| `loss_weight(&self, batch)` | the samples/tokens the loss was averaged over |
| `metrics(&self, batch, output, loss)` | per-batch metrics, each a mean and its weight |
| `name(&self)` | a short name for logs and reports |
| `set_seed(&mut self, seed)` | the run's seed, handed over once before the loop |

`Task` is object safe for a fixed `(Batch, Output)` pair:
`Box<dyn Task<Batch = B, Output = O>>` compiles
(`tests/training_engine.rs::the_task_trait_is_object_safe`).

## 2. One optimizer step, in order

```text
for each micro-batch of the accumulation window:
    batch       task.batch(Split::Train, epoch, index)
    forward     task.forward(&mut graph, &batch, Mode::Train)   -> graph records
    loss        task.loss(&mut graph, &batch, &output)          -> must be a finite scalar
    backward    graph.backward(&loss)                           -> one graph per micro-batch
    collect     Gradients::from_graph(&graph, &named)           -> must be all-finite
    accumulate  accum.accumulate(&g)
    metrics     task.metrics(&batch, &output, loss)             -> weighted into the epoch
then, once per step:
    scale       accum *= 1 / micro_batches
    clip        optim::clip_grad_norm(&mut accum, max)          (when clip_grad_norm is set)
    step        optim.step_scheduled(&named, &accum, schedule)
    zero_grad   optim.zero_grad(&mut accum)                     (after the step)
```

* The named parameter list is `nn::named_parameters(task.model())`, read **once** before
  the loop: tied weights appear once and are updated once.
* The gradient buffer is one `Gradients` value owned by the trainer. `zero_grad` runs
  **after** the update, so the next window starts from a zeroed buffer that still holds
  its keys: a parameter that had a gradient in the previous step contributes a zero
  gradient, not a missing one (this is the `MissingGradPolicy::Error` default's
  counterpart — a parameter that *never* gets a gradient is still an error).
* `tests/training_engine.rs::the_step_order_is_forward_loss_backward_clip_step_zero_grad`
  pins the observable order with a recording `Optimizer` (which sees `step` then
  `zero_grad`) and a recording `Task` (which sees `forward` then `metrics`).

### Gradient accumulation

With `grad_accum_steps = k` the engine sums the gradients of `k` micro-batches and
**scales the sum by `1/k`** before clipping and stepping. With equal-sized micro-batches
that is exactly the gradient of the mean loss over the union, so
`gradient_accumulation_matches_one_full_batch` asserts the accumulated update equals the
one-batch update to 1e-6. A window is closed early by the epoch's last batch
(`a_partial_accumulation_window_still_steps_at_the_end_of_the_epoch`), so an epoch never
leaves a dangling gradient.

### Clipping

`clip_grad_norm` (F07) scales the accumulated buffer in place when the global L2 norm
exceeds the threshold. `StepInfo::grad_norm` and `EpochRecord::mean_grad_norm` report the
**pre-clip** norm (`ClipReport::total_norm`), so a clipped step is visible in the record.
`AdamWConfig::grad_clip` remains available as the optimizer's own clip; the engine does
not set it.

## 3. Modes

`nn::set_mode(task.model(), Mode::Train)` before each epoch's training loop,
`nn::set_mode(task.model(), Mode::Eval)` before the validation pass, and
`Mode::Eval` again when the run ends (the state a caller wants for inference). A
mode-aware layer reads its own `ModeCell`; the `mode` argument to `Task::forward` is there
for a task that branches itself.

## 4. Validation

The validation pass runs `task.batch(Split::Validation, …)`, `task.forward(…, Mode::Eval)`
and `task.loss(…)` on a **fresh `Graph` per batch** and never calls `backward`.

F03 has no global `no_grad` flag by design (`docs/AUTOGRAD_CONTRACT.md` §1: "the graph is
explicit"), so "without gradient recording" is spelled here as: no backward, no gradient
collection, no optimizer interaction. The engine enforces it — after each validation
forward and after each validation loss it checks `Graph::has_backwarded()` and stops with
`TrainFailureKind::Task` if a task ever backwarded the validation graph
(`a_task_that_backwards_during_validation_is_refused`).

The isolation is measured, not asserted:
`validation_never_records_a_gradient_and_never_moves_a_parameter` runs the same task with
`validate_every = 1` and with `validate_every = 0` and asserts the final weights and the
optimizer step count are identical, and probes (inside the task's validation forward) that
`Gradients::from_graph` on the validation graph is empty and the graph was not backwarded.

## 5. Metrics: sample/token weighting

A metric is the **weighted mean of the per-batch values**, weighted by the number of
samples (or tokens) the batch value covers:

```text
epoch mean = Σ_b (batch_mean_b · weight_b) / Σ_b weight_b
```

`MetricAccumulator` stores `(total, weight)` per name in `f64` (a `f32` sum over a long
epoch loses the small terms). `add_mean(name, mean, weight)` adds `mean * weight` to the
total; `add_sum(name, total, weight)` adds the total directly; `merge` adds another
accumulator. A negative or non-finite weight, a non-finite value, an empty name, a name
with a space, and a non-zero total with a zero weight are all `Error::Other`.

The loss is aggregated the same way, weighted by `Task::loss_weight`. With 6 rows in
batches of 4 and 2 the epoch loss equals the loss of one batch of all 6 rows, and the
`ymean` metric equals the overall mean 3.5 rather than the mean of the batch means (4.0)
(`metrics_are_weighted_by_samples_not_by_batch`).

## 6. Failure behaviour

| situation | result |
| --- | --- |
| loss is `NaN`/`Inf` | `TrainError::Failure { kind: NonFiniteLoss, phase: Loss }` — no backward, no step, counters unchanged, parameters unchanged |
| validation loss is `NaN`/`Inf` | `TrainError::Failure { kind: NonFiniteLoss, phase: Validation }` |
| a gradient is `NaN`/`Inf` | `TrainError::Failure { kind: NonFiniteGradient, phase: Backward }` — the step is refused |
| an allocation fails out of memory | `TrainError::Failure { kind: OutOfMemory, phase: <the phase> }` |
| the loss is not a scalar | `TrainError::Failure { kind: Task, phase: Loss }` |
| a task backwarded the validation graph | `TrainError::Failure { kind: Task, phase: Validation }` |
| 0 training batches / 0 validation batches | `TrainError::Error(Error::Other(..))` |
| any other framework error | `TrainError::Error(e)` — passed through unchanged |

`TrainError` is `Clone + Debug + PartialEq`, implements `Display` and `std::error::Error`,
converts from `Error` (`From<Error>`) and back (`From<TrainError> for Error`), and answers
`kind()`, `failure()`, `phase()` and `source_error()`.

Out-of-memory detection (`is_out_of_memory`) recognises the numeric
`CUDA_ERROR_OUT_OF_MEMORY` (2) code in `Error::Backend`, and a message that says "out of
memory" in `Error::Backend`/`Error::Device`/`Error::Other`. The framework has no device
parameter yet, so this is the classification a device allocation will hit once F11/F12
bring one; a test drives the path with a task whose forward returns the driver code.

The trainer's counters stay at the last **completed** step after a failure, so
`Trainer::state()` says exactly where the run stopped and the next invocation can resume
from there.

## 7. Counters, resume and reproducibility

```rust
pub struct TrainerState {
    pub epoch: usize,                      // completed epochs
    pub global_step: usize,                // completed optimizer steps
    pub best: Option<BestEpoch>,           // best monitored validation value
    pub epochs_without_improvement: usize, // early-stopping patience counter
}
```

* `Trainer::state()` returns a copy; `Trainer::restore_state(&state)` continues from it.
  A state whose `epoch` is beyond `cfg.epochs`, or whose best value is non-finite, is an
  `Error::Other`.
* A resumed run continues at `state.epoch` and keeps `global_step`, `best` and the
  patience counter, so a stopped-and-restarted run neither repeats an epoch nor resets its
  patience.
* `a_resumed_run_continues_exactly_where_it_stopped` runs 4 epochs straight, then 2
  epochs + `restore_state` + 2 more with the same model and optimizer, and asserts the
  resumed epochs are **bit-identical** (loss, metrics, grad norms, learning rate,
  validation, weights) to epochs 2–3 of the uninterrupted run.
* Reproducibility metadata: `TrainReport::metadata` is a `RunMetadata` with the seed, the
  epoch count, the accumulation window, the clip threshold, the start epoch/step, the
  crate version and `config_fingerprint()` — an FNV-1a digest of the whole configuration
  that is stable across processes and toolchains. `RunMetadata::lines()` gives a canonical
  `key=value` form.
* Determinism itself is the task's: the engine hands the seed over through
  `Task::set_seed`, and a task derives its epoch order from `(seed, epoch)`. The test task
  uses `data::sampler::epoch_seed` + `SplitMix64`, and
  `the_same_seed_reproduces_the_run_exactly` asserts the same seed gives identical losses
  and weights while a different seed gives different ones.

Persisting the state to a file is F10's job; nothing here writes a file.

## 8. Callbacks, logging, progress, early stopping, profiling

**Callbacks.** `Callback` has five points, all with an empty default:
`on_train_begin`, `on_epoch_begin`, `on_step_end`, `on_epoch_end`, `on_train_end`. They run
in registration order, they get plain info structs (no `&mut Trainer`), and an error from
a callback stops the run. `callbacks_fire_in_registration_order_and_at_the_documented_points`
pins the exact 20-event sequence of a 2-epoch, 2-batch run with two callbacks.
`HistoryCallback` is the built-in one: it keeps the epoch records and the step records.

**Logging** is `TrainerConfig::log_every` (a `println!` per N optimizer steps; `0` = silent)
— it is configuration, not a callback, so a run can be quiet without removing a hook.
**Progress** is `TrainerConfig::progress`: one `crate::progress::Progress` bar per epoch,
which the bar itself silences when stderr is not a terminal.

**Early stopping** is `EarlyStopConfig { monitor, mode, patience, min_delta }` on the
validation record of the epoch: `"loss"` is the weighted validation loss, any other name a
validation metric. A monitor name the validation pass did not report is an error — a typo
must not silently disable early stopping. `patience` counts validation passes without an
improvement (an improvement is `candidate < best - min_delta` for `Min`, mirrored for
`Max`). With no `early_stop` configured the run still tracks `best` on the validation
loss. Early stopping requires `validate_every >= 1` (`TrainerConfig::validate` refuses the
combination).

**Profiling.** `TrainerConfig::profile` turns on `PhaseProfiler`, which times `batch`,
`forward`, `loss`, `backward`, `clip`, `step` and the validation pass. When it is off,
`measure` is `if !enabled { return f() }` — one branch, no clock read, no allocation. When
it is on, a phase reads the monotonic clock twice and adds to an existing `f64` slot; it
never synchronizes a device and never formats inside the measured region.
`profiling_is_opt_in_and_does_not_change_the_result` asserts the loss trajectory is
identical with profiling on and off, that an off profiler records nothing, and that the
report carries the phases with their call counts.

## 9. What this layer is not

* **No device path.** Every framework parameter is a host tensor (F04) and every layer is
  host-only (F06); the loop is a host loop. There is no `cuCtxSynchronize` anywhere in
  `src/train`, no device-resident optimizer, and no GPU timing claim.
* **No migrated legacy trainer.** `src/bin/train.rs`, `src/bin/llmtrain.rs` and
  `src/bin/k2.rs` keep their own loops, hyperparameters and CUDA kernels — F12 is the
  migration task and its parity test is the gate. The legacy `crate::prof` table is
  untouched.
* **No checkpoint file** (F10), **no distributed training, no LR finder, no mixed
  precision, no data-parallel, no prefetch**.
* **No `no_grad` flag** — see §4.

## 10. Commands

```bash
cargo test --test training_engine -- --nocapture      # the F09 suite (25 tests)
cargo test --no-fail-fast                             # the whole suite
```

Environment for the recorded run: Debian 12 (bookworm), rustc 1.75.0 / cargo 1.75.0,
CPU only. The pre-existing `tests/bpe.rs::train_encode_decode_roundtrip` failure
(`vocab 272 != 300`) fails identically on the untouched base commit and is not touched by
F09.

GPU checks: **SKIPPED** in the scheduled environment (no GPU — they need the user's RTX
3050, sm_86). F09 adds no device code, so the relevant GPU evidence is that the existing
device suites still pass on the user's machine:

```bash
cargo test --release --test optim -- --nocapture     # legacy device AdamW/EMA parity
cargo test --release --test unet -- --nocapture
cargo test --release --test device_train -- --nocapture
cargo test --release -- --nocapture
```
