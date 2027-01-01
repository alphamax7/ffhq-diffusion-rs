# Reproducibility

What makes a run repeatable, and exactly what toolchain the recorded results were
produced with.

## 1. The rules the code follows

* **No global RNG.** Every random choice comes from a generator you construct with an
  explicit seed: `data::sampler::SplitMix64::new(seed)`, `unet::Rng::new(seed)`, and the
  layers' construction-time seed (`Linear::new(cfg, seed)`, `MultiHeadAttention::new(cfg,
  seed)`, …). There is no `rand` dependency, no thread-local state, no clock.
* **No hidden environment read.** The only environment variables the crate reads are the
  kernel switches (`FFHQ_DB`, `FFHQ_F16`, `FFHQ_WINO`), the profiler (`FFHQ_PROFILE`), the
  progress bar (`NO_PROGRESS`) and a debug flag (`FFHQ_DEBUG`). None of them changes a
  numeric result — the kernel switches choose an implementation whose parity is tested.
* **No wall-clock in a result.** Times are reported (`TrainReport`, `EpochRecord
  .duration_ms`, `measure_forward_millis`) but never feed a metric, a split or a
  decision.
* **Order is derived, not drawn.** The data sampler's order comes from
  `data::sampler::epoch_seed(seed, epoch)`, so a shuffled epoch is a pure function of
  `(seed, epoch)`.
* **The task is a pure function of `(split, epoch, index)`.** That is the contract of
  `train::Task::batch`, and it is what makes a resumed run repeat the batches the
  interrupted run would have seen.
* **The learning-rate schedule is a pure function of the step index** (`optim::sched`),
  so a resumed run needs no scheduler state — only the optimizer's step counter.
* **The framework has no `unsafe`, no thread, no global mutable state** on the
  mathematical path; `tests/architecture.rs` and the per-layer source rules
  (`tests/functional.rs`, `tests/autograd.rs`, `tests/optim_framework.rs`,
  `tests/reasoning_arch.rs`) assert this by scanning the source.

## 2. Reproducing a run

```bash
# a framework walk-through: prints the same numbers on every run
cargo run --example getting_started
cargo run --example decoder_block
cargo run --example dataset_trainer
cargo run --example checkpoint_resume
cargo run --example math_task
cargo run --example graph_reasoning

# the recorded experiments
cargo run --release --example reasoning_arch      # F14 numbers, docs/REASONING_ARCH_CONTRACT.md §7
cargo run --release --example scaling_report      # F15 numbers, docs/SCALING_CONTRACT.md
cargo run --example k2_models                     # F12 model parity
cargo run --example tiny_mlp                      # F12 family 1
cargo run --example jepa_predictor                # F12 family 3
```

The seed is a constant in each example (and a parameter of every generator), so the
output is the same on any machine that builds the same code. The examples are
CPU-only; none of them needs a GPU.

To reproduce a whole training run of the **legacy** GPU trainer, the exact commands and
flags are in `USAGE.md` and `k2/REPRODUCE.md`; the frozen K2 artifacts have their own
hashes in `k2/CYCLE010_MANIFEST.json`.

## 3. Resuming a run

A checkpoint is three things (`docs/CHECKPOINT_FORMAT.md`):

1. the **state dict** — every parameter and buffer, by its `Module` name;
2. the **config** — the key/value pairs a model needs to be rebuilt
   (`ArchConfig::to_pairs` / `from_pairs` for `ReasoningNet`);
3. the **`TrainingState` scalars** — `trainer.epoch`, `trainer.global_step`,
   `trainer.best_*`, `trainer.epochs_without_improvement`, `optimizer.step`,
   `optimizer.lr`, `rng.state`, `data.epoch`, `data.cursor`, `run.seed`,
   `scheduler.descriptor`.

The optimizer's moments go in the same state dict under `optimizer.m.<name>` and
`optimizer.v.<name>`. `examples/checkpoint_resume.rs` does the whole round trip and
**asserts** that the resumed run's per-epoch losses equal the uninterrupted run's, bit
for bit.

## 4. Frozen artifacts

The Cycle 009/010 experiment and its evidence are frozen: `k2/`, `tests/data/`, the K2
manifests and their SHA-256 hashes. `tests/frozen_artifacts.rs` and `tests/k2_final.rs`
assert that they are intact; no framework task may modify them. The framework work is
additive — nothing under `k2/` was touched by F00–F16.

## 5. Tested toolchain

The crate has **no dependencies**: `Cargo.toml`'s `[dependencies]` is empty, `edition =
"2021"`, and the only external interface is the NVIDIA driver library loaded at runtime.

| what | version used for the recorded results |
| --- | --- |
| Rust | **1.76.0** (rustc 1.76.0, cargo 1.76.0) |
| C linker | gcc 11.4.0 (`gcc-11` from Ubuntu jammy) |
| OS | Debian 12 (bookworm), x86_64, CPU only |
| GPU | none in the scheduled agent environment (the user's RTX 3050 Laptop, sm_86, for the GPU checks) |
| profile | debug (`cargo test`, `cargo run --example`); release with `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2` where a release build was needed |

The scheduled sandbox has no Rust toolchain and `static.rust-lang.org` is not reachable
from it, so each run installs Rust 1.76.0 + cargo from Ubuntu jammy `.deb`s fetched from
`archive.ubuntu.com` into a sysroot (`/scratch/work/sysroot`), with `cc` → `gcc-11`,
`RUSTFLAGS` pointing the linker at that sysroot, and `LD_LIBRARY_PATH` set to its rust
library directory. The details, with the exact commands, are in
`research/framework/PROGRESS.md`.

Notes:

* The crate's `[profile.release]` uses `lto = "fat"`, `codegen-units = 1`; a full release
  build does not finish inside the 300 s sandbox command limit. When a release build is
  needed, override `CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_OPT_LEVEL=2`.
* The GPU checks (CUDA/PTX kernel runs, GPU parity, GPU benchmarks) are **not** run in the
  scheduled environment: they need the user's RTX 3050. They are recorded as SKIPPED in
  `research/framework/PROGRESS.md`, with the exact command to run them:
  `cargo test --release -- --nocapture` and, for the benchmarks,
  `cargo test --release --test bench -- --ignored --nocapture`.
* One pre-existing failure is documented and unrelated to the framework work:
  `tests/bpe.rs::train_encode_decode_roundtrip` (`vocab 272 != 300`), which fails
  identically on the untouched base commit. It is recorded for F04–F15 in
  `research/framework/PROGRESS.md`.

## 6. Reproducibility checklist for a new experiment

1. Fix the seed; write it down.
2. Build the data with a generator whose version string is recorded (`k2::graph::
   GENERATOR_VERSION`, `reasoning::dataset::PREPROCESS_VERSION`).
3. Split by a rule that cannot leak: the near-duplicate key (`ReasoningRecord::
   near_duplicate_key`), a `SplitPlan`, or the frozen K2 split specs.
4. Verify every label with the oracle (`reasoning::oracle`, `k2::graph::bfs`) — never take
   a model's word for it.
5. Record the config next to the checkpoint (`Checkpoint::set_config`).
6. Report what was measured, on what hardware, with which command. Do not upgrade a
   hypothesis to a result because a test passed.
