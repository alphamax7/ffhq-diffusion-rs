# ffhq-diffusion-rs

Zero-dependency Rust port of `ffhq-ddpm-4gb`: a DDPM for FFHQ at 64x64, running on the
GPU through the NVIDIA driver's own API. No crates, no CUDA toolkit, no PyTorch.

The only external interface is the driver library that ships with the GPU:
`nvcuda.dll` (Windows) or `libcuda.so.1` (Linux), loaded at runtime in `src/gpu.rs`.

## Quick start

```bash
cargo test --release -- --nocapture          # milestones + llm + llm_model + ptx_lint
python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin --size 64 --jobs 8
cargo run --release --bin train  -- --data data/ffhq64.bin --out runs/ffhq64 --steps 10000 --autotune
cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples --steps 100
```

A 10 000-step run at batch 8 takes about 52 minutes on an RTX 3050 Laptop (311 ms/step).
Full usage guide (every flag, the data format, the library API, examples):
[`USAGE.md`](USAGE.md). Measured facts and the parity anchors: [`FINDINGS.md`](FINDINGS.md).

## Using the framework (F16)

The crate is also a reusable, PyTorch-like neural-network framework: `Tensor`/`Device`,
an explicit autograd tape, functional ops, `Module`/`Parameter` layers, `AdamW` and
schedules, datasets and a `DataLoader`, a `Trainer`, versioned checkpoints, the migrated
model families and the reasoning stack. It runs on **host (CPU) tensors**; the CUDA path
is the legacy U-Net/LLM code above.

```bash
cargo run --example getting_started     # device, tensor, op, model, loss, backward, optimizer step
cargo run --example dataset_trainer     # dataset -> dataloader -> task -> trainer
cargo run --example checkpoint_resume   # save, restore, resume bit-identically
cargo run --example math_task           # verified arithmetic data, oracle, trained model
cargo run --example graph_reasoning     # graph reachability, BFS oracle, Cln0
cargo doc --no-deps --open              # the rustdoc for every public item
```

Start at [`docs/README.md`](docs/README.md): the API guide, the capability table, the
migration guide, the performance guide and the reproducibility notes, plus one contract
per layer. Nothing in the framework needs a GPU; the GPU checks are the legacy binaries
and the `#[ignore]` benchmarks in `tests/bench.rs`.

## Files

| file | role |
| --- | --- |
| `src/gpu.rs` | re-export shim: the CUDA bindings live in `src/backend/cuda/` (F11) |
| `src/backend/` | the backend layer: CUDA driver shim (`cuda/`), typed `BackendError`, immutable `KernelPlan`, capability queries, the kernel registry |
| `src/kernels/` | launchers for every kernel, split by family (`gemm`, `conv`, `conv_nhwc`, `conv_tc`, `conv_wino`, `conv_f16`, `norm`, `attention`, `optim`, `sampling`, `elementwise`, `layout`); `ptx.rs` holds every `include_str!` |
| `ptx/` | 97 `.ptx` files (101 kernel entries), loaded with `include_str!` |
| `src/diffusion.rs` | cosine beta schedule, alphas_cumprod, q_sample (pure CPU maths) |
| `src/unet.rs` | the UNet: weights, device-resident forward/backward, `WeightCache`, `KernelPlan` |
| `src/data.rs` | flat binary image reader for the trainer |
| `src/cli.rs` | shared argument scanner for the five binaries |
| `src/k2/` | the MicroMind experiment (k2): graph generator + BFS oracle, node encoding, dataset file, models, cost accounting, audit, manifest |
| `k2/README.md` | the k2 experiment: question, splits, implementation order, cost accounting, audit |
| `k2/PROTOCOL.md`, `k2/EXPERIMENT_MANIFEST.json` | the frozen Cycle 009 protocol and its machine-readable manifest |
| `k2/CYCLE010_MANIFEST.json`, `k2/REPRODUCE.md` | the Cycle 010 (final) manifest and the exact reproduction commands |
| `src/bpe.rs` | byte-level BPE: pre-tokenize, train merges, encode/decode (same `BPEV1`/`BPEM1` files as `tools/bpe.py`) |
| `src/r2/` | R2-00 vertical slice: exact-rational linear equations and propositional logic — typed state/actions, independent checkers, deterministic split generators, baselines (see `R2_00_REPORT.md`) |
| `src/jepa/` | experimental JEPA side loss for the LLM (predictor MLP + cosine loss) |
| `src/prof.rs` | optional per-op profile (`FFHQ_PROFILE=1`) |
| `src/progress.rs` | zero-dependency tqdm-style progress bar |
| `src/bin/train.rs` | the trainer: AdamW+EMA (one fused launch), warmup, checkpoints, DDIM samples, autotune |
| `src/bin/sample.rs` | the DDIM sampler (device NHWC forward, built-in PNG encoder) |
| `src/llm.rs`, `src/llm_model.rs`, `src/bin/llmtrain.rs`, `src/bin/llmsample.rs` | LLM ops and a tiny decoder-only LLM (RMSNorm/RoPE/SwiGLU, KV-cached sampling) |
| `src/bin/bpetool.rs` | BPE trainer and tokenizer (`train`, `encode`, `--jobs` threads) |
| `tests/{conv,norm,attn,optim,sampler,unet,milestones}.rs` | the 11 milestone tests, split per topic, shared helpers in `tests/common/mod.rs` |
| `tests/llm.rs`, `tests/llm_model.rs` | LLM kernel parity (5) and 10 model tests: host/device parity, finite-difference gradients, device AdamW, batched-vs-single, JEPA, checkpoint round-trip |
| `tests/bpe.rs` | pre-tokenization, train/encode/decode round-trip, save/load |
| `tests/k2.rs` | BFS oracle, generator invariants, permutation, split ranges, encoding, file round-trip |
| `tests/k2_audit.rs`, `tests/k2_manifest.rs` | split audit, leakage, shortcut baseline, regeneration check; manifest schema, validation, cost/param consistency |
| `tests/k2_final.rs` | SHA-256 vectors, exact isomorphism, adversarial holdouts, the final manifest and its hash |
| `tests/ptx_lint.rs` | static checks over every `ptx/*.ptx`: header, entry, `.maxntid`, labels, register bounds |
| `tests/device_train.rs` | the trainer's own path (device-bound weights, GradSink, fused AdamW) vs the host reference |
| `tests/bench.rs` | timings (`#[ignore]`): ops, UNet, `bench_sweep`, `diag_occupancy`, `diag_f16`, `bench_sample`, `bench_dw_split` |
| `tools/export_bin.py` | packs an image folder into the flat binary the trainer reads (thread pool) |
| `tools/bpe.py` | Python reference BPE (same commands and formats as `bpetool`) |
| `AUDIT.md` | the architecture/performance audit and its ranked roadmap |

## R2-00 (reasoning slice)

`src/r2/` is the isolated R2-00 vertical slice (exact-rational one-variable linear
equations + propositional logic). It is not part of the diffusion/LLM code and adds no
dependency. Run it with:

```bash
cargo test  --release --test r2_00 -- --nocapture     # Gates A-E
cargo run   --release --bin r2_00 -- r2_00_results.json
```

The full record (design choices, splits, leakage audit, baselines, limitations) is
`R2_00_REPORT.md`; the implementation plan is `R2_00_IMPLEMENTATION_PLAN.md`.

### R2-01 (exact rational expression evaluation)

`src/r2/expr.rs` (AST, state, actions, executor, policies, independent checker),
`src/r2/expr_gen.rs` (deterministic splits, fingerprints, leakage audit) and
`src/r2/expr_learn.rs` (tree-encoder candidate scorer, hand-written backpropagation). Run:

```bash
cargo test --release --test r2_01 -- --nocapture     # Gates A-E
cargo run  --release --bin r2_01 -- r2_01_results.json
```

See `R2_01_REPORT.md` and `R2_01_IMPLEMENTATION_PLAN.md`; note §8 of the report (the
action schema has no wrong-but-legal action, so every legal policy scores 100 %).

### R2-01B (non-saturated action selection)

`src/r2/expr_b.rs` adds `SwapCommutativeChildren` (legal, value-preserving, non-progressing)
to the R2-01 action set, with a progress measure, a finite per-example budget and the
set-valued target; `src/r2/expr_gen_b.rs` is the versioned manifest; `src/r2/expr_learn_b.rs`
is the scorer trained on the set-valued objective. Run:

```bash
cargo test --release --test r2_01b -- --nocapture    # Gates A-E + discriminability
cargo run  --release --bin r2_01b -- r2_01b_results.json
```

Random legal solves 26.4 % of validation and the learned policy 100 % (three seeds); see
`R2_01B_REPORT.md`.

### R2-01C (state-dependent constrained reduction)

`src/r2/expr_c.rs` prices each reduction by `op_cost(kind) · (1 + operators)` and gives
each task a budget of `optimal_cost + slack`; `src/r2/expr_gen_c.rs` is the manifest and
`src/r2/expr_learn_c.rs` the learned policy. Run:

```bash
cargo test --release --test r2_01c -- --nocapture
cargo run  --release --bin r2_01c -- r2_01c_results.json
```

The encoder reaches 96–100 % on every split while a bias-only policy reaches 32–79 % and a
constant reduce preference 32–79 %; see `R2_01C_REPORT.md` and `R2_01C_DESIGN.md`.

### R2-02 (multi-step planning, blocks world)

`src/r2/plan.rs` (states, actions, BFS oracle), `src/r2/plan_gen.rs` (splits: train, val,
compositional, depth, object-count, state-pair) and `src/r2/plan_learn.rs` (permutation-
invariant features, a 321-parameter MLP, set-valued training, baselines). Run:

```bash
cargo test --release --test r2_02 -- --nocapture
cargo run  --release --bin r2_02 -- r2_02_results.json
```

See `R2_02_REPORT.md`.

Baselines: the deterministic reference solver (oracle control), an independently written
rule-based policy, a random legal-action policy, and the small learned typed-action
scorer in `src/r2/learned.rs` (a linear softmax over 22 id-free candidate features,
trained on `math/train`, 22 parameters).

## Tests

| id | what | state |
| --- | --- | --- |
| m0 | crate builds with zero dependencies | done |
| m3 | cosine betas + alphas_cumprod match PyTorch | done |
| m6 | conv3x3 forward + backward (+ finite differences) | done |
| m7 | GroupNorm + SiLU forward + backward | done |
| m8 | scaled-dot-product attention forward + backward | done |
| m9 | UNet forward parity vs PyTorch (<1e-5) | done |
| m10 | AdamW + EMA step parity | done |
| m11 | DDIM sampler parity | done |
| m12 | training step parity: loss + weight deltas | done |
| — | `gemm_tf32_matches_fp32`, `unet_tc_matches_fp32` | done |
| — | `device_train` (trainer path vs host reference), `ptx_lint` (97 files, 101 entries) | done |
| — | 5 lib tests: 3 progress + 2 RNG (range, unit variance) | done |

The GPU tests print `SKIP ...` and pass when no CUDA driver is present, so the suite is
safe to run anywhere.

## How parity is defined

Same maths, not identical bits. Reference values come from PyTorch running the same
formula; m3 and m4 compare against numbers PyTorch produced. Later milestones compare
tensor by tensor, tolerance 1e-5 for forward passes. The fp32 kernels are the oracle and
the tf32 tensor-core path is checked against them (2e-3 relative forward, 1e-2 gradients).

## Data layout: channels-last (NHWC)

Every activation in the device path is `(n, h, wd, c)`; weights stay in the PyTorch layout
and are transposed once per step by `WeightCache::wt_conv` / `wt_dx` / `wt_1x1`.
`forward_with_cache` converts the NCHW input on the host and converts the output back, so
the public API is unchanged. `unet::forward` (host path) stays NCHW as the reference.

- the 3x3 conv is an implicit GEMM: 9 taps outside, k = `cin` in chunks of 32, tile
  32 pixels x 32 cout, shared tiles with a 36-float stride (conflict-free for the mma
  fragment pattern), 4 warps x 16x16, 8 accumulators per thread
- 1x1 conv is the same tile with no tap loop; stride-2 conv is the same tile with
  stride-2 tap offsets (and a parity check in dX)

## Performance (RTX 3050 Laptop, measured)

~311 ms/step at batch 8, 64x64 (`[fwd ~65 bwd ~200 opt 1.4 sync 9]`) — measured runs
drift 30-50 % with GPU clocks, so compare ratios inside one run. Kernel-only: 64ch 64x64
conv 0.12 ms, 56 registers, 9 blocks/SM (75 % occupancy), gn+silu 1.3 ms, attention
0.24/0.72 ms. The per-op profile (`FFHQ_PROFILE=1`) puts 35 % of the step in conv3_bwd
(2.19 ms x 41), 10 % in attention_bwd (5.09 ms x 5), and ~13 % in host-side work
(time MLP backward 21.6 ms/step, 132 weight transposes 16.3 ms/step, time MLP forward
8.4 ms/step, batch build 6.6 ms/step).

What got it there:

- **module cache** — `gpu.module(ptx)` loads each PTX blob once (`cuModuleLoadDataEx` was
  ~0.36 ms per launch, more than the 0.12 ms conv kernel itself)
- **register cut** — packed per-pixel coordinates (x0/y0 in one word, `base = rowbase + x0`)
  and epilogue pointer loads: 96 -> 56 registers, 5 -> 9 blocks/SM
- **fused AdamW + EMA** — `adamw_ema_multi`, one launch for all 268 tensors via descriptor
  arrays (opt 9.6 -> 1.4 ms)
- **KernelPlan + `--autotune`** — per-shape conv3 variant chosen at startup, guarded by a
  numerical check against fp32 (that is what rejects f16: its 65504 range saturates on
  this model's ~1e6 activations)
- **fused bias+residual conv epilogue** (`conv3_nhwc_fwd_tc_res`) for same-channel blocks
- **tensor cores** are the default (`--no-tc` drops to fp32); Winograd F(2x2) and f16
  convs are opt-in and measure at par with tf32 at kernel level
- **split-K dW** — the weight-gradient kernels looped over every pixel in one block
  (36 and 4 blocks on 14 SMs); splitting the loop across blocks with atomic accumulation
  gave 1.53x (3x3) and 2.99x (1x1) in an in-process A/B (`bench_dw_split`), and the bias
  gradient is fused into the same kernel
- **time projection on device** — `tp = t_silu @ tp_w^T + tp_b` and its backward as gemms
  plus `colsum_rows`; replaced 18 host loops and 18 device-to-host syncs per backward
  with one download

## LLM trainer (same kernels)

`llmtrain` trains the tiny decoder-only LLM on byte-level TinyStories. It is device-resident:
weights, gradients and AdamW moments stay on the GPU, the whole batch runs as one pass
(`batch * seq` rows, `batch * heads` attention blocks), and only two floats come back per
step (gradient norm, loss). Measured on the 3050 at `--size large`, batch 8: 347 ms/step
(753 before the device-resident work), 596 GFLOP/s, 2 949 tokens/s.

## Notes

- PTX targets `sm_86`; the driver JITs it for the real device (the 3050 A reports the
  compute-8.9 limits: 14 SMs, 1536 threads/SM, 64K registers/SM, 100 KB shared/SM).
- Every test run prints the build line first: `ffhq-diffusion-rs 0.2.0 (built ...)`.
  The stamp comes from `build.rs` (std only) and changes on every rebuild.
- `tests/data/unet_parity.bin` (197 KB): a tiny PyTorch UNet (image 8, base 8, mults 1,2,
  res blocks 1, attention at 4, time_dim 32, heads 2, 48,851 params) dumped as
  config ints + tensors + input + t + expected output. `tests/data/train_step.bin`: one
  torch training step on the same tiny UNet (loss + 128 gradients + weights after AdamW).
- `FFHQ_DEBUG=1` makes the forward print the first stage whose tensor goes non-finite.
- `FFHQ_PROFILE=1` turns on the per-op profile (`src/prof.rs`): every timed op is followed
  by a sync (~0.44 ms each, 503 ops/step), and the table is printed at the end of a
  training run. Read the shares, not the absolute total.
- The RNG is a 64-bit LCG: `next_u32` returns the top 32 bits, `next_f32` covers [0, 1)
  and `normal()` is Box-Muller with unit variance (two unit tests pin this). Weights start
  from PyTorch's Kaiming-uniform init (U(-1/sqrt(fan_in)), attention `proj` zero), so the
  initial loss is ~2 rather than 55.
- The trainer log prints `corr` (prediction/noise correlation) and `p_rms` next to the
  loss: `corr ~ 0` with `loss = 1 + p_rms^2` means the model collapsed to a constant.

## Training

Pack the images once, then train:

    python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin --size 64 --jobs 8
    cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 10000 --autotune

Options: `--batch N`, `--lr F`, `--wd F`, `--ema F`, `--warmup N`, `--no-tc`, `--autotune`,
`--log-every N`, `--save-every N`, `--sample-every N`, `--sample-steps N`,
`--sample-count N`, `--seed N`, `--resume`.

`<out>/last.bin` is a checkpoint (weights + AdamW moments + EMA shadow); `--resume`
continues from it. `--sample-every` writes a DDIM sample grid as a PPM. Timesteps are
drawn per image; the log prints the batch's `t` range, the loss split into low/mid/high
noise levels, the `[fwd bwd opt sync]` split and the gradient/weight RMS of four tensors.

## Sampling

    cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples

Takes the EMA weights (`--weights raw` for the live weights), runs DDIM from pure noise
through the device NHWC forward with a weight cache, and writes one PNG per image plus
`grid.png` (built-in PNG encoder, no crate). Options: `--count N` (default 16), `--steps N`
(DDIM steps, default 50), `--seed N`, `--weights ema|raw`, `--no-tc`, `--autotune`, `--ppm`.
