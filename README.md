# ffhq-diffusion-rs

Zero-dependency Rust port of `ffhq-ddpm-4gb`: a DDPM for FFHQ at 64x64, running on the
GPU through the NVIDIA driver's own API. No crates, no CUDA toolkit, no PyTorch.

The only external interface is the driver library that ships with the GPU:
`nvcuda.dll` (Windows) or `libcuda.so.1` (Linux), loaded at runtime in `src/gpu.rs`.

## Run the tests

```bash
cargo test --release -- --nocapture        # 11 tests
cargo test --release --test bench -- --ignored --nocapture   # timings
```

The GPU tests print `SKIP ...` and pass when no CUDA driver is present, so the file is
safe to run anywhere. On the RTX 3050 machine they print
`device: NVIDIA GeForce RTX 3050 ...` and `vadd: 4096 elements correct`.

Full usage guide (binaries, flags, library API, examples): [`USAGE.md`](USAGE.md).

## Files

| file | role |
| --- | --- |
| `src/gpu.rs` | raw CUDA driver API bindings: driver load, context, buffer pool, module, kernel launch |
| `src/kernels.rs` | hand-written PTX kernels (all of them) plus host and `*_raw` (device-pointer) launchers |
| `src/diffusion.rs` | cosine beta schedule, alphas_cumprod, q_sample (pure CPU maths) |
| `src/unet.rs` | the UNet: weights, device-resident forward/backward, `WeightCache` |
| `src/data.rs` | flat binary image reader for the trainer |
| `src/bin/train.rs` | the trainer: AdamW, EMA, warmup, checkpoints, DDIM samples |
| `tests/milestones.rs` | one test per milestone, plus the layout / tc parity tests |
| `tests/bench.rs` | timings (`#[ignore]`): ops, full 64x64 UNet, `diag_shapes` |
| `tools/export_bin.py` | packs an image folder into the flat binary the trainer reads |
| `src/progress.rs` | zero-dependency tqdm-style progress bar, used by the trainers and samplers |
| `src/llm.rs` | LLM ops on the same driver layer: RMSNorm, RoPE, SwiGLU, row softmax, fused cross-entropy, causal mask, softmax bwd, embedding gather/scatter (`tests/llm.rs`) |
| `src/llm_model.rs` | tiny decoder-only LLM (RMSNorm + RoPE + causal attention + SwiGLU, tied embeddings), forward/backward/AdamW (`tests/llm_model.rs`) |
| `src/bin/llmtrain.rs`, `src/bin/llmsample.rs`, `tools/fetch_text.py` | LLM trainer (warmup+cosine LR, grad clip, validation, config-in-checkpoint), KV-cached sampler, and the ~200 MB text downloader |
| `FINDINGS.md` | the confirmed findings: parity anchors, layout/weight conventions, PTX rules, bugs and their causes, bench numbers |
| `USAGE.md` | how to use the crate: the two binaries and every flag, the data format, the library API, a training and a sampling loop, troubleshooting |

## Milestones

| id | what | state |
| --- | --- | --- |
| m0 | crate builds with zero dependencies | done |
| m1 | CUDA driver loads, device name reported | done |
| m2 | PTX vector add on the GPU | done |
| m3 | cosine betas + alphas_cumprod match PyTorch | done |
| m4 | q_sample matches PyTorch | done |
| m5 | GEMM kernel matches a CPU reference | done |
| m6 | conv3x3 forward + backward | done |
| m7 | GroupNorm + SiLU forward + backward | done |
| m8 | scaled-dot-product attention forward + backward | done |
| m9 | UNet forward parity vs PyTorch (<1e-5) | done |
| m10 | AdamW + EMA step parity | done |
| m11 | DDIM sampler parity | done |
| m12 | training step parity: loss + weight deltas | done |

The suite is trimmed to the minimum: m0, m3, m6, m7, m8, m9, m10, m11, m12 plus
`gemm_tf32_matches_fp32` and `unet_tc_matches_fp32` (11 tests). The per-kernel NHWC-vs-NCHW
and tc-vs-fp32 parity tests were dropped once the layout settled; `tests/bench.rs` still has
the op-level timing harness (`--ignored`).

## How parity is defined

Same maths, not identical bits. Reference values come from PyTorch running the same
formula (`ffhq_diffusion/diffusion.py`); m3 and m4 compare against numbers PyTorch
produced. Later milestones compare tensor by tensor, tolerance 1e-5 for forward passes.

## Data layout: channels-last (NHWC)

Every activation in the device path is `(n, h, wd, c)`; the model weights stay in the
PyTorch layout and are transposed once by `WeightCache::wt_conv` / `wt_1x1`.
`forward_with_cache` converts the NCHW input on the host and converts the output back,
and `backward` does the same for `d_out`, so the public API is unchanged.

- a pixel's channels are contiguous, so the 3x3 conv reads them coalesced
- the conv is an implicit GEMM: the 9 taps are a loop outside, the k dimension is `cin`
  in chunks of 8, the tile is 32 pixels x 32 cout with `sA[32][8]` / `sB[8][32]` in shared
  memory and 8 accumulators per thread. The im2col matrix is never materialised.
- 1x1 conv is the same tile with no tap loop; stride-2 conv is the same tile with
  stride-2 tap offsets (and a parity check in dX)
- `unet::forward` (host path) is still NCHW and stays as the reference

Measured at 64ch 64x64 (bench, RTX 3050 Laptop): conv3x3 fwd 1.69 ms (was 2.97 fp32),
bwd 1.91 dX + 2.09 dW + 0.97 dB = 4.97 ms (was 8.93).

## Performance notes (applied)

- `[profile.release]`: opt-level 3, fat LTO, codegen-units 1 — build with `cargo test --release` / `cargo run --release`.
- No `cuCtxSynchronize` after each kernel launch: the default stream orders work, and the `cuMemcpyDtoH` in every `to_vec()` already waits for it.
- `.maxntid` on every kernel so ptxas can size registers to the block.
- Device-resident arena: the UNet forward keeps every activation as a `Buffer` (`ResCache`,
  `AttnCache`, `UnetCache`) and the backward walks those buffers; nothing round-trips per op.
- `WeightCache`: weights are uploaded once (plain and transposed) and addressed by device
  pointer.
- Fused GroupNorm+SiLU forward and backward (`gn_silu_*_raw`), with a `silu` flag so the
  attention norm reuses the same kernel with `silu=false`.
- Attention: one 128-thread block per query row (grid `bh * n`), shared-memory tree
  reductions for the softmax max/sum, probabilities kept in shared memory, backward with
  shared dS and atomics for dK/dV.
- Tensor-core (tf32) implicit-GEMM conv in NHWC (`--tc`): `conv3_nhwc_fwd_tc`,
  `conv3_nhwc_dx_tc`, `conv3_nhwc_dw_tc` use `mma.sync.m16n8k8`. The tile is 32 pixels
  flattened over (n, h, wd) x 32 cout (4 warps, each 16x16, 8 accumulators per thread) so
  no lane is wasted at 16x16 or 8x8, and the k-chunk is 32 cin with 4 mma steps per
  `bar.sync` (shared `sA[32][32]` / `sB[32][32]`). Parity-tested against the fp32 kernels
  (`conv_nhwc_tc_matches_fp32`, tolerance 2e-3). dX reads the weight in the (9, cout, cin)
  layout (`WeightCache::wt_dx`). The 1x1 convs (attention qkv/proj and the skip convs)
  also run on tensor cores — a 1x1 conv in NHWC is a plain GEMM over the pixels, so they
  call the tested `gemm_tc` kernel (+ a transpose for dW), and the stride-2 downsample has
  its own tc kernels (`conv3x3_s2_nhwc_*_tc`, same tile with stride-2 tap offsets and a
  parity check in dX). Every conv is on tensor cores now; `--no-tc` drops back to the
  fp32 path (the parity oracle).
- f16 tensor-core convs (`mma.m16n8k16`, f32 accumulate) for the stride-1 3x3 convs are
  **opt-in**: `--f16` / `FFHQ_F16=1`. The shared tiles are f16 with stride 34 halves, the
  tile that was [k][x] is stored transposed so the two k values of a fragment are one
  aligned 32-bit shared word; activations stay f32 in memory.
- Winograd F(2x2, 3x3) forward for the stride-1 3x3 convs is **opt-in**: `FFHQ_WINO=1`
  (weight transform `G g G^T` cached in `WeightCache`, the input transform `B^T d B`
  fused into the GEMM's A-tile load so V is never written, one `wino_gemm_fused` launch
  for the 16 point-wise products, output transform `A^T M A`). The backward is
  still the direct tc conv, and the numerics differ slightly (tf32 inside a Winograd
  transform), so the default path is unchanged.

Not yet applied (the big ones): Winograd backward, fp16 storage with
fp32 accumulate, per-sample timesteps in the trainer.

## Notes

- PTX targets `sm_86` (the RTX 3050). CUDA 13 dropped offline compilation for sm_70/sm_72
  (Volta), so the driver's JIT rejects a sm_70 module with CUDA_ERROR_INVALID_PTX (code 218).
  Keep the `.target` at sm_75 or newer.
- Module loading goes through `cuModuleLoadDataEx` with a JIT error-log buffer, so a bad
  kernel prints the ptxas message instead of only an error code.
- Every test run prints the build line first: `ffhq-diffusion-rs 0.1.0 (built ...)`.
  The stamp comes from `build.rs` (std only) and changes on every rebuild.
- PTX gotchas learned here: `%tid.x` cannot be an operand of `mad.lo` (copy it to a normal
  register first); a `.reg` declaration must cover the highest index used (ptxas reports
  `Unknown symbol %rdN`); after a block reduction broadcasts its result through shared
  memory, put a `bar.sync 0` before the next phase reuses that shared array.
- `tests/data/unet_parity.bin` (197 KB): a tiny PyTorch UNet (image 8, base 8, mults 1,2,
  res blocks 1, attention at 4, time_dim 32, heads 2, 48,851 params) dumped as
  config ints + tensors + input + t + expected output. `tests/milestones.rs` loads it with
  `include_bytes!` and compares the Rust forward against the torch output (m9).
- `tests/data/train_step.bin`: one torch training step on the same tiny UNet — x, noise, t, loss, all 128 gradients and the weights after one AdamW step (lr 1e-3, wd 0.01). Used by m12.
- `FFHQ_DEBUG=1` makes the forward print the first stage whose tensor goes non-finite.

## Training (the `train` binary)

The Rust trainer reads a flat binary of 64x64 RGB images (no image codec needed on the
Rust side). Pack your image folder once with the Python script:

    python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin

then train (batch 8, AdamW + EMA):

    cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 2000

Options: `--batch N`, `--lr F`, `--wd F`, `--ema F`, `--warmup N`, `--no-tc`, `--log-every N`,
`--save-every N`, `--sample-every N`, `--sample-steps N`, `--sample-count N`, `--seed N`,
`--resume`.

`<out>/last.bin` is a checkpoint (weights + AdamW moments + EMA shadow); `--resume` continues
from it. `--sample-every` writes a DDIM sample grid as a PPM (`sample_XXXXXX.ppm`, P6).
Timesteps are drawn per image; the log prints the batch's `t` range and the loss split into
low/mid/high noise levels.

## Sampling from a checkpoint (the `sample` binary)

    cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples

Loads the checkpoint, takes the EMA weights (the raw weights with `--weights raw`), runs DDIM
from pure noise and writes `sample_000.png` ... one PNG per image plus `grid.png`.
Options: `--count N` (default 16), `--steps N` (DDIM steps, default 50), `--seed N`,
`--weights ema|raw`, `--no-tc`, `--ppm` (P6 PPM instead of PNG).

The PNG encoder is built into the binary (stored deflate blocks + CRC-32/Adler-32, no
crate), so the output opens in any image viewer.
