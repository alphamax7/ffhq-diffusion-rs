# FINDINGS — confirmed facts for ffhq-diffusion-rs

Everything in this file was measured or verified on the RTX 3050 Laptop GPU
(`NVIDIA GeForce RTX 3050 A Laptop GPU`, sm_86, 4 GB) with the code in this repo.
Dates are when the finding was established. Numbers are bench output unless marked
otherwise; the bench prints them with the exact labels quoted here.

## 1. Ground rules

- Zero crates. The only external interface is the driver library (`nvcuda.dll` /
  `libcuda.so.1`), loaded at runtime.
- PTX must target `sm_75` or newer. CUDA 13 dropped offline compilation for sm_70/sm_72,
  so a `sm_70` module is rejected by the driver's JIT with `CUDA_ERROR_INVALID_PTX` (218).
  We use `sm_86`.
- Model config (FFHQ-64): image 64, base 64, time_dim 256, heads 4, 2 res blocks per
  level, mults `[1, 2, 2, 4]`, attention at 16 and 8, in/out channels 3.
  14,148,547 parameters — matches torch (`bench unet 64x64 params 14148547 (torch: 14148547)`).
- Every test run prints the build line from `build.rs` (std only).

## 2. Parity anchors (must hold after any change)

From the 11-test suite (`cargo test --release -- --nocapture`):

| what | value |
| --- | --- |
| m3 cosine betas + alphas_cumprod | match PyTorch (beta[0] 4.128422482196914e-05, beta[500] 0.003155691441585007, beta[999] 0.999, sum 12.441496417056296, ab[500] 0.4922851724488026) |
| m4 q_sample(0.5, -1.0, ab500) | -0.3617259221709497 |
| m6 conv3x3 fwd | 5.96e-8 |
| m6 conv3x3 bwd | dX 1.12e-8, dW 6.71e-8, dB 0 |
| m7 groupnorm fwd | y 2.38e-7, mean 5.59e-9, rstd 2.38e-7 |
| m7 groupnorm bwd | dx 1.19e-7, dgamma 1.19e-7, dbeta 0 |
| m8 attention fwd (bh2 n8 d4) | 1.49e-8 |
| m8 attention bwd | dQ 3.73e-9, dK 7.45e-9, dV 2.24e-8 |
| m9 UNet forward vs PyTorch (192 values, t=500) | 1.31e-6 |
| m10 AdamW 3 steps | p 2.38e-7, m 7.45e-9, v 2.91e-11 |
| m10 EMA | 0 |
| m11 DDIM t=500→250 | 5.96e-8; 5-step loop 0 |
| m12 train-step loss | 1.099537 (torch 1.099536) |
| m12 grads | 2.38e-7 (tensor 102 of 128) |
| m12 AdamW step vs torch | 1.01e-7 (tensor 28), 3425 of 48851 near-zero-grad elements skipped |
| gemm tf32 vs fp32 | 8.49e-5 (64³), 1.05e-4 (33×45×17), 1.34e-4 (128×96×40) |
| UNet tc vs fp32 | fwd 1.01e-3, grads 3.98e-3 (tensor 15) |

Tolerances in the tests: 1e-5 for fp32 forward parity, 1e-4 for the fp32 conv test,
2e-3 relative for tf32 GEMM/conv, 1e-2 for tc gradients.

## 3. Layout and weight conventions

- Device activations are channels-last: `(n, h, wd, c)`; index
  `((b*h + y)*wd + x)*c + ch`. The public API stays NCHW: `forward_with_cache`
  converts the input on the host and converts the output back; `backward` does the
  same for `d_out`.
- Model weights are the PyTorch layout **`(cout, cin, 3, 3)`**:
  `w[(co*cin + ci)*9 + tap]`, `tap = ky*3 + kx`, `dy = tap/3 - 1`, `dx = tap%3 - 1`.
  Three derived layouts are cached in `WeightCache`:
  - `wt_conv` — `(9*cin, cout)` for the fp32 and tc forward kernels
  - `wt_1x1` — `(cin, cout)` for the 1×1 conv forward
  - `wt_dx` — `(9, cout, cin)` for the tc dX kernel
  Each has its own map (same slice → different content), all keyed by `(ptr, len)`.
- The groupnorm block order is **norm → affine → SiLU**: `v = nv*gamma + beta`,
  `y = silu(v)`. Not `gamma*silu(nv) + beta`. The `silu` flag on the NHWC groupnorm
  kernels turns the activation off for the attention norm.
- 1×1 conv is a plain GEMM over `P = n*h*wd` rows; stride-2 conv uses the same tile
  with `2*(x0+p)+dx` tap offsets and a parity check in dX.
- Attention works on `(n*heads, hw, d)` after `nhwc_to_bhnd`; one 128-thread block per
  query row, shared-memory tree reductions, probabilities in shared memory.
- `unet::forward` (host path) is still NCHW and stays as the reference implementation.

## 4. PTX / driver rules learned the hard way

1. `%tid.x` is a special register and cannot be an operand of `mad.lo` — copy it into a
   normal register first.
2. `.reg` declarations must cover the highest index used. `%rd<6>` with `%rd6` in the body
   fails module load with `Unknown symbol '%rd6'` (ptxas error, code 218).
3. After a block reduction broadcasts its result through shared memory, put a
   `bar.sync 0` **before the next phase reuses that shared array** — otherwise a thread
   still reading the broadcast sees the next phase's partial values. This was the NaN bug
   in attention (`sred[0]` read → next reduction writes `sred[tid]`).
4. Block size must not exceed the kernel's `.maxntid`: launching 256 threads into a
   `.maxntid 128` kernel returns `CUDA_ERROR_INVALID_VALUE` from `cuLaunchKernel`
   (code 1). Check every launcher against its kernel.
5. Shared-memory tiles read by mma fragments must be padded: a 32-float stride gives
   8-way bank conflicts on the A fragment loads (and 4-way on B). Stride 33 removed them
   and made the tc conv 2.5× faster at UNet level.
6. Any buffer written with `atom.global.add.f32` must start at zero. `gpu.alloc` returns
   recycled pool memory; use `Buffer::zeros`. (dgamma/dbeta in the NHWC groupnorm
   backward.)
7. Generate the PTX text carefully: unsubstituted template placeholders (`@I@`) are a
   ptxas syntax error, and a placeholder meant as an immediate (`4*i`) that lands as a
   register name (`%r4`) silently clobbers a parameter register.
8. No `cuCtxSynchronize` per launch — the default stream orders work and `to_vec()`'s
   `cuMemcpyDtoH` already waits.
9. Module loading goes through `cuModuleLoadDataEx` with a JIT error-log buffer so the
   ptxas message is printed instead of only an error code.

## 5. Bugs found (symptom → root cause → commit)

| symptom | root cause | commit |
| --- | --- | --- |
| loss NaN at step 0 (fp32, batch 8, 64×64) | attention: missing `bar.sync` after the reduction broadcast, `sred` reused by the next reduction | 3717647 |
| `nhwc conv fwd` max diff 0.78 | weight layout is `(cout, cin, 3, 3)`, not `(cout, 9, cin)` | a2a1e9c |
| `nhwc gn+silu fwd` y off by 0.245 (mean/rstd right) | affine was applied after SiLU | 9f35e3f |
| `cuModuleLoadDataEx failed (218) … Unknown symbol '%rd6'` | `.reg .b64 %rd<6>` but `%rd6` used (slice/upsample/permute, old concat `%r16`) | f1b54c4 |
| compile errors: `cannot find value n / hw / cb` | raw launcher grid used variables not in its signature | df76cb7 |
| `cuLaunchKernel failed: invalid argument (1)` in backward | `conv3_nhwc_db_raw` launched 256 threads into a `.maxntid 128` kernel | 8b8f738 |
| m12 grad diff 0.037; tc-vs-fp32 grads rel 68 | dgamma/dbeta buffers were `gpu.alloc` but the kernel accumulates with atomics | d077d1e |
| ptxas syntax error at `@` (line 188) | unsubstituted `@I@` labels + `%r{4i}` emitted a register instead of the immediate | 7cf9f08 |
| `illegal memory access (700)` in tc fwd | per-pixel rowbase was `b*h + y`, must be `(b*h + y)*wd` | af1bc64 |
| tc 2.5× slower than fp32 at UNet level | shared tiles 32 wide → 8-way bank conflicts on fragment loads | 827cad5 |
| `nhwc_ops` upsample bwd assertion (6.9 vs 0) | test expectation: each input pixel feeds 4 outputs, so bwd sums 4 copies (compare with `4*ux`) | — |

## 6. Performance (RTX 3050 Laptop, bench `--ignored --nocapture`)

Clock drift between runs is 30–50 %, so only ratios within one run are meaningful; the
bench takes the best of 3 rounds.

Latest (after the 33-column padding, commit 827cad5):

| 64ch 64×64 conv | fp32 NHWC | tf32 tc |
| --- | --- | --- |
| fwd | 1.82 ms | 1.83 ms |
| dX | 1.96 ms | 1.57 ms |
| dW | 1.66 ms | 1.44 ms |
| dB | 0.74 ms | — |

| other ops | time |
| --- | --- |
| conv3x3 NCHW fp32 fwd / bwd | 2.79 / 7.21 ms |
| conv3x3 NCHW tc fwd / bwd | 2.70 / 4.96 ms |
| gn+silu fwd / bwd 64ch 64×64 | 2.78 / 3.78 ms |
| attention fwd / bwd 256 tok d=32 | 1.53 / 1.83 ms |
| adamw_step_raw 7.0M params (device) | 2.63 ms (≈5.3 ms for 14.1M) |
| adamw_step host wrapper 14.1M | 109.33 ms — PCIe traffic, not the kernel |

| UNet n=1 64×64 | fp32 | tc |
| --- | --- | --- |
| fwd+cache (device path) | 71.66 ms | 66.60 ms |
| bwd (device path) | 199.80 ms | 187.23 ms |
| fwd (host NCHW path) | 187.74 ms | 158.34 ms |

History of the big steps:

- NHWC implicit-GEMM conv vs NCHW direct conv at 64ch 64×64: fwd 1.69 vs 2.97 ms,
  bwd 4.97 vs 8.93 ms (≈1.8×).
- Device-resident arena vs the host path: UNet fwd 71.7 vs 187.7 ms (≈2.6×).
- tc path before the padding fix: fwd+cache 183.16 vs 71.66 fp32, bwd 442.26 vs 199.80 —
  the bank conflicts cost ~2.5×.
- The old NCHW tc conv (im2col + gemm) round-tripped the 9.4 MB im2col matrix over PCIe
  per conv, which is why tc used to lose everywhere; the NHWC implicit GEMM never
  materialises it.
- Tensor cores are the trainer default (`--no-tc` opts out) and cover every conv:
  the stride-1 3×3 convs, the 1×1 convs (attention qkv/proj + skip, via `gemm_tc`) and
  the stride-2 downsample (`conv3x3_s2_nhwc_*_tc`). Only norms, activations, attention
  and AdamW are still fp32.
- The stride-2 tc kernels read dX with the half-resolution mapping: an input pixel (y, x)
  takes tap (dy, dx) only when (y−dy) and (x−dx) are both even, and reads dY at
  ((y−dy)/2, (x−dx)/2). dW accumulates over the output pixels (n·ho·wo).

## 7. Trainer and data facts

- `tools/export_bin.py` packs an image folder into the flat binary the trainer reads.
- `--warmup` (default 500) is linear LR warmup; tensor cores are on by default (`--no-tc`
  opts out).
- Timesteps are drawn **per image** (as the PyTorch reference does). `forward_with_cache_ts`
  takes one `t` per sample; the time projection then gives a per-sample bias
  (`bias_add_nhwc_ps`) and its gradient is a per-sample channel sum (`sum_ps_nhwc`).
  `forward_with_cache(t)` still exists and is the same code with `ts = [t; n]`, so the
  parity tests are unchanged.
- `<out>/last.bin` = weights + AdamW moments + EMA shadow; `--resume` continues from it.
- `--sample-every` writes a DDIM sample grid as a PPM (P6).
- `FFHQ_DEBUG=1` makes `forward_with_cache` print the first stage whose tensor goes
  non-finite (used to localise the NaN to the down attention block).

## 8. Test suite

Trimmed to 11 tests: `m0`, `m3`, `m6`, `m7`, `m8`, `m9`, `m10`, `m11`, `m12`,
`gemm_tf32_matches_fp32`, `unet_tc_matches_fp32`. The per-kernel NHWC-vs-NCHW and
tc-vs-fp32 parity tests were dropped once the layout settled; `tests/bench.rs`
(`--ignored`) keeps the op-level timing harness and `diag_shapes`.

## 9. Still open

- Winograd F(2×2, 3×3) backward (the forward is in, opt-in via `FFHQ_WINO=1`; the backward
  needs the adjoint input transform, whose overlapping tiles accumulate into dX).
- fp16 conv kernels are in (`--f16`): m16n8k16 on f16 shared tiles, f32 accumulate;
  activations still f32 in global memory (converted on load).
- CUDA graph capture: launch overhead is ~2-3 ms of a 1.9 s step (~0.2 %), not worth the
  driver plumbing.
- Occupancy at 16×16 / 8×8 in the n=1 bench (only 8 and 2 pixel-tiles per level; at
  batch 8 the pixel count is 8× larger and the level is fine).
- Fuse bias + residual into the conv epilogue — costed at ~0.2 ms of launch overhead, not
  worth the extra kernel parameters.
