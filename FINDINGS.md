# FINDINGS — confirmed facts for ffhq-diffusion-rs

Everything in this file was measured or verified on the RTX 3050 Laptop GPU
(`NVIDIA GeForce RTX 3050 A Laptop GPU`, 4 GB) with the code in this repo. The driver
reports 14 SMs, 1536 threads/SM, 65536 registers/SM and 102400 B shared/SM — the
compute-capability 8.9 (Ada) limits; the PTX still declares `.target sm_86` and the
driver JITs it for the real device.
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
| m8 attention bwd | dQ 3.73e-9, dK 7.45e-9, dV 2.79e-8 |
| m9 UNet forward vs PyTorch (192 values, t=500) | 1.31e-6 |
| m10 AdamW 3 steps | p 2.38e-7, m 7.45e-9, v 2.91e-11 |
| m10 EMA | 0 |
| m11 DDIM t=500→250 | 5.96e-8; 5-step loop 0 |
| m12 train-step loss | 1.099537 (torch 1.099536) |
| m12 grads | 2.39e-7 (tensor 102 of 128) |
| m12 AdamW step vs torch | 1.01e-7 (tensor 28), 3425 of 48851 near-zero-grad elements skipped |
| gemm tf32 vs fp32 | 8.49e-5 (64³), 1.05e-4 (33×45×17), 1.34e-4 (128×96×40) |
| UNet tc vs fp32 | fwd 1.01e-3, grads 4.81e-3 (tensor 21) |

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
   8-way bank conflicts on the A fragment loads (and 4-way on B). Stride 33 removed them;
   stride **36** is better still — for the 8 rows × 4 columns an mma fragment reads,
   `bank = (4·row + col) % 32` is conflict-free, and rows are 16-byte aligned.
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
10. **Load each module once.** `cuModuleLoadDataEx` costs ~0.36 ms; calling it per launch
    made the 0.12 ms conv look like 0.49 ms and hid the real kernel time. `Gpu` caches
    modules by (PTX address, length) and entry points by (module, name).
11. **A kernel launch is asynchronous.** Timing `launch()` alone measures the host call
    (~10 µs). The bench uses `bench_sync` (launch + `cuCtxSynchronize`) for kernel-only
    numbers.
12. **f16 needs PTX ISA 8.1** for `cvt.rn.satfinite.f16.f32` — a `.version 8.0` module is
    rejected with "Modifier '.satfinite' on 'cvt.f16.f32' requires PTX ISA .version 8.1".
13. **Every PTX module needs `.version` / `.target` / `.address_size`.** The 12 `llm.rs`
    kernels were missing them and failed with `CUDA_ERROR_INVALID_IMAGE` (200) "Can't load
    this binary kind" — `tests/ptx_lint.rs` now checks this for every file in `ptx/`.
14. **Register pressure sets occupancy.** `cuFuncGetAttribute(NUM_REGS)` +
    `cuOccupancyMaxActiveBlocksPerMultiprocessor` (`diag_occupancy`) give the real numbers;
    the conv forward went 96 regs → 5 blocks/SM (41.7 %) to 56 regs → 9 blocks (75 %)
    by packing the per-pixel coordinates (x0, y0 in one word, `base = rowbase + x0`) and
    loading the bias/output pointers in the epilogue.
15. **f16 saturates on this model.** Activations reach ~1e6, far past f16's 65504, so
    `cvt.satfinite` clamps and the loss goes from 55 to 111. The autotuner now rejects a
    variant whose output differs from fp32 by more than 2e-2 on data scaled to 4e5.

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
| `cuModuleLoadDataEx failed (200) Can't load this binary kind` (all 5 llm kernel tests) | the `llm.rs` PTX consts had no `.version` / `.target` / `.address_size` header | 82fea56 |
| `illegal memory access (700)` at step 0 of the trainer | the packed coordinate index added `(x0+dx)` on top of `base = rowbase + x0`, so `x0` was counted twice | f1457cd |
| `llm_model` overfit loss rose 3.49 → 3.77 | test bug: `forward`/`backward` used the initial weights, only the reported loss used the updated ones | 5b21cd7 |
| `bench_ops` raw lines read 0.01 ms after the module cache | a launch is async; timing it alone measures the host call (the old `cuModuleLoadDataEx` had been synchronising) | e578f37 |
| loss 111 instead of 55 after `--autotune` | the autotuner picked f16 for every shape; activations exceed the f16 range | 003f698 |
| loss stuck at 1.694–1.697, `corr ≈ 0`, `p_rms ≈ 0.04`, every initial weight ≤ 0 | `next_u32` returned `state >> 33` (31 bits), so `next_f32` (`>> 8` of that, /2²⁴) covered **[0, 0.5)**: the noise had variance 1 + ln 2 = 1.693 (so "predict nothing" scored 1.693) and `vec()` put every weight in [−bound, 0) | b2fa73a |
| llm: layer gradients wrong but the overfit loss still fell | two transposed `gemm_tc` operands in `backward` (lm head `d_hf` used `embed_t`, attention `dQ` used `kt`); the embedding path was correct, so the loss still went down | 79c6a5a |
| llm: device gradients differed from host by rel 9e-4, then 1e-9 after the fix | `rmsnorm_bwd_raw` accumulates `dw` with atomics, so `d_norm_f` / `d_mlp_norm` / `d_attn_norm` must start at zero; they were `gpu.alloc` (pooled, dirty). A fresh `cuMemAlloc` is zeroed, which hid it in the parity test | 1af90c2 |
| llm: device JEPA loss differed from host only by tf32 | fine — `jepa_device_matches_host`: loss 0.98734 vs 0.98732, dh rel 6.0e-4 | — |
| llm: final-norm gradient wrong | `backward` called `rmsnorm_bwd` with the post-norm `hf` instead of the pre-norm `x` (the kernel needs x) | — |
| llm trainer ~1 s/step | host-orchestrated path: ~330 ops per sequence, each uploading and downloading (one sync per op, ~2 600 per step at batch 8); fixed by the device-resident `forward_dev`/`backward_dev` + `LlmDev`/`LlmDevGrads` | — |
| initial loss 55 instead of ~2 (output RMS 7.4) | every weight was a fixed U(−0.05, 0.05) ignoring fan_in; PyTorch uses Kaiming U(−1/√fan_in) and zero-inits the attention `proj` | a008c7f |
| `error: copy_from: buffer holds 16384 floats, got 0` | after the tp grads became device-computed (sink, empty host vector) the trainer still uploaded `grads[i]` | d309748 |
| `device_train` showed diff 0 for the tp tensors | the test took an empty host grad as "diff 0"; it now reads the sink buffer | d309748 |
| `cannot find module or crate prof` (E0433) | `unet.rs` called `prof::timed` without `use crate::prof;` | 550c30f |

## 6. Performance (RTX 3050 Laptop, bench `--ignored --nocapture`)

Clock drift between runs is 30–50 %, so only ratios within one run are meaningful; the
bench takes the best of 3 rounds and synchronises (`bench_sync`) for kernel-only lines.

Trainer (batch 8, 64×64, tc): **311 ms/step**, down from 1476 ms. Breakdown printed on
every log line `[fwd bwd opt sync]`: fwd 62–72, bwd 200, opt 1.4, sync 9 (the 40
host-read tensors). Loss at step 50 is 54.87 against 55.45 before the optimisation work —
the same curve.

| 64ch 64×64 conv, kernel only | ms |
| --- | --- |
| nhwc fwd TCraw | 0.12 |
| nhwc fwd TCdb (double-buffered cp.async) | 0.12 |
| nhwc dX TCraw | 0.12 |
| WINO / WINO-F | 0.11 / 0.12 |
| F16raw | 0.11 |

| host-wrapper lines (upload + kernel + download) | ms |
| --- | --- |
| conv3x3 nhwc fwd TC | 0.87 |
| conv3x3 nhwc dX TC | 0.91 |
| conv3x3 nhwc dW TC | 0.79 |
| conv3x3 bwd TC | 2.46 |
| gn+silu fwd / bwd | 1.30 / 1.48 |
| attention fwd / bwd 256 tok d=32 | 0.24 / 0.72 |
| adamw raw 7.0M (device) | 1.76 |

Occupancy (`diag_occupancy`, driver-reported):

| kernel | regs | shared | blocks/SM | occupancy |
| --- | --- | --- | --- | --- |
| conv3_nhwc_fwd_tc | 56 | 9216 B | 9 | 75.0 % |
| conv3_nhwc_fwd_tc_db | 74 | 18432 B | 5 | 41.7 % |
| conv3_nhwc_dx_tc | 56 | 9216 B | 9 | 75.0 % |
| conv3_nhwc_dw_tc | 48 | 9216 B | 10 | 83.3 % |
| conv3_nhwc_fwd_f16 | 72 | 4352 B | 7 | 58.3 % |
| gn_silu_nhwc_fwd | 23 | 2048 B | 6 (block 256) | 100 % |
| attn_fwd | 26 | 1536 B | 12 | 100 % |

History of the big steps:

- NHWC implicit-GEMM conv vs NCHW direct conv at 64ch 64×64: fwd 1.69 vs 2.97 ms,
  bwd 4.97 vs 8.93 ms (≈1.8×).
- Device-resident arena vs the host path: UNet fwd 71.7 vs 187.7 ms (≈2.6×).
- tc path before the padding fix: fwd+cache 183.16 vs 71.66 fp32, bwd 442.26 vs 199.80 —
  the bank conflicts cost ~2.5×.
- Module cache: every kernel launch was paying ~0.36 ms of `cuModuleLoadDataEx`; the conv
  kernel itself is 0.12 ms. This, not the arithmetic, was the largest single win
  (1476 → ~450 ms/step together with the register cut).
- Register cut + stride 36: 96 → 56 regs, 41.7 % → 75 % occupancy.
- Fused AdamW + EMA (`adamw_ema_multi`, one launch for all 268 tensors, block i = tensor
  i reading five device pointers from descriptor arrays): opt 9.6 → 1.4 ms.
- Double-buffered `cp.async` conv (`--db`): no gain (0.12 vs 0.12) — the kernel was not
  load-latency bound; the autotuner still picks it for two shapes.
- Winograd F(2×2) tf32: 0.11–0.12 ms, at par with tc at kernel level now that the module
  load no longer dominates; kept opt-in (`--wino`).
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

### Profile-driven round (FFHQ_PROFILE=1, 20 steps, batch 8)

`src/prof.rs` times an op and synchronises after it, so the sum is real kernel time and
the **sync itself costs ~0.44 ms per op** (503 timed ops per step = ~220 ms of the
profiled step time). Read shares, not absolutes: the profiled total is 258 ms/step while
the unprofiled step is ~311 ms.

| op (share of 258 ms/step) | ms/step | per call |
| --- | --- | --- |
| conv3_bwd (dX + dW + fused dB) | 89.7 | 2.19 ms × 41 |
| attention_bwd | 25.4 | 5.09 ms × 5 |
| conv3_fwd (+ fused residual epilogue) | 34.2 | 0.65 / 0.59 ms |
| conv1x1_bwd / fwd | 15.4 / 4.5 | 0.59 / 0.17 ms |
| gn_silu bwd / fwd | 8.7 / 6.8 | 0.21 / 0.16 ms |
| ~~host_temb_bwd~~ (time MLP backward) — now on the device | 21.6 | 21.55 ms |
| **wt_transpose** (132 weight transposes) | 16.3 | 0.12 ms |
| ~~host_temb_fwd~~ — now on the device | 8.4 | 8.41 ms |
| **host_batch** (images + noise + x_t) | 6.6 | 6.57 ms |
| host_tp_dl (one download per backward) | 0.14 | — |

What each round changed:

- **Split-K dW** (`conv3_nhwc_dw_tc_split`, `gemm_tc_split`): the dW kernels loop over all
  pixels in one block, so their grids were 36 (3×3) and 4 (1×1) blocks on 14 SMs.
  A/B in one process (`bench_dw_split`): conv3 dW **1.53×**, conv1x1 dW **2.99×**,
  identical results (rel 5.6e-5). nsplit = ⌈128 / base_blocks⌉ clamped to [1, 16].
- **Bias gradient fused into the split dW kernel** (A7 partial): one launch and one pass
  over `dy` fewer per conv site (41 sites/step). A true dX+dW kernel was rejected: dX is
  parallel over pixels and dW over weights, so a fused block needs ~37 M atomics per call
  against 147 k today.
- **Time projection on device**: forward `tp = t_silu @ tp_wᵀ + tp_b` (gemm), backward
  `g_tpw = d_tpᵀ @ t_silu`, `g_tpb = colsum(d_tp)` (new `ptx/colsum_rows.ptx`),
  `d_silu_temb += d_tp @ tp_w` into a device accumulator. Replaced 18 host loops and
  18 `d_tp` downloads per backward with **one** download.

### Diffusion round: time path on the device

`time_mlp_fwd_dev` / `time_mlp_bwd_dev` in `src/unet.rs` move the last host-side hot
path (30 ms/step: `host_temb_fwd` 8.4 + `host_temb_bwd` 21.6) onto the GPU:

- `emb` (sin/cos, the only host part) -> `y1 = emb @ w1^T + b1` -> `silu` ->
  `temb = z1 @ w2^T + b2` -> `t_silu = silu(temb)`, all device buffers, kept in the cache
  as `TimeDev { emb, y1, z1, temb, t_silu }`
- backward: `d_temb = silu'(temb) d_silu`, `g_w2 = d_temb^T z1`, `g_b2 = colsum(d_temb)`,
  `dz1 = d_temb w2`, `dy1 = silu'(y1) dz1`, `g_w1 = dy1^T emb`, `g_b1 = colsum(dy1)`;
  with a GradSink the four grads go into slots 0..3 (no download at all)
- the resblocks now take the `t_silu` device pointer instead of a host slice: that removes
  36 uploads of `t_silu` per step (18 fwd + 18 bwd) and the per-resblock replicated bias
  copy (the time-projection bias add is a plain `bias_add_nhwc` now)
- the weight transposes (`wt_conv` / `wt_dx` / `wt_1x1`) no longer zero-fill their buffer
  (`gpu.alloc` instead of `Buffer::zeros`): the transpose kernel writes every element, and
  the zero-fill was a host vec + H2D copy per weight (132 per step)

## 6b. LLM sizes

| size | config | params | device memory | GFLOP/step (batch 8, seq 128) |
| --- | --- | --- | --- | --- |
| tiny | d 192, 4 L, 6 h, ff 512 | 1,820,352 | ~24 MB | 11 |
| small | d 256, 6 L, 8 h, ff 768 | 5,180,672 | ~61 MB | 32 |
| medium | d 384, 6 L, 6 h, ff 1536 | 14,259,072 | ~144 MB | 88 |
| large | d 512, 8 L, 8 h, ff 2048 | 33,694,208 | ~323 MB | 207 |
| xl | d 768, 12 L, 12 h, ff 3072 | 113,462,016 | ~1.0 GB | 697 |

Host RAM for flat + m + v + acc is 4 x params x 4 B: medium 228 MB, large 539 MB,
xl 1.8 GB. Measured: medium ~370 ms/step (device path), so ~240 GFLOP/s effective;
that puts large near 1.1 s/step and xl near 3.5 s/step.
Device memory = weights + gradient buffers + one sequence's activations (the device path
keeps all three on the GPU). At the UNet's measured ~200 GFLOP/s effective rate, tiny is
~55 ms/step and large ~1 s/step. All four fit the 4 GB card.

## 6c. JEPA side loss (experimental, `src/jepa/`)

`llmtrain` runs the term **on the device** behind `--jepa-lambda`: `jepa_term_dev` reads
`cache.hf` in place (target = pointer offset by `horizon * d`), forward = 2 `gemm_tc`
+ `bias_add_nhwc` + `silu_fwd`, loss/grad = the `cosine_rows` kernel (block per row,
one shared tree reduction for dot / |p|^2 / |t|^2), backward = transposes + gemms +
`silu_bwd` + `colsum_rows` for the biases. Per sequence one float (the loss) is
downloaded; the predictor grads (device buffers) come back once per step. The host
version (`jepa_term`) stays for the parity test `jepa_device_matches_host`.

- `jepa_term(predictor, h, rows, d, cfg)` -> `(loss, dh)`: mean over the first `rows -
  horizon` positions of `1 - cos(P(h_t), sg(h_{t+horizon}))`; `dh` is non-zero only on the
  `h_t` rows (the target is stop-grad). In `llm_model::backward` the hook is `d_hf` (the
  gradient of the post-final-RMSNorm hidden state).
- `JepaPredictor`: `silu(x @ w1 + b1) @ w2 + b2`, flat params in `w1, b1, w2, b2` order
  (so it can join the AdamW step and the checkpoint).
- Diagnostics to log before trusting the term: `baseline_cosine(h, rows, d, horizon)` (no
  predictor — if ~0.95 there is nothing to learn) and `collapse_stats(h, rows, d)`
  (per-dim std; falling to zero means the encoder collapsed).
- Three unit tests check the cosine gradient, the predictor backward and `jepa_term`
  against finite differences (CPU only, run with `cargo test --lib`).

## 6d. LLM trainer: device-resident state (speedup phase 1+2)

`llmtrain` now keeps weights (`LlmDev`), gradients and the AdamW moments (`m`, `v` as
`LlmDevGrads`) on the device for the whole run. Per step it no longer moves 405 MB over
PCIe (weights up, gradients zeroed from a host vector, gradients down), no longer runs the
33.7M-param AdamW on one CPU thread, and reads only two floats back: the global gradient
norm and the loss.

- `ptx/fill_f32.ptx` + `fill_f32_raw`: zero the gradient buffers on the device
- `ptx/sumsq_f32.ptx` + `sumsq_f32_raw`: `out[0] += sum x^2` (atomic add per block) for
  the global-norm clip; the scale by `1/batch` and `1/norm` folds into one
  `scale_f32_raw` pass
- `kernels::adamw_step_raw` per tensor (bias correction from `step + 1`), then
  `LlmDev::refresh_embed_t` (the lm head reads the embedding, so its transpose must follow
  the update)
- `forward_dev_acc` adds the per-sequence loss into a one-float device accumulator
  (`colsum_rows` + `add_f32`), so the batch loop has no device-to-host sync at all
- the host `flat` / `LlmWeights` are refreshed only when a checkpoint or a sample is
  written (`refresh_host`)

Measured (large, `--steps 100 --val-every 0 --jepa-lambda 0`):

| | before | after phase 1+2 |
| --- | --- | --- |
| batch 1 | 514 ms/step | **54.8** |
| batch 8 | 753 ms/step | **347.3** |
| fixed cost per step | ~480 ms | **13.0 ms** |
| per-sequence cost | — | 41.8 ms |
| effective rate | 275 GFLOP/s | **596 GFLOP/s** |
| tokens/s (batch 8) | 1 360 | **2 949** |

The fixed cost is the two float reads, the fill/sumsq/scale passes over 135 MB and the
~80 `adamw_step_raw` launches. Tests: `device_adamw_matches_host` (p 6.0e-8, m 1.5e-8,
v 5.8e-11), `fill_and_sumsq_kernels`.

## 6e. LLM trainer: batched sequences (speedup phase 3)

One pass over the whole batch (`batch * seq` rows) instead of one pass per sequence.

- row-wise ops (RMSNorm, linear layers, SwiGLU, RoPE, lm head, cross-entropy) see
  `rows = b * t`: for large at batch 8 that is 1024 rows instead of 128
- attention runs `b * h` blocks of `[t, t]`: `nhwc_to_bhnd` on the `[b*t, d]` buffer
  gives `[b*h, t, hd]`, one block index `blk = b*h + h`, the causal mask and the softmax
  stay per block, and `bhnd_to_nhwc` returns `[b*t, d]`
- RoPE positions restart at every sequence (the table is `rows * h` rows)
- cross-entropy divides by its row count, so the gradient is already a batch mean: the
  trainer no longer scales by 1/batch (the loss accumulator is the mean over all rows)
- JEPA stays per sequence (`jepa_term_dev_ptr` scores a `[t, d]` slice of the batched
  `hf`), because its target `t + horizon` must not cross a sequence boundary
- the pool cap went from 256 MB to 768 MB: a batched large step frees ~420 MB of
  activation buffers, which must be reused rather than `cuMemFree`d every step

Parity: `batched_forward_backward_matches_single_sequences` (b=4) — loss 3.48191 vs
3.48191, gradients worst rel 2.33e-7 against the mean of four single-sequence passes.
The speed measurement for this phase is still to be taken.

## 6f. Checkpoints and `--resume`

- `LLMCKPT3`: cfg (6 u32), step, steps, warmup, lr, rng (u64), n, then n weights, n `m`
  and n `v` (f32 LE). `LLMCKPT2` is still read (moments zero, rng 0). `LlmCkpt` carries
  the fields; `LlmCkpt::config_mismatch` compares all six shape fields.
- `FFHQCHK2`: same idea for the diffusion trainer (step, rng u64, tensor count, four
  tensor sets); `FFHQCHK1` is still read with rng 0.
- both saves write `<path>.tmp` then rename, so a killed process cannot leave a truncated
  `last.bin`; both `--resume` paths now error on a missing or mismatched checkpoint
  instead of silently training from scratch (the next save would overwrite the work).
- the LLM trainer restores `m`/`v` into the device buffers with
  `LlmDevGrads::from_flat` and the sampler RNG with `Rng(rng.0)`; the diffusion trainer
  restores its `Rng` the same way. `jepa.bin` is `JEPA2` with the predictor's moments.

## 6g. Byte-level BPE (`src/bpe.rs`, `src/bin/bpetool.rs`, `tools/bpe.py`)

`--vocab N` (N > 256) switches the LLM trainer to a u32 token corpus; the tokenizer learns
`N - 256` merges on a text sample and writes `vocab.bin` (`BPEV1`: n, then len + bytes per
id) and `merges.bin` (`BPEM1`: n, then (a, b) per merge; merge i makes id 256 + i). Ids
0..255 are the single bytes, so the same `LlmConfig` works for both modes.

- pre-tokenization is the GPT-2 pattern (`'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+|
  ?[^\sA-Za-z0-9]+|\s+`); the Rust implementation matched the Python regex on every test
  string and on 250 KB of text
- `train`: incremental pair counts (a merge only re-counts the words that contain the
  pair) + a lazy max-heap for the argmax. The heap is 1.6x on a corpus with a large pair
  space and neutral when the pair dict is tiny (132 pairs in the syllable test corpus)
- `encode`: word cache, 16 MB ranges split at newlines, `--jobs` threads (std, one cache
  per thread). Python: 8.1 s per 20 MB with 1M unique words; the Rust tool is the fast
  path and produces the same token ids for the same merges
- tie-breaking differs between the Python and Rust trainers (insertion order vs pair
  value), so a vocab trained by one and encoded by the other is still valid — the formats
  are shared, the merge list is not required to match

## 7. Trainer and data facts

- LLM validation uses 16 **fixed** windows spread over the held-out tail and averages
  their loss (`val: 16 fixed windows of 128 tokens` at startup). Before that the window
  moved with the step (`val_start + step*131 % span`), so consecutive val losses were
  not comparable (a medium run read 1.01 at step 1100 and 1.82 at step 1300).
- The LLM corpus `data/text.bin` is raw UTF-8 bytes (vocab 256). `tools/fetch_text.py`
  streams `TinyStories-train.txt` (1,924,281,556 bytes = 1835 MB) and resumes with a
  `Range` header, so `--mb 1800` appends to an existing 200 MB file. `llmtrain` reads
  windows by `seek` (`Corpus::window`), so the corpus is never held in RAM.
- `tools/export_bin.py` packs an image folder into the flat binary the trainer reads
  (thread pool, `--jobs`; byte-identical output to the single-threaded version).
- `--warmup` (default 500) is linear LR warmup; tensor cores are on by default (`--no-tc`
  opts out).
- Timesteps are drawn **per image** (as the PyTorch reference does). `forward_with_cache_ts`
  takes one `t` per sample; the time projection then gives a per-sample bias
  (`bias_add_nhwc_ps`) and its gradient is a per-sample channel sum (`sum_ps_nhwc`).
  `forward_with_cache(t)` still exists and is the same code with `ts = [t; n]`, so the
  parity tests are unchanged.
- `<out>/last.bin` = weights + AdamW moments + EMA shadow; `--resume` continues from it.
- `--sample-every` writes a DDIM sample grid as a PPM (P6).
- The `sample` binary runs the device NHWC path (`forward_with_cache_ts` + one shared
  `WeightCache`), not the host NCHW `forward`: 66.6 ms vs 158.3 ms per DDIM step at n=1.
- `FFHQ_DEBUG=1` makes `forward_with_cache` print the first stage whose tensor goes
  non-finite (used to localise the NaN to the down attention block).
- The log line prints, besides the loss: the per-image `t` range, the loss split into
  low/mid/high noise, `[fwd bwd opt sync]`, `corr` (correlation of the prediction with the
  noise) and `p_rms` (prediction RMS), then the gradient and weight RMS of four tensors
  (slots 6, 8, 20, 100). `corr ≈ 0` with `loss = 1 + p_rms²` is the signature of a
  constant-output collapse; a healthy run has corr rising toward ~0.9 and loss below 1.0.
- Weight init matches PyTorch: Kaiming uniform U(−1/√fan_in) per conv/linear, attention
  `proj` zero-initialised. Initial loss is then ~2 (output RMS ~1), not 55.
- `Rng` is a 64-bit LCG; `next_u32` returns the top 32 bits and `next_f32` 24 of those
  ([0, 1)), `normal()` is Box-Muller. Two unit tests pin the range and the unit variance.
- `--autotune` times the conv3 variants (fp32 / tc / f16 / tc-db) per (cin, cout) shape
  at startup and installs a `KernelPlan`; a variant is rejected when its output differs
  from fp32 by more than 2e-2 on data scaled to the activations' real magnitude (4e5).
  The plan is consulted before the global `--f16` / `--db` / `--wino` switches.
- The AdamW + EMA step is one kernel (`adamw_ema_multi`) over descriptor arrays built once
  at startup: five device pointers (as u64) and a length per tensor.
- Weights, AdamW moments, EMA shadow and gradient staging live on device across steps;
  only the 40 host-read tensors (time MLP + per-resblock time projection) are refreshed.
- `src/cli.rs` is the shared argument scanner for all four binaries; `--key value` and
  `--key=value` both work, and the no-value flags are listed at the call site.

## 8. Test suite

11 milestones, split per topic: `tests/milestones.rs` (`m0`, `m3`), `tests/conv.rs` (m6),
`tests/norm.rs` (m7), `tests/attn.rs` (m8), `tests/optim.rs` (m10), `tests/sampler.rs`
(m11), `tests/unet.rs` (m9, m12, `gemm_tf32_matches_fp32`, `unet_tc_matches_fp32`), with
`tests/common/mod.rs` holding `announce`, `gpu_or_skip`, `max_diff` and `BinReader`. `tests/bench.rs` (`--ignored`)
keeps the op-level timing harness, `bench_sweep`, `diag_shapes`, `diag_occupancy`
(regs / shared / blocks per SM from the driver) and `diag_f16`. `tests/llm.rs` (5 kernel
parity tests) and `tests/llm_model.rs` (overfit on one batch) cover the LLM stack.
`tests/ptx_lint.rs` checks every `.ptx` file without a GPU: header lines, entry name,
`.maxntid`, branch targets, register bounds (97 files, 101 entries). `tests/device_train.rs`
compares the trainer's own path (device-bound weights, GradSink, fused AdamW) with the host
reference; `bench_dw_split` A/Bs the split-K dW kernels in one process. `tests/bpe.rs` covers
the Rust BPE (pre-tokenization, train/encode/decode round-trip, save/load); `tests/llm_model.rs`
has 10 tests. The lib tests are 3 progress tests + 2 RNG tests (range and unit variance).

The PTX kernels themselves live in `ptx/*.ptx` and are pulled in with `include_str!`;
`src/kernels.rs` is 5.3 k lines of launchers, down from 23.6 k.

## 9. Still open

- One transpose launch per step instead of 132 (`wt_transpose` 16.3 ms/step): a kernel
  taking a descriptor list of (src, dst, cin, cout), like `adamw_ema_multi`.
- Attention backward rewrite (25.4 ms/step, 5.09 ms/call): the kernel accumulates dK/dV
  with `bh · n² · d` = 67 M atomics per call at 256 tokens; a two-pass version (store dS,
  then a dK/dV kernel parallel over j) should land near 3× faster.
- Remove the global `--f16` / `--db` / `--wino` switches now that `KernelPlan` exists
  (`bench_sweep` still drives them).
- A real error type instead of `Result<T, String>` (the CUDA code is lost at the call site).
- Winograd backward (the forward is in, opt-in via `--wino`).
- CUDA graph capture: launch overhead is ~2-3 ms of a 311 ms step, not worth it yet.
- fp16: the kernels are correct at kernel level but saturate on this model's activations
  (see rule 15); per-tensor scaling would be needed to use them.
- Multi-output dX+dW conv: analysed and rejected with the current tiling (see §6); the
  bias gradient is already fused into the dW kernel.
- LLM trainer, phase 4 of the speedup plan: 16-byte `cp.async` and 64x64 tiles in
  `gemm_tc` (97 % of the LLM FLOPs are linear-layer gemms; the effective rate is 596
  GFLOP/s today). Measure the batched step first (phase 3).
