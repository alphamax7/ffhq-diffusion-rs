# Repository audit (architecture + performance)

Scope: the whole crate. Facts marked *measured* come from the user's RTX 3050 A Laptop GPU
runs; everything else is inferred from the code and labelled.

## 1. Baseline

| part | size | role |
| --- | --- | --- |
| `src/kernels.rs` | 23,607 lines, 76 PTX consts, 137 fns | all GPU kernels + launchers |
| `src/unet.rs` | 2,607 lines, 83 fns | UNet fwd/bwd, WeightCache, 6 model traversals |
| `src/gpu.rs` | 553 lines | driver FFI, pool, module/function load |
| `src/llm.rs` / `llm_model.rs` | 1,445 / 718 | LLM kernels and model |
| `src/bin/*` | 4 binaries, 1,256 lines | train, sample, llmtrain, llmsample |
| `tests/` | 1,647 lines | milestones, bench, llm, llm_model |

Hot path: `train` step = forward_with_cache_ts -> backward_into -> adamw/ema per tensor.
*Measured*: 1476 ms/step at batch 8 (fwd ~500, bwd ~860, opt ~22); conv3x3 nhwc fwd TCraw
0.49 ms; TCdb 0.52; f16 0.46; gn_silu 1.68; attention 0.54/1.09; occupancy: conv fwd 96
regs -> 5 blocks/SM (41.7%), dw 48 regs -> 10 blocks (83.3%), gn_silu/attn 100%.

"Best" assumed = lowest step time at unchanged parity, zero dependencies, same architecture.

Status (2026-12-30): A1-A6, A8, B4, B6 done; A7 partial (bias gradient fused into the
split-K dW kernel; a true dX+dW kernel rejected, see the row); A9, B3, B5 open; B1/B2
partial. Added since the audit: split-K dW kernels, device time projection, `src/prof.rs`,
`tests/device_train.rs`, `tests/ptx_lint.rs`, the RNG / weight-init fixes (`FINDINGS.md` §5),
and the LLM speedup work (§6d-6e there): device-resident trainer state, batched passes,
`LLMCKPT3` checkpoints with moments + rng, the device time MLP, the BPE tokenizer
(`src/bpe.rs`, `bpetool`).

## 2. (A) Optimizations

| id | change | evidence | gain | cost/risk |
| --- | --- | --- | --- | --- |
| A1 | cache loaded modules/functions | 124 `gpu.module(PTX)` call sites, no cache: every launch calls `cuModuleLoadDataEx` | *inferred* tens of ms/step | low |
| A2 | cut conv regs 96 -> <=64 | diag_occupancy: 5 blocks/SM | 10-25% on convs | medium |
| A3 | fused AdamW+EMA over a packed buffer | 268 tensors x 2 launches per step | ~3-5 ms/step | low |
| A4 | pool index by size | `pool_take` linear scan | small | low |
| A5 | parallel block reduction (rmsnorm/softmax/CE) | thread 0 loops 256 entries | small | low |
| A6 | per-shape autotuner | sweep: tc 253-260 vs fp32 280-291 vs wino 284-298 ms | 1.02-1.05x | medium |
| A7 | multi-output backward conv (dX+dW) | **partial**: the bias gradient is fused into the split-K dW kernel (one launch and one pass over dy fewer per conv site); a true dX+dW kernel was rejected — the two have opposite loop orders (dX parallel over pixels, dW over weights), so fusing them needs ~37M atomics per call against 147k today | small | high |
| A8 | epilogue fusion (bias+residual) | add kernel ~0.2 ms/step | ~1% | medium |
| A9 | 16-byte vectorised loads / ldmatrix | scalar 4-byte loads everywhere | part of A2 | medium |

## 3. (B) Refactoring

| id | smell | target |
| --- | --- | --- |
| B1 | kernels.rs is 72% of the repo | split into `kernels/{conv,norm,attn,gemm,llm}.rs`, PTX in `ptx/*.ptx` via `include_str!`, generators in `tools/ptx/` |
| B2 | 6 parallel model traversals (`flatten_weights`, `weight_addrs`, `host_read_flags`, `refresh_host_tensors`, `grad_layout`, `UnetGrads::flatten`) | one `TensorTable` |
| B3 | global switches: 4 env vars + `AtomicU8` | `KernelPlan` value threaded through |
| B4 | 4 hand-rolled `parse_args` | one `cli` module |
| B5 | `Result<T, String>` everywhere | `enum GpuError` keeping the CUDA code |
| B6 | 868-line milestones.rs | tests per module, bench under `benches/` |

## 4. (C) Algorithm upgrades

- F(6x6,3x3) Winograd in fp16 (4x fewer multiplies than direct, 1.8x over F(2x2)) - only after
  fp16 accumulate; tf32 Winograd *measured* slower.
- Flash-style tiled attention for the LLM (T=128..256 today: small).
- BPE tokenizer for the LLM (byte-level vocab 256 wastes ~3x context).
- Split-K for the 3-channel init conv (tile is 32x32 over 3 channels).

## 5. (D) Missing CS techniques

- Memoization: module/function cache (A1).
- Type-level guarantees: newtype for device offsets (the qkv sub-slice bug).
- Static analysis: PTX lint test (labels, register bounds) - currently ad hoc.
- Property-based tests: random shapes for every kernel (ragged h/wd, cin not multiple of 32).
- Amortized arena: per-step bump allocator instead of the size-pool.
- Indexing: pool by size map.

## 6. Interactions / rejected

- TensorTable (B2) unlocks KernelPlan (B3), grad capture and checkpoints.
- Module cache (A1) makes the autotuner (A6) cheap enough to run at startup.
- Rejected: CUDA graphs (~2-3 ms of 1476), tf32 Winograd (measured slower), FP8 (14-bit
  accumulate, accuracy risk).

## 7. Roadmap

Do now: A1 module cache; A2 register cut; B2 TensorTable; PTX lint test; A3 fused AdamW.
Next: A6/B3 KernelPlan + autotuner; A5 parallel reductions; A7 multi-output backward.
Later: A8 epilogue; fp16 accumulate; F(6x6); flash attention; BPE.

Verify: `diag_occupancy` (regs, blocks/SM), `bench_ops` (TCraw ms), `bench_sweep` (UNet
fwd+bwd), trainer timing line (fwd/bwd/opt/sync).
