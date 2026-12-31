# FRAMEWORK_AUDIT — F00 repository audit

Task: `F00_REPOSITORY_AUDIT.md` (MicroMind framework refactor programme).
Repository audited: `alphamax7/ffhq-diffusion-rs`, branch `main`.
This document is analysis only. No Rust source, test, Cargo, PTX or research artifact was
modified by this task.

## 0. Method, labels and limits

Labels used throughout:

- **[V]** verified source fact — read directly in the tree at the commit named in §1.
- **[H]** historical documentation — stated in `README.md`, `FINDINGS.md`, `AUDIT.md`,
  `k2/*.md` or `USAGE.md`; not re-measured by this task.
- **[I]** inference — a conclusion drawn from [V] facts, not itself a measurement.
- **[X]** not run — could not be executed in this environment.

Environment of this audit: Linux x86_64 sandbox, git 2.39.5. **No Rust toolchain is
installed and `static.rust-lang.org` is not reachable from the sandbox**
(`verify_requirements(["binary:cargo","binary:rustc","network:host:static.rust-lang.org"])`
returned `available:false` for all three). Therefore the test suite was **not executed**
here [X]; all test-status statements below are read from the source and from the
repository's own records and are labelled accordingly. F00 is audit-only and does not
require a build or a test run.

Two stale-document facts found while reading (corrected only here, the documents were not
edited, per the task): `AUDIT.md` §1 still reports `src/kernels.rs` as 23,607 lines and
`src/unet.rs` as 2,607 lines; the tree at this commit has 5,667 and 2,909 lines
respectively [V]. `FINDINGS.md` §8 already states the 5.3 k figure, so `AUDIT.md` is the
stale copy [V].

## 1. Repository HEAD and working-tree state

| item | value | label |
| --- | --- | --- |
| default branch | `main` | [V] |
| HEAD before this task | `cfd3c5d` (research mirror commit) | [V] |
| audit commit | see §12 / the commit that adds this file | [V] |
| working tree | clean before this task (`git status --porcelain` empty) | [V] |
| crate | `ffhq-diffusion-rs` 0.2.0, edition 2021, `[dependencies]` empty | [V] `Cargo.toml` |
| build script | `build.rs` sets `BUILD_STAMP` (std only) | [V] |

Tracked top-level files: `Cargo.toml`, `build.rs`, `README.md`, `USAGE.md`, `FINDINGS.md`,
`AUDIT.md`, `LOOP.md`, `src/`, `tests/`, `ptx/` (97 files), `tools/` (Python helpers),
`k2/` (frozen experiment docs and manifests), `research/` (mirrored instruction repo).

One hygiene fact [V]: `tools/__pycache__/bpe.cpython-312.pyc` is tracked in git and is not
covered by `.gitignore` (`.gitignore` lists `/target /runs /data *.ppm Cargo.lock`).

## 2. File / line / function inventory by subsystem

All counts are `wc -l` and `grep` counts on the tree at this commit [V].

| subsystem | files | lines | public fns / notes |
| --- | --- | --- | --- |
| driver layer | `src/gpu.rs` | 635 | `Cuda` (driver table), `Gpu`, `Buffer`, `Module`, `Function`; 53 `unsafe` occurrences; the only `unsafe` in the crate |
| kernels | `src/kernels.rs` + `ptx/*.ptx` | 5,667 + 21,793 | 149 `pub fn`, 85 `include_str!` PTX consts; 97 PTX files, 101 `.entry` points; raw (`*_raw`, device pointers) and host-wrapper (`&[f32]` in/out) variants of most ops |
| UNet | `src/unet.rs` | 2,909 | 27 `pub fn`; `Unet`, `UnetConfig`, `ResBlockW`, `AttnW`, `Block`, caches, grads, `WeightCache`, `KernelPlan`, 2 unit tests |
| LLM ops | `src/llm.rs` | 795 | 26 `pub fn`; 12 PTX consts; RMSNorm, RoPE, SwiGLU, softmax, cross-entropy, causal mask, embed gather/scatter |
| LLM model | `src/llm_model.rs` | 1,549 | 13 `pub fn`; `LlmConfig`/`LlmWeights`/`LlmDev`/`LlmDevGrads`/`LlmCkpt`; host and device forward/backward |
| JEPA | `src/jepa/{mod,loss,predictor,device}.rs` | 776 | host predictor MLP + cosine loss + device term; 7 unit tests |
| k2 (MicroMind) | `src/k2/{graph,data,model,cost,audit,manifest,json,sha256,mod}.rs` | 6,046 | generator + BFS oracle, encoding, 3 host models (CLN-0, looped, deep), cost accounting, audit, manifest, JSON, SHA-256; pure host, no `Gpu` import |
| BPE | `src/bpe.rs` | 372 | `Bpe`, pre-tokenizer, train/encode/decode, `BPEV1`/`BPEM1` files |
| checkpoints | `src/ckpt.rs` | 131 | `FFHQCHK1`/`FFHQCHK2` save/load |
| data | `src/data.rs` | 74 | `Dataset`, `FFHQ64B\0` flat binary |
| schedule | `src/diffusion.rs` | 38 | `cosine_betas`, `alphas_cumprod`, `q_sample` (pure f64) |
| CLI/prof/progress | `src/cli.rs`, `src/prof.rs`, `src/progress.rs` | 56 / 67 / 272 | arg scanner, `FFHQ_PROFILE` timing, progress bar (3 unit tests) |
| binaries | `src/bin/{train,sample,llmtrain,llmsample,bpetool,k2}.rs` | 613 / 312 / 715 / 110 / 242 / 1301 = 3,293 | training loops, samplers, BPE tool, k2 CLI |
| tests | `tests/*.rs`, `tests/common/mod.rs` | 4,746 | 19 integration files, 8 `#[ignore]` benches; see §9 |
| data fixtures | `tests/data/{unet_parity,train_step}.bin` | 588 KB | PyTorch-dumped parity anchors |
| tools | `tools/*.py` | — | `export_bin.py`, `bpe.py`, `fetch_text.py`, `k2_stats.py` |

Crate root: `src/lib.rs` re-exports `bpe, cli, ckpt, data, diffusion, gpu, jepa, k2,
kernels, llm, llm_model, prof, progress, unet` [V].

## 3. Tensor representation

- **Host tensors are bare `Vec<f32>`** everywhere: `Unet` weight fields, `LlmWeights`,
  `LlmConfig`-sized buffers, k2 model parameters, JEPA predictor, `ckpt::load` results [V].
  There is no shape, stride, dtype or device tag on a host tensor; shape is passed as
  separate `usize` arguments (e.g. `conv3_nhwc_fwd_raw(gpu, x, wt, b, y, n, h, wd, cin,
  cout)` in `src/kernels.rs:2834`) [V].
- **Device tensor is `Buffer`** (`src/gpu.rs:366`): `{ cuda: Rc<Cuda>, ptr: CUdeviceptr,
  len: usize }`. `len` is a flat float count, no shape [V]. Copies: `from_slice`,
  `zeros`, `copy_from` (H→D), `to_vec` (D→H), `copy_to` (D→D), `copy_slice_to` (D→D with
  offsets) [V].
- **dtype is always f32** for activations/weights; PTX has f16 conv variants
  (`ptx/conv3_nhwc_*_f16.ptx`) that still consume f32 buffers and accumulate f32 [V, from
  the kernel names and `Conv3Variant::F16` in `src/unet.rs:893`]. No dtype abstraction
  exists [V].
- **Layouts**: device activations are channels-last `(n, h, wd, c)`; the public UNet API is
  NCHW and `forward_with_cache` converts on the host (`src/unet.rs:1526`, README "Data
  layout") [V]/[H]. Weights are stored in PyTorch layout `(cout, cin, 3, 3)` and
  transposed lazily by `WeightCache::wt_conv / wt_dx / wt_1x1 / wt_wino`
  (`src/unet.rs:2714-2871`) [V]. LLM rows are `[T, d]` row-major [V].
- **Ownership/copies**: `Buffer` is owned by value and returns its pointer to the driver
  pool on drop (`impl Drop for Buffer`, `src/gpu.rs:463`). Host→device→host round trips
  are per call in every host wrapper (`kernels::gemm`, `kernels::conv2d_fwd`, all of
  `llm.rs`) [V]. The device paths (`unet::forward_with_cache*`,
  `llm_model::forward_dev_batch`) keep activations on device and pass `CUdeviceptr`
  through the `*_raw` launchers [V].
- **`Buffer` outliving `Gpu`** is possible: `Buffer` holds `Rc<Cuda>`, not a `Gpu`
  reference, and `Gpu::drop` destroys the context (`src/gpu.rs:356`) while a surviving
  `Buffer::drop` calls `pool_give` on a pointer from a destroyed context [V] — a lifetime
  hazard, see §10.

## 4. GPU lifecycle, context, allocation pool, caches, synchronization, errors

- **Driver loading**: `gpu.rs` `loader` module uses `LoadLibraryA`/`GetProcAddress` on
  Windows and `dlopen`/`dlsym` on Unix; `load_fn!` resolves `cu*` symbols with `_v2`
  fallbacks [V]. The `Cuda` table stores 20 function pointers plus the pool [V].
- **Context**: `Gpu::new()` calls `cuInit(0)`, `cuDeviceGetCount`, picks **device 0
  only**, `cuDeviceGetName`, `cuCtxCreate` (`src/gpu.rs:264`) [V]. One `Gpu` per process
  is the assumption (`Cuda` doc comment `src/gpu.rs:138`); `Gpu` holds `Rc`, so it is not
  `Send`/`Sync` [V]. `Gpu::drop` clears module/function caches and calls `cuCtxDestroy`
  [V].
- **Allocation pool**: `Cuda::pool_take` / `pool_give` (`src/gpu.rs:171-187`), a
  `RefCell<HashMap<usize, Vec<CUdeviceptr>>>` indexed by float length, capped at
  192 M floats (~768 MB) [V]. Freed blocks are recycled, never trimmed during a run [V].
- **Module cache**: `Gpu::module(&str)` keyed by `(ptr, len)` of the PTX string, so each
  `&'static str` PTX constant is loaded once per process; a JIT error log buffer is passed
  to `cuModuleLoadDataEx` (`src/gpu.rs:311`) [V]. **Function cache**: keyed by
  `(CUmodule, name)` in `Module::function` (`src/gpu.rs:494`) [V].
- **Synchronization**: explicit `Gpu::synchronize()` / `Function::synchronize()` (both
  `cuCtxSynchronize`), plus implicit synchronisation at every `Buffer::to_vec` download
  [V]. `prof::timed` syncs per timed op (`src/prof.rs:29`) [V].
- **Error handling**: every fallible call returns `Result<T, String>`; CUDA errors are
  formatted with `cuGetErrorString` and the numeric code in `Cuda::check`
  (`src/gpu.rs:224`) [V]. No typed error enum exists; the code is only inside the string
  [V]. Panics remain at some boundaries (§10).

## 5. Autograd / backprop: where gradients are computed, cached, accumulated, stored

There is **no autograd engine**. Every backward pass is hand-written per model [V]:

| model | forward cache | backward | accumulation | optimizer state |
| --- | --- | --- | --- | --- |
| UNet | `UnetCache` + `BlockCache` (`src/unet.rs:512-553`), built by `forward_with_cache` / `forward_with_cache_ts` (1526/1541) | `backward_impl` (2055), `backward` (2301), `backward_into` (2316); per-block `resblock_backward` (1827), `attn_backward` (1958), `time_mlp_bwd_dev` (750) | host `add`/`add_into` and device `kernels::add_f32_raw`; gradient capture into device slots via `GradSink::put` (1704) following `grad_layout` (1734) | AdamW m/v + EMA shadow kept as host `Vec<Vec<f32>>` in `src/bin/train.rs`; fused device step via `adamw_ema_multi_raw` (`src/kernels.rs:5486`) |
| LLM (host path) | `Cache` / `LayerCache` (`src/llm_model.rs:287-323`) | `backward` (432), downloads each op's output | `add_into` / `add_into_mut` host helpers (255-264) | `adamw_step` host function (`src/llm_model.rs:560`) |
| LLM (device path) | `DevCache` / `DevLayerCache` (1081-1118) | `backward_dev_batch_with` (1361), `backward_dev` (1528), `backward_dev_with` (1539) | kernels accumulate into `LlmDevGrads` buffers (device); some norm grads use atomics and must be zeroed first (FINDINGS §5 row "rmsnorm_bwd_raw accumulates dw with atomics") [H] | same `adamw_step` on host flat vectors, or device AdamW kernels |
| JEPA predictor | `forward_cached` (`src/jepa/predictor.rs:91`) | `backward_cached` (121); device `jepa_term_dev` (`src/jepa/device.rs:90`) | host `axpy` or device buffers | shares the LLM AdamW step |
| k2 CLN-0 / looped / deep | `Cln0Cache`, `LoopedCache`, `DeepCache` (`src/k2/model.rs:611,1105,1476`) | `Cln0::backward` (871), `Looped::backward` (1276), `Deep::backward` (1675) | host `Vec<f32>` accumulation in `src/bin/k2.rs` training loops | host `llm_model::adamw_step` reused on flat parameters (`src/bin/k2.rs:535`, also 662, 789) [V] |

Gradient checking is test-based, not engine-based: finite-difference tests exist for conv,
groupnorm, attention, LLM layer gradients, CLN-0/looped/deep (`tests/k2_model.rs`
`cln0_gradients_match_finite_differences`, `looped_...`, `deep_...`; `tests/llm_model.rs`
`layer_gradients_match_finite_difference`) [V].

## 6. Parameter/state traversal duplication and checkpoint formats

**UNet traversal** is centralised through `walk_tensors` (`src/unet.rs:2331`) and its
visitors `walk_res`/`walk_attn`, but **several independent order-sensitive consumers**
still exist: `flatten_weights` (2406), `weight_addrs` (2414), `host_read_flags` (2422),
`refresh_host_tensors` (2429), `grad_layout` (1734), `UnetGrads::flatten` (633), plus
`WeightCache::bind_dev/bind_addr/ptr/wt_*` (2726-2871) and `set_weights`/`put_weight`
(2620-2638) [V]. `grad_layout` and `UnetGrads::flatten` encode the same slot order as
`walk_tensors` by hand (e.g. `GradLayout` adds 12 for Res and 6 for Attn blocks, 1734) [V];
this is the duplication `AUDIT.md` B2 flagged [H].

**LLM traversal**: `LlmWeights::to_flat` / `from_flat` (171/189), `LlmDev::each` /
`download` / `refresh_embed_t` (951-978), `LlmDevGrads::zeros` / `each` / `download` /
`from_flat` (1003-1056) — four parallel orders over the same parameter list [V].

**k2 traversal**: each model has `to_flat` / `from_flat` (`Cln0` 496/531, `Looped`,
`Deep`, plus `*Grads::to_flat`) [V].

**Checkpoint / data formats** (all hand-rolled, no shared serialization layer) [V]:

| format | magic | writer / reader | contents |
| --- | --- | --- | --- |
| diffusion checkpoint | `FFHQCHK1` (read only), `FFHQCHK2` | `ckpt::save` (43) / `ckpt::load` (72) | step, rng u64 (v2), 4 tensor sets (weights, m, v, ema), atomic `.tmp` rename |
| LLM checkpoint | `LLMCKPT3` | `llm_model::save_ckpt` (628) / `load_ckpt` (668) | config, step/steps/warmup, lr, rng, flat weights + m + v |
| k2 model checkpoint | `K2W1` | `src/bin/k2.rs` (570, 697, 824) + `eval_cmd` reader (1081) | 7 u32 config fields + flat weights; family and hop count recovered from header/param count |
| k2 dataset | `K2D1` | `k2::data::save` (136) / `load` (161) | count, 32 slots, per-sample n/src/dst/label/dist/adj[32] |
| image dataset | `FFHQ64B\0` | `data::Dataset` (19) / `tools/export_bin.py` | header + raw uint8 HWC |
| BPE | `BPEV1`, `BPEM1` | `bpe::Bpe::save` (142) / `load` (93), `tools/bpe.py` | vocab, merges |

`k2/EXPERIMENT_MANIFEST.json`, `k2/CYCLE010_MANIFEST.json` and `.sha256` are frozen
artifacts produced by `k2::manifest` and hashed by `k2::sha256` [V]; they must not be
touched by framework work [V, `research/framework/README.md`].

## 7. Repeated abstractions and coupling

- **Per-call host wrappers repeat the same pattern** (allocate 2-3 buffers, upload, look
  up module+function, pack params, launch, download) in `src/kernels.rs` (58 of its 149
  `pub fn` take host slices; 91 are `*_raw`) and `src/llm.rs` (14 host, 12 `*_raw`) [V];
  the `*_raw` variants are the same pattern minus the copies [V].
- **Gemms**: `kernels::gemm` (fp32), `gemm_tc`, `gemm_tc_split`, `gemm_tc_raw`,
  `gemm_fp32_raw` and `colsum_rows` are selected by `tc: bool` flags threaded through
  `unet` dispatch functions (`conv3_fwd_dispatch`, etc., 1058-1367) and by the LLM path
  (`llm_model::lin_fwd`, 234) [V].
- **Three dispatch mechanisms coexist for the same conv**: global `AtomicU8` switches
  `DB_MODE`/`F16_MODE`/`WINO_MODE` (`src/unet.rs:812,833,852`, env `FFHQ_DB`/`FFHQ_F16`/
  `FFHQ_WINO`), the `KernelPlan` in a `OnceLock<RwLock<Option<KernelPlan>>>` (921-944), and
  the `tc` bool parameter [V]. `FINDINGS.md` §9 lists removing the global switches as
  open work [H].
- **Coupling**: `k2` depends on `unet::Rng` (`src/k2/model.rs:22`, `src/k2/graph.rs:7`) and
  on `llm_model::adamw_step` from `src/bin/k2.rs` [V]; `llm_model` depends on `llm::*` and
  `kernels::gemm_tc` [V]; `jepa` is consumed only by `src/bin/llmtrain.rs` and
  `src/bin/llmsample.rs` [V]; `unet` depends on `kernels`, `gpu`, `prof` [V].
  `src/k2/` has **no** GPU dependency: all three k2 models are host `Vec<f32>` maths [V].
- **RNG duplicated**: `unet::Rng` (2469, LCG + Box-Muller) is used by unet, k2 graph and
  k2 CLI; `llm_model` has its own `struct Rng(u64)` (130) [V].
- **JSON is k2-only**: `src/k2/json.rs` implements a small JSON writer/parser; the
  manifests and audit reports use it [V].

## 8. Public APIs and binary-only logic

Public library surface (all `pub` items in `src/lib.rs` modules) [V]:

- `gpu::{Gpu, Buffer, Module, Function, Cuda}` — low-level device API.
- `kernels::*` — ~149 public launcher functions; the `*_raw` family takes `CUdeviceptr`.
- `unet::{UnetConfig, Unet, forward, forward_with_cache, forward_with_cache_ts, backward,
  backward_into, grad_layout, GradSink, WeightCache, KernelPlan, autotune_conv3,
  flatten_weights, weight_addrs, host_read_flags, refresh_host_tensors, set_weights,
  random_unet, ffhq64_config, set_db_mode/set_f16_mode/set_wino_mode, set_kernel_plan,
  clear_kernel_plan, ...}`.
- `llm::*` (host wrappers + raw), `llm_model::{LlmConfig, LlmWeights, forward, backward,
  adamw_step, LlmDev, LlmDevGrads, forward_dev*, backward_dev*, save_ckpt, load_ckpt,
  generate, generate_with, LlmCkpt}`.
- `jepa::*`, `bpe::Bpe`, `ckpt::{save, load}`, `data::Dataset`, `diffusion::*`,
  `cli::Scanner`, `progress::Progress`, `prof::{enabled, timed, report}`, `k2::*`.

**Logic that lives only in binaries** (not reusable from the library) [V]:

- the UNet training loop, AdamW/EMA state, warmup schedule, checkpoint cadence, sampling
  grid writer, PNG encoder — all in `src/bin/train.rs` (613) and `src/bin/sample.rs`
  (312);
- the LLM training loop (window sampling, schedule, JEPA wiring, validation) — in
  `src/bin/llmtrain.rs` (715); generation CLI — `src/bin/llmsample.rs` (110);
- the k2 training loops for all three models, checkpoint selection by val accuracy, the
  `K2W1` writer, the `eval` scorer — `src/bin/k2.rs` (466-1301);
- argument parsing is duplicated per binary (each has its own `parse_args`/`Args`),
  although `cli::Scanner` exists (`src/bin/train.rs:69`, `src/bin/llmtrain.rs`,
  `src/bin/sample.rs`, `src/bin/llmsample.rs`) [V]. `AUDIT.md` B4 records this [H].
- BPE trainer CLI — `src/bin/bpetool.rs` (242), with a `--jobs` thread pool
  (`AtomicUsize` work index, 179) [V].

## 9. Test coverage, GPU-dependent skips, parity / finite-difference / property tests, known failures

Test counts at this commit (grep `#[test]`) [V]: `tests/attn.rs` 1, `bench.rs` 8 (all
`#[ignore]`), `bpe.rs` 2, `conv.rs` 1, `device_train.rs` 1, `k2.rs` 11, `k2_audit.rs` 13,
`k2_cost.rs` 12, `k2_final.rs` 12, `k2_manifest.rs` 10, `k2_model.rs` 12, `llm.rs` 5,
`llm_model.rs` 10, `milestones.rs` 2, `norm.rs` 1, `optim.rs` 1, `ptx_lint.rs` 1,
`sampler.rs` 1, `unet.rs` 4; lib unit tests: `progress.rs` 3, `unet.rs` 2 (RNG),
`jepa/loss.rs` 3, `jepa/mod.rs` 2, `jepa/predictor.rs` 2 [V].

Categories [V unless noted]:

- **Parity vs PyTorch** (GPU): m3 cosine schedule (CPU only, no GPU), m9 UNet forward,
  m10 AdamW/EMA, m11 DDIM, m12 training step, `gemm_tf32_matches_fp32`,
  `unet_tc_matches_fp32` (`tests/unet.rs`), LLM kernel parity (`tests/llm.rs`), device vs
  host paths (`tests/device_train.rs`, `tests/llm_model.rs`). Anchor values in
  `FINDINGS.md` §2 [H].
- **Finite-difference gradient checks**: conv, norm, attention, LLM layer grads, k2
  CLN-0/looped/deep [V].
- **CPU-only / no-GPU tests**: `milestones.rs` m0 (zero dependencies) and m3,
  `ptx_lint.rs` (static lint of all 97 PTX files: header, entry, `.maxntid`, labels,
  register bounds), all `k2*` tests, `bpe.rs`, lib unit tests, `jepa` unit tests [V].
- **GPU-dependent tests skip cleanly**: `tests/common/mod.rs:16 gpu_or_skip` prints
  `SKIP <what>: no CUDA driver here (...)` and returns `None`; the test then returns early
  and passes [V]. This is the mechanism the suite uses on a machine without a driver [V];
  README states the same [H].
- **Property/permutation tests**: `tests/k2_model.rs` has slot-permutation invariance
  (`deep_is_invariant_to_slot_permutation`) and permutation round-trip
  (`tests/k2.rs::encoding_permutation_roundtrip`); no randomized property tests over
  arbitrary shapes for the GPU kernels exist (AUDIT.md §5 lists this as missing) [H].
- **Known failure disclosed in the repo records**: `k2/CYCLE010_REPORT.md` mentions a
  "BPE 272-vs-300 failure disclosed separately" slot [H]; the test files present here
  (`tests/bpe.rs`, 2 tests) do not contain that check [V] — so it is either a historical
  run detail or a test not present in this tree; it was not reproduced here [X].
- **Not executed in this audit**: no `cargo test` was run because the toolchain is absent
  [X]. The command the user/next agent should run on a machine with Rust (and the RTX 3050
  for the GPU part) is `cargo test --release -- --nocapture`.

## 10. Risks

1. **`unsafe` FFI surface** (`src/gpu.rs`, 53 occurrences): transmuted driver symbols,
   raw `cuMemcpy*`, `cuLaunchKernel` with `*mut *mut c_void` parameter arrays built on the
   stack. The parameter arrays pass pointers to locals; the launch is asynchronous but the
   driver copies arguments during `cuLaunchKernel`, so this is the documented CUDA
   pattern — still, any change to parameter packing is UB-adjacent [V]/[I].
2. **Context/device lifetime**: `Buffer` can outlive `Gpu`; `Gpu::drop` destroys the
   context and `Buffer::drop` then returns a stale pointer to the pool (§3) [V]. `Gpu` is
   `!Send`/`!Sync` (uses `Rc`/`RefCell`) [V]; there is no multi-device or multi-context
   support — device 0 only [V].
3. **Panics on malformed input**: `ckpt::load` uses `it.next().unwrap()` four times
   (`src/ckpt.rs:126-129`) after trusting the tensor count; `unet::Reader::u32/f32s`
   (`src/unet.rs:100-113`) index the slice with `try_into().unwrap()` without bounds
   checks; `llm_model.rs` has 42 `.expect(` calls on GPU ops in the host path [V].
4. **Unchecked shape arithmetic**: kernels multiply `n*h*wd*c` and cast to `u32` for grid
   sizes (`launch_1d` in `src/kernels.rs:116`, `grid_for` at 3070); no overflow checks;
   shape checks in host wrappers are `assert`-style `Err` returns only in some functions
   (e.g. `vadd`, `gemm` check lengths; `conv3_nhwc_fwd_tc_raw` takes raw pointers with no
   checks) [V].
5. **Global mutable switches**: `DB_MODE`, `F16_MODE`, `WINO_MODE` `AtomicU8` statics and
   the `OnceLock<RwLock<Option<KernelPlan>>>` global plan (`src/unet.rs:812-944`) are
   process-wide state that changes numerics; the mode is resolved once from the
   environment and then cached [V].
6. **Hidden host/device transfers**: every host wrapper in `kernels.rs`/`llm.rs` uploads
   inputs and downloads outputs per call; `llm_model::forward`/`backward` (host path) does
   this per op (the comment in `src/llm_model.rs:5-7` says so) [V]; `forward_with_cache`
   converts NCHW↔NHWC on the host [V]. `FINDINGS.md` §5 records the 1 s/step cost this
   caused and the device-resident replacement [H].
7. **Error strings lose the CUDA code type**: `Result<T, String>` everywhere means callers
   cannot branch on error kind (`AUDIT.md` B5, `FINDINGS.md` §9) [H].
8. **Pool is unbounded in fragment count**: blocks are never freed while the process runs
   unless the 768 MB cap is hit, and the pool is keyed by exact float length, so many
   distinct shapes fragment the cap [V]/[I].
9. **Tracker hygiene**: `tools/__pycache__/bpe.cpython-312.pyc` is committed [V].
10. **Stale documentation**: `AUDIT.md` §1 line counts are stale (§0) [V].

## 11. Recommended target module tree and dependency direction

Constraint check: everything proposed below maps onto capabilities that already exist in
this backend — a single CUDA context, f32 device buffers, PTX modules loaded by string,
`cuLaunchKernel` with a parameter array, and host `Vec<f32>`. No proposal assumes streams,
CUDA graphs, multiple devices, fp16/bf16 dtypes, or a toolkit linker [V].

Proposed direction (lower layers must not depend on higher ones):

```
gpu/            (device, buffer, module, function, error)     <- no crate deps
  error.rs      typed error keeping the CUresult code
  buffer.rs     Buffer + pool + optional shape/stride metadata
  device.rs     Gpu/Device handle (context lifetime owned by Device, buffers borrow it)
kernels/        split kernels.rs by family, PTX stays in ptx/*.ptx
  conv.rs, norm.rs, attn.rs, gemm.rs, elementwise.rs, llm.rs, adamw.rs
  registry.rs   KernelId -> (ptx, entry) and a cached Function handle
tensor/         Tensor { shape: Vec<usize>, strides: Vec<usize>, storage: Host(Vec<f32>) | Dev(Buffer), dtype: F32 }
functional/     pure ops with explicit shape contracts, built on tensor/kernels
module/         Module trait, Parameter, named state, traversal (replaces walk_tensors + the 6 orders)
autograd/       explicit graph node + backward engine; leaf Parameter accumulates .grad
optim/          AdamW, EMA, clipping, LR schedules (host + device-fused paths)
data/           Dataset, sampler, batch, dataloader (wraps data::Dataset and k2::data)
nn/             layers (Linear, Conv2d, GroupNorm, RMSNorm, Attention, SwiGLU, Embedding)
models/         unet.rs, llm_model.rs, k2 models, jepa — migrated on top of nn/
train/          Trainer, metrics, callbacks, deterministic seeds
checkpoint/     versioned state_dict save/load; adapters for FFHQCHK2, LLMCKPT3, K2W1
```

Dependency direction: `gpu → kernels → tensor → functional/autograd → nn → models →
train`; `data` depends only on `tensor` (and `k2::graph` for k2); `checkpoint` depends on
`module` and `tensor`. `prof`, `progress`, `cli` stay leaf utilities. Existing
`unet::*`, `llm_model::*`, `k2::*`, `jepa::*` public signatures remain as compatibility
adapters during migration (`research/framework/README.md` "Add compatibility adapters
before migrating existing callers") [V].

## 12. Staged migration plan (smallest safe first change first)

1. **F00 (this task)** — audit only. No code change.
2. **F01** — write the boundary document: the module tree above, the compatibility rules
   (existing public signatures and checkpoint formats stay valid), and the migration order.
   First concrete change should be pure-move, behaviour-preserving: split
   `src/kernels.rs` into `src/kernels/<family>.rs` re-exporting the same `pub fn` names, so
   no caller changes. This is the smallest safe change because `kernels.rs` is 5,667 lines
   with 149 public functions and no internal state.
3. **F02** — `Tensor` metadata (shape/strides/dtype) over the existing `Buffer` and
   `Vec<f32>`; a `Device` type that owns the context so buffers cannot outlive it.
4. **F03** — explicit autograd graph and backward engine; migrate one small model (JEPA
   predictor, 776 lines, host-only) first as proof, then LLM.
5. **F04** — `Module`/`Parameter`/named state, replacing the parallel traversal orders in
   §6; `checkpoint` v1 reading/writing the existing `FFHQCHK2`, `LLMCKPT3`, `K2W1` bytes
   through adapters so old checkpoints still load.
6. **F05–F07** — functional ops with shape contracts, layers, optimizers/schedulers
   (moving the loops currently in `src/bin/train.rs` and `src/bin/llmtrain.rs`).
7. **F08–F10** — data pipeline, trainer, versioned checkpoints; k2 data (`K2D1`) and
   `k2::data::encode_graph` stay byte-identical.
8. **F11** — split CUDA/PTX backend and kernel registration (replacing the `AtomicU8`
   switches and the `OnceLock` plan with a passed-in plan value).
9. **F12** — migrate UNet, LLM, JEPA and k2 with the existing parity tests as the gate;
   `tests/data/*.bin` and `k2/*.json`/`.sha256` remain untouched.
10. **F13–F15** — reasoning data, architecture and evaluation, built on the framework.
11. **F16–F17** — public API/examples, final audit.

Guard rails for every step: `cargo test --release -- --nocapture` stays green on CPU
(GPU tests skip with `SKIP ...`); the GPU parity commands (`cargo test --release --test
unet -- --nocapture`, `--test llm`, `--test llm_model`, `--test device_train`) are run by
the user on the RTX 3050; `k2/CYCLE010_MANIFEST.json` and its `.sha256` must not change.

## Acceptance checklist for F00

| criterion | result | evidence |
| --- | --- | --- |
| No implementation files changed | PASS | the only new file is this `FRAMEWORK_AUDIT.md`; `git show --stat` of the F00 commit lists exactly one path |
| All major subsystems covered (gpu, kernels, llm, llm_model, unet, jepa, k2, bins, data, bpe, ckpt, tests, docs) | PASS | §2 inventory, §3–§9 |
| Every claim has file/function references or is labelled inference | PASS | `[V]`/`[H]`/`[I]`/`[X]` labels with `src/...:line` references |
| No proposed architecture assumes capabilities the backend lacks | PASS | §11 states the constraint check; no streams/graphs/multi-device/dtype assumptions |
| Commit SHA and exact paths reported | PASS | recorded in `research/framework/PROGRESS.md` evidence log and in the Execution Report |
