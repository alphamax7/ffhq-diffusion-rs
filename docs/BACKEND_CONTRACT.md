# Backend contract (F11)

Status: implemented in `src/backend/` and `src/kernels/` (implementation commit recorded
in `research/framework/PROGRESS.md`). This is the authoritative description of the layer
F11 introduces: the CUDA driver shim, the typed backend error, the immutable kernel
plan, the capability queries, the kernel registry, and the split of the 5,667-line
`src/kernels.rs` into kernel families. Design background:
`FRAMEWORK_ARCHITECTURE.md` §3.2, §5, §6, §7, `research/framework/tasks/F11_KERNEL_BACKEND_REFACTOR.md`.

## Modules

| path | contents |
| --- | --- |
| `src/backend/mod.rs` | module docs and re-exports |
| `src/backend/error.rs` | `BackendError`, the `CUDA_ERROR_*` codes, `NO_CUDA_CODE`, `into_legacy`, `in_step` |
| `src/backend/plan.rs` | `KernelPlan`, `Conv3Variant`, the deprecated process-wide compatibility default |
| `src/backend/capability.rs` | `Capabilities`, `DeviceProperties`, `Layout`, `Op`, `OP_KERNELS`, `declared()`, `query_device()`, `capabilities()` |
| `src/backend/registry.rs` | `KernelId`, `KERNELS` (101 rows), `find`, `find_by_file`, `entries_of`, `file_count` |
| `src/backend/cuda/mod.rs` | the CUDA driver shim: `Cuda`, `Gpu`, `Buffer`, `Module`, `Function` (the only `unsafe` in the crate) |
| `src/backend/cuda/ffi.rs` | the private raw FFI surface: type aliases, the platform loader, the `FnCu*` signatures, `load_fn!` |
| `src/gpu.rs` | one line: `pub use crate::backend::cuda::*;` — the pre-F11 path is a re-export |

Kernel families (every `pub fn`, `pub const` and signature unchanged, all re-exported
from `src/kernels/mod.rs` so `crate::kernels::<name>` keeps resolving):

| path | contents |
| --- | --- |
| `src/kernels/mod.rs` | module list and `pub use <family>::*;` re-exports |
| `src/kernels/ptx.rs` | all 97 `include_str!("../../ptx/<name>.ptx")` constants — the one predictable include site |
| `src/kernels/launch.rs` | `launch_1d`, `grid_for` — the shared launch geometry |
| `src/kernels/elementwise.rs` | vadd, add/scale/fill/sumsq, SiLU, cosine rows |
| `src/kernels/gemm.rs` | gemm (fp32, tc, split-K), colsum |
| `src/kernels/norm.rs` | group norm, group norm + SiLU, sum_ch, bias add |
| `src/kernels/attention.rs` | attention forward/backward, `ATTN_MAX_N` |
| `src/kernels/optim.rs` | AdamW, EMA, the fused AdamW+EMA multi-tensor step |
| `src/kernels/sampling.rs` | DDIM step and the host DDIM loop |
| `src/kernels/layout.rs` | transpose, NCHW/NHWC, BHND, concat/slice, bias add, weight repacking |
| `src/kernels/conv.rs` | NCHW host path: conv2d, conv1x1, conv3x3 s2, upsample, im2col/col2im |
| `src/kernels/conv_nhwc.rs` | NHWC device path (fp32): conv3x3, conv1x1, s2, gn+SiLU, upsample |
| `src/kernels/conv_tc.rs` | tensor-core (tf32) conv variants, including the double-buffered cp.async forward |
| `src/kernels/conv_wino.rs` | Winograd F(2x2,3x3) transforms and fused/two-pass GEMMs |
| `src/kernels/conv_f16.rs` | f16 tensor-core conv variants |

The split is text-preserving: the multiset of code lines of `src/kernels/*.rs` (minus
the module headers, the `use` lines and the `pub mod`/`pub use` lines) equals the
multiset of code lines of the pre-F11 `src/kernels.rs` after the header, with exactly
two intentional edits — `launch_1d`/`grid_for` became `pub(crate)` and the 97 PTX
include paths gained one `../`. No function body changed.

`backend` imports `core`, `gpu` (the shim) and itself only — enforced by
`tests/backend.rs::the_backend_layer_imports_nothing_above_it`.

## 1. Typed backend error

`BackendError { code: i32, context: String, message: String }` keeps the numeric
`CUresult` and the name of the driver call. `Display` is byte-identical to the pre-F11
string (`"<context> failed: <message> (code <code>)"`) and `impl From<BackendError> for
String` exists, so `?` still works in every `Result<T, String>` function and no recorded
message changes.

`Cuda::check` (the single place a driver result code is turned into an error) now
returns `Result<(), BackendError>`; `Gpu::device_attr`, `capability::query_device` and
`capability::capabilities` are typed. `BackendError::other(..)` is a failure with no
driver code (`NO_CUDA_CODE = -1`); `in_step` prefixes the context and keeps the code;
`is_out_of_memory`, `is_invalid_value`, `is_not_found` branch on the code without
parsing text.

## 2. The kernel plan

`KernelPlan { conv3: HashMap<(usize,usize), Conv3Variant>, db: bool, f16: bool, wino: u8 }`
is an immutable value:

* `KernelPlan::default_f32()` is the pre-F11 default (fp32 gemm, no winograd, no f16, no
  double buffering, no autotune table) and reproduces the old default branch exactly.
* `KernelPlan::from_env()` reads `FFHQ_DB`, `FFHQ_F16`, `FFHQ_WINO` with their old
  meanings. It is the only environment reader in the backend; the binaries call it once
  at start-up.
* `with_db`, `with_f16`, `with_wino`, `with_variant` return a new value.
* `variant(cin, cout)`, `conv3_variant(cin, cout, tc)`, `db_enabled()`,
  `f16_enabled()`, `wino_mode()`, `wino_name()`, `conv3_table()` answer the questions the
  dispatch asks.

The dispatch precedence is unchanged: an autotuned table entry for the shape wins; else
`db`, then `f16`, then the winograd mode (only with `tc` and `cin % 4 == cout % 4 == 0`),
else `tc` or fp32.

Plan-aware entry points (new in F11, all take `plan: &KernelPlan`):

* `unet::forward_with_cache_ts_plan(gpu, m, x, ts, tc, plan, wc)`
* `unet::forward_with_cache_plan(gpu, m, x, t, tc, plan, wc)`
* `unet::backward_plan(gpu, m, cache, d_out, tc, plan, wc)`
* `unet::backward_into_plan(gpu, m, cache, d_out, tc, plan, wc, sink)`

The pre-F11 entry points (`forward`, `forward_with_cache`, `forward_with_cache_ts`,
`backward`, `backward_into`) keep their signatures and delegate with the compatibility
default plan, so no existing caller or test changed.

### What was removed, and what is left

Removed from `src/unet.rs`: the three `AtomicU8` mode statics, the
`OnceLock<RwLock<Option<KernelPlan>>>` autotune table, and every environment read in the
dispatch path. `tests/backend.rs::the_process_global_kernel_mode_statics_are_gone`
asserts they are gone.

Left, deliberately and for one release window (FRAMEWORK_ARCHITECTURE §9.3: nothing is
removed before F17): `backend::plan::COMPAT_DEFAULT_PLAN`, a `RwLock<Option<KernelPlan>>`
that the deprecated setters `unet::set_db_mode` / `set_f16_mode` / `set_wino_mode` /
`set_kernel_plan` / `clear_kernel_plan` mutate and that **only** the legacy entry points
read. It is the single remaining process-global numeric switch; the plan-aware entry
points never touch it, and `tests/backend.rs::the_compat_default_plan_is_the_only_global_left_and_is_documented`
names it. Removing it is an F12 line item once the binaries and `tests/bench.rs` are the
only remaining users of the legacy entry points.

The one other environment read left in `src/unet.rs` is `dbg_check`'s `FFHQ_DEBUG`
finiteness probe (a debug print, it cannot change a result); `tests/backend.rs` pins that
it is the only one and it is recorded as an F12 item.

## 3. Capability queries

`Capabilities { dtypes, layouts, ops, device }` answers what the backend can do.
`capability::declared()` needs no driver: `[DType::F32]`, the five layouts (`Nchw`,
`Nhwc`, `Bhnd`, `RowMajor`, `Col`), and every op in `OP_KERNELS` whose PTX files are all
in the registry. `capability::query_device(gpu)` reads the four
`CU_DEVICE_ATTRIBUTE_*` values the shim already used plus the device name, and returns
`DeviceProperties` or the driver's `BackendError` — it never invents a value.
`capability::capabilities(gpu)` combines the two.

`OP_KERNELS` maps an `Op` family to the PTX file names that implement it;
`tests/backend.rs` fails if an op names a file that is not in the registry, so the
capability table cannot drift away from the shipped kernels.

## 4. Kernel registry

`registry::KernelId { file, ptx, entry }` — the PTX file name, the embedded PTX source
and the `.visible .entry` to load. `registry::KERNELS` has 101 rows covering the 97
`ptx/*.ptx` files. It is data only: no device handle, no cached `Function`; a caller
loads a module with the device it owns (`gpu.module(id.ptx)?.function(id.entry)?`), the
same caching path the launchers use.

`tests/backend.rs::the_registry_covers_every_ptx_entry_point` walks `ptx/*.ptx`, and
requires a registry row for every `.visible .entry` and a real entry for every row
(101 entries, 97 files); `every_registry_row_names_a_real_file_and_entry` checks the
other direction, including that the embedded text equals the file on disk.

`tests/ptx_lint.rs` now walks every `.rs` file under `src/` instead of the two files it
used to name, so a PTX source included from a new module is linted automatically. It
still checks the same properties and reports `97 files, 101 kernel entries checked`.

## 5. Unsafe FFI, context ownership and thread affinity

* All `unsafe` in the crate is in `src/backend/cuda/` (the shim and its private `ffi`
  module) and nowhere else — `tests/backend.rs::unsafe_is_confined_to_the_cuda_shim`.
  The raw surface (type aliases, the two platform loaders, the `FnCu*` signatures, the
  `load_fn!` symbol resolver) is the private `ffi` module; nothing else names `dlsym`,
  `LoadLibraryA` or a driver signature.
* `Gpu` owns the single CUDA context on device 0 and the module/function caches. It is
  `!Send` and `!Sync` (it holds `Rc<Cuda>` and `Rc<RefCell<..>>`), so it is bound to the
  thread that created the context. No module writes a `Send`/`Sync` impl —
  `tests/backend.rs::no_module_declares_send_or_sync_unsafely`.
* `Buffer` and `Module` hold an `Rc<Cuda>` too, so they share that thread affinity. A
  `Buffer` that outlives its `Gpu` still returns its memory to the driver pool; that
  pre-F11 hazard is unchanged by F11 and stays on the F12 list (the F02
  `Tensor`/`Device` API is the safe path).
* Every call is synchronous from the caller's point of view: a launch returns when the
  driver has accepted it, and `Buffer::to_vec` synchronises before reading back. No
  stream, event or async API is exposed.
* Multi-threaded work stays on host data (`Vec<f32>`, `Tensor` with host storage).

## 6. Compatibility

Nothing was removed from the public surface:

* `crate::gpu::{Gpu, Buffer, Module, Function, Cuda, CUdeviceptr, CUcontext, CUmodule,
  CUfunction, CUresult, CUDA_SUCCESS, CU_DEVICE_ATTRIBUTE_*}` all resolve through the
  re-export shim.
* `crate::kernels::<name>` resolves for every one of the 149 pre-F11 `pub fn` and every
  `pub const *_PTX`, with the same signature.
* `crate::llm::<NAME>_PTX` still resolves: the 12 LLM PTX constants moved into
  `src/kernels/ptx.rs` and are re-exported from `src/llm.rs`.
* `unet::{KernelPlan, Conv3Variant}` keep their names (now defined in
  `backend::plan` and re-exported); `unet::autotune_conv3` still returns a `KernelPlan`
  and its result is installed with `plan.with_variant(..)`.
* `unet::set_*_mode`, `clear_kernel_plan`, `db_enabled`, `f16_enabled`, `wino_mode`,
  `wino_enabled`, `wino_name`, `plan_variant` are kept as deprecated shims.
* The binaries read the environment at the edge: `src/bin/train.rs` builds
  `KernelPlan::from_env()` and applies `--wino` / `--f16` / `--db` on top of it, then
  folds an `--autotune` result into the same value; `src/bin/sample.rs` uses
  `KernelPlan::from_env()`. Their flags, output lines and numerics are unchanged.

## 7. What is not claimed

* No performance claim: no benchmark was run, and none of this changes a kernel body.
* No GPU run: the scheduled agent has no GPU. The CUDA-shim, plan-dispatch and parity
  paths are exercised by tests that need the user's RTX 3050 and were not executed here
  (`cargo test --release --test unet -- --nocapture`, `--test device_train`, `--test bench`).
* `KernelPlan::from_env` is covered by a CPU test that sets and restores the three
  variables; the device-side effect of a non-default plan (f16, winograd, double buffer,
  autotuned table) is only checkable on the GPU and is recorded as SKIPPED.
