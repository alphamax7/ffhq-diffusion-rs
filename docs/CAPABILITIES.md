# Device and backend capability table

What this build can do, on which device, and — stated plainly — what it cannot.
`cargo run --example getting_started` prints the first three tables of this document
from the build it was compiled with; `backend::capability::declared()` returns them as
data.

Two device kinds exist (`core::device::DeviceKind`): `Cpu` and `Cuda`. The CUDA side is
reached through the NVIDIA driver library (`nvcuda.dll` / `libcuda.so.1`), loaded at
runtime — there is no CUDA toolkit dependency and no `build.rs` codegen beyond the build
stamp.

## 1. What runs where

| capability | CPU (host) | CUDA device |
| --- | --- | --- |
| `tensor::Tensor` holding a buffer | yes (host `Vec<f32>`) | yes, as a `DeviceBuf` allocated on a `Device` |
| explicit host ↔ device copy (`to_device`, `to_host`, `upload`, `download`) | — | yes |
| `functional::*` operations | yes | **partly** — `add`, `mul_scalar`, `silu`, `matmul` (rank 2), `transpose` (rank 2), `reshape`, `contiguous` run on device via `device_ops` (existing PTX kernels); every other op refuses a device tensor with `Error::Unsupported` |
| `autograd` tape (`Graph`, `Var`, `backward`) | yes | **no** — a `Var` can hold a device tensor since G1, but the tape's ops read host data, so a device value is `Error::Device` |
| `nn` layers, `Parameter`, `Module` | yes | **no** — every parameter is a host tensor |
| `optim` (`AdamW`, clipping, schedules, EMA) | yes | **no** — a host loop over host parameters |
| `data`, `train`, `checkpoint`, `models`, `reasoning`, `reasoning_arch`, `scaling` | yes | **no** |
| legacy `unet`, `llm`, `llm_model`, `jepa`, `k2` kernels | partly (the CPU reference paths and tests) | yes — the hand-written PTX kernels via `kernels::*` |
| `backend::capability::declared()` | yes | yes |
| `backend::capability::query_device(gpu)` | — | yes, and it returns the driver's error when there is none |

In one sentence: **the framework layer is host-only apart from the first device ops**
(`device_ops`: `add`, `mul_scalar`, `silu`, `matmul`, `transpose`, `reshape`, `contiguous`
— the PTX kernels that already existed as `*_raw` launchers); everything else in the
framework is host-only and the remaining CUDA compute path is the legacy U-Net/LLM
kernel code. That is a deliberate scope of the programme (F02–F10 built and
verified the host path; the device-resident framework path was never claimed), and it is
recorded here so nobody assumes a GPU speedup that does not exist.

## 2. Dtypes

| dtype | `Tensor` | `functional` | kernels |
| --- | --- | --- | --- |
| `f32` | yes — the only constructible dtype | yes | yes (the default) |
| `f16` | **no** — `DType::ALL` is `[F32]` | no | only inside the opt-in `conv3_f16` kernels of the legacy U-Net, as an internal storage choice |
| `f64` | no | no | no (the `diffusion` schedule maths is pure f64 on the host, not a tensor) |
| integer types | no | no | no |

`Tensor::dtype()` is always `DType::F32`. A dtype this build does not support is
`Error::Dtype` at the boundary.

## 3. Layouts

The backend's five named layouts (`backend::capability::Layout`), and the meaning the
kernels give a contiguous buffer:

| layout | dims | used by |
| --- | --- | --- |
| `nchw` | `[n, c, h, w]` | the host path of the legacy convs |
| `nhwc` | `[n, h, w, c]` | the device path of the legacy convs (the fast one) |
| `bhnd` | `[n * heads, m, n]` | the attention kernels |
| `row-major` | `[rows, cols]` | GEMM, the framework's 2-D tensors |
| `col` | im2col matrix `[c * 9, h * w]` | the implicit-GEMM convs |

A `Tensor` is always contiguous row-major: `strides == shape.contiguous_strides()` and
`is_contiguous()` is true. Non-contiguous views are **not constructible** — `permute` and
`transpose` return a new contiguous tensor.

## 4. Backend op families

`backend::capability::declared()` lists 32 op families, each backed by the PTX files
named in `backend::capability::OP_KERNELS` (a test fails if an op names a file that is
not in the registry):

```text
vadd gemm gemm_tc conv2d conv3 conv3_tc conv3_f16 conv3_wino conv1x1 conv3x3_s2
upsample2x im2col group_norm group_norm_silu silu attention transpose concat_ch
slice_ch bias_add adamw ema ddim_step rmsnorm rope swiglu softmax_rows
cross_entropy causal_mask embed fill sumsq
```

These are the **CUDA** op families. The framework's `functional` layer is a separate,
host-reference implementation with its own (larger) op list — see
`docs/FUNCTIONAL_CONTRACT.md`. The two overlap in name (`add`/`vadd`, `matmul`/`gemm`,
`softmax`/`softmax_rows`, …) but are not the same code: the functional layer is a
sequential f32 loop on the host, the kernels are PTX launched through the driver.

## 5. Device properties

`backend::capability::query_device(&gpu)` returns `DeviceProperties`:

| field | source |
| --- | --- |
| `name` | `cuDeviceGetName` |
| `multiprocessors` | `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT` |
| `max_threads_per_multiprocessor` | `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR` |
| `max_shared_memory_per_multiprocessor` | `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR` |
| `max_registers_per_multiprocessor` | `CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR` |

With no driver these calls return the driver's error; the framework never fabricates a
device answer. `Device::cuda()` returns `Err(Error::Device)` in that case, which is a
normal reportable condition.

## 6. Not supported — stated plainly

* **Device ops are the first slice only.** `device_ops` covers `add`, `mul_scalar`,
  `silu`, `matmul` (rank 2), `transpose` (rank 2), `reshape` and `contiguous`. The rest
  of `functional` (`exp`, `sum`, `softmax`, `rms_norm`, losses, conv, …), and all of
  `autograd`, `nn`, `optim`, `train`, `checkpoint` are host-only: a device tensor handed
  to them is `Error::Unsupported` naming the op.
* **No dtypes other than f32** in `Tensor`.
* **No non-contiguous tensors**, no strided views, no zero-copy slices.
* **No implicit broadcasting**; `functional::shape::broadcast_to` is explicit.
* **No `Clone` on `Tensor`** — a copy is `Tensor::copy()`, deliberately visible.
* **No conv / group-norm layers** in `nn::layers` (they exist as `functional` ops and in
  the legacy `unet`).
* **No dropout, no pooling, no batch norm** in the layer set.
* **No optimizers other than AdamW** (no SGD, no parameter groups).
* **No higher-order gradients**, no sparse gradients, no custom autograd functions.
* **No autograd broadcasting, no `dim`-argument reductions** on the tape — the tape's
  `sum` / `mean` reduce fully to a rank-0 scalar.
* **No batched multi-device execution**, no streams, no asynchronous queues: `Device`
  wraps one CUDA context and `synchronize()` is explicit.
* **The LLM decoder (`llm_model`) and the U-Net (`unet`) are not migrated** to the
  framework: they stay on their legacy CUDA implementations (recorded as blocked-by-
  design in `docs/MODELS_CONTRACT.md` §7.1, user decision of 2027-01-01).
* **No GPU test can run in the scheduled agent environment** (no GPU there). The GPU
  checks are listed with their exact commands in `USAGE.md` and in
  `research/framework/PROGRESS.md`.

## 7. Checking capabilities at runtime

```rust
use ffhq_diffusion_rs::backend::capability;

let caps = capability::declared();              // no driver needed
assert!(caps.supports_dtype(ffhq_diffusion_rs::core::dtype::DType::F32));
assert!(caps.supports(capability::Op::GEMM));
assert!(caps.supports_layout(capability::Layout::Nhwc));
assert!(caps.device().is_none());               // no device was queried

if let Ok(gpu) = ffhq_diffusion_rs::gpu::Gpu::new() {
    let caps = capability::capabilities(&gpu)?; // declared + the device's properties
    println!("{} SMs", caps.device().unwrap().multiprocessors);
}
```
