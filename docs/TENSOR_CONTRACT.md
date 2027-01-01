# Tensor contract (F02)

Status: implemented in `src/core/` and `src/tensor/` (commit: see
`research/framework/PROGRESS.md`). This document is the authoritative description of the
tensor invariants the later tasks (F03–F17) may rely on. Design background:
`FRAMEWORK_ARCHITECTURE.md` §4.1, §4.3, §6, §8 and ADR-0002.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/core/error.rs` | L1 | `Error`, `Result<T>` |
| `src/core/dtype.rs` | L1 | `DType` (`F32` only) |
| `src/core/shape.rs` | L1 | `Shape`, `Strides` |
| `src/core/device.rs` | L1 | `DeviceKind` (`Cpu` \| `Cuda`) |
| `src/tensor/device.rs` | L3 | `Device`, `DeviceBuf<'d>` |
| `src/tensor/storage.rs` | L3 | `Storage<'d>` (`Host(Vec<f32>)` \| `Dev(DeviceBuf<'d>)`) |
| `src/tensor/mod.rs` | L3 | `Tensor<'d>` |

`core` imports nothing from the crate (std only). `tensor` imports `core` and the
grandfathered `crate::gpu` backend shim. Both rules are enforced by
`tests/architecture.rs` (a source-text check, CPU-only).

Note on the F01 document: `FRAMEWORK_ARCHITECTURE.md` §3 listed `Device` under
`core/device.rs` while §3.1 forbids `core` from importing any other module. `Device` owns
the CUDA context through `crate::gpu`, so it cannot live in `core`. Resolution (recorded
in §3.1 of that document): `core::device` holds `DeviceKind` only, and `Device` /
`DeviceBuf` live in `tensor::device`.

## Invariants of `Tensor<'d>`

1. **Element count.** `numel == shape.numel()`, computed with checked arithmetic at
   construction; a shape whose product overflows `usize` is an `Error::Shape` and can
   never become a tensor.
2. **Storage length.** `storage.len() == numel` always. Every constructor validates the
   data length against the shape before building the tensor.
3. **Layout.** Contiguous row-major, explicitly: `strides[i] = product(shape[i+1..])`
   (`Shape::contiguous_strides`), last dimension fastest moving. `is_contiguous()` is
   defined as `strides == shape.contiguous_strides()`. No non-contiguous tensor is
   constructible in F02; `Strides` exists so the definition is precise and later
   reshape/transpose work has a type to build on. General strided tensors are **not**
   claimed.
4. **Rank 0** is a scalar with `numel == 1` and empty strides. **A zero dimension** is
   legal and gives `numel == 0`; zero-element tensors are host-only in F02 (the driver
   rejects a zero-byte allocation, so `Tensor::zeros` on CUDA with `numel == 0` returns
   `Error::Device`).
5. **DType.** `DType` has exactly one variant, `F32`; `Tensor::dtype()` is always
   `DType::F32`. `DType::from_name` returns `Error::Unsupported` for anything else.
6. **One device per tensor.** `Storage` is either `Host(Vec<f32>)` or
   `Dev(DeviceBuf<'d>)` — never both, never mixed. `device_kind()` reports `Cpu` or
   `Cuda`.
7. **Explicit transfers.** Host → device is `to_device(&Device)`; device → host is
   `to_host()`; both return a *new* tensor. No accessor, copy or constructor moves data
   between host and device implicitly: `host_data()` on a device tensor is
   `Error::Device`, `device_data()` on a host tensor is `None`.
8. **Device compatibility is explicit.** `Device::same_device` compares the CUDA context
   identity. `DeviceBuf::copy_from`, `Tensor::copy_from`, `Tensor::to_device` and
   `Tensor::to_gpu_buffer` reject a different device with `Error::Device`; there is no
   cross-context transfer in F02 (a transfer is only possible through the host, by two
   explicit calls).
9. **Raw pointers stay private.** `DeviceBuf` wraps the legacy `gpu::Buffer` in a private
   field; no public function returns a `CUdeviceptr`, a raw pointer or a CUDA type.
   `tests/architecture.rs` checks the public signatures of `src/tensor/`.
10. **No `Clone`.** `Tensor` and `Storage` do not implement `Clone`. Duplicating a
    buffer is spelled `Tensor::copy()` (a full copy on the tensor's own device), so a
    large copy is always visible at the call site.
11. **No aliasing.** Every tensor owns its storage; there is no shared/borrowed tensor
    view in F02.
12. **No hidden state.** No `unsafe`, no `static mut`, no environment reads, no `unwrap`/
    `expect`/`panic!` in `src/core/` or `src/tensor/` (checked by
    `tests/architecture.rs`).

## Device ownership (ADR-0002)

- `Device::cpu()` is a stateless handle to host memory.
- `Device::cuda()` loads the driver and creates the single CUDA context of the process
  (via `gpu::Gpu::new()`), and returns a handle to it. A second call while any handle is
  alive returns the **same** context (`Device::same_device` is true), never a second
  context.
- `Device::from_gpu(gpu)` adopts a context created with `gpu::Gpu::new()`; it fails with
  `Error::Device` while another `Device` is alive.
- `DeviceBuf<'d>` owns a handle to its `Device` (`Device::share`, a reference-counted
  clone of the context handle): a device buffer keeps the context alive for as long as it
  lives, so the `gpu::Buffer`/`Gpu` use-after-free (F00 §10.2) is impossible. The `'d`
  parameter is a phantom kept for source compatibility — `DeviceBuf<'static>` is
  constructible, so a device `Tensor<'static>` can be returned from a function.
- `Device::share()` returns a second handle to the same context (never a second context).
- `Device` is `!Send`/`!Sync`; host tensors (`Vec<f32>`) are `Send`.
- All operations are synchronous; there are no streams, events or async APIs.
- Allocation goes through the existing pool in `gpu::Cuda` (exact-float-length key,
  192 M-float cap); dropping a `DeviceBuf` returns the block to that pool.

## API summary

```rust
// core
Shape::new(dims) / from_slice / scalar / rank / dim / dims / has_zero_dim
Shape::numel() -> Result<usize>          // checked product
Shape::numel_bytes(DType) -> Result<usize>
Shape::contiguous_strides() -> Strides
Strides::is_contiguous(&Shape) -> bool
DType::F32 | size_bytes | name | from_name | bytes_for
DeviceKind::Cpu | Cuda
Error::{Shape, Dtype, Device, Backend{code,msg}, Io, Format, Autograd, Unsupported, Other}

// device
Device::cpu() / Device::cuda() -> Result<Device> / Device::from_gpu(gpu::Gpu)
Device::{kind,is_cpu,is_cuda,gpu,same_device,synchronize}
Device::alloc(floats) -> Result<DeviceBuf<'static>> / alloc_zeros
DeviceBuf::{len,is_empty,device,device_kind,upload,download,copy_from}

// tensor
Tensor::from_vec(Shape, Vec<f32>) -> Result<Tensor<'static>>     // no copy
Tensor::from_slice(Shape, &[f32]) -> Result<Tensor<'static>>    // copies
Tensor::zeros(Shape, &Device) -> Result<Tensor<'static>>
Tensor::zeros_host(Shape) -> Result<Tensor<'static>>
Tensor::from_device_buf(Shape, DeviceBuf<'d>) -> Result<Tensor<'d>>
Tensor::{shape,strides,dtype,numel,rank,device_kind,is_cuda,is_host,is_contiguous,device,storage}
Tensor::{host_data,host_data_mut,device_data}
Tensor::{copy_from_slice,upload,copy_from,copy,to_host,to_device}
// legacy adapters
Tensor::from_gpu_buffer(&Device, Shape, &gpu::Buffer) -> Result<Tensor<'static>>
Tensor::to_gpu_buffer(&Device) -> Result<gpu::Buffer>
```

## Legacy adapters (nothing in `gpu.rs` changed)

| adapter | direction |
| --- | --- |
| `Device::cuda()` | creates the context with `gpu::Gpu::new()` |
| `Device::from_gpu(gpu)` | adopts an existing `gpu::Gpu` |
| `Device::gpu()` | borrows the underlying `gpu::Gpu` for old call sites |
| `Tensor::from_gpu_buffer(dev, shape, buf)` | legacy `gpu::Buffer` → device tensor (D2D copy) |
| `Tensor::to_gpu_buffer(dev)` | tensor → new legacy `gpu::Buffer` |

`gpu::Buffer` does not record which device it belongs to, so `from_gpu_buffer` cannot
verify that the buffer was allocated from `dev.gpu()`; this is documented as a
precondition of that adapter. Every other device check is by `Device::same_device`.

## Not in F02

- No arithmetic, no kernels, no autograd, no `Module`/`Parameter`.
- No reshape/transpose/permute, hence no non-contiguous tensor and no `contiguous()`.
- No dtype other than f32, no streams/events/multi-GPU, no cross-context transfer.
- No model or binary was switched to the new API (`gpu.rs`, `unet.rs`, `llm_model.rs`,
  `kernels.rs`, the binaries and the existing tests are unchanged).

## Verification

CPU-only checks (run on the scheduled agent's sandbox with a Rust 1.75 toolchain):

```
cargo test --test tensor --test architecture --test frozen_artifacts -- --nocapture
cargo test --no-fail-fast
```

GPU checks (skipped on the scheduled agent: requires the user's RTX 3050):

```
cargo test --test tensor gpu_roundtrip_and_pool_reuse -- --nocapture
```
