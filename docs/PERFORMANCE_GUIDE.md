# Performance guide

How the crate moves data, when it synchronises, where memory goes, and how to measure.
Two separate worlds are described, because they have different rules:

* **the framework** (`tensor`, `functional`, `autograd`, `nn`, `optim`, `train`) — host
  memory, explicit transfers, no GPU path (`docs/CAPABILITIES.md` §6);
* **the legacy GPU code** (`unet`, `llm`, `llm_model`, `kernels`, the binaries) — device
  memory, a kernel plan, the measured numbers in `FINDINGS.md`.

## 1. Host ↔ device transfers

Every transfer is explicit. Nothing downloads behind your back.

```rust
use ffhq_diffusion_rs::tensor::{Device, Tensor};

let dev = Device::cuda()?;                       // Err(Error::Device) with no driver
let host = Tensor::from_vec(shape, data)?;       // host memory
let on_dev = host.to_device(&dev)?;              // one upload, returns a borrowing tensor
let back = on_dev.to_host()?;                    // one download
```

| call | direction | notes |
| --- | --- | --- |
| `Tensor::to_device(&dev)` | host → device | allocates and copies; the result borrows the device |
| `Tensor::to_host()` | device → host | returns a `Tensor<'static>` |
| `DeviceBuf::upload(&[f32])` | host → device | into an existing buffer |
| `DeviceBuf::download(&mut [f32])` | device → host | |
| `DeviceBuf::copy_from(&DeviceBuf)` | device → device | no host round trip |
| `Tensor::copy_from(&Tensor)` | same kind | rejects a cross-kind copy |
| `Tensor::from_gpu_buffer(&dev, shape, &buf)` | device → device | legacy `gpu::Buffer` adapter, copies |
| `Tensor::to_gpu_buffer(&dev)` | device → device | legacy `gpu::Buffer` adapter, copies |

Rules that follow from this:

* **A functional op never downloads.** The device ops (`add`, `mul_scalar`, `silu`,
  `matmul` rank 2, `transpose` rank 2, `reshape`, `contiguous`) run on the device and
  return a device tensor; any other op handed a device tensor returns
  `Error::Unsupported` naming the op. If you want the host result, call `to_host()`
  yourself — the copy is then visible at the call site.
* **`Tensor::copy()` is the only copy.** `Tensor` is deliberately not `Clone`, so a large
  copy is never hidden behind a `.clone()`.
* **A `Var` is host-only.** The autograd tape holds `Tensor<'static>` and reads its
  values through `host_data()`; a device value is `Error::Device` in the tape —
  device-resident autograd does not exist in this build.

On the legacy GPU path the same rule applies in its own way: the U-Net keeps its weights
device-resident (`WeightCache`) and refreshes only the 40 host-computed tensors per step
(~4 MB instead of ~112 MB), and the trainer copies finished gradient buffers
device-to-device (`Buffer::copy_to`, `cuMemcpyDtoD`) instead of downloading them. See
`USAGE.md` §10 for the full list.

## 2. Synchronisation

* `Device::synchronize()` is the explicit barrier (`cuCtxSynchronize`). It is a no-op on
  the CPU device.
* There is **one CUDA context per `Device`** and the default stream: no streams, no
  asynchronous queues, no overlap between two framework calls.
* A read of device data is a transfer, and a transfer synchronises — which is why the
  framework refuses to do it implicitly.
* Profiling forces a sync: with `FFHQ_PROFILE=1` every timed op is followed by
  `cuCtxSynchronize` (~0.44 ms each), so a profiled step is longer than the real one.
  Compare **shares**, not totals.

## 3. Memory

**Framework**

* `Tensor` owns its `Vec<f32>` (host) or a `DeviceBuf` (device); dropping it frees it.
* `DeviceBuf<'d>` borrows its `Device` — the buffer cannot outlive the device.
* A `DeviceBuf` on CUDA comes from the device's allocation pool (`gpu.alloc` recycles
  buffers), so repeated allocate/drop in a loop does not grow the driver's allocation
  count without bound.
* A zero-element tensor is host-only: the driver rejects a zero-byte allocation.
* **The graph releases intermediates on `backward`.** A `Graph` is one step's tape: build
  a fresh `Graph` per step rather than keeping one alive.
* `Parameter`/`Buffer` are shared handles (reference counted). Two modules that hold the
  same `Parameter` see one tensor; `named_parameters` reports a tied parameter once.
* `Gradients` holds one `Vec<f32>` per parameter, keyed by name. `Gradients::zero` keeps
  the keys and zeroes the values (reuse it across steps); `Gradients::clear` drops them.

**Legacy GPU path**

* Activations stay on the device for a whole forward/backward (`unet`).
* Each PTX module is loaded once per process (`gpu.module` caches).
* The trainer keeps weights, gradients and the AdamW moments on the device; only two
  floats come back per step (the global gradient norm and the loss).
* Peak memory measured on the RTX 3050 Laptop (4 GB): 64×64 U-Net ~1.1 GB; LLM sizes
  small/medium/large fit the card. See `FINDINGS.md` §6.

## 4. Choosing kernels (legacy path)

`backend::plan::KernelPlan` is the immutable per-run kernel choice:

* `KernelPlan::from_env()` reads `FFHQ_DB`, `FFHQ_F16`, `FFHQ_WINO` (the same switches the
  binaries' flags set);
* `KernelPlan::default_f32()` is the fp32 plan;
* `with_db`, `with_f16`, `with_wino`, `with_variant(cin, cout, Conv3Variant)` build one
  explicitly; `set_default_plan` installs it for the process;
* the trainer's `--autotune` picks the conv variant per shape by measurement.

Tensor cores are the default (`--no-tc` forces fp32). Winograd is opt-in (`--wino` /
`--wino2`, or `FFHQ_WINO`) because its tf32 transform changes the numerics slightly.

## 5. Measuring

| what | how |
| --- | --- |
| per-op GPU profile | `FFHQ_PROFILE=1 cargo run --release --bin train -- …` → a sorted table at the end (`src/prof.rs`) |
| per-phase framework profile | `TrainerConfig::with_profile(true)` → `TrainReport.profile` (`PhaseStat`: `batch`, `forward`, `loss`, `backward`, `clip`, `step`) |
| one measured forward | `reasoning_arch::measure_forward_millis(&model, &examples, repeats)` |
| resource estimate | `reasoning_arch::estimate(&cfg, seq_len)` — exact parameter count, closed-form MACs and activation bytes |
| GPU benchmarks | `cargo test --release --test bench -- --ignored --nocapture` (`bench_ops`, `bench_unet_64`, `bench_sweep`, `diag_occupancy`, `diag_f16`, `bench_sample`, `bench_dw_split`) |

The benchmarks need the RTX 3050; they are `#[ignore]` so an ordinary `cargo test` does
not run them. Every GPU check that could not run in the scheduled agent environment is
recorded in `research/framework/PROGRESS.md` with the exact command for the user.

## 6. What the numbers are, and are not

Measured on an RTX 3050 Laptop (4 GB, sm_86) with the legacy path:

* U-Net training, batch 8, 64×64, tensor cores: **311 ms/step** (forward ~65 ms,
  backward ~200 ms, optimizer 1.4 ms, sync ~9 ms). The GPU clocks drift 30–50 % between
  runs, so compare ratios inside one run, not absolutes across runs.
* LLM trainer: 347 ms/step at `--size large` batch 8; 54.8 ms at batch 1.
* Full tables: `FINDINGS.md` §6, and `USAGE.md` §10 for what each change bought.

The framework's host path is **not benchmarked against the GPU path** and no speedup is
claimed for it: it is the reference implementation, verified for correctness. A
framework training step on a CPU is orders of magnitude slower than the same U-Net step
on the GPU — that is expected, and the reason the CUDA path is still the legacy one.

## 7. Practical rules

1. **Move data once.** Upload a dataset once and keep the tensor; do not re-upload per
   step.
2. **Read device data rarely.** A download synchronises; a per-step download is a
   per-step stall.
3. **One graph per step.** Build `Graph::new()`, `backward`, collect `Gradients`, step,
   drop. Keeping a graph alive keeps its intermediates alive.
4. **Reuse the gradient buffer.** `Gradients::zero` keeps the keys.
5. **Profile before optimising, and read shares.** The profiled total is not the real
   step time.
6. **Do not tune the generator against the test set** (see `research/instructions/AI_EDITING.md` §3)
   — a faster wrong number is still wrong.
