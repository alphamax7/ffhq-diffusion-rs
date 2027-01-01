# Migration guide — legacy APIs → framework

The framework (F02–F15) was added **beside** the original implementation, not on top of
it. Every legacy name still exists and still behaves the same: `gpu::*`, `kernels::*`,
`unet`, `llm`, `llm_model`, `jepa`, `k2`, `bpe`, `ckpt`, `diffusion`, the six binaries and
every existing test compile and run unchanged. This guide says what maps to what, and —
just as important — **what was not migrated**.

## 1. What was migrated, and what was not

| model family | status |
| --- | --- |
| 1. `models::mlp::TinyMlp` | migrated (F12) |
| 2. LLM decoder (`src/llm_model.rs`) | **not migrated** — stays on the legacy CUDA implementation |
| 3. `models::jepa::JepaPredictor` | migrated (F12) |
| 4. U-Net (`src/unet.rs`) | **not migrated** — stays on the legacy CUDA implementation |
| 5. `models::k2::{Cln0, Looped, Deep}` | migrated (F12) |

Families 2 and 4 were closed by the user's decision of 2027-01-01 (option (c) of F12):
they remain blocked-by-design on their legacy CUDA code, with no framework adapter
written. The facts behind that decision are in `docs/MODELS_CONTRACT.md` §7.1. Nothing
was invented to work around it, and no framework capability was claimed for them.

The reasoning stack (`reasoning`, `reasoning_arch`, `scaling`) is new code that has no
legacy equivalent.

## 2. The mapping

### Device and buffers

| legacy | framework |
| --- | --- |
| `gpu::Gpu::new()` | `tensor::Device::cuda()` (wraps the same context) or `backend::cuda::Gpu::new()` |
| `gpu::Buffer` | `tensor::DeviceBuf` (owned by a `Device`) or a device-backed `tensor::Tensor` |
| `Gpu::alloc(n)` | `Device::alloc(n)` / `Device::alloc_zeros(n)` |
| `Buffer::from_slice(&gpu, data)` | `DeviceBuf::upload(&data)` after `Device::alloc(len)` |
| `Buffer::copy_to(&dst)` | `DeviceBuf::copy_from(&src)` |
| `gpu.synchronize()` | `Device::synchronize()` |
| `gpu::Gpu` name / `device_attr` | `backend::capability::query_device(&gpu)` |
| a raw `gpu::Buffer` in a model | `Tensor::from_gpu_buffer(&device, shape, &buf)` (device-to-device adapter, no host round trip) |
| a `Tensor` you need as a legacy buffer | `Tensor::to_gpu_buffer(&device)` |

The adapters are `tensor::Tensor::from_gpu_buffer` / `to_gpu_buffer` and
`tensor::Device::from_gpu`. They exist so a legacy caller can hand a buffer to framework
code without a rewrite; they copy (device-to-device), they do not alias.

### Tensors and arithmetic

| legacy | framework |
| --- | --- |
| `Vec<f32>` + a length you carry around | `tensor::Tensor` (`Shape` + `Strides` + storage) |
| a hand-written loop over `Vec<f32>` | `functional::*` (`add`, `mul`, `matmul`, `sum`, `mean`, `softmax`, `cross_entropy`, …) |
| `kernels::gemm_raw(...)` | `functional::matmul` (host reference) or keep the kernel call for the GPU path |
| `llm::rmsnorm(x, w, eps)` | `functional::rms_norm(x, w, eps)` or `nn::layers::RmsNorm` |
| `llm::cross_entropy(logits, targets)` | `functional::cross_entropy(logits, &targets)` |

The framework ops validate first and return `Result<Tensor>`. The legacy kernel
wrappers keep their `Result<_, String>` signatures.

### Models and parameters

| legacy | framework |
| --- | --- |
| a struct of `Vec<f32>` weights + a `WeightCache` | a `Module` with `Parameter`s and `Buffer`s |
| a hand-written `forward(&self, ...)` over device buffers | `Layer::forward_var(&self, ctx, &x)` on the autograd tape |
| a hand-written `backward(...)` filling `Vec<f32>` gradients | `Graph::backward` + `optim::Gradients::from_graph` |
| `unet::weight_addrs`, `WeightCache::bind_addr` | no equivalent — the framework's parameters are host tensors |
| a flat `Vec<f32>` of all weights (`flat_parameters`) | `nn::named_parameters` (names + `Parameter`) |

`models::k2::Cln0` keeps the legacy convenience methods (`parameters()`,
`flat_parameters()`, `set_flat_parameters()`) next to the `Module` interface, so a
caller that only needs a flat vector does not have to change.

### Optimizer

| legacy | framework |
| --- | --- |
| `kernels::adamw_step_raw` / `adamw_ema_multi_raw` | `optim::AdamW` (host loop) |
| an inline `m`/`v` pair per weight | `AdamWState` (`step`, `lr`, `slots`) |
| an inline `lr` schedule | `optim::WarmupCosine` / `CosineDecay` / `LinearWarmup` / `ConstantLr` |
| an inline EMA of the weights | `optim::Ema` |
| a hand-written `clip_grad_norm` | `optim::clip_grad_norm` + `ClipReport` |

### Checkpoints

| legacy | framework |
| --- | --- |
| `ckpt::save` / `ckpt::load` (`FFHQCHK1` / `FFHQCHK2`, `last.bin`) | `checkpoint::Checkpoint` (`MICROCHK` v1) |
| `FfhqLegacy { weights, moments, ema, … }` | `StateDict` + `TrainingState` |
| — | `checkpoint::legacy::migrate_ffhq_file(path, out_path, &names)` converts a legacy file to `MICROCHK` |
| — | `checkpoint::legacy::{is_legacy_ffhq, parse_ffhq, to_checkpoint, from_checkpoint}` for the pieces |

A legacy file is **not** modified by the migration: `migrate_ffhq_file` reads it and
writes a new `MICROCHK` file. The legacy reader keeps working.

### Data

| legacy | framework |
| --- | --- |
| `data::read` (the flat image file reader) | still there; `data::ffhq_adapter::FfhqImageDataset` wraps it as a `Dataset` |
| `k2::data::load` | `data::k2_adapters::K2GraphDataset` |
| a hand-shuffled index list | `data::sampler::{Sequential, Shuffled}` + `DataLoader` |
| a hand-written loop over batches | `train::Trainer` + a `Task` |

### Training loops

| legacy | framework |
| --- | --- |
| `src/bin/train.rs` loop (AdamW+EMA, warmup, checkpoints, samples) | `train::Trainer` + `Task` |
| `src/bin/llmtrain.rs` loop | not migrated (family 2) |
| `src/bin/k2.rs` loop | `models::k2` + `train::Trainer` (the example is `examples/k2_models.rs`) |
| `prof::` (`FFHQ_PROFILE=1`) | `train::PhaseProfiler` (per-phase) and `prof` (per-op) |

## 3. Doing it in practice

1. **Start at the leaves.** Replace a `Vec<f32>` + length with a `Tensor`; replace one
   hand-written op with the matching `functional` call. The numeric result is the same
   (the functional layer is the same arithmetic, sequential over the contiguous buffer).
2. **Wrap the parameters.** Implement `Module::register` to declare the parameters in a
   stable order; `named_parameters` then gives the names a checkpoint and an optimizer
   need.
3. **Write `forward_var`.** Record the forward into the `Graph` the context hands you;
   the backward comes for free.
4. **Use `Trainer` last.** A `Task` is the model, the batch at `(split, epoch, index)`,
   the forward, the loss and the loss weight. Everything else is the engine's.
5. **Convert the checkpoints** with `checkpoint::legacy::migrate_ffhq_file` once, and
   keep the legacy file.

A worked example of each step: `examples/getting_started.rs` (steps 1–4),
`examples/decoder_block.rs` (writing a `Module`/`Layer`),
`examples/dataset_trainer.rs` (the `Task` + `Trainer`),
`examples/checkpoint_resume.rs` (checkpoint + resume),
`examples/k2_models.rs` (a migrated model family).

## 4. Compatibility rules the migration keeps

* **No legacy signature changed.** `gpu`, `kernels`, `unet`, `llm`, `llm_model`, `jepa`,
  `k2`, `bpe`, `ckpt` keep their public items; `gpu::*` is a re-export of
  `backend::cuda::*`, not a removal.
* **No legacy file format changed.** `FFHQCHK1/2`, `K2D1`, `BPEV1`, `BPEM1`, the flat
  image binary and the token file `TOKD1` are byte-for-byte what they were.
* **No legacy test weakened or removed.** The suite is a superset of what it was.
* **Error types interoperate.** `From<String> for Error` and `From<Error> for String`
  let an old `Result<T, String>` call site sit inside new framework code.

## 5. What to do when the framework has no equivalent

Some legacy behaviour has no framework counterpart yet, and the migration does not
pretend otherwise:

* **device-resident training** — the framework's ops, layers, optimizer and trainer are
  host-only (`docs/CAPABILITIES.md` §6); the GPU training loops are the legacy binaries;
* **convolution layers** — `functional::conv2d` and `functional::group_norm` exist, but
  there is no `nn::layers::Conv2d`; the U-Net keeps its own kernels;
* **f16 / tensor cores / Winograd** — legacy kernel options only (`--no-tc`, `--wino`,
  `FFHQ_F16`, `FFHQ_WINO`);
* **the LLM decoder and the U-Net** — blocked-by-design (§1).

If you need one of these, keep the legacy path for that piece and use the framework for
the rest; the two interoperate through the adapters in §2.
