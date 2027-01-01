# Public API guide

This is the entry point for using `ffhq-diffusion-rs` as a neural-network framework
without reading the source. It describes what is public, how the pieces fit, and the
conventions every part follows. Each layer has its own contract in `docs/*_CONTRACT.md`
with the details (shapes, error cases, numerical rules, limits); this guide is the map
and the shortest path to a working program.

Everything below is **host (CPU)** unless it says otherwise. The GPU path is the legacy
U-Net/LLM code described in `USAGE.md` and `docs/CAPABILITIES.md`.

## 1. Layout

| layer | module | what it is |
| --- | --- | --- |
| L1 | `core` | `Shape`, `Strides`, `DType`, `DeviceKind`, `Error`, `Result` |
| L2 | `tensor` | `Tensor`, `Device`, `DeviceBuf`, `Storage` |
| L3 | `autograd` | `Graph`, `Var`, `Node`, `NodeId`, `Op` |
| L4 | `functional` | validated operations over `Tensor` |
| L5 | `nn` | `Module`, `Parameter`, `Buffer`, traversal, the layer set |
| L6 | `optim` | `AdamW`, `Gradients`, clipping, schedules, EMA |
| L7 | `data` | `Dataset`, `Sample`, `Batch`, `DataLoader`, samplers, provenance |
| L8 | `train` | `Trainer`, `Task`, metrics, callbacks, profiler, errors |
| L9 | `checkpoint` | `Checkpoint`, `StateDict`, load options, `TrainingState`, legacy adapter |
| L9 | `models` | `TinyMlp`, `JepaPredictor`, `Cln0` / `Looped` / `Deep` |
| L9 | `reasoning`, `reasoning_arch`, `scaling` | verified data, the reasoning model, evaluation |
| — | `backend`, `kernels`, `gpu` | the CUDA driver shim, the kernel plan, the PTX kernels |

The legacy implementation (`unet`, `llm`, `llm_model`, `jepa`, `k2`, `bpe`, `diffusion`,
`ckpt`) sits alongside these and is unchanged.

## 2. Build and test

```bash
cargo build                       # debug, no dependencies
cargo test                        # the whole suite
cargo test --test tensor --test autograd --test nn_module     # one or more targets
cargo run --example getting_started                           # a runnable walk-through
cargo doc --no-deps --open        # the rustdoc for every public item
```

The crate has **no dependencies** (`Cargo.toml` has an empty `[dependencies]`): the only
external interface is the NVIDIA driver library, loaded at runtime. Tested toolchain:
see `docs/REPRODUCIBILITY.md`.

## 3. Getting started

The runnable version of this section is `examples/getting_started.rs`
(`cargo run --example getting_started`). It is CPU-only and deterministic.

### 3.1 Device discovery

```rust
use ffhq_diffusion_rs::tensor::Device;

let cpu = Device::cpu();                      // always exists, host memory
assert!(cpu.is_cpu());
match Device::cuda() {                        // needs libcuda.so.1 / nvcuda.dll
    Ok(cuda) => println!("{}", cuda.gpu().map(|g| g.name.as_str()).unwrap_or("?")),
    Err(e)   => println!("no CUDA device: {e}"),   // Error::Device, never a panic
}
```

`Device::cuda()` returns `Err(Error::Device)` when there is no driver — a missing GPU is
a normal, reportable condition, not a crash. `backend::capability::declared()` answers
what the build supports without touching a driver; `backend::capability::capabilities(gpu)`
adds the device properties. See `docs/CAPABILITIES.md`.

### 3.2 Tensor creation

```rust
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::tensor::Tensor;

let x = Tensor::from_vec(Shape::new(vec![4, 2]), vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 0.5])?;
let z = Tensor::zeros_host(Shape::new(vec![3, 3]))?;      // host zeros, no device binding
let g = Tensor::zeros(Shape::new(vec![3, 3]), &cpu)?;     // zeros on a device (borrows it)

assert_eq!(x.shape().dims(), &[4, 2]);
assert_eq!(x.numel(), 8);
assert_eq!(x.dtype(), ffhq_diffusion_rs::core::DType::F32);
let data: &[f32] = x.host_data()?;                        // Err on a device tensor
```

A `Tensor` is a contiguous row-major `f32` buffer plus its shape and strides. It is not
`Clone`: duplicating a buffer is spelled `Tensor::copy()`, so a large copy is visible in
the code that triggers it.

### 3.3 An operation

```rust
use ffhq_diffusion_rs::functional as F;

let a = Tensor::from_vec(Shape::new(vec![2, 2]), vec![1.0, 2.0, 3.0, 4.0])?;
let b = Tensor::from_vec(Shape::new(vec![2, 2]), vec![10.0, 20.0, 30.0, 40.0])?;
let s = F::add(&a, &b)?;                 // [11, 22, 33, 44]
let m = F::matmul(&a, &b)?;              // rank-2 matmul, no broadcasting
let e = F::softmax(&a, 1)?;              // softmax along axis 1
let r = F::reshape(&s, Shape::new(vec![4]))?;
```

Every operation validates rank, shape compatibility, dtype and device **before** doing
any arithmetic and returns `Result<Tensor<'static>>`. There is no implicit broadcasting
and no implicit resize.

### 3.4 A model

```rust
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};

let model = Sequential::new()
    .push(Box::new(Linear::new(LinearConfig::new(2, 8), 7)?))
    .push(Box::new(Silu::new()))
    .push(Box::new(Linear::new(LinearConfig::new(8, 1), 11)?));

for (name, p) in named_parameters(&model)? {
    println!("{name:<14} {:?}", p.shape()?.dims());   // "0.weight", "0.bias", …
}
```

A model is a `Module`: it declares its own parameters, buffers and children in
`Module::register`. `named_parameters` walks the tree depth-first and gives stable names
(`layers.0.attn.q_proj.weight` style). Write your own model by implementing `Module` and
`Layer` — see `examples/decoder_block.rs` for a full decoder block.

### 3.5 Loss, backward, optimizer step

```rust
use ffhq_diffusion_rs::autograd::Graph;
use ffhq_diffusion_rs::nn::module::ForwardCtx;
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients, Optimizer};

let params = named_parameters(&model)?;
let mut optim = AdamW::new(AdamWConfig::new(0.05))?;   // lr

let mut graph = Graph::new();                          // one tape per step
let x = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 2]), xs.clone())?, false);
let out = model.forward_var(&mut ForwardCtx::new(&mut graph), &x)?;
let target = graph.leaf(Tensor::from_vec(Shape::new(vec![4, 1]), ys.clone())?, false);
let neg  = graph.mul_scalar(&target, -1.0)?;
let diff = graph.add(&out, &neg)?;
let sq   = graph.mul(&diff, &diff)?;
let loss = graph.mean(&sq)?;                           // a rank-0 scalar
let value = loss.host_data()?[0];

graph.backward(&loss)?;                                // reverse-mode, releases intermediates
let grads = Gradients::from_graph(&graph, &params)?;   // one named gradient per parameter
let report = optim.step(&params, &grads)?;             // AdamW update in place
```

The order is fixed and matters: a fresh `Graph` per step, `backward` once, then collect
gradients, then step. `Optimizer::step_scheduled(&params, &grads, &schedule)` sets the
learning rate from an `LrSchedule` (indexed by the optimizer's own step counter) and
then steps — a resumed run needs no scheduler state.

For a whole training loop, use `Trainer` (`train`): it owns the loop, the mode
switches, gradient accumulation, clipping, validation, metrics, callbacks and early
stopping, and you supply only a `Task`. See `examples/dataset_trainer.rs`.

### 3.6 Checkpoint

```rust
use ffhq_diffusion_rs::checkpoint::{Checkpoint, LoadOptions};

let mut ck = Checkpoint::from_module(&model)?;         // every parameter and buffer
ck.set_config("hidden", "8");
ck.set_metadata("run.seed", "7");
ck.write_to("run.chk")?;                               // atomic: tmp file + rename

let back = Checkpoint::read_from("run.chk")?;
let fresh = /* build the same model again */;
let report = back.load_state_into(&fresh, &LoadOptions::strict())?;
assert!(report.is_complete());
```

`LoadOptions::strict()` refuses missing and unexpected keys; `LoadOptions::partial()`
loads what matches. `TrainingState` carries the scalars a resume needs (epoch, global
step, optimizer step and lr, RNG state, data cursor, seed, schedule descriptor). See
`examples/checkpoint_resume.rs` and `docs/CHECKPOINT_FORMAT.md`.

## 4. Shape and layout conventions

* **Row-major, contiguous, f32.** `strides == shape.contiguous_strides()` for every
  tensor the framework builds. A non-contiguous tensor is not constructible; `permute` /
  `transpose` return a new contiguous tensor.
* **Rank is explicit.** There is no "batch dimension" magic: a batch of 4 two-feature
  rows is `[4, 2]`. Reductions take an explicit `axes` slice and a `keepdim` flag.
* **No implicit broadcasting.** Shapes must match exactly where an op is elementwise;
  `F::broadcast_to` is the explicit way to make them match.
* **Named layouts.** The backend names five layouts (`backend::capability::Layout`):
  `Nchw` `[n,c,h,w]`, `Nhwc` `[n,h,w,c]`, `Bhnd` `[n*heads,m,n]`, `RowMajor` `[rows,cols]`
  and `Col` (im2col). A functional op states which one it takes in its doc comment.
* **Error over truncation.** A shape that does not fit is `Error::Shape`; an index out
  of range is `Error::Shape`; a dtype or device the op cannot serve is
  `Error::Unsupported` or `Error::Dtype`. Nothing is silently resized, broadcast or
  downloaded.

## 5. Error handling

Every fallible boundary returns `core::error::Result<T> = std::result::Result<T, Error>`.

| variant | `kind()` | raised when |
| --- | --- | --- |
| `Shape(String)` | `shape` | malformed shape, mismatched element count, out-of-range dim/index, overflow |
| `Dtype(String)` | `dtype` | a dtype this build does not support |
| `Device(String)` | `device` | device mismatch, cross-context op, no driver, unsafe transfer |
| `Backend { code, msg }` | `backend` | a CUDA driver call failed; `code` is the numeric `CUresult` |
| `Io(String)` | `io` | a host file operation failed |
| `Format(String)` | `format` | a serialized artifact (checkpoint, dataset file) could not be parsed |
| `Autograd(String)` | `autograd` | a gradient was asked for where the graph cannot provide it |
| `State(String)` | `state` | a module's declared state is invalid (duplicate/dotted name, borrowed tensor) |
| `Unsupported(String)` | `unsupported` | the operation is not implemented for this dtype/device combination |
| `Other(String)` | `other` | anything else, including converted legacy `String` errors |

Branch on `err.kind()` rather than on the message text; the messages are for humans and
are not a stable interface. `From<String>` and `From<Error> for String` keep the legacy
`Result<T, String>` signatures interoperable, so an old call site can still be used
from framework code.

The training engine classifies its own failures: `train::TrainError` carries a
`TrainPhase` and a `TrainFailureKind` (`task`, `optimizer`, `non-finite`, `out-of-memory`,
…), and `train::is_out_of_memory(&err)` recognises the driver's OOM code.

## 6. Devices and capabilities

Two device kinds exist: `Cpu` and `Cuda`. `tensor::Tensor` can hold either, and moving
between them is always explicit (`to_device`, `to_host`, `DeviceBuf::upload`,
`DeviceBuf::download`, `copy_from`). The framework's operations, layers, autograd tape
and optimizers run on **host** tensors; the device path covers the first slice only
(`add`, `mul_scalar`, `silu`, `matmul`, `transpose`, `reshape`, `contiguous` through
`device_ops`), and a device tensor handed to any other functional op is
`Error::Unsupported` naming the op, never an implicit download. The rest of the CUDA
compute path is the legacy U-Net / LLM code over `kernels::*`.

The full table — dtypes, layouts, ops, device properties, and the list of things that
are **not** supported — is `docs/CAPABILITIES.md`. `cargo run --example getting_started`
prints the declared capabilities of the build it was compiled from.

## 7. Module reference

### `core`
`Shape` (`new`, `dims`, `rank`, `numel`, `contiguous_strides`), `Strides`, `DType`
(`F32`), `DeviceKind` (`Cpu`, `Cuda`), `Error`, `Result`.

### `tensor`
`Tensor` (`from_vec`, `from_slice`, `zeros`, `zeros_host`, `shape`, `strides`, `dtype`,
`numel`, `rank`, `device_kind`, `is_host`, `host_data`, `host_data_mut`, `copy`,
`to_host`, `to_device`, `upload`, `copy_from`, `from_device_buf`, `from_gpu_buffer`,
`to_gpu_buffer`), `Device` (`cpu`, `cuda`, `kind`, `is_cpu`, `is_cuda`, `gpu`, `alloc`,
`alloc_zeros`, `synchronize`), `DeviceBuf` (`len`, `upload`, `download`, `copy_from`),
`Storage`.

### `autograd`
`Graph` (`new`, `leaf`, `leaf_tagged`, `detach`, `add`, `mul`, `matmul`, `sum`, `mean`,
`reshape`, `relu`, `silu`, `mul_scalar`, `permute`, `bmm`, `softmax`, `mask`, `add_bias`,
`gather`, `rms_norm`, `layer_norm`, `rope`, `backward`, `backward_with_grad`, `grad`,
`len`, `has_backwarded`), `Var` (`host_data`, `shape`, `numel`, `node`, `requires_grad`),
`Node`, `NodeId`, `Op`, `Saved`.

### `functional`
`add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `neg`, `exp`, `ln`, `sqrt`, `abs`,
`relu`, `sigmoid`, `tanh`, `silu`, `add_scalar`, `mul_scalar`; `sum`, `mean`, `max`,
`min`, `sum_all`, `mean_all`; `matmul`, `bmm`; `reshape`, `transpose`, `permute`,
`contiguous`, `broadcast_to`, `squeeze`, `unsqueeze`, `cat`, `narrow`; `softmax`,
`log_softmax`, `logsumexp`, `softmax_backward`; `cross_entropy`, `cross_entropy_grad`,
`mse_loss`, `mse_loss_grad`, `bce_with_logits`, `bce_with_logits_grad`, `cosine_loss`,
`cosine_loss_grad`; `rms_norm`, `layer_norm`, `group_norm`; `embedding`, `embedding_grad`,
`one_hot`; `attention_scores`, `causal_mask`, `apply_mask`, `scaled_dot_product_attention`;
`conv2d`, `upsample_nearest2x`, `nchw_to_nhwc`, `nhwc_to_nchw`.

### `nn`
`Module` (`module_type`, `mode_cell`, `register`, `set_mode`, `mode`), `Registrar`
(`submodule`, `parameter`, `buffer`), `Mode` (`Train`, `Eval`), `ModeCell`, `Forward`,
`ForwardCtx::new(&mut graph)`, `Parameter` (`new`, `frozen`, `shape`, `numel`, `data`,
`copy_from_slice`, `copy_from`, `tensor`, `as_graph_leaf`, `requires_grad`), `Buffer`,
traversal: `named_state`, `named_parameters`, `named_buffers`, `named_modules`,
`tied_parameters`, `set_mode`, `validate`, `load_state`.

Layers (`nn::layers`): `Linear`/`LinearConfig`, `Embedding`/`EmbeddingConfig`,
`RmsNorm`/`RmsNormConfig`, `LayerNorm`/`LayerNormConfig`, `Silu`, `SwiGlu`, `Rope`/`RopeConfig`,
`MultiHeadAttention`/`AttentionConfig`, `Residual<M>`, `Sequential`, and the object-safe
`Layer` trait (`forward_var`, `as_module`).

### `optim`
`Gradients` (`new`, `from_graph`, `add`, `accumulate`, `zero`, `clear`, `get`, `contains`,
`len`, `numel`, `iter`, `non_finite`, `all_finite`), `AdamW` / `AdamWConfig`
(`new(lr)`, `beta1`, `beta2`, `eps`, `weight_decay`, `missing_grad`, `non_finite`),
`AdamWState`, `AdamWSlot`, `StepReport`, the `Optimizer` trait, `clip_grad_norm`,
`global_norm`, `ClipReport`, `LrSchedule` with `ConstantLr`, `LinearWarmup`,
`CosineDecay`, `WarmupCosine`, and `Ema`.

### `data`
`Dataset`, `Sample`, `Split` (`Train`, `Validation`, `Test`), `Input`, `Target`
(`class`, regression, token), `TaskKind`, `Sampler` with `Sequential` and `Shuffled`,
`SplitMix64`, `epoch_seed`, `Batch`, `LoaderConfig`, `DataLoader`
(`next_batch`, `iter_epoch`, `seek`, `set_epoch`, `provenance`), `DataProvenance`,
`SplitPlan`, and the adapters `FfhqImageDataset`, `K2GraphDataset`, `TokenSequenceDataset`.

### `train`
`Trainer` (`new`, `with_callback`, `run`, `state`, `restore_state`), `TrainerConfig`
(`new(epochs, seed)`, `with_grad_accum`, `with_clip`, `with_validate_every`,
`with_log_every`, `with_max_steps`, `with_early_stop`, `with_progress`, `with_profile`),
`Task`, `MetricSample`, `MetricAccumulator`, `MetricMode`, `Callback` with
`HistoryCallback`, `PhaseProfiler`, `TrainReport`, `EpochRecord`, `ValidationRecord`,
`TrainerState`, `StopReason`, `TrainError` / `TrainFailureKind` / `TrainPhase`,
`is_out_of_memory`.

### `checkpoint`
`Checkpoint` (`new`, `from_module`, `write_to`, `read_from`, `to_bytes`, `from_bytes`,
`set_config`, `set_metadata`, `load_state_into`, `state_dict`), `StateDict`, `TensorEntry`,
`LoadOptions` (`strict`, `partial`, `with_device_map`), `LoadReport`, `DeviceMap`,
`load_state_dict`, `load_state_dict_partial`, `TrainingState`, and the legacy adapter
`checkpoint::legacy::{is_legacy_ffhq, parse_ffhq, to_checkpoint, from_checkpoint,
migrate_ffhq_file}`.

### `models`
`MlpConfig`, `TinyMlp`; `JepaPredictorConfig`, `JepaPredictor`; `models::k2::{Cln0,
Cln0Config, Looped, LoopedConfig, Deep, DeepConfig, K2GraphInput, GraphEncoder}`.

### `reasoning` / `reasoning_arch` / `scaling`
`reasoning::{schema, oracle, generators, corpus, split, leakage, curriculum, dataset}`;
`reasoning_arch::{ArchConfig, Preset, ReasoningNet, ReasoningTask, examples_from_records,
evaluate, run_variant, run_ablation, estimate, measure_forward_millis}`;
`scaling::{volume, metrics, sweep, stats, report, hardware}`.

## 8. Examples

| example | what it shows | hardware |
| --- | --- | --- |
| `getting_started` | device discovery, tensors, an op, a model, loss, backward, an optimizer step, capability print | CPU only |
| `tiny_mlp` | a whole training step with `TinyMlp`, plus a checkpoint round trip | CPU only |
| `decoder_block` | writing your own `Module`/`Layer`: causal attention + RoPE + SwiGLU block, forward/backward/step | CPU only |
| `dataset_trainer` | `Dataset` → `DataLoader` → `Task` → `Trainer` with metrics and validation | CPU only |
| `checkpoint_resume` | save model + optimizer + `TrainingState`, restore, resume, and prove the resume matches | CPU only |
| `math_task` | the F13 arithmetic generator and exact oracle, encoded and trained, scored by exact match | CPU only |
| `graph_reasoning` | the K2 graph generator and BFS oracle, encoded and trained on reachability | CPU only |
| `k2_models` | `Cln0` / `Looped` / `Deep` forward, BCE training step, checkpoint | CPU only |
| `reasoning_arch` | the F14 experiment: baseline vs hybrid, ablation suite, checkpoint | CPU only |
| `scaling_report` | the F15 evaluation and scaling report | CPU only |
| `jepa_predictor` | the JEPA predictor MLP on the framework | CPU only |

No example needs a GPU. The GPU checks are the legacy binaries and the `#[ignore]`
benchmarks in `tests/bench.rs`; the commands are in `USAGE.md`.

## 9. Contracts

| document | module |
| --- | --- |
| `docs/TENSOR_CONTRACT.md` | `core`, `tensor` |
| `docs/AUTOGRAD_CONTRACT.md` | `autograd` |
| `docs/FUNCTIONAL_CONTRACT.md` | `functional` |
| `docs/MODULE_CONTRACT.md` | `nn` |
| `docs/LAYERS_CONTRACT.md` | `nn::layers` |
| `docs/OPTIM_CONTRACT.md` | `optim` |
| `docs/DATA_CONTRACT.md` | `data` |
| `docs/TRAIN_CONTRACT.md` | `train` |
| `docs/CHECKPOINT_FORMAT.md` | `checkpoint` |
| `docs/MODELS_CONTRACT.md` | `models` |
| `docs/REASONING_DATA_CONTRACT.md` | `reasoning` |
| `docs/REASONING_ARCH_CONTRACT.md` | `reasoning_arch` |
| `docs/SCALING_CONTRACT.md` | `scaling` |
| `docs/BACKEND_CONTRACT.md` | `backend`, `kernels`, `gpu` |
| `docs/CAPABILITIES.md` | what runs where, and what does not run at all |
| `docs/MIGRATION_GUIDE.md` | legacy call sites → framework |
| `docs/PERFORMANCE_GUIDE.md` | transfers, sync, memory, profiling |
| `docs/REPRODUCIBILITY.md` | seeds, determinism, resume, toolchain |
