# FRAMEWORK_ARCHITECTURE — F01 architecture boundaries and migration plan

Task: `F01_ARCHITECTURE_BOUNDARIES.md` (MicroMind framework refactor programme).
Repository: `alphamax7/ffhq-diffusion-rs`, branch `main`.
Design-only task: no Rust source, test, Cargo, PTX, `k2/` artifact or `research/` file is
modified by this task. Companion ADRs live in `docs/adr/`.

Inputs: `FRAMEWORK_AUDIT.md` (F00, 389 lines, commit `9f4a035`), the tree at the F01 base
commit, and `research/framework/{README.md,QUALITY_GATE.md,PROGRESS.md}`.

Labels, as in F00:

- **[V]** verified source fact — read in the tree at the F01 base commit.
- **[H]** historical documentation — stated in `README.md`, `FINDINGS.md`, `AUDIT.md`.
- **[I]** inference from [V] facts.
- **[X]** not executed here.

Environment note [X]: the scheduled sandbox has no Rust toolchain (`cargo`/`rustc` absent,
`static.rust-lang.org` not allowlisted). F01 requires no build or test; all statements about
existing code are source reads, and the commands to run later are listed in §10.4.

---

## 1. What this document fixes

F00 established the facts: bare `Vec<f32>` host tensors with shapes passed as separate
`usize` arguments, one device type `Buffer { cuda: Rc<Cuda>, ptr, len }`
(`src/gpu.rs:366`), hand-written backward per model (no autograd engine), six independent
parameter-traversal orders in `unet.rs` plus four in `llm_model.rs`, three coexisting
kernel-dispatch mechanisms (`AtomicU8` `DB_MODE`/`F16_MODE`/`WINO_MODE` at
`src/unet.rs:812/833/852` and the `OnceLock<RwLock<Option<KernelPlan>>>` at `src/unet.rs:925`),
`Result<T, String>` errors, f32 only, single CUDA context on device 0, no streams.

F01 converts those facts into binding rules for F02–F17:

1. the layer/module tree and one-way dependency rules (§3, §4);
2. the backend boundary that keeps CUDA FFI and PTX private and selects CPU/CUDA execution
   without global hidden switches (§5);
3. the device/context ownership and thread-safety model (§6);
4. the error model (§7);
5. the tensor contract every later layer may assume (§8);
6. compatibility rules, adapters and the deprecation policy (§9);
7. the migration order, per-step gates and coexistence with old APIs (§10);
8. invariants (§11) and explicit non-goals (§12).

Where this document and a later task file disagree on a detail, the later task file wins
and this document is corrected in the same change. Where this document and
`research/framework/PROGRESS.md` disagree on *what* to do, `PROGRESS.md` wins.

---

## 2. Design constraints inherited from the actual backend

Every proposal below must survive these verified limits [V, F00 §3–§4]:

| limit | consequence for the design |
| --- | --- |
| one CUDA context per process, device 0 only, `Rc`/`RefCell` → `!Send`/`!Sync` | one `Device` value per process; no `Device` registry, no per-thread contexts, no `Send` promises |
| device buffers are flat f32 (`Buffer.len` in floats, no shape) | `Tensor` metadata lives on the host side; the backend only ever sees `(ptr, len_floats)` |
| no streams, no events, no graphs; implicit sync on download | every op is synchronous from the caller's view; no stream argument in any API |
| f32 only (f16 conv PTX still takes f32 buffers and accumulates f32) | `DType` exists as an enum with exactly one variant `F32`; ops reject others with a typed error rather than pretending |
| PTX is loaded by string (`include_str!`), modules/functions cached per process | kernel registry keys on `(ptx_ptr, ptx_len, entry)`; nothing reloads PTX at runtime |
| allocation pool keyed by exact float length, 192 M-float cap | tensor allocation goes through the pool; no custom allocators, no memory-plan API |
| `Buffer` holds `Rc<Cuda>` and can outlive `Gpu` | F02 must replace this with context-owned lifetimes (§6) |
| zero crate dependencies (`Cargo.toml` `[dependencies]` empty) | the framework adds no dependency; std only |

---

## 3. Target module tree

One crate, internal modules — not a Cargo workspace (ADR-0001). Existing modules
(`unet`, `llm_model`, `jepa`, `k2`, `bpe`, `ckpt`, `data`, `diffusion`, `cli`, `prof`,
`progress`) keep their paths and are gradually re-implemented on top of the new layers.

```
src/
  lib.rs                     crate root; keeps today's `pub mod` list + adds new modules

  core/                      L1 — no dependencies on any other src module
    error.rs                 `Error`, `Result<T>`
    dtype.rs                 `DType` (F32)
    shape.rs                 `Shape`, `Strides`, shape/stride validation helpers
    device.rs                `DeviceKind` (Cpu | Cuda) only — see the F02 correction below

  backend/                   L2 — may use core only; the ONLY place with `unsafe` FFI
    mod.rs                   `Backend` trait (op-level, see §5.3)
    cuda/
      ffi.rs                 moved from src/gpu.rs: loader, Cuda table, cu* calls
      buffer.rs              device allocation, pool, copies
      module.rs              PTX module/function cache
      device.rs              `CudaDevice` implementing `Device`/`Backend`
    cpu/
      mod.rs                 scalar reference kernels (f32, row-major)
    registry.rs              KernelId -> (ptx: &'static str, entry: &str, Function handle)
    plan.rs                  `KernelPlan` value type + per-op dispatch choice (no statics)

  tensor/                    L3 — storage + metadata; depends on core, backend
    mod.rs                   `Tensor`, `TensorView`
    storage.rs               `Storage { Host(Vec<f32>) | Dev(DeviceBuf) }`
    device.rs                `Device` (owns the context), `DeviceBuf<'d>` (borrows it) — F02
    ops_index.rs             small shape/index helpers (broadcast, contiguous check)

  functional/                L4 — pure ops over `Tensor`; depends on core, tensor, backend
    elementwise.rs  matmul.rs  conv.rs  norm.rs  attn.rs  softmax.rs
    loss.rs  embed.rs  reduce.rs  shape.rs (reshape/transpose/permute/contiguous
                                           + the shape-contract table)

  autograd/                  L5 — depends on core, tensor, functional
    graph.rs                 `Node`, `Edge`, tape
    engine.rs                topological backward, grad accumulation, `no_grad` scope value

  nn/                        L6 — depends on core, tensor, autograd, functional
    module.rs                `Module` trait, `Parameter`, named-state traversal
    param.rs                 `ParamId`, `StateDict` keys
    layers/                  linear, conv2d, groupnorm, rmsnorm, attention, swiglu, embedding

  optim/                     L7 — depends on core, tensor, nn
    adamw.rs  sched.rs  clip.rs  ema.rs

  data/                      L7' — depends on core, tensor (see the F08 note: the digest
    dataset.rs  sampler.rs  batch.rs  dataloader.rs  provenance.rs    uses k2::sha256, and
    token.rs  structured.rs  k2_adapters.rs  ffhq_adapter.rs         the K2 adapter k2::data)

  train/                     L9 — depends on core, tensor, autograd, nn, optim, data, progress
    config.rs  task.rs  engine.rs  metrics.rs  callback.rs  profiler.rs  error.rs

  reasoning/                 L7'' — depends on core, data, itself (F13)
    schema.rs  rational.rs  oracle.rs  split.rs  leakage.rs  curriculum.rs
    corpus.rs  dataset.rs  generators/{mod,arithmetic,linear_eq}.rs

  reasoning_arch/            L9'' — depends on core, tensor, autograd, nn, optim, train,
    config.rs  encoding.rs  model.rs  task.rs  eval.rs  ablation.rs   data, reasoning, itself (F14)

  scaling/                   L9'' — depends on core, tensor, autograd, nn, optim, train, data,
    hardware.rs  volume.rs  metrics.rs  stats.rs  sweep.rs  report.rs  reasoning, reasoning_arch,
                                                                       the gpu shim (capability
                                                                       detection), itself (F15)

  checkpoint/                L8 — depends on core, tensor, nn
    format.rs (versioned envelope)  adapters/{ffhqchk2,llmckpt3,k2w1}.rs

  models/                    L9 — depends on nn, functional, autograd, optim(no), train(no)
    unet.rs  llm.rs  jepa.rs  k2/{cln0,looped,deep}.rs

  apps/  (src/bin/*.rs)      L10 — depends on everything public; no logic that belongs in a lib
```

### 3.1 Dependency rule (the single hard rule)

Edges point only downward in the layer number; same-layer edges are allowed only where
listed here:

```
L1 core
L2 backend      -> core
L3 tensor       -> core, backend
L4 functional   -> core, tensor, backend (raw launches only)
L5 autograd     -> core, tensor, functional
L6 nn           -> core, tensor, autograd, functional
L7 optim        -> core, tensor, nn
L7 data         -> core, tensor
L8 train        -> core, tensor, nn, optim, data, checkpoint
L8 checkpoint   -> core, tensor, nn
L9 models       -> core, tensor, autograd, functional, nn, optim(no), checkpoint(no)
L10 apps        -> any public module
```

**F02 correction.** The tree above originally placed `Device` in `core/device.rs` while
this section forbids `core` from importing anything else; `Device` owns the CUDA context
through the grandfathered `crate::gpu` shim, so it cannot live in `core`. As built in
F02: `core::device` holds `DeviceKind` only, and `Device` / `DeviceBuf<'d>` live in
`tensor::device` (layer L3, which may use `core` and `gpu`). `tensor` is allowed to reach
`crate::gpu` — the backend shim — until F11 moves those types into `backend::cuda`; the
rule below is enforced for `core` (std only) and `tensor` (core + gpu) by
`tests/architecture.rs`. The F02 tensor invariants are written down in
`docs/TENSOR_CONTRACT.md`.

**F03 note.** The autograd layer is built as `autograd/{graph,ops,engine}` (rather than
`autograd/{graph,engine}`): `graph.rs` holds the tape and the recording API
(`Op`/`Node`/`Saved`/`Var`/`Graph`), `ops.rs` the pure host forward/VJP maths and
`engine.rs` the topological backward. The `no_grad` sketch in §4.5 is **not**
implemented as a scoped global flag: the explicit `Graph` is the recording context, so
"do not record" is spelled `Tensor` or `Graph::detach`; there is no thread-local or
process-global grad mode. F03's differentiable ops are **host only** — a `Var` holds a
`Tensor<'static>` and no device kernel exists yet, so device-resident autograd and CPU vs
CUDA parity wait for F05 (functional ops) and F11 (backend split). `autograd` imports
`core` and `tensor` only; the rule is enforced by `tests/autograd.rs` (the F02
`tests/architecture.rs` file is left unchanged). Details: `docs/AUTOGRAD_CONTRACT.md`.

**F04 note.** The `nn` layer is built as `nn/{module,param,traverse}`: `param.rs` holds
`Parameter` and `Buffer`, `module.rs` the `Module` trait, the `Registrar` callback,
`Mode`/`ModeCell` and the separate `Forward` trait with `ForwardCtx`, and `traverse.rs`
the named traversal (`named_state`, `named_parameters`, `named_buffers`, `named_modules`,
`tied_parameters`, `validate`, `validate_unique_parameters`, `set_mode`, `load_state`).
Rust has no field reflection, so a module declares its own state and children explicitly
in `Module::register(&'a self, &mut Registrar<'a>)` — there is no registry, no `static`
and no `Any`. `Module` stays object safe (`&dyn Module` is what traversal walks), which
is why `forward` is a separate trait: associated `Input`/`Output` types would make
`dyn Module` impossible. State is host-only like F03's autograd, a `Parameter`/`Buffer`
is an `Rc` handle over a `RefCell<Tensor<'static>>` (mutation through `&self`, tied
weights by handle clone), and `Mode` is a `Cell<Mode>` per module so `set_mode` can walk
the tree with shared references. `nn` imports `core`, `tensor` and `autograd` only; the
rule is enforced by `tests/nn_module.rs::nn_layer_source_rules`. `core::Error` gains the
additive variant `Error::State(String)`. Details: `docs/MODULE_CONTRACT.md`.

**F05 note.** The functional layer is built as `functional/{elementwise,reduce,matmul,
shape,softmax,loss,norm,embed,attn,conv}` — the families of §4.4 plus an explicit
`reduce.rs` for the axis reductions, which the §4.4 sketch had folded into `shape.rs`.
The shape-contract table lives in the module docs of `functional/shape.rs` and is
machine-checked (`tests/functional.rs::shape_contract_table_covers_the_public_api`).
There is **one** implementation per op and one dispatch point, `functional::host_data`:
a host tensor runs the CPU reference path, a device tensor is `Error::Unsupported`
("host tensors only, no implicit download"). F05 therefore adds no CUDA dispatch and no
second formula — the CUDA path for these ops, reusing the PTX launchers behind
`crate::kernels`, belongs to F11/F12; the legacy `kernels::*` and `llm::*` wrappers are
untouched. `functional` imports `core`, `tensor` and itself only (source-text check in
`tests/functional.rs::functional_layer_source_rules`). The §4.4 sketch also assumed
F03's forward half would move here; it did not, because the F03 source rule
(`tests/autograd.rs`) allows `core`, `tensor`, `autograd` only — instead
`tests/functional.rs::functional_matches_the_f03_autograd_kernels_bit_for_bit` pins
bit-identical results for the shared ops (`add`, `mul`, `relu`, `silu`, `matmul`,
`sum_all`, `mean_all`). Details: `docs/FUNCTIONAL_CONTRACT.md`.

**F06 note.** The layer set is `nn/layers/{linear,embedding,norm,activation,rope,
attention,residual,container}` — the §4.5 list minus `Conv2d` and `GroupNorm`, which no
layer of this set uses (they stay in `functional`, where the diffusion path reads them).
A layer is a `Module` plus a `Layer` trait whose `forward_var(&mut ForwardCtx, &Var) ->
Result<Var>` is object safe, so `Sequential` can hold a heterogeneous `Vec<Box<dyn
Layer>>`; a blanket impl gives every `Layer` the F04 `Forward` impl with `Input = Var`,
`Output = Var`. `Layer::as_module` exists because trait upcasting is not stable on this
toolchain. F06 also had to **extend the F03 tape with ten ops** (`mul_scalar`, `permute`,
`bmm`, `softmax`, `mask`, `add_bias`, `gather`, `rms_norm`, `layer_norm`, `rope`) —
F03's eight cannot express a softmax, a normalisation or a gather, and the L6 source rule
forbids `nn` from reaching `functional`. The new ops live in `autograd/{ops,graph,
engine}.rs` under the same rules as the F03 set, and `Saved` gained `Norm`, `Meta` and
`Scalar`. `Rope`'s cos/sin tables and the attention causal mask are `Buffer`s (state, not
parameters). No production model is touched. Details: `docs/LAYERS_CONTRACT.md` and
`docs/AUTOGRAD_CONTRACT.md` §10.

**F07 note.** The layer is `optim/{mod,grad,adamw,clip,sched,ema}`: a named `Gradients`
buffer, `AdamW`, `global_norm`/`clip_grad_norm`, four `LrSchedule`s and an `Ema`. F03's
leaves are owned by the graph, so a gradient could not find its parameter: F07 added an
**opaque leaf tag** (`Graph::leaf_tagged`, `Node::tag`, `Graph::grad_at`) and
`Parameter::as_graph_leaf` now tags its leaf with `Parameter::id()`;
`Gradients::from_graph` sums the gradients of every leaf of a parameter. That is the only
autograd change and it is additive — `Graph::leaf` is unchanged. Every update is a host
loop: no framework parameter is a device tensor yet, so there is no device path and no
CPU-vs-CUDA parity claim; the legacy device kernels and every binary stay untouched.
Details: `docs/OPTIM_CONTRACT.md`.

**F08 note.** The layer is `data/{dataset,sampler,batch,dataloader,provenance,token,
structured,k2_adapters,ffhq_adapter}` under the **existing** `src/data.rs` module root
(the legacy `FFHQ64B\0` reader keeps its path and its behaviour; it gains only the
`pub mod` declarations). One trait, `data::dataset::Dataset` (`len`, `get(&self)`,
`identity`, `split`), serves an in-memory structured dataset, a token-sequence dataset
(memory or file-backed `TOKD1` streaming) and both on-disk adapters. `Target` is a typed
enum (`Class`, `NextToken`, `Regression`, `Structured`) so the task semantics survive the
dataset boundary; `DataLoader` batches with `drop_last` and a resumable cursor, never
reads the whole dataset, and refuses a cross-split or misaligned sample. Reproducibility
is a `DataProvenance` value (identity/hash, split, sampler seed, epoch, cursor,
preprocessing, generator version) with a canonical text form, plus a disjoint `SplitPlan`.
Two additive edges beyond the L7' rule `core, tensor`: `crate::k2::sha256` (the crate's
single SHA-256, a pure host utility, used for the streaming digest) and, in
`k2_adapters.rs` only, `crate::k2::{graph,data}` — so the `K2D1` byte format keeps one
implementation, as §3.2 intends. No prefetch is implemented (single-threaded, no
measurement to justify it); no CUDA symbol, no `unsafe`, no global state. Details:
`docs/DATA_CONTRACT.md`.

**F09 note.** The layer is `train/{mod,config,task,engine,metrics,callback,profiler,error}`
under the **existing** `src/lib.rs` module list (one added `pub mod train;` line and one
doc bullet — no other file outside `src/train/` changed). The split the task asks for is
`Task` (batch preparation, model forward, loss, loss weight, metrics) versus `Trainer`
(the loop, the order forward → loss → backward → clip → step → zero-grad, gradient
accumulation, clipping, mode transitions, counters, validation, weighted aggregation,
logging, callbacks, early stopping, profiling and the failure policy). The gradient
buffer is a field of the trainer: no global, no thread-local, no `static` item (checked by
a source-text test). Validation is `Mode::Eval` on a fresh graph per batch with **no
backward** and an explicit `Graph::has_backwarded()` guard — F03 has no `no_grad` flag by
design, so that is what "without gradient recording" means here and it is measured (a run
with validation and a run without end with identical weights and step counts). Metrics are
sample/token-weighted (`MetricAccumulator`, `f64` sums), the epoch loss included.
`TrainerState { epoch, global_step, best, epochs_without_improvement }` is the resume
unit: a resumed run reproduces the uninterrupted one bit-for-bit. Failures are classified
(`TrainError::Failure` with kind/epoch/step/phase) for a non-finite loss or gradient, an
out-of-memory allocation and a task contract violation; the failing step is never applied.
The profiler is opt-in and never synchronizes a device. The legacy trainers
(`src/bin/train.rs`, `llmtrain.rs`, `k2.rs`) and the legacy `prof` table are untouched —
moving them is F12. Details: `docs/TRAIN_CONTRACT.md`.

**F13 note.** The layer is `reasoning/{mod,schema,rational,oracle,split,leakage,curriculum,
corpus,dataset}` under the **existing** `src/lib.rs` module list (one added
`pub mod reasoning;` line and one doc bullet — no other file outside `src/reasoning/`
changed except the new test file and the new contract document). It depends on `core`,
`data` and itself only; the source-text check is
`tests/reasoning_data.rs::reasoning_layer_source_rules`. The record schema is the F13
list (`id`, `domain`, `skills`, `difficulty`, `template`, `split`, canonical `problem`,
separate `surface`, typed `target`, optional `trace`, `generator`, `seed`, verification
status) and the verification status is a **private field**: the only constructor,
`ReasoningRecord::verified`, recomputes the answer with the oracle and refuses on a
disagreement, so no model-generated answer can enter a corpus. Two oracles exist (checked
integer arithmetic evaluated from the canonical *text*; exact rational linear equations
solved and then substituted back) and two generators (`arith-expr` with four templates,
`lin-eq` with three), each deterministic from a `SplitMix64` seed and deduplicated by
canonical form. Evaluation isolation is a property of the `SplitProfile`: the three
profiles have distinct seeds, **pairwise disjoint** template sets covering all seven
templates, and the test profile holds out an operator (`/`), a wider value range and a
deeper composition; `leakage::check_isolation` re-checks an actual corpus and reports
instead of repairing. `ReasoningDataset` implements the F08 `Dataset` trait unchanged and
re-verifies every record in its constructor. The token input is the canonical text's
bytes widened to `u32` — an encoding, not a tokenizer. Details:
`docs/REASONING_DATA_CONTRACT.md` (including §7, the oracle limits).

**F14 note.** The layer is `reasoning_arch/{mod,config,encoding,model,task,eval,ablation}`
(one `pub mod reasoning_arch;` line and one doc bullet added to `src/lib.rs`; no other
file outside `src/reasoning_arch/` changed except the new test file, the new example,
the new contract document and this note). It is the application layer of the reasoning
programme: it imports `core`, `tensor`, `autograd`, `nn`, `optim`, `train`, `data`,
`reasoning` and itself, and the source-text check is
`tests/reasoning_arch.rs::reasoning_arch_source_rules`. `ReasoningNet` is one model
built from an `ArchConfig`: byte encoder, optional causal attention block, optional
recurrent refinement cell (`h ← h + W2·silu(W1·h)`, `recurrence_steps` times), optional
working memory (`memory_slots × d` state with an explicit read — attention over the
slots — and write — gated outer-product update — inside every step), a confidence early
exit (`halt_threshold`, inference-time only, reported as `steps_used`), and a structured
answer head (`answer_slots × answer_classes`, shared or one per domain). The ablation
suite is the same code with one config field changed: baseline, attention, recurrence,
memory, per_domain_heads, hybrid, hybrid_early_exit, each trained by the F09 trainer on
the F13 data with the same seed, at matched steps and at matched compute. Config
presets (`small`, `medium`) and a resource estimator (exact parameter count, closed-form
MAC and activation estimates) are in `config.rs`; the measured forward cost is
`eval::measure_forward_millis`. Only arithmetic and algebra have F13 data, so only
those two have a head — no logic task, no graph benchmark and no claim of general
intelligence. Details and the measured numbers: `docs/REASONING_ARCH_CONTRACT.md`.

**F15 note.** The layer is `scaling/{mod,hardware,volume,metrics,stats,sweep,report}` (one
`pub mod scaling;` line and one doc bullet added to `src/lib.rs`; the only other source
change is one new `ArchConfig` field, `attention_blocks`, plus its use in
`reasoning_arch/model.rs` — see below). It is the evaluation and scaling instrument of the
reasoning programme and it trains nothing new: it uses the F14 model, the F14 task and the
F09 trainer. `hardware` detects the host at runtime (CPU threads, host memory, CUDA device
or the driver's own message, peak GPU memory = `None` with a reason) and derives safe
batch/sequence defaults from the **detected** memory, never from a VRAM constant.
`volume` is the staged dataset ladder (8/16/32/64 problems per template, nested stages),
its measured statistics (unique canonical problems, template families, domain balance,
difficulty histogram, generator rejection counters, isolation and contamination) and the
frozen benchmark suite (the F13 test split at 24 per template, fingerprint recorded).
`metrics` is the extended evaluation: exact match, slot accuracy, calibration (ECE and
Brier), permutation consistency, the paraphrase count, per-domain/per-template/
per-difficulty rows and the error taxonomy — with **no** step accuracy, because no valid
step rubric exists. `stats` is the deterministic bootstrap, the paired bootstrap and the
Wilson interval. `sweep` runs the model-scaling sweep over width, depth (`attention_blocks`,
the field F15 added: default 1 reproduces the F14 model exactly), latent iterations,
context length and memory slots, at matched steps and at matched compute, reporting
parameters, activation and optimizer memory, examples/second, step time and inference
latency. `report` is the resource report and the evidence-based next-scale-step decision.
The measured curves, the resource table and the verdict (the evidence does **not**
justify a larger model or dataset at this scale) are in `docs/SCALING_CONTRACT.md`; the
source-text check is `tests/scaling.rs::scaling_source_rules`.

Forbidden edges, enforced by review in every task from F02 on:

- `core` importing anything else; `backend` importing `tensor`/`functional`/`nn`/`models`;
- `tensor` or `functional` importing `autograd`/`nn`/`optim`/`train`;
- `nn` importing `models`, `train` or `apps`;
- `models` importing `train` or another model (JEPA's predictor must not be imported by
  `models::llm`; the wiring lives in `src/bin/llmtrain.rs`, as today [V]);
- `data` importing `nn`/`models`/`backend::cuda` (the k2 data path is pure host [V]);
- any `unsafe` outside `backend/cuda/` and `src/gpu.rs` (while `gpu.rs` still exists as a
  shim, its `unsafe` is grandfathered until F11).

Leaf utilities stay leaves: `prof`, `progress`, `cli`, `diffusion` may be used by any
layer but may import only `core` (and std). `bpe` and `k2::graph`/`k2::json`/`k2::sha256`
stay pure host utilities; `k2::graph` keeps owning the RNG it uses today (`unet::Rng`
[V] — moving it to `core` is an F12 detail, not F01).

Enforcement: from F02 onward each task that adds a module also adds a static check in
`tests/architecture.rs` (a small Rust test that reads the `src/` tree with `std::fs` and
asserts the forbidden `use` patterns are absent). It is CPU-only and needs no GPU. Until
that test exists, the rule is checked by review.

### 3.2 Where the current modules land

| today | target home | when |
| --- | --- | --- |
| `src/gpu.rs` (635 lines, 53 `unsafe`) | `core/device.rs` + `backend/cuda/{ffi,buffer,module,device}.rs`; `gpu.rs` becomes re-export shim | F11 (types exist earlier in `tensor`/`core`) |
| `src/kernels.rs` (5,667 lines, 149 `pub fn`) | `backend/cuda/launch/*.rs` + `functional/*` split by family; same `pub fn` names re-exported | split starts F05, finished F11 |
| `src/llm.rs` | `functional/{norm,attn,softmax,loss}.rs` (+ raw launchers in backend) | F05 |
| `src/unet.rs` | `models/unet.rs` over `nn` layers; `Unet`/`UnetConfig` API unchanged | F12 |
| `src/llm_model.rs` | `models/llm.rs`; `LlmConfig`/`LlmWeights`/`LlmDev` API unchanged | F12 |
| `src/jepa/*` | `models/jepa/*`; predictor first autograd proof (§10.2) | F03/F12 |
| `src/k2/*` | `models/k2/*` (model only); graph/data/audit/cost/manifest/json/sha256 stay where they are | F12 |
| `src/bpe.rs`, `src/ckpt.rs`, `src/data.rs`, `src/diffusion.rs`, `src/cli.rs`, `src/prof.rs`, `src/progress.rs` | unchanged paths; `ckpt`/`data` gain thin adapters to `checkpoint/` and `data/` | F08/F10 |
| `src/bin/{train,sample,llmtrain,llmsample,bpetool,k2}.rs` | keep names and CLI flags; loops move into `train/` and `optim/`; binaries call the library | F07/F09/F12 |

---

## 4. Layer responsibilities and API sketches

Sketches are signatures to implement in later tasks, not code that exists today. They fix
names and ownership so F02–F12 do not renegotiate them per task.

### 4.1 core

```rust
pub enum Error { Shape(String), Dtype(String), Device(String), Backend { code: i32, msg: String },
                 Io(String), Format(String), Autograd(String), Unsupported(String), Other(String) }
pub type Result<T> = std::result::Result<T, Error>;
impl From<String> for Error { /* -> Error::Other */ }   // keeps old Result<T,String> callers compiling

pub enum DType { F32 }                     // one variant by design (§2)
pub struct Shape(/* small vec of usize */);
pub struct Strides(/* same length as Shape */);
pub enum DeviceKind { Cpu, Cuda }
```

`Shape` validates `numel` multiplication with checked arithmetic (`checked_mul`, error on
overflow) — F00 §10.4 notes the kernels currently cast `n*h*wd*c` to `u32` unchecked [V].

### 4.2 backend

```rust
pub trait Backend {
    fn alloc(&self, floats: usize) -> Result<DeviceBuf>;
    fn upload(&self, dst: &DeviceBuf, src: &[f32]) -> Result<()>;
    fn download(&self, src: &DeviceBuf, dst: &mut [f32]) -> Result<()>;
    fn copy(&self, dst: &DeviceBuf, src: &DeviceBuf) -> Result<()>;
    fn sync(&self) -> Result<()>;
    // op launches are inherent methods on CudaBackend / CpuBackend, dispatched by functional/*
}
pub struct KernelPlan { /* per-op enum: Fp32 | Tc | F16Conv | Wino | CpuRef ... */ }
```

The trait stays small (allocation + transfer + sync). Op dispatch is a plain `match` on
the concrete backend inside `functional/*`, not a trait object: `CpuBackend` is
`Copy`/stateless, `CudaBackend` holds the device handle.

### 4.3 tensor

```rust
pub enum Storage { Host(Vec<f32>), Dev(DeviceBuf) }
pub struct Tensor { shape: Shape, strides: Strides, storage: Storage, device: DeviceKind }
impl Tensor {
    pub fn from_vec(shape: Shape, data: Vec<f32>) -> Result<Tensor>;   // host
    pub fn zeros(shape: Shape, device: &Device) -> Result<Tensor>;
    pub fn to_device(&self, device: &Device) -> Result<Tensor>;
    pub fn to_host(&self) -> Result<Tensor>;                           // always Host storage
    pub fn contiguous(&self) -> Result<Tensor>;
    pub fn shape(&self) -> &Shape;  pub fn numel(&self) -> usize;
}
```

Strides are explicit because attention/transpose need them [V, F00 §3 layouts]; every
kernel boundary requires `is_contiguous()` and calls `.contiguous()` (which is a no-op
when already contiguous). Host and device tensors are the same type; `device` says where
the data is. Moving between them is always explicit (`to_device`/`to_host`) — this is the
rule that removes the "hidden host/device transfers" risk in F00 §10.6.

### 4.4 functional

`functional::matmul`, `conv2d`, `group_norm`, `rms_norm`, `softmax`, `cross_entropy`,
`swiglu`, `rope`, `embedding`, `reshape`, `transpose`, `permute`, `add`, `mul`, ... Each
takes `&Tensor` (and `&Device`/`&Plan` where a device launch is needed) and returns
`Result<Tensor>`, validating rank, shape compatibility and device agreement first. A
shape-contract table (op, input ranks, broadcast rule, output shape) goes in
`src/functional/shape.rs` doc comments and is tested in F05.

### 4.5 autograd

```rust
pub struct Var { pub tensor: Tensor, pub id: NodeId }
pub fn backward(root: &Var) -> Result<()>;       // fills `Var::grad` on leaves
pub fn no_grad<R>(f: impl FnOnce() -> R) -> R;   // scoped, not a global flag
```

The tape is explicit; a leaf `Parameter` owns `tensor` + `Option<Tensor>` grad. Backward
order is topological; an op that is not differentiable returns `Error::Autograd`. Ops that
today write gradients with atomics (RMSNorm `dw`, [H, FINDINGS §5]) must zero their grad
buffer in the autograd engine, not in the caller.

### 4.6 nn, optim, data, train, checkpoint

- `Module` trait: `fn named_parameters(&self) -> Vec<(String, &Parameter)>`, a
  `state_dict`/`load_state_dict` pair, and `fn forward(&self, xs: &[Var]) -> Result<Var>`.
  This one traversal replaces `walk_tensors` + `flatten_weights` + `weight_addrs` +
  `host_read_flags` + `refresh_host_tensors` + `grad_layout` + `UnetGrads::flatten` [V, F00 §6].
  During coexistence the old functions stay and are documented as adapters over the new
  traversal.
- `optim::AdamW` holds m/v as tensors, mirrors today's host AdamW (`llm_model::adamw_step`)
  and the fused device step (`adamw_ema_multi_raw`), keeping the same update rule; `sched`
  holds the warmup/linear/cosine schedules currently inline in the binaries [V].
- `data::{Dataset, Sampler, Batch, DataLoader}` wraps the existing `data::Dataset` and
  `k2::data` byte formats unchanged; the loader is deterministic given a seed and yields
  batches by index, not by wall-clock.
- `train::Trainer` owns the loop shape now in `src/bin/train.rs` / `llmtrain.rs` / `k2.rs`
  (step, eval cadence, checkpoint cadence, metrics, callbacks), and a `Seed` type that
  replaces the two RNG implementations (`unet::Rng` and `llm_model::Rng`) without changing
  their output streams where a test pins them.
- `checkpoint::Format` is a versioned envelope (`MAGIC` + version + ordered named tensors
  + scalar metadata). Adapters read/write `FFHQCHK2`, `LLMCKPT3`, `K2W1` byte-for-byte
  (ADR-0003).

---

## 5. Backend boundary: CUDA/PTX private, CPU/CUDA selected explicitly

### 5.1 What is private

`backend/cuda/` is the only module allowed to contain `unsafe`, call `dlopen`/`dlsym`/
`LoadLibraryA`/`GetProcAddress`, hold `CUdeviceptr`/`CUmodule`/`CUfunction`, or name a
PTX entry point. `ptx/*.ptx` stays where it is (97 files, 101 `.entry`, `ptx_lint.rs`
checks them) [V]. Nothing above `backend` names a CUDA type: `functional`, `nn`, `models`,
`train`, `checkpoint` see `Tensor`, `Device`, `Result`.

`src/gpu.rs` remains as a compatibility shim exporting today's `Gpu`, `Buffer`, `Module`,
`Function`, `Cuda` names until F11; from F11 those names are type aliases/re-exports of
`backend::cuda` items so the existing `gpu::Gpu::new()`, `Buffer::from_slice` call sites in
`kernels.rs`, `llm.rs`, tests keep compiling.

### 5.2 No global hidden switches

Today the conv variant is chosen by three process-global mechanisms at once [V, F00 §7]:
`DB_MODE`/`F16_MODE`/`WINO_MODE` `AtomicU8` (read once from `FFHQ_DB`/`FFHQ_F16`/`FFHQ_WINO`),
the `OnceLock<RwLock<Option<KernelPlan>>>` plan, and the `tc: bool` argument. The target
rule:

- **One value, passed down.** `KernelPlan` is a plain `Clone` value created by the caller
  (`KernelPlan::default_f32()`, `KernelPlan::from_env()` — the only function that reads
  environment variables, called once at a binary's `main`, never from the library) and
  threaded through `functional`/`models` calls. Two plans can coexist in one process; two
  threads cannot interfere.
- **Environment variables are parsed at the edge.** `FFHQ_DB`, `FFHQ_F16`, `FFHQ_WINO`,
  `FFHQ_PROFILE` keep their meaning so existing CLI users see no change [H], but only the
  binaries (`apps`) read them and turn them into a `KernelPlan` / `Profiler` value.
- **CPU vs CUDA is the `Device` value**, not a switch: a host `Tensor` selects the CPU
  reference path, a device `Tensor` selects the CUDA path. An op whose inputs disagree on
  device returns `Error::Device`. There is no `set_use_gpu(true)` and no thread-local mode.
- **Exact numerics are preserved.** `KernelPlan::default_f32()` reproduces today's
  default choice (fp32 gemm, no winograd, no f16) so the parity anchors in
  `tests/data/*.bin` [V] keep matching; the non-default plans exist to be tested
  explicitly, not to be a global default.
- The `AtomicU8` statics and `OnceLock` plan are removed in F11, together with the
  `set_db_mode`/`set_f16_mode`/`set_wino_mode`/`set_kernel_plan`/`clear_kernel_plan`
  setters, which become deprecation-warning shims that mutate a process-wide default
  `KernelPlan` for one release window (§9.3). In F11 a test asserts the statics no longer
  exist (source-text check) and that `functional` never calls `std::env::var`.

### 5.3 CPU reference operations

`backend/cpu` provides naive f32 row-major reference implementations for the ops that have
a CPU path today (the host code already exists inside `kernels.rs` host wrappers for some
ops [V, F00 §7]) plus the ops needed for autograd tests (matmul, conv, norm, softmax,
cross-entropy). The CPU path is a correctness oracle for small shapes and for the finite-
difference tests that already run without a GPU [V, tests/k2_model.rs, tests/llm_model.rs].
It is **not** a performance path and is not claimed to match CUDA bit-for-bit; parity
claims are limited to what tests measure.

### 5.4 Kernel registry

`backend::registry::KernelId` names `(ptx: &'static str, entry: &'static str)`. The CUDA
backend caches `Function` handles in a `HashMap<KernelId, Function>` inside the device
object (today: `Gpu::module` keyed by PTX pointer/len, `Module::function` keyed by
`(CUmodule, name)` [V]) — same semantics, one owner. Registry entries are added with the
PTX constant they reference; a test from F11 checks that every `ptx/*.ptx` file with an
`.entry` has a registry entry (the existing `ptx_lint.rs` stays).

---

## 6. Device and context ownership; thread safety

Today [V, F00 §3, §4]: `Gpu::new()` creates the only context on device 0, `Gpu` is
`!Send`/`!Sync` (`Rc<Cuda>`, `RefCell` pool), `Buffer` holds `Rc<Cuda>` and can outlive
`Gpu` (then `Buffer::drop` returns a pointer from a destroyed context), and `Gpu::drop`
destroys the context and clears caches.

Target model (F02, ADR-0002):

```rust
pub struct Device { inner: CudaDevice }      // owns the context; Drop destroys it
pub struct DeviceBuf<'d> { ptr: CUdeviceptr, len: usize, dev: &'d Device }  // borrows the device
```

- **The device owns the context and the pool; every device buffer borrows the device.**
  A buffer cannot outlive its `Device` (compile-time). This removes the `Rc<Cuda>` hazard
  in F00 §10.2 without changing what the driver is asked to do.
- **One device per process remains the supported case.** `Device::cuda()` returns the
  single device 0; a second call returns the same device through a shared handle, or an
  error if the first was created with different settings. Multi-GPU is a non-goal (§12).
- **`Device` is `!Send` and `!Sync`**, exactly as `Gpu` is today; the framework never
  promises cross-thread use of device tensors. Host tensors (`Tensor` with `Host` storage)
  are `Send` — they are plain `Vec<f32>` — and that is the supported way to do data work
  in threads (`bpetool`'s thread pool stays valid [V]).
- **All operations are synchronous from the caller's perspective.** `upload`, `download`
  and `sync` are explicit; an op launch does not return until the driver accepts it, and
  any read-back of results syncs (today's implicit sync at `Buffer::to_vec` [V]). No
  stream, event or async API is exposed.
- **Lifetime of tensors in autograd:** a `Var` graph borrows one `Device` for its whole
  lifetime; `backward()` therefore never needs a device argument.

Migration path: `gpu::Gpu` keeps working unchanged during F02–F10; `Device::cuda()` wraps
the same context creation code. `gpu::Buffer` becomes `DeviceBuf<'static>`-equivalent only
in F11 when callers are migrated; until then the two types coexist and conversion
functions (`Device::from_gpu(&Gpu)`) are the only bridge.

---

## 7. Error model

Today every fallible call returns `Result<T, String>`, with the CUDA code embedded in the
string (`Cuda::check`, `src/gpu.rs:224` [V]); some paths still `unwrap`/`expect`
(`ckpt::load` 4×, `unet::Reader`, 42 `.expect(` in `llm_model.rs` [V, F00 §10.3]).

Target:

- one `core::Error` enum (§4.1) with `Display` + `std::error::Error`;
- `Error::Backend { code, msg }` keeps the numeric `CUresult` so callers can branch on
  `CUDA_ERROR_OUT_OF_MEMORY` instead of parsing text;
- `Error::Shape`, `Error::Dtype`, `Error::Device` are produced by `Tensor`/`functional`
  before any launch — no kernel is launched with a shape that has not been validated;
- `impl From<String> for Error` and `impl From<Error> for String` keep old signatures
  working; a function being migrated changes its return type only in the task that
  migrates all its callers in the same commit;
- the `unwrap`/`expect` sites listed in F00 §10.3 become `Error::Format`/`Error::Io`
  returns in the task that owns the file (F10 for `ckpt`, F12 for `llm_model`/`unet`);
  new code added in F02–F17 must not introduce new `unwrap` on fallible I/O or driver
  calls;
- a `#[must_use]` on `Result` is automatic; no panics for user-facing validation errors.

---

## 8. Tensor contract

1. `DType::F32` only. Any other dtype request returns `Error::Unsupported`.
2. `Shape` is a list of `usize` with checked `numel`; rank is not capped by the type, but
   ops document their rank requirement.
3. `Strides` are element strides, row-major by default. `is_contiguous()` is defined as
   `strides == contiguous_strides(shape)`.
4. Storage is either `Host(Vec<f32>)` or `Dev(DeviceBuf)`; there is no mixed tensor and no
   automatic copy. `to_host`/`to_device` are the only transfers.
5. Kernels accept contiguous tensors only; `functional` calls `.contiguous()` at the
   boundary. Layout conversions currently done on the host (NCHW↔NHWC in
   `unet::forward_with_cache` [V]) become `permute`/`contiguous` calls in F12.
6. Device tensors are always on the single device; comparing two tensors with different
   devices returns `Error::Device`.
7. No shape, stride or device information is dropped when a tensor crosses a layer; the
   raw `*_raw` kernel launchers (device pointers, no shape) stay in `backend` and are never
   public framework API.

---

## 9. Compatibility rules, adapters and deprecation

### 9.1 What must not break, ever

- Binary names `train`, `sample`, `llmtrain`, `llmsample`, `bpetool`, `k2` and their CLI
  flags and printed formats [V, F00 §8].
- Public item paths used today: `unet::{Unet, UnetConfig, forward, forward_with_cache,
  backward, ...}`, `llm_model::{LlmConfig, LlmWeights, LlmDev, forward, backward,
  save_ckpt, load_ckpt, generate, ...}`, `kernels::*` (149 names), `llm::*`, `jepa::*`,
  `bpe::Bpe`, `ckpt::{save, load}`, `data::Dataset`, `diffusion::*`, `cli::Scanner`,
  `progress::Progress`, `prof::*`, `k2::*`, `gpu::{Gpu, Buffer}` [V, F00 §8].
- On-disk formats: `FFHQCHK1`/`FFHQCHK2`, `LLMCKPT3`, `K2W1`, `K2D1`, `FFHQ64B\0`, `BPEV1`,
  `BPEM1` must still load and must still be written identically [V, F00 §6].
- Frozen artifacts: `k2/EXPERIMENT_MANIFEST.json`, `k2/CYCLE010_MANIFEST.json` and
  `.sha256`, `k2/PROTOCOL.md`, `k2/*_REPORT.md`, `tests/data/*.bin`, `research/**`. These
  are read-only for the whole programme; a test from F02 checks the SHA-256 of the two
  manifests against the committed `.sha256` files (CPU-only, no toolchain needed at review
  time either — `sha256sum -c`).

### 9.2 Adapter pattern

Every new API arrives before the old one is touched: (a) add the new module; (b) add a
shim with the old name that delegates to it and keeps the old signature and behaviour;
(c) move callers one task at a time; (d) only when no caller remains, decide whether the
shim stays. Shims are marked with a doc comment `Compatibility: F0x -> <new path>` and
listed in `src/compat.rs` so they can be audited. Re-exports (`pub use tensor::Tensor;`)
are preferred over wrapper functions when the type is the same.

### 9.3 Deprecation policy

- Nothing is removed before F17, and nothing is removed at all if a test or a binary still
  depends on it. Removal is an explicit line item in a task's acceptance criteria; it never
  rides along in another change.
- A deprecated item is first *marked* (doc comment `Deprecated in F11, see <new path>`,
  plus a runtime `eprintln!` only for the four `set_*_mode` setters, which change
  numerics).
- Removal of a shim requires: no call sites in `src/`, `tests/`, `src/bin/`; the
  replacement documented in this file; the removal recorded in `research/framework/PROGRESS.md`
  and in the ADR list. If a user-visible API is involved (anything in §9.1), the shim is
  kept indefinitely unless the user asks otherwise; the framework is allowed to grow a
  second name rather than break the first.
- The only planned removals are the `AtomicU8`/`OnceLock` globals and the `set_*_mode`
  setters (F11) and the `gpu::*` names after they become re-exports (F11 — re-export is
  not removal; the names stay).

---

## 10. Migration order, per-step gates, coexistence with old APIs

Order follows the pointer in `research/framework/PROGRESS.md` (F02 → F17). This section
fixes *what* each step is allowed to touch so the pointer order is implementable.

| task | change | old API during the step |
| --- | --- | --- |
| F02 | `core/{error,dtype,shape,device}`, `tensor/{mod,storage,device}` over the existing `Buffer` and `Vec<f32>`; `Device` owns the context (`Device`/`DeviceBuf` in `tensor::device`, see the §3 correction) | `gpu.rs` untouched; `Tensor::from_gpu_buffer`/`to_gpu_buffer` bridge; new module not yet used by models |
| F03 | `autograd/{graph,engine}`; proof migration = JEPA predictor (`src/jepa/predictor.rs`, host-only [V]) | predictor keeps its public functions; a new autograd path is tested against the hand-written one |
| F04 | `nn::{module,param}`, `StateDict`, named traversal; `checkpoint` v1 envelope with `FFHQCHK2`/`LLMCKPT3`/`K2W1` adapters | old traversal fns stay as adapters; round-trip tests load old files and re-save byte-identically |
| F05 | `functional/*` with shape contracts, split by family (CPU reference path only; see the §3.1 F05 note) | `kernels::*`/`llm::*` wrappers unchanged; the CUDA dispatch of these ops is F11/F12 |
| F06 | `nn::layers` (Linear, Conv2d, GroupNorm, RMSNorm, Attention, SwiGLU, Embedding) | layers used only by tests and one small model until F12 |
| F07 | `optim::{AdamW, clip, sched, ema}` reproducing `llm_model::adamw_step` and `adamw_ema_multi_raw` numerics | binaries still use their inline loops; a test asserts new == old on a fixed seed |
| F08 | `data::{Dataset, Sampler, Batch, DataLoader}` over `data::Dataset` and `k2::data` | `K2D1`/`FFHQ64B\0` bytes unchanged |
| F09 | `train::{Trainer, Task, TrainerConfig, metrics, callbacks, profiler}` — the reusable loop, *not* the binary migration (that is F12) | binaries keep their own loops; the engine is used by its tests only, so no CLI changes |
| F10 | `checkpoint::Format` v1 + adapters; `ckpt::load` unwraps become `Error` | `ckpt::{save,load}` signatures kept |
| F11 | `backend/cuda` split, registry, `KernelPlan` value; `AtomicU8`/`OnceLock`/`set_*_mode` removed from `unet.rs` | `gpu::*` become re-exports; `unet`'s public API unchanged |
| F12 | UNet, LLM, JEPA, k2 models re-implemented on `nn`/`functional`/`autograd` | parity tests are the gate; old functions become shims |
| F13–F15 | reasoning data, architecture, evaluation | built on the framework only |
| F16–F17 | public API, examples, docs, final audit | |

### 10.1 Coexistence rules

- New and old paths live side by side; nothing in `src/bin/` is switched to a new path
  until the task that owns that migration, and only after a test shows equivalence.
- Every task's commit must leave `cargo test --release -- --nocapture` green on CPU (GPU
  tests skip with `SKIP ...: no CUDA driver here` [V, tests/common/mod.rs:16]) and must not
  change any `tests/data/*.bin` or `k2/*.json|.sha256` byte.
- A task that cannot build (no toolchain in the scheduled sandbox) records the exact
  command for the user, as the GPU-check override requires, and may not claim the build
  passed.

### 10.2 First proof point

The JEPA predictor is the smallest model with a hand-written backward (776 lines for the
whole `jepa` module, host-only, [V]). F03 migrates it first and compares autograd gradients
against `forward_cached`/`backward_cached` on a fixed seed. If the comparison fails, the
autograd engine is wrong, not the model.

### 10.3 Frozen-artifact guard

Add, in F02, a CPU-only test `tests/frozen_artifacts.rs` that verifies
`k2/CYCLE010_MANIFEST.sha256` (two entries: `k2/CYCLE010_MANIFEST.json` and
`k2/PROTOCOL.md`) with the crate's own `k2::sha256`, and checks that
`k2/EXPERIMENT_MANIFEST.json` and `tests/data/{unet_parity,train_step}.bin` still exist
(the `.sha256` file is the only recorded digest set; `EXPERIMENT_MANIFEST.json` has none,
so for it the test only checks presence). This gives every later task an automatic
"did not touch frozen evidence" check; `sha256sum -c k2/CYCLE010_MANIFEST.sha256` does the
same by hand.

### 10.4 Commands (for the user's machine, RTX 3050)

```
cargo test --release -- --nocapture                      # CPU suite; GPU tests self-skip
cargo test --release --test unet -- --nocapture          # GPU parity (RTX 3050)
cargo test --release --test llm -- --nocapture
cargo test --release --test llm_model -- --nocapture
cargo test --release --test device_train -- --nocapture
```

---

## 11. Invariants

1. Dependency direction §3.1 holds; no cycle, no upward import.
2. No `unsafe`, FFI symbol, CUDA type or PTX entry name outside `backend/cuda/` and the
   grandfathered `src/gpu.rs`.
3. No process-global mutable numeric switch in library code after F11; the environment is
   read only in binaries.
4. `DType` is `F32` only; `Tensor` always carries shape, strides and device.
5. Transfers between host and device are explicit; no op copies silently.
6. Device buffers never outlive their `Device`; `Device` is `!Send`/`!Sync`.
7. Every fallible boundary returns `Error`; no `unwrap` on driver/I/O results in new code.
8. Existing public paths, binary names/flags and on-disk formats keep working (§9.1).
9. Frozen artifacts (`k2/*.json|.sha256|PROTOCOL.md|*_REPORT.md`, `tests/data/*.bin`,
   `research/**`) are byte-identical.
10. Tests are only added or strengthened; a test is never deleted, ignored or weakened to
    pass a refactor.
11. Numerical claims require a test that compares against a recorded anchor or a
    finite-difference reference on stated hardware; CPU results are never reported as GPU
    parity.

---

## 12. Explicit non-goals

- Multi-GPU, multiple contexts, streams, CUDA graphs, events, async execution.
- Dtypes other than f32 (no fp16/bf16 storage type, no mixed precision API) — the existing
  f16 conv PTX variant stays a `KernelPlan` option that still consumes f32 buffers.
- Arbitrary strided device kernels (strides are host-side metadata; kernels see contiguous
  buffers).
- Dynamic shapes / symbolic shapes, JIT compilation, a graph optimizer.
- A plugin system, serialization of autograd graphs, distributed training, gradient
  checkpointing.
- Mimicking PyTorch internals (dispatcher, ATen-style op registry, `TensorImpl`) — only
  the user-facing concepts are matched.
- New crate dependencies (std only), a Cargo workspace split, or a new build system.
- Changing the K2/Cycle 010 protocol, artifacts, or any claim about them.
- Performance targets: the refactor is judged on correctness, structure and preserved
  behaviour; no speedup is claimed.

---

## 13. Traceability to F00 findings

| F00 finding | addressed in |
| --- | --- |
| bare `Vec<f32>` tensors, shapes passed as `usize` args | §4.3, §8, F02 |
| `Buffer` can outlive `Gpu`; `!Send`/`!Sync` | §6, ADR-0002, F02 |
| no autograd engine; six/ten parallel traversal orders | §4.5, §4.6, F03, F04 |
| three dispatch mechanisms, `AtomicU8` + `OnceLock` | §5.2, F11 |
| `Result<T, String>`, lost CUDA codes, `unwrap`/`expect` | §7, F10/F12 |
| hidden host/device transfers per op | §8.5, §11.5, F05/F12 |
| f32 only, single device 0, no streams | §2, §12 |
| logic only in binaries | §3.2, §4.6, F07/F09 |
| frozen k2 artifacts and `tests/data/*.bin` | §9.1, §10.3 |
| `tools/__pycache__/*.pyc` tracked | noted only; not an F01 change |

## 14. ADR index

- `docs/adr/0001-single-crate-layered-modules.md` — one crate with internal layers, not a
  workspace split.
- `docs/adr/0002-device-owns-context.md` — `Device` owns the CUDA context; device buffers
  borrow it; single synchronous device.
- `docs/adr/0003-preserve-checkpoint-formats.md` — existing on-disk checkpoint and dataset
  formats are preserved byte-for-byte behind adapters; no format is replaced.
