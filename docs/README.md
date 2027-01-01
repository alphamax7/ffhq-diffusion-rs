# Documentation index

Start here:

| document | what it is |
| --- | --- |
| [`API_GUIDE.md`](API_GUIDE.md) | the public API: layout, getting started, conventions, module reference |
| [`CAPABILITIES.md`](CAPABILITIES.md) | what runs on CPU, what runs on CUDA, and what does not run at all |
| [`MIGRATION_GUIDE.md`](MIGRATION_GUIDE.md) | legacy call sites → framework, and what was deliberately not migrated |
| [`PERFORMANCE_GUIDE.md`](PERFORMANCE_GUIDE.md) | transfers, synchronisation, memory, kernel plan, profiling |
| [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md) | seeds, determinism, resume, the tested toolchain |

Module contracts — the authoritative description of each layer (shapes, error cases,
numerical rules, limits):

| contract | module |
| --- | --- |
| [`TENSOR_CONTRACT.md`](TENSOR_CONTRACT.md) | `core`, `tensor` |
| [`AUTOGRAD_CONTRACT.md`](AUTOGRAD_CONTRACT.md) | `autograd` |
| [`FUNCTIONAL_CONTRACT.md`](FUNCTIONAL_CONTRACT.md) | `functional` |
| [`MODULE_CONTRACT.md`](MODULE_CONTRACT.md) | `nn` |
| [`LAYERS_CONTRACT.md`](LAYERS_CONTRACT.md) | `nn::layers` |
| [`OPTIM_CONTRACT.md`](OPTIM_CONTRACT.md) | `optim` |
| [`DATA_CONTRACT.md`](DATA_CONTRACT.md) | `data` |
| [`TRAIN_CONTRACT.md`](TRAIN_CONTRACT.md) | `train` |
| [`CHECKPOINT_FORMAT.md`](CHECKPOINT_FORMAT.md) | `checkpoint` |
| [`MODELS_CONTRACT.md`](MODELS_CONTRACT.md) | `models` |
| [`REASONING_DATA_CONTRACT.md`](REASONING_DATA_CONTRACT.md) | `reasoning` |
| [`REASONING_ARCH_CONTRACT.md`](REASONING_ARCH_CONTRACT.md) | `reasoning_arch` |
| [`SCALING_CONTRACT.md`](SCALING_CONTRACT.md) | `scaling` |
| [`BACKEND_CONTRACT.md`](BACKEND_CONTRACT.md) | `backend`, `kernels`, `gpu` |

Architecture decisions: [`adr/`](adr) —
[`0001-single-crate-layered-modules.md`](adr/0001-single-crate-layered-modules.md),
[`0002-device-owns-context.md`](adr/0002-device-owns-context.md),
[`0003-preserve-checkpoint-formats.md`](adr/0003-preserve-checkpoint-formats.md).

Elsewhere in the repository: `README.md` (the crate), `USAGE.md` (the binaries and the
legacy GPU path), `FINDINGS.md` (measured results), `FRAMEWORK_ARCHITECTURE.md` (the
programme design), `FRAMEWORK_AUDIT.md` (the F00 audit), `examples/` (runnable programs).
