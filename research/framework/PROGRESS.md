# Framework Refactor Progress

**Programme:** MicroMind reusable Rust neural framework
**Implementation repository:** `alphamax7/ffhq-diffusion-rs`
**Instruction repository:** `unknown-xenon-star/ai_research`
**Status:** F00 VERIFIED; F01 VERIFIED; F02 not started
**Current task:** `F02_TENSOR_CORE.md`

## Mandatory execution rules
1. Read `framework/QUALITY_GATE.md` before every task attempt.
2. Execute only the current task.
3. A task remains current until every acceptance criterion is VERIFIED with concrete evidence and the independent review passes.
4. If any criterion is FAIL or NOT RUN, keep the pointer unchanged. Record the defect/missing evidence and retry the same task on the next scheduled invocation.
5. If blocked, record the exact blocker and required user action; leave the pointer unchanged.
6. Never mark a task complete based solely on code inspection, an implementation summary, or a commit.
7. Include implementation commit SHA, push confirmation, exact test commands/results, unrun checks, and changed paths.
8. Advance the pointer only after the implementation commit is pushed and verified. Then update this progress file.
9. One task maximum per scheduled run. No work on the next task in the same invocation.

## Evidence log
- **F00_REPOSITORY_AUDIT.md — VERIFIED** (implementation commit `9f4a035991a3264df226369e19c35831c7ecef21`, pushed to main and verified with `git ls-remote`; parent `cfd3c5d`).
  - Deliverable: `FRAMEWORK_AUDIT.md` at the repository root (389 lines), the only file changed by the F00 commit.
  - Acceptance: no implementation files changed — PASS (the F00 commit touches only `FRAMEWORK_AUDIT.md`); all listed subsystems covered (gpu, kernels, llm, llm_model, unet, jepa, k2, all six binaries, data, bpe, ckpt, tests, docs) — PASS (§2 inventory, §3–§9); every claim referenced or labelled `[V]`/`[H]`/`[I]`/`[X]` — PASS; proposed module tree assumes only capabilities the backend has (single CUDA context, f32 buffers, PTX-by-string, `cuLaunchKernel`) — PASS (§11); commit SHA and paths reported — PASS.
  - Verification pass: re-read the F00 task file against `FRAMEWORK_AUDIT.md`; diff of the F00 commit shows one added file only; `research/` mirror, `k2/` artifacts, `tests/data/`, `ptx/` untouched.
  - Tests: NOT RUN for this task — the scheduled sandbox has no Rust toolchain (`cargo`/`rustc` absent, `static.rust-lang.org` not allowlisted) and F00 is audit-only (no build or test required). GPU checks: SKIPPED (requires the user's RTX 3050; user command: `cargo test --release -- --nocapture`).
  - Stale docs noted in the report only (not edited): `AUDIT.md` §1 line counts for `kernels.rs` / `unet.rs`; `tools/__pycache__/*.pyc` is tracked in git.
- **F01_ARCHITECTURE_BOUNDARIES.md — VERIFIED** (implementation commit `8e6cbbedc4834b304f3ed809661096f61beeda68`, pushed to main and verified with `git ls-remote`; parent `a9ef130` (agent lock), base `0f787b7`).
  - Deliverables: `FRAMEWORK_ARCHITECTURE.md` (615 lines) and `docs/adr/0001-single-crate-layered-modules.md`, `docs/adr/0002-device-owns-context.md`, `docs/adr/0003-preserve-checkpoint-formats.md` (128 lines total). Doc-only commit: `git show --stat` lists exactly those four added files.
  - Acceptance: architecture consistent with F00 findings — PASS (§2 constraint table, §13 traceability table maps each F00 finding to the section that answers it); no dependency cycles — PASS (§3.1 L1→L10 one-way edges, `models` cannot import `train` or other models, `core` imports nothing, leaf utilities import only `core`; same-layer edges enumerated); host/device tensor ownership explained — PASS (§6: `Device` owns the CUDA context and pool, `DeviceBuf<'d>` borrows it, `!Send`/`!Sync`, one synchronous device 0, explicit `to_device`/`to_host`); incremental coexistence with old APIs defined — PASS (§9 compatibility list, adapter pattern, deprecation policy; §10 per-task table with old-API state per step); module diagram, API sketches, error model, migration order, invariants, non-goals — PASS (§3 tree, §4 sketches, §7 error model, §10 order, §11 invariants, §12 non-goals); ADR for irreversible choices — PASS (three ADRs, ADR-0002 context ownership and ADR-0003 format preservation).
  - Verification pass: re-read the F01 task file against the document; `git show --stat` of the F01 commit shows four added Markdown files only — no Rust source, test, Cargo, PTX, `k2/` artifact, `tests/data/` or other `research/` file changed; the document's factual claims were spot-checked against the tree (`src/gpu.rs:366` `Buffer`, `src/gpu.rs:812/833/852` `AtomicU8`, `src/unet.rs:925` `OnceLock`, `k2/CYCLE010_MANIFEST.sha256` two entries: `k2/CYCLE010_MANIFEST.json` and `k2/PROTOCOL.md`; `k2/EXPERIMENT_MANIFEST.json` has no `.sha256`).
  - Tests: NOT RUN for this task — doc-only task; the scheduled sandbox still has no Rust toolchain (`cargo`/`rustc` absent), and F01 requires no build or test. GPU checks: SKIPPED (requires the user's RTX 3050; user commands: `cargo test --release -- --nocapture`, then `cargo test --release --test unet -- --nocapture` etc. as listed in `FRAMEWORK_ARCHITECTURE.md` §10.4).
  - Sync check: upstream `unknown-xenon-star/ai_research` main fetched; only `framework/PROGRESS.md` differs (local authoritative, kept); `research/MIRROR.md` exists only locally. No sync commit needed.
  - Notes for F02: the document commits F02 to adding `tests/architecture.rs` (source-text dependency-rule check) and `tests/frozen_artifacts.rs` (k2 manifest SHA-256 guard), and to `core::{error,dtype,shape,device}` + `tensor::{mod,storage}`.

## Ordered task pointer
1. F00_REPOSITORY_AUDIT.md (VERIFIED)
2. F01_ARCHITECTURE_BOUNDARIES.md (VERIFIED)
3. F02_TENSOR_CORE.md
4. F03_AUTOGRAD_ENGINE.md
5. F04_MODULE_PARAMETER_STATE.md
6. F05_FUNCTIONAL_OPS.md
7. F06_LAYERS_AND_MODELS.md
8. F07_OPTIMIZERS_AND_SCHEDULERS.md
9. F08_DATA_PIPELINE.md
10. F09_TRAINING_ENGINE.md
11. F10_CHECKPOINT_SERIALIZATION.md
12. F11_KERNEL_BACKEND_REFACTOR.md
13. F12_MIGRATE_EXISTING_MODELS.md
14. F13_MATH_REASONING_DATA.md
15. F14_GENERAL_REASONING_ARCHITECTURE.md
16. F15_EVALUATION_AND_SCALING.md
17. F16_PUBLIC_API_AND_EXAMPLES.md
18. F17_FINAL_INTEGRATION_AUDIT.md

**Do not advance this pointer until the current task's acceptance criteria are met and verified under QUALITY_GATE.md.**
