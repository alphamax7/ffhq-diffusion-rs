# ADR-0001: One crate with internal layers, not a Cargo workspace split

- Status: Accepted (F01, 2027-01-01)
- Deciders: F01 architecture task
- Related: `FRAMEWORK_ARCHITECTURE.md` §3, §9

## Context

The programme wants a layered framework (core → backend → tensor → functional → autograd →
nn → optim/data → train/checkpoint → models → apps). The repository is a single crate
`ffhq-diffusion-rs` 0.2.0 with an empty `[dependencies]` section, 149 public kernel
functions, six binaries, and a test suite that imports the crate by name (`tests/*.rs` use
`ffhq_diffusion_rs::...`). `src/gpu.rs` is the only module with `unsafe`.

## Decision

Keep **one crate** and express the layers as Rust modules (`core`, `backend`, `tensor`,
`functional`, `autograd`, `nn`, `optim`, `data`, `train`, `checkpoint`, `models`) with the
dependency direction written down in `FRAMEWORK_ARCHITECTURE.md` §3.1 and enforced by
review plus a source-text test (`tests/architecture.rs`, added in F02).

No Cargo workspace, no separate crates for the framework layers, no new dependencies.

## Why

- A workspace split would change every `use ffhq_diffusion_rs::...` path in `src/`, `tests/`
  and the six binaries in one step — the largest possible breaking change, for a property
  (crate boundary) that a module-level check also provides.
- `kernels.rs` (5,667 lines, 149 `pub fn`) must keep the same names as `kernels::*`
  during migration; re-exporting inside one crate is a `pub use`, across crates it is a
  dependency edge that would have to be created and later removed.
- The existing tests and the user's commands (`cargo test --release -- --nocapture`,
  `cargo test --release --test unet`) must keep working unchanged.
- Compile-time layering (private modules) is not needed for correctness here; the
  practical failure mode is an accidental upward `use`, which a text test catches.

## Consequences

- Layer boundaries are a convention plus a test, not the compiler. The test must be kept
  in step when a module is added.
- A future split remains possible: because edges already point one way, a module can be
  moved into its own crate later without changing its internal structure.
- Reversal cost is low (it is a move of `mod` declarations), which is why this is recorded
  as a design decision rather than an irreversible one.
