# R2-08 — execution configuration

**Date:** 2027-01-02
**Host:** implementation sandbox — Debian 12 (bookworm), x86_64, no GPU, 1.6 GB memory
limit, 300 s ceiling per command.

## Toolchain

| item | value |
| --- | --- |
| rustc | 1.101.0 (4fe83d837 2026-12-22) |
| cargo | 1.101.0 (6b5fa4792 2026-12-16) |
| source | conda-forge via `micromamba` (rust-1.101.0-h02f4f8b_1), linker = the conda gcc |
| crate dependencies | none — `Cargo.toml` is unchanged |

## Environment overrides (sandbox memory limit only)

```
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
```

Without them the fat-LTO release build of the whole crate aborts with
`rustc-LLVM ERROR: out of memory` inside the 1.6 GB limit. A host with more memory builds
the committed `Cargo.toml` as-is.

## Commands

```
cargo test --release --test r2_08 -- --nocapture --test-threads=1
cargo run  --release --bin r2_08 -- research/R2_08/results.json 40 0.05 1,2,3
cargo test --release --test r2_04      # regression
cargo test --release --test r2_05      # regression
cargo test --release --test r2_06      # regression
cargo test --release --test r2_07      # regression
```

`r2_08` positional arguments: `[out.json] [epochs] [lr] [seeds]`; defaults
`r2_08_results.json 40 0.05 1,2,3`.

## Measured cost

| step | time |
| --- | --- |
| manifest (2000 instances, oracle build per candidate) | < 0.1 s |
| independent checker over 2000 reference traces | < 0.1 s |
| baselines over 2000 instances (4 baselines) | < 1 s |
| imitation data collection (600 train instances, 5982 samples) | 0.1 s |
| training, one seed (40 epochs, 70 720 candidate rows) | 5.8 s |
| whole experiment, three seeds | 18.7 s |
| peak resident memory (VmHWM) | 32 264 KiB (31.5 MiB) |

## Outputs

* `research/R2_08/results.json` — measured results only.
* `research/R2_08/logs/test_output.txt` — the 20 focused tests.
* `research/R2_08/logs/regression_output.txt` — the R2 regression suites.
* `research/R2_08/logs/experiment_output.txt` — the full experiment run.
