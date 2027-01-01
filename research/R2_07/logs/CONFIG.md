# R2-07 — commands actually executed

Toolchain: rustc 1.101.0 (4fe83d837 2026-12-22), cargo 1.101.0, installed from
conda-forge through micromamba (the sandbox has no system Rust; `static.rust-lang.org`
is not on the egress allowlist). Linker: the conda `x86_64-conda-linux-gnu-gcc`.

The sandbox has a 1.6 GB memory limit. The `Cargo.toml` release profile
(`lto = "fat"`, `codegen-units = 1`) now runs out of LLVM memory when the whole crate is
built, so the build used the environment overrides below (no source or manifest change):

```
export PATH=<conda env>/bin:$PATH
export CARGO_BUILD_JOBS=1
export CARGO_PROFILE_RELEASE_LTO=thin
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4
```

## Build

```
cargo build --release --offline --lib
cargo build --release --offline --bins
```

## Tests

```
cargo test --release --offline --test r2_07          # 16 tests
cargo test --release --offline --lib r2::cf          # 3 unit tests
cargo test --release --offline --test r2_00 --test r2_01 --test r2_01b \
           --test r2_01c --test r2_04 --test r2_05 --test r2_06
```

## Experiment

```
cargo run --release --offline --bin r2_07 -- research/R2_07/results.json 120 0.02 1,2,3
```

Positional arguments: `out.json`, `epochs`, `lr`, `seeds`. Defaults are
`r2_07_results.json`, 120, 0.02, `1,2,3`. The run takes ~33 s on one core and prints the
manifest digests, the baselines, both learned variants and the calibration numbers.
