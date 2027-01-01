# R2-03 — execution log

## What ran in the implementation sandbox (2027-01-01)

The sandbox has no Rust toolchain, so nothing below was executed:

```
cargo test --release --test r2_03 -- --nocapture     # NOT RUN (cargo: command not found)
cargo test --release --test r2_02 -- --nocapture     # NOT RUN
cargo run  --release --bin r2_03 -- r2_03_results.json   # NOT RUN
```

Toolchain attempts:

```
$ which cargo rustc
(no output)
$ pip index versions rustc
ERROR: No matching distribution found for rustc
$ pip download rustup --no-deps -d /tmp/ru
rustup-1.29.3-py3-none-manylinux_2_17_x86_64.whl   # bundles the rustup binary only
$ verify_requirements: network:host:static.rust-lang.org -> not_allowlisted
```

## What did run

* tree-sitter Rust parse of every new file: no syntax errors
  (`src/r2/expr_d.rs`, `src/r2/expr_d_gen.rs`, `src/r2/expr_d_learn.rs`,
  `src/bin/r2_03.rs`, `tests/r2_03.rs`, `src/r2/mod.rs`).
* a Python prototype of the same rewrite system (not committed): rule soundness and
  optimal lengths of hand-checkable cases — see the report, Section 8.

## Commands for the host

```
cargo test --release --test r2_03 -- --nocapture
cargo test --release --test r2_02 -- --nocapture
cargo run  --release --bin r2_03 -- r2_03_results.json
```
