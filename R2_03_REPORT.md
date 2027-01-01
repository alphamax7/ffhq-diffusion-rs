# R2-03 — pointer

The full R2-03 record is [`research/R2_03/R2_03_REPORT.md`](research/R2_03/R2_03_REPORT.md)
with the execution log in `research/R2_03/logs/EXECUTION_LOG.md` and the central
programme table in [`research/progress.md`](research/progress.md).

**Status: COMPLETE_IMPLEMENTATION_ONLY — the experiment has not been executed.**

Branch `r2-03`, based on `r2-02` (`f6988e5`). New code: `src/r2/expr_d.rs`,
`src/r2/expr_d_gen.rs`, `src/r2/expr_d_learn.rs`, `src/bin/r2_03.rs`, `tests/r2_03.rs`.

```
cargo test --release --test r2_03 -- --nocapture
cargo run  --release --bin r2_03 -- r2_03_results.json
```
