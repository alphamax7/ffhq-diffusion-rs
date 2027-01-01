# R2 programme — progress record

Central progress table for the R2 reasoning programme in
`alphamax7/ffhq-diffusion-rs`. Specifications live in
`unknown-xenon-star/ai_research` (`reasoning/R2_XX_TASK.md`).

Authorized sequence: **R2-02 → R2-03 → R2-04 → R2-05 → R2-06 → R2-07 → R2-08 → R2-09 →
R2-10 → R2-11 → R2-12 → R2-13 → R2-14**. Do not skip a task; stop after R2-14.

| Task | Implementation | Build/tests | Experiment | Overall status | Commit |
| --- | --- | --- | --- | --- | --- |
| R2-00 | done | passed (16 tests, host run) | executed | COMPLETE_EXECUTED | `59dffc0` |
| R2-01 | done | passed (15 tests, host run) | executed | COMPLETE_EXECUTED | `9e99952` |
| R2-01B | done | passed (11 tests, host run) | executed | COMPLETE_EXECUTED | `1879fd0` |
| R2-01C | done | passed (host run) | executed | COMPLETE_EXECUTED | `4096105` |
| R2-02 | done | not compiled in the implementation sandbox | **pending host execution** | COMPLETE_IMPLEMENTATION_ONLY | `f6988e5` |
| R2-03 | done | not compiled in the implementation sandbox | **pending host execution** | COMPLETE_IMPLEMENTATION_ONLY | see the `r2-03` branch tip |
| R2-04 | not started | — | — | — | — |

## Per-task records

| Task | Report | Evidence |
| --- | --- | --- |
| R2-00 | `R2_00_REPORT.md` (repo root) | `R2_00_TEST_OUTPUT.txt`, `r2_00_results.json` |
| R2-01 | `R2_01_REPORT.md` | `R2_01_TEST_OUTPUT.txt`, `r2_01_results.json` |
| R2-01B | `R2_01B_REPORT.md` | `R2_01B_TEST_OUTPUT.txt`, `r2_01b_results.json`, `R2_01B_AUDIT_REPORT.md`, `r2_01b_audit.json` |
| R2-01C | `R2_01C_REPORT.md` | `R2_01C_TEST_OUTPUT.txt`, `r2_01c_results.json`, `R2_01C_DESIGN.md` |
| R2-02 | `R2_02_REPORT.md` | none yet — the experiment is pending |
| R2-03 | `research/R2_03/R2_03_REPORT.md` | `research/R2_03/logs/EXECUTION_LOG.md`; no results JSON yet |

## Findings so far

* R2-00: the vertical slice (exact rational linear equations, propositional logic)
  passed gates A–E; the learned typed-action scorer is a small linear softmax.
* R2-01: local reductions on a constant expression tree are solved by a fixed action
  preference — the task was saturated.
* R2-01B: a non-saturating action set (a commutable swap that never helps) with a finite
  budget and a set-valued objective; the learned model separates progress from no-op
  swaps on all six splits and three seeds.
* R2-01C: state-dependent prices and a budget make the useful action depend on the tree
  and the budget; the encoder beats a bias-only baseline on every split and seed.
* R2-02: blocks-world planning with an exact BFS oracle; implemented, results pending.
* R2-03: multi-step algebraic derivation with variables; implemented, results pending.
  The rewrite system is linear (multiplication by constants, division by nonzero
  constants only) and every action preserves the affine difference `lhs - rhs` up to a
  nonzero rational factor.

## Outstanding user actions

1. **R2-02 experiment** — run on a host with a Rust toolchain:
   `cargo test --release --test r2_02 -- --nocapture` and
   `cargo run --release --bin r2_02 -- r2_02_results.json`; commit the results and fill
   Section 5 of `R2_02_REPORT.md`.
2. **R2-03 experiment** — same host:
   `cargo test --release --test r2_03 -- --nocapture`,
   `cargo test --release --test r2_02 -- --nocapture`,
   `cargo run --release --bin r2_03 -- r2_03_results.json`; commit the results, the test
   output and fill Section 9 of `research/R2_03/R2_03_REPORT.md`.
3. R2-04 and later: not started; they follow the authorized sequence once the R2-03
   implementation is reviewed (the R2-03 *results* are not a dependency of R2-04's
   implementation).

## Known limitations

* The implementation sandbox has no Rust toolchain and cannot reach
  `static.rust-lang.org`; R2-02 and R2-03 code was written and syntax-checked
  (tree-sitter) but never compiled there.
* R2-03's oracle is exact only within its search cap; instances beyond the cap are
  dropped by the generator.
