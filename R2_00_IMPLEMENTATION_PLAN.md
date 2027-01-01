# R2-00 — Implementation Plan (Phase 0)

**Task:** `reasoning/R2_00_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `344f765`)
**Specification:** `reasoning/R2_00_SPECIFICATION.md` (ai_research `cece5c7`)
**Repository:** `alphamax7/ffhq-diffusion-rs`, branch `r2-00`
**Date:** 2027-01-01

## Repository reconnaissance

* Rust 2021 crate, zero external dependencies, `lto = "fat"`, one `src/lib.rs` with 27
  modules; binaries in `src/bin/`, integration tests in `tests/`, PTX in `ptx/`.
* Toolchain used by the previous milestones: `rustc 1.76.0`, Windows release builds on
  the RTX 3050 host (the sandbox has no Rust toolchain — all builds run on the host).
* Existing tests: 510+ integration tests across 38 files, CPU-only except the
  GPU-gated ones.
* No CI configuration in the repository; test evidence is the captured command output.

## Location

A new, isolated module `src/r2/` (plus `src/bin/r2_00.rs` and `tests/r2_00.rs`). It
touches no diffusion, LLM, K2 or R01 code; the only edit outside the new files is one
line in `src/lib.rs` (`pub mod r2;`) and a README pointer.

| file | contents |
| --- | --- |
| `src/r2/math.rs` | linear-equation state/actions, executor, reference solver, independent rule-based policy, independent checker |
| `src/r2/logic.rs` | formula AST, truth-table semantics, entailment, proof calculus, proof executor, reference proof constructor, independent proof checker |
| `src/r2/generator.rs` | deterministic math / entailment / proof generators, structural splits, fingerprints, leakage audit |
| `src/r2/baseline.rs` | smoke evaluation of the reference, rule-based and random-legal baselines |
| `src/r2/learned.rs` | the learned typed-action scorer: features, linear model, deterministic training |
| `src/bin/r2_00.rs` | the run: manifest, digests, leakage audit, baselines, JSON |
| `tests/r2_00.rs` | Gates A–E tests |

## Recorded design choices (spec §12)

| choice | decision | rationale |
| --- | --- | --- |
| rational arithmetic | the crate's `reasoning::rational::Rational`: `i64` numerator/denominator, `i128` intermediates, gcd-normalized, denominator > 0, zero = 0/1, zero denominator rejected, overflow → `Error::Shape` (never a wrap) | bounded integers are a measured, documented choice: generator coefficients are `|c| ≤ 6` with at most 3 terms per bucket, so `|A|, |B| ≤ 18`, a reciprocal scale divides by `|A| ≤ 18`, and every intermediate stays below ~`10^4` — six orders of magnitude inside `i64`. The independent checker uses its own `i128` fractions, not this type. |
| serialization | canonical text: math state `L[id:kind coeff,...]R[...]`, formula S-expressions `(and (atom 1) (not (atom 2)))`; `SCHEMA_VERSION = 1` in both modules; results as JSON | no serde dependency; canonical text is hashable and round-trips through a parser |
| proof calculus | `AndIntro`, `AndElimLeft`, `AndElimRight`, `ImpElim` (modus ponens); **no assumption scopes** in this slice | the spec allows scopes "only if implemented correctly"; four rules are fully specified and checkable, scopes are deferred |
| proof state | `(premises, derived, goal)`; an action references formulas by their index in `premises ++ derived` (an opaque pointer) | minimal, no binder machinery |
| PRNG | the crate's `SplitMix64`, `SEED = 0x523230303031`; per-split seeds `SEED ^ (0x1000 + i)` (math) and `SEED ^ (0x2000 + i)` (entailment), `SEED ^ 0x3000` (proof); fixed draw order (counts, coefficients, then the id permutation) | deterministic, documented, no floating point |
| generator sizes | math 300/100/100/100/100 (train, structural, compositional, depth, adversarial); entailment 300/100/100/100/100 (train, val, structural, depth, adversarial — `val` added by R2-00A); proof 100 | a modest smoke manifest, chosen after checking uniqueness (semantic fingerprints are deduplicated globally) |
| split design | structural, not random rows: train 1–2 var + 1–2 const per side (integer coefficients); structural holdout has no variable on the right; compositional holdout uses rational coefficients; depth holdout is 3 var + 3 const per side; adversarial adds 2 extra constant terms per side. Entailment: train atoms ≤ 3 depth ≤ 2; structural holdout queries over `iff`/`not`; depth holdout query depth 3; adversarial adds irrelevant premises | the held-out axis is a generator configuration, never a random seed |
| fingerprints | math semantic fingerprint = the reduced pair `(A, B)` of `A x = B`; entailment fingerprint = renaming-invariant query plus sorted renaming-invariant premise texts; structural fingerprint = `lv…lc…rv…rc…` / `p<n>d<depth>` | semantic overlap across splits must be zero; structural overlap is reported (and the structural holdout must not share a shape with train) |
| learned baseline | a linear softmax scorer over 22 id-free candidate features (22 `f64` = 176 bytes), trained by behaviour cloning on the `math/train` reference traces (30 epochs, lr 0.05, zero init, no PRNG), scored by the independent checker on every math split | the spec (§7 item 4) asks for a *small learned typed-action scorer over public state and enumerated candidates* that fits the resource ceiling: 22 parameters, no dependency, deterministic training in well under a second; the reference action is a training label only, never a feature |
| hardware / resource ceiling | CPU only, single thread, < 1 GiB, seconds of runtime | the smoke manifest runs in seconds; no GPU is used |

## Phase map

| phase | deliverable | where |
| --- | --- | --- |
| 0 | this plan | `R2_00_IMPLEMENTATION_PLAN.md` |
| 1 (Gate A) | rational + equation schema, formula AST, semantics | `src/r2/math.rs`, `src/r2/logic.rs`, tests |
| 2 (Gate B) | executors + independent checkers | `math::check`, `logic::check`, tests |
| 3 (Gate D) | deterministic generators, structural splits, leakage audit | `src/r2/generator.rs` |
| 4 (Gate C) | invariance tests | `tests/r2_00.rs` |
| 5 (Gate E) | baselines on the fixed smoke manifest | `src/r2/baseline.rs`, `src/bin/r2_00.rs` |
