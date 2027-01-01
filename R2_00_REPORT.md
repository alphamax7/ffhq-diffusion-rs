# R2-00 — Implementation Report

**Task:** `reasoning/R2_00_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `344f765`)
**Specification:** `reasoning/R2_00_SPECIFICATION.md` (ai_research `cece5c7`)
**Repository:** `alphamax7/ffhq-diffusion-rs`, branch `r2-00`
**Date:** 2027-01-01

## 1. Commits, toolchain, dependencies

| item | value |
| --- | --- |
| implementation | `44b1830` (slice), `ec0ef81` (type fix), `e507e91` (four test fixes) |
| results + test output | `2b62513`, regenerated at `c8ee297` |
| R2-00A (entailment repair) | `c80a1f2`, `5cce975` |
| R2-00B (learned baseline, Gate C model checks) | `c8ee297` |
| R2-00 closeout (this report) | the commit that adds it, on top of `c8ee297` |
| evidence provenance | supplied Windows release host run (16 passed, 0 failed) plus a Sarvam re-run on Linux x86_64, `rustc 1.75.0`, `cargo 1.65.0`, debug profile, same numbers |
| toolchain | `rustc 1.75.0` (Sarvam re-run); the earlier `rustc 1.76.0` Windows release run was the original host toolchain |
| dependencies | none — the crate has an empty `[dependencies]`; R2-00 adds no crate, no network use, no build script |
| schema versions | `math::SCHEMA_VERSION = 1`, `logic::SCHEMA_VERSION = 1`, `generator::GENERATOR_VERSION = 1` |
| hardware | CPU only, single thread, no GPU; the test suite runs in 0.93 s (debug), the smoke evaluation in about 1 s |

## 2. Architecture and design choices

`src/r2/` is an isolated module (plus `src/bin/r2_00.rs`, `tests/r2_00.rs`); the only
edits outside it are `pub mod r2;` in `src/lib.rs` and a README pointer.

| file | contents |
| --- | --- |
| `math.rs` | `State`/`Term`/`Action` (CombineLikeTerms, MoveTerm, ScaleBothSides, Stop), legality, executor `apply`, `classify` (Unique / NoSolution / InfinitelyMany), canonical reference solver, independently written rule-based policy, and `check` — the independent checker |
| `logic.rs` | `Formula` AST + `to_text`/`parse` + renaming fingerprint, truth-table `entails`, proof calculus (`AndIntro`, `AndElimLeft`, `AndElimRight`, `ImpElim`), `ProofState`, executor, reference proof constructor, rule-based proof policy, `check` — the independent proof checker |
| `generator.rs` | deterministic math / entailment / proof generators, structural splits, semantic and structural fingerprints, leakage audit, per-split SHA-256 digests |
| `baseline.rs` | the fixed smoke evaluation: reference, rule-based, random-legal baselines, scored by the independent checkers |
| `learned.rs` | the small learned typed-action scorer: id-free candidate features, linear softmax model, deterministic behaviour-cloning training on `math/train` |
| `src/bin/r2_00.rs` | the run: manifest, digests, leakage audit, baselines, JSON |

Choices recorded in `R2_00_IMPLEMENTATION_PLAN.md` (Phase 0): bounded `i64`/`i128`
rational arithmetic (the crate's `reasoning::rational::Rational`) with the generator
bounds that keep every intermediate below ~10⁴; canonical text serialization (no serde);
proof calculus without assumption scopes; `SplitMix64` with `SEED = 0x523230303031` and a
fixed draw order; split sizes 300/100/100/100/100 (math), 300/100/100/100 (entailment),
100 (proof); CPU-only resource ceiling.

## 3. Schema and task semantics

* **Math** — a state is a left and a right list of terms `(id, kind, coeff)`; zero terms
  are never stored; ids are opaque pointers. `CombineLikeTerms` merges two same-kind terms
  of one side (fresh id `max(id)+1`, removed when the sum is zero); `MoveTerm` transfers
  and negates; `ScaleBothSides` is legal only when the selected term is a nonzero variable
  term on the left and the only variable term of the **whole** equation (constants may
  remain anywhere); `Stop` only in the canonical solved form `x = c` (`x = 0` has an empty
  right side). The terminal classification covers unique solution, no solution
  (`0x = b`, `b ≠ 0`) and infinitely many (`0x = 0`).
* **Logic** — propositional AST (`Atom`, `Not`, `And`, `Or`, `Implies`, `Iff`), exhaustive
  truth-table entailment over the finite atom set, and a proof state `(premises, derived,
  goal)` whose actions reference formulas by index in `premises ++ derived`. Entailment
  labels and proof-construction success are separate: a goal can be entailed and still
  not derivable by this four-rule calculus.

## 4. Commands and actual output

```
cargo test --test r2_00 -- --nocapture
cargo run --bin r2_00 -- r2_00_results.json
```

Provenance: the supplied Windows release host run reported **16 passed, 0 failed** and
the same numbers as the run below; this run was reproduced by Sarvam on Linux x86_64
(rustc 1.75.0, cargo 1.65.0, debug profile) from commit `c8ee297` and is captured in
`R2_00_TEST_OUTPUT.txt` together with the full `r2_00` stdout. The numbers agree
(loss 1.5466 → 0.1226, 300/300 and 100/100 learned rows, 150/150 and 50/50 balance,
all-zero leakage), so the code at `c8ee297` reproduces the supplied result exactly. A
second Windows release run at `890130a` (`cargo test --release --test r2_00`: 16 passed,
0 failed, 0.41 s) reproduced the same digests, balance and learned rows (timings on the
host: train 0.084 s, eval 0.008 s).

Tests: **16 passed; 0 failed; 0 ignored** (0.93 s). The first run of the suite (pre-R2-00A)
failed 4 tests; those failures and their fixes are recorded in §9.

Smoke evaluation (from the committed `r2_00_results.json`, regenerated by this run):

```
math/train 300  structural 100  compositional 100  depth 100  adversarial 100
entail/train 300  val 100  structural 100  depth 100  adversarial 100
proof/train 100
leakage: duplicate_ids=0 semantic_cross_split=0 semantic_duplicates=0
         structural_holdout_overlap=0 visible_root_leaks=0 visible_trace_leaks=0
```

## 5. Dataset: splits, sizes, hashes

| split | n | digest (SHA-256) |
| --- | ---: | --- |
| math/train | 300 | `c7e1cc8f777fe502f3c4bd766e84cf1849e1113a0148a12d5ea5966d78b2d4fb` |
| math/structural_holdout | 100 | `7391dfc6eaf1a400660184c990e7883adb0daecb047dcf75ef4780cade6ba687` |
| math/compositional_holdout | 100 | `50ab2bac5770f15c4c108326692daf2d0263621de72c329b447d151f059752c3` |
| math/depth_holdout | 100 | `b74136d31585e1d4b39a55734a15900e94c84cab31978b49ac4a57de32dd7a01` |
| math/adversarial | 100 | `aee94f6fca459066acafeebb8dd119990509efa4d8a3b119e1f994b95bc930a3` |
| entail/train | 300 | `c179d777bd9ef10e336d196093b6f0c1b94885dd866f2cac3c751283afc102e2` |
| entail/val | 100 | `8873e7acd9559f2c6767138d5447be4f9ff26a13cb5a2030499cb0cd6f932be8` |
| entail/structural_holdout | 100 | `8fd57ec672764e8eb55e0e93fac250a482fc2d7c3f3bd14d37f1c4f49af1dbd9` |
| entail/depth_holdout | 100 | `b26a1e99b4f599f71eb6d3abbc119dd4de434e66f51a800942907716c3e966e8` |
| entail/adversarial | 100 | `6240f27efae6d078696412af45cde4b8aad0088acc7981ee888549d4adc2599a` |

Regeneration is deterministic: `the_manifest_is_deterministic_and_leak_free` regenerates
the whole manifest and compares every split digest. Uniqueness: semantic fingerprints are
deduplicated **globally** across all math splits (and across all entailment splits), so
the reported `semantic_cross_split = 0` and `semantic_duplicates = 0` hold by
construction, and `structural_holdout_overlap = 0` shows the structural holdout shares no
shape with train. Entailment label balance (R2-00A: positive/negative reasoning families,
alternating desired label, truth table decides the label, counterexample witness on every
negative, shuffled order):

| split | entailed | not entailed | majority-class accuracy |
| --- | ---: | ---: | ---: |
| entail/train | 150 | 150 | 50.0 % |
| entail/val | 50 | 50 | 50.0 % |
| entail/structural_holdout | 50 | 50 | 50.0 % |
| entail/depth_holdout | 50 | 50 | 50.0 % |
| entail/adversarial | 50 | 50 | 50.0 % |

## 6. Verifier independence and false-accept / false-reject evidence

* **Independence.** `math::check` carries its own `i128` fraction type and its own
  legality and transition code; `logic::check` re-derives rule conclusions from canonical
  text. Neither calls the executor, the legality function, the reference solver or the
  reference proof constructor — asserted at source level by
  `the_checker_is_independent_of_the_executor`, which scans the `check` modules for those
  calls. Shared code: the plain data types (`State`, `Action`, `Formula`, `ProofState`),
  the crate's `Rational` only at the boundary (`Frac::of` / `to_rational`), and the
  parser/serializer.
* **False rejects on the smoke manifest: 0.** The checker accepted 700/700 math reference
  traces and 700/700 rule-based traces (every solved rollout is scored by the checker,
  not by the executor), 100/100 learned-policy traces, and 100/100 reference proofs and
  100/100 rule-based proofs.
* **False accepts: 0 observed.** The test suite feeds 12 corrupted cases and all are
  rejected: math — trace without Stop, action after Stop, unknown id, mismatched-kind
  combine, premature Stop, a scale while a second variable remains, an altered successor
  state (`check_transition`); proof — index out of range, `AndElimLeft` on a
  non-conjunction, `Finish` before the goal, a corrupted `AndElimLeft` proof, swapped
  modus-ponens premises. In addition all 100 random proof rollouts were rejected
  (0/100 proved).

## 7. Baselines and denominators (fixed smoke manifest)

Math, action budget 24, equations per split:

| split | reference | rule-based | random legal | learned | mean steps (ref) |
| --- | ---: | ---: | ---: | ---: | ---: |
| math/train (300) | 300 (100 %) | 300 (100 %) | 81 (27.0 %) | 300 (100 %) | 7.72 |
| math/structural_holdout (100) | 100 (100 %) | 100 (100 %) | 53 (53.0 %) | 100 (100 %) | 4.85 |
| math/compositional_holdout (100) | 100 (100 %) | 100 (100 %) | 25 (25.0 %) | 100 (100 %) | 7.81 |
| math/depth_holdout (100) | 100 (100 %) | 100 (100 %) | 3 (3.0 %) | 100 (100 %) | 13.54 |
| math/adversarial (100) | 100 (100 %) | 100 (100 %) | 20 (20.0 %) | 100 (100 %) | 9.67 |

Invalid actions 0 and budget-outs 0 for the reference, rule-based and learned policies on
every split; the random policy spends its budget (219/300, 47/100, 75/100, 97/100,
80/100 budget-outs).

Entailment (truth-table label; random and majority-class answer baselines):

| split | truth table | random | majority class |
| --- | ---: | ---: | ---: |
| entail/train (300) | 300 (100 %) | 155 (51.7 %) | 150 (50.0 %) |
| entail/val (100) | 100 (100 %) | 50 (50 %) | 50 (50 %) |
| entail/structural_holdout (100) | 100 (100 %) | 48 (48 %) | 50 (50 %) |
| entail/depth_holdout (100) | 100 (100 %) | 54 (54 %) | 50 (50 %) |
| entail/adversarial (100) | 100 (100 %) | 50 (50 %) | 50 (50 %) |

Proof tasks (budget 8, 100 tasks): reference 100/100 (239 actions), rule-based 100/100
(277 actions), random legal 0/100 (800 actions, 100 budget-outs).

**Learned baseline (spec §7 item 4).** `src/r2/learned.rs` is a linear softmax scorer
over a fixed 22-dimensional, id-free feature vector of `(public state, candidate
action)`; 22 `f64` parameters (176 bytes), zero dependencies, deterministic training
(zero init, samples in manifest order, online cross-entropy SGD, 30 epochs at lr 0.05 on
the reference traces of `math/train` only — the reference action is the training *label*,
never a feature). The policy enumerates the legal candidates of the current state, scores
them and takes the argmax; every rollout is scored by the independent checker.

Smoke run (JSON `learned` object): 300 training examples, 2,316 states, 11,510 candidate
evaluations, loss **1.5466 → 0.1226**, training 0.37 s, evaluation of all five math splits
0.026 s, 22 parameters (176 bytes). Solved: 300/300 train and 100/100 on each of
structural, compositional, depth and adversarial — invalid actions 0, budget-outs 0.

This is a 22-parameter linear model over hand-defined features. Its 100 % smoke scores
show that the fixed small benchmark is easy for it; they are **not** evidence of a
general reasoning model.

## 8. Gate table

| gate | status | evidence |
| --- | --- | --- |
| A — schema and semantics | **PASS** | rational normalization/arithmetic, three-way terminal classification, action schema validation, formula semantics and AST round trip, renaming fingerprint (3 tests) |
| B — executor and independent checker | **PASS** | reference traces verify and substitute; 12 corrupted cases rejected; source-level independence test; checker accepted 700/700 math + 100/100 learned + 200/200 proof valid traces |
| C — invariance | **PASS** | opaque-id reassignment and term reordering preserve legality, successor signature, classification and trace length; atom renaming preserves entailment and fingerprint; model level: candidate feature multiset and argmax action set unchanged under id renaming, target mask moves with the ids, candidate order does not encode the reference action, hidden root/trace are not model inputs (4 tests) |
| D — dataset integrity | **PASS** | deterministic regeneration; zero duplicate ids, zero semantic cross-split overlap, zero structural-holdout overlap, zero visible-root/trace leaks; every entailment split balanced 50/50 with verified counterexample witnesses |
| E — baseline reproducibility | **PASS** | reference, rule-based, random legal and learned baselines all run on the fixed manifest with reported denominators, budgets, invalid actions and budget-outs; learned model measured (22 parameters, 176 bytes, 0.37 s train, 0.026 s eval) |

## 9. Failures found and fixed during implementation

* `math_config` returned the coefficient bound as `usize` while `build_state` took `i64`
  (compile error) — fixed in `ec0ef81`.
* First test run: 4 failures — (1) `reference_proof` re-derived `And(A,A)` forever and
  returned `None`; (2) `rule_based_proof_next` did the same and proved 99/100;
  (3) a wrong depth assertion in the test (the formula has depth 2, not 3); (4) the leak
  check was a digit-substring test and counted 21 false leaks. Fixed in `e507e91`.

## 10. Limitations, deviations, unresolved defects

1. **Entailment label imbalance (fixed in R2-00A, `c80a1f2`).** The original generator's
   "entailed" families dominated (train 290/10, structural 60/40, depth 100/0,
   adversarial 100/0). R2-00A replaced the families with explicit positive/negative
   reasoning patterns, alternates the desired label, lets the truth table decide and
   rejects a mismatch, shuffles the split, adds a `val` split and gives every negative
   example a verified counterexample witness. Every split is now exactly 50/50 and the
   majority-class baseline is 50.0 % everywhere.
2. **Learned baseline is a 22-parameter linear model over hand-defined features.** It has
   no embedding and no tree structure; it is a typed-action scorer, not a reasoning
   model. Entailment has no learned baseline (truth table, random and majority-class
   only); spec §7 item 5 (a direct-answer baseline) is optional and not implemented.
3. **Proof calculus without assumption scopes** — deliberately deferred; the calculus is
   not complete for propositional logic and no completeness claim is made.
4. **Bounded rationals** — `i64` numerator/denominator with `i128` intermediates; the
   generator bounds keep every value far inside the range, but an external input outside
   those bounds can overflow (reported as `Error::Shape`, never silently wrapped).
5. **Proof-task traces** may contain one redundant step (`AndIntro(A, A)`) before the
   useful one; the checker accepts them, the reference traces are not minimal.
6. No CI in the repository: the evidence is the captured command output in
   `R2_00_TEST_OUTPUT.txt` and the committed `r2_00_results.json`.

## 11. Status and single next recommended action

**R2-00: implementation evidence complete, pending research review.** Gates A–E pass with
the evidence above; the artifacts (report, `R2_00_TEST_OUTPUT.txt`, `r2_00_results.json`)
agree and were produced by one run at `c8ee297`.

Single next recommended action: research review of this closeout, then R2-01 (exact
expression evaluation and learned action selection) per
`reasoning/R2_01_SARVAM_IMPLEMENTATION_TASK.md`.
