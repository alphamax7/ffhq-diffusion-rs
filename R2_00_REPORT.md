# R2-00 — Implementation Report

**Task:** `reasoning/R2_00_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `344f765`)
**Specification:** `reasoning/R2_00_SPECIFICATION.md` (ai_research `cece5c7`)
**Repository:** `alphamax7/ffhq-diffusion-rs`, branch `r2-00`
**Date:** 2027-01-01

## 1. Commits, toolchain, dependencies

| item | value |
| --- | --- |
| implementation | `44b1830` (slice), `ec0ef81` (type fix), `e507e91` (four test fixes) |
| results + test output | `2b62513` |
| this report | the commit that adds it, on top of `2b62513` |
| toolchain | `rustc 1.76.0`, `cargo` release profile (`lto = "fat"`), Windows host (the crate's tested toolchain) |
| dependencies | none — the crate has an empty `[dependencies]`; R2-00 adds no crate, no network use, no build script |
| schema versions | `math::SCHEMA_VERSION = 1`, `logic::SCHEMA_VERSION = 1`, `generator::GENERATOR_VERSION = 1` |
| hardware | CPU only, single thread, no GPU; the test suite runs in 0.37 s, the smoke evaluation in seconds |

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
cargo test --release --test r2_00 -- --nocapture
cargo run --release --bin r2_00 -- r2_00_results.json
```

Tests (full output in `R2_00_TEST_OUTPUT.txt`): **11 passed; 0 failed; 0 ignored**
(0.37 s). The first run of the suite failed 4 tests; the failures and their fixes are
recorded in §9.

**Pending a fresh run.** That captured output is the pre-R2-00A build. The tree now also
holds the R2-00A changes (balanced entailment splits, `val` split, counterexample
witnesses, majority-class baseline — 1 test) and the learned-baseline work
(`learned.rs` — 4 tests), i.e. 16 tests in total; none of them has been compiled or run
yet. Everything in §5–§7 below is the pre-R2-00A numbers and must be replaced from the
next host run.

Smoke evaluation (from the committed `r2_00_results.json`):

```
math/train 300  structural 100  compositional 100  depth 100  adversarial 100
entail/train 300  structural 100  depth 100  adversarial 100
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
| entail/train | 300 | `3d2b3c98e18d3f2902947cb44d09ea83646a2e52b7ddd645209bcafb097935fd` |
| entail/structural_holdout | 100 | `c6eaf9c4cb73a61cfd392fb311e731f6f1d3f7741d5907e9cd447715c510589a` |
| entail/depth_holdout | 100 | `c63138ec5e9ad8ee102b82ba9553292831309d995bf4069c7a5b6396695174fd` |
| entail/adversarial | 100 | `4307ea3c7809998521dfb82b3cec711c0181c3ff6033d9fe645c55cf1c22c559` |

Regeneration is deterministic: `the_manifest_is_deterministic_and_leak_free` regenerates
the whole manifest and compares every split digest. Uniqueness: semantic fingerprints are
deduplicated **globally** across all math splits (and across all entailment splits), so
the reported `semantic_cross_split = 0` and `semantic_duplicates = 0` hold by
construction, and `structural_holdout_overlap = 0` shows the structural holdout shares no
shape with train. Entailment label balance:

| split | entailed | not entailed | majority-class accuracy |
| --- | ---: | ---: | ---: |
| entail/train | 290 | 10 | 96.7 % |
| entail/structural_holdout | 60 | 40 | 60.0 % |
| entail/depth_holdout | 100 | 0 | 100.0 % |
| entail/adversarial | 100 | 0 | 100.0 % |

**This is a defect** — see §10.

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
  not by the executor), and 100/100 reference proofs and 100/100 rule-based proofs.
* **False accepts: 0 observed.** The test suite feeds 12 corrupted cases and all are
  rejected: math — trace without Stop, action after Stop, unknown id, mismatched-kind
  combine, premature Stop, a scale while a second variable remains, an altered successor
  state (`check_transition`); proof — index out of range, `AndElimLeft` on a
  non-conjunction, `Finish` before the goal, a corrupted `AndElimLeft` proof, swapped
  modus-ponens premises. In addition all 100 random proof rollouts were rejected
  (0/100 proved).

## 7. Baselines and denominators (fixed smoke manifest)

Math, action budget 24, equations per split:

| split | reference | rule-based | random legal | mean steps (ref) |
| --- | ---: | ---: | ---: | ---: |
| math/train (300) | 300 (100 %) | 300 (100 %) | 81 (27.0 %) | 7.72 |
| math/structural_holdout (100) | 100 (100 %) | 100 (100 %) | 53 (53.0 %) | 4.85 |
| math/compositional_holdout (100) | 100 (100 %) | 100 (100 %) | 25 (25.0 %) | 7.81 |
| math/depth_holdout (100) | 100 (100 %) | 100 (100 %) | 3 (3.0 %) | 13.54 |
| math/adversarial (100) | 100 (100 %) | 100 (100 %) | 20 (20.0 %) | 9.67 |

Invalid actions 0 and budget-outs 0 for both deterministic baselines on every split; the
random policy spends its budget (219/300, 47/100, 75/100, 97/100, 80/100 budget-outs).

Entailment (truth-table label; random answer baseline):

| split | truth table | random |
| --- | ---: | ---: |
| entail/train (300) | 300 (100 %) | 151 (50.3 %) |
| entail/structural_holdout (100) | 100 (100 %) | 50 (50 %) |
| entail/depth_holdout (100) | 100 (100 %) | 50 (50 %) |
| entail/adversarial (100) | 100 (100 %) | 50 (50 %) |

Proof tasks (budget 8, 100 tasks): reference 100/100 (239 actions), rule-based 100/100
(277 actions), random legal 0/100 (800 actions, 100 budget-outs).

**Learned baseline (spec §7 item 4).** `src/r2/learned.rs` is a linear softmax scorer
over a fixed 22-dimensional, id-free feature vector of `(public state, candidate
action)`; 22 `f64` parameters (176 bytes), zero dependencies, deterministic training
(weights start at zero, samples in manifest order, online cross-entropy SGD, 30 epochs at
lr 0.05 on the reference traces of `math/train` only — the reference action is the
training *label*, never a feature, and no root, trace position or split label is a
feature). The policy enumerates the legal candidates of the current state, scores them
and takes the argmax; each rollout is scored by the independent checker like every other
baseline. The feature table and the training loop are documented at the top of
`learned.rs`.

The numbers for this baseline are produced by the host run of
`cargo run --release --bin r2_00 -- r2_00_results.json` (the JSON `learned` object:
parameters, model bytes, epochs, loss before/after training, train/eval seconds and the
per-split rows). **They are not quoted here yet** — the run has not been pasted back, so
no learned-baseline score is claimed. The model-level invariance checks (candidate
features, target masks, argmax action under opaque-id reassignment, candidate ordering)
are in `tests/r2_00.rs` and are likewise pending that run.

## 8. Gate table

| gate | status | evidence |
| --- | --- | --- |
| A — schema and semantics | **PASS** | rational normalization/arithmetic, three-way terminal classification, action schema validation, formula semantics and AST round trip, renaming fingerprint (3 tests) |
| B — executor and independent checker | **PASS** | reference traces verify and substitute; 12 corrupted cases rejected; source-level independence test; checker accepted 700/700 math + 200/200 proof valid traces |
| C — invariance | **PASS (implemented parts); model-level checks pending the host run** | opaque-id reassignment and term reordering preserve legality, successor signature, classification and trace length; atom renaming preserves entailment and fingerprint. Model level: `learned_candidate_features_are_id_free_and_permutation_consistent` (feature multiset and argmax action set unchanged under id renaming, target mask moves with the ids), `candidate_order_does_not_encode_the_reference_action`, `learned_features_use_only_the_public_state` |
| D — dataset integrity | **PASS, with a documented defect** | deterministic regeneration; zero duplicate ids, zero semantic cross-split overlap, zero structural-holdout overlap, zero visible-root/trace leaks. **Defect:** entailment labels are heavily imbalanced (§10) |
| E — baseline reproducibility | **PASS for the deterministic baselines; learned baseline implemented, scores pending the host run** | all baselines run on the fixed manifest; denominators, budgets, invalid actions and budget-outs reported. The learned scorer is implemented and evaluated by the same `eval_math` loop with the same budget and the independent checker; its numbers are in the `learned` object of `r2_00_results.json` |

## 9. Failures found and fixed during implementation

* `math_config` returned the coefficient bound as `usize` while `build_state` took `i64`
  (compile error) — fixed in `ec0ef81`.
* First test run: 4 failures — (1) `reference_proof` re-derived `And(A,A)` forever and
  returned `None`; (2) `rule_based_proof_next` did the same and proved 99/100;
  (3) a wrong depth assertion in the test (the formula has depth 2, not 3); (4) the leak
  check was a digit-substring test and counted 21 false leaks. Fixed in `e507e91`.

## 10. Limitations, deviations, unresolved defects

1. **Entailment label imbalance (defect).** The generator's "entailed" families dominate:
   train 290/10, structural 60/40, depth 100/0, adversarial 100/0. A constant
   "entailed" answer therefore scores 96.7 % / 60 % / 100 % / 100 % — the entailment
   splits are not discriminative and the random baseline (~50 %) understates the trivial
   baseline. Fix: add non-entailed variants to every family (e.g. drop or flip one
   premise) and re-freeze the manifest. Not fixed in this increment because it changes
   the frozen digests and needs another run.
2. **Learned baseline: implemented, scores not yet reported here.** The scorer is a
   linear model over hand-defined features (no embedding, no transformer); its accuracy
   on the smoke manifest comes from the host run and is not quoted until it has been
   pasted back. Entailment has no learned baseline (only the truth table, random and
   majority-class baselines); spec §7 item 5 (a direct-answer baseline) is optional and
   not implemented.
3. **Proof calculus without assumption scopes** — deliberately deferred; the calculus is
   not complete for propositional logic and no completeness claim is made.
4. **Bounded rationals** — `i64` numerator/denominator with `i128` intermediates; the
   generator bounds keep every value far inside the range, but an external input outside
   those bounds can overflow (reported as `Error::Shape`, never silently wrapped).
5. **Proof-task traces** may contain one redundant step (`AndIntro(A, A)`) before the
   useful one; the checker accepts them, the reference traces are not minimal.
6. No CI in the repository: the evidence is the captured command output in
   `R2_00_TEST_OUTPUT.txt` and the committed `r2_00_results.json`.

## 11. Single next recommended action

Run `cargo test --release --test r2_00 -- --nocapture` and
`cargo run --release --bin r2_00 -- r2_00_results.json` on the host, paste the output
back, and record in this report the regenerated R2-00A manifest digests (balanced
entailment splits, `val` split, counterexample witnesses), the majority-class numbers and
the learned-baseline rows. That closes the last two open items of the task.
