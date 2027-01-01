# R2-06 — Report: error detection, diagnosis and repair

**Task:** `reasoning/R2_06_TASK.md` (ai_research) · **Branch:** `r2-06` (from `r2-05` at `750a192`) · **Implementation commit:** `b2ff595`
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

R2-06 tests whether a learned model can **detect** an invalid intermediate step of a
reasoning trace, **localise** it, name the violated rule, and **repair** the trace while
keeping the already-valid work. Detection, localisation and repair are scored separately,
and a repair counts only when the independent checker accepts the complete result.

Hypothesis (bounded): a small feed-forward model over the raw structural/numeric features
of a step can tell valid steps from faulty ones well above chance, can localise the
earliest fault, and — steered by a second small model — can re-derive a checker-accepted
continuation; it should stay far from the exact checker, especially on arithmetic faults,
because nothing in its input performs the arithmetic.

This is a bounded synthetic benchmark on a three-variable integer linear derivation
language. Nothing here is evidence of general reasoning or of human error diagnosis.

## 2. Environment (`src/r2/rep.rs`)

**Language.** A *claim* is an integer linear equation `Σ cᵢvᵢ = k` over `x, y, z`
(coefficients and constant in `i32`, normal form: coefficients left, constant right) or
its negation `neq`. Normal form makes equation equality syntactic, so every rule has
exactly one correct result and "the stated claim is wrong" is well defined.

**Rules.** A step states a claim and cites its premises:

| rule | premises | result |
| --- | --- | --- |
| `given(i)` | problem premise `i` | that premise |
| `scale(p, c)`, `c ≠ 0` | `p` | every coefficient and the constant times `c` |
| `addeq(p, q)` / `subeq(p, q)` | two equations | `p + q` / `p − q` |
| `subst(p, q, v)` | `p`, `q` with `q[v] ≠ 0` | `a·p − b·q` with `a = q[v]`, `b = p[v]` — eliminates `v` |
| `solve(p, v)` | `p` with `v` its only nonzero coefficient and `p[v] ∣ p.rhs` | `v = value` |
| `neg(p)` | `p` | the claim with both sides negated |
| `assume` | — | opens a sub-derivation whose hypothesis is the step's own claim |
| `closeraa` | — | closes the innermost block; needs a contradiction inside it; concludes `¬hypothesis` |

**Scopes.** An `assume` hypothesis is visible only inside its block, and a step inside a
block is visible only until the block closes: after `closeraa` at step `k` for a block
opened at `a`, the steps `a..k` are invisible to every later step. A *contradiction* is
`0 = k` with `k ≠ 0`, or `neq[0,0,0;0]`.

**Two independent implementations.**

* `rep::replay` — the reference executor used by the generator: validity, earliest failing
  step, plain-text reason. It never produces a diagnosis category.
* `rep_check::check` — the **independent checker**. It reads only the serialised trace
  text (`claim|rule|premises|args` per line) and the problem, re-implements every rule in
  `i64` with its own arithmetic and its own scope bookkeeping, and returns a structured
  verdict: `valid`, or the **earliest invalid step** with the **violated rule named by a
  diagnosis category** and a one-line explanation. It shares no code with `rep.rs` beyond
  the value types and the text format, and it never sees the generator's fault metadata.
  The test `checker_agrees_with_the_reference_on_every_instance` confirms the two agree on
  all 3300 manifest instances (same validity, same earliest step) and that the checker
  gives the same verdict on the text and on the parsed trace.

**Diagnosis categories (7).** `invalid_operation` (rule not applicable: scale by zero,
solving a non-solvable equation, substituting a variable the equation lacks),
`sign_error` (the stated claim is a sign variant of the rule's result, or the subtraction
is taken in the wrong order, or the scale factor has the wrong sign), `arithmetic_error`
(any other wrong claim), `illegal_inference` (premise not derived yet, wrong premise type,
or a `given` that states another premise), `dropped_premise` (too few premises, or a
`given` citing a premise that does not exist), `wrong_substitution` (the claim is what
substituting a different variable or a different equation gives), `scope_violation`
(citing a step after its block closed, closing a block with no contradiction, or
discharging the wrong conclusion).

**Repair reference** (`rep_repair.rs`). Independent of the learned model: it keeps the
valid prefix, adds `given` steps for the premises, runs exact integer Gaussian elimination
over the available equations (each elimination is one legal `subst` step), and emits
`solve` — or, for a `neq` goal, `assume`, elimination to a contradiction, `closeraa`. It
returns a trace only when `rep_check::check` accepts the complete result. When the goal
claim is not entailed by the premises it returns `None` — the "justified inability to
repair" case.

## 3. Generator, faults and splits (`src/r2/rep_gen.rs`)

**Problems.** A consistent, fully determined system of three equations in `x, y, z`,
triangular up to a random permutation of the variables and of the premises (so the
premise order and the solving order carry no information), with a unique integer
solution. **Valid traces** are built by the canonical derivation: `given`, `solve`,
`given`, `subst`, `solve`, `given`, `subst`, `subst`, `solve` — 2, 5 or 9 steps depending
on how many variables the goal needs.

**Fault injection.** Each fault is a single-step mutation; a mutated trace is accepted
only when the independent checker reports *exactly* the intended earliest step and
category. The classes, their injection and the category they produce:

| class | injection | category |
| --- | --- | --- |
| `invalid_operation` | scale factor 0; `solve` citing an equation that is not solved for the variable; `subst` naming a variable the second premise lacks | `invalid_operation` |
| `sign_error` | the stated claim is one of the three sign variants of the rule's result | `sign_error` |
| `arithmetic_error` | a coefficient or the constant perturbed | `arithmetic_error` |
| `illegal_inference` | citing a step not yet derived, or (for `given`) citing another premise | `illegal_inference` |
| `dropped_premise` | one premise fewer than the rule needs | `dropped_premise` |
| `wrong_substitution` | the step keeps its premises but states the claim a different equation would give | `wrong_substitution` |
| `scope_violation` | citing the closed hypothesis after the block, or discharging the hypothesis instead of its negation | `scope_violation` |

**Hard negatives / ambiguous-but-valid traces.** Valid traces are augmented with 1–8
extra *valid* steps inserted before the goal: a redundant `given`, `neg`, `scale` by −1 or
2, `addeq`/`subeq`, `subst` (including a `subst` whose first premise has coefficient 0 in
the substituted variable, so the result is just a rescaling), `solve` of any available
single-variable equation. Every such step is valid and the trace still ends with the goal.

**Splits** (generator version 1, 3300 instances; digests are of the canonical problem+trace
texts):

| split | n | valid | invalid | raa | hard negatives | multi-fault | repairable | mean len | digest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `train` | 1200 | 248 | 952 | 0 | 193 | 0 | 1200 | 7.2 | `9767dafd3a3c59a5` |
| `val` | 300 | 55 | 245 | 0 | 48 | 0 | 300 | 7.2 | `9ec9178988f356b8` |
| `test` | 300 | 58 | 242 | 0 | 45 | 0 | 300 | 7.3 | `d31a374592e3e8d9` |
| `fault_combo_holdout` | 250 | 0 | 250 | 0 | 0 | 250 | 250 | 7.0 | `5317cf3dce65c4b0` |
| `length_holdout` | 250 | 0 | 250 | 0 | 250 | 0 | 250 | 16.1 | `658387243795b7bc` |
| `structure_holdout` | 250 | 51 | 199 | 250 | 0 | 0 | 250 | 9.8 | `0f1e68e856ee3bef` |
| `position_holdout` | 250 | 0 | 250 | 0 | 0 | 0 | 250 | 7.0 | `d835545047a7031e` |
| `clean_hard` | 300 | 300 | 0 | 135 | 300 | 0 | 300 | 10.3 | `4d00ed7d823ccdb6` |
| `unrecoverable` | 200 | 0 | 200 | 0 | 0 | 0 | 0 | 9.0 | `d3298e097c2fdc0c` |

Fault classes per split (counts in `results.json`): `train`/`val`/`test` carry the six
plain classes only (162/172/160/162/160/136 in `train`); `fault_combo_holdout` has 2–3
faults per trace; `length_holdout` mixes 2-step traces (goal is the first variable) with
14–18-step traces (outside the train range 5–11); `structure_holdout` is the only split
with assumption blocks (51 of its traces are clean), and the only one with
`scope_violation` (32); `position_holdout` puts the fault at step 0 or at the last step;
`clean_hard` is valid only, all with unusual-but-valid steps; `unrecoverable` states a
goal claim the premises contradict (the final `solve` claims a false value), so the repair
reference returns `None`.

Held out relative to `train`: fault combinations, trace lengths, trace structures
(assumption blocks), fault positions, the `scope_violation` class, and the unrecoverable
case. The test `split_separation` asserts each of these, plus unique fingerprints over the
whole manifest.

## 4. Learned systems (`src/r2/rep_learn.rs`)

**Input.** Only the problem and the serialised trace. No feature is a rule evaluation, a
fault label, a split name or a generator field (tested: `no_hidden_labels_in_the_input`
recomputes every feature from the trace text and checks the text names no class).

* **Diagnosis model** — MLP `34 → 32 (tanh) → 8` (1384 parameters): one distribution per
  step over `{valid} ∪ 7 categories`. Features: rule kind (one-hot), argument, the claim's
  coefficients/constant, whether it is a contradiction, the cited premises' coefficients
  and constants, premise count, scope depth, premise availability flags, position and
  trace length. The trace is called invalid when the largest per-step invalid probability
  exceeds 0.5; the location is that step, the category its argmax. Training: cross-entropy
  on the steps up to and including the earliest fault (steps after it have no defined
  label and are excluded), 12 epochs, SGD lr 0.05, seeds 1/2/3, `train` split only.
* **Repair policy** — MLP `27 → 24 (tanh) → 1` (697 parameters) scoring candidate actions
  in a search state (the valid prefix plus derived steps). Candidates: `given` for each
  premise, `solve`, `neg`, `scale` by −1 or 2 on each available claim, and
  `addeq`/`subeq`/`subst` on pairs of available claims that share a variable; duplicates by
  resulting claim are dropped; `assume`/`closeraa` only when the goal is a `neq` claim.
  Trained by imitation: for every valid prefix of every training trace, the target is the
  candidate whose claim is the next step of the trace. Greedy rollout, budget 10 steps.
  **The search never calls the checker**; the checker is only used to score the result.

**Baselines** (same instances, same metric code):

| baseline | detection | localisation | category | repair |
| --- | --- | --- | --- | --- |
| `random_localization` | invalid with probability ½ | uniform over steps | uniform over 7 | none (trace unchanged) |
| `syntax_only` | `rep_check::check_shallow`: premise count, premise availability, scope visibility, premise type — no arithmetic | earliest structural failure | that failure's category | none |
| `exact_checker_no_repair` | the exact checker | exact | exact | trace unchanged |
| `exact_checker_exact_repair` | the exact checker | exact | exact | the exact repair reference |
| `learned` | the diagnosis model | argmax invalid probability | argmax category | policy-guided greedy search |

## 5. Results (measured)

`research/R2_06/results.json`; counts and 95 % Wilson intervals are in the JSON. Learned
numbers are the mean over seeds 1/2/3 with the range in parentheses.

**Detection, localisation, diagnosis.**

| system | split | precision | recall | false alarm | localisation | category |
| --- | --- | --- | --- | --- | --- | --- |
| random | val | 0.835 | 0.539 | 0.473 | 0.098 | 0.012 |
| syntax only | val | 1.000 | 0.269 | 0.000 | 0.269 | 0.269 |
| exact checker | val | 1.000 | 1.000 | 0.000 | 1.000 | 1.000 |
| learned | val | 0.947 (0.902–0.987) | 0.614 (0.571–0.637) | 0.158 (0.036–0.309) | 0.539 (0.494–0.571) | 0.457 (0.445–0.478) |
| learned | test | 0.944 (0.905–0.982) | 0.674 (0.645–0.707) | 0.172 (0.052–0.310) | 0.602 (0.562–0.640) | 0.515 (0.492–0.545) |
| learned | train | 0.956 (0.935–0.971) | 0.666 (0.629–0.714) | 0.121 (0.073–0.190) | 0.605 (0.569–0.645) | 0.536 (0.506–0.562) |

Localisation is measured over all invalid traces (a miss counts as wrong); category is
counted only when the location is exactly right.

**Per-category detection (val, learned vs syntax-only).** Flagged / localised out of n:

| category | n | learned, seed 1 | learned, seed 2 | learned, seed 3 | syntax only |
| --- | --- | --- | --- | --- | --- |
| `dropped_premise` | 35 | 35 / 35 | 35 / 35 | 35 / 35 | 35 / 35 |
| `illegal_inference` | 43 | 40 / 40 | 41 / 40 | 39 / 38 | 31 / 31 |
| `wrong_substitution` | 35 | 22 / 20 | 25 / 21 | 24 / 23 | 0 / 0 |
| `sign_error` | 29 | 20 / 14 | 20 / 13 | 25 / 22 | 0 / 0 |
| `arithmetic_error` | 48 | 16 / 10 | 24 / 19 | 23 / 14 | 0 / 0 |
| `invalid_operation` | 55 | 7 / 2 | 10 / 7 | 10 / 8 | 0 / 0 |

The learned model matches the syntax-only checker on the structural classes and adds
partial detection of the classes that need the numbers — but it finds only 13–18 % of the
`invalid_operation` faults and 33–50 % of the arithmetic ones.

**Repair (fraction of all instances whose output trace the independent checker accepts and
which ends with the goal claim).**

| system | val | test | train |
| --- | --- | --- | --- |
| random / syntax only / exact checker, no repair | 0.183 | 0.193 | 0.207 |
| exact checker + exact repair reference | 1.000 | 1.000 | 1.000 |
| learned | 0.428 (0.357–0.467) | 0.422 (0.347–0.477) | 0.444 (0.394–0.472) |

(The no-repair rows equal the fraction of clean traces: a corrupted trace is rejected.)

**Holdouts.**

| split | precision | recall | false alarm | localisation | category | full repair |
| --- | --- | --- | --- | --- | --- | --- |
| `fault_combo_holdout` | 1.000 | 0.917 (0.896–0.944) | 0.000 | 0.436 (0.424–0.448) | 0.419 (0.416–0.420) | 0.220 (0.192–0.240) |
| `length_holdout` | 1.000 | 0.533 (0.516–0.556) | 0.000 | 0.369 (0.364–0.376) | 0.332 (0.320–0.340) | 0.115 (0.040–0.220) |
| `structure_holdout` | 0.796 | 1.000 | 1.000 | 0.126 (0.090–0.171) | 0.090 (0.085–0.096) | 0.000 |
| `position_holdout` | 1.000 | 0.583 (0.532–0.636) | 0.000 | 0.477 (0.424–0.572) | 0.433 (0.396–0.496) | 0.383 (0.300–0.440) |
| `clean_hard` | — | — | 0.558 (0.540–0.577) | — | — | 0.503 (0.490–0.520) |
| `unrecoverable` | 1.000 | 0.125 (0.085–0.190) | 0.000 | 0.045 (0.000–0.135) | 0.015 (0.000–0.045) | 0.000 |

* `fault_combo_holdout`: detection is fine (a trace with 2–3 faults is still invalid) but
  localisation drops to 0.42–0.45 and the full repair to 0.19–0.24, because only the
  earliest fault is repaired by the greedy search — the later faults remain in the trace.
* `length_holdout`: localisation 0.36–0.38 and full repair 0.04–0.22; the 2-step traces
  have only one possible site and the 14–18-step traces are four times longer than any
  training trace.
* `structure_holdout`: **the learned system fails completely.** It never saw `assume` or
  `closeraa` in training, so it flags every trace of the split as invalid (false alarm
  1.000 on the 51 clean ones) and never produces an accepted repair (full repair 0.000).
  Detection recall is 1.000 only because everything is called invalid.
* `position_holdout`: a fault at step 0 or at the last step is localised in 0.42–0.57.
* `clean_hard`: 54–58 % of the valid but unusual traces are called invalid (false alarm),
  and about half of those still end up with an accepted trace after a pointless repair.
* `unrecoverable`: the model rarely detects the false goal (recall 0.09–0.19) and never
  produces an accepted full repair (0.000, 200/200 correctly without a full repair).

## 6. Interpretation

1. **Detection and localisation are real but weak.** The learned model localises the
   earliest fault in 0.54–0.60 of `val`/`test` traces against 0.07–0.10 for chance and
   0.27–0.34 for the syntax-only checker, and names the right category in 0.46–0.52. It is
   far below the exact checker (1.000).
2. **What it learns is structure, not arithmetic.** It reaches 100 % on `dropped_premise`
   and ~93 % on `illegal_inference` (structural), ~63–70 % on `wrong_substitution`, ~70–85 %
   on `sign_error`, 33–50 % on `arithmetic_error` and only 13–18 % on `invalid_operation`.
   The arithmetic cases need the numbers to be combined; a single-hidden-layer MLP over
   raw coefficients does not do that. This is a negative finding and it is the expected
   one.
3. **Repair is much weaker than the reference.** With the exact checker plus the exact
   repair reference every repairable trace is repaired (1.000 on every split). The learned
   pipeline reaches 0.42–0.47 on `val`/`test`/`train` — better than doing nothing (0.18–0.21,
   which is only the clean traces) but 0.2 above that baseline and 0.55 below the
   reference. Part of the gap is detection (a missed fault is never repaired), part is the
   greedy search (it recovers a valid continuation for about two thirds of the traces it
   does flag).
4. **The held-out structures are not handled at all.** `structure_holdout` shows the
   dependence of the learned system on the training distribution: an unseen rule kind
   (`assume`/`closeraa`) makes every trace look invalid and no repair is produced. This is
   the clearest negative result in the task.
5. **The false-alarm rate is high and seed-dependent** (0.04–0.31 on `val`, 0.54–0.58 on
   the hard-negative split). A 0.5 threshold on a single argmax step is a crude decision
   rule; a better calibrated criterion was not tried.
6. **Unrecoverable cases are almost never recognised.** The model flags only 9–19 % of the
   false-goal traces, and it never produces an accepted full repair for them (which is the
   correct *outcome*, but not because it recognised the impossibility — it simply failed to
   repair).

## 7. Tests (`tests/r2_06.rs`, 12 tests, all passing)

| test | what it checks |
| --- | --- |
| `rule_semantics_hand_checked` | equation arithmetic, contradiction and negation, `scale` by zero, `subst` formula, `solve` cases, sign variants, step and trace text round trip |
| `reference_replay_and_checker_hand_cases` | hand-written valid trace; sign slip, wrong `given`, dropped premise, scale by zero, arithmetic slip, premise not derived, assumption block, closed-scope citation, block closed without contradiction, wrong discharge — each with the expected earliest step and category |
| `checker_agrees_with_the_reference_on_every_instance` | all 3300 instances: reference validity == checker validity, same earliest step, text verdict == parsed verdict, labels match |
| `every_fault_class_occurs_with_its_category` | all seven classes occur; each class maps to its category; every label equals the checker's verdict at the earliest fault |
| `split_separation` | train has no block / no multi-fault / no scope fault; combo has ≥ 2 faults; length holdout outside the train length range; structure holdout all blocks; position holdout fault at step 0 or the last step; unrecoverable not repairable, everything else repairable; clean_hard valid only; unique fingerprints |
| `fault_classes_are_split_as_intended` | the six plain classes occur in train; `scope_violation` occurs only in the structure holdout |
| `repair_reference_is_sound_and_independent` | for every invalid instance the reference either returns a trace the checker accepts that ends with the goal (and keeps the prefix) or returns nothing exactly when the instance is marked unrepairable; > 2000 traces repaired |
| `no_hidden_labels_in_the_input` | the trace text names no class, "fault" or "valid"; features recomputed from the text are identical; predictions are a function of the text |
| `gradients_match_finite_differences` | analytic updates of both models vs central differences, tolerance 1e-4 |
| `baselines_use_comparable_conditions` | exact checker: 0 false alarms, precision/recall/localisation/category 1.0; exact repair repairs every repairable trace; syntax-only: no false alarms, all `dropped_premise`, essentially no arithmetic/sign faults; random drawn from the same instances |
| `learned_smoke_run` | loss falls for both models; the learned system localises > 3× better than chance on `val`; `full ≤ accepted ≤ n`; it is not better than the exact checker |
| `repair_counts_only_when_the_checker_accepts` | a copied corrupted trace is rejected; the reference repair is accepted and ends with the goal; a clean trace needs no repair |

R2 regression tests on this branch: `r2_00` 16 passed, `r2_01` 15, `r2_01b` 11, `r2_01c` 6,
`r2_04` 8 (30.3 s), `r2_05` 11. `r2_02` and `r2_03` are unchanged and still pending, as
recorded in `research/progress.md`.

## 8. Commands actually executed

```text
# toolchain (fresh sandbox): micromamba 2.10.0 from conda-forge, rust 1.101.0,
# gcc_linux-64 16.2.0 as the linker (cc symlinked to x86_64-conda-linux-gnu-gcc)
cargo build --release --lib
cargo build --release --bin r2_06
cargo test --release --test r2_06                              # 12 passed, 0 failed (0.25 s)
cargo test --release --test r2_00 r2_01 r2_01b r2_01c r2_04 r2_05
./target/release/r2_06 research/R2_06/results.json             # 5.3 s, 3300 instances, 9 systems
```

The binary accepts optional overrides (`out.json epochs lr budget seeds`, e.g.
`r2_06 out.json 12 0.05 10 1,2,3`); the committed `results.json` is the default run
(epochs 12, lr 0.05, repair budget 10, seeds 1, 2, 3).

Evidence: `research/R2_06/results.json` (measured results only),
`research/R2_06/logs/experiment_stdout.txt`,
`research/R2_06/logs/r2_06_test_output.txt`.

## 9. Success criteria

| requirement | status |
| --- | --- |
| environment from earlier R2 trace formats (bounded mathematical derivations / proof traces) | met — integer linear derivation traces with an assumption-block rule pair (`rep.rs`) |
| controlled single and multiple faults: invalid operation, sign/arithmetic error, illegal inference, dropped premise, incorrect variable substitution, invalid assumption discharge | met — all six classes plus `sign`/`arithmetic` split, and 2–3-fault traces in `fault_combo_holdout` |
| fault location marked for training only, not exposed at inference | met — the location is used only to build the per-step training labels; no feature and no input field carries it (`no_hidden_labels_in_the_input`) |
| plausible but valid alternative steps as hard negatives | met — `clean_hard` (300 valid traces, all with unusual-but-valid steps) and the augmentation used in every split |
| deterministic checker identifying the earliest invalid step and explaining the violated rule in structured form | met — `rep_check::check`: earliest step + category + explanation |
| repair reference independent of the learned model; checker and repair oracle independent | met — `rep_repair` uses exact elimination only; `rep_check` re-implements the rules from the text |
| a checker message is not treated as an answer | met — the learned repair search never calls the checker; the checker is used only to score the final trace |
| learned system: validity status, location/category, repaired continuation or justified inability | met — diagnosis model + policy-guided search; when the search fails the prefix is returned and the repair is not counted |
| separate detection, localisation and repair metrics | met — §5 and `results.json` |
| prevent access to injected-fault metadata | met (tested) |
| hold out fault combinations, trace lengths, structures, fault positions | met — four holdout splits (§3) |
| include clean traces, multiple faults, ambiguous-but-valid traces, unrecoverable cases | met — clean traces in every split, `clean_hard`, `fault_combo_holdout`, `unrecoverable` |
| compare random localisation, syntax/rule-only checks, the exact checker, learned detection/repair | met — five systems (§4, §5) |
| evaluate without oracle rescue | met — the learned output is scored as produced |
| detection precision/recall, localisation accuracy, repaired-trace checker acceptance, full repair success, false alarms on clean traces, per-split counts across three seeds | met — §5, `results.json` (Wilson intervals, per-category breakdown) |
| generator, checker, repair reference, model, tests, reproducible command, report, JSON, test output, commit hash | met |
| report failures honestly | met — §5–§6 (the model is weak; the structure holdout fails completely) |

## 10. Limitations and unresolved issues

* **The language is small.** Three integer variables, seven rule kinds, one goal claim.
  The learned model's numbers do not transfer to any larger or different trace language.
* **The learned system cannot do arithmetic.** Detection of `arithmetic_error` and
  `invalid_operation` is the weak point (§6.2), and this is a representational limit of the
  feature set plus one tanh hidden layer, not a bug (gradients verified).
* **The repair is greedy and single-path.** A beam search or a learned value function was
  not tried. On multi-fault traces the search repairs the earliest fault only, so the
  later faults remain.
* **The false-alarm threshold (0.5 on the argmax step) is arbitrary** and the false-alarm
  rate varies 0.04–0.31 across seeds on `val`.
* **`structure_holdout` is a zero-shot test** of two unseen rule kinds; a fairer variant
  would include them in training. It is reported as it is.
* **`clean_hard` "full repair" 0.50 is not a success rate**: it counts traces where the
  model false-alarmed, cut the trace and re-derived a valid continuation.
* **The repair reference and the checker share the equation type** (`LinEq`); their rule
  arithmetic is separate code (`i64` in the checker, `i32` in the reference) but they are
  not two independent formalisations of the *specification*.
* **`unrecoverable` is a single construction** (a false final `solve` claim); other
  unrepairable states (e.g. a false goal under a block) are not generated.
* Every result here is on a small synthetic benchmark and says nothing about general
  reasoning.

## 11. Execution status

**COMPLETE_EXECUTED.** No manual execution is required for R2-06. Nothing is left pending.
