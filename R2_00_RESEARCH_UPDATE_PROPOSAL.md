# R2-00 — Evidence-based update proposal for the research documentation

**From:** Sarvam (implementation) · **To:** the research owner (`unknown-xenon-star/ai_research`)
**Date:** 2027-01-01 · **Evidence:** branch `r2-00` of `alphamax7/ffhq-diffusion-rs`
(commits `44b1830`, `ec0ef81`, `e507e91`, `2b62513`, `b3c5bd1`, `c80a1f2`),
`R2_00_REPORT.md`, `r2_00_results.json`, `R2_00_TEST_OUTPUT.txt`

This repository has no write access to `ai_research` (push denied to `alphamax7`), so the
proposal is recorded here for the research owner to apply. No specification text was
changed.

## Proposed status lines

* `reasoning/README.md` — R2-00: **implemented for the deterministic slice; learned
  baseline pending.** 11/11 integration tests pass; smoke manifest 1,100 examples
  (math 700, entailment 600, proof 100) with zero leakage; reference and the independent
  rule-based baseline solve 100 % of every math split and prove 100/100 proof tasks;
  random legal 3–53 % math and 0/100 proofs. **R2-00A** (entailment dataset repair,
  `c80a1f2`) makes every entailment split label-balanced (positive/negative reasoning
  families, counterexample witnesses, a new `val` split, majority-class baseline).
* `reasoning/ROADMAP.md` — R2-00 implemented on branch `r2-00`; R2-00A implemented; the
  learned typed-action baseline (spec §7 item 4) and the model-level invariance checks
  (spec §6, Gate C) are implemented in `src/r2/learned.rs` and `tests/r2_00.rs` and await
  the host run that produces their numbers. R2-01 not started.
* `reasoning/R2_00_SPECIFICATION.md` — unchanged (the specification is the contract).

## R2-00A — entailment dataset repair (proposed status: DONE, pending host run)

The defect recorded in the first R2-00 report (entailment labels 290/10, 60/40, 100/0,
100/0; a constant "entailed" answer scored 96.7 / 60 / 100 / 100 %) is addressed in
`c80a1f2`:

| change | detail |
| --- | --- |
| balanced labels | the desired label alternates over accepted examples, so each split is exactly 50/50; the truth table decides the label and a mismatch is resampled |
| positive families | modus ponens, conjunction intro/elim, disjunction syllogism, modus tollens, implication chain, biconditional, weakening; contraposition and exportation only in `structural_holdout` |
| negative families (counterexamples) | negated conclusion, missing premise, wrong projection, disjunction without its second premise, denying the antecedent, chain without its base, biconditional without its premise, the converse |
| witnesses | every negative example carries a valuation that satisfies all premises and falsifies the query; the tests verify it |
| depth | `depth_holdout` is a four-link chain whose query is a depth-3 formula |
| adversarial | core task plus 1–2 irrelevant premises over fresh atoms |
| new `val` split | train 300 / val 100 / structural 100 / depth 100 / adversarial 100 |
| baseline | majority-class accuracy reported per split (should be 50.0 % everywhere) |

The regenerated manifest and digests are produced by the host run of `r2_00`; the last
pasted run was the pre-R2-00A build, so the new digests are not yet quoted here.

## Evidence pointers

| claim | where to check |
| --- | --- |
| Gates A–E test results (11 passed, 0 failed) | `R2_00_TEST_OUTPUT.txt`, `tests/r2_00.rs` |
| dataset sizes, digests, leakage zeros, baselines | `r2_00_results.json`, `R2_00_REPORT.md` §5–§7 |
| entailment balance and counterexample witnesses | `tests/r2_00.rs::entailment_splits_are_balanced_and_carry_counterexamples` |
| verifier independence | `R2_00_REPORT.md` §6; `the_checker_is_independent_of_the_executor` |
| design choices (rational bounds, proof calculus, PRNG, sizes) | `R2_00_IMPLEMENTATION_PLAN.md` |
| failures found and fixed during implementation | `R2_00_REPORT.md` §9 |

## Proposed amendments to the task's acceptance (for the research owner to decide)

1. **Label balance as a Gate D condition.** The original Gate D wording checks
   determinism, overlap and leakage only; the pre-R2-00A entailment splits passed all
   three while being non-discriminative. R2-00A implements the balance; proposal: write
   "each entailment split has both labels present and reports its majority-class
   accuracy" into Gate D so the condition is explicit.
2. **Learned baseline remains a separate step.** Spec §7 item 4 is conditional; R2-00
   should be recorded as complete only when it is delivered, or explicitly scoped out by
   a research decision.

## R2-00B — learned typed-action baseline (proposed status: implemented, numbers pending host run)

`src/r2/learned.rs` adds the baseline the specification lists as §7 item 4:

* a linear softmax scorer over 22 hand-defined, **id-free** features of `(public state,
  candidate action)` — action type, side, kind, coefficient sign and integer/size flags,
  the pair sum of a combine, and `Stop` in the solved form; no opaque id, no term order,
  no root, no trace position, no split label;
* 22 parameters (176 bytes), zero dependencies, deterministic training: zero init,
  behaviour cloning on the reference traces of `math/train` only, online cross-entropy
  SGD, 30 epochs at lr 0.05;
* the policy takes the argmax over the legal candidates of the current state; rollouts
  are scored by the independent checker, with the same action budget (24) as the other
  math baselines.

Gate C model-level tests now exist: the candidate feature multiset and the argmax action
set are unchanged under opaque-id reassignment; the target mask moves with the ids; the
candidate order does not encode the reference action; and the hidden root/trace are not
model inputs. The learned baseline's scores and the regenerated R2-00A digests are not
quoted until the host run has been pasted back.
