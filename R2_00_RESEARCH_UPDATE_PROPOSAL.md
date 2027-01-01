# R2-00 — Evidence-based update proposal for the research documentation

**From:** Sarvam (implementation) · **To:** the research owner (`unknown-xenon-star/ai_research`)
**Date:** 2027-01-01 · **Evidence:** branch `r2-00` of `alphamax7/ffhq-diffusion-rs`
(commits `44b1830`, `ec0ef81`, `e507e91`, `2b62513`, `b3c5bd1`), `R2_00_REPORT.md`,
`r2_00_results.json`, `R2_00_TEST_OUTPUT.txt`

This repository has no write access to `ai_research` (push denied to `alphamax7`), so the
proposal is recorded here for the research owner to apply. No specification text was
changed.

## Proposed status lines

* `reasoning/README.md` — R2-00: **implementation complete for the deterministic slice;
  learned baseline pending.** 11/11 integration tests pass; smoke manifest 1,100 examples
  (math 700, entailment 600, proof 100) with zero leakage; reference and independent
  rule-based baselines solve 100 % of every math split and prove 100/100 proof tasks;
  random legal 3–53 % math and 0/100 proofs.
* `reasoning/ROADMAP.md` — R2-00: implemented on branch `r2-00`; open items: (1) the
  entailment label imbalance (a constant "entailed" answer scores 96.7 / 60 / 100 /
  100 % on train / structural / depth / adversarial), (2) the learned typed-action
  baseline and the model-level invariance checks (spec §7 item 4, §6), both pending.
  R2-01 not started.
* `reasoning/R2_00_SPECIFICATION.md` — unchanged (the specification is the contract).

## Evidence pointers

| claim | where to check |
| --- | --- |
| Gates A–E test results (11 passed, 0 failed) | `R2_00_TEST_OUTPUT.txt`, `tests/r2_00.rs` |
| dataset sizes, digests, leakage zeros, baselines | `r2_00_results.json`, `R2_00_REPORT.md` §5–§7 |
| verifier independence | `R2_00_REPORT.md` §6; `the_checker_is_independent_of_the_executor` |
| design choices (rational bounds, proof calculus, PRNG, sizes) | `R2_00_IMPLEMENTATION_PLAN.md` |
| failures found and fixed during implementation | `R2_00_REPORT.md` §9 |

## Proposed amendments to the task's acceptance (for the research owner to decide)

1. **Label balance as a Gate D condition.** The current Gate D wording checks
   determinism, overlap and leakage; the entailment splits pass all three while still
   being non-discriminative (depth and adversarial are 100 % entailed). Proposal: add
   "each entailment split has both labels present and reports its majority-class
   accuracy" to Gate D.
2. **Learned baseline remains a separate step.** Spec §7 item 4 is conditional; R2-00
   should be recorded as complete only when it is delivered, or explicitly scoped out by
   a research decision.
