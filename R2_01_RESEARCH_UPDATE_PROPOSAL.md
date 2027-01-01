# R2-01 — Evidence-based update proposal for the research documentation

**From:** Sarvam (implementation) · **To:** the research owner (`unknown-xenon-star/ai_research`)
**Date:** 2027-01-01 · **Evidence:** branch `r2-00` of `alphamax7/ffhq-diffusion-rs`
(commits `59dffc0` R2-00 closeout, and the R2-01 commit), `R2_01_REPORT.md`,
`r2_01_results.json`, `R2_01_TEST_OUTPUT.txt`

This repository has no write access to `ai_research`; the proposal is recorded here for the
research owner to apply. No specification text was changed.

## Proposed status lines

* `reasoning/README.md` — R2-00: implementation evidence complete (16 tests, gates A–E).
  R2-01: implemented (15 tests, gates A–E), **with a task-design defect found** (below).
* `reasoning/ROADMAP.md` — R2-01 implemented on branch `r2-00`; R2-01's action schema is
  saturated (every legal action is a valid target), so the benchmark cannot discriminate
  policies; an amended contract is needed before R2-01 can be called a learned-reasoning
  result.

## R2-01 as implemented

| item | value |
| --- | --- |
| AST | `Const(Rational) | Neg | Add | Sub | Mul | Div`, exact, zero divisor and overflow rejected |
| state | nodes with opaque handles + root; ids are a random permutation |
| actions | `ReduceNode(id)` (children constant), `Stop` (root constant) |
| splits | train 10,000, val 1,000, structural 1,000, compositional 1,000, depth 1,000, adversarial 1,000; all digests, zero leakage, structural/compositional/depth overlaps 0 |
| checker | own `i128` fractions, own traversal; 10 corruptions rejected; 0 false rejects |
| model | tree encoder (bottom-up child-sum + top-down context) + scoring head, width 12, 3,108 parameters, 3 seeds |
| results | every policy (reference, heuristic, random legal, learned × 3 seeds) solves 100 % of every split; 0 invalid, 0 budget-outs; learned teacher-forced agreement with the reference order 85.5–86.0 % |

## Defect found: the action schema has no wrong-but-legal action

`ReduceNode` is legal only when the node's children are constants, and every such reduction
preserves the value and leads to a legal successor; `Stop` is legal only at a constant root.
So the valid target set equals the whole legal candidate set at every state, the set-valued
objective is identically zero, and every legal policy scores 100 %. The learned model's
100 % is a property of the schema, not of learning. Asserted by
`tests/r2_01.rs::every_legal_candidate_is_a_valid_target`.

**Proposed amendment (for the research owner to decide):** make legal actions differ in
outcome — e.g. a step budget below the operator count, an answer-matching `Stop` (the
policy must commit to a value), a cost criterion, or actions whose legality depends on
semantics (e.g. a reduction that is only allowed when it keeps a bound). Without one of
these, R2-01 cannot distinguish a learned policy from random legal play.

## Evidence pointers

| claim | where to check |
| --- | --- |
| Gates A–E tests (15 passed) | `R2_01_TEST_OUTPUT.txt`, `tests/r2_01.rs` |
| split sizes, digests, histograms, leakage zeros, baselines, learned rows | `r2_01_results.json`, `R2_01_REPORT.md` §5–§7 |
| gradient correctness | `analytic_gradients_match_finite_differences` |
| checker independence | `checker_is_independent_of_executor_and_policies`, `R2_01_REPORT.md` §6 |
| saturation | `R2_01_REPORT.md` §8, `every_legal_candidate_is_a_valid_target` |
