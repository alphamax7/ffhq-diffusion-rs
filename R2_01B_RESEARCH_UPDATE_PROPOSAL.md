# R2-01B — Evidence-based update proposal for the research documentation

**From:** Sarvam (implementation) · **To:** the research owner (`unknown-xenon-star/ai_research`)
**Date:** 2027-01-01 · **Evidence:** branch `r2-00` of `alphamax7/ffhq-diffusion-rs` (R2-01B
commit on top of `9e99952`), `R2_01B_REPORT.md`, `r2_01b_results.json`, `R2_01B_TEST_OUTPUT.txt`

## Proposed status lines

* `reasoning/README.md` — R2-01B: implemented; the action schema now has a valid
  non-progressing action (commutative swap), a finite per-example budget and a set-valued
  target; random legal solves 26.4 % of validation (2.3 % of the depth holdout), reference
  and independent heuristic 100 %, learned 100 % across three seeds.
* `reasoning/ROADMAP.md` — R2-01B implemented and discriminative; awaiting research review
  before R2-02.

## What was built

| item | value |
| --- | --- |
| new action | `SwapCommutativeChildren(id)` on `Add`/`Mul` — preserves the exact value, leaves the operator count unchanged |
| progress measure | number of operator nodes; a reduction lowers it by one, a swap leaves it unchanged |
| set-valued target | all legal reductions; `{Stop}` at a constant root; never a swap |
| budget | `operators + 1 + SLACK`, `SLACK = 1` (chosen on train/val only) |
| manifest | R2-01 manifest filtered to tasks with a swap opportunity: train 8,277, val 882, structural 862, compositional 769, depth 993, adversarial 958; leakage all zero |
| checker | extended independently (own fractions, traversal, legality, successor, operator count); 12 corruptions rejected |
| model | 3,110 parameters (24,880 bytes), set-valued loss 0.62 → 0.0000, 3 seeds |

## Discriminability result

| split | reference | heuristic | random legal | learned (3 seeds) |
| --- | ---: | ---: | ---: | ---: |
| val (882) | 100 % | 100 % | 26.4 % | 100 % |
| depth holdout (993) | 100 % | 100 % | 2.3 % | 100 % |
| adversarial (958) | 100 % | 100 % | 13.0 % | 100 % |

The discriminability gate of the task is met on every split and all three seeds; the
learned policy has target-set accuracy 1.000 and 0 non-progressing actions.

## Caveats to record

* The task is "separate progress actions from no-op swaps" under a tight budget; it is a
  bounded action-selection benchmark, not a reasoning result.
* A cost-based action set (actions of different cost, not only progress/no-progress) is a
  natural next extension.
