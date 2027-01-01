# R01 Minimal Pilot — Report

**Task:** `reasoning/R01_MINIMAL_PILOT_TASK.md` (research repo `unknown-xenon-star/ai_research`)
**Specification:** `reasoning/R01_MINIMAL_PILOT.md` **as amended** after
`reasoning/R01_PILOT_RESEARCH_REVIEW.md` (ai_research `2a705fb`, commits `bf67aec` /
`38dfa49`)
**Implementation repository:** `alphamax7/ffhq-diffusion-rs`
**Date:** 2027-01-01

---

## 1. Commits

| | commit |
| --- | --- |
| starting commit | `5ef7c3a` (G1 recheck) |
| implementation (first run, pre-amendment spec) | `8a45255` |
| report of the first run | `d47f842`, amended `d9c4d62` |
| amended-spec implementation | `0ea4391`, test/JSON fix `0d25de5` |
| this report | the commit that adds it, on top of `0d25de5` |

The first run (pre-amendment specification) is superseded: the amended protocol changed
the `CombinePair` id rule, the teacher target, the set encoder and the reported audits,
so every number below comes from the amended build (`0d25de5`).

## 2. Implementation summary and reused modules

New module `src/r01/` (CPU only; no GPU path, no change to the historical
MicroMind/K2 code):

| file | what it holds |
| --- | --- |
| `equation.rs` | `Term`, `State`, the four actions, legality, the production executor `apply` (combine gives the merged term a **fresh opaque id**), id-free `signature()` |
| `solver.rs` | canonical reference solver (coefficient-based tie-break, the specified phase order), handwritten policy, the **independent verifier** (own transition code, never calls `apply`) + root substitution |
| `generator.rs` | frozen 5,000 / 500 / 500 splits, aggregate disjointness, SHA-256 digests, raw and post-rejection histograms, four test presentations |
| `features.rs` | model-visible encoding: ordered 12-slot view, set rows, candidate rows, side/kind group masks |
| `policy.rs` | ordered MLP and permutation-aware set encoder on the F03 autograd tape + F07 AdamW; shared candidate scorer; context = remaining budget + goal type |
| `run.rs` | teacher-forced pairs (canonical target + isomorphic pointer equivalents), training, rollout metrics, invalid-action categories |
| `src/bin/r01_pilot.rs` | the run: dataset, traces, baselines, 2 models × 3 seeds, JSON |
| `tests/r01_pilot.rs` | 16 tests: hand cases, corruption, determinism, verifier, encodings, target strictness, one training step |

Reused, not duplicated: `reasoning::rational::Rational` (exact rationals),
`data::sampler::SplitMix64` (the RNG), `k2::sha256::sha256_hex` (digests),
`autograd::Graph` + `optim::AdamW` (training), `core::error`.

**Interpretations of the amended spec**

* coefficients are exact `Rational`s (the state holds them; the generator emits only
  integers; overflow is an error, never rounding);
* `CombinePair` gives the merged term the fresh id `max(id) + 1` of the pre-state;
* the reference tie-break among same-kind pairs is by the **visible coefficient values**
  (smallest first), never by the opaque id, so the canonical action is learnable;
* teacher target = the canonical action plus every legal candidate whose successor has
  the same id-free `signature` (isomorphic pointer choices); other legal actions are not
  targets;
* loss `1 − p(target)` (the tape has no `log` op); invalid actions are never masked;
* the policy sees the term state, the goal-type flag (constant) and the remaining
  budget; never ids, roots, aggregates or future actions.

## 3. Commands run (Windows, release)

```
git pull
cargo test --release --test r01_pilot -- --nocapture
cargo run --release --bin r01_pilot -- r01_results.json
```

## 4. Test results

`cargo test --release --test r01_pilot`: **16 passed; 0 failed; 0 ignored** (0.19 s).

Covered: the four actions on hand cases (combine sum, zero-sum removal, fresh id, move
negation, scale, Stop only at the goal, `x = 0`); corruption (unknown id, wrong-side id,
mismatched kinds, illegal scaling, premature Stop, zero coefficient, action after Stop,
trace without Stop, over-budget trace, wrong root); the independent verifier on a
hand-built trace; generator determinism, split disjointness, shape rules; all 6,000
reference traces within budget; handwritten and reference policies 500/500; the set
encoding invariant to order and ids while the ordered view is not; the teacher target is
the canonical action and its equivalents and strictly smaller than the legal set; the
group masks partition the terms; one training step fits a pair.

## 5. Dataset, rejection audit and digests

Generator seed `20270101`, SplitMix64, draw order fixed (counts, then coefficients, then
ids), four presentations per test equation.

| split | n | attempts | rejected net-zero | rejected aggregate | acceptance rate | digest (SHA-256) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| train | 5,000 | 5,742 | 405 | 337 | 0.8708 | `cb1a158c0985de3c6a6ccbf57b7169f96209f54a7227e0cbab5344c36ee22781` |
| val | 500 | 609 | 48 | 61 | 0.8210 | `6c3df1b11cdb88b6b267d3a341b59db4ba2ffac42cf71226e62dc254e6dbe946` |
| test | 500 | 539 | 21 | 18 | 0.9276 | `e186f6b564315c7ff3a4eac2b48eef57b5667145d811012257c4d75cee47f159` |

**Coefficient histogram** (order −5,−4,−3,−2,−1,1,2,3,4,5), raw proposals → accepted:

| split | raw | kept |
| --- | --- | --- |
| train | 3505, 3444, 3461, 3425, 3449, 3402, 3514, 3399, 3416, 3498 | 3101, 3034, 3021, 3005, 2966, 2920, 3041, 2986, 2998, 3125 |
| val | 368, 360, 341, 363, 349, 362, 367, 374, 376, 380 | 314, 289, 281, 303, 283, 282, 294, 313, 316, 332 |
| test | 653, 657, 628, 632, 656, 641, 628, 691, 642, 640 | 601, 611, 588, 587, 605, 599, 584, 627, 597, 601 |

**Aggregate audit.** The rejected net-zero proposals are the `A = 0` bucket of the raw
net-variable-coefficient histogram (train 405, val 48, test 21); the kept histograms have
no `A = 0` entry. Distinct aggregate tuples: train 5,367 raw → 5,000 kept; val 604 → 500;
test 539 → 500. The conditioning removes the `A = 0` centre and slightly thins the
aggregates already used by an earlier split; the coefficient histograms are otherwise
flat (each of the ten values within ±5 % of uniform), so no strong bias was introduced.

Reference traces (independent verifier: replay + substitution): train 5,000 / 0 failed,
longest 10 actions, mean 7.66; val 500 / 0, longest 10, mean 7.66; test 500 / 0,
longest **14**, mean 13.30 (budget 24, the spec's bound V + C + 2 = 14).

## 6. Baselines (frozen test set, 2,000 presentations)

| policy | equations solved | presentations solved | invalid | budget-out | mean steps | perm. consistency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference solver | 500/500 (100%) | 2000/2000 | 0 | 0 | 13.30 | 1.000 |
| handwritten balancing | 500/500 (100%) | 2000/2000 | 0 | 0 | 13.30 | 1.000 |
| random legal | 0/500 (0%) | 51/2000 (2.55%) | 0 | 1949 | 23.94 | 0.000 |

With the coefficient-based tie-break the reference and handwritten policies are now
permutation-consistent on every equation (1.000).

## 7. Learned policies (40,000 AdamW steps, lr 0.003 per seed)

Teacher-forced pairs: train 38,321 (5,000 equations), val 3,832.

| model | seed | params | tf-acc train | tf-acc val | test eq | test pres | invalid rollouts | invalid kind | budget-out | mean steps | perm. cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| ordered_mlp | 1 | 3,153 | 0.629 | 0.619 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.82 | 0.662 |
| ordered_mlp | 2 | 3,153 | 0.629 | 0.619 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.80 | 0.656 |
| ordered_mlp | 3 | 3,153 | 0.629 | 0.619 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.82 | 0.624 |
| set_encoder | 1 | 3,249 | 0.629 | 0.619 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.86 | 0.880 |
| set_encoder | 2 | 3,249 | 0.630 | 0.621 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.89 | 0.696 |
| set_encoder | 3 | 3,249 | 0.629 | 0.619 | 0/500 | 0/2000 | 2000 | combine | 0 | 4.83 | 0.728 |

Train rollout: 0/500 solved in every seed (invalid 48.1–48.6 %, mean 2.06 steps).
Validation rollout: 0/500 (invalid 49.4–50.0 %, mean 2.00). Test: 0/500 equations,
0/2000 presentations.

**All six seeds collapse to the same constant policy** (identical teacher-forced
accuracy 0.629 and loss ≈ 0.389): it emits `combine` on the first step and dies on an
illegal combine. Under the stricter canonical target the policy does not even fit the
training signal, where the previous (looser, budget-safe) target let it reach 0.98
teacher-forced accuracy while still solving nothing in rollout.

## 8. Error breakdown

* **Action selection — 100 %.** Every one of the 2,000 test rollouts per seed (12,000 in
  all) ends on an illegal `combine`: a mismatched-kind pair or a pair with no same-kind
  partner. Invalid-action categories: combine 2,000, move 0, scale 0, stop 0 in every
  seed.
* **Stopping — none.** Premature `Stop` 0; budget-out 0 (the rollout always dies before
  the budget).
* **State encoding — suspected cause.** The candidate row carries the two referenced
  terms' features but not their position among the state's terms, and the pooled context
  is a mean per side/kind; the canonical action (the same-kind pair with the smallest
  coefficients) therefore cannot be identified from the features the scorer receives.
* **Numerical handling — none.** Exact rationals throughout; no NaN, no overflow.
* **Permutation sensitivity —** the set encoder is more consistent than the ordered MLP
  (0.70–0.88 vs 0.62–0.66), consistent with its invariant pooling.

## 9. Does the handwritten baseline saturate the task?

**Yes.** 500/500 equations, 2000/2000 presentations, 13.30 mean actions, 0 invalid —
identical to the reference solver whose priority order it shares. Per the review's
interpretation rules: the benchmark is a useful infrastructure/competence check but too
easy to discriminate learned reasoning.

## 10. Limitations and next single recommendation

* One structural extrapolation point (three terms per side and kind), as specified — no
  scaling law can be read from it.
* The learned-policy result is a **failure to learn the canonical target**, not a
  statement about neural reasoning in general.
* The teacher-forced accuracy reported is on states drawn from the reference trace; the
  off-trajectory diagnostic (teacher accuracy on states the policy itself visits) is not
  part of this run.
* `r01_results.json` is the machine-readable record of every number above.

**Next single recommendation:** run the cheap identifiability check before any
architecture or benchmark change — take a small subset of teacher states (e.g. 100),
train one policy to convergence on it and report teacher-forced accuracy. If it cannot
reach ≈ 1.0, the candidate feature row does not identify the canonical action (the
smallest-coefficient tie-break is not visible to the scorer) and that interface, not the
model, is what must change.
