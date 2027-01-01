# R01 Minimal Pilot — Report

**Task:** `reasoning/R01_MINIMAL_PILOT_TASK.md` (research repo `unknown-xenon-star/ai_research`)
**Specification:** `reasoning/R01_MINIMAL_PILOT.md`
**Implementation repository:** `alphamax7/ffhq-diffusion-rs`
**Date:** 2027-01-01

---

## 1. Commits

| | commit |
| --- | --- |
| starting commit | `5ef7c3a` (G1 recheck) |
| implementation commit | `8a45255` (R01 minimal pilot) |
| report commit | `d47f842` (this file); amended by the commit that adds the test output |

## 2. Implementation summary

New module `src/r01/` (CPU only, no GPU path, no change to the historical MicroMind/K2
code):

| file | what it holds |
| --- | --- |
| `equation.rs` | `Term`, `State`, the four actions (`Combine`, `Move`, `Scale`, `Stop`), legality, the production executor `apply`; exact `Rational` coefficients |
| `solver.rs` | deterministic reference solver; handwritten balancing policy; the **independent verifier** (its own transition code, never calls `apply`) and the root-substitution check |
| `generator.rs` | frozen 5,000 / 500 / 500 splits, aggregate disjointness, SHA-256 digests, the four test presentations |
| `features.rs` | the model-visible encoding (ordered 12-slot view, set rows, candidate rows) |
| `policy.rs` | the two small learned policies on the F03 autograd tape + F07 AdamW |
| `run.rs` | teacher-forced pairs, training, rollout metrics |
| `src/bin/r01_pilot.rs` | the first run: dataset, traces, baselines, 2 models × 3 seeds, JSON output |
| `tests/r01_pilot.rs` | hand cases, corruption tests, determinism, verifier, encodings, one training step |

**Interpretations chosen** (the spec left them open):

* **coefficients are exact rationals.** The spec says "integer coefficient", but
  `ScaleBothSidesByReciprocal` divides, so the state holds `Rational` values; the
  generator only ever emits integers and the aggregates are checked on integers.
* **teacher-forced target is a set, not one action.** A candidate is acceptable when it
  is legal and the reference solver still finishes inside the budget after it (plus
  `Stop` at the goal). Ids are opaque, so forcing one arbitrary tie-break would be
  label noise.
* **loss is `1 − p(acceptable)`.** The tape has no `log` op; this is the monotone
  surrogate of the negative log-likelihood.
* **invalid actions are not masked.** The policy scores all candidates (legal and
  illegal) and the greedy rollout takes the argmax, so an illegal choice is a visible
  failure in the metrics.
* **permutation consistency** = fraction of test equations whose four presentations
  produce the same sequence of action *types*.

## 3. Commands run (user machine, Windows, release)

```
git pull
cargo run --release --bin r01_pilot -- r01_results.json
```

The JSON this produced is `r01_results.json`; every number below is read from it.

`cargo test --release --test r01_pilot` was added in `8a45255` but its output was **not
part of the pasted evidence** for this report — see Limitations.

## 4. Test results

The integration test file `tests/r01_pilot.rs` covers the required valid and corrupted
transitions (unknown id, wrong-side id, mismatched kinds, illegal scaling, premature
Stop, a zero coefficient, an action after Stop, a trace without Stop, a wrong root),
generator determinism and split disjointness, the reference traces (all 6,000 verified
within budget), the encodings and one training step.

Command: `cargo test --release --test r01_pilot -- --nocapture` (Windows, release).

**Result: 14 passed; 0 failed; 0 ignored** (finished in 0.14 s).

| test | what it proves |
| --- | --- |
| `hand_cases_of_the_four_actions` | combine (sum, zero-sum removal), move (negated coefficient), scale (reciprocal, rational right side), stop only at the goal (`x = c` and `x = 0`) |
| `corrupted_transitions_are_rejected` | unknown id, wrong-side id, mismatched kinds, illegal scaling, premature Stop, combine of one id with itself, a zero coefficient |
| `the_reference_trace_verifies_and_a_corrupted_trace_does_not` | trace without Stop, action after Stop, wrong-kind combine, early Stop, over-budget trace all rejected |
| `the_verifier_is_independent_of_the_executor` | a hand-built trace verifies by replay (root 2 from `2x + 3 = 7`) |
| `substitution_rejects_a_wrong_root` | root 2 accepted, 3 and −2 rejected |
| `the_generator_is_deterministic_and_the_splits_are_disjoint` | digests reproduce, 5,000 / 500 / 500, attempts = accepted + rejections, aggregates unique across splits, test shape 3+3 per side, train shape 1–2 per side |
| `a_second_generator_call_agrees_and_a_split_is_stable` | a split regenerates to the same digest |
| `every_reference_trace_verifies_within_the_budget` | all 6,000 reference traces verify and fit the 24-action budget |
| `the_handwritten_policy_solves_the_test_equations` | the handwritten baseline solves 500/500 |
| `the_reference_solver_as_a_policy_solves_every_test_equation` | the reference solver as a policy solves 500/500 |
| `opaque_ids_and_term_order_do_not_change_the_set_encoding` | the set view is invariant to term order and ids; the ordered view is not |
| `the_encoding_excludes_the_root_and_the_aggregates` | candidate rows are bounded, cover the four types, include illegal candidates on purpose |
| `a_training_step_reduces_the_loss_on_one_pair` | 400 AdamW steps fit one teacher pair for both encoders |
| `teacher_pairs_cover_the_reference_traces` | every teacher state has an acceptable target |

## 5. Dataset

Generator seed `20270101`; four presentations per test equation.

| split | n | attempts | rejected net-zero | rejected aggregate | rejection rate | digest (SHA-256) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| train | 5,000 | 5,742 | 405 | 337 | 1.1484 | `cb1a158c0985de3c6a6ccbf57b7169f96209f54a7227e0cbab5344c36ee22781` |
| val | 500 | 609 | 48 | 61 | 1.2180 | `6c3df1b11cdb88b6b267d3a341b59db4ba2ffac42cf71226e62dc254e6dbe946` |
| test | 500 | 539 | 21 | 18 | 1.0780 | `e186f6b564315c7ff3a4eac2b48eef57b5667145d811012257c4d75cee47f159` |

Reference traces (independent verifier: replay + substitution): train 5,000 verified /
0 failed, longest 10 actions; val 500 / 0, longest 10; test 500 / 0, longest **14**
(budget 24). No sample was rejected for the budget.

## 6. Baselines and learned policies (frozen test set)

Primary metric: percentage of the 500 test equations solved with a fully valid trace
within 24 actions, requiring **all four presentations** to succeed.

### Baselines (2,000 presentations = 500 equations × 4)

| policy | equations solved | presentations solved | invalid actions | budget-out | mean steps | perm. consistency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| reference solver | 500/500 (100%) | 2000/2000 | 0 | 0 | 13.23 | 0.402 |
| handwritten balancing | 500/500 (100%) | 2000/2000 | 0 | 0 | 13.23 | 0.402 |
| random legal | 0/500 (0%) | 47/2000 (2.35%) | 0 | 1953 | 23.94 | 0.000 |

### Learned policies (40,000 AdamW steps, lr 0.003, per seed)

| model | seed | params | train tf-acc | val tf-acc | test equations | test presentations | invalid rollouts | budget-out | invalid action rate | mean steps | perm. cons. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ordered_mlp | 1 | 3,089 | 0.987 | 0.983 | 0/500 | 0/2000 | 1593 | 407 | 8.31% | 9.58 | 0.136 |
| ordered_mlp | 2 | 3,089 | 0.986 | 0.983 | 0/500 | 0/2000 | 0 | 2000 | 0.00% | 24.00 | 0.920 |
| ordered_mlp | 3 | 3,089 | 0.992 | 0.989 | 0/500 | 0/2000 | 1961 | 39 | 14.10% | 6.96 | 0.634 |
| set_encoder | 1 | 1,649 | 0.843 | 0.842 | 0/500 | 0/2000 | 1995 | 5 | 14.83% | 6.72 | 0.906 |
| set_encoder | 2 | 1,649 | 0.843 | 0.842 | 0/500 | 0/2000 | 240 | 1760 | 0.55% | 21.90 | 0.484 |
| set_encoder | 3 | 1,649 | 0.495 | 0.507 | 0/500 | 0/2000 | 2000 | 0 | 20.57% | 4.86 | 0.884 |

**Training fit and rollout success disagree completely.** Teacher-forced accuracy is
0.98–0.99 (ordered) and 0.84 (set, seed 3 collapsed to chance) on states drawn from the
reference trace — but the free-running rollout solved **0 of 500 train equations, 0 of
500 validation equations and 0 of 500 test equations** in every one of the six runs.
Not a single test presentation was solved (0/2000 in every row).

Premature `Stop` never occurred (0 in all 12 learned rollouts sets).

## 7. Error breakdown

Every failed rollout ends in exactly one of two ways:

* **illegal action** — the argmax candidate was not legal (mismatched-kind combine,
  a scale that is not allowed, a move of an absent id). Dominant for ordered seed 1
  (79.7% of test rollouts), ordered seed 3 (98.1%), set seed 1 (99.8%) and set seed 3
  (100%).
* **budget exhausted** — the policy keeps emitting legal actions and never stops.
  Dominant for ordered seed 2 (2000/2000, mean 24.0 steps) and set seed 2
  (1760/2000, mean 21.9 steps).

The pattern is **compounding error, not a single bad action type**: the policy agrees
with the teacher on 98–99% of states *on the reference trajectory*, but one non-reference
choice moves the state off that trajectory and the next decision is then either illegal
or loops. The same failure happens on the training equations, so it is not only the
12-term structural shift.

By category (the spec's list): **action selection** — yes, the illegal-action failures;
**stopping** — the model never stops early (premature Stop = 0), the failures are loops;
**state encoding** — the set encoder's mean pool loses the counts needed for "is there
a same-kind pair", visible in its lower 0.84 teacher-forced accuracy; **numerical
handling** — no failure observed (exact rationals, no NaN); **permutation sensitivity** —
the ordered MLP's permutation consistency swings 0.136–0.920 across seeds.

## 8. Does the handwritten baseline saturate the task?

**Yes.** The handwritten balancing policy solves 500/500 test equations (2000/2000
presentations, 13.23 actions mean, 0 invalid) — identical to the reference solver,
whose priority order it shares. The task is therefore a useful infrastructure and
competence check, but it is **too easy to discriminate** a learned reasoning policy:
the classical greedy rule is already perfect.

## 9. Limitations and next single recommendation

* The learned policies' failure is a **pilot result**, not a bug: it reproduces a
  known weakness (teacher-forced training without exposure to the policy's own states).
* `cargo test --release --test r01_pilot`: 14 passed, 0 failed (see §4).
* A Python prototype of the same pipeline was used before the Rust port; it agrees
  with the run on the baselines (handwritten 500/500, random 2.35% of presentations) and
  on the learned failure. A prototype DAgger retrain (2 rounds) did not fix it either.
* No GPU work, no second domain, no search, no architecture search was done — as the
  spec requires.

**Next single recommendation:** before touching the benchmark or the architecture, run
one diagnostic — score the trained policy (teacher-forced) on the states its own
rollouts visit, and compare that number with the 0.98 reference-trajectory accuracy.
If it drops, the gap is state-distribution shift and the fix is on-policy training
data; if it stays high, the gap is in the scorer/features and the fix is the encoding.
Do not expand the benchmark until this number is known.
