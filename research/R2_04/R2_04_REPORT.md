# R2-04 — Report: constructive logic and proof traces

**Task:** `reasoning/R2_04_TASK.md` (ai_research) · **Branch:** `r2-04` (from `r2-03` at `6857b62`)
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

R2-03 asked for a valid multi-step algebraic derivation. R2-04 advances one capability:
**constructing a valid proof trace for a propositional goal** — a sequence of sound
inferences that closes the sequent `premises ⊢ goal`, with temporary assumptions that are
introduced and discharged, branching subgoals and distractor inferences available.

Hypothesis (bounded): a compact learned policy that scores candidate inferences from
structural features of (goal sequent, candidate rule) can complete proofs without any
oracle intervention, generalises to held-out formula compositions, proof depths, premise
counts and connective combinations, and beats random-legal and a fixed rule preference.

This is a bounded synthetic proof-construction benchmark. It does not establish general
theorem proving.

## 2. Proof system (`src/r2/proof.rs`)

**Language.** `(atom k)`, `(bot)`, `(not A)`, `(and A B)`, `(or A B)`, `(implies A B)`.

**Sequent.** `Γ ⊢ φ`; the context `Γ` is a sorted, de-duplicated assumption list, so a
sequent is equal to another exactly when they have the same assumptions and the same goal.

**Calculus** (14 rule kinds, all sound for classical entailment):

| rule | conclusion | subgoals |
| --- | --- | --- |
| `ax` | `Γ ⊢ φ` with `φ ∈ Γ` | — |
| `and_i` | `Γ ⊢ A∧B` | `Γ⊢A`, `Γ⊢B` |
| `and_el` / `and_er` | `Γ ⊢ A` / `Γ ⊢ B` from `A∧B ∈ Γ` | — |
| `implies_e` | `Γ ⊢ B` from `A→B ∈ Γ` | `Γ⊢A` |
| `implies_i` | `Γ ⊢ A→B` | `Γ,A ⊢ B` |
| `or_il` / `or_ir` | `Γ ⊢ A∨B` | `Γ⊢A` / `Γ⊢B` |
| `or_e` | `Γ ⊢ C` from `A∨B ∈ Γ` | `Γ,A⊢C`, `Γ,B⊢C` |
| `not_i` | `Γ ⊢ ¬A` | `Γ,A ⊢ ⊥` |
| `not_e` | `Γ ⊢ ⊥` from `A ∈ Γ` and `¬A ∈ Γ` | — |
| `raa` | `Γ ⊢ φ`, φ ≠ ⊥ | `Γ,¬φ ⊢ ⊥` |
| `dne` | `Γ ⊢ A` from `¬¬A ∈ Γ` | — |
| `lem` | `Γ ⊢ φ` | `Γ,A⊢φ`, `Γ,¬A⊢φ`, A a proper subformula of the goal |

`ax` is a rule and costs one step. The intuitionistic fragment plus `lem` is classically
complete; `raa` and `dne` are derivable primitives kept because they are the inferences a
reasoner would actually look for. `lem` is restricted to the goal's proper subformulas
(≤ 6) — without that restriction the branching factor of the bounded search makes the
exact oracle unusable (measured: a `dist` call went from 0.3 s to 0.003 s).

**Assumption scope.** Every subgoal carries its own context. An assumption introduced by
`implies_i`, `not_i`, `raa`, `or_e` or `lem` is visible only inside the subgoal that
introduced it.

**Executor.** A proof is a *frontier* (stack) of open sequents; a step pops the first
open goal, applies one rule and pushes its subgoals in order. A proof is complete when the
frontier is empty. `rollout` runs a policy on the frontier for at most `BOUND_P = 40`
steps.

## 3. Oracle, entailment and the independent checker

* **Bounded proof search oracle** (`OracleP`, `dist`, `optimal_rules`, `oracle_trace`):
  iterative deepening on the number of rule applications, memoised on `(sequent, budget)`.
  `can(seq, d)` splits the budget between the subgoals of a branching rule (the subgoals
  are independent sequents, so costs add). Limits: `ORACLE_STEPS = 10` steps,
  `ORACLE_NODES = 200 000` sequents per call. It never calls the learned policy.
  `optimal_rules(seq, d)` returns the **set** of rules that lie on a shortest proof.
* **Truth-table entailment** (`entails`): exhaustive over the atoms (≤ 12), independent of
  the search. `classify` therefore separates *proved within the bound*, *not proved
  within the bound* (entailed but the search failed) and *logically invalid* (not
  entailed). Bounded search failure is never reported as unprovability.
* **Independent checker** (`src/r2/proof_check.rs`): its own formula type, its own
  S-expression parser, its own rule validation, its own frontier replay. It takes the
  root sequent and the trace as **text** (`rule name` + argument formula) and shares no
  type, helper or search code with `proof.rs`. It validates each inference, the scope of
  every assumption (each subgoal has its own context list), that the trace ends with all
  goals closed and that no step follows the end of the proof.

## 4. Dataset and splits (`src/r2/proof_gen.rs`, generator version 1, seed `0x5234_3034_3031`)

Instances are built **backwards**: the generator picks a rule that proves the goal,
recurses on its subgoals and adds the leaves as premises, so every instance is provable
by construction. Contexts that already contain a contradiction are rejected (they make
every goal trivial). The oracle then supplies the *shortest* proof length and the optimal
first-rule set. Atom names are permuted per instance, the premise order is shuffled and
the candidate rules are enumerated in a hash order, so no positional cue survives.
Fingerprints (canonical sequent text) are de-duplicated across all splits.

| split | n | construction | mean optimal | branching | discharge |
| --- | --- | --- | --- | --- | --- |
| `train` | 300 | ≤ 2 premises, goal ≤ 2 connectives, shortest proof 2–5, ≤ 2 distinct connectives in the instance | 2.24 | 53 | 51 |
| `val` | 120 | the train distribution, its own seed | 2.21 | 11 | 33 |
| `formula_composition_holdout` | 100 | goal connective multiset never occurring in a train goal | 2.25 | 10 | 17 |
| `proof_depth_holdout` | 40 | shortest proof ≥ 6 (train ≤ 5) | 6.10 | 38 | 9 |
| `premise_count_holdout` | 80 | ≥ 3 premises (train ≤ 2) | 2.80 | 22 | 13 |
| `connective_combination_holdout` | 80 | ≥ 3 distinct connectives in the instance (train ≤ 2) | 2.48 | 11 | 8 |
| `paired` | 80 (40 pairs) | same goal, two contexts, different optimal first-rule kinds | 2.14 | 11 | 17 |
| `invalid` | 60 | the goal is not entailed (truth table), no proof exists | — | 0 | 0 |

`branching` = at least one optimal rule is a branching rule (`and_i`, `or_e`, `lem`);
`discharge` = at least one optimal rule introduces a temporary assumption. Both counts
are over the whole split (156 and 148 of the 860 instances respectively).

The paired split uses five templates (`A→B`: `A,B` vs `C,C→(A→B)`; `A∧B`: `A,B` vs
`C,C→(A∧B)`; `A∨B`: `A` vs `B`; `¬A`: `A→⊥` vs `C,C→¬A`; atom `A`: `A∧C` vs `B,B→A`).
Both instances of a pair are provable, neither has the goal among its premises, and the
optimal first-rule kinds differ — checked at generation time.

Sizes are targets: the depth holdout needs the expensive oracle search (a 6–9 step proof
is where the bounded search costs most), and it was filled at 40 of 40 within its attempt
cap only after the oracle was made iterative-deepening. The counts printed by the binary
and stored in `results.json` are the truth.

## 5. Model and baselines (`src/r2/proof_learn.rs`)

**Model**: MLP `39 → 24 (tanh) → 1`, 985 parameters, 7 880 bytes.
**Features** (per candidate rule, all structural, invariant to atom names, premise order
and candidate order): rule-kind one-hot (14), goal connective one-hot (6), goal size and
depth, context size, number of distinct atoms, number of subgoals, whether the rule
closes the goal, whether the goal is already an assumption, size/depth/top-connective of
the matched context formula, whether it is the negation of the goal, whether the goal is
a subformula of it, whether some context formula has the goal's top connective, the
number of context formulas sharing an atom with the goal, the size of the `lem` formula,
whether the `lem` formula is the goal, and a **one-step lookahead** (does the rule lead
to a subgoal that is already an assumption — the first, the second, and how many). No
oracle distance, no proof template, no split label, no atom id.

**Training**: set-valued cross-entropy over the legal candidates, target = the set of
optimal rules; training sequents are the root and every sequent along one shortest proof
of each train instance (672 sequents). 8 epochs, lr 0.1, seeds 1, 2, 3.

**Baselines**:
* `random_legal` — a uniformly random legal rule (seeded).
* `fixed_preference` — a fixed rule-kind order (`ax`, `and_el`, `and_er`, `implies_e`,
  `not_e`, `dne`, `and_i`, `implies_i`, `or_il`, `or_ir`, `or_e`, `not_i`, `raa`, `lem`).
* `goal_matching` — a local heuristic, no search: prefers a rule that closes the goal,
  penalises the number and size of subgoals and the size of the matched formula, prefers
  a matched formula that shares an atom with the goal.
* `bounded_proof_search` — the oracle: the shortest-proof reference (optimal by
  construction, not a learned baseline).

**Metrics** per split and seed: completion (frontier empty within 40 steps), checker-
accepted trace rate, invalid-step rate (steps rejected by the independent checker),
mean proof length, mean shortest length, gap to the shortest proof, share of shortest
proofs, dead ends (stuck) and bound exhaustion. On the `invalid` split the correct
behaviour is *not* to complete.

## 6. Commands actually executed

```bash
# toolchain: rustc 1.101.0 / cargo 1.101.0 (conda-forge), gcc from the same environment
cargo test --release --test r2_04            # 8 tests, 30.7 s, all passed
cargo run  --release --bin r2_04 -- research/R2_04/results.json   # 27.0 s
cargo test --release --test r2_00            # 16 passed
cargo test --release --test r2_01            # 15 passed
cargo test --release --test r2_01b           # 11 passed
cargo test --release --test r2_01c           # 6 passed
```

Logs: `logs/r2_04_test_output.txt`, `logs/experiment_stdout.txt`, `results.json`.

## 7. Tests performed and their outputs

`cargo test --release --test r2_04` → **8 passed, 0 failed** (30.69 s):

| test | what it checks |
| --- | --- |
| `formula_semantics_and_rule_soundness` | canonical text, context canonicalisation, truth-table entailment, a hand-checkable proof, and rule soundness: for every legal rule application on six sequents, if all subgoals are entailed then the parent is entailed |
| `scope_and_discharge` | nested assumptions, a step that cites an assumption outside its scope is rejected, the assumption is gone after discharge — checked both by the executor and by the independent checker |
| `checker_accepts_oracle_proofs_and_rejects_tampering` | 120 oracle proofs are accepted by the independent checker with the shortest length; a truncated trace and a trace with a substituted first rule are rejected |
| `bounded_search_and_invalid_sequents` | an unentailed sequent is `Invalid`; a deep entailed sequent is `NotProvedWithinBound` at bound 1 and `Proved(d)` at bound d; every `invalid` instance is unentailed and has no proof; every other instance is entailed and has one |
| `replay_and_optimality` | every optimal rule splits the cost exactly (1 + Σ cost(subgoal) = d), and every non-optimal legal rule costs strictly more; oracle traces replay to completion |
| `splits_are_separated_and_the_axes_hold` | unique fingerprints; depth holdout deeper than any train instance; premise-count holdout has more premises; composition holdout goals use an unseen connective multiset; combination holdout uses more distinct connectives; pairs share their goal and need different inference kinds; branching and discharge occur |
| `permutation_invariance_and_leakage` | renaming the atoms (a permutation of the atoms actually present) leaves the shortest length, the optimal rule kinds, the number of candidates and the feature vectors unchanged; reversing the premise order leaves the sequent unchanged; the learned decision is reproducible |
| `learned_and_baselines_smoke` | training runs, the parameter count is in range, every policy's completed traces pass the checker with zero invalid steps, and the oracle completes 100 % of the provable splits with shortest proofs |

Regression: `r2_00` 16 passed, `r2_01` 15 passed, `r2_01b` 11 passed, `r2_01c` 6 passed.
`r2_02` and `r2_03` are unchanged and still fail/pend as recorded in the progress file
(see Section 10).

## 8. Results (measured, `results.json`)

### 8.1 Completion rate (%; checker accepted every completed trace at 100.0 %)

| split | n | random legal | fixed preference | goal matching | learned (s1 / s2 / s3) | oracle |
| --- | --- | --- | --- | --- | --- | --- |
| train | 300 | 27.7 | 85.7 | 67.3 | 91.0 / 91.0 / 91.7 | 100.0 |
| val | 120 | 26.7 | 88.3 | 65.0 | 91.7 / 91.7 / 87.5 | 100.0 |
| formula_composition_holdout | 100 | 13.0 | 88.0 | 66.0 | 93.0 / 93.0 / 95.0 | 100.0 |
| proof_depth_holdout | 40 | 2.5 | 90.0 | 5.0 | 92.5 / 92.5 / 90.0 | 100.0 |
| premise_count_holdout | 80 | 11.2 | 90.0 | 62.5 | 98.8 / 98.8 / 97.5 | 100.0 |
| connective_combination_holdout | 80 | 16.2 | 82.5 | 60.0 | 85.0 / 85.0 / 86.2 | 100.0 |
| paired | 80 | 28.8 | 95.0 | 80.0 | 100.0 / 100.0 / 100.0 | 100.0 |
| invalid | 60 | 0.0 | 0.0 | 0.0 | 0.0 / 0.0 / 0.0 | 0.0 |

On the `invalid` split every policy completes nothing, which is the correct behaviour:
the checker would reject any trace for an unentailed sequent, and none was produced.

### 8.2 Trace quality

* **Checker-accepted trace rate**: 100.0 % of the completed traces for every policy on
  every split (the independent checker accepted every trace).
* **Invalid-step rate**: 0.0 % — no completed trace contained a step the checker rejected
  (a policy only ever chooses among the legal candidates, and the checker confirms the
  legality independently).
* **Proof length**: mean length of the completed proofs is within 0.11 steps of the
  shortest on every split and seed; 91–100 % of the completed proofs are shortest
  (learned), 87.5–98.9 % (fixed preference), 22–99.5 % (random legal).
* **Three-seed variation**: the three seeds give identical results on 5 of 8 splits and
  differ by ≤ 4.2 points elsewhere (val 91.7 / 91.7 / 87.5; premise count 98.8 / 98.8 /
  97.5; combination 85.0 / 85.0 / 86.2; depth 92.5 / 92.5 / 90.0).

### 8.3 Learned versus baselines

* The learned policy beats random legal by a wide margin on every provable split
  (85–100 % versus 2.5–28.8 %) and beats the local goal-matching heuristic everywhere.
* Against the **fixed rule preference** the learned policy is ahead on seven of the eight
  splits, with margins of +2.5 to +8.8 points: train +5.3, val +3.4 (seeds 1–2) but
  −0.8 on seed 3 (87.5 % vs 88.3 %), composition +5.0, depth +2.5 on seeds 1–2 and a tie
  on seed 3, premise count +8.8, connective combination +2.5, paired +5.0. The one split
  where it loses is `val` on one seed, by 0.8 points.
* The oracle (`bounded_proof_search`) completes 100 % of every provable split with
  shortest proofs, and completes nothing on the invalid split.

## 9. Success criteria

| criterion | status |
| --- | --- |
| a valid proof trace is the primary correctness criterion | met: every completed trace passes the independent checker (100 %), invalid-step rate 0 |
| independent checker, does not share the oracle's search strategy | met: separate module, own parser and own rule validation, no search at all |
| bounded proof search oracle, distinguishes proved / not proved within bound / invalid | met: `classify`, `Status`, tested |
| learned policy rolls out without oracle intervention, set-valued targets | met: features contain no oracle information, target = the optimal rule set |
| formula-composition, proof-depth, premise-count, connective-combination holdouts | met |
| paired instances with different inference choices | met (40 pairs, checked at generation) |
| randomisation of atom names, premise order and candidate order | met, tested for invariance |
| baselines: random legal, fixed preference, local goal matching, bounded search | met |
| proof completion, checker-accepted trace rate, invalid-step rate, proof length, per-split counts, three-seed variation | met, in `results.json` |
| proof validity kept separate from proof optimality | met: validity is the checker, optimality is length vs shortest |
| tests: soundness, scope/discharge, replay, unsolvable/bounded cases, leakage, permutation invariance | met (8 tests) |
| do not claim broad theorem proving | met, see Section 11 |

## 10. Findings and limitations

1. **The task is only mildly discriminative.** A fixed rule preference already completes
   82–95 % of every split, and the learned policy adds 2–9 points. The instances are
   short (mean optimal length 2.2–2.8 outside the depth split), so most sequents are
   closed by "apply a closing rule if one exists, otherwise the rule that matches the
   goal's connective". The learned model learns exactly that, plus the one-step lookahead
   that the fixed order lacks — which is where its advantage comes from.
2. **The depth holdout is small (40 instances)** because the exact oracle is expensive
   at depth 6–9 and the attempt cap of the generator (80 000 draws) was the limit.
3. **The 6–9 step proofs are the hardest split for every non-oracle policy** and the
   only one where the seed variation is visible.
4. **`lem` is restricted to the goal's proper subformulas (≤ 6)**. This is a search-limit
   decision, not a logic one: without it the exact oracle cannot decide even 3-step
   sequents in reasonable time. The calculus is classically complete *with* the
   unrestricted rule; with the restriction, classical tautologies that need a case split
   on a formula outside the goal may be unprovable within the bound (the `invalid` split
   is still decided by the truth table, not by the search).
5. **The oracle is exact only within its limits** (10 steps, 200 000 sequents). Instances
   whose search exceeds them are dropped by the generator (none in this manifest: every
   provable split instance has a shortest length and the invalid split has none).
6. **All evidence is from one machine and one seed set** (generator seed fixed, model
   seeds 1, 2, 3).
7. **Atom renaming is a permutation of 0..10 restricted to the atoms in use**; the
   invariance test uses a permutation of the atoms actually present.
8. **R2-02 and R2-03 remain unexecuted in this run** (see the progress record). R2-04
   does not depend on their results: it has its own language, calculus, generator and
   model.

## 11. What this does not show

The benchmark is a small classical propositional sequent calculus with short proofs. It
does not test predicate logic, quantifiers, equality, arithmetic, or proofs longer than
10 steps, and a 91–100 % completion rate on these sequents is **not** evidence of
general theorem-proving ability. The result is a bounded measurement of whether a compact
policy can pick a legal inference that leads to a valid trace under a fixed calculus.

## 12. Files

| file | role |
| --- | --- |
| `src/r2/proof.rs` | formulas, sequents, 14 rules, legality, executor, bounded oracle, entailment, status |
| `src/r2/proof_check.rs` | independent checker (own parser, own rule validation, own replay) |
| `src/r2/proof_gen.rs` | backward instance generator, eight splits, fingerprints, digests |
| `src/r2/proof_learn.rs` | features, MLP, set-valued training, rollouts, metrics, baselines |
| `src/bin/r2_04.rs` | experiment binary (manifest, baselines, three learned runs, JSON) |
| `tests/r2_04.rs` | 8 tests |
| `research/R2_04/results.json` | measured results |
| `research/R2_04/logs/` | test output and experiment stdout |
