# R2-01B — Evidence Closeout and Generalization Audit

**Branch:** `r2-01b` (from `r2-00` at `1879fd0`)
**Date:** 2027-01-01
**Decision: CONDITIONAL PASS** — no leakage, no shortcut in the data, features, ids or
candidate order, and the learned policy generalizes to fresh data, depth 7–8 and unseen
operator chains. But the benchmark is solved by a **constant action-kind preference**
("prefer a reduction over a swap"), which two learned scalars and a three-line hand rule
both achieve; the tree encoder is not shown to contribute to success.

## 1. What is on the branch

| item | path |
| --- | --- |
| audit module | `src/r2/expr_b_audit.rs` |
| fresh-split generator | `src/r2/expr_gen.rs` (`generate_fresh`) |
| audit binary | `src/bin/r2_01b_audit.rs` |
| audit tests (6) | `tests/r2_01b_audit.rs` |
| audit results | `r2_01b_audit.json` |
| captured output | `R2_01B_AUDIT_TEST_OUTPUT.txt` |
| R2-01B benchmark (unchanged) | `src/r2/expr_b.rs`, `expr_gen_b.rs`, `expr_learn_b.rs`, `src/bin/r2_01b.rs`, `tests/r2_01b.rs`, `r2_01b_results.json`, `R2_01B_REPORT.md` |

Commands (Linux x86_64, rustc 1.75.0, cargo 1.65.0, release with
`CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16`):

```
cargo test  --test r2_01b_audit -- --nocapture        # 6 passed, 0 failed
cargo run   --release --bin r2_01b_audit -- r2_01b_audit.json
cargo test  --test r2_01b -- --nocapture              # 11 passed (benchmark unchanged)
```

The benchmark was not modified; the audit only reads it.

## 2. Shortcut audit — evidence

### 2.1 Train/validation overlap (train vs each split)

| split | shared ids | shared canonical | shared state text | shared structural | subtree seen | shapes shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| val | 0 | 0 | 0 | 531 | 36.9 % | 531/589 |
| structural_holdout | 0 | 0 | 0 | 0 | 32.3 % | 0/175 |
| compositional_holdout | 0 | 0 | 0 | 0 | 34.0 % | 0/585 |
| depth_holdout | 0 | 0 | 0 | 0 | 14.6 % | 0/993 |
| adversarial | 0 | 0 | 0 | 119 | 24.2 % | 119/932 |

No example, state, canonical expression or structural fingerprint is shared with train on
the three holdout axes. Val shares shapes with train by design (same distribution); the
adversarial split shares train shapes by design (train structure + distractors).
Subtree-level sharing (15–37 %) is the recurrence of small subtrees such as `(const 1)` and
is not leakage: the model sees the whole tree and the answer is the value of the root.
Answers coincide often (e.g. 666/769 compositional) because values repeat.

### 2.2 Unseen axes are genuinely unseen

* train examples containing a `sub`/`div` adjacency (the compositional holdout pair): **0**
* max train depth **3**, min depth-holdout depth **5**
* structural-holdout shapes present in train: **0**

### 2.3 Model inputs, ids and candidate order

* The encoder reads the tree (kinds, constants, structure) and nothing else; hidden answer
  and trace are not inputs (test `model_inputs_exclude_answer_and_trace`).
* Target position in the candidate list (val): targets at position 0: **2,287** vs
  **2,609** expected under a uniform order; mean normalised position **0.499** (train
  0.506); 11 distinct positions. No positional bias.
* Opaque ids: mean id of a target **5.43** vs non-target **5.75** (train 5.17 vs 5.41). A
  target holds the smallest id in 3,474/4,544 states — expected, because ~1.8 of ~2.6 legal
  candidates are targets.
* Re-randomised opaque ids (fresh RNG): **882/882** solved, unchanged. Shuffled candidate
  order: **882/882**, unchanged (all three seeds).

### 2.4 Seeds and checker

* All three seeds train on the same frozen train split and are evaluated on the same
  cases (manifest digests are constants, e.g. train `7e585356…`); they differ only in the
  weight initialisation and the shuffle.
* `check_b` contains no call to the executor, candidate enumerator, policies, progress
  measure or target-set routine (source scan: 0 forbidden calls); it has its own `i128`
  `Frac`, `gcd`, traversal, legality, successor reconstruction and operator count.

## 3. Fresh generalization evaluation

Fresh seed `0x7a7a28484a4b4a4b`; sets are not used for training or tuning.

| set | n | depth | mean ops | canonical overlap with train | structural overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| fresh_val | 1,000 | 1–3 | 3.5 | 167 | 343 |
| fresh_depth78 | 500 | 7–8 | 23.8 | 0 | 0 |
| fresh_combo (mul→div→sub chain, never in train) | 500 | 3–4 | 11.4 | 0 | 0 |
| fresh_shapes (not the structural-holdout templates) | 500 | 3–4 | 8.6 | 0 | 74 |

Solved (all three seeds give the same counts):

| set | reference | heuristic | random legal | random target | learned | bias-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fresh_val | 1,000 | 1,000 | 549–560 (55–56 %) | 1,000 | 1,000 | 1,000 |
| fresh_depth78 | 500 | 500 | 8–11 (1.6–2.2 %) | 500 | 500 | 500 |
| fresh_combo | 500 | 500 | 12–13 (2.4–2.6 %) | 500 | 500 | 500 |
| fresh_shapes | 500 | 500 | 83–87 (16.6–17.4 %) | 500 | 500 | 500 |

The learned policy has 0 invalid actions, 0 non-progressing actions and 0 budget-outs on
every fresh set; parameters 3,110 (24,880 bytes), train ≈ 4 s, eval ≈ 5 s per seed.

## 4. Why the bias-only policy gets 100 %

The model's score is `head(node) + bias[kind]`. With the encoder ignored, the rule is
"pick a reduction if one is legal, else `Stop`". Evidence on the reference-trace states:

| set | states | with a swap candidate | no target | only-swap legal | swaps examined | swap changes progress | swap changes value | swap opens a target | swap necessary |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 39,900 | 34,142 (85.6 %) | 0 | 0 | 66,198 | 0 | 0 | 0 | 0 |
| val | 4,544 | 3,862 (85.0 %) | 0 | 0 | 7,578 | 0 | 0 | 0 | 0 |
| depth_holdout | 21,497 | 19,782 (92.0 %) | 0 | 0 | 105,672 | 0 | 0 | 0 | 0 |
| fresh_depth78 | 11,880 | 10,087 (84.9 %) | 0 | 0 | 52,580 | 0 | 0 | 0 | 0 |
| fresh_combo | 5,685 | 5,503 (96.8 %) | 0 | 0 | 16,477 | 0 | 0 | 0 | 0 |

1. **Every successful trajectory can be completed by preferring reductions.** The
   three-line rule `prefer_reduce` (first legal target action, else `Stop`) solves
   8,277/8,277 train, 882/882 val, 862/862 structural, 769/769 compositional, 993/993
   depth, 958/958 adversarial and 1,000/1,000 + 500/500 + 500/500 + 500/500 on the fresh
   sets.
2. **Swaps are never necessary.** No non-terminal state has zero target actions, no state
   has only swaps legal, and no swap ever opens a target that did not exist.
3. **Swaps are not state-dependent progress actions.** Across 249,000+ examined swap
   applications the operator count never changed and the value never changed; the swap is
   a legal, reversible, non-progressing action whose only role is to waste budget.
4. **The target-set construction makes reduction universally preferable.** `T(s)` is
   exactly the set of legal reductions, so the optimal decision is a constant
   action-kind preference: any score with `reduce > swap` gives target mass 1. The learned
   biases are `bias_reduce = +4.98`, `bias_swap = −4.98` (seeds 1–3 within 0.01).
5. **The evaluation needs no exploration.** `budget = operators + 1 + 1` and every
   reduction is a target, so a policy that never swaps and stops at a constant root always
   succeeds; `random target` (uniform over target actions) solves 100 % of every set.
6. **Reference and heuristic exploit the same simplification.** Both only ever emit
   `ReduceNode` (non-progressing actions 0 in `r2_01b_results.json`) and both score 100 %.

**Concrete example.** `(add@7 (const@2 1) (add@5 (const@4 2) (const@1 3)))`, budget 5.
Legal: reduce@5, swap@5, swap@7, Stop is illegal. Targets: {reduce@5}. Reducing gives
`(add (const 1) (const 5))`, then `(const 6)`, then `Stop` — 3 actions. Swapping twice
(`swap@5`, `swap@7`) leaves the operator count at 3 with 2 actions spent and the task
unsolvable in budget. No state in any split resembles the converse (swap needed, reduce
unavailable).

## 5. Encoder contribution

| model | val (882) | fresh sets | notes |
| --- | ---: | ---: | --- |
| full learned model | 882/882 | 100 % each | 3,110 parameters |
| bias-only rule (encoder ignored) | 882/882 | 100 % each | 2 effective parameters |
| frozen encoder + trained biases | 882/882 | — | encoder never leaves its initialisation |
| random legal | 233/882 (26.4 %) | 1.6–55.8 % | wastes budget on swaps |
| random target | 882/882 | 100 % each | uniform over target actions |
| reference / heuristic | 882/882 | 100 % each | reductions only |

The encoder does change *which* target is chosen — in 1,285 / 1,333 / 1,298 of 4,544
decisions (28–29 %) the full model and the bias-only rule differ — but in every one of
those the two choices are both targets (`encoder_choice_diffs_both_targets` equals
`encoder_choice_diffs`). **There is no state in which the encoder's choice changes the
outcome**, because there is no state in which more than one action type is needed.
**The benchmark therefore cannot measure structural reasoning**: its only learnable signal
is "do not take the no-op action".

## 6. Limitations

1. The task's target set is "all legal reductions", so a constant action-kind preference
   is optimal; 3,108 of the 3,110 parameters have no effect on success.
2. The discriminability of the benchmark comes entirely from random legal wasting budget
   on swaps, not from any state-dependent choice.
3. `prefer_reduce` (a hand rule) matches the learned policy exactly; there is no gap for
   learning to close.
4. The fresh sets are generated by the same sampler with new seeds; they test seeds,
   depth, shapes and operator chains, not a different task.
5. All numbers are from one Linux sandbox run (rustc 1.75.0); the benchmark's own numbers
   were reproduced on the Windows host, the audit has not been.

## 7. Decision: CONDITIONAL PASS

**Why not FAIL:** there is no leakage and no exploitable artefact — overlap is zero on
every holdout axis, ids and candidate order are uninformative, the checker is independent,
the fresh-seed generalization is 100 %, and the discriminability gate (random legal ≪
reference/heuristic) holds.

**Why not PASS:** the evidence shows the learned policy's success is fully explained by a
two-scalar action-kind bias that a three-line hand rule reproduces; the tree encoder
contributes to which valid action is picked, never to whether the task is solved. The
result demonstrates that the model learns the task, not that it uses structural
representation.

**Smallest corrective experiment:** make the target depend on the state rather than only on
the action kind — e.g. a per-reduction cost (a budget in which some reductions are cheaper
than others), or a constraint the reduction must preserve (a bound on the value), so that
"reduce" alone is not always optimal and the choice among reductions matters.
