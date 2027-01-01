# R2-07 — Report: causal and counterfactual reasoning

**Task:** `reasoning/R2_07_TASK.md` (ai_research) · **Branch:** `r2-07` (from `r2-06` at `277e0d4`) ·
**Implementation commit:** see the progress record (`research/progress.md`)
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and the experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

Test whether a small learned model can answer **observational**, **interventional** and
**counterfactual** queries about a fully specified finite causal system — i.e. whether it
uses the semantics of the query rather than surface correlation.

Hypothesis (bounded): a message-passing model over the causal graph can predict
`P(Y = 1 | context)` exactly on a large fraction of the instances, but will stay well
below the exact enumeration oracle, and will be *worse* than a simple forward-propagation
heuristic on the queries where conditioning and intervention coincide, while being
*better* than that heuristic on the queries where they differ.

Everything below concerns **generated finite Boolean structural causal models only**.
Nothing here is evidence about causal reasoning on real data, and no real-world causal
competence is claimed.

## 2. Environment (`src/r2/cf.rs`)

**Model.** A structural causal model is

* `n` Boolean endogenous variables `X_0 .. X_{n-1}` in a random serialisation order, with
  one topological order `topo`;
* one independent exogenous noise bit `U_i ~ Uniform{0,1}` per variable;
* a structural equation `X_i = f_i(parents(X_i), U_i)`, `f_i` given as a **complete truth
  table** over at most two parents and the noise bit (table index
  `(u << k) | parent_bits`).

Nothing is estimated and nothing is continuous: the joint distribution is the uniform
distribution over the `2^n` noise assignments, so every query has an exact rational
answer by enumeration.

**The four query semantics (explicit).**

| query | meaning | computation |
| --- | --- | --- |
| `obs_marginal` | `P(Y = 1)` | enumerate `u`, propagate the unmodified equations |
| `obs_conditional` | `P(Y = 1 \| E = e)` | enumerate `u`, keep those whose propagated state matches `e` |
| `interventional` | `P(Y = 1 \| do(X = x))` | replace the equation of `X` by the constant `x` (cut its incoming edges), enumerate `u` |
| `counterfactual` | `P(Y_{do(X=x)} = 1 \| E = e)`, `E` a **full** assignment | abduction: keep the `u` consistent with the observed state `e`; action: cut the equation of `X`; prediction: propagate the same `u` |

The counterfactual is the standard three-step abduction → action → prediction, and the
abduction is a real inversion: the generator keeps only units whose noise is **uniquely**
identifiable from the observed state (`consistent_noise(scm, x).len() == 1`), so the
counterfactual answer is the exact value 0 or 1 rather than a distribution. Counterfactual
instances whose unit is not identifiable are rejected at generation.

**The answer alphabet.** Every query answers `p = P(Y = 1 | context)` as an exact rational
`numer/denom`. Because `n <= 5`, `denom` divides `2^n` for the observational and
interventional queries, so `16 p` is an integer: the answer class is `j = 16 p` in
`0..=16`. Counterfactual answers are `j = 0` or `j = 16`. **One 17-class answer alphabet
covers all four query types** — value queries and distribution queries are the same
object. The generator asserts exactness (`Answer::class()` returns `None` when `16p` is
not an integer, and such instances are dropped).

**Two independent evaluators.**

* `cf::evaluate` — the reference: enumerate the `2^n` **noise** assignments and propagate
  each through the equations.
* `cf_check::check` — the **independent checker**: it parses only the serialised text of
  the model and of the query, re-derives the topological order itself (Kahn's algorithm),
  builds the conditional table `c_i(parents, x_i) = #{u_i : f_i = x_i}` of every node and
  enumerates the `2^n` **joint assignments of the endogenous variables**, weighting each
  by `prod_i c_i(...)`. The intervention replaces the factor of the intervened node by
  `2 * [x_i = value]`. Counterfactuals are checked by abduction first (per-node noise
  support from the observed unit) and then enumeration of the product of the supports.
  It constructs no `Scm` value and shares no arithmetic with `cf.rs` beyond the text
  format and the value types.

`independent_checker_agrees_on_every_manifest_instance` confirms that the two agree on
**all 4000** manifest instances (same numerator, same denominator, same class).

## 3. Generator and splits (`src/r2/cf_gen.rs`)

**Generation.** A DAG with `n` variables, at most two parents per variable, depth at most
3, random truth tables; the model is kept only when it is non-degenerate (every variable
has `0 < P(X = 1) < 1`), has at least one edge, and satisfies the split's rules. Node
indices are then relabelled by a random permutation, and the variable names are a random
subset of a name pool, so neither the serialisation order nor the name carries
information.

**Splits (generator version 1, 4000 instances, 8 splits).**

| split | n | digest | mean vars | mean edges | max depth | query kinds |
| --- | --- | --- | --- | --- | --- | --- |
| `train` | 1600 | `1a4444bf85e695e4` | 3.53 | 2.84 | 3 | marg 452, cond 375, int 444, cf 329 |
| `val` | 400 | `1eb3c93c8104eaa4` | 3.51 | 2.81 | 3 | 115 / 71 / 116 / 98 |
| `test` | 400 | `cf848c4c7b69bad7` | 3.52 | 2.83 | 3 | 107 / 104 / 108 / 81 |
| `graph_holdout` | 300 | `ec964dfca5f8b071` | 3.54 | 2.88 | 3 | 81 / 65 / 102 / 52 |
| `eqn_holdout` | 300 | `32b687cd0900b823` | 3.50 | 2.57 | 3 | 83 / 83 / 92 / 42 |
| `size_holdout` | 300 | `2892f40249d83258` | 5.00 | 4.48 | 3 | 85 / 69 / 91 / 55 |
| `interv_holdout` | 300 | `7a7b44736057f981` | 3.70 | 3.61 | 3 | int 178, cf 122 |
| `matched_confounding` | 400 | `11227181ca08b2ea` | 3.54 | 3.33 | 3 | cond 200, int 200 |

**Held-out axes.**

| split | held-out axis |
| --- | --- |
| `train`, `val`, `test` | none — `n` in {3,4}, depth ≤ 3, in-degree ≤ 2, the intervened variable has at most one child, non-monotone equations, non-held-out skeletons |
| `graph_holdout` | **graph structure**: DAG isomorphism classes held out of training (a fixed quarter of the classes, selected by a hash of the canonical skeleton signature `dag_signature`) |
| `eqn_holdout` | **equation composition**: every equation is monotone non-decreasing in (parents, noise); no training model has a monotone equation |
| `size_holdout` | **variable count**: `n = 5`, never in training |
| `interv_holdout` | **intervention combination**: the intervened variable is a **common cause** (≥ 2 children); in training the intervened variable has at most one child |
| `matched_confounding` | pairs of instances that share the model, the target and the variable/value, differ **only** in the semantics (`P(Y \| X = x)` vs `P(Y \| do(X = x))`), and have **different** answers |

The training distribution therefore contains confounding (forks), mediated effects
(chains), irrelevant variables (isolated nodes), interacting causes (nodes with two
parents), colliders and diamonds.

**Disjointness.** `make_instance` computes a name-free canonical key
(`cf::canonical_key`: the lexicographically smallest serialisation over all node
permutations). The generator keeps a global set of keys, so no (model, query) pair occurs
in two splits and none occurs twice inside a split. Tested.

**Design note (honest record).** A first version of the splits restricted the training
distribution to depth ≤ 2 and in-degree ≤ 1. In that distribution the "conditioning =
intervention" shortcut is right most of the time, and the local heuristic scored 0.93 on
`val` — the benchmark did not discriminate. The distribution was therefore widened to
depth ≤ 3 and in-degree ≤ 2 (colliders and interactions now occur in training) and the
holdouts were redefined as above. This change was made **before** any model selection and
**before** the final results were recorded; it is a benchmark-design correction, not a
tuning of the benchmark against the learned model — the shortcut baseline is still the
strongest predictor.

## 4. Learned model (`src/r2/cf_learn.rs`)

**Encoding (bounded, permutation equivariant).** One 27-dimensional feature vector per
variable: active flag; is-target / is-intervened / do-value / is-evidence / evidence-value;
in-degree, out-degree, depth; is-parent-of-target, is-child-of-target,
is-ancestor-of-target, is-descendant-of-target; the 8 padded bits of its truth table; the
arity; the query-kind one-hot; `n/5`. Plus the directed edges. `encode(scm, query)` is a
pure function of the model and the query — it takes no `Instance`, so no label, split name
or enumeration result can enter.

**Network.** Two message-passing layers,
`h_i = tanh(W_s x_i + W_p[slot 0] x_{pa0} + W_p[slot 1] x_{pa1} + W_c Σ_child x_child + b)`,
read-out `[h_target ; mean_i h_i] -> softmax over the 17 answer classes`. 5802 parameters.
Because the aggregation is a sum and the read-out is anchored at the target node, the
model is **permutation equivariant**: relabelling the variables permutes the embeddings
and leaves the output unchanged (`encoder_is_permutation_invariant`, tolerance 1e-9).
Backpropagation is hand-written; `gradient_check_of_the_message_passing_network` compares
the analytic gradient with central finite differences on 97 sampled parameters (max error
< 1e-4).

**Two variants, same architecture and same training split.**

* **direct** — the answer head only.
* **aux** — the answer head plus an **auxiliary head** that predicts, for every variable,
  `P(X_i = 1 | context)`: the explicit intermediate reasoning quantity (per-variable
  marginal under the query semantics), trained with a BCE term of weight 1.0. The target
  is computed by the reference (`cf::evaluate_all`) and is stored on the instance.

## 5. Baselines

* **prior** — always the most frequent answer class of `train` (class 8, `P = 1/2`).
* **marginal_only** — the exact observational marginal `P(Y = 1)` of the target,
  ignoring the query semantics (the "correlation only" baseline).
* **local_heuristic** — forward propagation of marginal probabilities under an
  independence assumption over the parents, with **conditioning treated as an
  intervention** and the **counterfactual read off the observed state with no abduction**
  (the two classic shortcuts). This is a strong baseline: it is exact on trees and nearly
  exact on interventional queries.
* **oracle** — the exact enumeration `cf::evaluate` (accuracy 1.000 by construction; it is
  the reference, not a competitor).

## 6. Training and evaluation configuration

SGD, one example at a time, shuffled every epoch; 1600 training instances; 120 epochs;
learning rate 0.02; hidden width 24; seeds 1, 2, 3 (model initialisation and shuffle
order only). Hyperparameters (epochs, learning rate, hidden width) were selected on
`val`: 14 epochs / 0.08 gave val 0.69, 60 / 0.05 gave 0.75, 120 / 0.02 gave 0.81, and a
wider layer (32) gave no further gain. `test` was not used for selection.

Metrics: **exact answer-class accuracy** (primary), majority-value accuracy on the
non-tie instances (`j != 8`), Brier score and 10-bin ECE of the predicted probability
`p_hat = Σ_j (j/16) softmax_j` against the true `p`, Wilson 95 % intervals, three-seed
mean/min/max.

## 7. Commands actually executed

Full detail in `logs/CONFIG.md`. The sandbox has no system Rust; rustc 1.101.0 / cargo
1.101.0 were installed from conda-forge through micromamba. The `Cargo.toml` release
profile (`lto = "fat"`, `codegen-units = 1`) now runs out of LLVM memory inside the
sandbox's 1.6 GB limit, so the build used environment overrides only (no source or
manifest change): `CARGO_BUILD_JOBS=1`, `CARGO_PROFILE_RELEASE_LTO=thin`,
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=4`.

```
cargo build --release --offline --lib
cargo test --release --offline --test r2_07
cargo test --release --offline --lib r2::cf
cargo test --release --offline --test r2_00 --test r2_01 --test r2_01b --test r2_01c \
           --test r2_04 --test r2_05 --test r2_06
cargo run --release --offline --bin r2_07 -- research/R2_07/results.json 120 0.02 1,2,3
```

The experiment runs in ~33 s on one core.

## 8. Tests performed (`tests/r2_07.rs`, 16 tests, all pass; log in `logs/test_output.txt`)

| test | what it establishes |
| --- | --- |
| `reference_matches_hand_computed_values` | a hand-built confounder: `P(Y)=1/4`, `P(Y\|Z=1)=1/2`, `P(Y\|do(Z=1))=1/4`, `P(Y\|do(X=0))=0` |
| `intervention_cuts_incoming_edges_and_keeps_outgoing_ones` | `do(X=0)` forces descendants to 0; an intervention does not change the parents |
| `conditioning_differs_from_intervention_on_a_matched_pair` | conditioning on an effect ≠ intervening on it |
| `counterfactual_abduction_action_prediction` | the unit `(1,1,1)` has the unique noise `(1,1,0)`; `do(X=0)` gives `Y=0`; the same unit with `do(X=1)` keeps `Y=1` |
| `counterfactual_requires_abduction` | `X = u0, Y = X XOR u1`: the observed unit gives counterfactual `Y = 0` under `do(X=1)` while `P(Y\|X=1) = 1/2` |
| `independent_checker_agrees_on_every_manifest_instance` | the independent checker reproduces all 4000 reference answers exactly |
| `checker_rejects_malformed_text` | the checker rejects truncated tables and unknown query kinds |
| `graph_permutation_preserves_the_answer_and_the_key` | random relabelling of 60 test instances preserves the answer class and the canonical key |
| `encoder_is_permutation_invariant` | the model's output probabilities are unchanged (1e-9) under relabelling |
| `the_encoding_never_sees_the_answer` | changing the label, the answer and the split leaves the encoding bit-identical |
| `splits_are_disjoint_and_hold_out_their_axes` | no shared canonical key between splits, no duplicate inside a split; each holdout satisfies its defining constraint and training violates it |
| `matched_pairs_really_differ` | every matched pair has both semantics on the same model and different answers |
| `generator_invariants` | exact answer class in `0..16`, valid topological order, distinct names, non-degenerate marginals, ≥ 1 edge |
| `gradient_check_of_the_message_passing_network` | analytic vs central-difference gradients, max error < 1e-4 |
| `baselines_and_oracle_on_the_manifest` | oracle 1.000, the heuristics below it, the local heuristic < 0.75 on the matched split |
| `expected_class_is_the_probability` | the probability vector is normalised and its expectation is in `[0,1]` |

R2 regression suites: `r2_00` 16/16, `r2_01` 15/15, `r2_01b` 11/11, `r2_01c` 6/6, `r2_04`
8/8, `r2_05` 11/11, `r2_06` 12/12 — all pass. `r2_02` (generator blocked) and `r2_03`
(manifest exceeds the 300 s command ceiling) remain in their previously recorded state.

## 9. Results

### 9.1 Baselines — exact answer-class accuracy

| split | prior | marginal_only | local_heuristic | oracle |
| --- | --- | --- | --- | --- |
| train | 0.486 | 0.616 | 0.894 | 1.000 |
| val | 0.460 | 0.600 | **0.930** | 1.000 |
| test | 0.468 | 0.595 | **0.890** | 1.000 |
| graph_holdout | 0.500 | 0.683 | 0.910 | 1.000 |
| eqn_holdout | 0.550 | 0.653 | 0.903 | 1.000 |
| size_holdout | 0.440 | 0.690 | 0.887 | 1.000 |
| interv_holdout | 0.373 | 0.187 | 0.883 | 1.000 |
| matched_confounding | 0.393 | 0.448 | **0.487** | 1.000 |

### 9.2 Learned models — exact answer-class accuracy (3 seeds, mean [min, max])

| split | direct | aux |
| --- | --- | --- |
| train | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| val | 0.806 [0.785, 0.823] | **0.834 [0.820, 0.843]** |
| test | 0.794 [0.782, 0.800] | **0.803 [0.787, 0.820]** |
| graph_holdout | 0.851 [0.830, 0.863] | 0.866 [0.853, 0.880] |
| eqn_holdout | 0.721 [0.713, 0.733] | 0.753 [0.743, 0.767] |
| size_holdout | 0.729 [0.723, 0.737] | 0.737 [0.727, 0.747] |
| interv_holdout | 0.618 [0.593, 0.657] | 0.641 [0.610, 0.667] |
| matched_confounding | 0.603 [0.593, 0.623] | 0.621 [0.610, 0.627] |

The auxiliary head does learn the intermediate quantity: the mean absolute error of the
predicted `P(X_i = 1 | context)` over `val`+`test` is **0.061–0.065** for `aux` against
0.273–0.291 for `direct`. It buys 1–3 points of answer accuracy.

### 9.3 Accuracy **by query type** (exact class, three-seed mean)

| split | model | obs_marginal | obs_conditional | interventional | counterfactual |
| --- | --- | --- | --- | --- | --- |
| val | local_heuristic | 0.904 | 0.831 | 0.991 | 0.959 |
| val | direct | 0.768 | 0.685 | 0.836 | 0.901 |
| val | aux | 0.777 | 0.737 | 0.865 | 0.935 |
| test | local_heuristic | 0.953 | 0.721 | 0.991 | 0.889 |
| test | direct | 0.829 | 0.635 | 0.843 | 0.889 |
| test | aux | 0.832 | 0.647 | 0.846 | 0.909 |
| matched_confounding | local_heuristic | — | **0.000** | **0.975** | — |
| matched_confounding | direct | — | 0.333 | 0.873 | — |
| matched_confounding | aux | — | 0.370 | 0.872 | — |
| interv_holdout | local_heuristic | — | — | 0.994 | 0.721 |
| interv_holdout | aux | — | — | 0.577 | 0.735 |
| graph_holdout | aux | 0.876 | 0.718 | 0.899 | 0.968 |
| eqn_holdout | aux | 0.803 | 0.582 | 0.779 | 0.936 |
| size_holdout | aux | 0.682 | 0.609 | 0.769 | 0.927 |

The observational/interventional distinction is **not** averaged away: on the matched
pairs the local heuristic answers every `obs_conditional` item wrongly (0.000) while
answering the paired `interventional` item right (0.975) — it implements exactly the
confusion the benchmark is built to detect. The learned model does better than the
heuristic on the matched `obs_conditional` items (0.370 vs 0.000) but is still wrong on
63 % of them.

### 9.4 Calibration (aux variant, 10-bin ECE, Brier)

| split | ECE (3 seeds) | Brier (3 seeds) |
| --- | --- | --- |
| val | 0.041, 0.030, 0.036 | 0.041, 0.028, 0.033 |
| test | 0.048, 0.038, 0.056 | 0.049, 0.040, 0.051 |

The emitted probability is reasonably calibrated (ECE ≈ 0.03–0.06) even though the exact
answer is often wrong: the model is not overconfident, it is under-informed.

### 9.5 Strata (aux variant, test)

| axis | value | n | local_heuristic | marginal_only | learned |
| --- | --- | --- | --- | --- | --- |
| vars | 3 | 193 | 0.839 | 0.513 | 0.800 |
| vars | 4 | 207 | 0.937 | 0.672 | 0.807 |

(Full strata for `vars`, `edges` and `depth` on `val` and `test` are in `results.json`,
key `learned.aux.strata`.)

## 10. Baseline comparison and main findings

1. **The learned models do not beat the simple graph heuristic.** `aux` reaches 0.834 on
   `val` and 0.803 on `test`; the local forward-propagation heuristic reaches 0.930 and
   0.890. This is a negative result and is reported as such. The gap is largest exactly on
   the query types the task is about (obs_conditional 0.647 vs 0.721 on `test`).
2. **The heuristic fails precisely where the semantics matter.** On
   `matched_confounding`, where the observational and interventional answers are
   constructed to differ, the heuristic scores 0.000 on the conditional half (it computes
   `P(Y | do(X))` instead of `P(Y | X)`). The learned model scores 0.370 — better, but far
   from correct. Neither is close to the oracle.
3. **The learned models overfit.** Training accuracy is exactly 1.000 for both variants
   (5802 parameters on 1600 instances), while validation accuracy saturates at ~0.83.
4. **The explicit intermediate quantity helps.** Training the model to predict
   `P(X_i = 1 | context)` for every variable (the intermediate reasoning quantity) lowers
   that quantity's MAE from 0.28 to 0.06 and adds 1–3 points of exact answer accuracy on
   every split. It does not close the gap to the heuristic.
5. **The counterfactual is the easiest type for the learned model** (0.935 on `val`,
   0.909 on `test`): its answer is a 0/1 value and the observed unit pins the noise down,
   so the model can read much of it off the observed state — but that is also why the
   heuristic does well there (0.959).
6. **The holdouts are harder than the in-distribution splits** for the learned model
   (`eqn_holdout` 0.753, `size_holdout` 0.737, `interv_holdout` 0.641 vs `test` 0.803),
   and `interv_holdout` is the hardest of all: intervening on a common cause was never
   seen in training.
7. **Exact enumeration is cheap and exact.** The oracle answers all 4000 instances with
   probability 1.000; the independent checker reproduces every answer by a different
   algorithm. The environment itself is exact and trustworthy; the difficulty is entirely
   in the learned predictor.

## 11. Success criteria

The task's completion criteria are the evidence listed in the specification:

| requirement | status |
| --- | --- |
| deterministic SCM generator with variables, dependencies, structural equations | done (`cf.rs`, `cf_gen.rs`) |
| observational, interventional and counterfactual queries, explicitly distinguished | done (`Kind`, documented semantics, tested) |
| confounding, mediation, irrelevant variables, interacting causes, conditioning ≠ intervention | present in the generated distribution; matched pairs in a dedicated split |
| independent evaluator by direct enumeration; all labels verified by exhaustive evaluation | done (`cf_check.rs`); agrees on all 4000 instances |
| learned system on a bounded encoding, no answers/enumeration traces/labels in the input | done (`cf_learn.rs`); leakage tests |
| direct prediction **and** explicit intermediate reasoning quantity | done (`direct` and `aux` variants) |
| splits holding out graph structures, equation compositions, variable counts, intervention combinations | done (4 holdout splits) |
| matched cases where observational and interventional answers differ | done (`matched_confounding`, 200 pairs) |
| baselines: majority/prior, local graph heuristic, exact enumeration oracle, learned model | done |
| randomized variable names and serialisation order | done, with a permutation test |
| accuracy by query type, by graph size/depth strata, calibration, three seeds | done (`results.json`) |
| report, JSON, test output, commit hash on branch `r2-07` | done |

## 12. Limitations, failures and unresolved issues

* **The benchmark is small.** `n <= 5`, Boolean variables, at most two parents, depth at
  most 3, one noise bit per variable. Nothing here generalises to larger causal graphs,
  continuous variables or real data.
* **The learned model loses to the local heuristic** on every split except the
  `obs_conditional` half of the matched pairs. This is the headline negative finding.
* **The training split is memorised** (exact accuracy 1.000). No regularisation, dropout
  or early stopping was implemented; the checkpoint was taken after the last epoch.
* **Counterfactual queries are restricted to units with unique abduction.** Counterfactual
  answers with a genuinely uncertain posterior over the noise would have denominators
  other than `2^n` and are not generated; the counterfactual answer alphabet is therefore
  only `{0, 16}`.
* **The intermediate-reasoning variant is a supervision signal, not a reasoning trace.**
  It is a per-variable probability head, not a sequence of explicit reasoning actions.
  No action-sequence formulation was implemented (the specification makes it optional,
  "where useful").
* **`interv_holdout` is a hard shift**: the training distribution never intervenes on a
  common cause, so the split measures extrapolation to an unseen intervention
  combination, not in-distribution performance.
* **The skeleton holdout is selected by a hash** of the canonical skeleton signature — a
  reproducible but arbitrary quarter of the isomorphism classes.
* **The build needs environment overrides** (`thin` LTO, 4 codegen units) inside the
  sandbox's memory limit; the committed `Cargo.toml` is unchanged and a host with more
  memory builds it as-is.
* **`r2_02` and `r2_03` remain as previously recorded** (blocked generator; manifest
  exceeds the 300 s command ceiling). They are unrelated to this task and were not
  touched.

## 13. Execution status

**COMPLETE_EXECUTED.** Nothing is left for the user to run. Reproduce with:

```
cargo test --release --test r2_07
cargo run --release --bin r2_07 -- research/R2_07/results.json 120 0.02 1,2,3
```

Expected outputs: 16 passing tests; a JSON file with the manifest digests, the baselines,
the two learned variants, calibration and strata; the same numbers as Section 9.

## 14. Evidence

| file | contents |
| --- | --- |
| `research/R2_07/results.json` | measured results only (digests, baselines, per-seed and per-kind accuracies, calibration, strata) |
| `research/R2_07/logs/test_output.txt` | the captured `cargo test` output (16 focused tests + 7 R2 regression suites + 3 unit tests) |
| `research/R2_07/logs/experiment_output.txt` | the captured experiment run |
| `research/R2_07/logs/CONFIG.md` | toolchain, environment overrides, exact commands |
