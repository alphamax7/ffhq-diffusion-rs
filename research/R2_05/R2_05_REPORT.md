# R2-05 — Report: explicit working memory and state tracking

**Task:** `reasoning/R2_05_TASK.md` (ai_research) · **Branch:** `r2-05` (from `r2-04` at `8438c75`) · **Implementation commit:** `750a192`
**Date:** 2027-01-02
**Status: COMPLETE_EXECUTED** — implementation, tests and experiment were all run in the
implementation sandbox (rustc 1.101.0 from conda-forge, release profile).

## 1. Objective and hypothesis

R2-05 measures whether a learned model can **maintain and update task-relevant information
across a sequence**, including information that is no longer in the latest observation.
The task is a controlled working-memory experiment on a deterministic symbolic world, not
a language benchmark.

Hypothesis (bounded): a compact recurrent model that carries a hidden state between events
answers queries whose decisive write lies far earlier in the stream better than a
feed-forward model that sees only a bounded recent window, and both degrade gracefully
with the delay.

This is a bounded synthetic memory benchmark. Nothing here is evidence of human-like
memory or of general reasoning.

## 2. Environment (`src/r2/wm.rs`)

A **world state** is a finite set of records over entities:

* an attribute record `(entity, attribute) -> (value | tombstone, priority)`,
* a relation record `(relation, entity, entity) -> (present, priority)`.

A **stream** is a sequence of events. The event vocabulary:

| event | meaning |
| --- | --- |
| `set_attr(e, a, v, p)` | write the attribute, priority `p` |
| `del_attr(e, a, p)` | delete the attribute (a tombstone), priority `p` |
| `add_rel(r, x, y, p)` / `del_rel(r, x, y, p)` | write / delete a relation |
| `rename(from, to)` | move every record of `from` to `to` |
| `distract(e)` | a read-only event that changes nothing |
| `query_attr(e, a)` / `query_rel(r, x, y)` | a read; answered from the state so far |

Sizes: 8 entity slots, 3 attribute names, 4 values, 4 relation names, 3 priority levels.

### Semantics (explicit, as required)

* **Order.** Events apply in stream order. A query at position `i` is answered from the
  state reached by applying events `0..i`.
* **Precedence (conflicting updates).** Every write carries a priority. A write to a key
  whose current record has a *strictly higher* priority is ignored; an equal or higher
  priority replaces it, so an equal-priority later write wins. A deletion writes a
  tombstone under the same rule — it erases the value but leaves a priority that later
  lower-priority writes cannot override. The final record of a key is therefore the *last
  write among the writes of maximum priority*.
* **Rename.** `rename(from, to)` moves all records of `from` to `to`; on a collision the
  higher priority survives and an equal-priority collision keeps the record already at
  `to`. `from` is left empty. Generated streams rename only to an unused name and never
  reuse a retired name (the merge rule is still implemented and unit-tested).
* **Closed world.** `query_attr` answers `NONE` when there is no *current* value — never
  written or deleted; `query_rel` answers `NO`. Absence is a definite negative and the
  evaluator never answers "unknown". `State::query_open_world` implements the contrasting
  open-world reading (no record at all ⇒ unknown; a tombstone still answers negatively)
  and is **not** used for labels.

### Independent reference and checker

* **Reference** (`wm::replay`): replays the stream forward with the transition engine and
  answers each query from the state. It never uses a learned model. Every label in the
  manifest comes from this function.
* **Independent checker** (`wm_check`): re-derives the answer by scanning the stream
  **backwards** for the decisive write (last write of maximum priority, following renames
  backwards), sharing no code with the forward engine beyond the event type. It agrees
  with the reference on **100 %** of the 7000 generated streams and 12 778 queries
  (`generated_labels_are_exact`).
* Hand-checkable cases live in `tests/r2_05.rs`: update ordering, overwrite, delete,
  priority precedence, deletion as a write, rename (move, chain, merge, tie-break),
  relation add/delete, delayed recall, distractor invariance.

## 3. Generator, splits and fingerprints (`src/r2/wm_gen.rs`)

A stream is built around **one primary query** at the last position. The generator picks a
delay `d`, places the decisive write at `wi = (len - 1) - 1 - d`, fills the `d` positions
between `wi` and the query with events that do not touch the queried key (the irrelevant
events), and fills the prefix with arbitrary writes, distractors and at most one rename
of the queried entity. When the decisive write has priority > 0, a **dominated write** to
the same key is placed inside the delay window with probability 0.55 — a conflicting
update that must be ignored. Extra queries may be placed in the prefix (train-like
splits), so sequence-level accuracy is not degenerate.

Entity identifiers are randomised per stream (the used slots are a random subset of
`0..8` in random order). Irrelevant events are placed at random positions. Fingerprints
are the canonical event text and are unique across the whole manifest.

Every generated stream is replayed, checked by the backward checker, and rejected unless
the measured delay (to the decisive write) lies in the split's range.

| split | streams | queries | mean len | mean delay | mean depth | P(answer = NONE) | rename streams | conflict streams | digest |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `train` | 5000 | 9785 | 9.0 | 2.01 | 1.55 | 0.354 | 1326 | 1539 | `95bb52241226a560` |
| `val` | 400 | 782 | 9.0 | 2.04 | 1.57 | 0.326 | 111 | 124 | `40b19347c8fabb0c` |
| `long_sequence_holdout` | 300 | 481 | 26.2 | 2.76 | 2.33 | 0.189 | 85 | 103 | `a451e1a25dd1a161` |
| `entity_count_holdout` | 300 | 576 | 11.1 | 2.48 | 1.96 | 0.370 | 70 | 116 | `f5342b2c21697738` |
| `relation_combination_holdout` | 300 | 454 | 9.1 | 2.20 | 1.87 | 0.198 | 83 | 90 | `768eeb9ddf8660c2` |
| `delay_holdout` | 300 | 300 | 16.2 | 8.52 | 7.11 | 0.127 | 80 | 137 | `37c4addbc170e81c` |
| `paired` | 400 | 400 | 10.8 | 2.94 | 2.56 | 0.037 | 106 | 126 | `33e4578d30ca30fd` |

* **delay** = number of events between the decisive write and the query;
  **depth** = number of *writes* strictly between them (interference in the window).
* Holdouts: `long_sequence_holdout` has 20–32 events (train ≤ 12);
  `entity_count_holdout` uses 6–8 entities (train ≤ 4); `delay_holdout` has delay ≥ 8
  (train ≤ 6); `relation_combination_holdout` uses a set of relation names containing
  `r3`, which never occurs in a train stream, and every query there is a relation query.
* `paired`: 200 pairs of streams that share every event except **one** — the decisive
  write — and whose answers differ. Verified by the test `split_separation`.
* Generator version 1, seed `0x5235_3035_3031`.

## 4. Learned systems (`src/r2/wm_learn.rs`)

**Input.** One event is encoded as a one-hot block per field: event kind (8), entity slot
(8), second entity slot (8), attribute (3), relation (4), value (4), priority (3) = **38
features**. No field names an answer, a split, a delay, the query position, the
generator's intent or any other metadata; `features` is a pure function of one event
(tested). The answer head is masked by the query type (attribute queries can answer a
value or `NONE`; relation queries `YES` or `NO`); both models use the same mask.

**What memory is carried.**

* **Recurrent model (RNN).** A compact Elman RNN, `h_t = tanh(W_x x_t + W_h h_{t-1} + b)`,
  `h_0 = 0`, `H = 64`, with an answer head `W_o h_t + b_o` (7047 parameters, 56 KB). The
  hidden vector `h_t` is the only memory; it is not supplied by the environment. It is a
  function of events `0..=t` only (tested: truncating the stream after `t` leaves the state
  at `t` unchanged).
* **Bounded-window model.** A feed-forward MLP over the last `W = 4` events and the query
  event (input 38 × 5 = 190, one hidden layer of 64 tanh units, 12 679 parameters). It
  keeps **no** state between steps: events older than the window are invisible.

Both are trained with Adam (lr 0.01), 12 epochs, full-batch-per-stream SGD over the 5000
train streams (cross-entropy on the queries only), three seeds 1, 2, 3. Evaluation is
online, one event at a time.

## 5. Baselines

| baseline | what it does |
| --- | --- |
| `rule_based_state_tracker` | the exact transition engine replayed online — the reference |
| `last_observation` | rule: read the immediately preceding event only (`window_rule` with `w = 1`) |
| `window_rule_w4` | rule: scan the last 4 events for the most recent write to the queried key (no priorities, no renames) |
| `majority_answer` | the most frequent answer per query type, estimated on train (`attr → none`, `rel → no`) |
| learned RNN, learned window MLP | the two learned systems above |

## 6. Results (measured)

Exact answer accuracy, % (queries in parentheses; `results.json` holds counts and the
95 % Wilson intervals).

| policy | train | val | long_seq | entity_count | rel_combo | delay | paired |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `rule_based_state_tracker` | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| `window_rule_w4` | 80.3 | 78.0 | 67.6 | 74.8 | 81.3 | 22.0 | 56.5 |
| `last_observation` | 61.9 | 61.3 | 43.5 | 62.5 | 56.4 | 18.3 | 35.8 |
| `majority_answer` | 51.6 | 50.0 | 29.7 | 51.9 | 39.9 | 17.0 | 20.0 |
| learned window (W=4), seeds 1/2/3 | 75.7 / 79.7 / 78.1 | 65.0 / 67.3 / 65.3 | 46.0 / 48.0 / 47.8 | 60.1 / 61.6 / 61.1 | 80.4 / 80.4 / 81.5 | 33.0 / 29.3 / 36.3 | 33.2 / 45.8 / 41.8 |
| learned RNN (H=64), seeds 1/2/3 | 59.6 / 47.2 / 59.9 | 61.5 / 48.9 / 58.4 | 41.8 / 30.1 / 40.8 | 55.9 / 46.7 / 55.6 | 83.5 / 34.1 / 85.7 | 36.7 / 17.0 / 36.7 | 32.8 / 32.8 / 20.0 |

**Sequence-level accuracy** (every query of the stream correct), val split: window
38.5 / 42.2 / 41.2 %, RNN 34.8 / 17.2 / 29.5 %; `delay_holdout` is single-query so equal
to the answer accuracy there.

**Accuracy by delay** (val, seed 1, %): window 78.2 (delay 0) → 73.7 (1–2) → 46.9 (3–5) →
44.4 (6–8); RNN 73.5 → 70.9 → 44.0 → 40.0; `window_rule_w4` 100 → 89.8 → 54.8 → 24.4;
`last_observation` 100 → 61.4 → 34.4 → 22.2.

**Accuracy by depth** (val, seed 1, %): window 80.1 (0) → 69.3 (1–2) → 38.7 (3–5) → 40.0
(6+); RNN 77.2 → 63.4 → 37.7 → 40.0; `window_rule_w4` 99.6 → 84.8 → 41.9 → 20.0.

**By query type** (val, seed 1): window attr 56.6 %, rel 84.0 %; RNN attr 50.4 %,
rel 87.0 %. **With a dominated (conflicting) write in the window** (val, seed 1): window
63.7 %, RNN 59.0 %. **With a rename** (val, seed 1): window 64.4 %, RNN 60.4 %.

**Memory ablations** (mean exact accuracy over `val`, `delay_holdout` and
`long_sequence_holdout`, three seeds):

| model | setting | mean accuracy % |
| --- | --- | --- |
| window | W = 1 | 39.8 |
| window | W = 2 | 43.2 |
| window | W = 4 | 48.7 |
| window | W = 8 | 54.1 |
| RNN | H = 8 | 47.5 |
| RNN | H = 24 | 46.7 |
| RNN | H = 64 | 41.3 |

## 7. Interpretation — the main findings are negative

1. **The exact rule-based tracker is perfect; the learned systems are not.** Every learned
   system sits between `last_observation` and `window_rule_w4` on `val` and is far from
   the tracker. On `val`, the best learned model (window, 67.3 %) is 10.7 points below the
   hand-coded 4-event rule (78.0 %) and 32.7 points below the exact tracker.
2. **No learned model retains the information across a long delay.** On `delay_holdout`
   (decisive write ≥ 8 events back) the learned models reach 29–37 % against 17 % for
   `majority_answer` and 18 % for `last_observation` — a small gain, not recall. The
   recurrent model is *not* better than the bounded window there.
3. **Long sequences break both learned models**: 30–48 % against 67.6 % for the 4-event
   rule.
4. **The window ablation is the clearest memory signal we have**: the learned window model
   improves monotonically with its window (39.8 → 43.2 → 48.7 → 54.1 % from W = 1 to 8),
   which shows it *does* use the recent events it can see. The RNN hidden size has no
   effect (47.5 / 46.7 / 41.3 %).
5. **Seed variance is large** for the RNN (val 48.9–61.5 %; `relation_combination_holdout`
   34.1–85.7 %), so the RNN results are not stable.
6. **Neither learned model beats the simple heuristics on the paired split** (20–46 % vs
   56.5 % for `window_rule_w4`), i.e. neither reliably tracks *which* of two streams that
   differ in one earlier event it is reading.

The interpretation we can defend: with this one-hot event encoding, a single-hidden-layer
network cannot learn the key-matching function (compare the query key with the keys of the
remembered events) well enough from 9785 training queries — the hidden layer must allocate
units per (position × entity × attribute) combination. The training loss does fall
(1.54 → 0.68 for the window model), so the optimiser works; the failure is representational
and not a bug (the analytic gradients are verified against finite differences to < 1e-4).

**What is and is not retained.** What is retained: the last few events — the learned
window model's accuracy rises monotonically with its window, and both learned models beat
`last_observation` at delay 1–2. What is not retained: anything more than a few events
back, and in particular the decisive write in the delay holdout, the long sequences, and
the single crucial event that distinguishes a paired stream.

## 8. Tests (`tests/r2_05.rs`, 11 tests, all passing)

| test | what it checks |
| --- | --- |
| `update_ordering_and_overwrite` | later write wins at equal priority; queries do not change the state |
| `overwrite_and_delete_semantics` | delete then set, set then delete, deleting an unwritten key, the closed-world vs open-world reading |
| `priority_precedence_is_explicit` | lower priority ignored, equal priority later wins, higher wins, a deletion is a write, the backward checker agrees |
| `relations_and_rename_semantics` | relation add/delete/priority, rename moves attributes and relations, two renames in a row, merge priority and tie-break |
| `delayed_recall_and_distractor_invariance` | a write 6 events before the query is recalled; inserting distractors or writes to other keys never changes the answer; the decisive-write index is the early one |
| `generated_labels_are_exact` | the independent backward checker agrees with the reference on every query of the 7000 streams; every answer is legal for its query type; the recorded delays match |
| `split_separation` | every holdout property, the paired construction (exactly one event differs, answers differ), unique fingerprints |
| `generated_streams_exercise_the_semantics` | renames, dominated writes and `NONE` answers are frequent; both query types occur; the generator is deterministic |
| `online_only_input` | the hidden state at `t` is unchanged when the stream is truncated after `t`; a query's encoding has an empty value block |
| `gradients_match_finite_differences` | RNN `wx`, `wh`, `wo` and window `w1`, `w2` gradients vs central differences, tolerance 1e-4 |
| `baselines_and_learned_smoke` | the rule tracker is exact on every split; the learned models' loss falls and they beat chance on `val` |

R2 regression tests run on this branch: `r2_04` (8 passed), `r2_00` (16 passed), `r2_01`
(15 passed), `r2_01b` (11 passed), `r2_01c` (6 passed). `r2_02` still hangs in its manifest
test and `r2_03` still exceeds the 300 s ceiling — both unchanged by this task (they were
already recorded as pending in `research/progress.md`).

## 9. Commands actually executed

```text
# toolchain (fresh sandbox): micromamba from conda-forge, rust 1.101.0
cargo build --release --bin r2_05
cargo test --release --test r2_05 -- --nocapture          # 11 passed, 0 failed (1.5 s)
cargo test --release --test r2_04                          # 8 passed
cargo test --release --test r2_00 r2_01 r2_01b r2_01c      # 16 / 15 / 11 / 6 passed
./target/release/r2_05 research/R2_05/results.json         # 2 min 08 s, 7000 streams, 21 models
```

The binary accepts optional overrides (`out.json epochs lr rnn_hidden window window_hidden`)
for a sweep; the committed `results.json` is the run with the defaults
(epochs 12, lr 0.01, RNN H 64, window W 4, window H 64).

Evidence: `research/R2_05/results.json` (measured results only),
`research/R2_05/logs/experiment_stdout.txt`, `research/R2_05/logs/r2_05_test_output.txt`.

## 10. Success criteria

| requirement | status |
| --- | --- |
| deterministic symbolic environment with entities, attributes, relations, events | met (`wm.rs`) |
| overwrites, deletions, conflicting updates with explicit precedence, delayed queries, distractor events, renaming | met; all present in the generator and unit-tested |
| closed-world / open-world semantics defined explicitly | met (§2) |
| transparent state-transition engine and exact query evaluator, no learned model in the reference | met (`wm::replay`) |
| independent checker, hand-checkable cases, exact labels | met (`wm_check`, 100 % agreement on 12 778 queries) |
| (a) compact recurrent/stateful model, (b) feed-forward bounded-window model, memory stated | met (§4) |
| no hidden state summary, future event, answer key or generator metadata in the input | met (`online_only_input`) |
| online, one event at a time | met |
| holdouts: longer sequences, more entities, unseen relation combinations, longer delays | met (§3) |
| paired streams differing in one crucial earlier event | met (200 pairs) |
| baselines: last-observation, fixed-window, rule-based tracker, learned systems | met (§5) |
| randomised entity identifiers and irrelevant-event placement | met |
| exact accuracy, sequence-level accuracy, accuracy by delay/depth, memory ablations, three-seed variation, counts, confidence intervals | met (§6, `results.json` carries the Wilson intervals) |
| generator, transition engine, evaluator, models, tests, command, report, JSON, test output, commit hash | met |
| report weak results honestly | met (§7 — the learned systems lose to the simple rules) |

## 11. Limitations and unresolved issues

* The learned systems are weak (§7). This is reported as a negative finding, not hidden.
  A stronger architecture (a learned attention over the window, or a slot-memory model)
  is a natural follow-up but was not part of this task.
* Relation queries have a much larger key space (4 relations × 8 × 8 pairs) than attribute
  queries; the per-type accuracies in `results.json` should be read with that in mind.
* The generator's renames only target unused names, so the merge path of `rename` is
  exercised by unit tests but not by generated streams.
* The delay is defined to the *decisive* write (the last write of maximum priority), so a
  stream may contain a more recent *dominated* write inside the delay window.
* Every result here is on a small synthetic world; it says nothing about general reasoning.

## 12. Execution status

**COMPLETE_EXECUTED.** No manual execution is required for R2-05. Nothing is left pending.
