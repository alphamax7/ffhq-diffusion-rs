# R2-01 — Implementation Plan

**Task:** `reasoning/R2_01_SARVAM_IMPLEMENTATION_TASK.md` (ai_research `7634c7f`)
**Repository:** `alphamax7/ffhq-diffusion-rs`, branch `r2-00`
**Date:** 2027-01-01
**R2-00 closeout:** commit `59dffc0` (report, test output and results JSON reconciled with the
16-test run)

## Repository reconnaissance

* Rust 2021 crate, zero external dependencies, `lto = "fat"` release profile, modules under
  `src/`, binaries in `src/bin/`, integration tests in `tests/`.
* R2-00 lives in `src/r2/` (`math.rs`, `logic.rs`, `generator.rs`, `baseline.rs`,
  `learned.rs`); the R2-01 work goes beside it in the same module directory and touches no
  diffusion, LLM, K2 or R01 code.
* Toolchain used for this run: `rustc 1.75.0`, `cargo 1.65.0`, Linux x86_64, CPU only.
  The release build was made with `CARGO_PROFILE_RELEASE_LTO=false
  CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16` (the crate's own release profile uses fat LTO,
  which does not fit the sandbox memory ceiling); the code is unchanged.

## Modules

| file | contents |
| --- | --- |
| `src/r2/expr.rs` | `Expr` AST, canonical text and parser, exact evaluation, `State` with opaque node handles, `Action` (`ReduceNode`, `Stop`), candidate enumeration, legality, executor, reference policy (post-order, left operand first), independent heuristic policy (deepest, rightmost tie-break), and `check` — the independent checker with its own `i128` fractions |
| `src/r2/expr_gen.rs` | deterministic generator, structural splits, canonical/structural fingerprints, SHA-256 digests, leakage audit, histograms |
| `src/r2/expr_learn.rs` | the learned candidate scorer (tree encoder + scoring head), hand-written backpropagation, training, rollouts, metrics |
| `src/bin/r2_01.rs` | the run: manifest, digests, histograms, audit, baselines, three learned seeds, JSON |
| `tests/r2_01.rs` | Gates A–E tests (15) |

## Schema (version `expr::SCHEMA_VERSION = 1`)

* AST: `Const(Rational) | Neg | Add | Sub | Mul | Div`; exact arithmetic over the reduced
  rationals of `reasoning::rational`; a division by zero is `Error::State` and an overflow
  is `Error::Shape`, never a wrap. Text form: `(add (const 1/2) (const 3))`.
* Public state: `{ nodes: [ { id, kind, args } ], root }`, `nodes` sorted by id and equal to
  the set of nodes reachable from the root exactly once (a tree). Ids are opaque handles:
  the generator assigns a random permutation, so an id encodes no position, depth or value.
* Actions: `ReduceNode { id }` — legal only when `id` is an operator node whose immediate
  children are all constants and whose reduction is defined (a zero divisor is illegal);
  the successor replaces exactly that node by the resulting constant and drops its
  children. `Stop` — legal only when the root is a constant.
* Candidate enumeration: `ReduceNode` for every operator node in id order, then `Stop`
  (mechanical: current state and schema only).

## Generator and splits (version `expr_gen::GENERATOR_VERSION = 1`, seed `0x5232_3031_3031`)

| split | n | construction |
| --- | ---: | --- |
| `train` | 10,000 | depth 1–3, all five operators, constants `num ∈ [-4,4]`, `den ∈ {1,2,3}`, no template shape, no held-out operator pair |
| `val` | 1,000 | same distribution as train, its own seed |
| `structural_holdout` | 1,000 | six fixed templates only (right comb, left comb, balanced pair, nested negation, two depth-3 combs) — their shapes never occur in train or val |
| `compositional_holdout` | 1,000 | trees containing `sub` directly above `div` or `div` directly above `sub`; both operators occur separately in train, never adjacent |
| `depth_holdout` | 1,000 | depth 5–6 (train is depth ≤ 3) |
| `adversarial` | 1,000 | depth 3–4 with distractors: nested negation, zero-valued or identity (`0`, `1`) subexpressions, negative constants |

* Canonical fingerprint: commutative-normal text (`+` and `*` operands sorted), id-free;
  deduplicated globally across all splits.
* Structural fingerprint: the tree shape with operator labels, no constants.
* Values are bounded to `|num| ≤ 10^6`, `den ≤ 10^6`; a candidate that divides by zero or
  overflows is rejected by the generator, never stored.
* Deterministic PRNG: the crate's `SplitMix64`; per-split seeds `SEED ^ 0x1000..0x6000`;
  the structural holdout is generated first so its shapes can be excluded from train/val.

## Model

A compact tree encoder plus a scoring head (width `d = 12`):

1. bottom-up child-sum encoder: `Const` from six value features, `Neg` from its child, each
   binary operator from the concatenation of its two child embeddings, `tanh` at every node;
2. top-down context pass: `ctx(child) = tanh(W [ctx(parent); h(sibling)] + b)`, so a node's
   representation sees the whole tree, not only its own subtree;
3. scoring head: `score(node) = v · tanh(W_s [h(node); ctx(node)] + b_s)`.

3,108 parameters (24,864 bytes). Training: behaviour cloning of the reference reduction
order, softmax cross-entropy over the enumerated legal candidates, online SGD, 6 epochs at
lr 0.05, deterministic shuffle, three seeds (1, 2, 3). The reference action is the training
label only; no answer, trace position, split label or id is an input.

## Resource budget

CPU only, single thread, < 1 GiB, no network, no GPU. Measured: manifest 0.3 s, all
baselines about 2 s, each learned run 3.2 s train + 1.2 s evaluate, peak RSS 59 MiB, whole
run 15 s.

## Test map

| gate | test |
| --- | --- |
| A | `ast_serialization_roundtrip_and_validation`, `exact_arithmetic_edge_cases`, `state_validation_and_construction` |
| B | `local_reduction_preserves_value_and_changes_only_the_subtree`, `checker_accepts_valid_traces_from_both_orders`, `checker_rejects_corrupted_traces`, `checker_is_independent_of_executor_and_policies` |
| C | `opaque_id_reassignment_preserves_semantics_and_candidates`, `commutative_operand_swap_preserves_answer_and_action_semantics`, `candidate_order_does_not_encode_the_reference_action`, `model_inputs_exclude_answer_and_trace` |
| D | `manifest_is_deterministic_and_leak_free` |
| E | `baselines_and_learned_policy_on_the_smoke_manifest`, `analytic_gradients_match_finite_differences`, `every_legal_candidate_is_a_valid_target` |
