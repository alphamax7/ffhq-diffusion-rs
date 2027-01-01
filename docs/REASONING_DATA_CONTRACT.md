# Reasoning data contract (F13)

Status: implemented in `src/reasoning/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
layer introduced by F13: the typed reasoning-record schema, the exact oracles, the two
verified generators, the split profiles and their isolation, the leakage checks, the
curriculum, the corpus builder and the `Dataset` view.

Task: `research/framework/tasks/F13_MATH_REASONING_DATA.md`.
Design background: `FRAMEWORK_ARCHITECTURE.md` §3 (`data` = L7'), §3.1 (the F13 note),
`docs/DATA_CONTRACT.md` (the F08 layer this builds on).

## Modules

| path | contents |
| --- | --- |
| `src/reasoning/mod.rs` | module doc, the layering statement, the re-exports |
| `src/reasoning/schema.rs` | `Domain`, `Skill`, `Difficulty`, `Op`, `ArithExpr`, `Problem`, `Template`, `TraceStep`, `DerivationTrace`, `VerificationStatus`, `GeneratorId`, `ReasoningDraft`, `ReasoningRecord` |
| `src/reasoning/rational.rs` | `Rational` — exact reduced rationals over `i64` |
| `src/reasoning/oracle.rs` | `eval_arith_str`, `eval_tree`, `solve_linear`, `check_linear_solution`, `answer_of`, `verify_record_parts`, `verify_trace_parts` |
| `src/reasoning/generators/mod.rs` | the `Generator` trait, `GeneratedBatch`, the attempt budget, the request guard |
| `src/reasoning/generators/arithmetic.rs` | `ArithmeticGenerator` — four templates |
| `src/reasoning/generators/linear_eq.rs` | `LinearEquationGenerator` — three templates |
| `src/reasoning/split.rs` | `ValueRange`, `SplitProfile`, the three canonical profiles and their seeds |
| `src/reasoning/leakage.rs` | `LeakageReport`, `check_isolation`, `deduplicate` |
| `src/reasoning/curriculum.rs` | `Stage`, `stages`, `stage_of_level`, `Quota`, `balanced_schedule`, `check_difficulty_balance`, `largest_remainder` |
| `src/reasoning/corpus.rs` | `Corpus`, `generate` — the three splits plus the isolation report |
| `src/reasoning/dataset.rs` | `ReasoningDataset` — the `data::Dataset` view |

`reasoning` imports `crate::core`, `crate::data` and itself only. No file in
`src/reasoning/` contains `unsafe`, `std::env`, `std::time`, `static mut`, `thread_local!`,
`panic!`, `unwrap`, `expect`, a CUDA symbol, `crate::gpu` or `crate::tensor`; this is
asserted by `tests/reasoning_data.rs::reasoning_layer_source_rules` (comments stripped).

The only edits outside `src/reasoning/` and `tests/reasoning_data.rs` are one doc bullet
and one `pub mod reasoning;` line in `src/lib.rs`, this document, and the architecture
note. No pre-existing module was rewritten. `src/k2/**`, `k2/**`, `tests/data/*.bin`,
`ptx/**`, `Cargo.toml`, the binaries, the legacy LLM/U-Net/JEPA/BPE paths and every
pre-existing test file are untouched.

## 1. The record

```rust
pub struct ReasoningRecord {
    pub id: String,              // "arith-expr:arith.sum:train:000123"
    pub domain: Domain,          // one of the nine F13 domains
    pub skills: Vec<Skill>,      // non-empty skill tags
    pub difficulty: Difficulty,  // 1..=5, validated
    pub template: Template,      // the template family
    pub split: Split,            // train / validation / test
    pub problem: Problem,        // the canonical symbolic form
    pub surface: String,         // the natural-language surface form
    pub target: Target,          // typed answer (data::dataset::Target)
    pub trace: Option<DerivationTrace>,
    pub generator: GeneratorId,  // name + version
    pub seed: u64,               // the per-record RNG value
    verification: VerificationStatus,  // private
}
```

Every field the F13 task lists is present: stable id, domain, skill tags, difficulty,
problem representation, target, optional derivation/trace, generator/version, seed and
verification status.

**Surface form versus symbolic form.** `problem` is the canonical symbolic object and
`surface` is the natural-language rendering, kept in a separate field so a future
paraphrase generator can replace the surface text without touching the symbolic form or
the target. In F13 the surface form is a plain wrapper around the canonical text
(`"Compute ((3+4)*5)."`, `"Solve for x: 2*x+1=7"`). No precedence-reducing renderer is
implemented — see §7.

**Canonical form.** `Problem::canonical()` is the deduplication key:

- arithmetic: `arith:<fully parenthesised expression>` — `arith:((3+4)*5)`;
- linear equation: `lin:<a>*x<+/->b=<c>` — `lin:3*x+7=22`, `lin:-2*x-4=10`.

**The verification status is not settable.** `verification` is a private field and the
only constructor is `ReasoningRecord::verified(draft)`, which

1. validates the draft (non-empty id, non-empty skills, non-empty surface, the domain
   matches the problem's domain and the template's domain, the problem is well formed);
2. recomputes the answer with the oracle and compares it with the claimed target — a
   disagreement is `Error::State` and **no record is produced**;
3. checks the derivation trace (when present) step by step;
4. only then sets `VerificationStatus::VerifiedByOracle`.

There is no public way to build a record with `VerificationStatus::Unverified`, so a
model-generated answer cannot enter a corpus without the oracle agreeing. A record is
never trusted because a generator wrote it.

`ReasoningRecord::to_sample(index)` maps the record to a framework `Sample`: the canonical
text byte-encoded as token ids (`Input::Tokens`, each byte widened to a `u32`) and the
verified `Target`.

## 2. Targets

The target is a `data::dataset::Target::Structured` — the typed target of F08, never a
bare float vector:

| problem | target fields |
| --- | --- |
| arithmetic | `("value", Int(v))` |
| linear equation | `("x_num", Int(p))`, `("x_den", Int(q))` |

A rational answer is carried as a reduced numerator/denominator pair, so the label is
exact. `target_int` / `target_rational` read it back and reject a missing field, a
mistyped field and a non-structured target.

## 3. The oracles

An oracle is a program that recomputes the answer from the canonical problem. There is no
learned component and no floating point anywhere in the oracle path.

### 3.1 Two independent paths

The generator builds an `ArithExpr` tree and evaluates it bottom-up
(`oracle::eval_tree`). The oracle **parses the canonical text** and evaluates it directly
on the byte stream (`oracle::eval_arith_str`). They share no evaluation code; a bug in
one shows up as a disagreement and the record is rejected. This is two implementations,
not a proof — see §7.

Both use checked `i64` arithmetic: an overflow is an error, never a wrapped value.

### 3.2 Arithmetic oracle

Fully parenthesised grammar over `+ - * /`:

```
expr := '(' expr op expr ')' | digits
```

`+`, `-` and `*` use `checked_add` / `checked_sub` / `checked_mul`. `/` requires a
non-zero divisor **and** a zero remainder; `(7/2)` is an error, not 3. Literals are
non-negative: a negative value is written `(0-5)`, so the text form has exactly one
reading.

### 3.3 Linear-equation oracle

`solve_linear(a, b, c)` returns `x = (c - b) / a` as an exact `Rational`; `a == 0` is an
error (no unique solution). `check_linear_solution` then **substitutes the answer back**:
`a*x + b == c` in exact rational arithmetic. The solve and the substitution are two
different checks of the same claim.

`Rational` is always reduced with a positive denominator, computed in `i128` with the
result range-checked back into `i64`; two equal values therefore have the same
representation and `==` is exact. A denominator of zero is an error.

### 3.4 Trace verification

`verify_trace_parts` checks a `DerivationTrace` step by step:

- arithmetic — every step is `Eval { expr, value }`, `expr` must evaluate to `value`, the
  trace must end on the problem's own expression, and its last value must equal the
  target. The generator's trace is the post-order evaluation of the tree.
- linear equation — the trace must be exactly `SubtractBothSides { a, b, c, rhs }` (the
  equation must be the problem's own, and `rhs == c - b`) followed by
  `DivideBothSides { a, d, x }` (`d` must be the previous `rhs`, `x == d / a`, and `x`
  must equal the target).

A trace is kept as supervision only when every step verifies. A corrupted step, a trace
that stops before the whole expression, or a wrong final value is `Error::State` and the
record is not built.

## 4. Evaluation isolation

### 4.1 The split profiles

| | train | validation | test |
| --- | --- | --- | --- |
| seed | `0xA11CE00000000001` | `0xA11CE00000000002` | `0xA11CE00000000003` |
| templates | `arith.sum`, `arith.product`, `lin.integer_root` | `arith.nested`, `lin.rational_root` | `arith.exact_div`, `lin.negative_root` |
| operators | `+ - *` | `+ - *` | `+ - * /` |
| value range | `1..=20` | `1..=20` | `1..=60` |
| max depth | 2 | 2 | 3 |

The three template sets are **pairwise disjoint and cover all seven templates**, so the
validation and test scores are held-out-template scores by construction. The test split
additionally holds out an operator (`/`), a wider value range and a deeper composition.
Each split has its own seed, and the per-template seed is
`SplitMix64(split_seed ^ fnv1a64(template_name)).next_u64()`, so a template's stream
cannot coincide across splits.

`SplitProfile::validate` rejects a profile with no template, a duplicated template, no
operator, a depth of zero or an empty range.

### 4.2 The leakage checks

`leakage::check_isolation(train, validation, test)` returns a `LeakageReport` with five
counts, and reports rather than silently repairs:

| field | what it catches |
| --- | --- |
| `shared_templates` | a template family appearing in two splits |
| `cross_split_canonical` | the same canonical problem in two splits |
| `cross_split_near_duplicates` | the same near-duplicate key in two splits |
| `duplicate_ids` | a record id used twice anywhere |
| `within_split_canonical_duplicates` | the same canonical problem twice in one split |

The near-duplicate key is `template + sorted literal multiset + sorted operator multiset`
(arithmetic) or `template + sorted {|a|, |b|, |c|}` (linear equation), so `(3+4)` and
`(4+3)` share a key and a commuted copy of a training problem cannot hide in the test
set. A record whose `split` field disagrees with the list it was passed in is
`Error::State` — the check refuses to reason about a mislabelled corpus.

`leakage::deduplicate` removes exact canonical duplicates from a record list, keeping the
first, and returns the count removed.

`corpus::generate(count_per_template)` returns the `LeakageReport` even when it is not
clean; the caller decides. A clean report is expected by construction, and the check
exists to *prove* it for an actual corpus.

### 4.3 Measured result

`corpus::generate(200)` (1 400 records: 600 train / 400 validation / 400 test), CPU:

```
shared_templates=0  cross_split_canonical=0  cross_split_near_duplicates=0
duplicate_ids=0     within_split_canonical_duplicates=0
train      n=600  difficulty histogram (1..5) = [0, 2, 113, 485, 0]   max literal 20  max depth 2
validation n=400  difficulty histogram (1..5) = [0, 6, 104, 290, 0]   max literal 20  max depth 2
test       n=400  difficulty histogram (1..5) = [0, 0, 20, 181, 199]  max literal 60  max depth 3
```

Rejection rates (same run, `attempts` and `rejected_*` from `GeneratedBatch`):

| split | template | records | attempts | duplicate rejects | unsatisfiable rejects |
| --- | --- | --- | --- | --- | --- |
| train | `arith.sum` | 200 | 201 | 1 | 0 |
| train | `arith.product` | 200 | 200 | 0 | 0 |
| train | `lin.integer_root` | 200 | 200 | 0 | 0 |
| validation | `arith.nested` | 200 | 200 | 0 | 0 |
| validation | `lin.rational_root` | 200 | 340 | 3 | 137 |
| test | `arith.exact_div` | 200 | 221 | 0 | 21 |
| test | `lin.negative_root` | 200 | 200 | 0 | 0 |

The two non-zero rejection rates are structural, not a defect: `lin.rational_root`
rejects a draw when `p` is not coprime with `q` (about 40%), and `arith.exact_div`
rejects a draw when `a * b` has no proper divisor inside the value range that differs
from `a` and `b`.

The difficulty histogram is **not** balanced by generation: level 4 dominates the train
split. Balancing is a scheduling decision — see §5. No claim is made that the raw corpus
is difficulty-balanced.

## 5. Curriculum

Four stages, a partition of the difficulty range:

| stage | name | difficulty | skills |
| --- | --- | --- | --- |
| 0 | `primitives` | 1 | addition, subtraction |
| 1 | `single_skill_composition` | 2 | + multiplication |
| 2 | `multi_skill_composition` | 3 | + exact division, nesting, linear equation |
| 3 | `unseen_composition_and_extrapolation` | 4–5 | all of the above |

`stage_of_level(level)` and `stage_of(record)` are pure functions of the difficulty, so
no per-record stage label is needed. The difficulty of a problem is a deterministic
function of its symbolic form (`Problem::difficulty`):

- arithmetic: `1 + depth`, plus 1 when the largest literal is at least 10;
- linear equation: `2`, plus 1 when `|a| >= 10`, plus 1 when `|b| >= 10` or `|c| >= 10`;

clamped to `1..=5`.

**Balance.** `balanced_schedule(total, domains, difficulties)` allocates the budget
across domains by weight with the largest-remainder method (the shares always sum to
exactly `total`, and they differ by at most one), then splits each domain evenly across
the requested difficulty levels. `check_difficulty_balance(quotas, max_percent)` fails
when any one difficulty level exceeds the cap — that is the "avoid letting easy
high-volume tasks dominate" rule, and it is a hard error, not a warning.
`difficulty_share_percent` reports the shares.

## 6. Dataset and corpus

`ReasoningDataset::new(name, split, records)` re-validates the whole corpus:

- a record for another split is `Error::State`;
- a record that is not `VerifiedByOracle` is `Error::State`;
- **every record is re-verified with the oracle** — a record that no longer verifies is
  `Error::State`;
- a repeated canonical problem or a repeated id is `Error::State`;
- an empty corpus is `Error::Shape`.

`Dataset::get(i)` returns the `Sample`; the record stays reachable through
`ReasoningDataset::record(i)`, so nothing (template, skills, difficulty, trace, seed,
generator) is lost at the dataset boundary. `identity()` is
`(name, format_version = 1, items, content_digest)`, `preprocessing()` is
`reasoning_canonical_utf8_bytes` v1, `generator_version()` is the comma-joined generator
identities present (e.g. `arith-expr/1,lin-eq/1`) and `split_manifest()` is the digest of
the `template=split` lines the dataset was built from.

`Corpus::dataset(split)` builds the `ReasoningDataset` of one split. The F08 `DataLoader`
batches it with no change to the data layer (`tests/reasoning_data.rs::
the_dataloader_batches_a_reasoning_dataset`).

The token encoding is the canonical text's bytes widened to `u32`. It is lossless and
deterministic; it is **not** a subword tokenizer, and no vocabulary is claimed.

## 7. Oracle limits and known gaps

These are limits of what F13 implements, stated so no reader over-reads the evidence.

1. **Two domains only.** Arithmetic and algebra have a generator and an oracle. The
   other seven domains of `Domain` (sequences, number theory, geometry, logic, constraint
   satisfaction, graph algorithms, compositional) are named by the schema and have **no
   data and no oracle**. Nothing fabricates an instance for them.
2. **Exactness only.** Division must be exact; there is no remainder, no fraction result
   from arithmetic, no approximate or real arithmetic, no irrational results.
3. **Integer range.** All arithmetic is checked `i64`; a value outside the range is an
   error. `Rational` is bounded by `i64` numerator and denominator.
4. **Linear equations only.** One variable, integer coefficients, one unique solution
   (`a != 0`). No inequalities, no systems, no quadratics.
5. **The two evaluation paths are implementations, not a proof.** They share the checked
   arithmetic helpers' *contract* (overflow is an error) but not their code; agreement is
   evidence, not a correctness proof. A blind spot shared by both designs would not be
   caught — the hand-computed cases in the test suite are the third check.
6. **The surface form is a wrapper.** No precedence-reducing renderer and no paraphrase
   generator exist; `surface` embeds the canonical text.
7. **No tokenizer.** The model input is a byte encoding of the canonical text.
8. **Difficulty is a heuristic label.** The rule in §5 is deterministic and documented,
   but it is a design choice, not a measurement of human or model difficulty.
9. **The near-duplicate key is a heuristic.** Two problems with the same template and
   value multiset share a key; two structurally similar but differently valued problems
   do not. It is a leakage guard, not a semantic deduplicator.
10. **The difficulty histogram of a raw corpus is not balanced** (§4.3); balance is a
    scheduling concern (§5).
11. **No training was run.** F13 adds data infrastructure only. Nothing here measures a
    model, and no claim is made about reasoning ability.

## 8. Tests

`tests/reasoning_data.rs` (CPU only, no GPU, no driver, no clock, no network) — 49 tests
covering: the schema (difficulty range, domain and template round-trip, canonical forms,
problem validation, the difficulty rule, skill tags, the verified constructor rejecting a
wrong answer and a wrong trace), the oracles (canonical text evaluation, tree/text
agreement, non-exact division, overflow, malformed input, rational arithmetic, linear
solve and substitution, target-field typing), the two generators (determinism, a different
seed, oracle agreement on every record, hand-computed answers, profile range/depth/operator
compliance, dedup, refusal of a forbidden template, `generate_profile`), isolation and
leakage (profile partition, per-template seeds, a clean corpus, test extrapolation, a
detected shared template and duplicate, a refused mislabelled record, `deduplicate`), the
curriculum (stage ordering and partition, largest remainder, schedule balance, the
domination guard), the dataset and loader (samples, identity, determinism, refusal of a
bad corpus, batching), and the source rules.

Commands:

```
cargo test --test reasoning_data
cargo test --no-fail-fast
```
