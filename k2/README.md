# k2 — the MicroMind experiment

`k2` is the model family for the MicroMind study (`unknown-xenon-star/ai_research`,
MICROMIND-EXP-001): does recurrent latent-state computation beat full-sequence baselines
on out-of-distribution directed-graph reachability at a matched inference-FLOP budget?

The question, from `research.md` / `findings.md`:

> At a matched inference-compute budget, does repeatedly updating a compact latent state
> improve out-of-distribution directed-graph reachability compared with (a) a conventional
> full-sequence Transformer and (b) a recurrent full-sequence Transformer?

The three models are **CLN-0** (Cognitive Loop Network, latent slots + shared recurrent
block), the **looped Transformer** (shared block over the full sequence) and the **deep
Transformer** (conventional). All three receive the same input encoding.

## Implementation order (MICROMIND-PROCEDURE-001)

| step | what | state |
| --- | --- | --- |
| 1 | generator + BFS oracle + unit tests | **done** (`src/k2/graph.rs`, `tests/k2.rs`) |
| 2 | common data interface and graph encoding | **done** (`src/k2/data.rs`) |
| 3 | CLN-0 | **host reference done** (`src/k2/model.rs`, finite-diff test, `k2 train`); device path next |
| 4 | looped Transformer | **host reference done** (`Looped` in `src/k2/model.rs`) |
| 5 | deep Transformer | **host reference done** (`Deep` in `src/k2/model.rs`, Cycle 006) |
| 6 | parameter/FLOP accounting and a small pilot | accounting **done** (Cycles 007–008); protocol frozen in Cycle 009 (`k2/PROTOCOL.md`); the pilot is gated on Cycle 010 |

## Step 1–2: the data

A sample is a directed graph on `n <= 32` active nodes (a `u32` bitmask per node: bit `j`
of `adj[i]` is the edge `i -> j`), a source, a target, and a binary label.

- **BFS oracle** (`graph::bfs`): shortest directed path length, `None` when unreachable.
  The oracle defines the labels, never the model. Tested on the six hand-built cases in
  the procedure (direct edge, chain, cycle, disconnected, one-way, `s == t`).
- **Positives** (`graph::gen_positive`): plant a simple path of exactly `p` edges, add
  distractor edges, then keep the graph only if BFS returns exactly `p`.
- **Hard negatives** (`graph::gen_negative`): degree-preserving two-edge rewiring
  `(a,b),(c,d) -> (a,d),(c,b)` until the target is unreachable, so every node keeps its
  in- and out-degree (the positive/negative classes then match on degree statistics).
- **Node permutation** (`graph::permute`): node ids are shuffled per sample (rows,
  columns, source, target together), so index position carries no information.
- **Encoding** (`data::encode(sample, node_to_slot)`): one token per node in 32 slots,
  **67 features** per token:

  | indices | meaning |
  | --- | --- |
  | `0..31` | outgoing adjacency bits, indexed by destination slot |
  | `32..63` | one-hot identity of the node owning this row (the token's own slot) |
  | `64` | source flag |
  | `65` | target flag |
  | `66` | active flag |

  plus an active-slot mask. Inactive slots are an all-zero row with mask 0.

- **Slot mapping** (`data::random_slot_map(rng, n)`): a node -> slot bijection drawn from
  the caller's RNG, so active nodes land anywhere in the 32 slots (not only the first
  `n`). The same mapping is used for the adjacency row ownership, the adjacency
  destination columns, the identity one-hot, the source and target flags and the mask.
  `data::validate_slot_map` rejects a wrong length, a duplicate slot or a slot outside
  `0..31`. The identity one-hot is what fixes row ownership: adjacency column `j` names
  slot `j`, and the token says which slot owns its row.

  The 67-feature `data::encode` tensor is the **serialization / debugging** view. The
  models do not consume it: a dense projection over those 67 coordinates would weight
  the 32 adjacency columns and the 32 identity bits position-specifically and so break
  permutation symmetry (Cycle 002 measured that).
- **Model input** (`data::encode_graph(sample, node_to_slot)` → `GraphInput`):
  per-slot flags `[L, 3]` (source, target, active), the directed adjacency `[L, L]` as a
  separate pairwise relation tensor, and the active mask `[L]`.

### Frozen splits (`graph::TRAIN` / `VAL` / `TEST` / `VAL_LEN` / `TEST_LEN` / `STRESS`)

| slice | active nodes | positive shortest-path lengths |
| --- | --- | --- |
| train | 8–16 | 2, 4, 6, 8 |
| val | 17–23 | 2, 4, 6, 8 |
| test (primary) | 24–32 | 2, 4, 6, 8 |
| val_len | 16 | 10 |
| test_len | 16 | 12, 14 |
| stress | 24–32 | 12, 16, 20 where feasible |

The graph-size shift and the path-length shift are separate slices on purpose: the
primary score is the size slice only.

## Step 3: CLN-0

`src/k2/model.rs` — the host reference (the parity oracle for the GPU port):

- `H = enc_forward(flags, adj, mask)` — the shared permutation-equivariant graph
  encoder (see below), NOT a dense projection of a flat feature vector
- `S_0 = E_S + CrossAttn(LN(E_S), H, H)` — K learned latent slots
- per cycle (shared weights, full BPTT): `A = CrossAttn(LN(S), H, H)`, `U = S + A`,
  `V = U + SelfAttn(LN(U))`, `S' = V + MLP(LN(V))`
- decoder: mean over the K slots → a linear → one logit; binary cross-entropy
- the cross-attention keys are the *active* node slots (the mask), so padded slots
  contribute nothing

`tests/k2_model.rs` checks the analytic gradient against finite differences on a tiny
config, and that the model can overfit a 16-sample batch.

## The shared graph encoder (Cycle 003)

Both models use the same encoder, with shared weights across nodes: a small
message-passing stack of `enc_hops` rounds (4 by default).

```
u_i        = silu(bf + W_f F_i)                node flags (source, target, active)
h_i^(0)    = u_i
agg_i^r    = sum_{j: A[i,j] = 1} h_j^(r)       out-neighbour aggregation (the relation)
h_i^(r+1)  = silu(bh_r + h_i^(r) W_s[r] + agg_i^r W_n[r])       r = 0 .. enc_hops-1
H          = h^(enc_hops)
```

`W_f: 3 x d`; per round `W_s[r], W_n[r]: d x d` and `bh_r: d`. Every step is node-wise and
shared; the adjacency enters only as the pairwise relation in the aggregation (a sum over
the neighbour set), never as fixed per-coordinate weights. Under a slot permutation `P`
the flags, both adjacency axes and the mask permute together and every `h^(r)` permutes
with them: `Encode(P A P^T, P F, P m) = P Encode(A, F, m)`. Since the rest of each model
is a shared attention block plus a mean-over-active-slots readout, the logit is then
invariant to the slot permutation.

Why 4 rounds (Cycle 004): with a single round every node carried only its own flags plus
the sum of its neighbours' flag embeddings, so the encoded graphs of different samples
were almost identical — the initial logit spread over a 16-sample batch was 0.009 (vs
0.044 for the old dense encoder) and the loss sat at ln 2 for ~120 AdamW steps, failing
the 80-step overfit test. Deepening the message passing restores sample-specific
structure: measured on the same deterministic batch, 80-step best loss is 0.693 (1 round),
0.54 (2), 0.34 (4), 0.20 (8); with `enc_hops = 4` the overfit test passes on seeds 7/8/9.

`tests/k2_model.rs` checks all three numerically: encoder equivariance (`encode()` on a
permuted input must equal the permuted `H`), CLN-0 logit invariance and looped logit
invariance (same parameters, same graph, permuted slots), plus the finite-difference
gradient checks that cover the encoder parameters. Both recurrent models also have a
tiny-batch fit test on the same deterministic 16-example batch (80 AdamW steps, best BCE
< 85 % of the initial BCE): `cln0_can_overfit_a_tiny_batch` and
`looped_can_overfit_a_tiny_batch` (Cycle 005; measured best BCE ~0.31 for CLN-0 and
~0.11 for the looped model on seed 7).

## Step 4: looped Transformer

`Looped` — the full node-token sequence `H [L, d]` is the state; one shared Transformer
block (`H += Attn(LN(H), H, H)`, `H += MLP(LN(H))`, masked to the active slots) is applied
`cycles` times, then mean-pooled over the active nodes → one logit. Same encoder, same
mask, same head as CLN-0; the block weights are shared across cycles (full BPTT), which is
the point of the comparison.

## Step 5: Deep Transformer baseline (Cycle 006)

`Deep` — the non-recurrent baseline: the same shared equivariant encoder, then `layers`
ordinary Transformer blocks, each with its **own** parameters (no weight sharing across
depth), the same masked attention and MLP as the looped model, then the same masked
mean readout and BCE-with-logits target.

`DeepConfig { slots, d, heads, layers, d_ff, enc_hops }`; `Deep::to_flat/from_flat`
round-trip every parameter, `Deep::encode(&GraphInput)` exposes `H` for the equivariance
test. At d 32, heads 4, layers 4, ff 64, enc_hops 4: 42 145 parameters. `k2 train
--model deep [--layers N]` trains it the same way as the other two models.

Tests: `deep_transformer_can_overfit_a_tiny_batch` (same 16-example batch, seeds and
80-step / 85 % criterion), `deep_gradients_match_finite_differences`,
`deep_is_invariant_to_slot_permutation`, `deep_parameter_roundtrip_and_forward`.

## Inference-cost accounting (Cycle 007, refined in Cycle 008)

`src/k2/cost.rs` — one convention for all three models: **1 MAC = 2 FLOPs**, per example
(batch 1). Two clearly named measures:

- **dense-equivalent upper bound** (`Cost`, `cln0_cost`, `looped_cost`, `deep_cost`):
  every projection counted as if dense; the encoder aggregation charged at `L²·d` per
  round and the flags projection at `3·L·d`. An upper bound, not executed work.
- **graph-dependent executed work** (`GraphCost`, `cln0_graph_cost`, ...): from the loops
  of `enc_forward` — flags projection only for nonzero flag entries (`nonzero_flags·d`
  multiply-adds), neighbour aggregation only for present edges (`hops·edges·d`
  **additions**, reported apart from the MACs), the two per-round projections dense
  (`hops·2·L·d²`). `GraphCost { encoder_macs, encoder_adds, arch, head, total_macs,
  total_adds, flops }`.

Excluded in both: bias/residual adds, LayerNorm, SiLU, softmax, the key mask, the masked
mean readout, the `mm` zero-input skip on dense activations and memory movement.

| component | MACs |
| --- | --- |
| encoder flags projection | `3·L·d` |
| encoder round (× hops) | `L²·d` (aggregation, dense bound) + `2·L·d²` |
| attention (nq, nk) | `2·nq·d² + 2·nk·d² + 2·nq·nk·d` |
| MLP over n rows | `2·n·d·d_ff` |
| head | `d` |

`cln0_cost` = encoder + cross-attention(K→L) + cycles × (cross + self + MLP) + head;
`looped_cost` = encoder + cycles × (self-attention(L→L) + MLP) + head;
`deep_cost` = encoder + layers × (same block) + head. `encoder_edge_macs` gives the
executed aggregation cost (`edges·d` per round) as an optional bound.

```
cargo run --release --bin k2 -- cost --model cln0 --d 32 --k 4 --heads 4 --cycles 4 --ff 64 --hops 4 --edges 120 --nzflags 18
cargo run --release --bin k2 -- match --tol 0.02 [--out k2match.json]
```

At d 32, heads 4, cycles/layers 4, ff 64, hops 4: CLN-0 941 088 MACs, Looped 1 707 040,
Deep 1 707 040 (dense-equivalent); graph-dependent, for edges 120 / nonzero flags 18 the
encoder is 262 720 MACs + 15 360 adds (CLN-0 total 807 520 MACs).

`k2 match --tol 0.02` searches the grid (slots 32, d ∈ {16,24,32,48,64}, ff ∈ {2d,4d},
heads ∈ {2,4} dividing d, hops ∈ {2,4}, k ∈ {4,8,16}; **CLN-0 cycles 1..=32, Looped
cycles 1..=32, Deep layers 1..=16** — no tie between looped cycles and deep layers) for
triples sharing one encoder configuration whose three costs lie within the tolerance of
the looped cost (the budget). It prints the candidate counts, the feasible-triple count
and the selected triple (smallest max relative deviation, then smallest budget), and
`--out FILE` writes a deterministic JSON report (grid, bounds, counts, every feasible
triple, the selection). Under the dense-equivalent mode 1 094 triples are feasible at
2 %; the selected one is an exact match at 755 216 MACs: CLN-0 d16 k8 cycles14 /
Looped d16 cycles7 / Deep d16 layers7 (heads 2, ff 32, hops 2). Tests: `tests/k2_cost.rs`.

## Cycle 009 — experiment readiness, protocol freeze, audit

Cycle 009 adds no model change. It freezes the protocol and adds the audit tooling:

| file | what |
| --- | --- |
| `k2/EXPERIMENT_MANIFEST.json` | the frozen manifest (schema 1, cycle 9): candidates, cost convention, grid/bounds/tolerance, splits, seed policy, protocol, metrics, success criterion, unresolved blockers, gate |
| `k2/PROTOCOL.md` | the human-readable protocol and its blockers |
| `k2/TRAINING_REPORT_TEMPLATE.md`, `k2/EVALUATION_REPORT_TEMPLATE.md` | what a pilot run and an evaluation must record |
| `src/k2/json.rs` | zero-dependency JSON value, parser and writer |
| `src/k2/manifest.rs` | builds and validates the manifest against the cost and model code |
| `src/k2/audit.rs` | split audit, leakage checks, the degree-only shortcut baseline, regeneration check |

`k2 audit --data DIR [--seed N] [--regen] [--out FILE]` reads the six `K2D1` files and
recomputes everything with the BFS oracle: class balance, per-`n` and per-path buckets,
invalid samples, label and distance mismatches, degree-mismatched pairs, unpaired
samples, duplicate graphs, duplicate queries, relabelled duplicates (1-WL fingerprint),
cross-split leakage, and a logistic-regression shortcut baseline on degree statistics
only (`n`, edges, density, source out-degree, target in-degree, mean degree, max
out-degree, max in-degree; 2000 full-batch GD steps, deterministic). `--regen` with
`--seed` regenerates the splits from that seed and reports per-split mismatches.
`--out FILE` writes the JSON report (`schema: k2-audit-v2`; Cycle 010 added the exact
isomorphism verdicts, the provenance block and the adversarial slices).

`k2 manifest [--out FILE] [--validate FILE]` prints or writes the manifest and validates
a manifest file (schema, SHA shape, candidate configs re-measured against
`Cln0/Looped/Deep::init(..).n_params()` and the cost module, matched within the
tolerance, splits equal to the `SplitSpec` constants, nulls stay null, gate closed).

`k2 train ... --no-test` skips the test-split evaluation; the protocol requires every
pilot run to pass it. `k2 train` now honours `--hops` (it hard-coded `enc_hops = 4`
before Cycle 009). `graph::gen_split_stats` reports rejected candidates split into
infeasible bucket / positive / negative, and `k2 gen` prints that breakdown.

Tests: `tests/k2_audit.rs` (13), `tests/k2_manifest.rs` (10).

## Cycle 010 — final cycle: exact audit, adversarial holdouts, pipeline, closeout

**Cycle 010 is the final cycle; no Cycle 011 is planned.** It adds the last pieces the
confirmatory run needs, and nothing else changes the models or the data recipe:

| file | what |
| --- | --- |
| `src/k2/sha256.rs` | SHA-256 (FIPS 180-4), zero dependencies; hashes the manifest and the audit report |
| `src/k2/audit.rs` | exact directed, source/target-preserving graph isomorphism (`isomorphic`, `relabel_verdict`) decides every 1-WL relabel candidate; per-split RNG start states; adversarial slice coverage; shortcut baseline with a 1000-rep example bootstrap 95 % interval; report schema `k2-audit-v2` |
| `src/k2/graph.rs` | four adversarial holdout slices (`gen_adv_split`, `AdvKind`): `adv_cycles`, `adv_branch`, `adv_highdeg`, `adv_degmatch` — evaluation-only, generated after the six primary splits |
| `src/k2/manifest.rs` | `final_manifest()` (schema 2, cycle 10) + `fill_measured()` (writes only measured values from the audit) |
| `src/bin/k2.rs` | `k2 gen --adv N`, `k2 eval`, `k2 manifest --final --fill --hash`; `k2 train` selects the checkpoint by validation accuracy (earliest step on ties) |
| `tools/k2_stats.py` | paired CLN-0-vs-baseline statistics, 10,000-replicate hierarchical bootstrap, the pre-registered decision rule |
| `k2/CYCLE010_MANIFEST.json`, `.sha256` | the frozen final manifest and its hash |
| `k2/PROTOCOL.md`, `k2/REPRODUCE.md`, `k2/CYCLE010_REPORT.md` | the final protocol, the exact commands, the report template |
| `tests/k2_final.rs` | SHA-256 vectors, exact isomorphism, a 1-WL collision that is not an isomorphism, the adversarial slices, the final manifest and its hash |

New commands:

```
k2 gen   --out k2data --seed 1 [--adv 2000]
k2 audit --data k2data --seed 1 --regen --out k2/audit_report.json [--commit SHA]
k2 manifest --final --fill k2/audit_report.json --out k2/CYCLE010_MANIFEST.json --hash
k2 eval  --data k2data --ckpt runs/cln0_s1/cln0.bin --split test --out runs/pred/cln0_seed1_test.json --seed 1 --allow-test
python tools/k2_stats.py --pred-dir runs/pred --split test --out k2/stats_report.json
```

`k2 eval` reads a `K2W1` checkpoint (the family is read from the header, the encoder hop
count is recovered from the parameter count), scores one split with the deterministic
slot-map RNG `seed ^ 0x5eed`, and writes per-example predictions (`k2-pred-v1`) plus
accuracy, reachable/unreachable accuracy, the confusion matrix and per-`n` / per-path
accuracies. It refuses every held-out split (anything except `train` and `val`) unless
`--allow-test` is passed.
`k2 train` now saves the checkpoint with the best validation accuracy (earliest step on
ties) instead of the final step.

The full step-by-step run is in `k2/REPRODUCE.md`.

## Running it

```
cargo run --release --bin k2 -- gen   --out k2data --seed 1
cargo run --release --bin k2 -- stats --data k2data/test.bin
cargo run --release --bin k2 -- audit --data k2data --seed 1 --regen --out k2/audit_report.json
cargo run --release --bin k2 -- manifest --validate k2/EXPERIMENT_MANIFEST.json
cargo run --release --bin k2 -- train --data k2data --out runs/k2_cln0 --model cln0 --steps 2000
cargo run --release --bin k2 -- train --data k2data --out runs/k2_looped --model looped --steps 2000
cargo run --release --bin k2 -- train --data k2data --out runs/k2_deep --model deep --steps 2000
cargo test --release --test k2 -- --nocapture
cargo test --release --test k2_model -- --nocapture
cargo test --release --test k2_cost -- --nocapture
cargo test --release --test k2_audit -- --nocapture
cargo test --release --test k2_manifest -- --nocapture
cargo test --release --test k2_final -- --nocapture
```

`gen` writes `k2data/{train,val,test,val_len,test_len,stress}.bin` (10 000 / 2 000 / 2 000
/ 2 000 / 2 000 / 2 000 by default) in the `K2D1` format (`data.rs`).

Measured generation rates (same algorithm, simulated): for the primary buckets the
positive generator succeeds ~100 % of the time and the degree-preserving negative ~96–100 %;
for the stress bucket the long paths are rare by construction (`n=24, p=20` succeeds ~1 %
of attempts), so that slice is slow to fill — it is "where feasible", as the procedure says.
