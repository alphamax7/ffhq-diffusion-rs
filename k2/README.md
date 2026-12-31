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
| 5 | deep Transformer | |
| 6 | parameter/FLOP accounting and a small pilot | |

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

Both models use the same encoder, with shared weights across nodes:

```
u_i   = silu(bf + W_f F_i)                 node flags (source, target, active)
agg_i = sum_{j: A[i,j] = 1} u_j            out-neighbour aggregation of the relation
h_i   = silu(bh + u_i W_s + agg_i W_n)     node state H_i  [L, d]
```

`W_f: 3 x d`, `W_s: d x d`, `W_n: d x d`, biases `bf`, `bh`. Every step is node-wise and
shared; the adjacency enters only as the pairwise relation in the aggregation (a sum over
the neighbour set), never as fixed per-coordinate weights. Under a slot permutation `P`
the flags, both adjacency axes and the mask permute together and `u`, `agg`, `h` permute
with them: `Encode(P A P^T, P F, P m) = P Encode(A, F, m)`. Since the rest of each model
is a shared attention block plus a mean-over-active-slots readout, the logit is then
invariant to the slot permutation.

`tests/k2_model.rs` checks all three numerically: encoder equivariance (`encode()` on a
permuted input must equal the permuted `H`), CLN-0 logit invariance and looped logit
invariance (same parameters, same graph, permuted slots), plus the finite-difference
gradient checks that cover the encoder parameters.

## Step 4: looped Transformer

`Looped` — the full node-token sequence `H [L, d]` is the state; one shared Transformer
block (`H += Attn(LN(H), H, H)`, `H += MLP(LN(H))`, masked to the active slots) is applied
`cycles` times, then mean-pooled over the active nodes → one logit. Same encoder, same
mask, same head as CLN-0; the block weights are shared across cycles (full BPTT), which is
the point of the comparison.

## Running it

```
cargo run --release --bin k2 -- gen   --out k2data --seed 1
cargo run --release --bin k2 -- stats --data k2data/test.bin
cargo run --release --bin k2 -- train --data k2data --out runs/k2_cln0 --model cln0 --steps 2000
cargo run --release --bin k2 -- train --data k2data --out runs/k2_looped --model looped --steps 2000
cargo test --release --test k2 -- --nocapture
cargo test --release --test k2_model -- --nocapture
```

`gen` writes `k2data/{train,val,test,val_len,test_len,stress}.bin` (10 000 / 2 000 / 2 000
/ 2 000 / 2 000 / 2 000 by default) in the `K2D1` format (`data.rs`).

Measured generation rates (same algorithm, simulated): for the primary buckets the
positive generator succeeds ~100 % of the time and the degree-preserving negative ~96–100 %;
for the stress bucket the long paths are rare by construction (`n=24, p=20` succeeds ~1 %
of attempts), so that slice is slow to fill — it is "where feasible", as the procedure says.
