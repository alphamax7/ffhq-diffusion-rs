# Autograd contract (F03)

Status: implemented in `src/autograd/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
reverse-mode engine introduced by F03: the graph model, the gradient formulas and their
derivation, the edge cases, the lifetime/memory policy, and what F03 deliberately does
**not** do. Design background: `FRAMEWORK_ARCHITECTURE.md` §4.5, §10.2 and
`research/framework/tasks/F03_AUTOGRAD_ENGINE.md`.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/autograd/graph.rs` | L5 | `Op`, `Node`, `Saved`, `Var`, `Graph` — the tape and the recording API |
| `src/autograd/ops.rs` | L5 | pure host forward/VJP maths: `&[f32] -> Vec<f32>`, no graph, no driver |
| `src/autograd/engine.rs` | L5 | `Graph::backward`, `Graph::backward_with_grad`, topological order, accumulation, release |

`autograd` imports `crate::core` and `crate::tensor` only (enforced by
`tests/autograd.rs::autograd_layer_source_rules`, a source-text check). It contains no
`unsafe`, no `thread_local!`, no `static mut`, no `std::env`, no `unwrap`/`expect`/
`panic!`. No existing module was changed: `gpu.rs`, `kernels.rs`, `unet.rs`, `llm.rs`,
`llm_model.rs`, `jepa/**`, `k2/**`, `data.rs`, `bpe.rs`, `ckpt.rs`, the binaries and every
pre-existing test file are untouched by F03.

## 1. The graph is explicit — there is no global tape and no `no_grad` flag

`Graph` **is** the recording context. Every differentiable operation is a method on it:

```rust
let mut g = Graph::new();
let x = g.leaf(Tensor::from_slice(Shape::new(vec![2, 3]), &data)?, true);
let w = g.leaf(Tensor::from_slice(Shape::new(vec![2, 3]), &weights)?, true);
let y = g.mul(&x, &w)?;
let loss = g.sum(&y)?;
g.backward(&loss)?;
let dx = g.grad(&x)?.unwrap();
```

* A value is recorded exactly when the caller asks the graph to compute it. Nothing is
  recorded implicitly: there is no thread-local tape, no process-global "grad mode", and
  therefore no `no_grad` guard to enter and leave. "Do not record" is spelled either by
  using `Tensor` (which has no graph at all) or by `Graph::detach(&v)`, which returns a
  new leaf with `requires_grad == false` and no parent edge.
* Two graphs can be built interleaved; they share no state.
* `FRAMEWORK_ARCHITECTURE.md` §4.5 sketched `no_grad(f)`. F03 implements the explicit
  graph instead, which is the first option the task file allows ("use an explicit
  graph/context or clearly scoped recording guard"); the sketch is superseded, see the
  F03 note added to §3.1 of that document.

### Node, edges, `Var`

* `Node { op, parents: Vec<NodeId>, shape, requires_grad, saved }`. `op` is one of
  `Leaf, Add, Mul, MatMul, Sum, Mean, Reshape, Relu, Silu`; `parents` are the operand
  edges in operand order; `saved` is the forward context the backward rule needs.
* `Var { tensor: Tensor<'static>, node: NodeId, requires_grad, graph: Rc<()> }` — a
  handle, not an owner. It is not `Clone` (like `Tensor`); reusing a value means passing
  `&Var` to several operations, which is exactly what creates a shared subgraph.
* Graph identity is an `Rc<()>` token shared by a `Graph` and its `Var`s. An operation
  that mixes values from two graphs is `Error::Autograd("... belongs to a different
  graph")` — never a silent mix-up of node ids.

## 2. Lifetime, retention and memory release

* The `Graph` owns every node, every saved operand and every gradient buffer. Dropping
  the graph frees all of it; a `Var` cannot be used after its graph is gone.
* **One backward per graph. `retain_graph` is deliberately omitted.** After
  `Graph::backward`:
  * every node's `saved` context is replaced by `Saved::None`;
  * every *non-leaf* gradient is dropped as soon as it has been consumed (it is an
    intermediate);
  * leaf gradients are kept, because they are the result of the pass;
  * the graph is marked spent (`Graph::has_backwarded()`).
  A second `backward` / `backward_with_grad` on the same graph is
  `Error::Autograd("... retain_graph is not supported in F03, build a new graph")`, and
  recording a new node into a spent graph is `Error::Autograd` as well. Building a fresh
  graph is the supported way to take a second backward pass.
* Memory is therefore proportional to the *unprocessed* part of the graph during a
  backward pass, plus the leaf gradients afterwards.

## 3. Backward semantics

```rust
pub fn backward(&mut self, root: &Var) -> Result<()>;
pub fn backward_with_grad(&mut self, root: &Var, seed: &Tensor<'_>) -> Result<()>;
```

* `backward` requires a **scalar** root (`numel == 1`) and seeds it with `1.0`. A
  non-scalar root is `Error::Autograd`; the reduction is explicit: call `sum()` or
  `mean()` first, or use `backward_with_grad` with a seed of the root's shape.
* `backward_with_grad` is the explicit form for a non-scalar output (and the form the
  JEPA parity test uses). The seed's shape must equal the root's shape — that check is
  the "validate gradient shape" requirement.
* Traversal is an **iterative** post-order walk over the parent edges (no recursion, so
  a long chain cannot overflow the stack), reversed so that a node is visited only after
  every consumer of it. A cycle is reported as `Error::Autograd`; a tape built through
  `Graph` is a DAG by construction.
* A node's gradient is the sum of the contributions of every consumer: the first
  contribution creates the buffer, later ones are added in place, in the deterministic
  order of the walk.
* A parent with `requires_grad == false` receives no gradient buffer at all
  (`Graph::grad` returns `None` for it), and a value that no path from the root reaches
  keeps `None`.
* Every contribution is checked against the shape recorded for its parent node before
  accumulation; a mismatch is `Error::Autograd`.

## 4. Operations and gradient formulas

`g` is the upstream gradient of the output; shapes must match exactly (**no
broadcasting** in F03). All tensors are contiguous row-major.

| op | forward | backward (VJP) |
| --- | --- | --- |
| `add(a, b)` | `y = a + b` | `da = g`, `db = g` |
| `mul(a, b)` | `y = a ∘ b` | `da = g ∘ b`, `db = g ∘ a` |
| `matmul(a, b)` | `y = a @ b`, `a:[m,k]`, `b:[k,n]` | `da = g @ bᵀ`, `db = aᵀ @ g` |
| `sum(x)` | `y = Σᵢ xᵢ` (rank-0 scalar) | `dxᵢ = g` |
| `mean(x)` | `y = (1/N) Σᵢ xᵢ` (rank-0 scalar) | `dxᵢ = g / N` |
| `reshape(x, s)` | `y = x` reinterpreted as shape `s` | `dx = g` reshaped back to `shape(x)` |
| `relu(x)` | `yᵢ = max(xᵢ, 0)` | `dxᵢ = gᵢ · 1[xᵢ > 0]` |
| `silu(x)` | `yᵢ = xᵢ · σ(xᵢ)` | `dxᵢ = gᵢ · σ(xᵢ) · (1 + xᵢ(1 − σ(xᵢ)))` |

Derivations:

* **add / mul** — elementwise, so the Jacobian is diagonal: `∂yᵢ/∂aᵢ = 1` and
  `∂yᵢ/∂aᵢ = bᵢ`.
* **matmul** — `y_{ij} = Σ_k a_{ik} b_{kj}`. Then
  `∂L/∂a_{ik} = Σ_j g_{ij} b_{kj} = (g bᵀ)_{ik}` and
  `∂L/∂b_{kj} = Σ_i a_{ik} g_{ij} = (aᵀ g)_{kj}`.
* **sum / mean** — `∂(Σ x)/∂xᵢ = 1`; the mean is the sum scaled by `1/N`, so its VJP is
  the constant `g/N` broadcast to the input shape. This is the *only* place a constant is
  expanded to a full tensor, and it is a reduction VJP, not a general broadcast rule.
* **reshape** — contiguous re-interpretation of the same buffer: the VJP is the identity
  on the element sequence, with the original shape restored. The element count must be
  unchanged (`Error::Shape` otherwise), so no copy or reordering happens.
* **relu** — `y' = 1` for `x > 0` and `0` for `x < 0`. At `x = 0` the subgradient is
  **fixed at 0**, deterministically (documented, tested).
* **silu** — with `σ = σ(x)`: `d/dx [x σ] = σ + x σ(1 − σ) = σ(1 + x(1 − σ))`.

## 5. Numerical stability and determinism

* `sigmoid` is evaluated in the branch that cannot overflow: `1/(1+e^{-x})` for `x ≥ 0`,
  `e^{x}/(1+e^{x})` for `x < 0`. `silu` is therefore finite for every finite input
  (`silu(-1e30) = -0.0`, `silu(1e30) = 1e30`), tested.
* Every loop is a plain sequential loop over the contiguous buffer in index order, with
  f32 arithmetic. There are no atomics, no threads, no hash-map iteration and no random
  state, so two runs of the same graph give **bit-identical** gradients
  (`backward_is_deterministic`).
* Reductions are summed in index order; a different summation order (e.g. a future
  device kernel) may differ in the last ulp — see §7.

## 6. Edge cases (each one tested)

| case | behaviour |
| --- | --- |
| zero-element tensor, `sum` | forward `0.0`; gradient is an empty tensor of the input shape |
| zero-element tensor, `mean` | `Error::Shape` at record time ("the mean of a zero-element tensor is undefined") |
| zero-element tensor, `add`/`mul`/`relu`/`silu`/`reshape` | allowed, output stays empty |
| `matmul` with `k = 0` | the zero matrix `[m, n]`, gradients empty |
| `matmul` with `m = 0` or `n = 0` | empty output, gradients empty |
| `add`/`mul` shape mismatch | `Error::Shape`, message says broadcasting is not supported |
| `matmul` operand rank ≠ 2 | `Error::Shape` |
| `matmul` inner dimensions differ | `Error::Shape` |
| `reshape` element count changed | `Error::Shape`; an overflowing shape is `Error::Shape`, never a wrap |
| non-scalar root to `backward` | `Error::Autograd`, message points at `sum`/`mean`/`backward_with_grad` |
| seed shape ≠ root shape | `Error::Shape`; the failed call does **not** consume the graph |
| root `requires_grad == false` | `Error::Autograd` |
| `Var` from another graph | `Error::Autograd` (in an op, in `grad()` and in `backward`) |
| second `backward` on one graph | `Error::Autograd` (no `retain_graph`) |
| recording into a spent graph | `Error::Autograd` |
| value used by several ops (shared subgraph, `y = x*x`, diamond) | contributions are summed |
| value not reachable from the root | `Graph::grad` → `None` |
| `requires_grad == false` parent | `Graph::grad` → `None`, no buffer allocated |
| non-leaf gradient after backward | `None` (released) |
| `detach` | a new leaf with `requires_grad == false`; the path through it is cut |
| a device (CUDA) tensor as a graph value | type-checks since G1 (a `Var` holds a `Tensor<'static>` and a device tensor is now `Tensor<'static>`), but the tape's ops read their inputs through `host_data()`, so any op on a device value is `Error::Device` — there is no device path in the tape yet |

## 7. Limitations of F03 (deliberate, not defects)

* **Host only.** A `Var` holds a `Tensor<'static>`, which in F02 can only be a host
  tensor; device tensors borrow their `Device` (`DeviceBuf<'d>`) and cannot be held by a
  `Var`. There is no device implementation of any differentiable op in F03, so **CPU vs
  CUDA parity cannot be measured yet** — it becomes meaningful with the device ops of F05
  and the backend split of F11. The test
  `cuda_parity_of_autograd_ops` prints a `SKIP` line on both paths (no driver / no device
  op) rather than claiming a pass.
* **No broadcasting.** `add`/`mul` require identical shapes. Adding a bias row to a
  `[rows, d]` matrix is done by folding it into the matmul (an extra column of ones), as
  the JEPA parity test does.
* **Full reductions only.** `sum` and `mean` reduce every element to a rank-0 scalar; no
  `dim`/`keepdim`.
* **Rank-2 matmul only.** No batched matmul, no transpose/permute, no convolution.
* **No higher-order gradients, no sparse gradients, no custom autograd functions, no
  in-place operations.** `Graph::backward` never builds a graph itself.
* **No model migration.** `unet`, `llm`, `llm_model`, `jepa` and `k2` keep their
  hand-written backward paths. The JEPA predictor is used *only* as a numerical
  reference in `tests/autograd.rs`; `src/jepa/**` is unchanged.
* **No optimizer.** Gradient accumulation across *separate* graphs (micro-batches) is an
  F07/F09 concern; inside one graph accumulation is complete and tested.

## 8. Evidence map

| requirement (F03) | where |
| --- | --- |
| explicit graph nodes / tape / operation context / parent edges | `graph.rs` (`Node`, `Op`, `Saved`, `Graph::record`), `the_tape_is_explicit_and_records_operations_and_edges` |
| gradient accumulation | `engine.rs::accumulate`, `gradient_accumulation_over_three_consumers`, `shared_subgraph_accumulates_both_contributions`, `diamond_graph_accumulates_through_two_paths` |
| scalar and non-scalar outputs with explicit reduction semantics | `Graph::backward` / `Graph::backward_with_grad`, `non_scalar_root_requires_an_explicit_reduction`, `scalar_and_batched_shapes` |
| backward validates gradient shape and rejects invalid graph/device combinations | `backward_validates_the_seed_shape`, `accumulate`'s shape check, `a_var_from_another_graph_is_rejected` |
| graph lifetime, retain_graph behaviour, memory release | §2 above, `a_graph_is_backwarded_once_and_then_spent`, `backward_releases_saved_context_and_intermediate_gradients` |
| shared subgraphs and multiple downstream contributions | `shared_subgraph_accumulates_both_contributions`, `diamond_graph_accumulates_through_two_paths` |
| no hidden global tape | §1 above, `autograd_layer_source_rules` (no `thread_local`, no `static mut`) |
| differentiable ops separated from backend kernel launchers | `ops.rs` is pure host maths; no driver call anywhere in `src/autograd/` |
| small op set (add, mul, matmul, sum/mean, reshape, relu, silu) | §4 above; no normalisation op was added (see below) |
| gradient formulas and edge cases documented | §4, §5, §6 |
| numerical stability and determinism | §5, `finite_difference_silu` (extreme inputs), `backward_is_deterministic` |
| finite differences for every op | `finite_difference_{add,mul,matmul,sum_and_mean,reshape,relu,silu}` |
| CPU reference vs CUDA parity when available | `cuda_parity_of_autograd_ops` — SKIPPED (host-only ops; no GPU in the scheduled environment) |
| proof on a real model | `jepa_predictor_gradient_parity_with_handwritten_backward` |

**Normalisation op.** The task allows "a basic normalization only after derivation". F03
does not add one: a normalisation whose VJP would need a broadcasting rule for the
per-channel scale would contradict the "no broadcasting until explicitly designed"
constraint, and `mean` already covers the scalar-reduction case. Normalisation layers are
F05/F06 work, after the broadcasting rule is designed.

## 9. Finite-difference tolerances

Every op is checked against a central difference of the same scalar objective computed in
f64 at the f32 point, with step `1e-4`:

| op | max abs difference (this implementation, debug build) | tolerance |
| --- | --- | --- |
| add | 2.3e-12 | 1e-4 |
| mul | 1.8e-12 | 1e-4 |
| matmul | 8.9e-8 | 1e-3 |
| sum / mean | 5.0e-9 | 1e-4 |
| reshape | 1.2e-11 | 1e-4 |
| relu | 2.3e-12 | 1e-4 |
| silu | 6.3e-8 | 1e-4 |

The remaining error is the f32 rounding of the analytic gradient; the finite difference
itself is computed in f64, so it contributes only `O(eps²) ≈ 1e-8` truncation and
`O(1e-16/eps)` round-off.

The JEPA predictor parity check (the same forward and backward computed twice — once by
the hand-written `jepa::predictor` code, once by the autograd graph) agrees to
`1.2e-10` on the forward value, `1.2e-10` on `dx` and `5.6e-9` on the parameter
gradients; the difference is summation order in f32, not a formula difference.

---

## 10. F06 extension — the ten ops the layer set needed

F06 (`docs/LAYERS_CONTRACT.md`) builds `Linear`, `Embedding`, `RmsNorm`, `LayerNorm`,
`Silu`, `SwiGlu`, a residual block, causal multi-head self-attention, `RoPE` and a
sequential container on this tape. F03's eight ops cannot express a softmax, a
normalisation, a gather or a permutation, so F06 adds ten more, under exactly the same
rules (pure host forward and VJP in `ops.rs`; no driver call; no global state; the
`autograd_layer_source_rules` check still passes).

| op | graph method | parents | saved | forward | VJP |
| --- | --- | --- | --- | --- | --- |
| `MulScalar` | `mul_scalar(a, s)` | 1 | `Scalar(s)` | `s·x` | `s·g` |
| `Permute` | `permute(a, dims)` | 1 | `Meta(in_shape, dims)` | `dims[k]` = the input axis that becomes output axis `k` | the inverse permutation of `g` |
| `Bmm` | `bmm(a, b)` | 2 | `Two(a, b)` | `[batch, m, k] @ [batch, k, n]` | per-batch `g bᵀ`, `aᵀ g` |
| `Softmax` | `softmax(a)` | 1 | `One(y)` | softmax over the last axis | `y·(g − Σ g·y)` |
| `Mask` | `mask(a, &mask)` | 1 | `One(mask)` | `x + mask` (`0` / `-inf`) | `g` where the mask is finite, else `0` |
| `AddBias` | `add_bias(a, b)` | 2 | `Shape(x)` | `y[i,j] = x[i,j] + b[j]` | `dx = g`, `db[j] = Σ_i g[i,j]` |
| `Gather` | `gather(w, idx)` | 1 | `Meta(w_shape, idx)` | `y[i,:] = w[idx[i],:]` | scatter-add the rows of `g` |
| `RmsNorm` | `rms_norm(x, w, eps)` | 2 | `Norm { x, w, b: None, eps }` | `x·rsqrt(mean(x²)+eps)·w` | see below |
| `LayerNorm` | `layer_norm(x, w, b, eps)` | 3 | `Norm { x, w, b: Some(b), eps }` | `(x−μ)·rsqrt(σ²+eps)·w + b` | see below |
| `Rope` | `rope(x, cos, sin)` | 1 | `Two(cos, sin)` | split-half rotation | the transpose of the rotation |

`Saved` gained three variants: `Norm { x, w, b, eps }`, `Meta(Shape, Vec<usize>)` and
`Scalar(f32)`. The `eps` is saved on the node, so the backward pass uses the forward
pass's value.

### Normalisation VJPs

RMSNorm, with `r = rsqrt(mean(x²) + eps)`:

```
dx[k] = g[k]·w[k]·r − (r³/d)·x[k]·Σ_i g[i]·w[i]·x[i]
dw[j] = Σ_rows g[r,j]·x[r,j]·r_r
```

LayerNorm, with `r = rsqrt(σ² + eps)`, `x̂ = (x − μ)·r`, `g' = g·w`:

```
dx[k] = (r/d)·( d·g'[k] − Σ_i g'[i] − x̂[k]·Σ_i g'[i]·x̂[i] )
dw[j] = Σ_rows g[r,j]·x̂[r,j]
db[j] = Σ_rows g[r,j]
```

### Mask broadcasting

`Graph::mask` accepts a mask whose shape is the input's shape or its trailing axes; a
`[T, T]` causal mask therefore applies to a `[H, T, T]` score block, broadcast over the
leading axes (`mask[i % mask.len()]`). Anything else is `Error::Shape`.

### Parity with F05

`tests/layers.rs::parity_new_autograd_ops_match_the_functional_layer` pins the overlap
with the F05 functional layer: `softmax` (1e-7), `permute`, `add_bias` and `bmm`
(bit-identical), and the broadcast `mask` against `functional::apply_mask` on each head
block (bit-identical). Every new op's VJP is checked against a central finite difference
in `grad_new_autograd_ops_match_finite_differences` (tolerance 2e-3, step 1e-3).

The limitation list in §7 is unchanged by F06: still host only, still no device
implementation, still no higher-order gradients, still no model migration.

## 11. Leaf tags (F07)

F07 needed a way to find, after a backward pass, the gradient belonging to a particular
`Parameter`, without changing any layer. F03's leaves are owned by the graph and a layer
creates its leaf internally, so the leaf now carries an **opaque caller tag**:

* `Graph::leaf_tagged(tensor, requires_grad, tag)` — same as `Graph::leaf` plus a
  `usize` stored on the node;
* `Node::tag() -> Option<usize>` — the tag (`None` for every non-leaf and for a leaf made
  with `Graph::leaf`, which is unchanged);
* `Graph::grad_at(node_id) -> Option<&Tensor<'static>>` — the id-indexed form of
  `Graph::grad`.

`Parameter::as_graph_leaf` tags its leaf with `Parameter::id()`, and
`optim::Gradients::from_graph` sums the gradients of every leaf carrying a parameter's id.
The tag is metadata only: it enters no value, no shape, no gradient and no backward rule,
it adds no field to `Var`, and every F03/F05/F06 test passes unchanged. `Node::tag` is
the only addition to the `Node` API and `Graph::leaf` still produces untagged leaves.
