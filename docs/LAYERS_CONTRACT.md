# Layers and model composition contract (F06)

This document is the contract for `src/nn/layers/`. It records the layer set, the shape
and error contract of each layer, the parameter naming and tying rules, the cache
ownership rules, the autograd extension F06 needed, and the parity evidence.

Status of every claim below: **implementation-tested** unless it says otherwise. No claim
here is "proved" in the mathematical sense, and no GPU claim is made — F06 adds no device
code at all (see §8).

---

## 1. The layer set

| module | type | parameters | buffers |
| --- | --- | --- | --- |
| `linear.rs` | `Linear` | `weight [in, out]`, optional `bias [out]` | — |
| `embedding.rs` | `Embedding` | `weight [vocab, dim]` | — |
| `norm.rs` | `RmsNorm` | `weight [dim]` | — |
| `norm.rs` | `LayerNorm` | `weight [dim]`, `bias [dim]` | — |
| `activation.rs` | `Silu` | — | — |
| `activation.rs` | `SwiGlu` | `gate.weight`, `up.weight` | — |
| `rope.rs` | `Rope` | — | `cos`, `sin` (`[max_seq, head_dim/2]`) |
| `attention.rs` | `MultiHeadAttention` | `wq`, `wk`, `wv`, `wo` (each `[d, d]`) | `causal_mask` (`[max_seq, max_seq]`) + `rope.cos`, `rope.sin` |
| `residual.rs` | `Residual<M>` | whatever `M` has, under `inner.*` | whatever `M` has |
| `container.rs` | `Sequential` | children `0`, `1`, … | — |

`GroupNorm` and convolution are **not** in this set: F06's layer list is the one above,
and a layer nothing uses would be an untested claim. They stay in the F05 functional layer
(`functional::group_norm`, `functional::conv2d`), which is where the diffusion path reads
them.

## 2. The `Layer` trait and why it exists

```rust
pub trait Layer: Module {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var>;
    fn as_module(&self) -> &dyn Module;
}
```

* `crate::nn::Forward` (F04) carries associated types, so it is not object safe and
  cannot be stored in a `Vec`. `Layer` fixes the signature every layer in this set has
  (`&Var` → `Var`), which makes `dyn Layer` possible and lets `Sequential` hold a
  heterogeneous list.
* The input is `&Var` and not `Var` because a residual connection needs the input again
  after the sub-layer has run, and a `Var` is deliberately not `Clone` (F03).
* `as_module` exists because trait upcasting (`&dyn Layer` → `&dyn Module`) is not stable
  on this toolchain (Rust 1.76). Every implementation returns `self`.
* A blanket impl gives every `Layer` the F04 `Forward` impl with `Input = Var`,
  `Output = Var`, so `Forward::forward(&layer, ctx, x)` works too.

`Embedding` and `Rope` are `Module`s but **not** `Layer`s: their input is a token list
(`Embedding`) or needs an extra `n_heads` argument (`Rope`), so the `&Var` → `Var`
signature does not fit. They are composed by the layers that use them.

## 3. Shape and error contract

Every fallible entry point returns `Result`; a bad shape, rank or configuration is
`Error::Shape` with a message naming the layer. **No layer panics on user input.** The
`tests/nn_module.rs::nn_layer_source_rules` check (which walks `src/nn` recursively, so it
covers `src/nn/layers`) forbids `panic!`, `.unwrap(`, `.expect(`, `unsafe`, `static mut`,
`thread_local`, `std::env` and every CUDA symbol anywhere under `src/nn`.

| layer | input | output | error cases |
| --- | --- | --- | --- |
| `Linear` | `[rows, in_features]` | `[rows, out_features]` | rank ≠ 2, wrong column count |
| `Embedding` | token list, each `< vocab` | `[tokens.len(), dim]` | empty list, index ≥ vocab |
| `RmsNorm` | `[..., dim]` | same shape | rank 0, last axis ≠ dim |
| `LayerNorm` | `[..., dim]` | same shape | rank 0, last axis ≠ dim |
| `Silu` | any shape | same shape | — |
| `SwiGlu` | `[rows, in]` | `[rows, hidden]` | rank ≠ 2, wrong width (from `Linear`) |
| `Rope::apply` | `[positions·heads, head_dim]` | same shape | rank ≠ 2, width ≠ head_dim, rows not a multiple of `n_heads`, positions > `max_seq`, `n_heads == 0` |
| `MultiHeadAttention` | `[T, d_model]` | `[T, d_model]` | rank ≠ 2, width ≠ d_model, `T == 0`, `T > max_seq` |
| `Residual<M>` | whatever `M` takes | same shape as input | from `M` |
| `Sequential` | whatever the first layer takes | whatever the last layer gives | from the layers |

### Configuration validation at construction

`LinearConfig`, `EmbeddingConfig`, `RmsNormConfig`, `LayerNormConfig`, `RopeConfig` and
`AttentionConfig` all have `validate()`, called by every `new`:

* zero `in_features` / `out_features` / `vocab` / `dim` / `d_model` / `n_heads` /
  `max_seq` → `Error::Shape`;
* `d_model % n_heads != 0` → `Error::Shape` (the divisibility check the task asks for);
* an **odd** head width → `Error::Shape`, because RoPE rotates pairs of channels;
* a negative or non-finite `eps`, or a `base <= 1`, → `Error::Shape`.

## 4. Parameter naming and registration

Each layer declares its state in one `Module::register`, with local names:

* `Linear`: `weight`, `bias` (the bias only when `LinearConfig::bias` is true);
* `Embedding`: `weight`;
* `RmsNorm`: `weight`; `LayerNorm`: `weight`, `bias`;
* `SwiGlu`: children `gate`, `up`;
* `MultiHeadAttention`: children `wq`, `wk`, `wv`, `wo`, `rope`, plus the buffer
  `causal_mask`;
* `Rope`: buffers `cos`, `sin`;
* `Residual<M>`: child `inner`;
* `Sequential`: children `"0"`, `"1"`, … in push order.

The framework prefixes the path, so a `TinyDecoderBlock` reports, in this exact depth-first
order:

```
attn_norm.weight
attn.wq.weight
attn.wk.weight
attn.wv.weight
attn.wo.weight
mlp_norm.weight
mlp.gate.weight
mlp.up.weight
down.weight
```

and the buffers `attn.rope.cos`, `attn.rope.sin`, `attn.causal_mask`. A name registered
twice in one module is `Error::State` (F04's `Registrar::reject_duplicate`), never a silent
overwrite — `a_parameter_is_registered_once_and_only_once` asserts it for the decoder
block and for a deliberately broken module.

## 5. Weight tying

`Parameter` is a handle (F04): cloning it shares the storage. Two ways to tie:

* `Linear::tied(embedding.weight().clone())` — a bias-free `Linear` that shares an
  `Embedding`'s `[vocab, dim]` table (the usual input-embedding / output-projection tie);
* or register the same `Parameter` handle under two names directly.

With a tie, `named_parameters` reports the parameter **once** (under the first name it is
reached by) and `tied_parameters` reports the group `(first name, other names)`. An
optimizer built from `named_parameters` therefore updates the shared table once.
`state_names_are_stable_and_a_tied_weight_is_reported_once` asserts the deduplication, the
grouping, and that the tied head's forward runs.

## 6. Cache and intermediate ownership

* **No hidden cache.** A layer owns no activation cache of its own. Everything the
  backward pass needs is a `Saved` value on the graph node the forward recorded, and
  `Graph::backward` releases every `Saved` value when it finishes (F03 §2). A layer
  therefore cannot leak an intermediate: dropping or spending the graph frees it.
* **Buffers are the only persistent non-trainable state.** `Rope`'s cos/sin tables and
  `MultiHeadAttention`'s causal mask are `Buffer`s: they travel with the module, are
  reported by `named_buffers`, and never appear in `named_parameters`.
* **Two bounded per-call materialisations**, both proportional to the activation and both
  documented in the source:
  * `Rope::apply` builds the `[rows, head_dim/2]` cos/sin rows actually used from the
    stored `[max_seq, head_dim/2]` table (rows of the same position are repeated once per
    head, exactly as the legacy `llm_model::forward` does);
  * `MultiHeadAttention::forward_var` takes the leading `[T, T]` block of the stored
    `[max_seq, max_seq]` mask.
  A `Tensor` cannot be sliced in place (F02 has no view/narrow at the tensor level), so
  these are copies. The F11 device path will index the stored table directly instead.
* **No allocation of host `Vec`s between layers.** Every layer reads its parameters
  through `Parameter::as_graph_leaf`, which is the F04 snapshot the graph needs; the
  arithmetic itself happens in `autograd::ops` on the graph's own buffers. Nothing is
  copied back and forth between layers beyond the `Var` the graph returns.

## 7. The autograd extension F06 needed

F03's tape had eight ops (`add`, `mul`, `matmul`, `sum`, `mean`, `reshape`, `relu`,
`silu`). Those cannot express a softmax, a normalisation or a gather, so F06 extends the
tape with ten more primitives — implemented under the same rule as the F03 set: pure
`&[f32] -> Vec<f32>` forward and VJP in `src/autograd/ops.rs`, no driver call, no global
state (`tests/autograd.rs::autograd_layer_source_rules` still passes: `src/autograd` may
only refer to `core`, `tensor` and `autograd`).

| op | graph method | parents | forward | VJP |
| --- | --- | --- | --- | --- |
| `MulScalar` | `mul_scalar(a, s)` | 1 | `s·x` | `s·g` |
| `Permute` | `permute(a, dims)` | 1 | `dims[k]` is the input axis that becomes output axis `k` | the inverse permutation of `g` |
| `Bmm` | `bmm(a, b)` | 2 | rank-3 batched matmul | per-batch `g bᵀ` / `aᵀ g` |
| `Softmax` | `softmax(a)` | 1 | softmax over the last axis | `y·(g − Σ g·y)` |
| `Mask` | `mask(a, &mask)` | 1 | `x + mask` (`0` / `-inf`) | `g` where the mask is finite, `0` where it is not |
| `AddBias` | `add_bias(a, b)` | 2 | `y[i,j] = a[i,j] + b[j]` | `dA = g`, `dB[j] = Σ_i g[i,j]` |
| `Gather` | `gather(w, indices)` | 1 | `y[i,:] = w[idx[i],:]` | scatter-add the rows of `g` |
| `RmsNorm` | `rms_norm(x, w, eps)` | 2 | `x·rsqrt(mean(x²)+eps)·w` | see below |
| `LayerNorm` | `layer_norm(x, w, b, eps)` | 3 | `(x−μ)·rsqrt(σ²+eps)·w + b` | see below |
| `Rope` | `rope(x, cos, sin)` | 1 | split-half rotation | the transpose of the rotation |

`Saved` gained three variants for them: `Norm { x, w, b, eps }`, `Meta(Shape, Vec<usize>)`
(the permutation of `permute`, the indices of `gather`) and `Scalar(f32)` (the factor of
`mul_scalar`). The `eps` is saved with the node, so the backward pass uses exactly the
forward pass's value.

### The normalisation VJPs

With `r = rsqrt(mean(x²) + eps)` for RMSNorm,

```
dx[k] = g[k]·w[k]·r − (r³/d)·x[k]·Σ_i g[i]·w[i]·x[i]
dw[j] = Σ_rows g[r,j]·x[r,j]·r_r
```

and with `r = rsqrt(σ² + eps)`, `x̂ = (x − μ)·r`, `g' = g·w` for LayerNorm,

```
dx[k] = (r/d)·( d·g'[k] − Σ_i g'[i] − x̂[k]·Σ_i g'[i]·x̂[i] )
dw[j] = Σ_rows g[r,j]·x̂[r,j]
db[j] = Σ_rows g[r,j]
```

Both are checked against central finite differences in
`tests/layers.rs::grad_norms_match_finite_differences`.

### Mask broadcasting

`Graph::mask` accepts a mask whose shape is the input's shape **or its trailing axes**: a
`[T, T]` causal mask applies to a `[H, T, T]` score block, broadcast over the leading
axes (`mask[i % mask.len()]`). A shape that is neither is `Error::Shape`.

## 8. What F06 does not do

* **No device path.** Every parameter is a host tensor (F04), and the L6 source rule
  forbids `nn` from referring to `crate::gpu` or to the functional layer, so no layer can
  dispatch to a device. Device-resident layers arrive with the backend split of F11 and
  the model migration of F12.
* **No CPU-vs-CUDA parity is measured**, and none is claimed: there is no device
  implementation of these layers to compare against. The GPU checks of this task are
  SKIPPED, not passed.
* **No production model is migrated.** `unet`, `llm`, `llm_model`, `jepa` and `k2` are
  untouched; their hand-written forward/backward paths stay exactly as they were. F12 is
  the migration task.
* **No optimizer, no training loop, no checkpoint format** — F07/F09/F10.
* **No dropout, no convolution, no group norm, no pooling** in the layer set.

## 9. Parity and gradient evidence

All of `tests/layers.rs` (22 tests, host-only).

| what is compared | reference | tolerance | result |
| --- | --- | --- | --- |
| `Linear` forward | `functional::matmul` + `functional::add` on the same weights | bit-identical | PASS (`parity_linear_matches_functional_matmul_and_bias`) |
| `RmsNorm` / `LayerNorm` forward | `functional::rms_norm` / `functional::layer_norm` | 1e-6 | PASS (`parity_rmsnorm_and_layernorm_match_the_functional_layer`) |
| `Embedding` forward | `functional::embedding` | bit-identical | PASS (`parity_embedding_matches_the_functional_gather`) |
| `Silu` / `SwiGlu` forward | `functional::silu`, `functional::mul` | bit-identical / 1e-6 | PASS (`parity_silu_and_swiglu_match_the_functional_layer`) |
| `Rope` tables and rotation | legacy `llm::rope_tables` + the legacy split-half rotation | 1e-7 / 1e-6 | PASS (`parity_rope_matches_the_legacy_tables_and_rotation`) |
| `MultiHeadAttention` forward | `functional::scaled_dot_product_attention` per head with `functional::causal_mask`, assembled and projected | 1e-5 | PASS (`parity_attention_matches_the_functional_scaled_dot_product_reference`) |
| tiny MLP (2 `Linear` + `Silu`) | legacy host `jepa::predictor::JepaPredictor::forward` on the same weights | 1e-5 | PASS (`parity_tiny_mlp_matches_the_legacy_jepa_predictor`) |
| the ten new autograd ops | `functional::{softmax, permute, add, apply_mask, bmm}` | 1e-7 / bit-identical | PASS (`parity_new_autograd_ops_match_the_functional_layer`) |
| `Linear` weight/bias gradient | central finite difference, step 1e-3 | 2e-3 | PASS (`grad_linear_and_norms_match_finite_differences`) |
| `RmsNorm` input/weight gradient | central finite difference, step 1e-3 | 2e-3 | PASS (`grad_norms_match_finite_differences`) |
| `LayerNorm` weight/bias gradient | central finite difference, step 1e-3 | 2e-3 | PASS (same test) |
| `Embedding` weight gradient (repeated rows accumulate) | central finite difference, step 1e-3 | 1e-4 | PASS (`grad_embedding_scatter_adds_repeated_rows`) |
| the ten new autograd ops' gradients | central finite difference, step 1e-3 | 2e-3 | PASS (`grad_new_autograd_ops_match_finite_differences`) |
| the whole tiny decoder block | central finite difference, step 1e-3, first 6 elements of each of its 9 parameters | 5e-3 | PASS (`tiny_decoder_block_has_finite_gradients_that_match_finite_differences`) |

The F05 functional ops are themselves validated against the CPU references in
`tests/llm.rs` and `tests/norm.rs` (F05 evidence), so a layer that matches the functional
layer matches those references too.

### The reference forward for the block gradient check

`Parameter::as_graph_leaf` (F04) hands the graph a *snapshot* of the parameter, so the
leaves a layer creates inside its own forward are not reachable from a test. The block
gradient test therefore assembles the same computation from the same graph ops with the
block's parameters as explicit leaves (`block_reference_forward`), **asserts that this
reference reproduces `TinyDecoderBlock::forward_var` bit-for-bit**, and reads the leaf
gradients from it. The bit-identical assertion is what makes those gradients the block's
gradients.

### Parameter count

`tiny_decoder_block_runs_and_has_a_stable_parameter_count` checks that the sum of
`numel()` over `named_parameters` equals `d + 4d² + d + 2·d·d_ff + d_ff·d` — the count
implied by the layer shapes — for `d = 8, heads = 2, d_ff = 12` (560 parameters).

## 10. Evidence map (task acceptance criteria)

| F06 criterion | where |
| --- | --- |
| layer set implemented (Linear, Embedding, RMSNorm, LayerNorm, SiLU, SwiGLU, residual, multi-head causal self-attention, RoPE, sequential container) | §1, `src/nn/layers/*.rs` |
| config structs validate divisibility and dimensions at construction | §3, `configs_validate_dimensions_at_construction` |
| parameters registered exactly once with stable names | §4, `state_names_are_stable_and_a_tied_weight_is_reported_once`, `tiny_decoder_block_runs_and_has_a_stable_parameter_count`, `a_parameter_is_registered_once_and_only_once` |
| forward APIs return structured errors, not panic on user shape errors | §3, `forward_shape_errors_are_structured_not_panics` |
| cache/intermediate retention is explicit and compatible with autograd | §6 |
| weight tying supported and tested | §5 |
| avoid allocating host Vecs between every layer; preserve device residency | §6 |
| no hard-coded LLM-only assumptions in general-purpose layers | the layer set takes its dimensions from configs; `MultiHeadAttention`'s only LLM-shaped assumption is the causal mask, which is an explicit `Buffer` the caller can inspect |
| a tiny decoder block and a tiny MLP built using only public framework APIs | `tests/layers.rs` §14, §9 |
| compare outputs to the existing legacy implementation within stated tolerance | §9 |
| finite gradients and parameter counts checked | §9 |
| old model APIs kept, adapter parity demonstrated | §8 — no production path is touched; the MLP parity test compares against the unchanged `jepa::predictor` |
| no unsupported feature claims | §8 |
