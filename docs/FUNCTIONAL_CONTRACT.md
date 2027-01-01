# Functional operation contract (F05)

Status: implemented in `src/functional/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
functional layer introduced by F05: the operation set, the shape contracts, dtype/device/
layout behaviour, numerical rules, gradient statements and the limits of what F05 does.
Design background: `FRAMEWORK_ARCHITECTURE.md` §4.4 (layer L4), §10.2, and
`research/framework/tasks/F05_FUNCTIONAL_OPS.md`.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/functional/mod.rs` | L4 | re-exports, the host/device dispatch point, shared helpers |
| `src/functional/elementwise.rs` | L4 | `add`, `sub`, `mul`, `div`, `maximum`, `minimum`, `neg`, `exp`, `ln`, `sqrt`, `abs`, `relu`, `sigmoid`, `tanh`, `silu`, `add_scalar`, `mul_scalar` |
| `src/functional/reduce.rs` | L4 | `sum`, `mean`, `max`, `min` (explicit `axes` + `keepdim`), `sum_all`, `mean_all` |
| `src/functional/matmul.rs` | L4 | `matmul` (rank 2), `bmm` (rank 3) |
| `src/functional/shape.rs` | L4 | `reshape`, `transpose`, `permute`, `contiguous`, `broadcast_to`, `squeeze`, `unsqueeze`, `cat`, `narrow` — and the shape-contract table |
| `src/functional/softmax.rs` | L4 | `softmax`, `log_softmax`, `logsumexp`, `softmax_backward` |
| `src/functional/loss.rs` | L4 | `cross_entropy`, `cross_entropy_grad`, `mse_loss`, `mse_loss_grad`, `cosine_loss`, `cosine_loss_grad` (F12 family 3), `bce_with_logits`, `bce_with_logits_grad` (F12 family 5) |
| `src/functional/norm.rs` | L4 | `rms_norm`, `layer_norm`, `group_norm` |
| `src/functional/embed.rs` | L4 | `embedding`, `embedding_grad`, `one_hot` |
| `src/functional/attn.rs` | L4 | `attention_scores`, `causal_mask`, `apply_mask`, `scaled_dot_product_attention` |
| `src/functional/conv.rs` | L4 | `conv2d`, `upsample_nearest2x`, `nchw_to_nhwc`, `nhwc_to_nchw` |

`functional` imports `crate::core`, `crate::tensor` and itself only — enforced by
`tests/functional.rs::functional_layer_source_rules`, a source-text check on the
comment-stripped code. It contains no `unsafe`, no `thread_local!`, no `static mut`, no
`std::env`, no `unwrap`/`expect`/`panic!` and no CUDA symbol or `crate::gpu` reference.

## 1. Signature and validation order

Every operation has the same shape:

```rust
pub fn op(x: &Tensor<'_>, ...) -> Result<Tensor<'static>>
```

and validates, in this order, **before any arithmetic**:

1. the rank of each operand;
2. the dim bounds (`axis`, `dim`, `dims` of `permute`);
3. shape compatibility (exact equality, or the documented reduction/broadcast rule);
4. index ranges (`targets`, embedding indices, `narrow` bounds);
5. the device of each operand (see §3).

A failure is `Error::Shape` (rank/shape/index) or `Error::Unsupported` (device), with a
message that names the op and the offending shapes. Nothing is truncated, resized or
broadcast implicitly. Element-count overflow is caught by `Shape::numel`, which the
`Tensor` constructors already call.

## 2. Dtype and layout

* `dtype` is `f32` for every input and output — the only `DType` variant in this build
  (F02). No op accepts or produces another dtype.
* `layout` is contiguous row-major in and out. `Tensor` has no non-contiguous view type
  in F05, so `reshape`, `transpose`, `permute`, `narrow`, `cat` and `broadcast_to`
  produce a fresh contiguous copy with the requested shape; `contiguous(x)` is the
  explicit copy a view would need.
* Every output is a new host `Tensor<'static>`; inputs are never mutated (there is no
  in-place op in F05).

## 3. Device policy

There is **one** reference implementation per op, in this layer, on host tensors. The
layer dispatches on the storage of the inputs at one point (`functional::host_data` /
`functional::both_device`):

* a host tensor selects the CPU reference path and is computed directly;
* a device (CUDA) tensor selects the device path for the ops that have one
  (`device_ops`: `add`, `mul_scalar`, `silu`, `matmul` rank 2, `transpose` rank 2,
  `reshape`, `contiguous`), which launches the existing PTX kernel from `crate::kernels`
  on the operands' device buffers and returns a fresh device tensor — no host round trip;
* a device tensor handed to any other op is `Error::Unsupported` (*"the input is a device
  tensor and this op has no device kernel yet (no implicit download)"*);
* one operand on the host and one on the device is `Error::Device` (move both first).

The device implementations live in `src/device_ops.rs` (L4b), which may use `core`,
`tensor`, `gpu` and `kernels`; `functional` may call it and nothing else outside
`core`/`tensor`. `tests/device_ops.rs` checks both the parity against the host reference
and the source rules, and `tests/functional.rs::functional_layer_source_rules` allows the
`crate::device_ops` edge. The existing GPU wrappers `kernels::*` and `llm::*` are
**unchanged** and keep working exactly as before.

## 4. The operation set

The full shape-contract table (op, input ranks, broadcast rule, output shape) is in the
module documentation of `src/functional/shape.rs`. It is machine-checked:
`tests/functional.rs::shape_contract_table_covers_the_public_api` parses the table and
requires a `pub fn <name>` for every row, and requires at least 45 rows.

### 4.1 Elementwise

Binary ops (`add`, `sub`, `mul`, `div`, `maximum`, `minimum`) require
`a.shape() == b.shape()` **exactly**. There is no implicit broadcasting anywhere in F05:
`broadcast_to` is the only way to make shapes agree, and it is explicit.
`maximum`/`minimum` propagate `NaN`; ties keep the first operand.
`div` by zero is IEEE (`±inf`/`NaN`), never a trap. `sigmoid` and `silu` are evaluated in
the branch that cannot overflow (`sigmoid(±1e30)` is exactly `0`/`1`, `silu(±1e30)` is
finite).

### 4.2 Reductions

`sum`, `mean`, `max`, `min` take `axes: &[usize]` and `keepdim: bool`:

* an empty `axes` slice means **all axes**;
* an axis out of range, or listed twice, is `Error::Shape`;
* `keepdim = true` keeps each reduced dim as `1`, `false` drops it; reducing every dim
  with `keepdim = false` gives the rank-0 scalar shape `()`;
* `sum` of an empty reduction is `0.0`; `mean`/`max`/`min` of an empty reduction (a
  reduced dim of size 0) is `Error::Shape` — never a silent `0` or `±inf`;
* `max`/`min` propagate `NaN`;
* accumulation is one sequential f32 pass in index order; `mean` divides the f32 sum by
  the element count.

`sum_all` / `mean_all` are the full reductions to a rank-0 tensor.

### 4.3 Matmul

`matmul(a, b)`: `[m, k] @ [k, n] -> [m, n]`, rank 2 only; `bmm`: `[b, m, k] @ [b, k, n]
-> [b, m, n]`, rank 3 only. The accumulation order is the loop order of
`autograd::ops::matmul` (increasing `k`, `j` innermost), so the two are bit-identical.
`k == 0` is the zero matrix; `m == 0` or `n == 0` is an empty output.

### 4.4 Shape and layout

`reshape` (element count must match), `transpose(d0, d1)` (distinct dims), `permute`
(a permutation of `0..rank`, checked), `contiguous`, `broadcast_to` (right-aligned,
size-1 source dims only, target rank ≥ source rank), `squeeze` (a size-1 dim only),
`unsqueeze` (`dim <= rank`), `cat` (non-empty list, equal ranks, equal shapes except
`dim`), `narrow(dim, start, len)` (range checked, `start + len` checked for overflow).

### 4.5 Softmax and losses

`softmax`, `log_softmax` and `logsumexp` run over one explicit `axis` (rank ≥ 1,
`axis < rank`, axis length ≥ 1). They subtract the maximum before `exp`, so
`softmax(1000, 1000) = 0.5, 0.5` and `logsumexp(1e30, 1e30)` stays finite;
`log_softmax = x − max − ln Σ exp(x − max)`.

`cross_entropy(logits [N, C], targets)` returns the **mean** negative log-likelihood as a
rank-0 tensor, computed from the stable log-sum-exp; `cross_entropy_grad` returns
`(softmax − onehot)/N`. `mse_loss` returns the mean `(a − b)²` over all elements and
`mse_loss_grad` returns `2(a − b)/numel`. Wrong ranks, a target count that does not
match `N`, an out-of-range class index, an empty batch or an empty class axis are
`Error::Shape`.

`cosine_loss(pred [rows, d], target [rows, d])` (added by F12 family 3) returns the mean
cosine distance `1 − cos(pred, target)` over the rows as a rank-0 tensor, and
`cosine_loss_grad` returns its gradient with respect to `pred` (`[rows, d]`); the target
is a constant (stop-gradient). Both accumulate in `f64` and clamp the denominator at
`1e-12`, so they reproduce the legacy `crate::jepa::loss::cosine_loss` /
`cosine_loss_grad` bit for bit. A wrong rank, a shape mismatch or an empty tensor is
`Error::Shape`.

`bce_with_logits(logits, targets)` (added by F12 family 5) returns the mean binary
cross-entropy with logits over all elements as a rank-0 tensor, using the numerically
stable per-element form `m − x·t + ln(1 + exp(−|x|))` with `m = max(x, 0)`;
`bce_with_logits_grad` returns `(sigmoid(x) − t)/numel`, the shape of `logits`; the target
is a constant (stop-gradient). Both reproduce the legacy
`crate::k2::model::bce_with_logits` / `bce_grad` bit for bit (for a one-element tensor the
mean is the scalar itself). A shape mismatch or an empty tensor is `Error::Shape`.

### 4.6 Normalisation

* `rms_norm(x, weight, eps)`: over the last dim `D`, `x · rsqrt(mean(x²) + eps)`, then
  `· weight` when given (`weight: [D]`).
* `layer_norm(x, weight, bias, eps)`: over the last dim, the mean and the **biased**
  variance, `(x − μ) · rsqrt(σ² + eps)`, then `· weight + bias` (`[D]` each).
* `group_norm(x [N, C, H, W], groups, weight, bias, eps)`: `C % groups == 0`, each
  `(n, group)` normalises its `(C/groups)·H·W` elements with the biased variance, then a
  per-channel `[C]` affine.

The mean and the variance are accumulated in two passes (no `E[x²] − E[x]²`
cancellation), in f32, in index order. `eps` is added before the square root, matching
`llm::rmsnorm_fwd`.

### 4.7 Embedding

`embedding(weight [V, D], indices)` gathers rows into `[N, D]`; `embedding_grad(weight,
indices, grad_out)` scatter-**adds** into a zero `[V, D]` tensor in index order (repeated
indices accumulate deterministically, no atomics); `one_hot(indices, depth)` builds
`[N, depth]` f32. An index `>= V` (or `>= depth`) is `Error::Shape`.

### 4.8 Attention

`attention_scores(q [Tq, D], k [Tk, D], scale)` → `[Tq, Tk]` with the dot accumulated in
f32 in increasing `d` and scaled once; `causal_mask(tq, tk)` → the additive `[tq, tk]`
mask (`0.0` allowed, `-inf` masked, `j <= i + (tk − tq)`, `tq > tk` is an error);
`apply_mask(scores, mask)` → `scores + mask` (equal shapes); and
`scaled_dot_product_attention(q, k, v, mask, scale)` → `[Tq, D]`, scale defaulting to
`1/√D`, `Tk == 0` or `D == 0` an error. An all-masked row gives `0/0 = NaN`: the mask is
the caller's contract and is not silently repaired. There is no dropout and no hidden
causal flag.

### 4.9 Convolution and image layout

`conv2d(x [N, Cin, H, W], weight [Cout, Cin, KH, KW], bias, stride, padding)` →
`[N, Cout, Hout, Wout]` with `Hout = (H + 2·ph − KH)/sh + 1`, zero padding, dilation 1,
stride ≥ 1, a kernel no larger than the padded input, and an optional `[Cout]` bias. The
sum runs `cin`, then `kh`, then `kw`, and the bias is added once after the sum.
`upsample_nearest2x` doubles `H` and `W` by pixel repetition; `nchw_to_nhwc` /
`nhwc_to_nchw` are the two layout transposes (round trip = identity).

`conv2d` is a **reference** implementation. It matches the mathematics of the existing PTX
kernels, not their bit pattern (the kernels use a tiled gemm and, in some plans, a
Winograd or f16 variant). No bit-parity with `kernels::conv2d_fwd` is claimed.

## 5. Gradients

F05 adds no autograd recording. What is documented (and, where a helper exists, tested)
is the derivative of each op:

| op | gradient |
| --- | --- |
| `add`/`sub` | `1` / `±1` |
| `mul` | `other` |
| `div` | `1/b`, `−a/b²` |
| `maximum`/`minimum` | routed to the winner, ties to the first operand |
| `neg` | `−1` |
| `exp` | `exp(x)` |
| `ln` | `1/x` |
| `sqrt` | `1/(2√x)` |
| `abs` | `sign(x)`, `0` at `0` |
| `relu` | `1[x > 0]`, `0` at the kink |
| `sigmoid` | `σ(1 − σ)` |
| `tanh` | `1 − tanh²` |
| `silu` | `σ(1 + x(1 − σ))` |
| `sum` / `mean` | broadcast `1` / `1/count` |
| `max` / `min` | `1` at the winning position of each reduction (first on a tie) |
| `matmul` | `dA = dC·Bᵀ`, `dB = Aᵀ·dC` |
| `reshape`/`transpose`/`permute`/`squeeze`/`unsqueeze`/`narrow`/`cat`/`broadcast_to` | the inverse index map (`broadcast_to`: sum over the broadcast dims) |
| `softmax` | `softmax_backward(g, y, axis)`: `y·(g − Σ g·y)` |
| `log_softmax` | `g_i − p_i·Σ_j g_j` with `p = exp(y)` |
| `logsumexp` | softmax of the axis |
| `cross_entropy` | `cross_entropy_grad`: `(softmax − onehot)/N` |
| `mse_loss` | `mse_loss_grad`: `2(a − b)/numel` |
| `cosine_loss` | `cosine_loss_grad`: `c·p/|p|² − t/(|p||t|)` per row, `÷ rows` (`c = cos(p, t)`) |
| `bce_with_logits` | `bce_with_logits_grad`: `(sigmoid(x) − t)/numel` |
| `rms_norm` | `dx = (w·g − x·mean(w·g·x)/D)·rsqrt(mean(x²)+eps)`, `dw = Σ g·x·rsqrt(...)` |
| `layer_norm` | `dx = rsqrt(σ²+eps)(ĝ − mean(ĝ) − x̂·mean(ĝ·x̂))`, `dw = Σ g·x̂`, `db = Σ g` |
| `group_norm` | layer norm per group with the per-channel affine |
| `embedding` | `embedding_grad`: scatter-add of the output gradient rows |
| `conv2d` | `dX = conv_transpose(dY, W)`, `dW = Σ dY·X`, `dB = Σ dY` |
| `attention` | `dQ = s·(dS·K)`, `dK = s·(dSᵀ·Q)`, `dV = Pᵀ·dO`, `dS = softmax_backward(dP, P)` |

Four of those have a public VJP helper in this layer (`softmax_backward`,
`cross_entropy_grad`, `mse_loss_grad`, and the log-softmax formula expressed through
`exp`), and each is checked against central finite differences in `tests/functional.rs`.
The remaining formulas are stated here and in the module docs; the differentiable
subset that F03's tape supports (`add`, `mul`, `relu`, `silu`, `matmul`, `sum`, `mean`,
`reshape`) is unchanged and still tested by `tests/autograd.rs`.

**F03 relation.** `autograd::ops` keeps its own pure host forward math: the F03 source
rule (`tests/autograd.rs::autograd_layer_source_rules`) allows `core`, `tensor` and
`autograd` only, so F03's forward half was **not** moved into this layer. Instead,
`tests/functional.rs::functional_matches_the_f03_autograd_kernels_bit_for_bit` asserts
bit-identical results for the seven shared ops.

## 6. Determinism

Every loop is sequential, row-major, over the contiguous buffer in index order, in f32.
There is no thread, no `HashMap` iteration, no random state, no time-based seed. Two runs
on the same input produce bit-identical output. The test RNG is a fixed-seed LCG.

## 7. Limits (what F05 does not do)

* no CUDA dispatch (see §3) and no PTX name in this layer;
* no implicit broadcasting and no in-place operation;
* no non-contiguous view type (every shape op copies);
* no dilation, no groups, no transposed convolution in `conv2d`; no pooling; no im2col;
* no dropout, no sparse gradients, no higher-order derivatives;
* no benchmarking claim: F05 adds no benchmark and makes no performance claim. The CPU
  reference path is a correctness oracle for small shapes, not a performance path;
* no model is migrated — `unet`, `llm`, `llm_model`, `jepa`, `k2` and the binaries keep
  their existing code paths (F12).

## 8. Test coverage

`tests/functional.rs` (41 tests):

| area | tests |
| --- | --- |
| source rules of the layer | `functional_layer_source_rules` |
| shape-contract table completeness | `shape_contract_table_covers_the_public_api` |
| elementwise | `elementwise_binary_ops_match_hand_values`, `elementwise_shape_mismatch_is_an_error`, `unary_ops_match_hand_values`, `zero_size_tensors_flow_through` |
| reductions | `reductions_over_axes_and_keepdim`, `full_reductions_are_rank_zero`, `reduce_axis_errors`, `reduce_empty_semantics`, `max_min_propagate_nan` |
| matmul | `matmul_matches_hand_values`, `matmul_shape_errors`, `matmul_empty_dims`, `bmm_batches_and_errors` |
| shape ops | `reshape_transpose_permute_values`, `broadcast_to_values_and_errors`, `squeeze_unsqueeze_cat_narrow` |
| softmax | `softmax_and_log_softmax_values`, `softmax_is_stable_for_large_logits`, `softmax_axis_errors`, `softmax_backward_matches_finite_differences`, `log_softmax_vjp_matches_finite_differences` |
| losses | `cross_entropy_matches_reference_and_its_gradient`, `mse_loss_and_its_gradient`, `loss_errors` |
| norms | `rms_norm_matches_reference`, `layer_norm_matches_reference`, `group_norm_matches_reference`, `norm_errors` |
| embedding | `embedding_gather_and_scatter`, `embedding_errors` |
| attention | `causal_mask_shape_and_values`, `attention_scores_and_sdpa_match_reference`, `attention_errors` |
| convolution / layout | `conv2d_matches_reference`, `conv2d_errors`, `upsample_and_layout_roundtrip` |
| F03 parity | `functional_matches_the_f03_autograd_kernels_bit_for_bit` |
| randomized small shapes | `randomized_small_shapes_preserve_contracts` |
| device policy | `device_ops_run_on_device_and_host_only_ops_are_refused` (self-skips without a CUDA driver) |

Not covered on the scheduled (CPU-only) machine: CUDA parity. The device ops are
checked by `tests/device_ops.rs` (parity against the host reference, per op) and by the
device-policy test above, both of which print
`SKIP ...: no CUDA driver here (...)` when there is no driver.
