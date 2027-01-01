# Models Contract — `src/models/` (F12)

**Task:** `research/framework/tasks/F12_MIGRATE_EXISTING_MODELS.md`
**Layer:** L9 — migrated model families.
**Status:** families 1, 3 and 5 of 5 migrated (`models::mlp::TinyMlp`,
`models::jepa::JepaPredictor` + `functional::cosine_loss`,
`models::k2::{Cln0, Looped, Deep}` + `functional::bce_with_logits`); families 2 and 4 not
started (device-resident blocker, §7), legacy implementations untouched and still the
ones the binaries use.

---

## 1. What this layer is

F12 moves the existing model families onto the reusable framework APIs **one family at a
time**, each with parity evidence against the legacy implementation. The rule that decides
what lands here:

> a model is migrated only when the framework version reproduces the legacy one —
> forward outputs, losses, gradients, optimizer updates and checkpoint round-trip — on the
> same weights, and the legacy implementation stays in place as the reference.

So the layer starts almost empty and grows by one family per commit. Nothing is deleted:
`unet`, `llm`, `llm_model`, `jepa` and `k2` keep their own parameter plumbing and their
public APIs, and every binary keeps using them.

| family | legacy code (unchanged) | framework model | status |
| --- | --- | --- | --- |
| 1. Tiny MLP example | `jepa::predictor::JepaPredictor` — reference oracle only | `models::mlp::TinyMlp` | **migrated**, evidence `tests/models_mlp.rs` |
| 2. LLM decoder components and model | `src/llm.rs`, `src/llm_model.rs` | — | not started (blocker §7) |
| 3. JEPA predictor/loss | `src/jepa/*` | `models::jepa::JepaPredictor`, `functional::cosine_loss` | **migrated**, evidence `tests/models_jepa.rs` |
| 4. U-Net / diffusion | `src/unet.rs` | — | not started (blocker §7) |
| 5. K2 models (CLN-0, looped, deep) | `src/k2/model.rs` | `models::k2::{Cln0, Looped, Deep}`, `functional::bce_with_logits` | **migrated**, evidence `tests/models_k2.rs` |

## 2. Dependency rule

`models` (L9) imports `crate::{core, tensor, autograd, functional, nn}` and itself only —
never `optim`, `train`, `checkpoint`, `data`, `backend` or `gpu`, and never another model
(`models::llm` must not import `models::jepa`; that wiring belongs in `src/bin/*`, as it is
today in `src/bin/llmtrain.rs`).

Enforced by `tests/models_mlp.rs::models_layer_source_rules`, which also asserts that no
file under `src/models/` contains `unsafe`, `std::env`, `static mut`, `thread_local!`,
`unwrap`, `expect`, `panic!` or a CUDA symbol.

## 3. Family 1 — the tiny MLP example

`y = silu(x W1 + b1) W2 + b2`, built from F06 layers:

```rust
use ffhq_diffusion_rs::models::{MlpConfig, TinyMlp};
use ffhq_diffusion_rs::nn::named_parameters;

let cfg = MlpConfig::new(2, 8, 1, 7);      // in_dim, hidden_dim, out_dim, seed
let model = TinyMlp::new(cfg)?;            // -> models::mlp::TinyMlp (a Module + Layer)
let params = named_parameters(&model)?;    // net.0.weight, net.0.bias, net.2.weight, net.2.bias
```

The rest of the loop is the ordinary framework path (`examples/tiny_mlp.rs` is the complete,
runnable version):

```rust
let mut opt = AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(0.05) })?;
let mut g = Graph::new();
let x = g.leaf(Tensor::from_vec(Shape::new(vec![rows, 2]), xs.clone())?, false);
let out = model.forward_var(&mut ForwardCtx::new(&mut g), &x)?;   // models::mlp::TinyMlp
let loss = mse_loss(&mut g, &out, &ys, rows, 1)?;                 // graph ops: add/mul/mean
g.backward(&loss)?;
let grads = Gradients::from_graph(&g, &params)?;
opt.step(&params, &grads)?;
```

### 3.1 API

| item | meaning |
| --- | --- |
| `MlpConfig { in_dim, hidden_dim, out_dim, seed }` | plain config value; never in `named_state`. `validate()` rejects a zero width with `Error::Shape` |
| `TinyMlp::new(cfg) -> Result<TinyMlp>` | deterministic init: `Linear` weights uniform in `[-1/√fan_in, 1/√fan_in)`, biases zero; layer 1 from `seed`, layer 2 from `seed + 1` |
| `TinyMlp::forward_var(&mut ForwardCtx, &Var) -> Result<Var>` | also the `Layer` / `Forward` impl |
| `TinyMlp::parameters() -> Result<Vec<(String, Parameter)>>` | `nn::named_parameters` on itself |
| `TinyMlp::n_params()`, `flat_parameters()`, `set_flat_parameters(&[f32])` | parameter count and one-slice state, in traversal order; a wrong length is `Error::Shape` and writes nothing |
| `Module for TinyMlp` | `module_type() == "TinyMlp"`, one child `net` (`Sequential`), its own `ModeCell` |

### 3.2 State names and shapes

```text
net.0.weight  [in_dim, hidden_dim]
net.0.bias    [hidden_dim]
net.2.weight  [hidden_dim, out_dim]
net.2.bias    [out_dim]
```

`net.1` is the parameterless `Silu`. That traversal order is also the flat order, and it
coincides with the legacy `JepaPredictor::to_flat` order (`w1, b1, w2, b2`) — which is what
lets a parity test copy one into the other with a single call.

### 3.3 Shape contract

* input: rank 2, `[rows, in_dim]`, host tensor;
* output: rank 2, `[rows, out_dim]`;
* a wrong rank or a wrong column count is `Error::Shape` naming the model — never a panic;
* host only: every `Parameter` is a host tensor (F04), so a device tensor is refused
  upstream by the layers, as in F05/F06.

## 4. Parity evidence (family 1)

All of it is in `tests/models_mlp.rs`, host (CPU), deterministic, and compares against the
**unchanged** legacy `jepa::predictor::JepaPredictor` (the same `silu(x W1 + b1) W2 + b2` as
flat host maths) on identical weights.

| what | test | reference | tolerance |
| --- | --- | --- | --- |
| forward output | `forward_parity_with_the_legacy_jepa_predictor` | `JepaPredictor::forward` | 1e-5 |
| loss | `loss_parity_with_the_functional_mse` | `functional::mse_loss` | 1e-6 |
| gradients (all four tensors) | `gradient_parity_with_the_legacy_jepa_backward` | `JepaPredictor::backward` with `dy = 2(out − target)/n` | 1e-5 |
| optimizer update | `optimizer_update_parity_against_a_manual_adamw_reference` | `JepaPredictor` + the AdamW formula of `docs/OPTIM_CONTRACT.md`, 5 steps | 2e-5 on weights, 1e-5 on loss |
| checkpoint round-trip | `a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly` | `Checkpoint::write_to` → `read_from` → `load_state_into(LoadOptions::strict())` into a fresh model | bit-identical (equality, not a tolerance) |
| training | `the_tiny_mlp_trains_and_the_loss_falls` | — | loss < 0.5 × initial after 200 AdamW steps |
| state names / shapes | `the_model_names_its_parameters_like_the_traversal_specifies` | the F04 traversal | exact |
| determinism / bad config | `two_builds_from_one_config_are_identical_and_a_zero_width_is_an_error` | — | exact |
| errors | `a_wrong_input_rank_or_width_is_a_structured_error_not_a_panic` | — | `Err`, nothing written |

**Known nondeterminism:** none. There is no RNG at forward time, no threading, no device
call and no float reduction whose order depends on data; the checkpoint round-trip is
compared with `==`, not a tolerance. The tolerances above are the cost of two different
arithmetic orders (the framework `matmul` vs the legacy row loop), not of nondeterminism.

**Reproduce:**

```bash
cargo test --test models_mlp -- --nocapture
cargo run  --example tiny_mlp
```

## 4a. Family 3 — the JEPA predictor and cosine loss

The legacy host predictor `crate::jepa::predictor::JepaPredictor` is
`silu(x W1 + b1) W2 + b2` with `in_dim == out_dim == d` (it maps a hidden state back
into the same embedding space). The framework version is the same two-layer MLP on the
F06 layers:

```rust
use ffhq_diffusion_rs::models::jepa::{JepaPredictor, JepaPredictorConfig};
use ffhq_diffusion_rs::nn::named_parameters;

let cfg = JepaPredictorConfig::new(4, 8, 7);   // d, hidden, seed
let model = JepaPredictor::new(cfg)?;          // a Module + Layer
let params = named_parameters(&model)?;        // net.0.weight, net.0.bias, net.2.weight, net.2.bias
```

The loss half of the family is the functional cosine loss, which is the framework home
for losses (alongside `mse_loss` and `cross_entropy`):

```rust
use ffhq_diffusion_rs::functional as F;

let loss = F::cosine_loss(out.tensor(), &target)?;   // mean 1 - cos, rank-0
let dpred = F::cosine_loss_grad(out.tensor(), &target)?;  // d loss / d pred, [rows, d]
g.backward_with_grad(&out, &dpred)?;                 // seed the tape with the analytic grad
```

The legacy free functions (`jepa::loss::cosine_loss` / `cosine_loss_grad`, and the
combined `jepa::jepa_term`) stay in place as the reference the parity tests compare
against; the legacy `JepaPredictor` is unchanged.

### 4a.1 API

| item | meaning |
| --- | --- |
| `JepaPredictorConfig { d, hidden, seed }` | plain config value; never in `named_state`. `validate()` rejects a zero width with `Error::Shape` |
| `JepaPredictor::new(cfg) -> Result<JepaPredictor>` | deterministic init: `Linear` weights uniform in `[-1/√fan_in, 1/√fan_in)`, biases zero; layer 1 from `seed`, layer 2 from `seed + 1` |
| `JepaPredictor::forward_var(&mut ForwardCtx, &Var) -> Result<Var>` | also the `Layer` impl; input `[rows, d]` → output `[rows, d]` |
| `JepaPredictor::parameters() / n_params() / flat_parameters() / set_flat_parameters(&[f32])` | as for `TinyMlp`; a wrong length is `Error::Shape` and writes nothing |
| `functional::cosine_loss(pred, target) -> Result<Tensor>` | rank-0 mean `1 − cos`; `f64` accumulation, `1e-12` clamp (bit-identical to the legacy) |
| `functional::cosine_loss_grad(pred, target) -> Result<Tensor>` | `[rows, d]` gradient wrt `pred` (target stop-grad) |
| `Module for JepaPredictor` | `module_type() == "JepaPredictor"`, one child `net` (`Sequential`), its own `ModeCell` |

### 4a.2 State names and shapes

```text
net.0.weight  [d, hidden]
net.0.bias    [hidden]
net.2.weight  [hidden, d]
net.2.bias    [d]
```

`net.1` is the parameterless `Silu`. That traversal order is the flat order and is the
legacy `JepaPredictor::to_flat` order (`w1, b1, w2, b2`).

### 4a.3 Parity evidence (family 3)

All in `tests/models_jepa.rs`, host (CPU), deterministic, against the **unchanged**
legacy `jepa::predictor::JepaPredictor`, `jepa::loss::cosine_loss` / `cosine_loss_grad`
and `jepa::jepa_term` on identical weights.

| what | test | reference | tolerance |
| --- | --- | --- | --- |
| forward output | `forward_parity_with_the_legacy_jepa_predictor` | `JepaPredictor::forward` | 1e-5 |
| loss | `loss_parity_with_the_legacy_cosine_loss` | `jepa::loss::cosine_loss` | bit-identical (`to_bits`) |
| loss gradient | `loss_parity_with_the_legacy_cosine_loss` | `jepa::loss::cosine_loss_grad` | bit-identical |
| loss-gradient correctness | `the_functional_cosine_loss_grad_matches_finite_differences` | central differences | 2% of the directional norm |
| gradients (all four tensors) | `gradient_parity_with_the_legacy_jepa_backward` | `JepaPredictor::backward` with `dy = cosine_loss_grad` | 1e-5 |
| full JEPA term (loss, dh, dparams) | `jepa_term_parity_with_the_legacy_term` | `jepa::jepa_term` | loss bit-identical; dh/dparams 1e-5 |
| optimizer update | `optimizer_update_parity_against_a_manual_adamw_reference` | legacy predictor + AdamW formula, 5 steps | 2e-5 weights, 1e-5 loss |
| checkpoint round-trip | `a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly` | `Checkpoint::write_to` → `read_from` → `load_state_into(strict)` | bit-identical (`==`) |
| training | `the_predictor_trains_and_the_cosine_loss_falls` | — | cosine loss < 0.5 × initial after 200 AdamW steps |
| state names / shapes | `the_model_names_its_parameters_like_the_traversal_specifies` | the F04 traversal | exact |
| determinism / bad config | `two_builds_from_one_config_are_identical_and_a_zero_width_is_an_error` | — | exact |
| errors | `a_wrong_input_rank_or_width_is_a_structured_error_not_a_panic` | — | `Err`, nothing written |

**Known nondeterminism:** none (host only, no RNG at forward time, no threading). The
1e-5 tolerances are the cost of two arithmetic orders (framework `matmul` vs the legacy
row loop), not of nondeterminism; the loss itself is compared bit for bit.

**Reproduce:**

```bash
cargo test --test models_jepa -- --nocapture
cargo run  --example jepa_predictor
```

**Note on the tape.** The F03 tape has no differentiable row-norm (`sqrt`) op, so the
cosine loss is not a tape node: the loss value comes from `functional::cosine_loss` and
its analytic gradient `functional::cosine_loss_grad` seeds `Graph::backward_with_grad`.
That is the same shape as the legacy `jepa_term` (loss + `dpred` → predictor backward)
and it is what the parity tests exercise.

## 4b. Family 5 — the K2 models (CLN-0, looped, deep)

`src/k2/model.rs` holds three host models with a flat parameter vector and a hand-written
analytic backward: CLN-0 (the Cognitive Loop Network), the looped Transformer baseline and
the deep Transformer baseline. All three are now also available on the framework, built
from the F06 layers (`Linear`, `LayerNorm`) and the F03 tape:

```rust
use ffhq_diffusion_rs::models::k2::{Cln0, Cln0Config, K2GraphInput};
use ffhq_diffusion_rs::nn::named_parameters;

let cfg = Cln0Config::new(4, 8, 3, 2, 2, 12, 2, 7);  // slots, d, k, heads, cycles, d_ff, enc_hops, seed
let model = Cln0::new(cfg)?;                          // a Module
let params = named_parameters(&model)?;               // enc.*, lat, ca.*, sa.*, mlp.*, head.*

let input = K2GraphInput::new(
    4,
    flags,   // [slots, 3]  (source, target, active)
    adj,     // [slots, slots]  adj[i, j] = 1 for the edge i -> j
    mask,    // [slots]  1.0 active / 0.0 padding
)?;
let logit = model.forward_var(&mut ForwardCtx::new(&mut g), &input)?;  // [1, 1]
```

The loss is the functional BCE-with-logits pair, the framework home for the K2 objective:

```rust
let lt = Tensor::from_vec(Shape::new(vec![1, 1]), logit.host_data()?.to_vec())?;
let loss = F::bce_with_logits(&lt, &target)?;            // rank-0 mean, bit-identical to k2::model::bce_with_logits
let dlogit = F::bce_with_logits_grad(&lt, &target)?;     // sigmoid(x) - t, per element
g.backward_with_grad(&logit, &dlogit)?;
```

**The legacy models stay in place and unchanged** (`k2::model::{Cln0, Looped, Deep,
bce_with_logits, bce_grad}`); the Cycle 010 artifacts (`k2/*.json`, `k2/PROTOCOL.md`,
`k2/CYCLE010_MANIFEST.sha256`) are neither read nor written by this module, and nothing
here evaluates the general-reasoning model.

`models::k2::K2Attention` is deliberately **not** the F06 `MultiHeadAttention`: that layer
is causal and rotary-positional, while the K2 blocks are non-causal and take a key mask
(CLN-0's cross-attention attends only to the active slots). `K2Attention` assembles the
same scaled dot-product attention from the framework's `matmul`, `permute`, `bmm`,
`softmax` and `mask` operations, with the head blocks contiguous (`off = hi · d/heads`).

### 4b.1 API

| item | meaning |
| --- | --- |
| `K2GraphInput::new(slots, flags, adj, mask) -> Result<K2GraphInput>` | validated one-sample input; a wrong buffer length, a non-`0/1` mask entry, an all-zero mask or `slots == 0` is `Error::Shape` |
| `K2GraphInput::n_active()`, `key_mask()` | active-slot count; the additive key mask (`0.0` / `-1e30`) the attention blocks use |
| `Cln0Config { slots, d, k, heads, cycles, d_ff, enc_hops, seed }` | `validate()` rejects a zero dimension and a `d` that is not a multiple of `heads`; `small(seed)` is the legacy pilot shape (32, 64, 8, 4, 8, 256, 4) |
| `LoopedConfig { slots, d, heads, cycles, d_ff, enc_hops, seed }`, `DeepConfig { slots, d, heads, layers, d_ff, enc_hops, seed }` | same rules; `small(seed)` for each |
| `Cln0::new(cfg)`, `Looped::new(cfg)`, `Deep::new(cfg)` | deterministic framework init (`Linear` seeded from `seed + 16·k`, `LayerNorm` weight 1 / bias 0, `lat` zero). **Not** the legacy `init` draw: copy legacy weights with `set_flat_parameters(&legacy.to_flat())` |
| `…::forward_var(&mut ForwardCtx, &K2GraphInput) -> Result<Var>` | the reachability logit as a `[1, 1]` `Var`; a slot count the model does not accept is an `Error::Shape` naming the model |
| `…::parameters() / n_params() / flat_parameters() / set_flat_parameters(&[f32])` | as for the other families; the flat order **is** the legacy `to_flat` order |
| `…::encoder() -> &GraphEncoder`; `Deep::blocks() -> &[K2Block]` | the shared encoder; the deep stack |
| `functional::bce_with_logits(logits, targets) -> Result<Tensor>` | rank-0 mean BCE-with-logits over all elements, bit-identical to the legacy scalar formula |
| `functional::bce_with_logits_grad(logits, targets) -> Result<Tensor>` | `(sigmoid(x) − t)/numel`, shape of `logits` |
| `Module for Cln0 / Looped / Deep / GraphEncoder / K2Attention / K2Mlp / K2Block` | `module_type()` is the type name, each has its own `ModeCell` |

### 4b.2 State names and shapes

`GraphEncoder` (all three models, as `enc.*`), the CLN-0 state, the looped state and the
deep state, in traversal order:

```text
enc.flag.weight [3, d]              enc.flag.bias [d]
enc.self_proj_0.weight [d, d] …     enc.self_proj_{hops-1}.weight [d, d]
enc.nbr_proj_0.weight  [d, d] …     enc.nbr_proj_{hops-1}.weight [d, d]
enc.hop_bias_0 [d] …                enc.hop_bias_{hops-1} [d]

Cln0:   lat [k, d]  ca.ln.weight [d]  ca.ln.bias [d]  ca.wq.weight [d, d]  ca.wk.weight [d, d]
        ca.wv.weight [d, d]  ca.wo.weight [d, d]   sa.… (the same six)   mlp.ln.weight [d]
        mlp.ln.bias [d]  mlp.w1.weight [d, d_ff]  mlp.w1.bias [d_ff]
        mlp.w2.weight [d_ff, d]  mlp.w2.bias [d]   head.weight [d, 1]  head.bias [1]
Looped: attn.… (six)   mlp.… (six)   head.weight [d, 1]  head.bias [1]
Deep:   block_0.attn.…  block_0.mlp.…  …  block_{layers-1}.…  head.weight [d, 1]  head.bias [1]
```

That order is exactly the legacy flat order (`wf, bf, ws…, wn…, bh…, lat, ca_*, sa_*, mlp_*,
w1, b1, w2, b2, dec_w, dec_b`), which is what makes `set_flat_parameters(&legacy.to_flat())`
a weight-for-weight comparison in one call.

### 4b.3 Parity evidence (family 5)

All in `tests/models_k2.rs`, host (CPU), deterministic, against the **unchanged** legacy
`k2::model::{Cln0, Looped, Deep, bce_with_logits, bce_grad}` on identical weights.

| what | test | reference | tolerance |
| --- | --- | --- | --- |
| forward output, CLN-0 | `forward_parity_with_the_legacy_cln0` | `k2::model::Cln0::forward` | 1e-5 (measured 1.5e-8) |
| forward output, looped | `forward_parity_with_the_legacy_looped` | `k2::model::Looped::forward` | 1e-5 (measured 1.9e-9) |
| forward output, deep | `forward_parity_with_the_legacy_deep` | `k2::model::Deep::forward` | 1e-5 (measured 1.1e-8) |
| slot-permutation invariance | `a_slot_permutation_leaves_the_logit_unchanged` | the same model on a permuted graph | 1e-5 |
| loss | `loss_parity_with_the_legacy_bce_with_logits` | `k2::model::bce_with_logits` | bit-identical (`to_bits`) |
| loss gradient | `loss_parity_with_the_legacy_bce_with_logits` | `k2::model::bce_grad` | bit-identical |
| loss-gradient correctness | `the_functional_bce_grad_matches_finite_differences` | central differences | 1e-3 absolute |
| gradients, CLN-0 (1109 scalars) | `gradient_parity_with_the_legacy_cln0_backward` | `Cln0::backward` with `dlogit = bce_grad` | 1e-5 (measured 3.0e-8) |
| gradients, looped (813 scalars) | `gradient_parity_with_the_legacy_looped_backward` | `Looped::backward` | 1e-5 (measured 8.9e-8) |
| gradients, deep (1813 scalars) | `gradient_parity_with_the_legacy_deep_backward` | `Deep::backward` | 1e-5 (measured 3.6e-7) |
| gradient correctness, independent | `the_framework_gradients_match_finite_differences_of_the_loss` | central differences of the framework loss | 5e-2 absolute (measured 1.2e-2) |
| optimizer update | `optimizer_update_parity_against_a_manual_adamw_reference` | legacy `Cln0` + the AdamW formula, 5 steps | 2e-5 weights, 1e-5 loss |
| checkpoint round-trip, CLN-0 | `a_checkpoint_round_trip_reproduces_the_forward_and_the_loss_exactly` | `write_to` → `read_from` → `load_state_into(strict)` | bit-identical (`==`) |
| checkpoint round-trip, looped/deep | `the_looped_and_deep_models_also_survive_a_checkpoint_round_trip` | the same round-trip | bit-identical (`==`) |
| state names / shapes / size | `the_models_name_their_parameters_like_the_traversal_specifies` | the F04 traversal and the legacy `to_flat` length | exact |
| determinism / bad config | `two_builds_from_one_config_are_identical_and_a_bad_config_is_an_error` | — | exact |
| input validation | `a_wrong_input_shape_is_a_structured_error_not_a_panic`, `the_input_accessors_and_validation_agree` | — | `Err` naming the model |

**Known nondeterminism:** none (host only, no RNG at forward time, no threading). The
measured forward and gradient differences are a few `1e-8` — the cost of two arithmetic
orders, not of nondeterminism — and the two places where the framework deliberately differs
from the legacy code in the last ulp are:

* the mean pools multiply by `1/K` (or `1/n_active`) where the legacy code divides by `K`
  (`x * (1/K)` and `x / K` are identical bit for bit when `K` is a power of two);
* the encoder adds the flag bias after the three flag products instead of before them.

**Mask constant.** The key mask uses the legacy `-1e30` (not `-inf`), so a fully masked
row reproduces the legacy uniform softmax instead of producing a `NaN`.

**Reproduce:**

```bash
cargo test --test models_k2 -- --nocapture
cargo run  --example k2_models
```

## 5. What this layer is not

* **not a rewrite.** No legacy model file is modified by any family; the legacy models
  stay the reference and the ones the binaries run.
* **no training loop, optimizer or checkpoint format** — `train`, `optim`, `checkpoint`.
* **no device path.** Every framework parameter is a host tensor and every layer is
  host-only, so no model in this layer can hold device-resident weights.
* **no claim about the K2 experiment.** Nothing here touches `k2/`, the Cycle 010 manifest,
  the protocol or the historical evidence, and nothing here evaluates the general-reasoning
  model.

## 6. Checkpoint usage

The model contributes its tensors with `Checkpoint::from_module(&model)`; the config goes
in the checkpoint's `config` section as plain `key=value` text (`model`, `in_dim`,
`hidden_dim`, `out_dim`), never mixed with the learned tensors (F10). A restore builds the
same architecture from that config and then calls `load_state_into(..., &LoadOptions::strict())`,
so a missing or unexpected key is an error rather than a silent partial load. For
`JepaPredictor` the config keys are `model=JepaPredictor`, `d` and `hidden`; for the K2
models they are `model=Cln0` (or `Looped` / `Deep`) plus the shape keys of that config
(`d`, `k`, …) — the `K2GraphInput` is data, not state, and is not stored.

## 7. Blockers for the remaining families

Families 3 and 5 are migrated — see §4a and §4b; the blocker that used to be recorded for
family 3 is resolved by the `functional::cosine_loss` / `cosine_loss_grad` pair, and
family 5 needed no new framework capability (it is host maths with a mask, an adjacency
matmul and a LayerNorm, all of which F03/F06 already had).

* **Family 2 (LLM decoder) and family 4 (U-Net/diffusion)** — both are *device-resident*:
  `llm_model.rs` and `unet.rs` keep their weights in `gpu::Buffer`s and run PTX kernels
  through `kernels::*`. The framework's `Parameter`/`Tensor` is a **host** tensor (F04) and
  every F06 layer is host-only, so expressing either model with `nn::layers` today would
  mean copying the weights to the host every step — a behaviour change, not a migration.
  Migrating them needs device-resident parameters and device-capable layers, which no task
  up to F11 delivered. Until then the legacy implementations stay, and the parity gate
  cannot even be measured here: the scheduled environment has no GPU, so any GPU parity run
  would be SKIPPED (requires the user's RTX 3050; command for the user:
  `cargo test --release --test llm_model -- --nocapture` / `cargo test --release --test unet -- --nocapture`).
* **Family 5 (K2 models)** — migrated (§4b). `src/k2/model.rs` is host maths with its own
  flat parameter vector and analytic backward; the migration added
  `models::k2::{Cln0, Looped, Deep}` and `functional::bce_with_logits`, and touched no
  historical artifact (`k2/*.json`, `k2/PROTOCOL.md`, the manifest SHA-256).

### 7.1 What lifting the device-resident blocker requires

Recorded from a read-only re-check of the tree (no code change); it is the exact list of
missing capabilities, so the decision on how to unblock it can be made on facts.

1. **Device-resident state.** `Tensor` already has `Storage::Dev(DeviceBuf)` (F02) and
   `upload` / `to_device`, but `Parameter::new` / `Parameter::frozen` reject a device tensor
   with `Error::Device` (`src/nn/param.rs`, `require_host`), and `nn::layers` states in its
   module docs that it has no device path ("device-resident layers arrive with the backend
   split of F11 and the model migration of F12"). No task up to F11 delivered them, so a
   device-resident `Parameter` + device-capable `Linear` / norm / attention / rope /
   embedding layers is the missing framework capability.
2. **Device dispatch for the ops.** `functional::host_data` returns
   `Error::Unsupported` for a device tensor by design (F05: "host tensors only, no implicit
   download"). G1 (2027-01-01) added a first slice — `add`, `mul_scalar`, `silu`,
   `matmul` rank 2, `transpose` rank 2, `reshape`, `contiguous` dispatch to
   `crate::device_ops` — but the ops these two families need are still host-only. The op *vocabulary* the two families need already exists on the host side
   (`Graph::{rms_norm, rope, softmax, mask, gather, add_bias, silu, bmm, matmul}`,
   `functional::{scaled_dot_product_attention, causal_mask, cross_entropy, embedding,
   conv2d, group_norm, upsample_nearest2x, nchw_to_nhwc}`), so what is missing is the CUDA
   dispatch behind those ops, not new maths.
3. **A measurable parity gate.** Every test in `tests/llm_model.rs` and `tests/unet.rs`
   early-returns with `SKIP ...: no CUDA driver here` when `Gpu::new()` fails, and both
   legacy models run only on CUDA. In the scheduled sandbox the parity gate for families 2
   and 4 can therefore only be recorded as SKIPPED, not as parity evidence — the migration
   rule of §1 ("a model is migrated only when the framework version reproduces the legacy
   one") cannot be satisfied here at all.

**Decision needed from the user** (the pointer stays on F12 until then):

* (a) schedule a framework task for device-resident parameters and device op dispatch,
  developed and verified on the RTX 3050, and migrate families 2 and 4 after it; or
* (b) accept a **host-only** port of these two families — framework weights on the host,
  which is a behaviour change for `bin/llmtrain` / `bin/train` (they keep their weights in
  `gpu::Buffer`s today) and whose parity evidence would be produced only by the user-run
  command; or
* (c) close F12 with families 2 and 4 recorded as blocked-by-design (legacy retained, as
  the task's rule allows) and advance the pointer to F13.
