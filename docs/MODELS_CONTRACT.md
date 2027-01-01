# Models Contract — `src/models/` (F12)

**Task:** `research/framework/tasks/F12_MIGRATE_EXISTING_MODELS.md`
**Layer:** L9 — migrated model families.
**Status:** families 1 and 3 of 5 migrated (`models::mlp::TinyMlp`, `models::jepa::JepaPredictor` +
`functional::cosine_loss`); families 2, 4 and 5 not started, legacy implementations
untouched and still the ones the binaries use.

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
| 5. K2 models (CLN-0, looped, deep) | `src/k2/model.rs` | — | not started (host, feasible) |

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

## 5. What this layer is not

* **not a rewrite.** No legacy model file is modified by family 1; the legacy models stay
  the reference and the ones the binaries run.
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
`JepaPredictor` the config keys are `model=JepaPredictor`, `d` and `hidden`.

## 7. Blockers for the remaining families

Family 3 (JEPA predictor/loss) is migrated — see §4a; the blocker that used to be recorded
here is resolved by the `functional::cosine_loss` / `cosine_loss_grad` pair.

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
* **Family 5 (K2 models)** — `src/k2/model.rs` is host maths with its own flat parameter
  vector and analytic backward; migratable, and the historical artifacts
  (`k2/*.json`, `k2/PROTOCOL.md`, the manifest SHA-256) must stay untouched by the migration.
