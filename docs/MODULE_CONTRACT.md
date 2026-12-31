# Module, parameter and state contract (F04)

Status: implemented in `src/nn/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
composition layer introduced by F04: the `Module` trait, `Parameter` and `Buffer`,
registration and naming, traversal order, train/eval mode, ownership and mutation rules,
and what F04 deliberately does **not** do. Design background:
`FRAMEWORK_ARCHITECTURE.md` §3 (`nn` = layer L6), §10.2, and
`research/framework/tasks/F04_MODULE_PARAMETER_STATE.md`.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/nn/param.rs` | L6 | `Parameter` (trainable) and `Buffer` (non-trainable) — shareable handles over one host tensor |
| `src/nn/module.rs` | L6 | `Module` trait, `Registrar`, `Mode`, `ModeCell`, `Forward`, `ForwardCtx` |
| `src/nn/traverse.rs` | L6 | `named_state`, `named_parameters`, `named_buffers`, `named_modules`, `tied_parameters`, `validate`, `validate_unique_parameters`, `set_mode`, `load_state`, `StateItem` |

`nn` imports `crate::core`, `crate::tensor`, `crate::autograd` and itself only (enforced by
`tests/nn_module.rs::nn_layer_source_rules`, a source-text check). It contains no `unsafe`,
no `thread_local!`, no `static mut`, no `std::env`, no `unwrap`/`expect`/`panic!`, and no
CUDA symbol. No existing module was changed: `gpu.rs`, `kernels.rs`, `unet.rs`, `llm.rs`,
`llm_model.rs`, `jepa/**`, `k2/**`, `data.rs`, `bpe.rs`, `ckpt.rs`, the binaries and every
pre-existing test file are untouched by F04. `src/core/error.rs` gains one additive variant,
`Error::State(String)` (§7).

## 1. There is no reflection and no registry

Rust has no field reflection, so a module **declares** its own state and children in
`Module::register`, in order:

```rust
impl Module for Linear {
    fn module_type(&self) -> &'static str { "Linear" }
    fn mode_cell(&self) -> &ModeCell { &self.mode }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("weight", &self.weight)
    }
}
```

`register` is the only input to traversal. There is no `static`, no `thread_local!`, no
process-global parameter list, no `Any` downcasting and no name-based lookup inside the
framework: a `Module` is just a value, and the tree is whatever `register` reports. Two
independent trees never see each other's state
(`tests/nn_module.rs::the_module_tree_is_the_only_registry`).

The `register` method is generic over one lifetime (`&'a self` with `&mut Registrar<'a>`),
because a `Registrar` borrows the children it is handed. That is the only reason for the
`<'a>` in the signature; implementations do not name it anywhere else.

`Module` is object safe (`&dyn Module` is what traversal uses). `forward` therefore lives
in a separate trait, `Forward`, with associated `Input`/`Output` types (§6).

## 2. Registration, names and validation

`Registrar` has three methods — `submodule`, `parameter`, `buffer` — and keeps the
registration order. Every entry's name is **local** to its module; the framework prefixes
it with the path of the enclosing submodules:

```
layers.0.attn.q_proj.weight     layers.0 -> attn -> q_proj -> weight
```

A name is rejected, as `Error::State`, when it

* is empty,
* contains `.` (the path separator — a dotted local name would be ambiguous), or
* contains whitespace.

A name may be used **once per module**, across all three kinds: registering `w` twice, or
registering a parameter and a buffer both called `w`, is `Error::State`. This is what
catches an accidental double registration. Registering the same `Parameter` handle under
two *different* names in one module is allowed and is how weights are tied (§5).

`Module::register` has a default implementation that registers nothing: an empty module is
a valid module (`tests/nn_module.rs::an_empty_module_is_a_valid_module`).

## 3. Ownership and mutation rules

1. **A `Parameter` or `Buffer` owns its tensor; handles borrow it.** Both are `Rc` handles
   around one `RefCell<Tensor<'static>>`. `Parameter::new`, `Parameter::frozen` and
   `Buffer::new` take ownership of the tensor, so no other owner can alias it.
2. **Cloning a handle shares, it does not copy.** `Parameter::clone` and `Buffer::clone`
   clone the `Rc`. That is the only way to tie weights, and it is why a tied parameter is
   updated once. Copying *data* is `Parameter::copy_from_slice` / `Parameter::copy_from`.
3. **State tensors are host tensors.** `Tensor<'static>` is the host tensor type; the
   constructors additionally check `Tensor::is_host()` and return `Error::Device`
   otherwise. That guard is defensive: no safe-code path can build a device
   `Tensor<'static>` today (`Tensor::from_gpu_buffer` returns `Tensor<'a>` borrowed from
   the `Device`), so the guard is not exercised by a test in this sandbox.
4. **Mutation goes through `&self`, never through `&mut self`.** The tensor lives in a
   `RefCell`, so a module tree can be walked with shared references while an optimizer or a
   state loader writes. A conflicting borrow is `Error::State`, never a panic
   (`Parameter::tensor()` returns the guard; holding it across a write fails the write).
5. **A module never hands out `&mut` to its state.** `Parameter::tensor()` gives a
   read-only `Ref`; writing is `copy_from_slice`/`copy_from`, which validate the length.
6. **The graph owns its leaves.** `Parameter::as_graph_leaf(&mut Graph)` copies the value
   into a new `Var`; a backward pass writes the gradient into the graph, not into the
   parameter. Writing an update back is an explicit `copy_from_slice`; applying gradients
   is F07's optimizer (§8).
7. **Config is not state.** Hyper-parameters (dimensions, seeds) are ordinary struct
   fields and are never registered, so they cannot appear in a state dict. The demo model
   `TinyMlp` holds `cfg: MlpConfig` and a test asserts it is absent from `named_state`.

## 4. Traversal, names and order

All traversal is **depth-first, pre-order, in registration order**. The same tree always
yields the same names in the same order, which is what makes an optimizer list or a
checkpoint comparable across runs.

| function | result |
| --- | --- |
| `named_state(&root)` | every parameter and buffer, **one entry per name** (tied weights appear under each of their names) |
| `named_parameters(&root)` | each parameter **once**, under its first name in traversal order — the optimizer list |
| `named_buffers(&root)` | each buffer once, under its first name |
| `named_modules(&root)` | the root under `""`, then every submodule pre-order |
| `tied_parameters(&root)` | parameters registered under more than one name: `(first name, other names)` |
| `validate(&root)` | walks the whole tree, reporting any invalid or duplicate name; tying is allowed |
| `validate_unique_parameters(&root)` | `validate`, plus `Error::State` when any parameter is registered twice |

`named_state` is the state-dict view (every name must round-trip);
`named_parameters` is the optimizer view (each tensor once, so it is updated once).

## 5. Tied weights

Tying is two handles to one `Parameter`:

```rust
let w = Parameter::new(tensor)?;
let head = Linear { weight: w.clone(), .. };
let embed = Embedding { weight: w, .. };
```

* `named_state` reports `embed.weight` and `head.weight` — both names exist, both
  `StateItem::id()` are equal, and `Parameter::is_same` is true.
* `named_parameters` reports the parameter **once**, under the first name reached
  (`embed.weight`), so an optimizer cannot update it twice.
* `tied_parameters` reports the group, so a review or a test can tell intended sharing
  from an accident; `validate_unique_parameters` rejects it where tying is not wanted.
* A write through either handle is visible through the other.

## 6. Forward and the execution mode

```rust
pub trait Forward {
    type Input;
    type Output;
    fn forward(&self, ctx: &mut ForwardCtx<'_>, input: Self::Input) -> Result<Self::Output>;
}
```

`ForwardCtx` carries the recording `Graph` (`ctx.graph()`). It is a struct rather than a
bare `&mut Graph` argument so later tasks can add context (device, kernel plan) without
changing every signature.

`Mode` is `Train` or `Eval`; a fresh module starts in `Train`. Each module embeds a
`ModeCell` (`Cell<Mode>`) and returns it from the required `Module::mode_cell`; the trait's
default `mode()`/`set_mode()` read and write that cell. `set_mode(&root, mode)` is the
recursion: it calls `root.set_mode(mode)` and then walks the children calling theirs. A
module implementation must therefore set **its own** mode only and must not recurse
(`tests/nn_module.rs::mode_propagates_to_every_submodule_and_changes_behaviour` checks
every module in the tree).

Mode-dependent behaviour is defined per module: a module that uses the mode reads
`self.is_training()`. The demo `Activation` module computes `silu` in `Train` and `relu`
in `Eval`; `Linear` and `TinyMlp` do not branch on mode. `Cell` is used because mode must
be settable through `&self` — the traversal holds shared references and never takes
`&mut` of an ancestor.

## 7. Errors

F04 adds one variant to `core::Error`: `Error::State(String)`, `kind() == "state"`.
It is produced for an empty/dotted/whitespace name, a duplicate name, a duplicate
parameter where tying is not allowed, an unknown state name in `load_state`, and a
`RefCell` borrow conflict. Length and shape mismatches stay `Error::Shape`; a non-host
state tensor is `Error::Device`.

## 8. Limitations of F04 (deliberate, not defects)

* **No layers.** `Linear`, convolution, normalisation, attention, embedding and the
  container modules are F06. F04 provides the trait, the state types and the traversal;
  the example modules live in `tests/nn_module.rs` only.
* **No optimizer and no gradient write-back.** F07 applies gradients; F04 only offers
  `Parameter::as_graph_leaf` (a snapshot leaf) and `copy_from_slice`.
* **No checkpoint format.** `load_state` works on in-memory `(name, Vec<f32>)` pairs and
  is atomic (it validates the whole request before writing anything). The versioned file
  format is F10.
* **No device tensors.** State is host-only, like F03's autograd. Device-resident
  parameters arrive with F05/F11.
* **No submodule sharing by handle.** Submodules are registered by reference
  (`&'a dyn Module`), so one submodule value cannot appear at two paths the way a
  `Parameter` can. Weight tying is a parameter-level feature.
* **No `named_modules` mutation.** `named_modules` returns `&dyn Module`; use
  `set_mode` to change modes.
* **Existing models are not migrated.** `unet`, `llm`, `llm_model`, `jepa` and `k2` keep
  their own parameter plumbing and their own hand-written backward paths (F12).

## 9. The example model (the acceptance evidence)

`tests/nn_module.rs` defines a small model on top of the F02/F03 layers:

```
TinyMlp (MlpConfig { in_dim, hidden, out_dim, seed } — config, not state)
  l1: Linear      -> parameter  l1.weight  [in_dim, hidden]
  act: Activation -> no state (mode-dependent: silu in Train, relu in Eval)
  l2: Linear      -> parameter  l2.weight  [hidden, out_dim]
  seen: Buffer    -> buffer     seen       [1]   (a forward-pass counter)
```

`named_state` gives `l1.weight`, `l2.weight`, `seen`; `named_parameters` gives the two
weights only; `named_modules` gives `""`, `l1`, `act`, `l2`; `set_mode(&mlp, Mode::Eval)`
reaches all four modules and changes the output of `act`; the forward pass records into a
`Graph` through `ForwardCtx` and updates the buffer.

## 10. Evidence map

| criterion (`F04_MODULE_PARAMETER_STATE.md`) | test |
| --- | --- |
| nested module traversal | `nested_state_has_stable_hierarchical_names_and_order`, `an_empty_module_is_a_valid_module` |
| stable names/order | `nested_state_has_stable_hierarchical_names_and_order`, `names_and_order_are_identical_across_two_builds` |
| shared/tied parameter identity | `tied_weights_keep_identity_and_update_once`, `distinct_parameters_of_the_same_shape_are_not_confused` |
| buffer exclusion from optimizer params | `buffers_are_excluded_from_named_parameters` |
| mode propagation | `mode_propagates_to_every_submodule_and_changes_behaviour` |
| empty modules | `an_empty_module_is_a_valid_module` |
| serialization-ready state iteration | `state_iteration_is_serialization_ready` |
| validate duplicate names / accidental duplicate registration | `duplicate_names_are_rejected`, `invalid_names_are_rejected` |
| no reflection magic or hidden global registry | `nn_layer_source_rules`, `the_module_tree_is_the_only_registry` |
| ownership/mutation rules | `a_borrow_conflict_is_an_error_not_a_panic`, `a_parameter_enters_the_graph_as_a_leaf_snapshot`, `a_frozen_parameter_requests_no_gradient` |
