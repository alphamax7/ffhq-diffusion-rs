# Checkpoint format and state serialization (F10)

This document is the contract for `src/checkpoint/` — the versioned checkpoint envelope,
the state dict, the load options, the legacy adapter and the migration path. The code
lives in `src/checkpoint/{mod,format,state_dict,load,io,training,legacy}.rs`; the tests
are `tests/checkpoint.rs`.

Status of the claims below: the layout, the checksums, the error paths and the legacy
parity are **implementation-tested** (see §11 for the exact test names); nothing here is
a mathematical proof, and no claim is made about a GPU, because this layer has no device
path.

## 1. What a checkpoint is

A `Checkpoint` is three separate things, and they stay separate in the file:

| part | type | contents |
| --- | --- | --- |
| metadata | `Vec<(String, String)>` | scalars: optimizer step and learning rate, trainer epoch/global step/best epoch, RNG state, data cursor, run seed, scheduler descriptor |
| config | `Vec<(String, String)>` | the **model configuration** (`d_model`, `n_layers`, …) — never mixed in with the learned tensors |
| state | `StateDict` | every learned tensor under a stable name, with its dtype and shape; the optimizer moments are tensors here too (`optimizer.m.<name>`, `optimizer.v.<name>`), as is an EMA shadow (`ema.<name>`) |

```rust
let mut ck = Checkpoint::new();
ck.set_config("d_model", "4");
ck.state = StateDict::from_module(&model)?;          // stable names, shape + dtype metadata
ck.state.insert("optimizer.m.layers.0.weight", shape, m)?;
training_state.write_into(&mut ck)?;                 // the scalars, under documented keys
ck.write_to("run.ckpt")?;                            // atomic
let back = Checkpoint::read_from("run.ckpt")?;
let report = load_state_dict_partial(&model, &back.state, &DeviceMap::cpu())?;
```

## 2. The `MICROCHK` envelope

```
offset  size  field
0       8     magic          "MICROCHK"
8       4     version        u32 LE, currently 1
12      4     flags          u32 LE, 0 (a non-zero flag is a format error)
16      4     section_count  u32 LE
20      ...   sections
end-4   4     crc32          u32 LE, CRC-32/IEEE over every byte before it
```

Each section is `kind u32 | name_len u32 | name | payload_len u32 | payload`:

| kind | name | payload |
| --- | --- | --- |
| 1 | `metadata` | `count u32`, then `key_len u32, key, value_len u32, value` (UTF-8) |
| 2 | `config` | the model configuration, same pair encoding |
| 3 | `state` | `count u32`, then per tensor: name, dtype, rank, dims, crc32, data |

One tensor:

```
name_len u32 | name | dtype u32 (1 = f32) | rank u32 | dim u32 × rank | crc32 u32 | numel × f32 LE
```

A version-1 file must contain exactly one section of each kind (all three, in any
order); a second section of a kind, an unknown kind, a missing kind, or trailing bytes
after the last section are format errors.

### Endian policy

Every fixed-width field is little-endian. `f32` is written as its IEEE-754 little-endian
bit pattern. There is no padding and no alignment requirement, so a file written on one
machine reads identically on another. Nothing is stored in native byte order.

### Checksums

* a **CRC-32/IEEE** trailer over the whole body (`crc32(b"123456789") == 0xCBF43926`);
* a **CRC-32 per tensor** over its data bytes, so a corrupted tensor is reported by name
  (`tensor `layers.0.weight`: checksum mismatch (stored …, computed …)`).

The reader checks in this order: length, magic, version, flags, whole-file checksum,
section structure, per-tensor checksum, then the tensor's shape against its data.

### Determinism

Metadata and config pairs are sorted by key on write, and tensors keep the order of the
state dict, which for `StateDict::from_module` is `nn::named_state`'s depth-first order.
The same document therefore always produces the same bytes, whatever order the caller
inserted the keys in (`the_bytes_are_deterministic_and_key_order_does_not_matter`).

## 3. State dict

`StateDict` is an ordered list of `TensorEntry { name, dtype, shape, data }`.

* Names are validated: non-empty, at most 1024 bytes, no control characters; a duplicate
  name is an `Error::State`.
* `shape` and `data` must agree (`Error::Shape` otherwise) — a dict cannot hold a tensor
  whose metadata disagrees with its data.
* `dtype` is `F32`; the file stores the dtype code and the reader rejects any other code
  with `Error::Dtype` (never a silent downcast).
* `StateDict::from_module(&dyn Module)` snapshots a module tree through
  `nn::named_state`, so a tied parameter appears once per name with the same values.

## 4. Loading: strict, partial, and the device map

`load_state_dict(root, dict, &LoadOptions)`:

* `LoadOptions::strict()` (the default) requires the key sets to match exactly; a
  missing or an unexpected key is an `Error::State` naming both sides, and nothing is
  written.
* `load_state_dict_partial(root, dict, &DeviceMap)` — or
  `LoadOptions::partial()` — is the **only** way to load a subset. It writes every key
  both sides share and returns a `LoadReport { loaded, missing, unexpected }`.
  `report.is_complete()` is true only when nothing was missing or unexpected.
* A shape disagreement between the module and the checkpoint is an `Error::Shape` that
  prints both shapes.
* Two names for the same tensor (a tied weight) must carry the same checkpoint values;
  two different values are an `Error::State`, not a silent last-one-wins.
* Every check runs before the first write, so a rejected load leaves the module exactly
  as it was.

### Device map

`DeviceMap` says where each tensor should land: a default plus name-prefix rules (the
longest matching prefix wins).

```rust
let map = DeviceMap::cpu();                                    // every tensor to the host
let map = DeviceMap::parse("cuda:0")?;                         // parsed, then refused at check()
let map = DeviceMap::cpu().with("layers.0", DeviceKind::Cuda); // prefix rule
```

This layer holds host tensors only (F04/F06), so `cpu` is the only destination it can
materialize. Mapping a tensor to `cuda` is an `Error::Unsupported` that names the tensor
and says why — never a silent fallback. A checkpoint file **never** contains a pointer,
an address, a device handle or any other raw device state; the only device information it
can carry is a name a caller put in the metadata.

## 5. The scalar side: `TrainingState`

Learned tensors live in the state dict; everything else a resumed run needs is a scalar
in the metadata section:

| key | meaning |
| --- | --- |
| `trainer.epoch` | completed epochs |
| `trainer.global_step` | completed optimizer steps of the trainer |
| `trainer.best_epoch` / `trainer.best_metric` / `trainer.best_value` | the best monitored validation record (all three or none) |
| `trainer.epochs_without_improvement` | validation passes since the last improvement |
| `optimizer.step` | completed optimizer steps (drives bias correction) |
| `optimizer.lr` | the learning rate in force |
| `rng.state` | the sampler / task RNG state |
| `data.epoch` | the data loader's epoch |
| `data.cursor` | the data loader's cursor inside that epoch |
| `run.seed` | the run's seed |
| `scheduler.descriptor` | the schedule and its parameters (optional) |

`TrainingState::write_into(&mut checkpoint)` writes them, `TrainingState::read_from(&checkpoint)`
reads them back strictly: a missing or unparsable key is an `Error::Format` naming the
key, a negative learning rate or a half-filled best record is an `Error::State`.

**Scheduler state is not stored.** `optim::sched` schedules are pure functions of the
step index (`src/optim/sched.rs`), so a resumed run recomputes the rate from its
configuration and the step; the descriptor string exists only so a resume can check it is
the same schedule.

**Optimizer moments** are ordinary tensors in the state dict:
`optimizer.m.<param name>` and `optimizer.v.<param name>`, one per `AdamWSlot`, with the
slot's shape. `optimizer.step` and `optimizer.lr` are the two scalars of `AdamWState`.
`AdamW::state()` / `AdamW::load_state()` remain the typed in-memory API; the conversion
is a few lines in the caller (see `a_training_run_saves_restores_and_resumes_bit_identically`),
because this layer deliberately does not import `optim`, `train` or `data`
(`FRAMEWORK_ARCHITECTURE.md` §3.1: L8 checkpoint → core, tensor, nn).

## 6. Atomic write and interrupted writes

`io::write_atomic(path, bytes)` writes `<path>.tmp`, flushes it (`sync_all`), renames it
over `<path>`, then fsyncs the directory when the platform allows it (best effort).

* `rename` on one filesystem is atomic, so a reader sees either the old file or the new
  one — never a mixture.
* If the write or the rename fails, the temporary file is removed and the previous
  checkpoint is untouched.
* A `<path>.tmp` left behind by a killed process is harmless: readers never look at it
  and the next save overwrites it.

Pinned by `an_interrupted_write_leaves_the_previous_checkpoint_intact` (leftover partial
`.tmp`; a blocked temporary path; a save into a directory that does not exist).

## 7. Legacy formats

`src/ckpt.rs` (the diffusion `FFHQCHK1` / `FFHQCHK2` format) is **unchanged**, and so are
its readers in `src/bin/train.rs` and `src/bin/sample.rs`. `checkpoint::legacy` adds an
adapter beside it:

* `legacy::parse_ffhq(&bytes) -> FfhqLegacy` — the same bytes, parsed into
  `{ version, step, rng, weights, m, v, ema }`; strict about truncation and trailing
  bytes.
* `legacy::encode_ffhq(&FfhqLegacy)` — byte-for-byte identical to `ckpt::save`, for v2
  (with the RNG field) and v1 (without it).
* `legacy::to_checkpoint(&legacy, &names)` — the legacy format has **no names** (four
  parallel positional sets), so the caller supplies one name per weight
  (`legacy::default_ffhq_names(n)` gives `weight_0, weight_1, …`). The sets become
  `model.<name>`, `optimizer.m.<name>`, `optimizer.v.<name>`, `ema.<name>`; `step` and
  `rng` become the `optimizer.step` and `rng.state` scalars; `legacy.format`,
  `legacy.version` and `legacy.tensor_count` record where the file came from.
* `legacy::from_checkpoint(&ckpt) -> FfhqLegacy` — the inverse, so a migrated checkpoint
  converts back to the exact legacy bytes.
* `legacy::migrate_ffhq_file(path, out_path, &names)` — read the old file, convert,
  write the new one atomically. The old file is left untouched.

A `MICROCHK` reader that is handed an `FFHQCHK` file refuses it with a message that names
the format and the migration function (`Checkpoint::from_bytes` on a legacy file).

Parity evidence (`tests/checkpoint.rs`):

* `the_legacy_format_round_trips_byte_for_byte_against_the_old_writer` — a file written by
  `ckpt::save` is parsed by the adapter, re-encoded, and compared byte-for-byte; `ckpt::load`
  still reads the same file (v2 and v1).
* `a_legacy_checkpoint_migrates_into_the_new_format_and_back` — old file → new file →
  back to the old bytes, with the old file unchanged.

The other legacy formats — `LLMCKPT3` (`src/llm_model.rs`), `K2W1` (`src/bin/k2.rs`),
`K2D1`, `FFHQ64B\0`, `BPEV1`, `BPEM1` — keep their own readers and writers untouched.
They are **not** converted by this task: nothing in F10 changes them, and every existing
test over them still passes. ADR-0003 anticipates adapters for `LLMCKPT3` and `K2W1` as
well; that is deliberately left to the migration task (F12) that moves those callers, so
F10 adds no adapter code without a caller.

## 8. Errors

| situation | kind |
| --- | --- |
| truncated file, bad magic, unknown version/flags/section kind, checksum mismatch, missing section, trailing bytes, unparsable scalar | `format` |
| unsupported dtype code | `dtype` |
| shape does not match the data, module shape ≠ checkpoint shape | `shape` |
| duplicate name, missing/unexpected key in a strict load, tied parameter with two values, bad `TrainingState` value | `state` |
| unknown device spec | `device` |
| a destination this layer cannot materialize (`cuda`) | `unsupported` |
| the file system refused a create/write/rename | `io` |

## 9. What this layer does not do

* **No device path.** Host tensors only; `cuda` destinations are refused (F11 backend
  split, F12 model migration).
* **No dtype other than f32.** A file with another dtype code is rejected, not converted.
* **No autograd graph, no pickled code, no partial write.**
* **No migration of the legacy binaries.** `src/bin/train.rs`, `src/bin/llmtrain.rs` and
  `src/bin/k2.rs` keep their own loops and checkpoint calls.

## 10. GPU checks

F10 adds no device code: no CUDA symbol, no `cuda*` call, no device buffer. There is
therefore no CPU-vs-GPU parity to measure and no GPU benchmark to run. The GPU checks of
the wider programme are SKIPPED in the scheduled environment (they need the user's RTX
3050). The commands the user can run on that machine:

```
cargo test --release --test checkpoint -- --nocapture
cargo test --release -- --nocapture
cargo test --release --test unet -- --nocapture
cargo test --release --test device_train -- --nocapture
```

## 11. Tests and evidence

`cargo test --test checkpoint` (21 tests):

| test | what it pins |
| --- | --- |
| `crc32_matches_the_standard_test_vector` | the checksum is CRC-32/IEEE |
| `the_envelope_has_the_documented_header_and_trailer` | magic, version, flags, section count, trailer |
| `a_checkpoint_round_trips_through_the_envelope` | encode → decode, including a scalar tensor and an empty dict |
| `the_bytes_are_deterministic_and_key_order_does_not_matter` | canonical, reproducible bytes |
| `a_float_is_stored_little_endian` | the endian policy |
| `a_checkpoint_round_trips_through_a_file` | file round trip, no `.tmp` left |
| `an_interrupted_write_leaves_the_previous_checkpoint_intact` | interrupted write, blocked tmp path, missing directory |
| `a_corrupted_byte_is_a_checksum_error` | whole-file checksum |
| `a_truncated_file_is_rejected_at_every_length` | truncation at 14 lengths |
| `a_corrupted_tensor_is_named_by_its_own_checksum` | per-tensor checksum, named in the error |
| `unknown_version_flags_and_section_kinds_are_rejected` | version / flags / section-kind validation |
| `trailing_bytes_after_the_last_section_are_rejected` | strict section accounting |
| `a_wrong_shape_is_rejected_by_the_dict_the_reader_and_the_module` | wrong shape at all three levels |
| `a_missing_key_and_an_extra_key_are_reported_and_strict_load_refuses` | strict refusal + partial report |
| `a_tied_parameter_must_have_the_same_value_under_both_names` | tied weights |
| `the_device_map_is_explicit_and_refuses_a_device_it_cannot_reach` | device map, `cuda` refusal |
| `the_legacy_format_round_trips_byte_for_byte_against_the_old_writer` | FFHQCHK1/2 parity, `ckpt::load` unchanged |
| `a_legacy_checkpoint_migrates_into_the_new_format_and_back` | migration path and its refusal message |
| `the_training_state_round_trips_through_the_metadata` | the scalar keys, strict parsing, validation |
| `a_training_run_saves_restores_and_resumes_bit_identically` | model + optimizer moments + scalars: save, restore, resume bit-identically |
| `checkpoint_source_rules` | the layer's dependency and safety contract |
