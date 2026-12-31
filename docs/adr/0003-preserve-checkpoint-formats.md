# ADR-0003: Preserve existing checkpoint and dataset formats byte-for-byte behind adapters

- Status: Accepted (F01, 2027-01-01)
- Related: `FRAMEWORK_ARCHITECTURE.md` §9, §10; F00 audit §6

## Context

The repository has seven hand-rolled on-disk formats: `FFHQCHK1`/`FFHQCHK2` (diffusion
checkpoint, `src/ckpt.rs`), `LLMCKPT3` (`llm_model::save_ckpt`/`load_ckpt`), `K2W1` (k2
model weights, `src/bin/k2.rs`), `K2D1` (k2 dataset, `k2::data`), `FFHQ64B\0` (image
dataset, `src/data.rs`), `BPEV1` and `BPEM1` (`src/bpe.rs`). Frozen k2 evidence
(`k2/CYCLE010_MANIFEST.json`, `k2/PROTOCOL.md`, the `.sha256` over them) depends on these
bytes. F10 introduces a versioned `checkpoint::Format` envelope.

## Decision

- Existing formats are **never rewritten or replaced**. `checkpoint` adds a new versioned
  envelope plus adapters that read and write `FFHQCHK2`, `LLMCKPT3`, `K2W1` exactly as the
  current code does (same magic, field order, endianness, tensor order).
- A round-trip test (added in F04/F10) loads a file written by the old code path with the
  new adapter, re-saves it, and compares bytes.
- `ckpt::{save, load}` keep their current signatures; they become thin wrappers over the
  adapters.
- `K2D1`, `FFHQ64B\0`, `BPEV1`, `BPEM1` are not touched by the framework layers at all;
  `data::*` wraps them as-is.

## Why

- User checkpoints, the frozen Cycle 010 evidence and the parity fixtures (`tests/data/*.bin`)
  are the only record of what the earlier experiments did. A format change would make the
  evidence unreproducible.
- Adapters let the new `state_dict` API exist without forcing a migration of any saved file.

## Consequences

- Two code paths read/write the same formats until the old path is reduced to a shim; the
  round-trip test is what keeps them equal.
- Any new checkpoint format carries its own magic and version; it never reuses an old
  magic with different contents.
- Removing an adapter later would be a breaking change for saved files and is therefore
  not planned (see `FRAMEWORK_ARCHITECTURE.md` §9.3).
