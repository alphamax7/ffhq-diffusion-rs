# Data pipeline contract (F08)

Status: implemented in `src/data/` (implementation commit recorded in
`research/framework/PROGRESS.md`). This document is the authoritative description of the
layer introduced by F08: the `Dataset` trait, the typed task target, the deterministic
samplers, the batch, the dataloader, the provenance record and the two adapters over the
existing on-disk formats. Design background: `FRAMEWORK_ARCHITECTURE.md` §3 (`data` =
layer L7'), §4.6, §10 and `research/framework/tasks/F08_DATA_PIPELINE.md`.

## Modules

| path | layer | contents |
| --- | --- | --- |
| `src/data.rs` | L7' | the **unchanged** legacy `FFHQ64B\0` reader (`Dataset::open`/`get`) plus the submodule declarations |
| `src/data/dataset.rs` | L7' | `Split`, `TaskKind`, `TargetValue`, `Target`, `Input`, `Sample`, `DatasetIdentity`, the `Dataset` trait |
| `src/data/sampler.rs` | L7' | `SplitMix64`, `epoch_seed`, the `Sampler` trait, `Sequential`, `Shuffled`, `validate_order` |
| `src/data/batch.rs` | L7' | `Batch` and its tensor views (`dense_inputs`, `token_rows`, `labels`, `regression_targets`) |
| `src/data/dataloader.rs` | L7' | `LoaderConfig`, `DataLoader`, `BatchIter` |
| `src/data/provenance.rs` | L7' | `content_digest`, `file_digest`, `PreprocessConfig`, `DataProvenance`, `SplitPlan` |
| `src/data/token.rs` | L7' | `TokenFile` (`TOKD1`), `write_token_file`, `TokenSequenceDataset` |
| `src/data/structured.rs` | L7' | `StructuredRow`, `StructuredDataset` |
| `src/data/k2_adapters.rs` | L7' | `K2GraphDataset` — the `K2D1` adapter and its migration plan |
| `src/data/ffhq_adapter.rs` | L7' | `FfhqImageDataset` — the `FFHQ64B\0` adapter and its migration plan |

`data` imports `crate::core`, `crate::tensor` and itself. The one extra edge is the
crate's single SHA-256 implementation, `crate::k2::sha256` (a pure host utility, no driver
call) — the digest in `provenance.rs` is the only use. `k2_adapters.rs` additionally reads
`crate::k2::graph` and `crate::k2::data`, because the `K2D1` byte format must keep exactly
one implementation; that is the seam the architecture's own tree names
(`data/k2_adapters.rs`, §3.2 "k2 graph/data/… stay where they are"). No file in
`src/data/` contains `unsafe`, `std::env`, `static mut`, `thread_local!`, `unwrap`,
`expect`, `panic!`, a CUDA symbol or `crate::gpu`; this is asserted by
`tests/data_pipeline.rs::data_layer_source_rules`.

No pre-existing module was rewritten. The only edit outside the new files is `src/data.rs`
(doc header + the `pub mod` declarations) and this document. `src/k2/**`, `k2/**`,
`tests/data/*.bin`, `ptx/**`, `Cargo.toml`, the binaries and every pre-existing test file
are untouched.

## 1. The interface

```rust
pub trait Dataset {
    fn len(&self) -> usize;
    fn get(&self, index: usize) -> Result<Sample>;   // &self: a file-backed dataset seeks
    fn identity(&self) -> DatasetIdentity;
    fn split(&self) -> Split;
    fn is_empty(&self) -> bool { self.len() == 0 }
    // reproducibility fields, defaulted:
    fn preprocessing(&self) -> PreprocessConfig;   // identity
    fn generator_version(&self) -> String;         // "none"
    fn split_manifest(&self) -> String;            // "none"
}
```

`get` takes `&self` (not `&mut self`) so a streaming dataset can hold its `File` in a
`RefCell` and seek per record; the layer is single-threaded by design (no `Send`/`Sync`
claim, no background worker). The trait is object safe.

A `Sample` is `{ index, split, input, target }`. `Sample::new` rejects an empty input
(`Error::Shape`) and a malformed target (`Error::State`). An out-of-range index is
`Error::Shape`, a malformed record is `Error::Format`, a broken file is `Error::Io`.

### 1.1 Typed task target

```rust
pub enum Target {
    Class { class: usize, num_classes: usize },   // classification
    NextToken(Vec<u32>),                          // next-token
    Regression(Vec<f32>),                         // regression
    Structured(Vec<(String, TargetValue)>),       // structured labels
}
pub enum TargetValue { Int(i64), Float(f32), Text(String), Bool(bool) }
```

The variant **is** the task semantics and is never flattened into a float vector at the
dataset boundary: a class label still knows its `num_classes`, a next-token target still
knows it is token ids, a structured label still knows its field names.
`Target::kind()` returns the `TaskKind`; `Target::len()` the number of label values;
`Target::validate()` rejects `class >= num_classes`, `num_classes == 0`, an empty
`NextToken`/`Regression`/`Structured`, a non-finite regression or structured float, an
empty or duplicated structured field name. `Target::class(class, num_classes)` is the
validated constructor.

`Input` is `Tokens(Vec<u32>)` or `Features(Vec<f32>)`; `features()` on a token row (and
`tokens()` on a float row) is `Error::Dtype`, so the two views cannot be confused.
`Input::shape()` is `[len]` (rank 1).

## 2. Determinism

Everything in this layer is a pure function of its arguments and a seed. There is no
global RNG state, no `std::time` read, no `std::env` read and no thread. The only RNG is
`SplitMix64` (Steele, Lea & Flood 2014): a 64-bit counter with fixed constants, so the
stream is identical on every platform; `below(n)` uses rejection sampling, so it is
exactly uniform over `0..n` (no modulo bias). The first output of `SplitMix64::new(0)` is
the published constant `0xE220A8397B1DCDAF`, which
`tests/data_pipeline.rs::splitmix64_is_a_fixed_deterministic_stream` pins.

## 3. Samplers

```rust
pub trait Sampler {
    fn order(&self, len: usize, epoch: usize) -> Result<Vec<usize>>;  // a permutation of 0..len
    fn seed(&self) -> u64;
    fn name(&self) -> &'static str;
}
```

- `Sequential` — the identity order, seed 0.
- `Shuffled::new(seed)` — Fisher–Yates over `0..len` with the RNG seeded by
  `epoch_seed(seed, epoch) = SplitMix64(seed ^ epoch·0x9E3779B97F4A7C15).next_u64()`. The
  order of epoch `k` never depends on the epochs visited before it: `order(len, 0)` after
  `order(len, 7)` is the same vector.

`validate_order` is applied by the loader to every order it receives, so a custom sampler
that duplicates or drops an index is `Error::State` instead of a silently duplicated
batch row.

## 4. Batch and collation

`Batch { rows, epoch, batch_index, split, indices, inputs, targets }`. The four
row-parallel vectors always have the same length (`Batch::new` enforces it, `Error::Shape`;
an empty batch is `Error::Shape`; an invalid target is `Error::State`). There is no
padding and no silent reordering.

| view | result |
| --- | --- |
| `input_shape()` | `[dim]` when every row is a `Features` row of the same length; ragged or mixed kind is `Error::Shape` |
| `dense_inputs()` | host tensor `[rows, dim]` (row-major, `f32`); a token batch is `Error::Dtype`, a ragged batch `Error::Shape` |
| `token_rows()` | `Vec<&[u32]>` in batch order; a float batch is `Error::Dtype` |
| `labels()` | `Vec<usize>`; any non-class target is `Error::State` |
| `regression_targets()` | host tensor `[rows, dim]`; any non-regression target is `Error::State`, a ragged one `Error::Shape` |
| `class_space()` | the largest `num_classes` in the batch, or `None` |

## 5. Provenance and split isolation

`DatasetIdentity { name, format_version, items, fingerprint }` says what was read.

**Digest construction.** `content_digest(bytes)` is
`sha256(len_le8 || sha256(chunk_0) || sha256(chunk_1) || …)` with 1 MiB chunks;
`file_digest(path)` is the same construction over a file read sequentially in 1 MiB
chunks. This is deliberately **not** plain SHA-256 of the bytes: it is a streaming digest,
so a multi-gigabyte file is hashed in bounded memory. Fingerprints are only comparable
with fingerprints from the same construction. The SHA-256 primitive is
`crate::k2::sha256` — the crate's single implementation.

`DataProvenance { dataset, split, split_manifest, sampler, sampler_seed, epoch, cursor,
preprocessing, generator_version }` records the dataset identity/hash, the split, the
sampler seed, the epoch and the cursor, the preprocessing config and the generator
version. `to_text()` is a canonical line-oriented `key=value` form (fixed key order);
`from_text()` rejects a missing key, a duplicated key, an unknown key, a bad number and an
unknown split with `Error::Format`; `fingerprint()` is the digest of the canonical text.
The record is a value, so it can be written next to a checkpoint and compared byte for
byte.

**Split isolation.** `Split` is `Train | Validation | Test`. Every dataset declares one
split, every sample carries it, and `DataLoader::next_batch` refuses a sample whose
`split` differs from its dataset's (`Error::State`, message `cross-split mixing: …`) — so
a batch cannot contain rows from two splits. `SplitPlan::new(items, train, validation,
test, seed)` builds a disjoint assignment from a seeded permutation: the first `train`
indices of the permutation are `Train`, the next `validation` are `Validation`, the rest
are `Test`. Every index is in exactly one split by construction; `counts` must add up to
`items` (`Error::Shape`); `verify()` re-checks coverage; `indices(split)`, `count(split)`,
`split_of(index)` and `fingerprint()` are the accessors.

## 6. DataLoader

```rust
let cfg = LoaderConfig::new(batch_size)?.with_drop_last(true).with_epoch(3).with_cursor(8);
let mut loader = DataLoader::new(&dataset, Box::new(Shuffled::new(seed)), cfg)?;
while let Some(batch) = loader.next_batch()? { /* … */ }
```

- **Batching**: `next_batch` takes `min(batch_size, remaining)` items from the epoch order.
- **`drop_last`**: `false` yields the final partial batch; `true` stops before it (and
  consumes the rest of the epoch). `batches_per_epoch()` / `batches_remaining()` report
  the counts for the current cursor.
- **Resume**: `cursor()` is the position in the epoch order of the next item to read.
  `LoaderConfig::with_cursor(n)` (or `loader.seek(n)`) resumes there; `set_epoch(k)` loads
  epoch `k`'s order and resets the cursor to 0. A resumed loader yields exactly the
  remaining batches of the uninterrupted run.
- **Alignment guard**: a sample whose `index` differs from the index it was requested at
  is `Error::State`; a dataset error keeps its classification (`Error::Format` stays
  `Format`) and gains the failing index in its message.
- **Streaming**: at most `batch_size` samples are alive at once and nothing is retained
  between batches. The only per-epoch allocation proportional to the dataset size is the
  index permutation (`8 * len` bytes of metadata), never the item payloads. A dataset is
  free to hold nothing at all: `tests/data_pipeline.rs::a_large_dataset_is_streamed_not_
  materialised` drives a 1 000 000-row synthetic dataset whose rows exist only as a
  formula, and asserts one batch of 8 fetches exactly 8 items.
- **No prefetch.** The task says prefetch is optional "only if justified". It is not
  implemented and not claimed: this layer is single-threaded, a prefetch queue would add a
  second failure path (partial reads, ordering, error propagation across a thread) and
  there is no measurement showing the loader is the bottleneck.

## 7. Token sequences — `TOKD1`

`TokenSequenceDataset` serves next-token examples: input `tokens[..n-1]`, target
`Target::NextToken(tokens[1..])`. The one-position shift is applied inside `get`, so the
input and the target of a sample are aligned by construction.

Two sources: `from_sequences(name, split, Vec<Vec<u32>>)` (in memory) and
`open_file(name, split, path)` (streaming from a `TOKD1` file). Both yield the same
samples for the same sequences.

```text
magic     "TOKD1\0\0\0"   (8 bytes)
u32       version = 1
u32       count           (> 0)
u32       max_len         (1 ..= 1<<20)
u32       reserved = 0
count records, each 4 + 4 * max_len bytes:
  u32     len             (1 <= len <= max_len)
  u32 x max_len           token ids; the first `len` meaningful, the rest 0
```

Records are fixed size, so `TokenFile::read_record(i)` seeks to
`24 + i * (4 + 4*max_len)` and reads one record — the corpus never has to fit in RAM.
`TokenFile::open` validates the magic, the version, `count > 0`, `max_len` and the file
length (`Error::Format` for each; a missing file is `Error::Io`). A record whose `len` is 0
or exceeds `max_len` is `Error::Format` at `get`. A sequence with fewer than 2 tokens
cannot form a next-token example (`Error::Format`).
`write_token_file(path, sequences, max_len)` rejects an empty sequence list, an empty
sequence, a sequence longer than `max_len` and a bad `max_len` (`Error::Shape`).

## 8. Structured examples

`StructuredDataset::new(name, split, Vec<StructuredRow>)` where
`StructuredRow { features: Vec<f32>, target: Target }`. Construction rejects an empty row
list, a zero-width row, a ragged feature matrix (`Error::Shape`), a non-finite feature
(`Error::Format`) and an invalid target (`Error::State`). Classification, regression and
structured-label rows can live in the same dataset — the target variant is preserved.
`dim()` is the shared feature width.

## 9. Adapters over the existing formats

### 9.1 FFHQ — `FFHQ64B\0`

`FfhqImageDataset::open(name, split, path)` wraps the legacy reader in `src/data.rs`
(unchanged, same path, same `open`/`get` behaviour) in a `RefCell`. One sample per record:
input = the image as CHW floats in `[-1, 1]` (the legacy `u8/127.5 - 1` normalisation),
target = `Structured([("index", Int), ("height", Int), ("width", Int), ("channels", Int)])`
— FFHQ-64 is unlabelled and no label is invented. The file is read one image at a time
(`get` seeks), so a large corpus is streamed.

**Migration plan (F12).** (1) Now: the adapter is read-only and additive; `src/data.rs`,
`tools/export_bin.py` and every `FFHQ64B\0` file are untouched. (2) F12: the U-Net moves
to `models/unet.rs` and the diffusion trainer takes batches from
`DataLoader<FfhqImageDataset>`; the legacy `Dataset` keeps its path and behaviour (used by
`src/bin/train.rs` today) and becomes a thin adapter over this module. (3) Never: change a
`FFHQ64B\0` byte or its normalisation; `src/data.rs` stays the only implementation of the
header and the CHW layout.

### 9.2 K2 — `K2D1`

`K2GraphDataset::open(name, split, path)` reads the file with `k2::data::load` (the single
implementation of the byte format) and serves each record as: input = `Input::Features`
of the graph encoded by `k2::data::encode_graph` with the **identity** node → slot map,
flattened as `[flags 32*3 | adjacency 32*32 | mask 32]` = 1152 floats; target =
`Target::Class { class: label as usize, num_classes: 2 }`. The identity map makes the
adapter deterministic and RNG-free; the protocol's random slot map is the caller's choice
and is unchanged. The raw `k2::graph::Sample` (adjacency bitsets, source, target, distance)
stays reachable through `raw()`, so nothing is lost.

**Migration plan (F12).** (1) Now: the adapter is read-only and additive; `src/k2/data.rs`,
`src/k2/graph.rs`, `k2/*.json`, `k2/*.sha256`, `k2/PROTOCOL.md` and every `K2D1` file are
untouched, and `tests/frozen_artifacts.rs` still guards the manifest digests. The test
asserts the file bytes are identical before and after reading. (2) F12: the K2 model moves
to `models/k2/*` while the graph/data/audit/cost/manifest/json/sha256 modules stay where
they are (§3.2); `K2GraphDataset` becomes the only way the trainer sees K2 data, and the
`K2D1` reader gains an offset index so a `K2D1` file is also served without holding every
record in memory — the record is variable length (`6 + 4n` bytes), so a seek-per-record
reader needs an offset table, which is F12 work. Today the adapter holds the parsed
samples (the K2 corpora are small: 32-node graphs). (3) Never: change a `K2D1` byte, a K2
split or the K2 protocol. The adapter reads; it never writes.

## 10. Known limitations

- The epoch order is a materialised `Vec<usize>` (`8 * len` bytes of metadata per epoch).
  The item payloads are never materialised, which is what the streaming requirement is
  about; a sampler order is not a data buffer. `Sequential` still builds the vector today.
- `K2GraphDataset` holds the parsed records (see §9.2); FFHQ and `TOKD1` stream.
- No prefetch, no multi-worker loading, no shuffling across epochs without `set_epoch`.
- The fingerprint of a file-backed dataset costs one sequential read of the file at open.
- Batches of ragged token rows are not padded: `token_rows()` returns the rows as they
  are and padding is left to the model (F09/F12), so no padding convention is invented here.

## 11. Tests

`tests/data_pipeline.rs` (36 tests, CPU only):

| area | tests |
| --- | --- |
| typing | `targets_are_typed_and_validated`, `inputs_expose_one_typed_view_only`, `sample_construction_rejects_empty_input_and_bad_targets` |
| batch shapes | `batch_shapes_and_tensor_views`, `batch_rejects_ragged_and_mixed_inputs_and_bad_row_counts`, `regression_targets_stack_into_a_tensor`, `token_batch_exposes_rows_in_order` |
| sampler | `splitmix64_is_a_fixed_deterministic_stream`, `sequential_sampler_is_the_identity_order`, `seeded_shuffle_is_a_reproducible_permutation`, `a_bad_sampler_order_is_rejected` |
| batching / drop_last / cursor | `final_partial_batch_is_yielded_unless_drop_last`, `a_zero_batch_size_and_a_bad_cursor_are_rejected`, `batch_indices_follow_the_epoch_order_and_stay_aligned`, `two_loaders_with_the_same_seed_produce_identical_batches`, `resume_cursor_continues_exactly_where_it_stopped`, `switching_epoch_resets_the_cursor_and_reorders`, `iter_epoch_yields_every_batch_and_stops_at_the_end` |
| streaming bounds | `a_large_dataset_is_streamed_not_materialised` |
| label alignment / split isolation | `structured_dataset_rows_stay_aligned_through_the_loader`, `the_loader_refuses_cross_split_mixing_and_misaligned_indices`, `split_plan_partitions_disjointly_and_completely` |
| provenance | `provenance_records_identity_split_seed_epoch_and_cursor`, `provenance_text_round_trips_and_changes_with_the_cursor`, `preprocessing_config_and_split_names_are_validated`, `content_and_file_digests_are_stable_and_content_sensitive` |
| token data | `token_dataset_produces_shifted_next_token_pairs`, `token_file_round_trips_and_streams_one_record_at_a_time`, `malformed_token_files_are_rejected` |
| structured data | `structured_dataset_validates_its_rows` |
| adapters | `k2_adapter_serves_the_existing_format_without_changing_it`, `ffhq_adapter_serves_the_existing_format_without_changing_it` |
| end to end | `token_dataset_runs_through_the_dataloader`, `the_k2_and_ffhq_adapters_run_through_the_dataloader` |
| source rules | `data_layer_source_rules`, `the_dataloader_does_not_spawn_threads_or_read_the_environment` |
