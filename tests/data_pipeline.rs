//! F08 — the dataset, sampler, batch and dataloader layer.
//!
//! CPU only; no GPU is needed and none is used.

use std::cell::Cell;
use std::fs;
use std::path::PathBuf;

use ffhq_diffusion_rs::core::Error;
use ffhq_diffusion_rs::data::batch::Batch;
use ffhq_diffusion_rs::data::dataloader::{DataLoader, LoaderConfig};
use ffhq_diffusion_rs::data::dataset::{
    index_out_of_range, Dataset, DatasetIdentity, Input, Sample, Split, Target, TargetValue,
};
use ffhq_diffusion_rs::data::ffhq_adapter::FfhqImageDataset;
use ffhq_diffusion_rs::data::k2_adapters::{K2GraphDataset, K2_ENCODED_LEN, K2_NUM_CLASSES};
use ffhq_diffusion_rs::data::provenance::{
    content_digest, file_digest, DataProvenance, PreprocessConfig, SplitPlan,
};
use ffhq_diffusion_rs::data::sampler::{
    validate_order, Sampler, Sequential, Shuffled, SplitMix64,
};
use ffhq_diffusion_rs::data::structured::{StructuredDataset, StructuredRow};
use ffhq_diffusion_rs::data::token::{
    write_token_file, TokenFile, TokenSequenceDataset, TOKEN_FORMAT_VERSION, TOKEN_MAGIC,
};

// ---- helpers ----------------------------------------------------------------------

fn tmp(name: &str) -> String {
    let mut p = std::env::temp_dir();
    p.push(format!("ffhq_f08_{}_{}", std::process::id(), name));
    p.to_string_lossy().to_string()
}

fn rm(path: &str) {
    let _ = fs::remove_file(path);
}

/// A synthetic dataset of `len` rows generated on the fly: row `i` is `[i, i+1, ...]`
/// of width `dim`, its target is the class `i % num_classes`.
struct Synthetic {
    name: String,
    split: Split,
    len: usize,
    dim: usize,
    num_classes: usize,
    gets: Cell<usize>,
}

impl Synthetic {
    fn new(len: usize, dim: usize, num_classes: usize) -> Synthetic {
        Synthetic {
            name: "synthetic".to_string(),
            split: Split::Train,
            len,
            dim,
            num_classes,
            gets: Cell::new(0),
        }
    }
}

impl Dataset for Synthetic {
    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> Result<Sample, Error> {
        if index >= self.len {
            return Err(index_out_of_range(index, self.len));
        }
        self.gets.set(self.gets.get() + 1);
        let features: Vec<f32> = (0..self.dim).map(|d| (index + d) as f32).collect();
        let target = Target::class(index % self.num_classes, self.num_classes)?;
        Sample::new(index, self.split, Input::Features(features), target)
    }
    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity::new(&self.name, 1, self.len, "synthetic-digest").expect("identity")
    }
    fn split(&self) -> Split {
        self.split
    }
}

/// A dataset whose rows can be deliberately mislabelled (for the guard tests).
struct Skewed {
    split: Split,
    row_split: Split,
    row_index_offset: usize,
    len: usize,
}

impl Dataset for Skewed {
    fn len(&self) -> usize {
        self.len
    }
    fn get(&self, index: usize) -> Result<Sample, Error> {
        if index >= self.len {
            return Err(index_out_of_range(index, self.len));
        }
        Sample::new(
            index + self.row_index_offset,
            self.row_split,
            Input::Features(vec![index as f32]),
            Target::class(0, 2)?,
        )
    }
    fn identity(&self) -> DatasetIdentity {
        DatasetIdentity::new("skewed", 1, self.len, "skewed-digest").expect("identity")
    }
    fn split(&self) -> Split {
        self.split
    }
}

fn structured_rows(n: usize) -> Vec<StructuredRow> {
    (0..n)
        .map(|i| {
            StructuredRow::new(
                vec![i as f32, (i * 2) as f32],
                Target::class(i % 3, 3).expect("class"),
            )
        })
        .collect()
}

// ---- 1. Sample / Input / Target typing --------------------------------------------

#[test]
fn targets_are_typed_and_validated() {
    assert_eq!(Target::class(2, 3).expect("class").kind().name(), "classification");
    assert_eq!(Target::NextToken(vec![1, 2]).kind().name(), "next_token");
    assert_eq!(Target::Regression(vec![0.5]).kind().name(), "regression");
    assert_eq!(
        Target::Structured(vec![("y".to_string(), TargetValue::Int(1))]).kind().name(),
        "structured"
    );

    assert_eq!(Target::class(3, 3).unwrap_err().kind(), "state");
    assert_eq!(Target::class(0, 0).unwrap_err().kind(), "state");
    assert_eq!(Target::NextToken(vec![]).validate().unwrap_err().kind(), "state");
    assert_eq!(Target::Regression(vec![f32::NAN]).validate().unwrap_err().kind(), "state");
    assert_eq!(Target::Regression(vec![]).validate().unwrap_err().kind(), "state");
    let dup = Target::Structured(vec![
        ("a".to_string(), TargetValue::Int(1)),
        ("a".to_string(), TargetValue::Int(2)),
    ]);
    assert_eq!(dup.validate().unwrap_err().kind(), "state");
    let unnamed = Target::Structured(vec![(String::new(), TargetValue::Bool(true))]);
    assert_eq!(unnamed.validate().unwrap_err().kind(), "state");
    let bad_float =
        Target::Structured(vec![("x".to_string(), TargetValue::Float(f32::INFINITY))]);
    assert_eq!(bad_float.validate().unwrap_err().kind(), "state");
    let empty = Target::Structured(vec![]);
    assert_eq!(empty.validate().unwrap_err().kind(), "state");

    // lengths keep the semantics
    assert_eq!(Target::class(1, 4).expect("class").len(), 1);
    assert_eq!(Target::NextToken(vec![1, 2, 3]).len(), 3);
    assert_eq!(Target::Regression(vec![0.0, 1.0]).len(), 2);
}

#[test]
fn inputs_expose_one_typed_view_only() {
    let tok = Input::Tokens(vec![1, 2, 3]);
    let feats = Input::Features(vec![0.5, -0.5]);
    assert_eq!(tok.len(), 3);
    assert_eq!(feats.len(), 2);
    assert_eq!(tok.shape().dims(), &[3]);
    assert_eq!(feats.shape().dims(), &[2]);
    assert!(!tok.is_empty());
    assert_eq!(tok.tokens().expect("tokens"), &[1, 2, 3]);
    assert_eq!(tok.features().unwrap_err().kind(), "dtype");
    assert_eq!(feats.features().expect("features"), &[0.5, -0.5]);
    assert_eq!(feats.tokens().unwrap_err().kind(), "dtype");
}

#[test]
fn sample_construction_rejects_empty_input_and_bad_targets() {
    let ok = Sample::new(
        3,
        Split::Test,
        Input::Features(vec![1.0]),
        Target::class(0, 2).expect("class"),
    )
    .expect("sample");
    assert_eq!(ok.index, 3);
    assert_eq!(ok.split, Split::Test);
    let empty = Sample::new(0, Split::Train, Input::Features(vec![]), Target::class(0, 2).expect("c"));
    assert_eq!(empty.unwrap_err().kind(), "shape");
    let bad = Sample::new(0, Split::Train, Input::Features(vec![1.0]), Target::NextToken(vec![]));
    assert_eq!(bad.unwrap_err().kind(), "state");
}

// ---- 2. Batch shapes ---------------------------------------------------------------

#[test]
fn batch_shapes_and_tensor_views() {
    let indices = vec![0, 1, 2];
    let inputs = vec![
        Input::Features(vec![1.0, 2.0, 3.0, 4.0]),
        Input::Features(vec![5.0, 6.0, 7.0, 8.0]),
        Input::Features(vec![9.0, 10.0, 11.0, 12.0]),
    ];
    let targets = vec![
        Target::class(0, 3).expect("c"),
        Target::class(2, 3).expect("c"),
        Target::class(1, 3).expect("c"),
    ];
    let batch =
        Batch::new(Split::Train, 0, 0, indices.clone(), inputs, targets).expect("batch");
    assert_eq!(batch.rows, 3);
    assert_eq!(batch.input_shape().expect("shape").dims(), &[4]);

    let dense = batch.dense_inputs().expect("dense");
    assert_eq!(dense.shape().dims(), &[3, 4]);
    assert_eq!(dense.numel(), 12);
    assert_eq!(
        dense.host_data().expect("host"),
        &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
    );
    assert_eq!(batch.labels().expect("labels"), vec![0, 2, 1]);
    assert_eq!(batch.class_space(), Some(3));
    assert_eq!(batch.token_rows().unwrap_err().kind(), "dtype");
    assert_eq!(batch.regression_targets().unwrap_err().kind(), "state");
}

#[test]
fn batch_rejects_ragged_and_mixed_inputs_and_bad_row_counts() {
    let ragged = Batch::new(
        Split::Train,
        0,
        0,
        vec![0, 1],
        vec![Input::Features(vec![1.0, 2.0]), Input::Features(vec![1.0])],
        vec![Target::class(0, 2).expect("c"), Target::class(1, 2).expect("c")],
    )
    .expect("batch");
    assert_eq!(ragged.input_shape().unwrap_err().kind(), "shape");
    assert_eq!(ragged.dense_inputs().unwrap_err().kind(), "shape");

    let mixed = Batch::new(
        Split::Train,
        0,
        0,
        vec![0, 1],
        vec![Input::Features(vec![1.0]), Input::Tokens(vec![1])],
        vec![Target::class(0, 2).expect("c"), Target::class(1, 2).expect("c")],
    )
    .expect("batch");
    assert_eq!(mixed.input_shape().unwrap_err().kind(), "shape");

    let short = Batch::new(
        Split::Train,
        0,
        0,
        vec![0, 1],
        vec![Input::Features(vec![1.0])],
        vec![Target::class(0, 2).expect("c"), Target::class(1, 2).expect("c")],
    );
    assert_eq!(short.unwrap_err().kind(), "shape");

    let no_targets = Batch::new(
        Split::Train,
        0,
        0,
        vec![0],
        vec![Input::Features(vec![1.0])],
        vec![],
    );
    assert_eq!(no_targets.unwrap_err().kind(), "shape");

    let empty = Batch::new(Split::Train, 0, 0, vec![], vec![], vec![]);
    assert_eq!(empty.unwrap_err().kind(), "shape");

    let bad_target = Batch::new(
        Split::Train,
        0,
        0,
        vec![0],
        vec![Input::Features(vec![1.0])],
        vec![Target::NextToken(vec![])],
    );
    assert_eq!(bad_target.unwrap_err().kind(), "state");
}

#[test]
fn regression_targets_stack_into_a_tensor() {
    let batch = Batch::new(
        Split::Validation,
        2,
        1,
        vec![4, 5],
        vec![Input::Features(vec![0.0]), Input::Features(vec![1.0])],
        vec![
            Target::Regression(vec![1.5, -2.5]),
            Target::Regression(vec![0.25, 0.75]),
        ],
    )
    .expect("batch");
    let t = batch.regression_targets().expect("targets");
    assert_eq!(t.shape().dims(), &[2, 2]);
    assert_eq!(t.host_data().expect("host"), &[1.5, -2.5, 0.25, 0.75]);
    assert_eq!(batch.labels().unwrap_err().kind(), "state");
    assert_eq!(batch.epoch, 2);
    assert_eq!(batch.batch_index, 1);
    assert_eq!(batch.split, Split::Validation);
}

#[test]
fn token_batch_exposes_rows_in_order() {
    let batch = Batch::new(
        Split::Train,
        0,
        0,
        vec![7, 9],
        vec![Input::Tokens(vec![1, 2, 3]), Input::Tokens(vec![4, 5, 6])],
        vec![
            Target::NextToken(vec![2, 3]),
            Target::NextToken(vec![5, 6]),
        ],
    )
    .expect("batch");
    let rows = batch.token_rows().expect("rows");
    assert_eq!(rows[0], &[1, 2, 3]);
    assert_eq!(rows[1], &[4, 5, 6]);
    assert_eq!(batch.dense_inputs().unwrap_err().kind(), "dtype");
}

// ---- 3. Samplers ------------------------------------------------------------------

#[test]
fn splitmix64_is_a_fixed_deterministic_stream() {
    let mut a = SplitMix64::new(42);
    let mut b = SplitMix64::new(42);
    for _ in 0..8 {
        assert_eq!(a.next_u64(), b.next_u64());
    }
    // the first output of splitmix64(0) is a published constant
    let mut z = SplitMix64::new(0);
    assert_eq!(z.next_u64(), 0xE220A8397B1DCDAF);
    // `below` stays in range and covers it
    let mut r = SplitMix64::new(7);
    let mut seen = vec![false; 5];
    for _ in 0..500 {
        let v = r.below(5);
        assert!(v < 5);
        seen[v] = true;
    }
    assert!(seen.iter().all(|s| *s), "below(5) never produced every value");
    assert_eq!(r.below(1), 0);
    assert_eq!(r.below(0), 0);
}

#[test]
fn sequential_sampler_is_the_identity_order() {
    let s = Sequential::new();
    assert_eq!(s.order(5, 0).expect("order"), vec![0, 1, 2, 3, 4]);
    assert_eq!(s.order(5, 99).expect("order"), vec![0, 1, 2, 3, 4]);
    assert_eq!(s.order(0, 0).expect("order"), Vec::<usize>::new());
    assert_eq!(s.name(), "sequential");
    assert_eq!(s.seed(), 0);
}

#[test]
fn seeded_shuffle_is_a_reproducible_permutation() {
    let s = Shuffled::new(1234);
    let a = s.order(20, 0).expect("order");
    let b = Shuffled::new(1234).order(20, 0).expect("order");
    assert_eq!(a, b, "the same seed and epoch must give the same order");
    let mut sorted = a.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..20).collect::<Vec<_>>(), "the order must be a permutation");
    assert_ne!(a, (0..20).collect::<Vec<_>>(), "the shuffle must actually shuffle");

    let other_seed = Shuffled::new(1235).order(20, 0).expect("order");
    assert_ne!(a, other_seed, "a different seed must give a different order");
    let other_epoch = s.order(20, 1).expect("order");
    assert_ne!(a, other_epoch, "a different epoch must give a different order");

    // the order of an epoch is a pure function of (seed, epoch): it does not depend on
    // the epochs visited before it
    let _ = s.order(20, 7).expect("order");
    assert_eq!(s.order(20, 0).expect("order"), a);
    assert_eq!(s.seed(), 1234);
    assert_eq!(s.name(), "shuffled");

    // the same seed shuffles two different lengths consistently
    let small = s.order(3, 0).expect("order");
    let mut sorted = small.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, vec![0, 1, 2]);
}

#[test]
fn a_bad_sampler_order_is_rejected() {
    assert!(validate_order(&[0, 1, 2], 3).is_ok());
    assert_eq!(validate_order(&[0, 1], 3).unwrap_err().kind(), "state");
    assert_eq!(validate_order(&[0, 0, 1], 3).unwrap_err().kind(), "state");
    assert_eq!(validate_order(&[0, 1, 3], 3).unwrap_err().kind(), "state");
    assert!(validate_order(&[], 0).is_ok());
}

// ---- 4. DataLoader batching --------------------------------------------------------

#[test]
fn final_partial_batch_is_yielded_unless_drop_last() {
    let ds = Synthetic::new(10, 3, 2);
    let cfg = LoaderConfig::new(4).expect("config");
    let mut loader = DataLoader::new(&ds, Box::new(Sequential::new()), cfg).expect("loader");
    assert_eq!(loader.batches_per_epoch(), 3);
    let mut sizes = Vec::new();
    while let Some(b) = loader.next_batch().expect("batch") {
        sizes.push(b.rows);
    }
    assert_eq!(sizes, vec![4, 4, 2], "the final partial batch must be yielded");
    assert_eq!(loader.batches_remaining(), 0);
    assert!(loader.next_batch().expect("end").is_none());

    let ds = Synthetic::new(10, 3, 2);
    let cfg = LoaderConfig::new(4).expect("config").with_drop_last(true);
    let mut loader = DataLoader::new(&ds, Box::new(Sequential::new()), cfg).expect("loader");
    assert_eq!(loader.batches_per_epoch(), 2);
    let mut sizes = Vec::new();
    while let Some(b) = loader.next_batch().expect("batch") {
        sizes.push(b.rows);
    }
    assert_eq!(sizes, vec![4, 4], "drop_last must drop the partial batch");

    // an exact multiple is unaffected by drop_last
    let ds = Synthetic::new(8, 2, 2);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(4).expect("config").with_drop_last(true),
    )
    .expect("loader");
    assert_eq!(loader.batches_per_epoch(), 2);
    assert_eq!(loader.next_batch().expect("b").expect("some").rows, 4);
    assert_eq!(loader.next_batch().expect("b").expect("some").rows, 4);
    assert!(loader.next_batch().expect("b").is_none());
}

#[test]
fn a_zero_batch_size_and_a_bad_cursor_are_rejected() {
    let ds = Synthetic::new(4, 1, 2);
    assert_eq!(LoaderConfig::new(0).unwrap_err().kind(), "shape");
    let cfg = LoaderConfig::new(2).expect("config").with_cursor(5);
    let bad = DataLoader::new(&ds, Box::new(Sequential::new()), cfg);
    assert_eq!(bad.err().expect("cursor must be rejected").kind(), "shape");
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    assert_eq!(loader.seek(5).unwrap_err().kind(), "shape");
    assert_eq!(loader.cursor(), 0);
}

#[test]
fn batch_indices_follow_the_epoch_order_and_stay_aligned() {
    let ds = Synthetic::new(10, 2, 5);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(99)),
        LoaderConfig::new(3).expect("config"),
    )
    .expect("loader");
    let order = loader.order().to_vec();
    let mut seen: Vec<usize> = Vec::new();
    let mut batch_index = 0;
    while let Some(b) = loader.next_batch().expect("batch") {
        assert_eq!(b.batch_index, batch_index);
        assert_eq!(b.rows, b.indices.len());
        assert_eq!(b.rows, b.inputs.len());
        assert_eq!(b.rows, b.targets.len());
        for (row, &idx) in b.indices.iter().enumerate() {
            // the row's feature and label are the ones of that dataset index
            let f = b.inputs[row].features().expect("features");
            assert_eq!(f, &[(idx) as f32, (idx + 1) as f32]);
            match &b.targets[row] {
                Target::Class { class, num_classes } => {
                    assert_eq!(*class, idx % 5);
                    assert_eq!(*num_classes, 5);
                }
                other => panic!("unexpected target {}", other.kind().name()),
            }
            assert_eq!(idx, order[seen.len()]);
            seen.push(idx);
        }
        batch_index += 1;
    }
    assert_eq!(batch_index, 4, "10 items in batches of 3 = 4 batches");
    let mut sorted = seen.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..10).collect::<Vec<_>>(), "every index exactly once");
}

#[test]
fn two_loaders_with_the_same_seed_produce_identical_batches() {
    let ds = Synthetic::new(11, 2, 3);
    let run = || -> Vec<Vec<usize>> {
        let mut loader = DataLoader::new(
            &ds,
            Box::new(Shuffled::new(2024)),
            LoaderConfig::new(4).expect("config"),
        )
        .expect("loader");
        let mut out = Vec::new();
        while let Some(b) = loader.next_batch().expect("batch") {
            out.push(b.indices.clone());
        }
        out
    };
    assert_eq!(run(), run());

    // a different seed must change the order
    let mut other = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(2025)),
        LoaderConfig::new(4).expect("config"),
    )
    .expect("loader");
    let first = other.next_batch().expect("b").expect("some").indices.clone();
    assert_ne!(first, run()[0]);
}

#[test]
fn resume_cursor_continues_exactly_where_it_stopped() {
    let ds = Synthetic::new(13, 2, 3);
    let cfg = LoaderConfig::new(4).expect("config");
    let mut full = DataLoader::new(&ds, Box::new(Shuffled::new(5)), cfg).expect("loader");
    let mut all: Vec<Vec<usize>> = Vec::new();
    while let Some(b) = full.next_batch().expect("batch") {
        all.push(b.indices.clone());
    }
    assert_eq!(all.len(), 4);

    // stop after two batches, remember the cursor, resume in a fresh loader
    let mut first = DataLoader::new(&ds, Box::new(Shuffled::new(5)), cfg).expect("loader");
    let _ = first.next_batch().expect("b").expect("some");
    let _ = first.next_batch().expect("b").expect("some");
    let cursor = first.cursor();
    assert_eq!(cursor, 8);
    assert_eq!(first.batch_index(), 2);
    let prov = first.provenance().expect("provenance");
    assert_eq!(prov.cursor, 8);
    assert_eq!(prov.epoch, 0);
    assert_eq!(prov.sampler_seed, 5);

    let resume_cfg = LoaderConfig::new(4).expect("config").with_cursor(cursor);
    let mut resumed =
        DataLoader::new(&ds, Box::new(Shuffled::new(5)), resume_cfg).expect("loader");
    assert_eq!(resumed.cursor(), 8);
    assert_eq!(resumed.batch_index(), 2);
    assert_eq!(resumed.batches_remaining(), 2);
    let mut rest: Vec<Vec<usize>> = Vec::new();
    while let Some(b) = resumed.next_batch().expect("batch") {
        rest.push(b.indices.clone());
    }
    assert_eq!(rest, all[2..].to_vec(), "the resumed run must continue the same epoch");
    assert_eq!(rest[0], all[2]);

    // seeking backwards replays the same batches
    let mut again = DataLoader::new(&ds, Box::new(Shuffled::new(5)), cfg).expect("loader");
    again.seek(8).expect("seek");
    assert_eq!(again.next_batch().expect("b").expect("some").indices, all[2]);
}

#[test]
fn switching_epoch_resets_the_cursor_and_reorders() {
    let ds = Synthetic::new(9, 1, 3);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(11)),
        LoaderConfig::new(3).expect("config"),
    )
    .expect("loader");
    let epoch0 = loader.order().to_vec();
    let _ = loader.next_batch().expect("b").expect("some");
    assert_eq!(loader.cursor(), 3);
    loader.set_epoch(1).expect("epoch");
    assert_eq!(loader.epoch(), 1);
    assert_eq!(loader.cursor(), 0);
    assert_eq!(loader.batch_index(), 0);
    let epoch1 = loader.order().to_vec();
    assert_ne!(epoch0, epoch1, "a new epoch must use a new permutation");
    let mut sorted = epoch1.clone();
    sorted.sort_unstable();
    assert_eq!(sorted, (0..9).collect::<Vec<_>>());
}

#[test]
fn iter_epoch_yields_every_batch_and_stops_at_the_end() {
    let ds = Synthetic::new(7, 1, 2);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(3).expect("config"),
    )
    .expect("loader");
    let batches: Vec<Batch> = loader
        .iter_epoch()
        .collect::<Result<Vec<Batch>, Error>>()
        .expect("batches");
    assert_eq!(batches.len(), 3);
    assert_eq!(batches.iter().map(|b| b.rows).collect::<Vec<_>>(), vec![3, 3, 1]);
    assert!(loader.next_batch().expect("end").is_none());
}

// ---- 5. Streaming bounds -----------------------------------------------------------

#[test]
fn a_large_dataset_is_streamed_not_materialised() {
    // 1_000_000 rows that exist only as a formula: nothing is stored.
    let ds = Synthetic::new(1_000_000, 4, 10);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(1)),
        LoaderConfig::new(8).expect("config"),
    )
    .expect("loader");
    assert_eq!(loader.order().len(), 1_000_000);

    let batch = loader.next_batch().expect("batch").expect("some");
    assert_eq!(batch.rows, 8);
    assert_eq!(ds.gets.get(), 8, "one batch must fetch exactly batch_size items");
    // the dataset stores no rows at all (only its four scalars), so nothing but the
    // current batch can be in memory: the 1_000_000 rows are never materialised

    let _ = loader.next_batch().expect("batch").expect("some");
    assert_eq!(ds.gets.get(), 16, "two batches fetch 16 items, never the whole dataset");
}

// ---- 6. Label alignment ------------------------------------------------------------

#[test]
fn structured_dataset_rows_stay_aligned_through_the_loader() {
    let ds = StructuredDataset::new("struct", Split::Train, structured_rows(7)).expect("ds");
    assert_eq!(ds.dim(), 2);
    assert_eq!(ds.len(), 7);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(3).expect("config"),
    )
    .expect("loader");
    let mut count = 0;
    while let Some(b) = loader.next_batch().expect("batch") {
        let dense = b.dense_inputs().expect("dense");
        assert_eq!(dense.shape().dims(), &[b.rows, 2]);
        let data = dense.host_data().expect("host");
        for row in 0..b.rows {
            let idx = b.indices[row];
            assert_eq!(data[row * 2], idx as f32);
            assert_eq!(data[row * 2 + 1], (idx * 2) as f32);
            assert_eq!(b.labels().expect("labels")[row], idx % 3);
            count += 1;
        }
    }
    assert_eq!(count, 7);
}

#[test]
fn the_loader_refuses_cross_split_mixing_and_misaligned_indices() {
    // a Train dataset whose row 1 claims to be Validation
    let ds = Skewed { split: Split::Train, row_split: Split::Validation, row_index_offset: 0, len: 2 };
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    let err = loader.next_batch().unwrap_err();
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("cross-split mixing"), "{}", err.message());

    // a Train dataset whose rows report the wrong index
    let ds = Skewed { split: Split::Train, row_split: Split::Train, row_index_offset: 1, len: 2 };
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    let err = loader.next_batch().unwrap_err();
    assert_eq!(err.kind(), "state");
    assert!(err.message().contains("requested index"), "{}", err.message());

    // the honest version works
    let ds = Skewed { split: Split::Test, row_split: Split::Test, row_index_offset: 0, len: 2 };
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    assert_eq!(loader.next_batch().expect("b").expect("some").rows, 2);
}

#[test]
fn split_plan_partitions_disjointly_and_completely() {
    let plan = SplitPlan::new(100, 70, 15, 15, 3).expect("plan");
    plan.verify().expect("verify");
    assert_eq!(plan.items(), 100);
    assert_eq!(plan.count(Split::Train), 70);
    assert_eq!(plan.count(Split::Validation), 15);
    assert_eq!(plan.count(Split::Test), 15);

    let mut all: Vec<usize> = Vec::new();
    all.extend(plan.indices(Split::Train));
    all.extend(plan.indices(Split::Validation));
    all.extend(plan.indices(Split::Test));
    all.sort_unstable();
    assert_eq!(all, (0..100).collect::<Vec<_>>(), "every index in exactly one split");

    // the sets are pairwise disjoint
    let train: std::collections::HashSet<usize> = plan.indices(Split::Train).into_iter().collect();
    for i in plan.indices(Split::Validation) {
        assert!(!train.contains(&i), "index {i} is in both train and validation");
    }
    for i in plan.indices(Split::Test) {
        assert!(!train.contains(&i), "index {i} is in both train and test");
    }
    // split_of agrees with indices()
    for i in 0..100 {
        let s = plan.split_of(i).expect("split");
        assert!(plan.indices(s).contains(&i));
    }
    assert_eq!(plan.split_of(100).unwrap_err().kind(), "shape");

    // the plan is a pure function of its arguments
    let same = SplitPlan::new(100, 70, 15, 15, 3).expect("plan");
    assert_eq!(plan.fingerprint(), same.fingerprint());
    let other = SplitPlan::new(100, 70, 15, 15, 4).expect("plan");
    assert_ne!(plan.fingerprint(), other.fingerprint());

    // counts must add up
    assert_eq!(SplitPlan::new(10, 5, 5, 5, 0).unwrap_err().kind(), "shape");
    // degenerate plans are still valid
    let all_train = SplitPlan::new(4, 4, 0, 0, 0).expect("plan");
    all_train.verify().expect("verify");
    assert_eq!(all_train.count(Split::Train), 4);
}

// ---- 7. Provenance ------------------------------------------------------------------

#[test]
fn provenance_records_identity_split_seed_epoch_and_cursor() {
    let ds = Synthetic::new(10, 2, 2);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(777)),
        LoaderConfig::new(4).expect("config").with_epoch(3),
    )
    .expect("loader");
    let _ = loader.next_batch().expect("b").expect("some");
    let prov = loader.provenance().expect("provenance");
    assert_eq!(prov.dataset.name, "synthetic");
    assert_eq!(prov.dataset.items, 10);
    assert_eq!(prov.dataset.fingerprint, "synthetic-digest");
    assert_eq!(prov.dataset.format_version, 1);
    assert_eq!(prov.split, Split::Train);
    assert_eq!(prov.sampler, "shuffled");
    assert_eq!(prov.sampler_seed, 777);
    assert_eq!(prov.epoch, 3);
    assert_eq!(prov.cursor, 4);
    assert_eq!(prov.preprocessing.name, "identity");
    assert_eq!(prov.generator_version, "none");
    assert_eq!(prov.split_manifest, "none");
}

#[test]
fn provenance_text_round_trips_and_changes_with_the_cursor() {
    let ds = Synthetic::new(10, 2, 2);
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(777)),
        LoaderConfig::new(4).expect("config"),
    )
    .expect("loader");
    let before = loader.provenance().expect("provenance");
    let text = before.to_text();
    let parsed = DataProvenance::from_text(&text).expect("parse");
    assert_eq!(parsed, before);
    assert_eq!(parsed.to_text(), text, "the text form must be canonical");
    assert_eq!(parsed.fingerprint(), before.fingerprint());

    let _ = loader.next_batch().expect("b").expect("some");
    let after = loader.provenance().expect("provenance");
    assert_eq!(after.cursor, 4);
    assert_ne!(after.fingerprint(), before.fingerprint(), "the cursor is part of the record");

    // a malformed record is rejected
    assert_eq!(
        DataProvenance::from_text("dataset_name=x\n").unwrap_err().kind(),
        "format"
    );
    let unknown = format!("{text}extra_key=1\n");
    assert_eq!(DataProvenance::from_text(&unknown).unwrap_err().kind(), "format");
    let duplicate = format!("{text}cursor=9\n");
    assert_eq!(DataProvenance::from_text(&duplicate).unwrap_err().kind(), "format");
    let missing = text.replace("split=train\n", "");
    assert_eq!(DataProvenance::from_text(&missing).unwrap_err().kind(), "format");
    let bad_number = text.replace("cursor=0\n", "cursor=abc\n");
    assert_eq!(DataProvenance::from_text(&bad_number).unwrap_err().kind(), "format");
    let bad_split = text.replace("split=train\n", "split=dev\n");
    assert_eq!(DataProvenance::from_text(&bad_split).unwrap_err().kind(), "format");
    let too_big = text.replace("preprocess_version=1\n", "preprocess_version=9999999999999\n");
    assert_eq!(DataProvenance::from_text(&too_big).unwrap_err().kind(), "format");
}

#[test]
fn preprocessing_config_and_split_names_are_validated() {
    let p = PreprocessConfig::new("token_ids", 2).expect("config");
    assert_eq!(p.name, "token_ids");
    assert_eq!(p.version, 2);
    assert_eq!(PreprocessConfig::new("", 1).unwrap_err().kind(), "state");
    assert_eq!(PreprocessConfig::new("a=b", 1).unwrap_err().kind(), "state");
    assert_eq!(PreprocessConfig::new("a\nb", 1).unwrap_err().kind(), "state");
    assert_eq!(PreprocessConfig::identity().name, "identity");

    for s in [Split::Train, Split::Validation, Split::Test] {
        assert_eq!(Split::parse(s.name()).expect("split"), s);
    }
    assert_eq!(Split::parse("dev").unwrap_err().kind(), "format");
}

#[test]
fn content_and_file_digests_are_stable_and_content_sensitive() {
    let d1 = content_digest(b"hello");
    let d2 = content_digest(b"hello");
    assert_eq!(d1, d2);
    assert_eq!(d1.len(), 64, "a hex sha256 digest");
    assert_ne!(d1, content_digest(b"hellp"));
    assert_ne!(d1, content_digest(b"hello "));

    let path = tmp("digest.bin");
    fs::write(&path, b"hello").expect("write");
    assert_eq!(file_digest(&path).expect("digest"), d1, "file and buffer digests agree");
    fs::write(&path, b"hellp").expect("write");
    assert_eq!(file_digest(&path).expect("digest"), content_digest(b"hellp"));
    rm(&path);
    assert_eq!(file_digest(&path).unwrap_err().kind(), "io");
}

// ---- 8. Token sequences (memory and TOKD1 file) -------------------------------------

#[test]
fn token_dataset_produces_shifted_next_token_pairs() {
    let seqs = vec![vec![10, 11, 12, 13], vec![20, 21], vec![30, 31, 32]];
    let ds = TokenSequenceDataset::from_sequences("toks", Split::Train, seqs.clone())
        .expect("dataset");
    assert_eq!(ds.len(), 3);
    let s0 = ds.get(0).expect("sample");
    assert_eq!(s0.input.tokens().expect("tokens"), &[10, 11, 12]);
    match &s0.target {
        Target::NextToken(t) => assert_eq!(t, &[11, 12, 13]),
        other => panic!("unexpected target {}", other.kind().name()),
    }
    let s1 = ds.get(1).expect("sample");
    assert_eq!(s1.input.tokens().expect("tokens"), &[20]);
    match &s1.target {
        Target::NextToken(t) => assert_eq!(t, &[21]),
        other => panic!("unexpected target {}", other.kind().name()),
    }
    assert_eq!(s0.index, 0);
    assert_eq!(s0.split, Split::Train);
    assert_eq!(ds.sequence(2).expect("sequence"), vec![30, 31, 32]);
    assert_eq!(ds.get(3).unwrap_err().kind(), "shape");
    assert_eq!(ds.identity().name, "toks");
    assert_eq!(ds.identity().items, 3);
    assert_eq!(ds.identity().format_version, TOKEN_FORMAT_VERSION);
    assert_eq!(ds.preprocessing().name, "token_ids");
    assert_eq!(ds.generator_version(), "tokd1/v1");

    // a one-token sequence cannot form a next-token example
    let bad = TokenSequenceDataset::from_sequences("toks", Split::Train, vec![vec![1]]);
    assert_eq!(bad.unwrap_err().kind(), "format");
    let empty = TokenSequenceDataset::from_sequences("toks", Split::Train, vec![]);
    assert_eq!(empty.unwrap_err().kind(), "shape");
}

#[test]
fn token_file_round_trips_and_streams_one_record_at_a_time() {
    let seqs = vec![vec![1, 2, 3], vec![4, 5], vec![6, 7, 8, 9]];
    let path = tmp("tokens.tokd");
    write_token_file(&path, &seqs, 4).expect("write");

    let file = TokenFile::open(&path).expect("open");
    assert_eq!(file.count(), 3);
    assert_eq!(file.max_len(), 4);
    assert_eq!(file.read_record(0).expect("rec"), vec![1, 2, 3]);
    assert_eq!(file.read_record(1).expect("rec"), vec![4, 5]);
    assert_eq!(file.read_record(2).expect("rec"), vec![6, 7, 8, 9]);
    assert_eq!(file.read_record(3).unwrap_err().kind(), "shape");

    let ds = TokenSequenceDataset::open_file("toks", Split::Validation, &path).expect("dataset");
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.split(), Split::Validation);
    let s2 = ds.get(2).expect("sample");
    assert_eq!(s2.input.tokens().expect("tokens"), &[6, 7, 8]);
    match &s2.target {
        Target::NextToken(t) => assert_eq!(t, &[7, 8, 9]),
        other => panic!("unexpected target {}", other.kind().name()),
    }
    assert_eq!(ds.identity().fingerprint, file_digest(&path).expect("digest"));

    // the in-memory dataset yields the same samples as the file dataset
    let mem = TokenSequenceDataset::from_sequences("toks", Split::Validation, seqs).expect("ds");
    for i in 0..3 {
        let a = mem.get(i).expect("a");
        let b = ds.get(i).expect("b");
        assert_eq!(a.input, b.input, "sample {i} input differs between memory and file");
        assert_eq!(a.target, b.target, "sample {i} target differs between memory and file");
    }
    rm(&path);
}

#[test]
fn malformed_token_files_are_rejected() {
    let path = tmp("bad.tokd");
    let seqs = vec![vec![1, 2, 3], vec![4, 5, 6]];

    // bad magic
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[0] = b'X';
    fs::write(&path, &bytes).expect("write");
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "format");

    // wrong version
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[8..12].copy_from_slice(&2u32.to_le_bytes());
    fs::write(&path, &bytes).expect("write");
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "format");

    // zero count
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[12..16].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&path, &bytes).expect("write");
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "format");

    // a truncated file
    write_token_file(&path, &seqs, 3).expect("write");
    let bytes = fs::read(&path).expect("read");
    fs::write(&path, &bytes[..bytes.len() - 4]).expect("write");
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "format");

    // a record whose length exceeds max_len
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[24..28].copy_from_slice(&9u32.to_le_bytes());
    fs::write(&path, &bytes).expect("write");
    let file = TokenFile::open(&path).expect("open");
    assert_eq!(file.read_record(0).unwrap_err().kind(), "format");

    // a record whose length is zero
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[24..28].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&path, &bytes).expect("write");
    let file = TokenFile::open(&path).expect("open");
    assert_eq!(file.read_record(0).unwrap_err().kind(), "format");

    // a bad max_len in the header
    write_token_file(&path, &seqs, 3).expect("write");
    let mut bytes = fs::read(&path).expect("read");
    bytes[16..20].copy_from_slice(&0u32.to_le_bytes());
    fs::write(&path, &bytes).expect("write");
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "format");

    // the magic is exactly the documented bytes
    write_token_file(&path, &seqs, 3).expect("write");
    let bytes = fs::read(&path).expect("read");
    assert_eq!(&bytes[0..8], TOKEN_MAGIC);
    assert_eq!(bytes.len(), 24 + 2 * (4 + 4 * 3));

    // writing an over-long sequence or a bad max_len is refused
    assert_eq!(write_token_file(&path, &seqs, 2).unwrap_err().kind(), "shape");
    assert_eq!(write_token_file(&path, &seqs, 0).unwrap_err().kind(), "shape");
    assert_eq!(write_token_file(&path, &[], 3).unwrap_err().kind(), "shape");
    assert_eq!(
        write_token_file(&path, &[vec![1], vec![]], 3).unwrap_err().kind(),
        "shape"
    );

    // a missing file
    rm(&path);
    assert_eq!(TokenFile::open(&path).unwrap_err().kind(), "io");
}

// ---- 9. Structured dataset ----------------------------------------------------------

#[test]
fn structured_dataset_validates_its_rows() {
    let ds = StructuredDataset::new("struct", Split::Train, structured_rows(4)).expect("ds");
    assert_eq!(ds.len(), 4);
    assert_eq!(ds.dim(), 2);
    assert_eq!(ds.row(2).expect("row").features, vec![2.0, 4.0]);
    assert_eq!(ds.row(9).unwrap_err().kind(), "shape");
    assert_eq!(ds.get(9).unwrap_err().kind(), "shape");
    assert_eq!(ds.preprocessing().name, "dense_features");

    assert_eq!(
        StructuredDataset::new("s", Split::Train, vec![]).unwrap_err().kind(),
        "shape"
    );
    assert_eq!(
        StructuredDataset::new("s", Split::Train, vec![StructuredRow::new(vec![], Target::class(0, 2).expect("c"))])
            .unwrap_err()
            .kind(),
        "shape"
    );
    assert_eq!(
        StructuredDataset::new(
            "s",
            Split::Train,
            vec![
                StructuredRow::new(vec![1.0, 2.0], Target::class(0, 2).expect("c")),
                StructuredRow::new(vec![1.0], Target::class(0, 2).expect("c")),
            ]
        )
        .unwrap_err()
        .kind(),
        "shape"
    );
    assert_eq!(
        StructuredDataset::new(
            "s",
            Split::Train,
            vec![StructuredRow::new(vec![f32::NAN], Target::class(0, 2).expect("c"))]
        )
        .unwrap_err()
        .kind(),
        "format"
    );
    assert_eq!(
        StructuredDataset::new(
            "s",
            Split::Train,
            vec![StructuredRow::new(vec![1.0], Target::NextToken(vec![]))]
        )
        .unwrap_err()
        .kind(),
        "state"
    );
    // a structured-label target is accepted and keeps its field names
    let named = StructuredDataset::new(
        "s",
        Split::Test,
        vec![StructuredRow::new(
            vec![1.0],
            Target::Structured(vec![("grade".to_string(), TargetValue::Int(3))]),
        )],
    )
    .expect("ds");
    match &named.get(0).expect("sample").target {
        Target::Structured(f) => assert_eq!(f[0].0, "grade"),
        other => panic!("unexpected target {}", other.kind().name()),
    }
    // and a regression target is accepted too
    let reg = StructuredDataset::new(
        "s",
        Split::Train,
        vec![StructuredRow::new(vec![1.0], Target::Regression(vec![0.5]))],
    )
    .expect("ds");
    assert_eq!(reg.get(0).expect("sample").target.kind().name(), "regression");
}

// ---- 10. The two existing-format adapters -------------------------------------------

fn k2_samples() -> Vec<ffhq_diffusion_rs::k2::graph::Sample> {
    use ffhq_diffusion_rs::k2::graph::Sample as K2;
    // 3 nodes: 0 -> 1 -> 2 (positive, distance 2) and an unreachable negative
    let positive = K2 {
        n: 3,
        adj: vec![0b010, 0b100, 0],
        src: 0,
        dst: 2,
        label: true,
        dist: Some(2),
    };
    let negative = K2 {
        n: 3,
        adj: vec![0b010, 0, 0],
        src: 0,
        dst: 2,
        label: false,
        dist: None,
    };
    let single = K2 { n: 1, adj: vec![0], src: 0, dst: 0, label: false, dist: None };
    vec![positive, negative, single]
}

#[test]
fn k2_adapter_serves_the_existing_format_without_changing_it() {
    let path = tmp("k2.k2d");
    let samples = k2_samples();
    ffhq_diffusion_rs::k2::data::save(&path, &samples).expect("save");
    let before = fs::read(&path).expect("read");

    let ds = K2GraphDataset::open("k2", Split::Test, &path).expect("dataset");
    assert_eq!(ds.len(), 3);
    assert_eq!(ds.split(), Split::Test);
    assert_eq!(ds.identity().name, "k2");
    assert_eq!(ds.identity().items, 3);
    assert_eq!(ds.preprocessing().name, "k2_identity_slot_map");

    // the raw record is unchanged
    assert_eq!(ds.raw(0).expect("raw").n, 3);
    assert_eq!(ds.raw(0).expect("raw").dist, Some(2));
    assert_eq!(ds.raw(1).expect("raw").label, false);
    assert_eq!(ds.raw(9).unwrap_err().kind(), "shape");

    // the encoded features equal the existing encoder with the identity slot map
    for i in 0..3 {
        let s = ds.get(i).expect("sample");
        assert_eq!(s.index, i);
        assert_eq!(s.split, Split::Test);
        let f = s.input.features().expect("features");
        assert_eq!(f.len(), K2_ENCODED_LEN);
        let map: Vec<u32> = (0..samples[i].n as u32).collect();
        let g = ffhq_diffusion_rs::k2::data::encode_graph(&samples[i], &map).expect("encode");
        assert_eq!(&f[..g.flags.len()], &g.flags[..]);
        assert_eq!(&f[g.flags.len()..g.flags.len() + g.adj.len()], &g.adj[..]);
        let mask: Vec<f32> = g.mask.iter().map(|m| *m as f32).collect();
        assert_eq!(&f[g.flags.len() + g.adj.len()..], &mask[..]);
        match &s.target {
            Target::Class { class, num_classes } => {
                assert_eq!(*class, samples[i].label as usize);
                assert_eq!(*num_classes, K2_NUM_CLASSES);
            }
            other => panic!("unexpected target {}", other.kind().name()),
        }
    }

    // reading did not change a byte of the K2 file
    let after = fs::read(&path).expect("read");
    assert_eq!(before, after, "the K2 adapter must not modify the K2D1 file");

    // the in-memory constructor is the same data with a different digest
    let mem = K2GraphDataset::from_samples("k2", Split::Test, k2_samples()).expect("ds");
    assert_eq!(mem.len(), 3);
    assert_eq!(mem.get(0).expect("s").input, ds.get(0).expect("s").input);

    // a missing / non-K2 file is an error, not a panic
    assert_eq!(K2GraphDataset::open("k2", Split::Test, "/nonexistent/none.k2d").unwrap_err().kind(), "format");
    let junk = tmp("junk.k2d");
    fs::write(&junk, b"not a k2 file at all").expect("write");
    assert_eq!(K2GraphDataset::open("k2", Split::Test, &junk).unwrap_err().kind(), "format");
    rm(&junk);
    rm(&path);
}

fn write_ffhq(path: &str, count: usize, h: usize, w: usize, c: usize) -> Vec<u8> {
    let mut buf: Vec<u8> = Vec::new();
    buf.extend_from_slice(b"FFHQ64B\0");
    buf.extend_from_slice(&1u32.to_le_bytes());
    buf.extend_from_slice(&(count as u32).to_le_bytes());
    buf.extend_from_slice(&(h as u32).to_le_bytes());
    buf.extend_from_slice(&(w as u32).to_le_bytes());
    buf.extend_from_slice(&(c as u32).to_le_bytes());
    for i in 0..count * h * w * c {
        buf.push((i % 256) as u8);
    }
    fs::write(path, &buf).expect("write");
    buf
}

#[test]
fn ffhq_adapter_serves_the_existing_format_without_changing_it() {
    let path = tmp("ffhq.bin");
    let bytes = write_ffhq(&path, 2, 1, 1, 3);

    let ds = FfhqImageDataset::open("ffhq", Split::Train, &path).expect("dataset");
    assert_eq!(ds.len(), 2);
    assert_eq!(ds.image_shape(), (1, 1, 3));
    assert_eq!(ds.identity().name, "ffhq");
    assert_eq!(ds.identity().items, 2);
    assert_eq!(ds.preprocessing().name, "ffhq_chw_minus1_1");

    let s0 = ds.get(0).expect("sample");
    assert_eq!(s0.index, 0);
    let f = s0.input.features().expect("features");
    assert_eq!(f.len(), 3);
    // the legacy normalisation: u8 / 127.5 - 1
    for ch in 0..3 {
        let expected = (ch as u8) as f32 / 127.5 - 1.0;
        assert!((f[ch] - expected).abs() < 1e-6, "channel {ch}: {} vs {expected}", f[ch]);
    }
    match &s0.target {
        Target::Structured(fields) => {
            let names: Vec<&str> = fields.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, vec!["index", "height", "width", "channels"]);
            match &fields[0].1 {
                TargetValue::Int(v) => assert_eq!(*v, 0),
                other => panic!("unexpected value {other:?}"),
            }
        }
        other => panic!("unexpected target {}", other.kind().name()),
    }
    let s1 = ds.get(1).expect("sample");
    let f1 = s1.input.features().expect("features");
    assert_eq!(f1.len(), 3);
    assert_eq!(ds.image(0).expect("image"), f.to_vec());
    assert_eq!(ds.get(2).unwrap_err().kind(), "shape");
    assert_eq!(ds.image(2).unwrap_err().kind(), "shape");

    // the file is unchanged and its digest is the identity fingerprint
    assert_eq!(fs::read(&path).expect("read"), bytes);
    assert_eq!(ds.identity().fingerprint, file_digest(&path).expect("digest"));

    // a missing / non-FFHQ file is an error
    assert_eq!(
        FfhqImageDataset::open("ffhq", Split::Train, "/nonexistent/none.bin").unwrap_err().kind(),
        "format"
    );
    rm(&path);
}

// ---- 11. Source rules ---------------------------------------------------------------

#[test]
fn data_layer_source_rules() {
    fn walk(dir: &str, out: &mut Vec<PathBuf>) {
        for entry in fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = vec![PathBuf::from("src/data.rs")];
    walk("src/data", &mut files);
    files.sort();
    assert!(files.len() >= 10, "expected the data modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = fs::read_to_string(p).expect("read");
        let is_adapter = path.ends_with("k2_adapters.rs");
        // L7': the data layer may use core, tensor, itself, and the crate's pure-host
        // SHA-256 (`k2::sha256`). Only the K2 adapter may reach `k2::graph`/`k2::data`.
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if name == "k2" {
                let tail = &after["k2".len()..];
                let tail = tail.strip_prefix("::").unwrap_or(tail);
                let leaf: String = tail
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                let allowed = if is_adapter {
                    ["sha256", "graph", "data"].contains(&leaf.as_str())
                } else {
                    leaf == "sha256"
                };
                assert!(
                    allowed,
                    "{path} refers to crate::k2::{leaf}; only k2::sha256 is allowed, and \
                     k2::graph/k2::data only in the K2 adapter"
                );
            } else {
                assert!(
                    ["core", "tensor", "data"].contains(&name.as_str()),
                    "{path} refers to crate::{name}; data (L7') may only use core, tensor and data"
                );
            }
            rest = after;
        }
        for forbidden in
            ["unsafe", "std::env", "static mut", "thread_local", "panic!(", ".unwrap(", ".expect("]
        {
            assert!(!text.contains(forbidden), "{path} contains `{forbidden}`");
        }
        for cuda in ["CUdeviceptr", "CUcontext", "CUmodule", "CUfunction", "CUresult", "crate::gpu"] {
            assert!(!text.contains(cuda), "{path} names `{cuda}`");
        }
    }

    // the legacy FFHQ reader keeps its format constants and its public type
    let legacy = fs::read_to_string("src/data.rs").expect("read src/data.rs");
    assert!(legacy.contains("FFHQ64B"), "the legacy FFHQ magic must stay");
    assert!(legacy.contains("pub struct Dataset"), "the legacy Dataset type must stay");
    assert!(legacy.contains("pub fn open(path: &str) -> Result<Dataset, String>"));
    assert!(legacy.contains("pub fn get(&mut self, idx: usize) -> Result<Vec<f32>, String>"));
}

#[test]
fn the_dataloader_does_not_spawn_threads_or_read_the_environment() {
    let text = fs::read_to_string("src/data/dataloader.rs").expect("read");
    assert!(!text.contains("std::thread"), "the loader must stay single-threaded");
    assert!(!text.contains("thread::spawn"), "the loader must not spawn a prefetch thread");
    assert!(!text.contains("Instant::now"), "batching must not depend on the wall clock");
    assert!(!text.contains("std::time"), "batching must not depend on the wall clock");
    // the module doc says prefetch is not implemented
    assert!(text.contains("prefetch"), "the prefetch decision must be documented");
}

// ---- 12. The common interfaces, end to end -------------------------------------------

#[test]
fn token_dataset_runs_through_the_dataloader() {
    let seqs = vec![
        vec![1, 2, 3, 4],
        vec![5, 6, 7, 8],
        vec![9, 10, 11, 12],
        vec![13, 14, 15, 16],
        vec![17, 18, 19, 20],
    ];
    let ds = TokenSequenceDataset::from_sequences("toks", Split::Train, seqs).expect("dataset");
    let mut loader = DataLoader::new(
        &ds,
        Box::new(Shuffled::new(21)),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    let mut rows = 0;
    while let Some(b) = loader.next_batch().expect("batch") {
        assert_eq!(b.split, Split::Train);
        let token_rows = b.token_rows().expect("token rows");
        assert_eq!(token_rows.len(), b.rows);
        for (i, &idx) in b.indices.iter().enumerate() {
            // the batch row is the dataset row `idx`: input = tokens[..3], target = tokens[1..]
            let first = idx as u32 * 4 + 1;
            assert_eq!(token_rows[i], &[first, first + 1, first + 2]);
            match &b.targets[i] {
                Target::NextToken(t) => assert_eq!(t, &[first + 1, first + 2, first + 3]),
                other => panic!("unexpected target {}", other.kind().name()),
            }
            rows += 1;
        }
        assert_eq!(b.dense_inputs().unwrap_err().kind(), "dtype");
    }
    assert_eq!(rows, 5);
}

#[test]
fn the_k2_and_ffhq_adapters_run_through_the_dataloader() {
    // K2 through the common interface
    let k2_path = tmp("k2_loader.k2d");
    ffhq_diffusion_rs::k2::data::save(&k2_path, &k2_samples()).expect("save");
    let k2 = K2GraphDataset::open("k2", Split::Validation, &k2_path).expect("dataset");
    let mut loader = DataLoader::new(
        &k2,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config"),
    )
    .expect("loader");
    let b = loader.next_batch().expect("batch").expect("some");
    assert_eq!(b.rows, 2);
    assert_eq!(b.split, Split::Validation);
    let dense = b.dense_inputs().expect("dense");
    assert_eq!(dense.shape().dims(), &[2, K2_ENCODED_LEN]);
    assert_eq!(b.labels().expect("labels"), vec![1, 0]);
    assert_eq!(loader.next_batch().expect("batch").expect("some").rows, 1);
    assert!(loader.next_batch().expect("batch").is_none());
    rm(&k2_path);

    // FFHQ through the common interface
    let ffhq_path = tmp("ffhq_loader.bin");
    write_ffhq(&ffhq_path, 3, 2, 2, 3);
    let ffhq = FfhqImageDataset::open("ffhq", Split::Train, &ffhq_path).expect("dataset");
    let mut loader = DataLoader::new(
        &ffhq,
        Box::new(Sequential::new()),
        LoaderConfig::new(2).expect("config").with_drop_last(true),
    )
    .expect("loader");
    let b = loader.next_batch().expect("batch").expect("some");
    assert_eq!(b.rows, 2);
    let dense = b.dense_inputs().expect("dense");
    assert_eq!(dense.shape().dims(), &[2, 2 * 2 * 3]);
    // 3 images in batches of 2 with drop_last = 1 batch
    assert!(loader.next_batch().expect("batch").is_none());
    rm(&ffhq_path);
}
