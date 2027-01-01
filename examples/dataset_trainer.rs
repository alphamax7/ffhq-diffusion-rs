//! F16 — dataset → dataloader → task → trainer.
//!
//! ```text
//! cargo run --example dataset_trainer
//! ```
//!
//! It builds a `StructuredDataset` of 24 rows (`y = 2*x0 - 3*x1 + 1`, split into a train
//! and a validation set), iterates it once with a `DataLoader` + `Shuffled` sampler to
//! show the collation, then trains a 2 → 8 → 1 MLP with the F09 `Trainer`:
//!
//! * the task implements [`Task`] and supplies only what only the task knows — the model,
//!   the batch at `(split, epoch, index)`, the forward, the loss, the loss weight and the
//!   per-batch metrics;
//! * the engine owns everything else: the loop, the mode switches, gradient
//!   accumulation, clipping, validation, metric aggregation, callbacks, early stopping.
//!
//! **CPU only** and deterministic: the same seed gives the same batches, the same model
//! and the same numbers on every run.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::core::error::{Error, Result};
use ffhq_diffusion_rs::data::batch::Batch;
use ffhq_diffusion_rs::data::dataset::{Dataset, Split, Target};
use ffhq_diffusion_rs::data::dataloader::{DataLoader, LoaderConfig};
use ffhq_diffusion_rs::data::sampler::Shuffled;
use ffhq_diffusion_rs::data::structured::{StructuredDataset, StructuredRow};
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode};
use ffhq_diffusion_rs::nn::Module;
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, ConstantLr};
use ffhq_diffusion_rs::train::{
    MetricSample, Task, TrainEndInfo, Trainer, TrainerConfig, TrainBeginInfo,
};
use ffhq_diffusion_rs::train::callback::Callback;

// =====================================================================================
// the data: 24 rows of a fixed linear function, split 16 train / 8 validation
// =====================================================================================

fn rows(split: Split) -> Vec<StructuredRow> {
    let (from, to) = match split {
        Split::Train => (0usize, 16usize),
        Split::Validation => (16usize, 24usize),
        Split::Test => (24usize, 24usize),
    };
    (from..to)
        .map(|i| {
            let x0 = ((i % 5) as f32 - 2.0) * 0.5;
            let x1 = (((i * 3) % 7) as f32 - 3.0) * 0.25;
            let y = 2.0 * x0 - 3.0 * x1 + 1.0;
            StructuredRow::new(vec![x0, x1], Target::Regression(vec![y]))
        })
        .collect()
}

// =====================================================================================
// the task: what only the task knows
// =====================================================================================

struct TabularTask {
    model: Sequential,
    train: StructuredDataset,
    validation: StructuredDataset,
    batch_size: usize,
    seed: u64,
}

impl TabularTask {
    fn dataset(&self, split: Split) -> Result<&StructuredDataset> {
        match split {
            Split::Train => Ok(&self.train),
            Split::Validation => Ok(&self.validation),
            Split::Test => Err(Error::Other("this task has no test split".to_string())),
        }
    }

    /// The batch at `(split, epoch, index)`, built through a fresh `DataLoader` so the
    /// result is a pure function of those three values — that is what makes a resumed
    /// run reproduce the interrupted run's batches exactly.
    fn batch_at(&self, split: Split, epoch: usize, index: usize) -> Result<Batch> {
        let ds = self.dataset(split)?;
        let cfg = LoaderConfig::new(self.batch_size)?.with_epoch(epoch);
        let mut loader = DataLoader::new(ds, Box::new(Shuffled::new(self.seed)), cfg)?;
        for _ in 0..=index {
            match loader.next_batch()? {
                Some(b) => {
                    if loader.batch_index() == index + 1 {
                        return Ok(b);
                    }
                }
                None => break,
            }
        }
        Err(Error::Shape(format!("batch {index} of {split:?} epoch {epoch} does not exist")))
    }
}

impl Task for TabularTask {
    type Batch = Batch;
    type Output = Var;

    fn name(&self) -> &'static str {
        "tabular-mlp"
    }

    fn model(&self) -> &dyn Module {
        &self.model
    }

    fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    fn batches_per_epoch(&self, split: Split) -> usize {
        match self.dataset(split) {
            Ok(ds) => (ds.len() + self.batch_size - 1) / self.batch_size,
            Err(_) => 0,
        }
    }

    fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<Batch> {
        self.batch_at(split, epoch, index)
    }

    fn forward(&self, graph: &mut Graph, batch: &Batch, _mode: Mode) -> Result<Var> {
        let x = graph.leaf(batch.dense_inputs()?, false);
        let mut ctx = ForwardCtx::new(graph);
        self.model.forward_var(&mut ctx, &x)
    }

    fn loss(&self, graph: &mut Graph, batch: &Batch, output: &Var) -> Result<Var> {
        let target = graph.leaf(batch.regression_targets()?, false);
        let neg = graph.mul_scalar(&target, -1.0)?;
        let diff = graph.add(output, &neg)?;
        let sq = graph.mul(&diff, &diff)?;
        graph.mean(&sq)                        // a rank-0 scalar, as the engine requires
    }

    fn loss_weight(&self, batch: &Batch) -> Result<f64> {
        Ok(batch.rows as f64)                  // the mean is over samples, not batches
    }

    fn metrics(&self, batch: &Batch, output: &Var, _loss: f32) -> Result<Vec<MetricSample>> {
        let pred = output.host_data()?;
        let target = batch.regression_targets()?;
        let truth = target.host_data()?;
        let mut mae = 0.0f64;
        for (p, t) in pred.iter().zip(truth.iter()) {
            mae += (*p as f64 - *t as f64).abs();
        }
        mae /= batch.rows as f64;
        Ok(vec![MetricSample::mean("mae", mae, batch.rows as f64)?])
    }
}

// =====================================================================================
// a callback: the engine calls it at the boundaries of a run
// =====================================================================================

struct Printer {
    seen_begin: bool,
}

impl Callback for Printer {
    fn on_train_begin(&mut self, info: &TrainBeginInfo) -> Result<()> {
        self.seen_begin = true;
        println!(
            "train begin: task={} seed={} epochs={} start_epoch={} start_step={} params={}",
            info.task, info.seed, info.epochs, info.start_epoch, info.start_step, info.parameters
        );
        Ok(())
    }

    fn on_train_end(&mut self, info: &TrainEndInfo) -> Result<()> {
        println!(
            "train end: epochs_run={} global_steps={} stop={}",
            info.epochs_run, info.global_steps, info.stop_reason
        );
        Ok(())
    }
}

// =====================================================================================

fn main() -> Result<()> {
    let seed = 11u64;
    let batch_size = 4usize;

    // 1. the datasets
    let train = StructuredDataset::new("tabular", Split::Train, rows(Split::Train))?;
    let validation = StructuredDataset::new("tabular", Split::Validation, rows(Split::Validation))?;
    println!("train rows {}  validation rows {}", train.len(), validation.len());

    // 2. one pass with a DataLoader: the sampler order, the collation, the tensor views
    let mut loader = DataLoader::new(
        &train,
        Box::new(Shuffled::new(seed)),
        LoaderConfig::new(batch_size)?.with_epoch(0),
    )?;
    println!("epoch 0 has {} batches of at most {batch_size}", loader.batches_per_epoch());
    while let Some(batch) = loader.next_batch()? {
        let x = batch.dense_inputs()?;
        let y = batch.regression_targets()?;
        println!(
            "  batch {} rows={} indices={:?} x={:?} y={:?}",
            batch.batch_index,
            batch.rows,
            batch.indices,
            x.shape().dims(),
            y.shape().dims()
        );
    }

    // 3. the model and the task
    let model = Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 8), 7)?))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(8, 1), 11)?));
    let mut task = TabularTask { model, train, validation, batch_size, seed };

    // 4. the trainer: the config is the whole loop
    let cfg = TrainerConfig::new(12, seed)          // 12 epochs, this seed
        .with_validate_every(1)                      // validate every epoch
        .with_clip(1.0)                              // global-norm clip at 1.0
        .with_log_every(0);                          // 0 = no per-step log lines
    let mut trainer = Trainer::new(cfg)?.with_callback(Box::new(Printer { seen_begin: false }));
    let mut optim = AdamW::new(AdamWConfig::new(0.05))?;
    let sched = ConstantLr::new(0.05)?;

    let report = trainer.run(&mut task, &mut optim, &sched)?;

    // 5. the report: per-epoch losses, validation and the run metadata
    println!("\nepoch  train_loss  val_loss  val_mae  grad_norm  steps");
    for r in &report.records {
        println!(
            "{:>5}  {:>10.6}  {:>8}  {:>7}  {:>9}  {:>5}",
            r.epoch,
            r.loss.unwrap_or(f64::NAN),
            r.validation
                .as_ref()
                .and_then(|v| v.metric("loss"))
                .map(|v| format!("{v:.6}"))
                .unwrap_or_else(|| "-".to_string()),
            r.validation
                .as_ref()
                .and_then(|v| v.metric("mae"))
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "-".to_string()),
            r.mean_grad_norm.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".to_string()),
            r.steps
        );
    }
    println!(
        "\nran {} epochs, {} optimizer steps, stop reason {}",
        report.epochs_run,
        report.global_steps,
        report.stop_reason.name()
    );
    println!("run metadata:");
    for line in report.metadata.lines() {
        println!("  {line}");
    }

    let first = report.records.first().and_then(|r| r.loss).unwrap_or(f64::NAN);
    let last = report.records.last().and_then(|r| r.loss).unwrap_or(f64::NAN);
    println!("\ntraining loss {first:.6} -> {last:.6}");
    assert!(last < first, "the trainer must reduce the training loss on this task");
    println!("ok: dataset -> dataloader -> task -> trainer ran on the CPU");
    Ok(())
}
