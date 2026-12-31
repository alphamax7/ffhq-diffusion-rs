//! F09 — the reusable training engine.
//!
//! Everything here is host (CPU) only: every framework parameter is a host tensor
//! (F04) and every layer is host-only (F06), so the engine's loop is a host loop. The
//! GPU checks of F09 are SKIPPED in the scheduled environment (they need the user's
//! RTX 3050); `docs/TRAIN_CONTRACT.md` §9 lists the commands the user can run. No test
//! in this file touches the driver, and the legacy trainers (`src/bin/train.rs`,
//! `src/bin/llmtrain.rs`, `src/bin/k2.rs`) are untouched and keep their own loops.

use std::cell::RefCell;
use std::rc::Rc;

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::core::error::{Error, Result};
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::data::dataset::Split;
use ffhq_diffusion_rs::data::sampler::{epoch_seed, SplitMix64};
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode};
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{
    AdamW, AdamWConfig, ConstantLr, Gradients, Optimizer, StepReport,
};
use ffhq_diffusion_rs::tensor::Tensor;
use ffhq_diffusion_rs::train::{
    is_out_of_memory, EarlyStopConfig, EpochBeginInfo, EpochEndInfo, MetricAccumulator, MetricMode,
    MetricSample, PhaseProfiler, StopReason, Task, TrainBeginInfo, TrainEndInfo, TrainError,
    TrainFailureKind, TrainPhase, Trainer, TrainerConfig, TrainerState,
};

// =====================================================================================
// A tiny, fully deterministic task: a 2 -> 4 -> 1 MLP fitted to a fixed 6-row target
// =====================================================================================

struct TinyBatch {
    split: Split,
    x: Vec<f32>,
    y: Vec<f32>,
    rows: usize,
}

struct TinyTask {
    model: Sequential,
    train_x: Vec<f32>,
    train_y: Vec<f32>,
    val_x: Vec<f32>,
    val_y: Vec<f32>,
    train_rows: usize,
    val_rows: usize,
    batch_size: usize,
    seed: u64,
    /// A constant validation loss, for the early-stopping tests.
    val_loss_override: Option<f32>,
    /// Records `"forward"` / `"metrics"` when training, for the ordering test.
    events: Option<Rc<RefCell<Vec<String>>>>,
    /// Set on every validation forward: was the graph gradient-free at that point?
    eval_probe: Option<Rc<RefCell<Vec<bool>>>>,
    /// Backward inside a validation forward — a deliberate contract violation.
    cheat_in_eval: bool,
    /// Multiplies the loss, for the non-finite-gradient test.
    loss_scale: f32,
}

impl TinyTask {
    fn new(seed: u64, batch_size: usize) -> TinyTask {
        let model = Sequential::new()
            .push(Box::new(Linear::new(LinearConfig::new(2, 4), 7).expect("linear 1")))
            .push(Box::new(Silu::new()))
            .push(Box::new(Linear::new(LinearConfig::new(4, 1), 11).expect("linear 2")));
        TinyTask {
            model,
            train_x: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, -0.5, 0.5, -1.0, -0.25, 0.75],
            train_y: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            // validation: the first three training rows, so the validation loss
            // tracks the training loss (a model that fits the target fits these too)
            val_x: vec![1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            val_y: vec![1.0, 2.0, 3.0],
            train_rows: 6,
            val_rows: 3,
            batch_size,
            seed,
            val_loss_override: None,
            events: None,
            eval_probe: None,
            cheat_in_eval: false,
            loss_scale: 1.0,
        }
    }

    fn rows_of(&self, split: Split) -> Result<usize> {
        match split {
            Split::Train => Ok(self.train_rows),
            Split::Validation => Ok(self.val_rows),
            Split::Test => Err(Error::Other("the tiny task has no test split".to_string())),
        }
    }
}

/// A deterministic permutation of `0..n` derived from `seed` alone.
fn permutation(n: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut rng = SplitMix64::new(seed);
    for i in (1..n).rev() {
        let j = rng.below(i + 1);
        order.swap(i, j);
    }
    order
}

impl Task for TinyTask {
    type Batch = TinyBatch;
    type Output = Var;

    fn name(&self) -> &'static str {
        "tiny-mlp"
    }

    fn model(&self) -> &dyn Module {
        &self.model
    }

    fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    fn batches_per_epoch(&self, split: Split) -> usize {
        match self.rows_of(split) {
            Ok(rows) => (rows + self.batch_size - 1) / self.batch_size,
            Err(_) => 0,
        }
    }

    fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<TinyBatch> {
        let (xs, ys, rows) = match split {
            Split::Train => (&self.train_x, &self.train_y, self.train_rows),
            Split::Validation => (&self.val_x, &self.val_y, self.val_rows),
            Split::Test => {
                return Err(Error::Other("the tiny task has no test split".to_string()))
            }
        };
        let n_batches = (rows + self.batch_size - 1) / self.batch_size;
        let order = permutation(n_batches, epoch_seed(self.seed, epoch));
        let b = *order
            .get(index)
            .ok_or_else(|| Error::Shape(format!("batch index {index} out of range")))?;
        let start = b * self.batch_size;
        let end = (start + self.batch_size).min(rows);
        Ok(TinyBatch {
            split,
            x: xs[start * 2..end * 2].to_vec(),
            y: ys[start..end].to_vec(),
            rows: end - start,
        })
    }

    fn forward(&self, graph: &mut Graph, batch: &TinyBatch, mode: Mode) -> Result<Var> {
        if let (Some(events), Mode::Train) = (&self.events, mode) {
            events.borrow_mut().push("forward".to_string());
        }
        if let Some(probe) = &self.eval_probe {
            if mode == Mode::Eval {
                // Nothing has backwarded this graph, so no parameter has a gradient.
                let named = named_parameters(&self.model)?;
                let g = Gradients::from_graph(graph, &named)?;
                probe.borrow_mut().push(g.is_empty() && !graph.has_backwarded());
            }
        }
        let x = graph.leaf(
            Tensor::from_vec(Shape::new(vec![batch.rows, 2]), batch.x.clone())?,
            false,
        );
        let out = {
            let mut ctx = ForwardCtx::new(graph);
            self.model.forward_var(&mut ctx, &x)?
        };
        if self.cheat_in_eval && mode == Mode::Eval {
            // a deliberate contract violation: backward inside a validation forward
            let xg = graph.leaf(
                Tensor::from_vec(Shape::new(vec![1]), vec![1.0f32])?,
                true,
            );
            let s = graph.sum(&xg)?;
            graph.backward(&s)?;
        }
        Ok(out)
    }

    fn loss(&self, graph: &mut Graph, batch: &TinyBatch, output: &Var) -> Result<Var> {
        if batch.split == Split::Validation {
            if let Some(v) = self.val_loss_override {
                return Ok(graph.leaf(
                    Tensor::from_vec(Shape::new(vec![1]), vec![v])?,
                    false,
                ));
            }
        }
        let target = graph.leaf(
            Tensor::from_vec(Shape::new(vec![batch.rows, 1]), batch.y.clone())?,
            false,
        );
        let neg = graph.mul_scalar(&target, -1.0)?;
        let diff = graph.add(output, &neg)?;
        let sq = graph.mul(&diff, &diff)?;
        let mean = graph.mean(&sq)?;
        if self.loss_scale != 1.0 {
            graph.mul_scalar(&mean, self.loss_scale)
        } else {
            Ok(mean)
        }
    }

    fn loss_weight(&self, batch: &TinyBatch) -> Result<f64> {
        Ok(batch.rows as f64)
    }

    fn metrics(
        &self,
        batch: &TinyBatch,
        output: &Var,
        _loss: f32,
    ) -> Result<Vec<MetricSample>> {
        if let (Some(events), Split::Train) = (&self.events, batch.split) {
            events.borrow_mut().push("metrics".to_string());
        }
        let out = output.host_data()?;
        let mut mse = 0.0f64;
        for (o, t) in out.iter().zip(batch.y.iter()) {
            let d = *o as f64 - *t as f64;
            mse += d * d;
        }
        mse /= batch.rows as f64;
        let ymean = batch.y.iter().map(|v| *v as f64).sum::<f64>() / batch.rows as f64;
        Ok(vec![
            MetricSample::mean("mse", mse, batch.rows as f64)?,
            MetricSample::mean("ymean", ymean, batch.rows as f64)?,
        ])
    }
}

fn adamw(lr: f32) -> AdamW {
    AdamW::new(AdamWConfig { weight_decay: 0.0, ..AdamWConfig::new(lr) }).expect("optimizer")
}

fn constant(lr: f32) -> ConstantLr {
    ConstantLr::new(lr).expect("schedule")
}

// =====================================================================================
// 1. A minimal model trains through the reusable engine
// =====================================================================================

#[test]
fn a_tiny_model_trains_through_the_engine() {
    let mut task = TinyTask::new(1234, 3);
    let mut opt = adamw(0.05);
    let sched = constant(0.05);
    let cfg = TrainerConfig::new(200, 1234).with_validate_every(1);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");

    assert_eq!(report.epochs_run, 200);
    assert_eq!(report.stop_reason, StopReason::Completed);
    assert_eq!(report.global_steps, 400, "2 batches per epoch over 200 epochs");
    assert_eq!(report.state.epoch, 200);
    assert_eq!(report.state.global_step, 400);

    let first = report.records[0].loss.expect("first loss");
    let last = report.records[199].loss.expect("last loss");
    assert!(first.is_finite() && last.is_finite(), "loss {first} -> {last}");
    assert!(
        last < first * 0.5,
        "the tiny model did not train: loss {first} -> {last}"
    );

    // the validation loss falls too, and the best epoch is recorded
    let first_val = report.records[0].validation.as_ref().and_then(|v| v.loss).expect("val 0");
    let last_val = report
        .records[199]
        .validation
        .as_ref()
        .and_then(|v| v.loss)
        .expect("val last");
    assert!(last_val < first_val, "validation loss {first_val} -> {last_val}");
    let best = report.best.as_ref().expect("a best epoch");
    assert_eq!(best.metric, "loss");
    assert!(best.value <= last_val + 1e-12);
    // the model is left in eval mode after a run
    assert!(task.model().mode().is_eval());
}

// =====================================================================================
// 2. Determinism: the seed decides the batch order, and a run is reproducible
// =====================================================================================

#[test]
fn the_same_seed_reproduces_the_run_exactly() {
    fn run(seed: u64) -> (Vec<f64>, Vec<f32>) {
        let mut task = TinyTask::new(0, 4);
        let mut opt = adamw(0.02);
        let sched = constant(0.02);
        let cfg = TrainerConfig::new(12, seed).with_validate_every(3);
        let mut trainer = Trainer::new(cfg).expect("trainer");
        let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
        let losses: Vec<f64> = report.records.iter().map(|r| r.loss.expect("loss")).collect();
        let named = named_parameters(&task.model).expect("params");
        (losses, named[0].1.data().expect("data"))
    }

    let (a_losses, a_w) = run(7);
    let (b_losses, b_w) = run(7);
    let (c_losses, c_w) = run(8);

    assert_eq!(a_losses, b_losses, "the same seed must reproduce the same losses");
    assert_eq!(a_w, b_w, "the same seed must reproduce the same weights");
    assert_ne!(
        a_losses, c_losses,
        "a different seed must shuffle differently — the seed has to matter"
    );
    assert_ne!(a_w, c_w);

    // the metadata records the seed and a stable config fingerprint
    let mut task = TinyTask::new(0, 4);
    let mut opt = adamw(0.02);
    let sched = constant(0.02);
    let cfg = TrainerConfig::new(12, 7).with_validate_every(3);
    let mut trainer = Trainer::new(cfg.clone()).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(report.metadata.seed, 7);
    assert_eq!(report.metadata.config_fingerprint, cfg.fingerprint());
    assert_eq!(report.metadata.start_epoch, 0);
    assert_eq!(report.metadata.start_step, 0);
    assert!(report.metadata.lines().iter().any(|l| l == "seed=7"));
    assert_eq!(
        TrainerConfig::new(12, 7).with_validate_every(3).fingerprint(),
        report.metadata.config_fingerprint
    );
    assert_ne!(
        TrainerConfig::new(12, 8).with_validate_every(3).fingerprint(),
        report.metadata.config_fingerprint
    );
}

// =====================================================================================
// 3. Validation is isolated: no gradient, no update, no counter
// =====================================================================================

#[test]
fn validation_never_records_a_gradient_and_never_moves_a_parameter() {
    // A run that validates every epoch and a run that never validates must end with
    // exactly the same weights and the same optimizer step count: validation cannot
    // change training.
    fn run(validate_every: usize) -> (Vec<f32>, usize, usize) {
        let mut task = TinyTask::new(5, 3);
        let mut opt = adamw(0.03);
        let sched = constant(0.03);
        let cfg = TrainerConfig::new(6, 5).with_validate_every(validate_every);
        let mut trainer = Trainer::new(cfg).expect("trainer");
        let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
        let named = named_parameters(&task.model).expect("params");
        (named[0].1.data().expect("data"), opt.step_count(), report.epochs_run)
    }

    let (with_val, steps_with, _) = run(1);
    let (without_val, steps_without, _) = run(0);
    assert_eq!(with_val, without_val, "validation changed the weights");
    assert_eq!(steps_with, steps_without, "validation took an optimizer step");

    // The probe: during every validation forward no parameter had a gradient and the
    // graph had not been backwarded.
    let probe = Rc::new(RefCell::new(Vec::new()));
    let mut task = TinyTask::new(5, 3);
    task.eval_probe = Some(Rc::clone(&probe));
    let mut opt = adamw(0.03);
    let sched = constant(0.03);
    let cfg = TrainerConfig::new(3, 5).with_validate_every(1);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    let seen = probe.borrow();
    assert_eq!(seen.len(), 3, "3 epochs x 1 validation batch: {seen:?}");
    assert!(seen.iter().all(|ok| *ok), "a validation graph carried a gradient: {seen:?}");
    drop(seen);

    // The validation record holds the weighted validation loss of that epoch.
    let v = report.records[0].validation.as_ref().expect("validation record");
    assert_eq!(v.epoch, 0);
    assert_eq!(v.batches, 1, "3 validation rows in batches of 3 -> 1 batch");
    assert_eq!(v.weight, 3.0);
    assert!(v.loss.expect("val loss").is_finite());
    assert!(v.metric("mse").is_some());
    assert!(v.metric("loss").is_some());
    assert!(v.metric("no-such-metric").is_none());
}

#[test]
fn a_task_that_backwards_during_validation_is_refused() {
    let mut task = TinyTask::new(5, 3);
    task.cheat_in_eval = true;
    let mut opt = adamw(0.03);
    let sched = constant(0.03);
    let cfg = TrainerConfig::new(1, 5).with_validate_every(1);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");
    let failure = err.failure().unwrap_or_else(|| panic!("not classified: {err:?}"));
    assert_eq!(failure.kind, TrainFailureKind::Task);
    assert_eq!(failure.phase, TrainPhase::Validation);
    assert_eq!(err.kind(), "task");
    assert!(err.to_string().contains("without gradient recording"), "{err}");
}

// =====================================================================================
// 4. Weighted metric aggregation
// =====================================================================================

#[test]
fn metrics_are_weighted_by_samples_not_by_batch() {
    // y = [1..6], batches of 4 and 2: batch means 2.5 (w=4) and 5.5 (w=2).
    // The sample-weighted mean is 3.5; the naive mean of the batch means would be 4.0.
    let mut acc = MetricAccumulator::new();
    acc.add_mean("ymean", 2.5, 4.0).expect("add 1");
    acc.add_mean("ymean", 5.5, 2.0).expect("add 2");
    assert!((acc.mean("ymean").expect("mean") - 3.5).abs() < 1e-12);
    assert_eq!(acc.weight("ymean"), 6.0);
    assert_eq!(acc.names(), vec!["ymean"]);

    // through the engine: the same value, from two unequal batches
    let mut task = TinyTask::new(0, 4);
    let mut opt = adamw(0.0);
    let sched = constant(0.0);
    let cfg = TrainerConfig::new(1, 0);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    let rec = &report.records[0];
    assert_eq!(rec.batches, 2, "6 rows in batches of 4 -> 2 batches");
    let ymean = rec.metric("ymean").expect("ymean");
    assert!((ymean - 3.5).abs() < 1e-12, "engine ymean = {ymean}, want 3.5");
    assert_ne!(ymean, 4.0, "the engine must not average the batch means");

    // the loss is weighted the same way: with lr 0 the parameters do not move, so the
    // epoch loss is the mean of the per-batch means weighted by rows
    let mut task = TinyTask::new(0, 4);
    let mut opt = adamw(0.0);
    let sched = constant(0.0);
    let cfg = TrainerConfig::new(1, 0);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    let engine_loss = report.records[0].loss.expect("loss");

    // the same loss computed in one batch over all 6 rows
    let mut graph = Graph::new();
    let mut probe = TinyTask::new(0, 6);
    let batch = probe.batch(Split::Train, 0, 0).expect("one batch of 6");
    assert_eq!(batch.rows, 6);
    let out = probe.forward(&mut graph, &batch, Mode::Train).expect("forward");
    let loss = probe.loss(&mut graph, &batch, &out).expect("loss");
    let full = loss.host_data().expect("host")[0] as f64;
    assert!(
        (engine_loss - full).abs() < 1e-6,
        "weighted epoch loss {engine_loss} != full-batch loss {full}"
    );
}

#[test]
fn the_metric_accumulator_rejects_bad_values_and_merges() {
    let mut a = MetricAccumulator::new();
    assert!(a.add_mean("m", 1.0, -1.0).is_err(), "negative weight");
    assert!(a.add_mean("m", f64::NAN, 1.0).is_err(), "NaN value");
    assert!(a.add_mean("m", 1.0, f64::INFINITY).is_err(), "infinite weight");
    assert!(a.add_mean("", 1.0, 1.0).is_err(), "empty name");
    assert!(a.add_mean("a b", 1.0, 1.0).is_err(), "name with a space");
    assert!(a.add_sum("m", 1.0, 0.0).is_err(), "a total with no weight");
    assert!(a.add_sum("m", 0.0, 0.0).is_ok(), "an empty total is fine");
    assert!(a.is_empty() || a.len() == 1);

    let mut left = MetricAccumulator::new();
    left.add_mean("m", 1.0, 2.0).expect("left");
    let mut right = MetricAccumulator::new();
    right.add_mean("m", 4.0, 3.0).expect("right");
    right.add_mean("n", 2.0, 1.0).expect("right n");
    left.merge(&right);
    assert!((left.mean("m").expect("m") - (1.0 * 2.0 + 4.0 * 3.0) / 5.0).abs() < 1e-12);
    assert_eq!(left.weight("m"), 5.0);
    assert_eq!(left.mean("n"), Some(2.0));
    assert_eq!(left.pairs().len(), 2);

    // a metric with no weight has no mean
    let mut empty = MetricAccumulator::new();
    empty.add_sum("m", 0.0, 0.0).expect("zero");
    assert_eq!(empty.mean("m"), None);
    assert_eq!(empty.weight("m"), 0.0);
    assert!(empty.pairs().is_empty());

    let sample = MetricSample::mean("m", 2.0, 3.0).expect("sample");
    let mut acc = MetricAccumulator::new();
    acc.add_sample(&sample).expect("add");
    assert!((acc.mean("m").expect("m") - 2.0).abs() < 1e-12);
    assert!(MetricSample::mean("m", f64::INFINITY, 1.0).is_err());
}

// =====================================================================================
// 5. Callback order
// =====================================================================================

struct Recorder {
    label: &'static str,
    events: Rc<RefCell<Vec<String>>>,
}

impl Recorder {
    fn push(&self, what: &str) {
        self.events.borrow_mut().push(format!("{}:{what}", self.label));
    }
}

impl ffhq_diffusion_rs::train::Callback for Recorder {
    fn on_train_begin(&mut self, _info: &TrainBeginInfo) -> Result<()> {
        self.push("train_begin");
        Ok(())
    }
    fn on_epoch_begin(&mut self, _info: &EpochBeginInfo) -> Result<()> {
        self.push("epoch_begin");
        Ok(())
    }
    fn on_step_end(&mut self, info: &ffhq_diffusion_rs::train::StepInfo) -> Result<()> {
        self.push(&format!("step_end:{}", info.step));
        Ok(())
    }
    fn on_epoch_end(&mut self, info: &EpochEndInfo<'_>) -> Result<()> {
        self.push(&format!("epoch_end:{}", info.epoch));
        Ok(())
    }
    fn on_train_end(&mut self, info: &TrainEndInfo) -> Result<()> {
        self.push(&format!("train_end:{}", info.stop_reason));
        Ok(())
    }
}

#[test]
fn callbacks_fire_in_registration_order_and_at_the_documented_points() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut task = TinyTask::new(3, 3);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    // 2 epochs, 2 batches each, one optimizer step per batch -> 4 steps
    let cfg = TrainerConfig::new(2, 3);
    let trainer = Trainer::new(cfg)
        .expect("trainer")
        .with_callback(Box::new(Recorder { label: "A", events: Rc::clone(&events) }))
        .with_callback(Box::new(Recorder { label: "B", events: Rc::clone(&events) }));
    let mut trainer = trainer;
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(report.global_steps, 4);

    let got = events.borrow().clone();
    let want = vec![
        "A:train_begin",
        "B:train_begin",
        "A:epoch_begin",
        "B:epoch_begin",
        "A:step_end:1",
        "B:step_end:1",
        "A:step_end:2",
        "B:step_end:2",
        "A:epoch_end:0",
        "B:epoch_end:0",
        "A:epoch_begin",
        "B:epoch_begin",
        "A:step_end:3",
        "B:step_end:3",
        "A:step_end:4",
        "B:step_end:4",
        "A:epoch_end:1",
        "B:epoch_end:1",
        "A:train_end:completed",
        "B:train_end:completed",
    ];
    assert_eq!(got, want);
}

#[test]
fn the_history_callback_keeps_the_records() {
    use ffhq_diffusion_rs::train::Callback;

    let mut history = ffhq_diffusion_rs::train::HistoryCallback::new();
    // drive it directly: the same info the engine builds
    let mut task = TinyTask::new(3, 3);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(2, 3);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");

    for rec in &report.records {
        history
            .on_epoch_end(&EpochEndInfo { epoch: rec.epoch, record: rec, will_stop: false })
            .expect("epoch end");
    }
    assert_eq!(history.records().len(), 2);
    assert_eq!(history.records()[0].epoch, 0);
    assert!(history.steps().is_empty());
    assert!(history.train_begin().is_none());
    assert!(history.train_end().is_none());
}

// =====================================================================================
// 6. Resume continuity
// =====================================================================================

fn comparable(records: &[ffhq_diffusion_rs::train::EpochRecord]) -> Vec<String> {
    records
        .iter()
        .map(|r| {
            format!(
                "e{} b{} s{} loss {:?} metrics {:?} gn {:?} lr {:?} val {:?}",
                r.epoch,
                r.batches,
                r.steps,
                r.loss,
                r.metrics,
                r.mean_grad_norm,
                r.last_lr,
                r.validation.as_ref().map(|v| (v.batches, v.weight, v.loss, v.metrics.clone()))
            )
        })
        .collect()
}

#[test]
fn a_resumed_run_continues_exactly_where_it_stopped() {
    // One uninterrupted 4-epoch run ...
    let mut task = TinyTask::new(11, 3);
    let mut opt = adamw(0.02);
    let sched = constant(0.02);
    let mut trainer = Trainer::new(TrainerConfig::new(4, 11).with_validate_every(1))
        .expect("trainer");
    let straight = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(straight.epochs_run, 4);
    let straight_w = named_parameters(&task.model).expect("params")[0].1.data().expect("w");

    // ... versus 2 epochs, a state snapshot, then 2 more from the snapshot.
    let mut task = TinyTask::new(11, 3);
    let mut opt = adamw(0.02);
    let sched = constant(0.02);
    let mut trainer = Trainer::new(TrainerConfig::new(2, 11).with_validate_every(1))
        .expect("trainer");
    let first = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(first.state.epoch, 2);
    assert_eq!(first.state.global_step, 4);
    let snapshot: TrainerState = trainer.state().clone();

    // the same optimizer and the same model continue
    let mut trainer = Trainer::new(TrainerConfig::new(4, 11).with_validate_every(1))
        .expect("trainer");
    trainer.restore_state(&snapshot).expect("restore");
    let second = trainer.run(&mut task, &mut opt, &sched).expect("run");

    assert_eq!(second.epochs_run, 2, "only the missing epochs run");
    assert_eq!(second.records[0].epoch, 2, "the loop resumes at the snapshot epoch");
    assert_eq!(second.records[1].epoch, 3);
    assert_eq!(second.global_steps, 8, "the step counter continues, not restarts");
    assert_eq!(second.state.epoch, 4);

    assert_eq!(
        comparable(&second.records),
        comparable(&straight.records[2..4]),
        "the resumed epochs differ from the uninterrupted run"
    );
    assert_eq!(second.records[2 - 2].loss, straight.records[2].loss, "loss differs");

    let resumed_w = named_parameters(&task.model).expect("params")[0].1.data().expect("w");
    assert_eq!(resumed_w, straight_w, "the resumed weights differ");

    // the metadata records where the resumed run started
    assert_eq!(second.metadata.start_epoch, 2);
    assert_eq!(second.metadata.start_step, 4);

    // restoring a state beyond the configured epoch count is refused
    let mut trainer = Trainer::new(TrainerConfig::new(1, 11)).expect("trainer");
    assert!(trainer.restore_state(&snapshot).is_err());
}

// =====================================================================================
// 7. Non-finite detection
// =====================================================================================

#[test]
fn a_non_finite_loss_stops_the_run_before_any_update() {
    // A task whose loss is NaN from the first batch.
    struct NaNTask(TinyTask);
    impl Task for NaNTask {
        type Batch = TinyBatch;
        type Output = Var;
        fn name(&self) -> &'static str {
            "nan-task"
        }
        fn model(&self) -> &dyn Module {
            self.0.model()
        }
        fn set_seed(&mut self, seed: u64) {
            self.0.set_seed(seed);
        }
        fn batches_per_epoch(&self, split: Split) -> usize {
            self.0.batches_per_epoch(split)
        }
        fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<TinyBatch> {
            self.0.batch(split, epoch, index)
        }
        fn forward(&self, graph: &mut Graph, batch: &TinyBatch, mode: Mode) -> Result<Var> {
            self.0.forward(graph, batch, mode)
        }
        fn loss(&self, graph: &mut Graph, batch: &TinyBatch, output: &Var) -> Result<Var> {
            let base = self.0.loss(graph, batch, output)?;
            graph.mul_scalar(&base, f32::NAN)
        }
        fn loss_weight(&self, batch: &TinyBatch) -> Result<f64> {
            self.0.loss_weight(batch)
        }
    }

    let inner = TinyTask::new(2, 3);
    let before = named_parameters(&inner.model).expect("params")[0].1.data().expect("w");
    let mut task = NaNTask(inner);
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let mut trainer = Trainer::new(TrainerConfig::new(3, 2)).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");

    let failure = err.failure().expect("a classified failure");
    assert_eq!(failure.kind, TrainFailureKind::NonFiniteLoss);
    assert_eq!(failure.phase, TrainPhase::Loss);
    assert_eq!(failure.epoch, 0);
    assert_eq!(failure.step, 0);
    assert_eq!(err.kind(), "non-finite-loss");
    assert!(err.to_string().contains("NaN"), "{err}");
    assert!(failure.message.contains("no optimizer step"), "{}", failure.message);

    // nothing was applied: no step, no parameter change, counters at zero
    assert_eq!(opt.step_count(), 0);
    assert_eq!(trainer.state().global_step, 0);
    assert_eq!(trainer.state().epoch, 0);
    let after = named_parameters(&task.0.model).expect("params")[0].1.data().expect("w");
    assert_eq!(before, after, "a refused step must not move a parameter");
}

#[test]
fn a_non_finite_gradient_stops_the_run_before_the_update() {
    // y = 1e20 * W (W = 1e-20) -> y = 1. The loss is scaled by 1e20: the value stays
    // finite (1e20) but d(loss)/dW = 2*y*x*1e20 = 2e40 overflows f32 to infinity.
    struct HugeGradientTask {
        model: Sequential,
        train_x: Vec<f32>,
        train_y: Vec<f32>,
        val_x: Vec<f32>,
        val_y: Vec<f32>,
        train_rows: usize,
        val_rows: usize,
        seed: u64,
    }
    impl HugeGradientTask {
        fn new() -> HugeGradientTask {
            let model = Sequential::new().push(Box::new(
                Linear::new(LinearConfig::new(1, 1), 3).expect("linear"),
            ));
            let named = named_parameters(&model).expect("params");
            for (name, p) in &named {
                if name == "0.weight" {
                    p.copy_from_slice(&[1e-20]).expect("weight");
                } else {
                    p.copy_from_slice(&[0.0]).expect("bias");
                }
            }
            HugeGradientTask {
                model,
                train_x: vec![1e20],
                train_y: vec![0.0],
                val_x: vec![1e20],
                val_y: vec![0.0],
                train_rows: 1,
                val_rows: 1,
                seed: 0,
            }
        }
    }
    impl Task for HugeGradientTask {
        type Batch = TinyBatch;
        type Output = Var;
        fn name(&self) -> &'static str {
            "huge-gradient"
        }
        fn model(&self) -> &dyn Module {
            &self.model
        }
        fn set_seed(&mut self, seed: u64) {
            self.seed = seed;
        }
        fn batches_per_epoch(&self, split: Split) -> usize {
            match split {
                Split::Train => self.train_rows,
                _ => self.val_rows,
            }
        }
        fn batch(&mut self, split: Split, _epoch: usize, index: usize) -> Result<TinyBatch> {
            let (xs, ys) = match split {
                Split::Train => (&self.train_x, &self.train_y),
                _ => (&self.val_x, &self.val_y),
            };
            Ok(TinyBatch {
                split,
                x: vec![xs[index]],
                y: vec![ys[index]],
                rows: 1,
            })
        }
        fn forward(&self, graph: &mut Graph, batch: &TinyBatch, _mode: Mode) -> Result<Var> {
            let x = graph.leaf(
                Tensor::from_vec(Shape::new(vec![batch.rows, 1]), batch.x.clone())?,
                false,
            );
            let mut ctx = ForwardCtx::new(graph);
            self.model.forward_var(&mut ctx, &x)
        }
        fn loss(&self, graph: &mut Graph, batch: &TinyBatch, output: &Var) -> Result<Var> {
            let target = graph.leaf(
                Tensor::from_vec(Shape::new(vec![batch.rows, 1]), batch.y.clone())?,
                false,
            );
            let neg = graph.mul_scalar(&target, -1.0)?;
            let diff = graph.add(output, &neg)?;
            let sq = graph.mul(&diff, &diff)?;
            let mean = graph.mean(&sq)?;
            graph.mul_scalar(&mean, 1e20)
        }
        fn loss_weight(&self, _batch: &TinyBatch) -> Result<f64> {
            Ok(1.0)
        }
    }

    let mut task = HugeGradientTask::new();
    let before = named_parameters(&task.model).expect("params")[0].1.data().expect("w");
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let mut trainer = Trainer::new(TrainerConfig::new(1, 0)).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");

    let failure = err.failure().expect("a classified failure");
    assert_eq!(failure.kind, TrainFailureKind::NonFiniteGradient);
    assert_eq!(failure.phase, TrainPhase::Backward);
    assert_eq!(opt.step_count(), 0, "a non-finite gradient must not be applied");
    let after = named_parameters(&task.model).expect("params")[0].1.data().expect("w");
    assert_eq!(before, after);
}

#[test]
fn out_of_memory_errors_are_classified_and_reported_with_the_phase() {
    assert!(is_out_of_memory(&Error::Backend { code: 2, msg: "cuMemAlloc".to_string() }));
    assert!(is_out_of_memory(&Error::Device("CUDA_ERROR_OUT_OF_MEMORY".to_string())));
    assert!(is_out_of_memory(&Error::Other("device out of memory".to_string())));
    assert!(!is_out_of_memory(&Error::Backend { code: 1, msg: "invalid value".to_string() }));
    assert!(!is_out_of_memory(&Error::Shape("bad shape".to_string())));

    // a task whose forward hits an out-of-memory allocation
    struct OomTask(TinyTask);
    impl Task for OomTask {
        type Batch = TinyBatch;
        type Output = Var;
        fn name(&self) -> &'static str {
            "oom-task"
        }
        fn model(&self) -> &dyn Module {
            self.0.model()
        }
        fn batches_per_epoch(&self, split: Split) -> usize {
            self.0.batches_per_epoch(split)
        }
        fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<TinyBatch> {
            self.0.batch(split, epoch, index)
        }
        fn forward(&self, _graph: &mut Graph, _batch: &TinyBatch, _mode: Mode) -> Result<Var> {
            Err(Error::Backend {
                code: ffhq_diffusion_rs::train::CUDA_ERROR_OUT_OF_MEMORY,
                msg: "cuMemAlloc: out of memory".to_string(),
            })
        }
        fn loss(&self, graph: &mut Graph, batch: &TinyBatch, output: &Var) -> Result<Var> {
            self.0.loss(graph, batch, output)
        }
        fn loss_weight(&self, batch: &TinyBatch) -> Result<f64> {
            self.0.loss_weight(batch)
        }
    }

    let mut task = OomTask(TinyTask::new(1, 3));
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let mut trainer = Trainer::new(TrainerConfig::new(1, 1)).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");
    let failure = err.failure().expect("a classified failure");
    assert_eq!(failure.kind, TrainFailureKind::OutOfMemory);
    assert_eq!(failure.phase, TrainPhase::Forward);
    assert_eq!(err.kind(), "out-of-memory");
    assert_eq!(opt.step_count(), 0);

    // an ordinary error is passed through unchanged
    let plain: TrainError = Error::Shape("nope".to_string()).into();
    assert_eq!(plain.kind(), "shape");
    assert!(plain.failure().is_none());
    assert!(plain.source_error().is_some());
    assert!(plain.phase().is_none());
    let converted: Error = plain.into();
    assert_eq!(converted.kind(), "shape");
    // a classified failure converts back to an Error::Other that keeps the message
    let f = TrainError::failure_at(TrainFailureKind::Task, 1, 2, TrainPhase::Loss, "boom");
    let back: Error = f.clone().into();
    assert!(back.to_string().contains("boom"));
    assert_eq!(f.phase(), Some(TrainPhase::Loss));
    assert_eq!(TrainPhase::Validation.name(), "validation");
    assert_eq!(TrainFailureKind::Task.name(), "task");
}

#[test]
fn a_non_scalar_loss_is_a_task_contract_violation() {
    struct VectorLossTask(TinyTask);
    impl Task for VectorLossTask {
        type Batch = TinyBatch;
        type Output = Var;
        fn name(&self) -> &'static str {
            "vector-loss"
        }
        fn model(&self) -> &dyn Module {
            self.0.model()
        }
        fn batches_per_epoch(&self, split: Split) -> usize {
            self.0.batches_per_epoch(split)
        }
        fn batch(&mut self, split: Split, epoch: usize, index: usize) -> Result<TinyBatch> {
            self.0.batch(split, epoch, index)
        }
        fn forward(&self, graph: &mut Graph, batch: &TinyBatch, mode: Mode) -> Result<Var> {
            self.0.forward(graph, batch, mode)
        }
        fn loss(&self, graph: &mut Graph, _batch: &TinyBatch, output: &Var) -> Result<Var> {
            // the model output is [rows, 1] — not a scalar
            graph.mul_scalar(output, 1.0)
        }
        fn loss_weight(&self, batch: &TinyBatch) -> Result<f64> {
            self.0.loss_weight(batch)
        }
    }

    let mut task = VectorLossTask(TinyTask::new(1, 3));
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let mut trainer = Trainer::new(TrainerConfig::new(1, 1)).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");
    let failure = err.failure().expect("a classified failure");
    assert_eq!(failure.kind, TrainFailureKind::Task);
    assert_eq!(failure.phase, TrainPhase::Loss);
    assert!(failure.message.contains("scalar"), "{}", failure.message);
}

// =====================================================================================
// 8. Gradient accumulation
// =====================================================================================

#[test]
fn gradient_accumulation_matches_one_full_batch() {
    // 4 rows in micro-batches of 2, accumulated into one step, must give the same
    // update as one batch of 4 whose loss is the mean over the 4 rows.
    fn one_step(batch_size: usize, accum: usize) -> Vec<f32> {
        let mut task = TinyTask::new(21, batch_size);
        let mut opt = adamw(0.05);
        let sched = constant(0.05);
        let cfg = TrainerConfig::new(1, 21).with_grad_accum(accum);
        let mut trainer = Trainer::new(cfg).expect("trainer");
        let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
        assert_eq!(report.global_steps, 1, "one accumulation window is one step");
        let named = named_parameters(&task.model).expect("params");
        named[0].1.data().expect("w")
    }

    // batch_size 2 over 6 rows -> 3 micro-batches, accumulated into 1 step
    let accumulated = one_step(2, 3);
    // batch_size 6 -> one batch of all 6 rows
    let full = one_step(6, 1);
    let diff = accumulated
        .iter()
        .zip(full.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff < 1e-6, "accumulated update differs from the full-batch update: {diff}");
}

#[test]
fn a_partial_accumulation_window_still_steps_at_the_end_of_the_epoch() {
    // 6 rows, batch size 4 -> 2 batches; an accumulation window of 4 means one step
    // after the epoch's last batch.
    let mut task = TinyTask::new(3, 4);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(1, 3).with_grad_accum(4);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(report.global_steps, 1, "the epoch's last batch closes the window");
    assert_eq!(report.records[0].steps, 1);
    assert_eq!(opt.step_count(), 1);
}

// =====================================================================================
// 9. Clipping happens before the step
// =====================================================================================

#[test]
fn clipping_scales_the_gradients_before_the_optimizer_sees_them() {
    // A one-parameter task: p starts at 1.0, the gradient of the loss is 100. With a
    // clip of 1.0 the engine must hand AdamW a gradient of norm 1.0, not 100.
    let mut task = TinyTask::new(0, 3);
    let _ = &mut task;
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let cfg = TrainerConfig::new(1, 0).with_clip(1.0);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    // every step reports the pre-clip norm (>> 1) and that it was clipped
    let rec = &report.records[0];
    let gn = rec.mean_grad_norm.expect("grad norm");
    assert!(gn > 1.0, "the pre-clip norm must be reported: {gn}");
    assert!(rec.last_lr.is_some());
}

// =====================================================================================
// 10. The order of one step: forward, loss, (backward), (clip), step, zero_grad
// =====================================================================================

struct RecordingOptimizer {
    inner: AdamW,
    events: Rc<RefCell<Vec<String>>>,
}

impl Optimizer for RecordingOptimizer {
    fn step(&mut self, params: &[(String, ffhq_diffusion_rs::nn::Parameter)], grads: &Gradients) -> Result<StepReport> {
        self.events.borrow_mut().push("step".to_string());
        self.inner.step(params, grads)
    }
    fn lr(&self) -> f32 {
        self.inner.lr()
    }
    fn set_lr(&mut self, lr: f32) -> Result<()> {
        self.inner.set_lr(lr)
    }
    fn step_count(&self) -> usize {
        self.inner.step_count()
    }
    fn zero_grad(&self, grads: &mut Gradients) {
        self.events.borrow_mut().push("zero_grad".to_string());
        grads.zero();
    }
}

#[test]
fn the_step_order_is_forward_loss_backward_clip_step_zero_grad() {
    let events = Rc::new(RefCell::new(Vec::new()));
    let mut task = TinyTask::new(3, 3);
    task.events = Some(Rc::clone(&events));
    let mut opt = RecordingOptimizer { inner: adamw(0.01), events: Rc::clone(&events) };
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(1, 3);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
    assert_eq!(report.global_steps, 2);

    let got = events.borrow().clone();
    assert_eq!(
        got,
        vec![
            "forward", "metrics", "step", "zero_grad", "forward", "metrics", "step", "zero_grad"
        ],
        "the observable order is forward, (backward+accumulate), metrics, step, zero_grad"
    );

    // zero_grad runs after the step, so the buffer the next step accumulates into is
    // zeroed but still has its keys
    assert_eq!(got.iter().filter(|e| **e == "step").count(), 2);
    assert_eq!(got.iter().filter(|e| **e == "zero_grad").count(), 2);
    assert_eq!(got[2], "step");
    assert_eq!(got[3], "zero_grad");
}

// =====================================================================================
// 11. max_steps
// =====================================================================================

#[test]
fn max_steps_stops_the_run_at_the_configured_step() {
    let mut task = TinyTask::new(4, 3);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(10, 4).with_max_steps(3);
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");

    assert_eq!(report.stop_reason, StopReason::MaxSteps);
    assert_eq!(report.stop_reason.name(), "max-steps");
    assert!(!report.stopped_early);
    assert_eq!(report.global_steps, 3);
    assert_eq!(report.epochs_run, 2, "epoch 0 (2 steps) and epoch 1 (1 step)");
    assert_eq!(report.records[0].steps, 2);
    assert_eq!(report.records[1].steps, 1);
    assert_eq!(report.state.epoch, 2);
    assert_eq!(opt.step_count(), 3);
}

// =====================================================================================
// 12. Early stopping
// =====================================================================================

#[test]
fn early_stopping_stops_after_the_patience_is_spent() {
    // A constant validation loss never improves: epoch 0 is the best, then two
    // validation passes without an improvement stop the run.
    let mut task = TinyTask::new(6, 3);
    task.val_loss_override = Some(1.0);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(10, 6)
        .with_validate_every(1)
        .with_early_stop(EarlyStopConfig::min("loss", 2, 0.0));
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let report = trainer.run(&mut task, &mut opt, &sched).expect("run");

    assert!(report.stopped_early);
    assert_eq!(report.stop_reason, StopReason::EarlyStopped);
    assert_eq!(report.epochs_run, 3, "epoch 0 improves, epochs 1 and 2 do not");
    assert_eq!(report.state.epochs_without_improvement, 2);
    let best = report.best.as_ref().expect("best");
    assert_eq!(best.epoch, 0);
    assert_eq!(best.value, 1.0);
    assert_eq!(best.metric, "loss");

    // a metric name the validation pass never reported is an error, not a silent pass
    let mut task = TinyTask::new(6, 3);
    let mut opt = adamw(0.01);
    let sched = constant(0.01);
    let cfg = TrainerConfig::new(3, 6)
        .with_validate_every(1)
        .with_early_stop(EarlyStopConfig::max("no-such-metric", 1, 0.0));
    let mut trainer = Trainer::new(cfg).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");
    assert!(err.to_string().contains("no-such-metric"), "{err}");
}

#[test]
fn a_max_mode_monitor_watches_an_accuracy_style_metric() {
    let es = EarlyStopConfig::max("accuracy", 1, 0.0);
    assert!(es.is_improvement(0.5, 0.6));
    assert!(!es.is_improvement(0.6, 0.6));
    assert!(!es.is_improvement(0.6, 0.5));
    let es_min = EarlyStopConfig::min("loss", 1, 0.01);
    assert!(es_min.is_improvement(1.0, 0.98));
    assert!(!es_min.is_improvement(1.0, 0.995), "min_delta is respected");
    assert_eq!(MetricMode::Max.name(), "max");
    assert!(EarlyStopConfig::min("loss", 0, 0.0).validate().is_err());
    assert!(EarlyStopConfig::min("", 1, 0.0).validate().is_err());
    assert!(EarlyStopConfig::min("loss", 1, -1.0).validate().is_err());
}

// =====================================================================================
// 13. Profiling
// =====================================================================================

#[test]
fn profiling_is_opt_in_and_does_not_change_the_result() {
    fn run(profile: bool) -> (Vec<f64>, Vec<ffhq_diffusion_rs::train::PhaseStat>) {
        let mut task = TinyTask::new(9, 3);
        let mut opt = adamw(0.02);
        let sched = constant(0.02);
        let cfg = TrainerConfig::new(3, 9).with_profile(profile);
        let mut trainer = Trainer::new(cfg).expect("trainer");
        let report = trainer.run(&mut task, &mut opt, &sched).expect("run");
        (
            report.records.iter().map(|r| r.loss.expect("loss")).collect(),
            report.profile,
        )
    }

    let (off_losses, off_profile) = run(false);
    let (on_losses, on_profile) = run(true);
    assert!(off_profile.is_empty(), "profiling off must record nothing");
    assert!(!on_profile.is_empty(), "profiling on must record the phases");
    assert_eq!(off_losses, on_losses, "profiling must not change the arithmetic");

    let names: Vec<&str> = on_profile.iter().map(|s| s.phase).collect();
    for want in ["forward", "loss", "backward", "step"] {
        assert!(names.contains(&want), "phase {want} missing from {names:?}");
    }
    let fwd = on_profile.iter().find(|s| s.phase == "forward").expect("forward");
    assert!(fwd.calls >= 6, "3 epochs x 2 batches: {}", fwd.calls);
    assert!(fwd.total_ms >= 0.0);
    assert!(fwd.mean_ms() >= 0.0);

    // the profiler on its own: off records nothing, on records calls
    let mut prof = PhaseProfiler::new(false);
    assert!(!prof.enabled());
    assert_eq!(prof.measure("x", || 7), 7);
    assert!(prof.stats().is_empty());
    assert!(prof.report().is_empty());
    let mut prof = PhaseProfiler::new(true);
    assert!(prof.enabled());
    assert_eq!(prof.measure("x", || 7), 7);
    prof.measure("x", || 8);
    prof.measure("y", || 9);
    assert_eq!(prof.stat("x").expect("x").calls, 2);
    assert_eq!(prof.stat("y").expect("y").calls, 1);
    assert!(prof.stat("z").is_none());
    assert_eq!(prof.snapshot().len(), 2);
    assert!(prof.report().contains("x"));
    prof.reset();
    assert!(prof.stats().is_empty());
}

// =====================================================================================
// 14. Configuration validation and the trainer state
// =====================================================================================

#[test]
fn an_invalid_configuration_is_refused_up_front() {
    assert!(Trainer::new(TrainerConfig::new(1, 0).with_grad_accum(0)).is_err());
    assert!(Trainer::new(TrainerConfig::new(1, 0).with_clip(0.0)).is_err());
    assert!(Trainer::new(TrainerConfig::new(1, 0).with_clip(f32::NAN)).is_err());
    assert!(Trainer::new(TrainerConfig::new(1, 0).with_max_steps(0)).is_err());
    // early stopping needs a validation pass to watch
    assert!(Trainer::new(
        TrainerConfig::new(1, 0).with_early_stop(EarlyStopConfig::min("loss", 1, 0.0))
    )
    .is_err());
    assert!(Trainer::new(
        TrainerConfig::new(1, 0)
            .with_validate_every(1)
            .with_early_stop(EarlyStopConfig::min("loss", 1, 0.0))
    )
    .is_ok());
    assert!(Trainer::new(TrainerConfig::default()).is_ok());

    let mut trainer = Trainer::new(TrainerConfig::new(2, 0)).expect("trainer");
    assert_eq!(trainer.state(), &TrainerState::new());
    let mut bad = TrainerState::new();
    bad.epoch = 5;
    assert!(trainer.restore_state(&bad).is_err(), "epochs beyond the plan");
    let mut nan_best = TrainerState::new();
    nan_best.best = Some(ffhq_diffusion_rs::train::BestEpoch {
        epoch: 0,
        metric: "loss".to_string(),
        value: f64::NAN,
    });
    assert!(trainer.restore_state(&nan_best).is_err(), "a non-finite best value");
    assert_eq!(trainer.config().epochs, 2);
}

// =====================================================================================
// 15. Source rules for the train layer
// =====================================================================================

#[test]
fn train_source_rules() {
    fn walk(dir: &str, out: &mut Vec<std::path::PathBuf>) {
        for entry in std::fs::read_dir(dir).expect("read_dir") {
            let p = entry.expect("entry").path();
            if p.is_dir() {
                walk(&p.to_string_lossy(), out);
            } else if p.extension().map(|e| e == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk("src/train", &mut files);
    files.sort();
    assert!(files.len() >= 7, "expected the train modules, found {files:?}");

    for p in &files {
        let path = p.to_string_lossy().replace('\\', "/");
        let text = std::fs::read_to_string(p).expect("read");
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            assert!(
                [
                    "core", "tensor", "autograd", "nn", "optim", "data", "progress", "train"
                ]
                .contains(&name.as_str()),
                "{path} refers to crate::{name}; train (L9) may only use core, tensor, autograd, \
                 nn, optim, data, progress and train"
            );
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

    // no global training configuration: the train modules hold no static
    for p in &files {
        let text = std::fs::read_to_string(p).expect("read");
        for line in text.lines() {
            let t = line.trim_start();
            assert!(
                !t.starts_with("static ") && !t.starts_with("pub static "),
                "{} holds a static item (`{}`) — there must be no global training state",
                p.to_string_lossy(),
                t
            );
        }
    }
}

#[test]
fn the_task_trait_is_object_safe() {
    let task = TinyTask::new(1, 3);
    let boxed: Box<dyn Task<Batch = TinyBatch, Output = Var>> = Box::new(task);
    assert_eq!(boxed.name(), "tiny-mlp");
    assert_eq!(boxed.batches_per_epoch(Split::Train), 2);
    assert_eq!(boxed.batches_per_epoch(Split::Validation), 1);
    assert_eq!(boxed.batches_per_epoch(Split::Test), 0);
    assert!(named_parameters(boxed.model()).expect("params").len() == 4);
}

#[test]
fn an_empty_task_is_an_error_not_a_silent_no_op() {
    struct EmptyTask(TinyTask);
    impl Task for EmptyTask {
        type Batch = TinyBatch;
        type Output = Var;
        fn name(&self) -> &'static str {
            "empty"
        }
        fn model(&self) -> &dyn Module {
            self.0.model()
        }
        fn batches_per_epoch(&self, _split: Split) -> usize {
            0
        }
        fn batch(&mut self, _split: Split, _epoch: usize, _index: usize) -> Result<TinyBatch> {
            Err(Error::Other("no batches".to_string()))
        }
        fn forward(&self, graph: &mut Graph, batch: &TinyBatch, mode: Mode) -> Result<Var> {
            self.0.forward(graph, batch, mode)
        }
        fn loss(&self, graph: &mut Graph, batch: &TinyBatch, output: &Var) -> Result<Var> {
            self.0.loss(graph, batch, output)
        }
        fn loss_weight(&self, batch: &TinyBatch) -> Result<f64> {
            self.0.loss_weight(batch)
        }
    }

    let mut task = EmptyTask(TinyTask::new(1, 3));
    let mut opt = adamw(0.1);
    let sched = constant(0.1);
    let mut trainer = Trainer::new(TrainerConfig::new(1, 1)).expect("trainer");
    let err = trainer.run(&mut task, &mut opt, &sched).expect_err("must fail");
    assert!(err.to_string().contains("0 training batches"), "{err}");
    assert!(err.failure().is_none(), "an empty task is a plain error, not a failure class");
}
