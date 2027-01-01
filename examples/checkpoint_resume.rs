//! F16 — checkpoint save / load / resume, proved bit-identical.
//!
//! ```text
//! cargo run --example checkpoint_resume
//! ```
//!
//! It runs the same 6-epoch training twice:
//!
//! * **reference** — one uninterrupted `Trainer::run` over epochs 0..6;
//! * **split** — 3 epochs, a `Checkpoint` on disk (model tensors + AdamW moments + the
//!   `TrainingState` scalars), then a *fresh* model, a *fresh* optimizer and a *fresh*
//!   trainer restored from that file and 3 more epochs.
//!
//! The per-epoch losses of the two runs must be equal, exactly. That is the property the
//! checkpoint format is there for: a resumed run continues the interrupted run, it does
//! not start a similar one.
//!
//! **CPU only** and deterministic: no GPU, no clock, no environment, no global state.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::checkpoint::load::{DeviceMap, LoadOptions};
use ffhq_diffusion_rs::checkpoint::{
    load_state_dict_partial, Checkpoint, StateDict, TrainingState,
};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::data::dataset::Split;
use ffhq_diffusion_rs::nn::layers::{Layer, Linear, LinearConfig, Sequential, Silu};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode};
use ffhq_diffusion_rs::nn::{named_parameters, Module};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, AdamWSlot, AdamWState, ConstantLr};
use ffhq_diffusion_rs::tensor::Tensor;
use ffhq_diffusion_rs::train::{Trainer, TrainerConfig, TrainerState};

const X: [f32; 12] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, -0.5, 0.5, -1.0, -0.25, 0.75];
const Y: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];

/// The model: 2 -> 4 -> 1, silu hidden. Built fresh from a seed every time.
fn model() -> Result<Sequential> {
    Ok(Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 4), 7)?))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(4, 1), 11)?)))
}

/// The whole training set as one batch: 6 rows, one batch per epoch.
struct OneBatch {
    model: Sequential,
}

impl ffhq_diffusion_rs::train::Task for OneBatch {
    type Batch = (Vec<f32>, Vec<f32>, usize);
    type Output = Var;

    fn name(&self) -> &'static str {
        "one-batch-mlp"
    }

    fn model(&self) -> &dyn Module {
        &self.model
    }

    fn batches_per_epoch(&self, split: Split) -> usize {
        match split {
            Split::Train | Split::Validation => 1,
            Split::Test => 0,
        }
    }

    fn batch(&mut self, _split: Split, _epoch: usize, index: usize) -> Result<Self::Batch> {
        if index != 0 {
            return Err(ffhq_diffusion_rs::core::error::Error::Shape(format!(
                "batch index {index} out of range"
            )));
        }
        Ok((X.to_vec(), Y.to_vec(), 6usize))
    }

    fn forward(&self, graph: &mut Graph, batch: &Self::Batch, _mode: Mode) -> Result<Var> {
        let x = graph.leaf(Tensor::from_vec(Shape::new(vec![batch.2, 2]), batch.0.clone())?, false);
        let mut ctx = ForwardCtx::new(graph);
        self.model.forward_var(&mut ctx, &x)
    }

    fn loss(&self, graph: &mut Graph, batch: &Self::Batch, output: &Var) -> Result<Var> {
        let target = graph.leaf(Tensor::from_vec(Shape::new(vec![batch.2, 1]), batch.1.clone())?, false);
        let neg = graph.mul_scalar(&target, -1.0)?;
        let diff = graph.add(output, &neg)?;
        let sq = graph.mul(&diff, &diff)?;
        graph.mean(&sq)
    }

    fn loss_weight(&self, batch: &Self::Batch) -> Result<f64> {
        Ok(batch.2 as f64)
    }
}

/// Write the model tensors, the AdamW moments and the `TrainingState` scalars to `path`.
fn save(path: &str, task: &OneBatch, optim: &AdamW, trainer: &Trainer, seed: u64) -> Result<()> {
    let mut ck = Checkpoint::new();
    ck.set_config("model", "one-batch-mlp");
    ck.set_config("hidden", "4");
    ck.state = StateDict::from_module(&task.model)?;

    let opt_state = optim.state();
    for slot in &opt_state.slots {
        ck.state.insert(
            &format!("optimizer.m.{}", slot.name),
            slot.shape.clone(),
            slot.m.clone(),
        )?;
        ck.state.insert(
            &format!("optimizer.v.{}", slot.name),
            slot.shape.clone(),
            slot.v.clone(),
        )?;
    }

    let st = trainer.state();
    let scalars = TrainingState {
        epoch: st.epoch,
        global_step: st.global_step,
        best_epoch: st.best.as_ref().map(|b| b.epoch),
        best_metric: st.best.as_ref().map(|b| b.metric.clone()),
        best_value: st.best.as_ref().map(|b| b.value),
        epochs_without_improvement: st.epochs_without_improvement,
        optimizer_step: opt_state.step,
        optimizer_lr: opt_state.lr,
        rng_state: 0,
        data_epoch: st.epoch,
        data_cursor: 0,
        seed,
        scheduler: None,
    }
    .with_scheduler("constant_lr", &[("lr", "0.05".to_string())]);
    scalars.write_into(&mut ck)?;
    ck.write_to(path)
}

/// Read it back into a fresh model, a fresh optimizer and a fresh trainer state.
fn restore(
    path: &str,
    task: &OneBatch,
    optim: &mut AdamW,
) -> Result<(TrainingState, Vec<String>)> {
    let ck = Checkpoint::read_from(path)?;
    let report = load_state_dict_partial(&task.model, &ck.state, &DeviceMap::cpu())?;
    if !report.missing.is_empty() {
        return Err(ffhq_diffusion_rs::core::error::Error::Format(format!(
            "checkpoint is missing {:?}",
            report.missing
        )));
    }
    let mut slots = Vec::new();
    for (name, _) in named_parameters(&task.model)? {
        let m = ck.state.get(&format!("optimizer.m.{name}")).ok_or_else(|| {
            ffhq_diffusion_rs::core::error::Error::Format(format!("no optimizer.m.{name}"))
        })?;
        let v = ck.state.get(&format!("optimizer.v.{name}")).ok_or_else(|| {
            ffhq_diffusion_rs::core::error::Error::Format(format!("no optimizer.v.{name}"))
        })?;
        slots.push(AdamWSlot { name, shape: m.shape.clone(), m: m.data.clone(), v: v.data.clone() });
    }
    let st = TrainingState::read_from(&ck)?;
    optim.load_state(&AdamWState { step: st.optimizer_step, lr: st.optimizer_lr, slots })?;
    Ok((st, report.unexpected))
}

fn trainer_state_of(st: &TrainingState) -> TrainerState {
    TrainerState {
        epoch: st.epoch,
        global_step: st.global_step,
        best: None,
        epochs_without_improvement: st.epochs_without_improvement,
    }
}

fn main() -> Result<()> {
    let seed = 3u64;
    let epochs = 6usize;
    let path = std::env::temp_dir()
        .join("micromind_checkpoint_resume.chk")
        .to_string_lossy()
        .to_string();

    // ---------------------------------------------------------------------------------
    // 1. the reference run: 6 uninterrupted epochs
    // ---------------------------------------------------------------------------------
    let mut ref_task = OneBatch { model: model()? };
    let mut ref_opt = AdamW::new(AdamWConfig::new(0.05))?;
    let sched = ConstantLr::new(0.05)?;
    let mut ref_trainer = Trainer::new(TrainerConfig::new(epochs, seed))?;
    let ref_report = ref_trainer.run(&mut ref_task, &mut ref_opt, &sched)?;
    let ref_losses: Vec<f64> = ref_report.records.iter().map(|r| r.loss.unwrap_or(f64::NAN)).collect();
    println!("reference losses: {ref_losses:?}");

    // ---------------------------------------------------------------------------------
    // 2. the split run: 3 epochs, a checkpoint, then 3 more epochs from a fresh state
    // ---------------------------------------------------------------------------------
    let mut task = OneBatch { model: model()? };
    let mut opt = AdamW::new(AdamWConfig::new(0.05))?;
    let mut trainer = Trainer::new(TrainerConfig::new(3, seed))?;
    let first = trainer.run(&mut task, &mut opt, &sched)?;
    println!(
        "after 3 epochs: global_step={} epoch={} loss={:.6}",
        first.global_steps,
        first.state.epoch,
        first.records.last().and_then(|r| r.loss).unwrap_or(f64::NAN)
    );

    save(&path, &task, &opt, &trainer, seed)?;
    let bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    println!("wrote {path} ({bytes} bytes)");

    // a *fresh* model, optimizer and trainer — nothing carried over in memory
    let mut task2 = OneBatch { model: model()? };
    let mut opt2 = AdamW::new(AdamWConfig::new(0.05))?;
    let (st, unexpected) = restore(&path, &task2, &mut opt2)?;
    println!(
        "restored: epoch={} global_step={} optimizer_step={} lr={} unexpected_keys={:?}",
        st.epoch, st.global_step, st.optimizer_step, st.optimizer_lr, unexpected
    );
    assert!(unexpected.iter().all(|k| k.starts_with("optimizer.")), "{unexpected:?}");

    let mut trainer2 = Trainer::new(TrainerConfig::new(epochs, seed))?;
    trainer2.restore_state(&trainer_state_of(&st))?;
    let second = trainer2.run(&mut task2, &mut opt2, &sched)?;
    println!(
        "resumed: epochs_run={} (epochs {}-{})",
        second.epochs_run,
        second.records.first().map(|r| r.epoch).unwrap_or(0),
        second.records.last().map(|r| r.epoch).unwrap_or(0)
    );

    // ---------------------------------------------------------------------------------
    // 3. the resumed run must be the interrupted run, exactly
    // ---------------------------------------------------------------------------------
    let mut split_losses: Vec<f64> = first.records.iter().map(|r| r.loss.unwrap_or(f64::NAN)).collect();
    split_losses.extend(second.records.iter().map(|r| r.loss.unwrap_or(f64::NAN)));
    println!("split     losses: {split_losses:?}");
    assert_eq!(
        ref_losses, split_losses,
        "a resumed run must reproduce the uninterrupted run's losses exactly"
    );
    println!("ok: the resumed run is bit-identical to the uninterrupted run");

    // ---------------------------------------------------------------------------------
    // 4. a strict load refuses a checkpoint whose keys do not match the model
    // ---------------------------------------------------------------------------------
    let ck = Checkpoint::read_from(&path)?;
    let strict_model = Sequential::new()
        .push(Box::new(Linear::new(LinearConfig::new(2, 3), 7)?))
        .push(Box::new(Silu::new()))
        .push(Box::new(Linear::new(LinearConfig::new(3, 1), 11)?));
    match ck.load_state_into(&strict_model, &LoadOptions::strict()) {
        Ok(_) => println!("strict load into a different model succeeded (unexpected)"),
        Err(e) => println!("strict load into a different model -> {} ({})", e.kind(), e.message()),
    }
    Ok(())
}
