//! F15 — evaluation and scaling: dataset volumes, model sweeps, reasoning metrics, statistics.
//!
//! F14 built one small reasoning model and measured that it **memorises** (train exact
//! 0.49–0.74, held-out exact 0.000–0.036 on 53 training problems). F15 asks the next
//! question the programme needs: *does anything change when the data and the model get
//! bigger, and by how much, measured with uncertainty?* This layer is the instrument for
//! that question. It trains nothing new — it uses the F14 model, the F14 task and the F09
//! trainer — and it reports what it measured, including the cases where the answer is
//! "no measurable change".
//!
//! | file | contents |
//! | --- | --- |
//! | `hardware.rs` | runtime capability detection (CPU threads, host memory, CUDA device), [`hardware::SafeDefaults`] and the resource arithmetic |
//! | `volume.rs` | staged dataset volumes, their statistics (unique canonical problems, template families, domain balance, difficulty distribution, generator rejection rates, contamination) and the frozen benchmark suite |
//! | `metrics.rs` | the extended reasoning metrics: exact match, calibration, consistency under permutation/paraphrase, difficulty extrapolation, per-domain/per-template, error taxonomy |
//! | `stats.rs` | multiple seeds, bootstrap confidence intervals, paired differences, Wilson intervals |
//! | `sweep.rs` | the model-scaling sweep over width, depth, latent iterations, context length and memory slots, at matched steps and matched compute |
//! | `report.rs` | the resource report and the evidence-based next-scale-step decision |
//!
//! ## What this layer claims
//!
//! Every number it produces is a **measurement on the machine that ran it**, with its
//! command recorded in `docs/SCALING_CONTRACT.md` §7. Nothing here claims a reasoning
//! capability, a GPU number, or an improvement that the paired bootstrap does not
//! support. A difference whose confidence interval contains zero is reported as "not
//! distinguishable from noise", never as an improvement.
//!
//! ## Layering
//!
//! `scaling` imports `core`, `tensor`, `autograd`, `nn`, `optim`, `train`, `data`,
//! `reasoning`, `reasoning_arch`, `backend` (capability detection only) and itself. It
//! contains no `unsafe`, no `std::env`, no `static mut`, no `thread_local`, no `panic!`,
//! no `.unwrap(` / `.expect(`; `tests/scaling.rs::scaling_source_rules` asserts this over
//! every file in `src/scaling/`.

pub mod hardware;
pub mod metrics;
pub mod report;
pub mod stats;
pub mod sweep;
pub mod volume;
