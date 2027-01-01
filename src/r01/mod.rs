//! R01 minimal pilot — linear equation transformation.
//!
//! The smallest credible experiment on sequential equation control and structural
//! generalization (research specification: `reasoning/R01_MINIMAL_PILOT.md` in the
//! research repository). One domain only: one-variable linear equations as term
//! multisets on two sides of an equality.
//!
//! | file | what |
//! | --- | --- |
//! | `equation.rs` | `State`, `Term`, the four `Action`s, legality, the production executor |
//! | `solver.rs` | the deterministic reference solver, the handwritten policy, the independent verifier |
//! | `generator.rs` | the frozen dataset (5,000 / 500 / 500), split disjointness, digests, presentations |
//! | `features.rs` | the model-visible encoding of a state and its candidate actions |
//! | `policy.rs` | the two small learned policies (order-sensitive MLP, permutation-aware set encoder) |
//! | `run.rs` | teacher-forced pairs, training, rollout metrics |
//!
//! The driver is the binary `r01_pilot` (`cargo run --release --bin r01_pilot`); the
//! tests are `tests/r01_pilot.rs`.
//!
//! Nothing here touches the historical MicroMind/K2 code, the GPU path or the rest of
//! the framework: it uses `core::error`, `reasoning::rational` (exact rationals),
//! `data::sampler::SplitMix64` (the RNG), `k2::sha256` (digests) and the F03/F07
//! autograd + AdamW to train the policies.

pub mod equation;
pub mod features;
pub mod generator;
pub mod policy;
pub mod run;
pub mod solver;
