//! R2-14 — continual learning and catastrophic forgetting.
//!
//! Three established R2 task families with independent exact checkers are learned **in a
//! fixed order, one domain at a time** by one shared model, and the accuracy on every
//! domain is measured after each step:
//!
//! | step | domain | instance source | checker |
//! | --- | --- | --- | --- |
//! | 1 | `algo` (R2-08) | `transfer_gen::algo_manifest` | `alg_check` (independent trace checker) |
//! | 2 | `proof` (R2-04) | `transfer_gen::proof_manifest` | `proof_check` / `proof_learn::evaluate` |
//! | 3 | `algebra` (R2-03) | `transfer_gen::algebra_manifest` | `expr_d_learn::evaluate` (independent derivation checker) |
//!
//! The model is the R2-09 shared typed-action scorer [`transfer::Net`]: one 48-unit tanh
//! trunk over the 58-wide candidate vector and **one read-out head per domain**
//! (`tied = false`, 2979 parameters). The same class and the same parameter count are used
//! in every condition.
//!
//! ## Conditions
//!
//! * `sequential` — one shared model, trained on domain 1 only, then domain 2 only, then
//!   domain 3 only; every step is `epochs` epochs over that domain's training samples.
//!   No future-domain sample is ever read.
//! * `joint` — one shared model trained on the union of the three training sets for the
//!   **same number of sample updates** (epochs over the union = the sum of the sequential
//!   steps). The upper reference.
//! * `specialist` — one fresh model per domain, trained on that domain only.
//! * `replay` — the sequential protocol plus a small replay buffer: at step `d` the
//!   training set is the new domain's samples plus `REPLAY_PER_DOMAIN` samples of every
//!   already-seen domain. Its extra storage (samples and bytes) and its extra sample
//!   updates are counted.
//!
//! ## Metrics (Lopez-Paz & Ranzato)
//!
//! With `R[i][j]` the success on domain `j` after the first `i` domains were learned
//! (`R[0]` is the untrained model, `T = 3`):
//!
//! * `ACC = mean_j R[T][j]` — the average retained performance;
//! * `BWT = mean_{j<T-1} (R[T][j] - R[j+1][j])` — backward transfer (negative = forgetting);
//! * `FWT = mean_{j>0} (R[j][j] - R[0][j])` — forward transfer against the untrained baseline;
//! * `forgetting = mean_{j<T-1} (max_{i<=T} R[i][j] - R[T][j])`.

use super::alg::Instance as AlgInstance;
use super::expr_d_gen::InstanceD;
use super::proof_gen::InstanceP;
use super::transfer::{self, Domain, Net, Sample};
use super::transfer_gen;

/// Number of domains.
pub const NDOM: usize = 3;
/// The fixed learning order: algo, then proof, then algebra.
pub const ORDER: [Domain; NDOM] = [Domain::Algo, Domain::Proof, Domain::Algebra];
/// Training epochs per domain step.
pub const EPOCHS: usize = 20;
/// Learning rate.
pub const LR: f64 = 0.05;
/// Replay buffer size per already-seen domain (samples).
pub const REPLAY_PER_DOMAIN: usize = 120;
/// Cap on the R2-08 training samples (as in R2-09).
pub const ALGO_SAMPLE_CAP: usize = 3000;
/// Cap on the R2-04 training samples.
pub const PROOF_SAMPLE_CAP: usize = 1200;
/// Cap on the R2-03 training samples.
pub const ALGEBRA_SAMPLE_CAP: usize = 1500;
/// Cap on the R2-04 training instances used for sampling.
pub const PROOF_INSTANCE_CAP: usize = 120;

/// The held-out and test sets of the three domains.
pub struct TestSets {
    /// R2-08 test instances.
    pub algo: Vec<AlgInstance>,
    /// R2-04 validation instances.
    pub proof: Vec<InstanceP>,
    /// R2-03 test instances.
    pub algebra: Vec<InstanceD>,
    /// R2-08 held-out composition (size + topology holdout).
    pub algo_hard: Vec<AlgInstance>,
    /// R2-04 held-out composition (proof depth + formula composition).
    pub proof_hard: Vec<InstanceP>,
    /// R2-03 hard subset of the test split.
    pub algebra_hard: Vec<InstanceD>,
}

impl TestSets {
    /// Evaluate a model on the three held-out splits (or the three hard splits).
    /// The result is indexed by [`Domain::id`].
    pub fn eval(&self, net: &Net, hard: bool) -> [f64; NDOM] {
        let algo: Vec<&AlgInstance> = if hard {
            self.algo_hard.iter().collect()
        } else {
            self.algo.iter().collect()
        };
        let proof: Vec<&InstanceP> = if hard {
            self.proof_hard.iter().collect()
        } else {
            self.proof.iter().collect()
        };
        let algebra: Vec<&InstanceD> = if hard {
            self.algebra_hard.iter().collect()
        } else {
            self.algebra.iter().collect()
        };
        [
            transfer::eval_algo(net, &algo).success_rate(),
            transfer::eval_proof(net, &proof).success_rate(),
            transfer::eval_algebra(net, &algebra).success_rate(),
        ]
    }

    /// The sizes of the six evaluation sets.
    pub fn sizes(&self) -> [usize; 6] {
        [
            self.algo.len(),
            self.proof.len(),
            self.algebra.len(),
            self.algo_hard.len(),
            self.proof_hard.len(),
            self.algebra_hard.len(),
        ]
    }
}

/// The frozen data of the experiment.
pub struct Suite {
    /// Training samples per domain, indexed by [`Domain::id`].
    pub train: [Vec<Sample>; NDOM],
    /// The held-out sets.
    pub test: TestSets,
    /// A digest of each domain's training samples (to show the sets are disjoint).
    pub digests: [String; NDOM],
}

/// Build the frozen suite: the R2-09 manifests, the imitation samples of the training
/// splits and the held-out evaluation sets.
pub fn build_suite() -> Suite {
    let algo_m = transfer_gen::algo_manifest();
    let proof_m = transfer_gen::proof_manifest();
    let alg_m = transfer_gen::algebra_manifest();

    // ---- training samples (training splits only) ---------------------------------
    let algo_train: Vec<AlgInstance> = transfer_gen::algo_split(&algo_m, "train")
        .into_iter()
        .cloned()
        .collect();
    let mut s_algo = transfer::algo_samples(&algo_train, 1, 0x5239_0001);
    s_algo.truncate(ALGO_SAMPLE_CAP);

    let proof_train: Vec<InstanceP> = transfer_gen::proof_split(&proof_m, "train")
        .into_iter()
        .take(PROOF_INSTANCE_CAP)
        .cloned()
        .collect();
    let s_proof = transfer::proof_samples(&proof_train, PROOF_SAMPLE_CAP);

    let s_alg = transfer::algebra_samples(&alg_m.train, ALGEBRA_SAMPLE_CAP);

    // ---- held-out evaluation sets ------------------------------------------------
    let mut algo_hard: Vec<AlgInstance> = transfer_gen::algo_split(&algo_m, "size_holdout")
        .into_iter()
        .cloned()
        .collect();
    algo_hard.extend(
        transfer_gen::algo_split(&algo_m, "topology_holdout")
            .into_iter()
            .cloned(),
    );
    let mut proof_hard: Vec<InstanceP> = transfer_gen::proof_split(&proof_m, "proof_depth_holdout")
        .into_iter()
        .cloned()
        .collect();
    proof_hard.extend(
        transfer_gen::proof_split(&proof_m, "formula_composition_holdout")
            .into_iter()
            .cloned(),
    );
    let algebra_hard = transfer_gen::algebra_hard_subset(&alg_m.test);

    let digests = [
        sample_digest(&s_algo),
        sample_digest(&s_proof),
        sample_digest(&s_alg),
    ];

    Suite {
        train: [s_algo, s_proof, s_alg],
        test: TestSets {
            algo: transfer_gen::algo_split(&algo_m, "test")
                .into_iter()
                .cloned()
                .collect(),
            proof: transfer_gen::proof_split(&proof_m, "val")
                .into_iter()
                .cloned()
                .collect(),
            algebra: alg_m.test.clone(),
            algo_hard,
            proof_hard,
            algebra_hard,
        },
        digests,
    }
}

/// A digest of a sample set (its domain, candidate count and target).
pub fn sample_digest(samples: &[Sample]) -> String {
    let mut texts: Vec<String> = samples
        .iter()
        .map(|s| {
            format!(
                "{:?}|{}|{:?}|{:.4}",
                s.domain,
                s.feats.len(),
                s.target,
                s.feats.first().map(|f| f.iter().sum::<f64>()).unwrap_or(0.0)
            )
        })
        .collect();
    texts.sort();
    super::rep::digest(&texts)
}

// ---------------------------------------------------------------------------------
// the training conditions
// ---------------------------------------------------------------------------------

/// The accuracy matrix: `r[i][j]` is the success on domain `j` after the first `i`
/// domains of [`ORDER`] were learned (`r[0]` is the untrained model).
pub type Matrix = [[f64; NDOM]; NDOM + 1];

/// One training step of a condition.
#[derive(Clone, Debug)]
pub struct StepLog {
    /// Step index (0-based).
    pub step: usize,
    /// The domain learned at this step.
    pub domain: usize,
    /// Sample updates performed.
    pub updates: usize,
    /// Samples in the training set of this step.
    pub samples: usize,
    /// Replay samples mixed in (0 for the conditions without replay).
    pub replay: usize,
    /// The domain ids of every sample used at this step (sorted, deduplicated).
    pub domains_seen: Vec<usize>,
}

/// The result of one condition on one seed.
pub struct Run {
    /// The final model.
    pub net: Net,
    /// The accuracy matrix (rows 0..=steps).
    pub matrix: Matrix,
    /// The per-step log.
    pub log: Vec<StepLog>,
    /// Total sample updates.
    pub updates: usize,
    /// Total replay samples used.
    pub replay_used: usize,
    /// Bytes of replay storage held.
    pub replay_bytes: usize,
}

/// The size in bytes of one sample (its feature matrix and target).
pub fn sample_bytes(s: &Sample) -> usize {
    let rows = s.feats.len();
    let cols = s.feats.first().map(|f| f.len()).unwrap_or(0);
    rows * cols * 8 + s.target.len() * 8 + 8
}

fn domains_of(samples: &[Sample]) -> Vec<usize> {
    let mut v: Vec<usize> = samples.iter().map(|s| s.domain.id()).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The sequential condition: one shared model, one domain at a time, in [`ORDER`].
pub fn sequential(seed: u64, suite: &Suite, epochs: usize, lr: f64) -> Run {
    let mut net = Net::init(seed, false);
    let mut matrix = [[0.0f64; NDOM]; NDOM + 1];
    matrix[0] = suite.test.eval(&net, false);
    let mut log = Vec::new();
    for step in 0..NDOM {
        let d = ORDER[step].id();
        let samples = &suite.train[d];
        transfer::train_into(&mut net, samples, epochs, lr, seed ^ (step as u64 + 1));
        matrix[step + 1] = suite.test.eval(&net, false);
        log.push(StepLog {
            step,
            domain: d,
            updates: epochs * samples.len(),
            samples: samples.len(),
            replay: 0,
            domains_seen: domains_of(samples),
        });
    }
    let updates = log.iter().map(|l| l.updates).sum();
    Run {
        net,
        matrix,
        log,
        updates,
        replay_used: 0,
        replay_bytes: 0,
    }
}

/// The joint condition: one shared model on the union of all training sets, with the same
/// number of sample updates as the sequential condition.
pub fn joint(seed: u64, suite: &Suite, epochs: usize, lr: f64) -> Run {
    let mut all: Vec<Sample> = Vec::new();
    for d in 0..NDOM {
        all.extend(suite.train[d].iter().cloned());
    }
    let mut net = Net::init(seed, false);
    let mut matrix = [[0.0f64; NDOM]; NDOM + 1];
    matrix[0] = suite.test.eval(&net, false);
    transfer::train_into(&mut net, &all, epochs, lr, seed);
    // the joint model has no learning sequence: its accuracy fills rows 1..=T, so that
    // `acc` reads the final row and `bwt` is exactly zero (nothing is learned in order)
    let row = suite.test.eval(&net, false);
    for i in 1..=NDOM {
        matrix[i] = row;
    }
    let log = vec![StepLog {
        step: 0,
        domain: usize::MAX,
        updates: epochs * all.len(),
        samples: all.len(),
        replay: 0,
        domains_seen: domains_of(&all),
    }];
    let updates = epochs * all.len();
    Run {
        net,
        matrix,
        log,
        updates,
        replay_used: 0,
        replay_bytes: 0,
    }
}

/// A specialist: one fresh model trained on one domain only.
pub fn specialist(seed: u64, suite: &Suite, dom: usize, epochs: usize, lr: f64) -> Run {
    let samples = &suite.train[dom];
    let mut net = Net::init(seed, false);
    let mut matrix = [[0.0f64; NDOM]; NDOM + 1];
    matrix[0] = suite.test.eval(&net, false);
    transfer::train_into(&mut net, samples, epochs, lr, seed);
    let row = suite.test.eval(&net, false);
    for i in 1..=NDOM {
        matrix[i] = row;
    }
    let log = vec![StepLog {
        step: 0,
        domain: dom,
        updates: epochs * samples.len(),
        samples: samples.len(),
        replay: 0,
        domains_seen: domains_of(samples),
    }];
    Run {
        net,
        matrix,
        log,
        updates: epochs * samples.len(),
        replay_used: 0,
        replay_bytes: 0,
    }
}

/// The replay buffer of one domain: the first `r` training samples of that domain
/// (a deterministic, fixed-size buffer).
pub fn replay_buffer(suite: &Suite, dom: usize, r: usize) -> Vec<Sample> {
    suite.train[dom].iter().take(r).cloned().collect()
}

/// The replay condition: the sequential protocol plus a replay buffer of `r` samples per
/// already-seen domain.
pub fn replay(seed: u64, suite: &Suite, epochs: usize, lr: f64, r: usize) -> Run {
    let mut net = Net::init(seed, false);
    let mut matrix = [[0.0f64; NDOM]; NDOM + 1];
    matrix[0] = suite.test.eval(&net, false);
    let mut log = Vec::new();
    let mut buffer: Vec<Sample> = Vec::new();
    let mut bytes = 0usize;
    for step in 0..NDOM {
        let d = ORDER[step].id();
        let mut set: Vec<Sample> = suite.train[d].clone();
        set.extend(buffer.iter().cloned());
        transfer::train_into(&mut net, &set, epochs, lr, seed ^ (step as u64 + 1));
        matrix[step + 1] = suite.test.eval(&net, false);
        log.push(StepLog {
            step,
            domain: d,
            updates: epochs * set.len(),
            samples: set.len(),
            replay: buffer.len(),
            domains_seen: domains_of(&set),
        });
        // after the step, add this domain's buffer slice for the *later* steps only
        if step + 1 < NDOM {
            let add = replay_buffer(suite, d, r);
            for s in add.iter() {
                bytes += sample_bytes(s);
            }
            buffer.extend(add);
        }
    }
    let updates = log.iter().map(|l| l.updates).sum();
    let replay_used: usize = log.iter().map(|l| l.replay * epochs).sum();
    Run {
        net,
        matrix,
        log,
        updates,
        replay_used,
        replay_bytes: bytes,
    }
}

// ---------------------------------------------------------------------------------
// continual-learning metrics
// ---------------------------------------------------------------------------------

/// Average retained performance: the mean final accuracy over the three domains.
pub fn acc(m: &Matrix) -> f64 {
    (0..NDOM).map(|j| m[NDOM][j]).sum::<f64>() / NDOM as f64
}

/// Backward transfer: the mean change of an old domain's accuracy after learning the rest.
pub fn bwt(m: &Matrix) -> f64 {
    let n = NDOM - 1;
    (0..n).map(|j| m[NDOM][j] - m[j + 1][j]).sum::<f64>() / n as f64
}

/// Forward transfer: the mean accuracy on a domain just before it is learned, minus the
/// untrained baseline.
pub fn fwt(m: &Matrix) -> f64 {
    let n = NDOM - 1;
    (1..NDOM).map(|j| m[j][j] - m[0][j]).sum::<f64>() / n as f64
}

/// Forgetting: the mean drop from the best accuracy an old domain ever had to its final one.
pub fn forgetting(m: &Matrix) -> f64 {
    let n = NDOM - 1;
    (0..n)
        .map(|j| {
            let best = (0..=NDOM).map(|i| m[i][j]).fold(f64::NEG_INFINITY, f64::max);
            best - m[NDOM][j]
        })
        .sum::<f64>()
        / n as f64
}

/// The per-domain accuracy immediately after each domain is learned (the diagonal).
pub fn diagonal(m: &Matrix) -> [f64; NDOM] {
    [m[1][0], m[2][1], m[3][2]]
}
