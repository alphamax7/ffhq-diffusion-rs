//! R2-10 — the deterministic generator of the integrated composition suite.
//!
//! Every stage instance is drawn from the generator of the R2 milestone that established
//! its domain (or from the same per-instance sampler that generator uses), so the
//! semantics of a stage are exactly the semantics of the milestone it comes from.
//!
//! ## Frozen definition
//!
//! * families (`FAMILIES`): four 2-stage chains that are the *training distribution*
//!   (`wm_algebra`, `proof_plan`, `repair_algebra`, `causal_algo`), one 3-stage **join**
//!   (`join_algebra`), and two **unseen compositions** (`proof_algebra`, `repair_plan`);
//! * splits:
//!   - `train` — the four training families, small instances;
//!   - `test` — the four training families, fresh instances;
//!   - `depth_holdout` — only the 3-stage join family (a longer dependency chain);
//!   - `combo_holdout` — only the two families never seen in training;
//!   - `size_holdout` — the four training families with larger instances;
//!   - `paired` — matched pairs: the same downstream variant table, two upstream
//!     instances whose answers select *different* downstream variants, so the correct
//!     final answer differs.
//! * a task is kept only when the exact reference planner solves it and reproduces the
//!   intended key, so every committed instance is solvable by the reference.
//!
//! The seed of every split is a fixed constant; the generator is a pure function of it.

use crate::data::sampler::SplitMix64;

use super::alg::{self, Instance as AlgInstance, Oracle as AlgOracle, Task as AlgTask};
use super::cf::{self, Kind as CfKind};
use super::cf_gen;
use super::expr_d;
use super::expr_d_gen;
use super::ics::{
    self, CfInst, IcsKey, IcsTask, Inst, Kind, PlanInst, RepInst, Stage, WmInst, NCLASS,
};
use super::plan_gen;
use super::proof::{self, PropF, Seq};
use super::proof_gen::InstanceP;
use super::rep_gen;
use super::wm_gen;

/// The frozen generator version.
pub const GENERATOR_VERSION: u32 = 1;
/// The frozen seed.
pub const SEED: u64 = 0x5231_3052_3210;

/// The six splits, in report order.
pub const SPLITS: [&str; 6] = [
    "train",
    "test",
    "depth_holdout",
    "combo_holdout",
    "size_holdout",
    "paired",
];

/// The seven families, in report order.
pub const FAMILIES: [&str; 7] = [
    "wm_algebra",
    "proof_plan",
    "repair_algebra",
    "causal_algo",
    "join_algebra",
    "proof_algebra",
    "repair_plan",
];

/// The kind list and dependency list of a family.
pub fn family_shape(name: &str) -> (Vec<Kind>, Vec<Vec<usize>>) {
    match name {
        "wm_algebra" => (vec![Kind::Wm, Kind::Algebra], vec![vec![], vec![0]]),
        "proof_plan" => (vec![Kind::Proof, Kind::Plan], vec![vec![], vec![0]]),
        "repair_algebra" => (vec![Kind::Repair, Kind::Algebra], vec![vec![], vec![0]]),
        "causal_algo" => (vec![Kind::Causal, Kind::Algo], vec![vec![], vec![0]]),
        "join_algebra" => (
            vec![Kind::Wm, Kind::Causal, Kind::Algebra],
            vec![vec![], vec![], vec![0, 1]],
        ),
        "proof_algebra" => (vec![Kind::Proof, Kind::Algebra], vec![vec![], vec![0]]),
        "repair_plan" => (vec![Kind::Repair, Kind::Plan], vec![vec![], vec![0]]),
        _ => (Vec::new(), Vec::new()),
    }
}

/// The pools of stage instances drawn from the R2 manifests that are too expensive to
/// regenerate per task.
pub struct Pool {
    /// R2-04 proof instances (provable, `dist` known).
    pub proof: Vec<InstanceP>,
    /// R2-08 algorithmic instances (graph tasks only).
    pub alg: Vec<AlgInstance>,
    /// R2-06 derivation traces.
    pub rep: Vec<rep_gen::Instance>,
}

impl Pool {
    /// Build the pools from the frozen R2 manifests.
    pub fn build() -> Pool {
        let proof: Vec<InstanceP> = proof_gen_manifest()
            .into_iter()
            .filter(|i| i.dist.is_some())
            .collect();
        let alg: Vec<AlgInstance> = alg_gen_manifest()
            .into_iter()
            .filter(|i| i.task == AlgTask::Shortest)
            .collect();
        let rep: Vec<rep_gen::Instance> = rep_gen::generate_manifest();
        Pool { proof, alg, rep }
    }
}

fn proof_gen_manifest() -> Vec<InstanceP> {
    super::proof_gen::generate_manifest()
}

fn alg_gen_manifest() -> Vec<AlgInstance> {
    super::alg_gen::generate_manifest()
}

// ---------------------------------------------------------------------------------
// per-kind instance makers
// ---------------------------------------------------------------------------------

fn make_wm(rng: &mut SplitMix64, large: bool, id: &str) -> Option<Inst> {
    let cfg = if large {
        let mut c = wm_gen::cfg_of("long_sequence_holdout");
        c.extra_queries = 2;
        c
    } else {
        wm_gen::cfg_of("train")
    };
    let s = wm_gen::gen_stream(rng, &cfg, "ics", id);
    if s.queries.is_empty() {
        return None;
    }
    let qpos = s.queries.len() - 1;
    let events = s.events.clone();
    Some(Inst::Wm(WmInst { events, qpos }))
}

fn make_causal(rng: &mut SplitMix64, large: bool) -> Option<Inst> {
    let cfg = if large {
        &cf_gen::CFG_SIZE_HOLDOUT
    } else {
        &cf_gen::CFG_TRAIN
    };
    for _ in 0..40 {
        let n = cfg.n_choices[rng.below(cfg.n_choices.len())];
        let scm = match cf_gen::sample_scm(rng, n, cfg) {
            Some(s) => s,
            None => continue,
        };
        let kind: CfKind = cf::KINDS[rng.below(cf::KINDS.len())];
        let q = match cf_gen::sample_query(rng, &scm, kind, cfg.do_rule) {
            Some(q) => q,
            None => continue,
        };
        if cf::evaluate(&scm, &q).and_then(|a| a.class()).is_none() {
            continue;
        }
        return Some(Inst::Causal(CfInst { scm, query: q }));
    }
    None
}

fn make_algebra(rng: &mut SplitMix64, large: bool) -> Option<Inst> {
    let depth = if large { 3 } else { 2 };
    for _ in 0..40 {
        let s = match expr_d_gen::random_instance(rng, depth, 0) {
            Some(s) => s,
            None => continue,
        };
        // the R2-03 oracle is exact but its search cost grows sharply with the state
        // size; the suite only uses states whose oracle answers in milliseconds
        if s.size() > if large { 9 } else { 7 } {
            continue;
        }
        // the exact solution must be an integer in a small range (the dependency class)
        let v = match ics::algebra_solution(&s) {
            Some(v) => v,
            None => continue,
        };
        if v < -9 || v > 9 {
            continue;
        }
        // the reference must be able to solve it within the R2-03 bound
        let o = match expr_d::oracle(&s) {
            Some(o) => o,
            None => continue,
        };
        let plan = match expr_d::oracle_plan(&o, &s) {
            Some(p) => p,
            None => continue,
        };
        if plan.is_empty() || plan.len() > ics::ALGEBRA_BOUND {
            continue;
        }
        return Some(Inst::Algebra(s));
    }
    None
}

fn make_proof(pool: &Pool, rng: &mut SplitMix64, want_provable: bool) -> Option<Inst> {
    if pool.proof.is_empty() {
        return None;
    }
    for _ in 0..30 {
        let p = &pool.proof[rng.below(pool.proof.len())];
        let seq = p.seq.clone();
        if want_provable {
            if !proof::entails(&seq) {
                continue;
            }
            if proof::dist(&seq).is_none() {
                continue;
            }
            return Some(Inst::Proof(seq));
        }
        // an unprovable sequent: negate the goal of a provable one
        let neg = Seq::new(seq.ctx.clone(), seq.goal.negate());
        if proof::entails(&neg) {
            continue;
        }
        if proof::dist(&neg).is_some() {
            continue;
        }
        if matches!(neg.goal, PropF::Bot) {
            continue;
        }
        return Some(Inst::Proof(neg));
    }
    None
}

fn make_algo(pool: &Pool, rng: &mut SplitMix64) -> Option<Inst> {
    if pool.alg.is_empty() {
        return None;
    }
    for _ in 0..20 {
        let inst = pool.alg[rng.below(pool.alg.len())].clone();
        let o = AlgOracle::build(&inst);
        let d = o.dist(&alg::initial_state(&inst));
        if d == alg::INF || d == 0 || d > 10 {
            continue;
        }
        return Some(Inst::Algo(inst));
    }
    None
}

fn make_plan(rng: &mut SplitMix64, large: bool) -> Option<Inst> {
    let n = if large { 5 } else { 4 };
    for _ in 0..40 {
        let state = plan_gen::random_state(rng, n);
        let goal = if rng.below(2) == 0 {
            plan_gen::tower_goal(rng, n)
        } else {
            plan_gen::two_stack_goal(rng, n)
        };
        if let Some((d, _)) = super::plan::bfs(&state, &goal, plan_gen::BOUND) {
            if d >= 1 && d <= 10 {
                return Some(Inst::Plan(PlanInst { state, goal }));
            }
        }
    }
    None
}

fn make_repair(pool: &Pool, rng: &mut SplitMix64, want_valid: bool) -> Option<Inst> {
    if pool.rep.is_empty() {
        return None;
    }
    for _ in 0..40 {
        let r = &pool.rep[rng.below(pool.rep.len())];
        if r.valid != want_valid {
            continue;
        }
        if r.trace.is_empty() || r.trace.len() > 12 {
            continue;
        }
        return Some(Inst::Repair(RepInst {
            problem: r.problem.clone(),
            trace: r.trace.clone(),
        }));
    }
    None
}

/// Draw one instance of `kind`.
pub fn make_inst(kind: Kind, pool: &Pool, rng: &mut SplitMix64, large: bool, id: &str) -> Option<Inst> {
    let inst = match kind {
        Kind::Wm => make_wm(rng, large, id)?,
        Kind::Algebra => make_algebra(rng, large)?,
        Kind::Proof => {
            let want_provable = rng.below(4) != 0;
            make_proof(pool, rng, want_provable)?
        }
        Kind::Causal => make_causal(rng, large)?,
        Kind::Algo => make_algo(pool, rng)?,
        Kind::Plan => make_plan(rng, large)?,
        Kind::Repair => {
            let want_valid = rng.below(4) == 0;
            make_repair(pool, rng, want_valid)?
        }
    };
    // the reference answer must exist
    ics::reference_answer(&inst)?;
    Some(inst)
}

// ---------------------------------------------------------------------------------
// task construction
// ---------------------------------------------------------------------------------

/// The step bound of one stage kind.
pub fn kind_bound(kind: Kind) -> usize {
    match kind {
        Kind::Wm | Kind::Causal | Kind::Repair => 1,
        Kind::Algebra => ics::ALGEBRA_BOUND,
        Kind::Proof => ics::PROOF_BOUND,
        Kind::Algo => 16,
        Kind::Plan => 16,
    }
}

/// Build one task of a family. Returns `None` when a stage cannot be drawn or the exact
/// reference does not reproduce the intended answers.
pub fn build_task(
    pool: &Pool,
    family: &str,
    split: &str,
    id: String,
    rng: &mut SplitMix64,
    large: bool,
) -> Option<(IcsTask, IcsKey)> {
    let (kinds, deps) = family_shape(family);
    if kinds.is_empty() {
        return None;
    }
    let mut stages: Vec<Stage> = Vec::with_capacity(kinds.len());
    for (i, k) in kinds.iter().enumerate() {
        let nvar = if deps[i].is_empty() { 1 } else { NCLASS };
        let mut variants: Vec<Inst> = Vec::with_capacity(nvar);
        for v in 0..nvar {
            let vid = format!("{id}/s{i}/v{v}");
            variants.push(make_inst(*k, pool, rng, large, &vid)?);
        }
        stages.push(Stage {
            kind: *k,
            deps: deps[i].clone(),
            variants,
        });
    }
    let budget: usize = kinds.iter().map(|k| kind_bound(*k)).sum::<usize>() + 2;
    let task = IcsTask {
        id,
        split: split.to_string(),
        family: family.to_string(),
        stages,
        budget,
    };
    // the key is the exact reference answer of every stage on the path the reference
    // answers select (the answers are the domain references, not a rollout: the
    // reference rollout itself is exercised by the `exact` system and by the tests)
    let key = key_of(&task)?;
    Some((task, key))
}

/// The exact key of a task: the domain reference answer of every stage on the path the
/// reference answers select. Cheap (no search): every instance was validated when drawn.
pub fn key_of(task: &IcsTask) -> Option<IcsKey> {
    let mut answers: Vec<Option<i64>> = vec![None; task.stages.len()];
    let mut key = Vec::with_capacity(task.stages.len());
    for i in 0..task.stages.len() {
        let inst = task.active(&answers, i)?;
        let a = ics::reference_answer(inst)?;
        answers[i] = Some(a);
        key.push(a);
    }
    Some(IcsKey { answers: key })
}

/// Build a **paired** task pair: the same downstream variant table, two upstream
/// instances whose answers select different downstream variants.
pub fn build_pair(
    pool: &Pool,
    family: &str,
    split: &str,
    id: String,
    rng: &mut SplitMix64,
) -> Option<Vec<(IcsTask, IcsKey)>> {
    let (kinds, deps) = family_shape(family);
    if kinds.len() != 2 {
        return None;
    }
    // the shared downstream variant table
    let mut downstream: Vec<Inst> = Vec::new();
    for v in 0..NCLASS {
        downstream.push(make_inst(kinds[1], pool, rng, false, &format!("{id}/d{v}"))?);
    }
    let mut out: Vec<(IcsTask, IcsKey)> = Vec::new();
    let mut classes: Vec<usize> = Vec::new();
    for member in 0..2 {
        let mut got: Option<(IcsTask, IcsKey)> = None;
        for _ in 0..30 {
            let up = make_inst(kinds[0], pool, rng, false, &format!("{id}/u{member}"))?;
            let a = ics::reference_answer(&up)?;
            let c = ics::class(a);
            if member == 1 && classes.first().map(|x| *x == c).unwrap_or(false) {
                continue;
            }
            let task = IcsTask {
                id: format!("{id}/m{member}"),
                split: split.to_string(),
                family: family.to_string(),
                stages: vec![
                    Stage {
                        kind: kinds[0],
                        deps: deps[0].clone(),
                        variants: vec![up],
                    },
                    Stage {
                        kind: kinds[1],
                        deps: deps[1].clone(),
                        variants: downstream.clone(),
                    },
                ],
                budget: kind_bound(kinds[0]) + kind_bound(kinds[1]) + 2,
            };
            let key = match key_of(&task) {
                Some(k) => k,
                None => continue,
            };
            if member == 1 && key.answers[1] == out[0].1.answers[1] {
                continue;
            }
            classes.push(c);
            got = Some((task, key));
            break;
        }
        let g = got?;
        out.push(g);
    }
    Some(out)
}

// ---------------------------------------------------------------------------------
// the frozen split plan
// ---------------------------------------------------------------------------------

/// `(split, family, count)` of the frozen generator.
pub const PLAN: [(&str, &str, usize); 16] = [
    ("train", "wm_algebra", 20),
    ("train", "proof_plan", 20),
    ("train", "repair_algebra", 20),
    ("train", "causal_algo", 20),
    ("test", "wm_algebra", 20),
    ("test", "proof_plan", 20),
    ("test", "repair_algebra", 20),
    ("test", "causal_algo", 20),
    ("depth_holdout", "join_algebra", 15),
    ("combo_holdout", "proof_algebra", 12),
    ("combo_holdout", "repair_plan", 12),
    ("size_holdout", "wm_algebra", 10),
    ("size_holdout", "proof_plan", 10),
    ("size_holdout", "repair_algebra", 10),
    ("size_holdout", "causal_algo", 10),
    ("paired", "wm_algebra", 10),
];

/// Generate the whole frozen suite.
pub fn generate_all(pool: &Pool) -> Vec<(IcsTask, IcsKey)> {
    let mut out: Vec<(IcsTask, IcsKey)> = Vec::new();
    let mut used: Vec<String> = Vec::new();
    for (si, (split, family, count)) in PLAN.iter().enumerate() {
        let large = *split == "size_holdout";
        let t0 = std::time::Instant::now();
        let mut rng = SplitMix64::new(SEED ^ ((si as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
        let mut got = 0usize;
        let mut attempts = 0usize;
        while got < *count && attempts < count * 20 {
            attempts += 1;
            let id = format!("ics/{split}/{family}/{got}");
            if *split == "paired" {
                match build_pair(pool, family, split, id, &mut rng) {
                    Some(pair) => {
                        for (t, k) in pair {
                            used.push(t.id.clone());
                            out.push((t, k));
                        }
                        got += 1;
                    }
                    None => continue,
                }
            } else {
                match build_task(pool, family, split, id, &mut rng, large) {
                    Some((t, k)) => {
                        used.push(t.id.clone());
                        out.push((t, k));
                        got += 1;
                    }
                    None => continue,
                }
            }
        }
        eprintln!(
            "  gen {}/{}: {} of {} in {:.1} s (attempts {})",
            split,
            family,
            got,
            count,
            t0.elapsed().as_secs_f64(),
            attempts
        );
    }
    out
}

/// `(split, count)` over a generated suite.
pub fn split_counts(suite: &[(IcsTask, IcsKey)]) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| {
            (
                s.to_string(),
                suite.iter().filter(|(t, _)| t.split == *s).count(),
            )
        })
        .collect()
}

/// `(split, family, count)` cells over a generated suite.
pub fn cell_counts(suite: &[(IcsTask, IcsKey)]) -> Vec<(String, String, usize)> {
    let mut out = Vec::new();
    for s in SPLITS.iter() {
        for f in FAMILIES.iter() {
            let n = suite
                .iter()
                .filter(|(t, _)| t.split == *s && t.family == *f)
                .count();
            if n > 0 {
                out.push((s.to_string(), f.to_string(), n));
            }
        }
    }
    out
}

/// A digest of the instances of one split (fingerprint of the serialised task ids and
/// stage instance texts) — used to show that the splits are disjoint.
pub fn split_digest(suite: &[(IcsTask, IcsKey)], split: &str) -> String {
    let mut texts: Vec<String> = Vec::new();
    for (t, _) in suite.iter() {
        if t.split != split {
            continue;
        }
        texts.push(format!("{}|{}", t.id, ics::fingerprint(t)));
    }
    texts.sort();
    super::rep::digest(&texts)
}
