//! R2-00 — the first vertical slice of the R2 programme: exact-rational linear
//! equations and propositional logic with typed schemas, deterministic datasets,
//! independent verification, invariance tests and reproducible baselines.
//!
//! Research specification: `reasoning/R2_00_SPECIFICATION.md` (ai_research).
//! Implementation task: `reasoning/R2_00_SARVAM_IMPLEMENTATION_TASK.md`.
//!
//! | module | what |
//! | --- | --- |
//! | `math.rs` | linear-equation state and actions, executor, reference solver, independent rule-based policy, separately implemented checker |
//! | `logic.rs` | formula AST, truth-table semantics, entailment, proof calculus, proof executor, reference proof constructor, independent proof checker |
//! | `generator.rs` | deterministic math / entailment / proof generators, structural splits, fingerprints, leakage audit |
//! | `baseline.rs` | the fixed smoke evaluation: reference, rule-based and random-legal baselines |
//! | `learned.rs` | the small learned typed-action scorer (linear softmax over id-free candidate features) |
//! | `expr.rs` | R2-01: exact rational expression AST, public state, local reductions, reference and heuristic policies, independent checker |
//! | `expr_gen.rs` | R2-01: deterministic expression splits, fingerprints, digests, leakage audit |
//! | `expr_learn.rs` | R2-01: tree-encoder candidate scorer, backpropagation, training, metrics |
//! | `expr_b.rs` | R2-01B: swap action, progress measure, target set, extended checker |
//! | `expr_gen_b.rs` | R2-01B: versioned manifest with swap filter and per-example budgets |
//! | `expr_learn_b.rs` | R2-01B: set-valued objective, model over the extended action schema |
//! | `expr_c.rs` | R2-01C: priced reductions, budget, exact planner, independent checker |
//! | `expr_gen_c.rs` | R2-01C: versioned manifest with budgets |
//! | `expr_learn_c.rs` | R2-01C: set-valued training over the constrained task |
//! | `plan.rs` | R2-02: blocks-world state, actions, transitions, BFS oracle |
//! | `plan_gen.rs` | R2-02: instance generator and splits |
//! | `plan_learn.rs` | R2-02: features, MLP policy, training, rollouts, baselines |
//! | `expr_d.rs` | R2-03: equation states with variables, sound rewrites, BFS oracle, independent checker |
//! | `expr_d_gen.rs` | R2-03: deterministic instance splits and fingerprints |
//! | `expr_d_learn.rs` | R2-03: features, MLP policy, training, rollouts, baselines |
//! | `proof.rs` | R2-04: propositional sequent calculus, rules, bounded proof search oracle, frontier executor |
//! | `proof_check.rs` | R2-04: independent proof checker (its own parser and rule validation) |
//! | `proof_gen.rs` | R2-04: backward instance generator, splits, fingerprints |
//! | `proof_learn.rs` | R2-04: features, MLP proof-step policy, training, rollouts, baselines |
//! | `wm.rs` | R2-05: world state, events, transition engine, exact closed-world query evaluator |
//! | `wm_check.rs` | R2-05: independent backward-scan answer checker |
//! | `wm_gen.rs` | R2-05: deterministic streams, delays, splits, fingerprints |
//! | `wm_learn.rs` | R2-05: event encoding, recurrent model, bounded-window model, training, evaluation, baselines |
//! | `cf.rs` | R2-07: structural causal models, the four query semantics, exact enumeration reference |
//! | `cf_check.rs` | R2-07: independent answer checker (parses the text, enumerates joint assignments) |
//! | `cf_gen.rs` | R2-07: deterministic models, queries, splits, matched confounding pairs |
//! | `cf_learn.rs` | R2-07: message-passing encoder over the causal graph, training, baselines, metrics |
//! | `alg.rs` | R2-08: the four algorithmic tasks — states, typed operations, transitions, exact reference |
//! | `alg_check.rs` | R2-08: independent trace checker (its own parser and transition rules) |
//! | `alg_gen.rs` | R2-08: deterministic instance generator, split axes, fingerprints |
//! | `alg_learn.rs` | R2-08: candidate features, shared MLP policy, imitation training, rollouts, baselines |
//!
//! The driver is the binary `r2_00`; the tests are `tests/r2_00.rs`. The module is
//! isolated: it does not touch the diffusion, LLM, K2 or R01 code.

pub mod baseline;
pub mod alg;
pub mod alg_check;
pub mod alg_gen;
pub mod alg_learn;
pub mod ics;
pub mod ics_check;
pub mod ics_gen;
pub mod ics_learn;
pub mod robust;
pub mod robust_eval;
pub mod continual;
pub mod fast;
pub mod meta;
pub mod par;
pub mod meta_check;
pub mod meta_learn;
pub mod uncert;
pub mod uncert_check;
pub mod uncert_eval;
pub mod uncert_learn;
pub mod transfer;
pub mod transfer_gen;
pub mod cf;
pub mod cf_check;
pub mod cf_gen;
pub mod cf_learn;
pub mod expr;
pub mod expr_b;
pub mod expr_c;
pub mod expr_gen_c;
pub mod expr_learn_c;
pub mod expr_b_audit;
pub mod expr_learn_b;
pub mod expr_gen;
pub mod expr_gen_b;
pub mod expr_learn;
pub mod generator;
pub mod learned;
pub mod logic;
pub mod expr_d;
pub mod expr_d_gen;
pub mod expr_d_learn;
pub mod plan;
pub mod plan_gen;
pub mod plan_learn;
pub mod proof;
pub mod proof_check;
pub mod proof_gen;
pub mod proof_learn;
pub mod rep;
pub mod rep_check;
pub mod rep_gen;
pub mod rep_learn;
pub mod rep_repair;
pub mod wm;
pub mod wm_check;
pub mod wm_gen;
pub mod wm_learn;
pub mod math;
