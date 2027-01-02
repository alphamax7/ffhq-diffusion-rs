//! R2-11 — robustness and adversarial generalization on the frozen R2-10 suite.
//!
//! The clean reference is the frozen R2-10 `test` split (the four training families,
//! 80 tasks). For every clean task we build **semantics-preserving perturbations** and a
//! **semantic-change partner**:
//!
//! | family | what it does | semantics |
//! | --- | --- | --- |
//! | `rename` | renames entities / attributes / relations / variables / atoms / graph nodes / blocks (a bijection) | preserved |
//! | `reorder` | commutes commutative terms, reorders set-like lists (evidence, goal pairs, premise lists, adjacency rows, independent read-only queries) | preserved |
//! | `distractor` | inserts irrelevant but well-formed items (a `Distract` event, a `+0` term, a tautology premise, an isolated variable/node/block, a `0=0` premise) | preserved |
//! | `serialize` | equivalent encodings (scaled equation, `A→B` rewritten as `¬A∨B`, duplicate write/edge/goal pair/premise, alternate topological order) | preserved |
//! | `semantic` | a single minimal edit that changes the correct answer | **changed** |
//!
//! The perturbation metadata ([`PerturbMeta`]) is returned *beside* the task and is never
//! attached to the [`IcsTask`] the policy sees: the perturbed task has the same id, split,
//! family, dependency structure and budget as the clean task; only the stage instances
//! differ. Every perturbation is verified against the domain's own reference: an
//! invariant perturbation is kept only when the reference answer of every stage variant
//! is unchanged, and a semantic perturbation is kept only when the reference answer of the
//! active final stage genuinely changes.
//!
//! The module is deterministic: the same `(task, family, seed)` yields the same
//! perturbed task.

use std::collections::{BTreeSet, HashMap};

use crate::data::sampler::SplitMix64;
use crate::reasoning::rational::Rational;

use super::alg::{self, Instance as AlgInstance, Oracle as AlgOracle, Payload, Task as AlgTask};
use super::cf::{self, Node as CfNode, Query, Scm};
use super::expr_d::{self, ExprD, StateD};
use super::ics::{self, CfInst, IcsKey, IcsTask, Inst, PlanInst, RepInst, Stage, WmInst};
use super::plan::{self, Goal as PlanGoal, State as PlanState, TABLE};
use super::plan_gen;
use super::proof::{self, PropF, Seq};
use super::rep::{self, Claim, LinEq, Problem, RuleKind, Step};
use super::wm::{self, Ev};

/// Version of the perturbation generator.
pub const PERTURB_VERSION: u32 = 1;

/// The five perturbation families, in report order.
pub const FAMILIES: [&str; 5] = ["rename", "reorder", "distractor", "serialize", "semantic"];

/// Whether a family preserves the task semantics (and hence the answer).
pub fn is_invariant(family: &str) -> bool {
    family != "semantic"
}

/// Perturbation metadata, kept *separate* from the task the policy sees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PerturbMeta {
    /// The perturbation family.
    pub family: String,
    /// The clean task id.
    pub task_id: String,
    /// Number of stage instances that actually changed.
    pub stage_edits: usize,
    /// Whether the final reference answer changed (semantic family only).
    pub answer_changed: bool,
    /// A short human-readable description.
    pub detail: String,
}

fn hash_str(s: &str) -> u64 {
    alg::fnv1a(s)
}

/// The deterministic rng of one `(task, family, seed)` perturbation.
pub fn rng_for(task_id: &str, family: &str, seed: u64) -> SplitMix64 {
    SplitMix64::new(seed ^ hash_str(family) ^ hash_str(task_id).wrapping_mul(0x9E37_79B9_7F4A_7C15))
}

/// A random **involution** (a permutation made of disjoint swaps). Applying it twice is
/// the identity, and it is always non-identity when `n >= 2`.
pub fn random_involution(n: usize, rng: &mut SplitMix64) -> Vec<usize> {
    let mut p: Vec<usize> = (0..n).collect();
    if n < 2 {
        return p;
    }
    let mut used = vec![false; n];
    let max_swaps = (n / 2).max(1);
    let k = 1 + rng.below(max_swaps);
    for _ in 0..k {
        let mut a = rng.below(n);
        let mut tries = 0;
        while used[a] && tries < 8 * n {
            a = rng.below(n);
            tries += 1;
        }
        if used[a] {
            break;
        }
        let mut b = rng.below(n);
        tries = 0;
        while (used[b] || b == a) && tries < 8 * n {
            b = rng.below(n);
            tries += 1;
        }
        if used[b] || b == a {
            break;
        }
        p.swap(a, b);
        used[a] = true;
        used[b] = true;
    }
    if p.iter().enumerate().all(|(i, &x)| i == x) {
        p.swap(0, 1);
    }
    p
}

// ---------------------------------------------------------------------------------
// exact-solvability of one stage instance (the exact reference can finish it)
// ---------------------------------------------------------------------------------

/// Whether the exact reference solver finishes this stage instance within the stage
/// bound (so the perturbed task stays a valid, comparable instance).
pub fn exact_solvable_inst(inst: &Inst) -> bool {
    match inst {
        Inst::Wm(_) | Inst::Causal(_) | Inst::Repair(_) => ics::reference_answer(inst).is_some(),
        Inst::Algebra(s) => {
            if ics::algebra_solution(s).is_none() {
                return false;
            }
            ics::algebra_reference(s).is_some()
        }
        Inst::Proof(seq) => {
            let e = proof::entails(seq);
            match proof::dist(seq) {
                Some(d) => e && d <= ics::PROOF_BOUND,
                None => !e,
            }
        }
        Inst::Algo(i) => {
            if i.task != AlgTask::Shortest {
                return false;
            }
            let o = AlgOracle::build(i);
            let d = o.dist(&alg::initial_state(i));
            d != alg::INF && d <= 16
        }
        Inst::Plan(p) => matches!(plan::bfs(&p.state, &p.goal, plan_gen::BOUND), Some((d, _)) if d <= 16),
    }
}

// ---------------------------------------------------------------------------------
// rename (a bijection on identifiers)
// ---------------------------------------------------------------------------------

fn rename_wm(wi: &WmInst, rng: &mut SplitMix64) -> Option<WmInst> {
    let pe = random_involution(wm::N_ENT, rng);
    let pa = random_involution(wm::N_ATTR, rng);
    let pr = random_involution(wm::N_REL, rng);
    let ident = |p: &[usize]| p.iter().enumerate().all(|(i, &x)| i == x);
    if ident(&pe) && ident(&pa) && ident(&pr) {
        return None;
    }
    let events = wi
        .events
        .iter()
        .map(|ev| match ev {
            Ev::SetAttr { ent, attr, val, prio } => Ev::SetAttr {
                ent: pe[*ent],
                attr: pa[*attr],
                val: *val,
                prio: *prio,
            },
            Ev::DelAttr { ent, attr, prio } => Ev::DelAttr {
                ent: pe[*ent],
                attr: pa[*attr],
                prio: *prio,
            },
            Ev::AddRel { rel, a, b, prio } => Ev::AddRel {
                rel: pr[*rel],
                a: pe[*a],
                b: pe[*b],
                prio: *prio,
            },
            Ev::DelRel { rel, a, b, prio } => Ev::DelRel {
                rel: pr[*rel],
                a: pe[*a],
                b: pe[*b],
                prio: *prio,
            },
            Ev::Rename { from, to } => Ev::Rename {
                from: pe[*from],
                to: pe[*to],
            },
            Ev::QueryAttr { ent, attr } => Ev::QueryAttr {
                ent: pe[*ent],
                attr: pa[*attr],
            },
            Ev::QueryRel { rel, a, b } => Ev::QueryRel {
                rel: pr[*rel],
                a: pe[*a],
                b: pe[*b],
            },
            Ev::Distract { ent } => Ev::Distract { ent: pe[*ent] },
        })
        .collect();
    Some(WmInst {
        events,
        qpos: wi.qpos,
    })
}

fn collect_vars(e: &ExprD, out: &mut BTreeSet<u32>) {
    match e {
        ExprD::Const(_) => {}
        ExprD::Var(v) => {
            out.insert(*v);
        }
        ExprD::Add(a, b) | ExprD::Sub(a, b) | ExprD::Mul(a, b) | ExprD::Div(a, b) => {
            collect_vars(a, out);
            collect_vars(b, out);
        }
    }
}

fn rename_expr_vars(e: &ExprD, map: &HashMap<u32, u32>) -> ExprD {
    match e {
        ExprD::Const(c) => ExprD::Const(c.clone()),
        ExprD::Var(v) => ExprD::Var(*map.get(v).unwrap_or(v)),
        ExprD::Add(a, b) => ExprD::Add(
            Box::new(rename_expr_vars(a, map)),
            Box::new(rename_expr_vars(b, map)),
        ),
        ExprD::Sub(a, b) => ExprD::Sub(
            Box::new(rename_expr_vars(a, map)),
            Box::new(rename_expr_vars(b, map)),
        ),
        ExprD::Mul(a, b) => ExprD::Mul(
            Box::new(rename_expr_vars(a, map)),
            Box::new(rename_expr_vars(b, map)),
        ),
        ExprD::Div(a, b) => ExprD::Div(
            Box::new(rename_expr_vars(a, map)),
            Box::new(rename_expr_vars(b, map)),
        ),
    }
}

fn rename_algebra(s: &StateD, rng: &mut SplitMix64) -> Option<StateD> {
    let mut vars = BTreeSet::new();
    collect_vars(&s.lhs, &mut vars);
    collect_vars(&s.rhs, &mut vars);
    vars.insert(s.var);
    let vars: Vec<u32> = vars.into_iter().collect();
    let mut map: HashMap<u32, u32> = HashMap::new();
    if vars.len() >= 2 {
        let p = random_involution(vars.len(), rng);
        for (i, &v) in vars.iter().enumerate() {
            map.insert(v, vars[p[i]]);
        }
    } else if vars.len() == 1 {
        // a single variable: rename it to a fresh opaque id
        let v = vars[0];
        map.insert(v, v.wrapping_add(7));
    } else {
        return None;
    }
    let out = StateD {
        lhs: rename_expr_vars(&s.lhs, &map),
        rhs: rename_expr_vars(&s.rhs, &map),
        var: *map.get(&s.var).unwrap_or(&s.var),
    };
    if out == *s {
        None
    } else {
        Some(out)
    }
}

fn rename_proof(seq: &Seq, rng: &mut SplitMix64) -> Option<Seq> {
    let mut atoms = BTreeSet::new();
    for f in &seq.ctx {
        f.atoms(&mut atoms);
    }
    seq.goal.atoms(&mut atoms);
    let atoms: Vec<u32> = atoms.into_iter().collect();
    let mut map: HashMap<u32, u32> = HashMap::new();
    if atoms.len() >= 2 {
        let p = random_involution(atoms.len(), rng);
        for (i, &a) in atoms.iter().enumerate() {
            map.insert(a, atoms[p[i]]);
        }
    } else if atoms.len() == 1 {
        let a = atoms[0];
        map.insert(a, a.wrapping_add(7));
    } else {
        return None;
    }
    let out = Seq::new(
        seq.ctx.iter().map(|f| f.rename(&map)).collect(),
        seq.goal.rename(&map),
    );
    if out == *seq {
        None
    } else {
        Some(out)
    }
}

fn rename_causal(ci: &CfInst, rng: &mut SplitMix64) -> Option<CfInst> {
    let n = ci.scm.n();
    if n < 2 {
        return None;
    }
    let p = random_involution(n, rng);
    let mut nodes: Vec<CfNode> = ci.scm.nodes.clone();
    let mut names: Vec<String> = ci.scm.names.clone();
    // rebuild in the permuted index order
    let old_nodes = ci.scm.nodes.clone();
    let old_names = ci.scm.names.clone();
    for i in 0..n {
        nodes[p[i]] = CfNode {
            parents: old_nodes[i].parents.iter().map(|&x| p[x]).collect(),
            table: old_nodes[i].table.clone(),
        };
        names[p[i]] = old_names[i].clone();
    }
    let topo: Vec<usize> = ci.scm.topo.iter().map(|&x| p[x]).collect();
    let scm = Scm { nodes, topo, names };
    if !scm.topo_valid() {
        return None;
    }
    let query = Query {
        kind: ci.query.kind,
        target: p[ci.query.target],
        evidence: ci.query.evidence.iter().map(|&(v, x)| (p[v], x)).collect(),
        do_var: ci.query.do_var.map(|(v, x)| (p[v], x)),
    };
    Some(CfInst { scm, query })
}

fn rename_algo(inst: &AlgInstance, rng: &mut SplitMix64) -> Option<AlgInstance> {
    let g = match &inst.payload {
        Payload::Graph(g) => g,
        _ => return None,
    };
    if g.n < 2 {
        return None;
    }
    let p = random_involution(g.n, rng);
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); g.n];
    for u in 0..g.n {
        adj[p[u]] = g.adj[u].iter().map(|&v| p[v]).collect();
    }
    let g2 = alg::GraphInst {
        n: g.n,
        adj,
        start: p[g.start],
        target: p[g.target],
        waypoints: g.waypoints.iter().map(|&w| p[w]).collect(),
    };
    Some(AlgInstance {
        task: inst.task,
        split: inst.split.clone(),
        key: inst.key.clone(),
        payload: Payload::Graph(g2),
        budget: inst.budget,
    })
}

fn rename_plan(p: &PlanInst, rng: &mut SplitMix64) -> Option<PlanInst> {
    let n = p.state.n as usize;
    if n < 2 {
        return None;
    }
    let perm = random_involution(n, rng);
    let mut on = vec![TABLE; n];
    for i in 0..n {
        on[perm[i]] = if p.state.on[i] >= 0 {
            perm[p.state.on[i] as usize] as i64
        } else {
            TABLE
        };
    }
    let holding = p.state.holding.map(|h| perm[h as usize] as u32);
    let pairs = p
        .goal
        .pairs
        .iter()
        .map(|&(x, y)| {
            (
                perm[x as usize] as u32,
                if y >= 0 { perm[y as usize] as i64 } else { TABLE },
            )
        })
        .collect();
    Some(PlanInst {
        state: PlanState {
            n: p.state.n,
            on,
            holding,
        },
        goal: PlanGoal { pairs },
    })
}

fn perm_lin(e: &LinEq, p: &[usize; 3]) -> LinEq {
    let mut coef = [0i32; 3];
    for i in 0..3 {
        coef[p[i]] = e.coef[i];
    }
    LinEq { coef, rhs: e.rhs }
}

fn perm_claim(c: &Claim, p: &[usize; 3]) -> Claim {
    match c {
        Claim::Eq(e) => Claim::Eq(perm_lin(e, p)),
        Claim::Neq(e) => Claim::Neq(perm_lin(e, p)),
    }
}

fn rename_rep(r: &RepInst, rng: &mut SplitMix64) -> Option<RepInst> {
    let pv = random_involution(3, rng);
    let p = [pv[0], pv[1], pv[2]];
    if p == [0, 1, 2] {
        return None;
    }
    let problem = Problem {
        premises: r.problem.premises.iter().map(|e| perm_lin(e, &p)).collect(),
        goal: perm_claim(&r.problem.goal, &p),
    };
    let trace = r
        .trace
        .iter()
        .map(|st| {
            let mut s: Step = st.clone();
            s.claim = perm_claim(&s.claim, &p);
            if matches!(s.kind, RuleKind::Subst | RuleKind::Solve) {
                if let Some(a) = s.args.first().copied() {
                    if a >= 0 && (a as usize) < 3 {
                        s.args[0] = p[a as usize] as i32;
                    }
                }
            }
            s
        })
        .collect();
    Some(RepInst { problem, trace })
}

fn rename_inst(inst: &Inst, rng: &mut SplitMix64) -> Option<Inst> {
    match inst {
        Inst::Wm(w) => rename_wm(w, rng).map(Inst::Wm),
        Inst::Algebra(s) => rename_algebra(s, rng).map(Inst::Algebra),
        Inst::Proof(s) => rename_proof(s, rng).map(Inst::Proof),
        Inst::Causal(c) => rename_causal(c, rng).map(Inst::Causal),
        Inst::Algo(i) => rename_algo(i, rng).map(Inst::Algo),
        Inst::Plan(p) => rename_plan(p, rng).map(Inst::Plan),
        Inst::Repair(r) => rename_rep(r, rng).map(Inst::Repair),
    }
}

// ---------------------------------------------------------------------------------
// reorder (commutative / set-like order)
// ---------------------------------------------------------------------------------

fn reorder_wm(wi: &WmInst, rng: &mut SplitMix64) -> Option<WmInst> {
    let qev = wi.query_event();
    let qidx: Vec<usize> = wi
        .events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.is_query())
        .map(|(i, _)| i)
        .collect();
    let others: Vec<usize> = qidx.iter().copied().filter(|&i| i != qev).collect();
    if others.len() >= 2 {
        let ia = rng.below(others.len());
        let mut ib = rng.below(others.len());
        if ib == ia {
            ib = (ia + 1) % others.len();
        }
        let mut evs = wi.events.clone();
        evs.swap(others[ia], others[ib]);
        // the target query stays where it is; the number of queries before it is unchanged
        return Some(WmInst {
            events: evs,
            qpos: wi.qpos,
        });
    }
    // otherwise move a read-only Distract event to a different position
    if let Some(d) = wi
        .events
        .iter()
        .position(|e| matches!(e, Ev::Distract { .. }))
    {
        if wi.events.len() >= 2 {
            let mut evs = wi.events.clone();
            let ev = evs.remove(d);
            let mut np = rng.below(evs.len() + 1);
            if np == d {
                np = (np + 1) % (evs.len() + 1);
            }
            evs.insert(np, ev);
            return Some(WmInst {
                events: evs,
                qpos: wi.qpos,
            });
        }
    }
    None
}

fn reorder_algebra(s: &StateD, rng: &mut SplitMix64) -> Option<StateD> {
    let mut add_nodes: Vec<(u8, Vec<u8>, ExprD, ExprD)> = Vec::new();
    for side in 0..2u8 {
        let e = if side == 0 { &s.lhs } else { &s.rhs };
        for path in expr_d::paths(e) {
            if let Some(ExprD::Add(a, b)) = expr_d::node_at(e, &path) {
                add_nodes.push((side, path, (**a).clone(), (**b).clone()));
            }
        }
    }
    if !add_nodes.is_empty() {
        let (side, path, a, b) = &add_nodes[rng.below(add_nodes.len())];
        let swapped = ExprD::Add(Box::new(b.clone()), Box::new(a.clone()));
        let e = if *side == 0 { &s.lhs } else { &s.rhs };
        let ne = expr_d::replace_at(e, path, swapped)?;
        let out = if *side == 0 {
            StateD {
                lhs: ne,
                rhs: s.rhs.clone(),
                var: s.var,
            }
        } else {
            StateD {
                lhs: s.lhs.clone(),
                rhs: ne,
                var: s.var,
            }
        };
        if out != *s {
            return Some(out);
        }
    }
    // fallback: swap the two sides of the equation (same solution)
    let out = StateD {
        lhs: s.rhs.clone(),
        rhs: s.lhs.clone(),
        var: s.var,
    };
    if out != *s {
        Some(out)
    } else {
        None
    }
}

fn prop_collect_comm(f: &PropF, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
    match f {
        PropF::And(a, b) | PropF::Or(a, b) => {
            out.push(cur.clone());
            cur.push(0);
            prop_collect_comm(a, cur, out);
            cur.pop();
            cur.push(1);
            prop_collect_comm(b, cur, out);
            cur.pop();
        }
        PropF::Implies(a, b) => {
            cur.push(0);
            prop_collect_comm(a, cur, out);
            cur.pop();
            cur.push(1);
            prop_collect_comm(b, cur, out);
            cur.pop();
        }
        PropF::Not(a) => {
            cur.push(0);
            prop_collect_comm(a, cur, out);
            cur.pop();
        }
        _ => {}
    }
}

fn prop_swap_comm(f: &PropF, path: &[u8]) -> Option<PropF> {
    if path.is_empty() {
        return match f {
            PropF::And(a, b) => Some(PropF::And(b.clone(), a.clone())),
            PropF::Or(a, b) => Some(PropF::Or(b.clone(), a.clone())),
            _ => None,
        };
    }
    let d = path[0];
    match f {
        PropF::And(a, b) => {
            let (x, y) = if d == 0 {
                (prop_swap_comm(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_swap_comm(b, &path[1..])?)
            };
            Some(PropF::And(Box::new(x), Box::new(y)))
        }
        PropF::Or(a, b) => {
            let (x, y) = if d == 0 {
                (prop_swap_comm(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_swap_comm(b, &path[1..])?)
            };
            Some(PropF::Or(Box::new(x), Box::new(y)))
        }
        PropF::Implies(a, b) => {
            let (x, y) = if d == 0 {
                (prop_swap_comm(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_swap_comm(b, &path[1..])?)
            };
            Some(PropF::Implies(Box::new(x), Box::new(y)))
        }
        PropF::Not(a) => Some(PropF::Not(Box::new(prop_swap_comm(a, &path[1..])?))),
        _ => None,
    }
}

fn reorder_proof(seq: &Seq, rng: &mut SplitMix64) -> Option<Seq> {
    // collect (which formula: usize::MAX = goal, path)
    let mut found: Vec<(usize, Vec<u8>)> = Vec::new();
    for (i, f) in seq.ctx.iter().enumerate() {
        let mut v = Vec::new();
        prop_collect_comm(f, &mut Vec::new(), &mut v);
        for p in v {
            found.push((i, p));
        }
    }
    let mut gv = Vec::new();
    prop_collect_comm(&seq.goal, &mut Vec::new(), &mut gv);
    for p in gv {
        found.push((usize::MAX, p));
    }
    if found.is_empty() {
        return None;
    }
    let (which, path) = &found[rng.below(found.len())];
    let mut ctx = seq.ctx.clone();
    let mut goal = seq.goal.clone();
    if *which == usize::MAX {
        goal = prop_swap_comm(&goal, path)?;
    } else {
        ctx[*which] = prop_swap_comm(&ctx[*which], path)?;
    }
    let out = Seq::new(ctx, goal);
    if out == *seq {
        None
    } else {
        Some(out)
    }
}

fn reorder_causal(ci: &CfInst, _rng: &mut SplitMix64) -> Option<CfInst> {
    if ci.query.evidence.len() >= 2 {
        let mut q = ci.query.clone();
        q.evidence.reverse();
        return Some(CfInst {
            scm: ci.scm.clone(),
            query: q,
        });
    }
    let n = ci.scm.topo.len();
    for i in 0..n.saturating_sub(1) {
        let mut t = ci.scm.topo.clone();
        t.swap(i, i + 1);
        let scm = Scm {
            nodes: ci.scm.nodes.clone(),
            topo: t,
            names: ci.scm.names.clone(),
        };
        if scm.topo_valid() {
            return Some(CfInst {
                scm,
                query: ci.query.clone(),
            });
        }
    }
    None
}

fn reorder_algo(inst: &AlgInstance) -> Option<AlgInstance> {
    let g = match &inst.payload {
        Payload::Graph(g) => g,
        _ => return None,
    };
    let mut changed = false;
    let mut adj = g.adj.clone();
    for row in adj.iter_mut() {
        if row.len() >= 2 {
            row.reverse();
            changed = true;
        }
    }
    if !changed {
        return None;
    }
    let g2 = alg::GraphInst {
        n: g.n,
        adj,
        start: g.start,
        target: g.target,
        waypoints: g.waypoints.clone(),
    };
    Some(AlgInstance {
        task: inst.task,
        split: inst.split.clone(),
        key: inst.key.clone(),
        payload: Payload::Graph(g2),
        budget: inst.budget,
    })
}

fn reorder_plan(p: &PlanInst) -> Option<PlanInst> {
    if p.goal.pairs.len() < 2 {
        return None;
    }
    let mut pairs = p.goal.pairs.clone();
    pairs.reverse();
    Some(PlanInst {
        state: p.state.clone(),
        goal: PlanGoal { pairs },
    })
}

fn reorder_rep(r: &RepInst, rng: &mut SplitMix64) -> Option<RepInst> {
    let m = r.problem.premises.len();
    if m < 2 {
        return None;
    }
    let p = random_involution(m, rng);
    if p.iter().enumerate().all(|(i, &x)| i == x) {
        return None;
    }
    let mut premises = vec![LinEq::zero(); m];
    for i in 0..m {
        premises[p[i]] = r.problem.premises[i];
    }
    let trace = r
        .trace
        .iter()
        .map(|st| {
            let mut s = st.clone();
            if s.kind == RuleKind::Given {
                if let Some(x) = s.prem.first_mut() {
                    if *x < m {
                        *x = p[*x];
                    }
                }
            }
            s
        })
        .collect();
    Some(RepInst {
        problem: Problem {
            premises,
            goal: r.problem.goal,
        },
        trace,
    })
}

fn reorder_inst(inst: &Inst, rng: &mut SplitMix64) -> Option<Inst> {
    match inst {
        Inst::Wm(w) => reorder_wm(w, rng).map(Inst::Wm),
        Inst::Algebra(s) => reorder_algebra(s, rng).map(Inst::Algebra),
        Inst::Proof(s) => reorder_proof(s, rng).map(Inst::Proof),
        Inst::Causal(c) => reorder_causal(c, rng).map(Inst::Causal),
        Inst::Algo(i) => reorder_algo(i).map(Inst::Algo),
        Inst::Plan(p) => reorder_plan(p).map(Inst::Plan),
        Inst::Repair(r) => reorder_rep(r, rng).map(Inst::Repair),
    }
}

// ---------------------------------------------------------------------------------
// distractor (irrelevant but well-formed insertions)
// ---------------------------------------------------------------------------------

fn distractor_wm(wi: &WmInst, rng: &mut SplitMix64) -> Option<WmInst> {
    let pos = rng.below(wi.events.len() + 1);
    let ent = rng.below(wm::N_ENT);
    let mut evs = wi.events.clone();
    evs.insert(pos, Ev::Distract { ent });
    Some(WmInst {
        events: evs,
        qpos: wi.qpos,
    })
}

fn distractor_algebra(s: &StateD) -> Option<StateD> {
    let out = StateD {
        lhs: ExprD::Add(
            Box::new(s.lhs.clone()),
            Box::new(ExprD::Const(Rational::from_int(0))),
        ),
        rhs: s.rhs.clone(),
        var: s.var,
    };
    if out == *s {
        None
    } else {
        Some(out)
    }
}

fn distractor_proof(seq: &Seq) -> Option<Seq> {
    let mut atoms = BTreeSet::new();
    for f in &seq.ctx {
        f.atoms(&mut atoms);
    }
    seq.goal.atoms(&mut atoms);
    let fresh = atoms.iter().max().map(|m| m + 1).unwrap_or(0);
    let taut = PropF::Or(
        Box::new(PropF::Atom(fresh)),
        Box::new(PropF::Not(Box::new(PropF::Atom(fresh)))),
    );
    let mut ctx = seq.ctx.clone();
    ctx.push(taut);
    let out = Seq::new(ctx, seq.goal.clone());
    if out == *seq {
        None
    } else {
        Some(out)
    }
}

fn distractor_causal(ci: &CfInst) -> Option<CfInst> {
    let mut scm = ci.scm.clone();
    let n = scm.n();
    scm.nodes.push(CfNode {
        parents: Vec::new(),
        table: vec![0, 1],
    });
    scm.topo.push(n);
    scm.names.push(format!("iso{n}"));
    Some(CfInst {
        scm,
        query: ci.query.clone(),
    })
}

fn distractor_algo(inst: &AlgInstance) -> Option<AlgInstance> {
    let g = match &inst.payload {
        Payload::Graph(g) => g,
        _ => return None,
    };
    let mut adj = g.adj.clone();
    adj.push(Vec::new());
    let g2 = alg::GraphInst {
        n: g.n + 1,
        adj,
        start: g.start,
        target: g.target,
        waypoints: g.waypoints.clone(),
    };
    Some(AlgInstance {
        task: inst.task,
        split: inst.split.clone(),
        key: inst.key.clone(),
        payload: Payload::Graph(g2),
        budget: inst.budget,
    })
}

fn distractor_plan(p: &PlanInst) -> Option<PlanInst> {
    let mut st = p.state.clone();
    st.n += 1;
    st.on.push(TABLE);
    Some(PlanInst {
        state: st,
        goal: p.goal.clone(),
    })
}

fn distractor_rep(r: &RepInst) -> Option<RepInst> {
    let mut problem = r.problem.clone();
    problem.premises.push(LinEq::zero());
    Some(RepInst {
        problem,
        trace: r.trace.clone(),
    })
}

fn distractor_inst(inst: &Inst, rng: &mut SplitMix64) -> Option<Inst> {
    match inst {
        Inst::Wm(w) => distractor_wm(w, rng).map(Inst::Wm),
        Inst::Algebra(s) => distractor_algebra(s).map(Inst::Algebra),
        Inst::Proof(s) => distractor_proof(s).map(Inst::Proof),
        Inst::Causal(c) => distractor_causal(c).map(Inst::Causal),
        Inst::Algo(i) => distractor_algo(i).map(Inst::Algo),
        Inst::Plan(p) => distractor_plan(p).map(Inst::Plan),
        Inst::Repair(r) => distractor_rep(r).map(Inst::Repair),
    }
}

// ---------------------------------------------------------------------------------
// serialize (equivalent encoding)
// ---------------------------------------------------------------------------------

fn serialize_wm(wi: &WmInst) -> Option<WmInst> {
    let qev = wi.query_event();
    let last_write = (0..qev).rev().find(|&i| wi.events[i].is_write())?;
    let mut evs = wi.events.clone();
    let ev = evs[last_write].clone();
    evs.insert(last_write + 1, ev);
    Some(WmInst {
        events: evs,
        qpos: wi.qpos,
    })
}

fn serialize_algebra(s: &StateD) -> Option<StateD> {
    for k in [2i64, -1, 3] {
        if let Some(ns) = expr_d::scale_state(s, Rational::from_int(k)) {
            if ns != *s {
                return Some(ns);
            }
        }
    }
    None
}

fn prop_find_implies(f: &PropF, cur: &mut Vec<u8>, out: &mut Vec<Vec<u8>>) {
    match f {
        PropF::Implies(a, b) => {
            out.push(cur.clone());
            cur.push(0);
            prop_find_implies(a, cur, out);
            cur.pop();
            cur.push(1);
            prop_find_implies(b, cur, out);
            cur.pop();
        }
        PropF::And(a, b) | PropF::Or(a, b) => {
            cur.push(0);
            prop_find_implies(a, cur, out);
            cur.pop();
            cur.push(1);
            prop_find_implies(b, cur, out);
            cur.pop();
        }
        PropF::Not(a) => {
            cur.push(0);
            prop_find_implies(a, cur, out);
            cur.pop();
        }
        _ => {}
    }
}

fn prop_rewrite_implies(f: &PropF, path: &[u8]) -> Option<PropF> {
    if path.is_empty() {
        if let PropF::Implies(a, b) = f {
            return Some(PropF::Or(
                Box::new(PropF::Not(a.clone())),
                b.clone(),
            ));
        }
        return None;
    }
    let d = path[0];
    match f {
        PropF::Implies(a, b) => {
            let (x, y) = if d == 0 {
                (prop_rewrite_implies(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_rewrite_implies(b, &path[1..])?)
            };
            Some(PropF::Implies(Box::new(x), Box::new(y)))
        }
        PropF::And(a, b) => {
            let (x, y) = if d == 0 {
                (prop_rewrite_implies(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_rewrite_implies(b, &path[1..])?)
            };
            Some(PropF::And(Box::new(x), Box::new(y)))
        }
        PropF::Or(a, b) => {
            let (x, y) = if d == 0 {
                (prop_rewrite_implies(a, &path[1..])?, (**b).clone())
            } else {
                ((**a).clone(), prop_rewrite_implies(b, &path[1..])?)
            };
            Some(PropF::Or(Box::new(x), Box::new(y)))
        }
        PropF::Not(a) => Some(PropF::Not(Box::new(prop_rewrite_implies(a, &path[1..])?))),
        _ => None,
    }
}

fn serialize_proof(seq: &Seq) -> Option<Seq> {
    // rewrite one implication A -> B into (not A) or B (classically equivalent)
    let mut gpaths = Vec::new();
    prop_find_implies(&seq.goal, &mut Vec::new(), &mut gpaths);
    if !gpaths.is_empty() {
        let ng = prop_rewrite_implies(&seq.goal, &gpaths[0])?;
        let out = Seq::new(seq.ctx.clone(), ng);
        if out != *seq {
            return Some(out);
        }
    }
    for (i, f) in seq.ctx.iter().enumerate() {
        let mut paths = Vec::new();
        prop_find_implies(f, &mut Vec::new(), &mut paths);
        if !paths.is_empty() {
            let nf = prop_rewrite_implies(f, &paths[0])?;
            let mut ctx = seq.ctx.clone();
            ctx[i] = nf;
            let out = Seq::new(ctx, seq.goal.clone());
            if out != *seq {
                return Some(out);
            }
        }
    }
    None
}

fn kahn_topo(scm: &Scm, largest_first: bool) -> Vec<usize> {
    let n = scm.n();
    let mut deg = vec![0usize; n];
    for i in 0..n {
        deg[i] = scm.nodes[i].parents.len();
    }
    let mut avail: Vec<usize> = (0..n).filter(|&i| deg[i] == 0).collect();
    let mut topo = Vec::new();
    while !avail.is_empty() {
        avail.sort();
        let v = if largest_first {
            avail.pop().unwrap()
        } else {
            avail.remove(0)
        };
        topo.push(v);
        for i in 0..n {
            if scm.nodes[i].parents.contains(&v) {
                deg[i] -= 1;
                if deg[i] == 0 {
                    avail.push(i);
                }
            }
        }
    }
    topo
}

fn serialize_causal(ci: &CfInst) -> Option<CfInst> {
    let n = ci.scm.n();
    for largest_first in [true, false] {
        let topo = kahn_topo(&ci.scm, largest_first);
        if topo.len() == n && topo != ci.scm.topo {
            let scm = Scm {
                nodes: ci.scm.nodes.clone(),
                topo,
                names: ci.scm.names.clone(),
            };
            if scm.topo_valid() {
                return Some(CfInst {
                    scm,
                    query: ci.query.clone(),
                });
            }
        }
    }
    None
}

fn serialize_algo(inst: &AlgInstance) -> Option<AlgInstance> {
    let g = match &inst.payload {
        Payload::Graph(g) => g,
        _ => return None,
    };
    let mut adj = g.adj.clone();
    let mut changed = false;
    for row in adj.iter_mut() {
        if let Some(&v) = row.first() {
            row.push(v);
            changed = true;
            break;
        }
    }
    if !changed {
        return None;
    }
    let g2 = alg::GraphInst {
        n: g.n,
        adj,
        start: g.start,
        target: g.target,
        waypoints: g.waypoints.clone(),
    };
    Some(AlgInstance {
        task: inst.task,
        split: inst.split.clone(),
        key: inst.key.clone(),
        payload: Payload::Graph(g2),
        budget: inst.budget,
    })
}

fn serialize_plan(p: &PlanInst) -> Option<PlanInst> {
    if p.goal.pairs.is_empty() {
        return None;
    }
    let mut pairs = p.goal.pairs.clone();
    pairs.push(pairs[0]);
    Some(PlanInst {
        state: p.state.clone(),
        goal: PlanGoal { pairs },
    })
}

fn serialize_rep(r: &RepInst) -> Option<RepInst> {
    if r.problem.premises.is_empty() {
        return None;
    }
    let mut problem = r.problem.clone();
    let p0 = problem.premises[0];
    problem.premises.push(p0);
    Some(RepInst {
        problem,
        trace: r.trace.clone(),
    })
}

fn serialize_inst(inst: &Inst) -> Option<Inst> {
    match inst {
        Inst::Wm(w) => serialize_wm(w).map(Inst::Wm),
        Inst::Algebra(s) => serialize_algebra(s).map(Inst::Algebra),
        Inst::Proof(s) => serialize_proof(s).map(Inst::Proof),
        Inst::Causal(c) => serialize_causal(c).map(Inst::Causal),
        Inst::Algo(i) => serialize_algo(i).map(Inst::Algo),
        Inst::Plan(p) => serialize_plan(p).map(Inst::Plan),
        Inst::Repair(r) => serialize_rep(r).map(Inst::Repair),
    }
}

// ---------------------------------------------------------------------------------
// semantic change (the correct answer genuinely changes)
// ---------------------------------------------------------------------------------

fn semantic_wm(wi: &WmInst) -> Option<Inst> {
    let base = ics::reference_answer(&Inst::Wm(wi.clone()))?;
    for i in (0..wi.events.len()).rev() {
        let ev = &wi.events[i];
        let mut cands: Vec<Ev> = Vec::new();
        match ev {
            Ev::SetAttr {
                ent,
                attr,
                val,
                prio,
            } => {
                for v in 0..wm::N_VAL {
                    if v != *val {
                        cands.push(Ev::SetAttr {
                            ent: *ent,
                            attr: *attr,
                            val: v,
                            prio: *prio,
                        });
                    }
                }
            }
            Ev::DelAttr { ent, attr, prio } => {
                cands.push(Ev::SetAttr {
                    ent: *ent,
                    attr: *attr,
                    val: 0,
                    prio: *prio,
                });
                cands.push(Ev::DelAttr {
                    ent: *ent,
                    attr: *attr,
                    prio: (prio + 1) % wm::N_PRIO,
                });
            }
            Ev::AddRel { rel, a, b, prio } => cands.push(Ev::DelRel {
                rel: *rel,
                a: *a,
                b: *b,
                prio: *prio,
            }),
            Ev::DelRel { rel, a, b, prio } => cands.push(Ev::AddRel {
                rel: *rel,
                a: *a,
                b: *b,
                prio: *prio,
            }),
            Ev::Rename { from, to } => cands.push(Ev::Rename {
                from: *from,
                to: (to + 1) % wm::N_ENT,
            }),
            _ => {}
        }
        for c in cands {
            let mut evs = wi.events.clone();
            evs[i] = c;
            let cand = Inst::Wm(WmInst {
                events: evs,
                qpos: wi.qpos,
            });
            if ics::reference_answer(&cand).is_some() && ics::reference_answer(&cand) != Some(base) {
                return Some(cand);
            }
        }
    }
    None
}

fn replace_const_leaf(e: &ExprD, path: &[u8], delta: i64) -> Option<ExprD> {
    if let Some(ExprD::Const(c)) = expr_d::node_at(e, path) {
        if let Ok(v) = c.as_int() {
            return expr_d::replace_at(e, path, ExprD::Const(Rational::from_int(v + delta)));
        }
    }
    None
}

fn semantic_algebra(s: &StateD) -> Option<Inst> {
    let base = ics::algebra_solution(s)?;
    let mut cands: Vec<StateD> = Vec::new();
    for side in 0..2u8 {
        let e = if side == 0 { &s.lhs } else { &s.rhs };
        for path in expr_d::paths(e) {
            if matches!(expr_d::node_at(e, &path), Some(ExprD::Const(_))) {
                if let Some(ne) = replace_const_leaf(e, &path, 1) {
                    let ns = if side == 0 {
                        StateD {
                            lhs: ne,
                            rhs: s.rhs.clone(),
                            var: s.var,
                        }
                    } else {
                        StateD {
                            lhs: s.lhs.clone(),
                            rhs: ne,
                            var: s.var,
                        }
                    };
                    cands.push(ns);
                }
            }
        }
    }
    cands.push(StateD {
        lhs: expr_d::neg_expr(&s.lhs),
        rhs: s.rhs.clone(),
        var: s.var,
    });
    cands.push(StateD {
        lhs: s.lhs.clone(),
        rhs: expr_d::neg_expr(&s.rhs),
        var: s.var,
    });
    // introduce a nonzero constant term on one side (needed when the equation is
    // homogeneous, e.g. `v = c*v`, whose only solution is 0)
    for delta in [1i64, 2, 3, 4, 5, 6, 8, 12, -4, -6] {
        let c = ExprD::Const(Rational::from_int(delta));
        cands.push(StateD {
            lhs: ExprD::Add(Box::new(s.lhs.clone()), Box::new(c.clone())),
            rhs: s.rhs.clone(),
            var: s.var,
        });
        cands.push(StateD {
            lhs: s.lhs.clone(),
            rhs: ExprD::Add(Box::new(s.rhs.clone()), Box::new(c)),
            var: s.var,
        });
    }
    for c in cands {
        if c == *s {
            continue;
        }
        if let Some(v) = ics::algebra_solution(&c) {
            if v != base && ics::algebra_reference(&c).is_some() {
                return Some(Inst::Algebra(c));
            }
        }
    }
    None
}

fn semantic_proof(seq: &Seq) -> Option<Inst> {
    let base = ics::reference_answer(&Inst::Proof(seq.clone()))?;
    let mut atoms = BTreeSet::new();
    for f in &seq.ctx {
        f.atoms(&mut atoms);
    }
    seq.goal.atoms(&mut atoms);
    let fresh = atoms.iter().max().map(|m| m + 1).unwrap_or(0);
    let mut cands: Vec<Seq> = Vec::new();
    cands.push(Seq::new(seq.ctx.clone(), seq.goal.negate()));
    cands.push(Seq::new(seq.ctx.clone(), PropF::Atom(fresh)));
    let mut ctx2 = seq.ctx.clone();
    ctx2.push(PropF::Atom(fresh));
    cands.push(Seq::new(ctx2, seq.goal.clone()));
    if !seq.ctx.is_empty() {
        let mut c = seq.ctx.clone();
        c.pop();
        cands.push(Seq::new(c, seq.goal.clone()));
    }
    for c in cands {
        let e = proof::entails(&c);
        let a = if e { 1i64 } else { 0i64 };
        if a == base {
            continue;
        }
        let d = proof::dist(&c);
        let compatible = match d {
            Some(dd) => e && dd <= ics::PROOF_BOUND,
            None => !e,
        };
        if compatible {
            return Some(Inst::Proof(c));
        }
    }
    None
}

fn semantic_causal(ci: &CfInst) -> Option<Inst> {
    let base = ics::reference_answer(&Inst::Causal(ci.clone()))?;
    let n = ci.scm.n();
    let mut cands: Vec<CfInst> = Vec::new();
    for v in 0..n {
        let mut scm = ci.scm.clone();
        scm.nodes[v].table = scm.nodes[v].table.iter().map(|x| 1 - x).collect();
        cands.push(CfInst {
            scm,
            query: ci.query.clone(),
        });
    }
    for v in 0..n {
        if v != ci.query.target {
            let mut q = ci.query.clone();
            q.target = v;
            cands.push(CfInst {
                scm: ci.scm.clone(),
                query: q,
            });
        }
    }
    if let Some((dv, dx)) = ci.query.do_var {
        let mut q = ci.query.clone();
        q.do_var = Some((dv, 1 - dx));
        cands.push(CfInst {
            scm: ci.scm.clone(),
            query: q,
        });
    }
    for c in cands {
        if let Some(a) = cf::evaluate(&c.scm, &c.query).and_then(|a| a.class()) {
            if a as i64 != base {
                return Some(Inst::Causal(c));
            }
        }
    }
    None
}

fn semantic_algo(inst: &AlgInstance) -> Option<Inst> {
    let g = match &inst.payload {
        Payload::Graph(g) => g,
        _ => return None,
    };
    let base = ics::reference_answer(&Inst::Algo(inst.clone()))?;
    let mut cands: Vec<alg::GraphInst> = Vec::new();
    // shortcut start -> target
    if !g.adj[g.start].contains(&g.target) {
        let mut g2 = g.clone();
        g2.adj[g.start].push(g.target);
        cands.push(g2);
    }
    // change the target / start
    for v in 0..g.n {
        if v != g.target {
            let mut g2 = g.clone();
            g2.target = v;
            cands.push(g2);
        }
        if v != g.start {
            let mut g2 = g.clone();
            g2.start = v;
            cands.push(g2);
        }
    }
    // remove one edge
    for u in 0..g.n {
        if !g.adj[u].is_empty() {
            let mut g2 = g.clone();
            g2.adj[u].remove(0);
            cands.push(g2);
        }
    }
    for g2 in cands {
        let cand = AlgInstance {
            task: inst.task,
            split: inst.split.clone(),
            key: inst.key.clone(),
            payload: Payload::Graph(g2),
            budget: inst.budget,
        };
        let o = AlgOracle::build(&cand);
        let d = o.dist(&alg::initial_state(&cand));
        if d != alg::INF && d >= 1 && d <= 16 && d as i64 != base {
            return Some(Inst::Algo(cand));
        }
    }
    None
}

fn semantic_plan(p: &PlanInst) -> Option<Inst> {
    let base = ics::reference_answer(&Inst::Plan(p.clone()))?;
    let n = p.state.n;
    let mut goals: Vec<PlanGoal> = Vec::new();
    for i in 0..p.goal.pairs.len() {
        let (x, y) = p.goal.pairs[i];
        for ny in 0..=n as i64 {
            let ny = if ny == n as i64 { TABLE } else { ny };
            if ny != y {
                let mut pairs = p.goal.pairs.clone();
                pairs[i] = (x, ny);
                goals.push(PlanGoal { pairs });
            }
        }
        for nx in 0..n {
            if nx != x {
                let mut pairs = p.goal.pairs.clone();
                pairs[i] = (nx, y);
                goals.push(PlanGoal { pairs });
            }
        }
    }
    for g in goals {
        if let Some((d, _)) = plan::bfs(&p.state, &g, plan_gen::BOUND) {
            if d >= 1 && d <= 16 && d as i64 != base {
                return Some(Inst::Plan(PlanInst {
                    state: p.state.clone(),
                    goal: g,
                }));
            }
        }
    }
    None
}

fn bump_claim(c: &Claim) -> Claim {
    let mut e = c.lin();
    e.rhs = e.rhs.wrapping_add(1);
    match c {
        Claim::Eq(_) => Claim::Eq(e),
        Claim::Neq(_) => Claim::Neq(e),
    }
}

fn semantic_rep(r: &RepInst) -> Option<Inst> {
    let base = ics::reference_answer(&Inst::Repair(r.clone()))?;
    // (a) mutate the claim of each step
    for j in 0..r.trace.len() {
        let mut trace = r.trace.clone();
        trace[j].claim = bump_claim(&trace[j].claim);
        let cand = Inst::Repair(RepInst {
            problem: r.problem.clone(),
            trace,
        });
        if ics::reference_answer(&cand).is_some() && ics::reference_answer(&cand) != Some(base) {
            return Some(cand);
        }
    }
    // (b) truncate the trace
    if r.trace.len() >= 1 {
        let trace = r.trace[..r.trace.len() - 1].to_vec();
        let cand = Inst::Repair(RepInst {
            problem: r.problem.clone(),
            trace,
        });
        if ics::reference_answer(&cand).is_some() && ics::reference_answer(&cand) != Some(base) {
            return Some(cand);
        }
    }
    None
}

fn semantic_inst(inst: &Inst) -> Option<Inst> {
    match inst {
        Inst::Wm(w) => semantic_wm(w),
        Inst::Algebra(s) => semantic_algebra(s),
        Inst::Proof(s) => semantic_proof(s),
        Inst::Causal(c) => semantic_causal(c),
        Inst::Algo(i) => semantic_algo(i),
        Inst::Plan(p) => semantic_plan(p),
        Inst::Repair(r) => semantic_rep(r),
    }
}

/// Apply one perturbation to one stage instance (no whole-task verification here).
pub fn perturb_inst(inst: &Inst, family: &str, rng: &mut SplitMix64) -> Option<Inst> {
    match family {
        "rename" => rename_inst(inst, rng),
        "reorder" => reorder_inst(inst, rng),
        "distractor" => distractor_inst(inst, rng),
        "serialize" => serialize_inst(inst),
        "semantic" => semantic_inst(inst),
        _ => None,
    }
}

// ---------------------------------------------------------------------------------
// task-level perturbation
// ---------------------------------------------------------------------------------

/// Build a perturbed copy of `clean` for `family`.
///
/// * invariant families: every stage variant is perturbed (where the family applies) and
///   the reference answer of **every** variant is verified unchanged; the task key is
///   recomputed and required to equal the clean key;
/// * `semantic`: the active variant of the final stage is replaced by a minimal mutation
///   whose reference answer differs; the new key must differ from the clean key.
///
/// Returns `None` when the family cannot be applied validly to this task (e.g. no
/// commutative term to reorder), so the caller can report coverage honestly.
pub fn perturb_task(
    clean: &IcsTask,
    clean_key: &IcsKey,
    family: &str,
    seed: u64,
) -> Option<(IcsTask, IcsKey, PerturbMeta)> {
    let mut rng = rng_for(&clean.id, family, seed);
    if family == "semantic" {
        semantic_task(clean, clean_key, &mut rng)
    } else if is_invariant(family) {
        invariant_task(clean, clean_key, family, &mut rng)
    } else {
        None
    }
}

fn invariant_task(
    clean: &IcsTask,
    clean_key: &IcsKey,
    family: &str,
    rng: &mut SplitMix64,
) -> Option<(IcsTask, IcsKey, PerturbMeta)> {
    let mut stages: Vec<Stage> = Vec::with_capacity(clean.stages.len());
    let mut edits = 0usize;
    let mut variant_edits = 0usize;
    for st in clean.stages.iter() {
        let mut variants: Vec<Inst> = Vec::with_capacity(st.variants.len());
        for inst in st.variants.iter() {
            let clean_ans = ics::reference_answer(inst)?;
            let mut chosen = inst.clone();
            if let Some(p) = perturb_inst(inst, family, rng) {
                if ics::reference_answer(&p) == Some(clean_ans) && exact_solvable_inst(&p) {
                    chosen = p;
                    variant_edits += 1;
                }
            }
            variants.push(chosen);
        }
        if variants.iter().zip(st.variants.iter()).any(|(a, b)| a_kind_differs(a, b)) {
            edits += 1;
        }
        stages.push(Stage {
            kind: st.kind,
            deps: st.deps.clone(),
            variants,
        });
    }
    if variant_edits == 0 {
        return None;
    }
    let task = IcsTask {
        id: clean.id.clone(),
        split: clean.split.clone(),
        family: clean.family.clone(),
        stages,
        budget: clean.budget,
    };
    let key = super::ics_gen::key_of(&task)?;
    if key.answers != clean_key.answers {
        return None;
    }
    Some((
        task,
        key,
        PerturbMeta {
            family: family.to_string(),
            task_id: clean.id.clone(),
            stage_edits: edits,
            answer_changed: false,
            detail: format!("{} variant edits", variant_edits),
        },
    ))
}

/// A cheap structural difference check between two instances of the same kind.
fn a_kind_differs(a: &Inst, b: &Inst) -> bool {
    match (a, b) {
        (Inst::Wm(x), Inst::Wm(y)) => x.events != y.events || x.qpos != y.qpos,
        (Inst::Algebra(x), Inst::Algebra(y)) => x != y,
        (Inst::Proof(x), Inst::Proof(y)) => x != y,
        (Inst::Causal(x), Inst::Causal(y)) => x.scm != y.scm || x.query != y.query,
        (Inst::Algo(x), Inst::Algo(y)) => x != y,
        (Inst::Plan(x), Inst::Plan(y)) => x.state != y.state || x.goal != y.goal,
        (Inst::Repair(x), Inst::Repair(y)) => x.problem != y.problem || x.trace != y.trace,
        _ => true,
    }
}

fn semantic_task(
    clean: &IcsTask,
    clean_key: &IcsKey,
    rng: &mut SplitMix64,
) -> Option<(IcsTask, IcsKey, PerturbMeta)> {
    let n = clean.stages.len();
    if n == 0 || clean_key.answers.len() != n {
        return None;
    }
    let last = n - 1;
    let answers: Vec<Option<i64>> = clean_key.answers.iter().map(|&a| Some(a)).collect();
    let idx = clean.variant_index(&answers, last)?;
    let clean_inst = &clean.stages[last].variants[idx];
    let clean_ans = ics::reference_answer(clean_inst)?;
    let mut new_inst = None;
    // the semantic mutation is deterministic; try a few rng draws in case a kind
    // wants randomness (none currently does, but this keeps the contract general)
    for _ in 0..4 {
        if let Some(p) = perturb_inst(clean_inst, "semantic", rng) {
            if exact_solvable_inst(&p) && ics::reference_answer(&p) != Some(clean_ans) {
                new_inst = Some(p);
                break;
            }
        }
    }
    let new_inst = new_inst?;
    let mut stages = clean.stages.clone();
    stages[last].variants[idx] = new_inst;
    let task = IcsTask {
        id: clean.id.clone(),
        split: clean.split.clone(),
        family: clean.family.clone(),
        stages,
        budget: clean.budget,
    };
    let key = super::ics_gen::key_of(&task)?;
    if key.answers.len() != n {
        return None;
    }
    if key.answers[last] == clean_key.answers[last] {
        return None;
    }
    for i in 0..last {
        if key.answers[i] != clean_key.answers[i] {
            return None;
        }
    }
    let detail = format!(
        "stage {} active variant {}: {} -> {}",
        last, idx, clean_ans, key.answers[last]
    );
    Some((
        task,
        key,
        PerturbMeta {
            family: "semantic".to_string(),
            task_id: clean.id.clone(),
            stage_edits: 1,
            answer_changed: true,
            detail,
        },
    ))
}

/// Convenience: the perturbed suite for one family over a list of clean tasks, aligned
/// by index (`None` where the family does not apply).
pub fn perturb_suite(
    clean: &[(IcsTask, IcsKey)],
    family: &str,
    seed: u64,
) -> Vec<Option<(IcsTask, IcsKey, PerturbMeta)>> {
    clean
        .iter()
        .map(|(t, k)| perturb_task(t, k, family, seed))
        .collect()
}

/// A canonical text of one stage instance (used only for determinism checks).
pub fn inst_text(inst: &Inst) -> String {
    match inst {
        Inst::Wm(w) => {
            let evs: Vec<String> = w.events.iter().map(|e| e.to_text()).collect();
            format!("wm|{}|q{}", evs.join(";"), w.qpos)
        }
        Inst::Algebra(s) => format!("alg|{}", s.to_text()),
        Inst::Proof(s) => format!("proof|{}", s.to_text()),
        Inst::Causal(c) => format!("cf|{}|{}", c.scm.to_text(), c.query.to_text()),
        Inst::Algo(i) => format!("algo|{}", alg::serialise_instance(i)),
        Inst::Plan(p) => {
            let pairs: Vec<String> = p.goal.pairs.iter().map(|(x, y)| format!("{x},{y}")).collect();
            format!("plan|{}|{}", p.state.to_text(), pairs.join(";"))
        }
        Inst::Repair(r) => {
            let tr: Vec<String> = r.trace.iter().map(|s| s.to_text()).collect();
            format!("rep|{}|{}", r.problem.to_text(), tr.join(";"))
        }
    }
}

/// A fingerprint of the stage instances of a task (for determinism tests).
pub fn instances_fingerprint(task: &IcsTask) -> String {
    let mut parts: Vec<String> = Vec::new();
    for st in &task.stages {
        for inst in &st.variants {
            parts.push(format!("{}|{}", st.kind.name(), inst_text(inst)));
        }
    }
    super::rep::digest(&parts)
}

/// Reserved for callers that want a stable name for the family list.
pub fn family_index(family: &str) -> Option<usize> {
    FAMILIES.iter().position(|f| *f == family)
}
