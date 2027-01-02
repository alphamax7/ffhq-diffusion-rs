//! R2-13 — resource-bounded reasoning and metareasoning.
//!
//! A task is a small **derivation problem with an explicit computational budget**.
//!
//! * `n` facts `0..n-1`; fact `target` is the proposition to decide.
//! * `axioms`: the facts known at the start.
//! * `rules`: sound inference rules `premises → conclusion` with an integer **cost**.
//! * `budget`: the total number of cost units the agent may spend.
//!
//! The agent's computational actions, each with a known cost:
//!
//! | action | cost | effect |
//! | --- | --- | --- |
//! | `Apply(r)` | `rule.cost` | legal when every premise of `r` is known; adds the conclusion |
//! | `Check(f)` | [`CHECK_COST`] | a costly but decisive check of **one fact**: `f` becomes known if it is derivable at all |
//! | `Decide` | [`DECIDE_COST`] | a costly but decisive check of the **whole question**: the truth of “is the target derivable” is revealed and may be answered directly |
//! | `AnswerYes` | 0 | legal when the target is known, or after `Decide` if the answer is yes |
//! | `AnswerNo` | 0 | legal when the known set is **closed** under every rule and does not contain the target, or after `Decide` if the answer is no |
//! | `Abstain` | 0 | always legal; justified exactly when the budget was insufficient |
//!
//! “Justified” is the whole point of the task: an answer is accepted only when the
//! agent's own knowledge justifies it, and an abstention is accepted only when no
//! strategy could have answered within the budget. That optimal cost is computed exactly
//! by [`Instance::value`], a dynamic programme over the `2^n` subsets of the known facts.
//!
//! The **cheap misleading actions** are the cheap rules whose conclusions never reach the
//! target: applying them looks like progress and burns budget. The **subgoal
//! dependencies** are the chain of rules from the axioms to the target. Some instances are
//! **underivable** (no rule derives the target), so the only justified answer is “no”,
//! obtained by closing the known set (or by `Decide`). Some budgets are **insufficient**,
//! so the only justified outcome is an abstention.

use crate::data::sampler::SplitMix64;

/// Cost of a decisive check of one fact.
pub const CHECK_COST: u16 = 4;
/// Cost of a decisive check of the whole question.
pub const DECIDE_COST: u16 = 10;
/// The largest number of facts an instance may have.
pub const N_MAX: u8 = 12;
/// The largest step count of an episode (a hard termination bound).
pub const MAX_STEPS: usize = 40;
/// Infinity for the value table.
pub const INF: u16 = u16::MAX;

/// One sound inference rule.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    /// Premise facts (all must be known).
    pub prem: Vec<u8>,
    /// The conclusion fact.
    pub concl: u8,
    /// The cost of applying the rule.
    pub cost: u16,
}

/// One task instance.
#[derive(Clone, Debug)]
pub struct Instance {
    /// Stable id.
    pub id: String,
    /// Split name.
    pub split: String,
    /// Structural family (`chain`, `diamond`, `decoy`, `underivable`).
    pub family: String,
    /// Number of facts.
    pub n: u8,
    /// The target fact.
    pub target: u8,
    /// The facts known at the start (sorted).
    pub axioms: Vec<u8>,
    /// The rules.
    pub rules: Vec<Rule>,
    /// The total budget.
    pub budget: u16,
}

/// The agent's state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MState {
    /// Bitmask of the facts the agent knows.
    pub known: u32,
    /// Whether the whole question has been decided.
    pub decided: bool,
    /// Cost spent so far.
    pub spent: u16,
}

/// A computational action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Act {
    /// Apply rule `r`.
    Apply(usize),
    /// Decisively check fact `f`.
    Check(u8),
    /// Decisively check the whole question.
    Decide,
    /// Submit the answer “the target is derivable”.
    AnswerYes,
    /// Submit the answer “the target is not derivable”.
    AnswerNo,
    /// Abstain.
    Abstain,
}

/// The action type index (0..6).
pub fn act_type(a: &Act) -> usize {
    match a {
        Act::Apply(_) => 0,
        Act::Check(_) => 1,
        Act::Decide => 2,
        Act::AnswerYes => 3,
        Act::AnswerNo => 4,
        Act::Abstain => 5,
    }
}

impl Act {
    /// A short text form.
    pub fn text(&self) -> String {
        match self {
            Act::Apply(r) => format!("apply({r})"),
            Act::Check(f) => format!("check({f})"),
            Act::Decide => "decide".to_string(),
            Act::AnswerYes => "yes".to_string(),
            Act::AnswerNo => "no".to_string(),
            Act::Abstain => "abstain".to_string(),
        }
    }
}

impl Instance {
    /// The initial state.
    pub fn initial(&self) -> MState {
        let mut known = 0u32;
        for a in self.axioms.iter() {
            known |= 1u32 << a;
        }
        MState {
            known,
            decided: false,
            spent: 0,
        }
    }

    /// The remaining budget of a state.
    pub fn remaining(&self, s: &MState) -> u16 {
        self.budget.saturating_sub(s.spent)
    }

    /// The cost of an action.
    pub fn cost(&self, a: &Act) -> u16 {
        match a {
            Act::Apply(r) => self.rules[*r].cost,
            Act::Check(_) => CHECK_COST,
            Act::Decide => DECIDE_COST,
            _ => 0,
        }
    }

    /// The bitmask of the facts in the closure of the axioms (the derivable facts).
    pub fn closure(&self) -> u32 {
        let mut known = self.initial().known;
        loop {
            let mut grew = false;
            for r in self.rules.iter() {
                let pm: u32 = r.prem.iter().map(|&p| 1u32 << p).sum();
                if pm & known == pm && (known >> r.concl) & 1 == 0 {
                    known |= 1u32 << r.concl;
                    grew = true;
                }
            }
            if !grew {
                return known;
            }
        }
    }

    /// Whether the target is derivable from the axioms.
    pub fn target_derivable(&self) -> bool {
        (self.closure() >> self.target) & 1 == 1
    }

    /// Whether a set of known facts is closed: every rule whose premises are known has its
    /// conclusion known.
    pub fn closed(&self, known: u32) -> bool {
        self.rules.iter().all(|r| {
            let pm: u32 = r.prem.iter().map(|&p| 1u32 << p).sum();
            pm & known != pm || (known >> r.concl) & 1 == 1
        })
    }

    /// Structural legality (independent of the budget).
    pub fn legal(&self, s: &MState, a: &Act) -> bool {
        match *a {
            Act::Apply(r) => {
                if r >= self.rules.len() {
                    return false;
                }
                let rule = &self.rules[r];
                let pm: u32 = rule.prem.iter().map(|&p| 1u32 << p).sum();
                pm & s.known == pm && (s.known >> rule.concl) & 1 == 0
            }
            // a subgoal check is available for any fact other than the question itself
            Act::Check(f) => f < self.n && f != self.target && (s.known >> f) & 1 == 0,
            Act::Decide => !s.decided,
            Act::AnswerYes => {
                (s.known >> self.target) & 1 == 1 || (s.decided && self.target_derivable())
            }
            Act::AnswerNo => {
                (self.closed(s.known) && (s.known >> self.target) & 1 == 0)
                    || (s.decided && !self.target_derivable())
            }
            Act::Abstain => true,
        }
    }

    /// Whether an action is affordable with the remaining budget.
    pub fn affordable(&self, s: &MState, a: &Act) -> bool {
        self.cost(a) <= self.remaining(s)
    }

    /// The candidate actions of a state: structurally legal **and** affordable, in a
    /// canonical order. Answers and abstention come first, then `Apply`, `Check`, `Decide`.
    pub fn candidates(&self, s: &MState) -> Vec<Act> {
        let mut out: Vec<Act> = Vec::new();
        for a in [Act::AnswerYes, Act::AnswerNo, Act::Abstain].iter() {
            if self.legal(s, a) {
                out.push(*a);
            }
        }
        for r in 0..self.rules.len() {
            let a = Act::Apply(r);
            if self.legal(s, &a) && self.affordable(s, &a) {
                out.push(a);
            }
        }
        for f in 0..self.n {
            let a = Act::Check(f);
            if self.legal(s, &a) && self.affordable(s, &a) {
                out.push(a);
            }
        }
        if self.legal(s, &Act::Decide) && self.affordable(s, &Act::Decide) {
            out.push(Act::Decide);
        }
        out
    }

    /// Apply an action. `Err` when the action is illegal or unaffordable (an over-budget
    /// attempt is an error: no policy may exceed its budget).
    pub fn apply(&self, s: &MState, a: &Act) -> Result<MState, String> {
        if !self.legal(s, a) {
            return Err(format!("illegal action {}", a.text()));
        }
        if !self.affordable(s, a) {
            return Err(format!(
                "over budget: {} costs {} with {} remaining",
                a.text(),
                self.cost(a),
                self.remaining(s)
            ));
        }
        let mut t = *s;
        t.spent += self.cost(a);
        match *a {
            Act::Apply(r) => {
                t.known |= 1u32 << self.rules[r].concl;
            }
            Act::Check(f) => {
                // a decisive check: the fact becomes known if it is derivable at all
                if (self.closure() >> f) & 1 == 1 {
                    t.known |= 1u32 << f;
                }
            }
            Act::Decide => {
                t.decided = true;
            }
            _ => {}
        }
        Ok(t)
    }

    /// The exact value table `V[S]`: the minimum further cost of a **justified** answer
    /// from the known set `S` (not yet decided).
    ///
    /// `V[S] = 0` when the target is known (answer yes) or `S` is closed without the
    /// target (answer no); otherwise `min(DECIDE_COST, min_r cost(r) + V[S ∪ concl(r)],
    /// min_f CHECK_COST + V[S ∪ f] over derivable f)`.
    pub fn value(&self) -> Vec<u16> {
        let size = 1usize << self.n;
        let mut v = vec![INF; size];
        let tbit = 1u32 << self.target;
        let closure = self.closure();
        let mut masks: Vec<u32> = (0..size as u32).collect();
        masks.sort_by_key(|m| std::cmp::Reverse(m.count_ones()));
        for m in masks {
            if m & tbit != 0 {
                v[m as usize] = 0;
                continue;
            }
            if self.closed(m) {
                v[m as usize] = 0;
                continue;
            }
            let mut best = DECIDE_COST;
            for r in self.rules.iter() {
                let pm: u32 = r.prem.iter().map(|&p| 1u32 << p).sum();
                if pm & m == pm && (m >> r.concl) & 1 == 0 {
                    let nm = m | (1u32 << r.concl);
                    let nv = v[nm as usize];
                    if nv != INF {
                        best = best.min(r.cost + nv);
                    }
                }
            }
            for f in 0..self.n {
                if f == self.target || (m >> f) & 1 == 1 || (closure >> f) & 1 == 0 {
                    continue;
                }
                let nm = m | (1u32 << f);
                let nv = v[nm as usize];
                if nv != INF {
                    best = best.min(CHECK_COST + nv);
                }
            }
            v[m as usize] = best;
        }
        v
    }

    /// The optimal (minimum) cost of a justified answer from the initial state.
    pub fn optimal_cost(&self) -> u16 {
        let v = self.value();
        v[self.initial().known as usize]
    }

    /// The acceptable (value-preserving) actions of a state, given the value table.
    pub fn acceptable(&self, s: &MState, v: &[u16]) -> Vec<Act> {
        let cur = v[s.known as usize];
        let mut out: Vec<Act> = Vec::new();
        for a in self.candidates(s) {
            let c = self.cost(&a);
            let ok = match a {
                Act::AnswerYes | Act::AnswerNo | Act::Abstain => c == 0 && cur == 0,
                Act::Decide => c == cur,
                Act::Apply(r) => {
                    let nm = s.known | (1u32 << self.rules[r].concl);
                    v[nm as usize] != INF && c + v[nm as usize] == cur
                }
                Act::Check(f) => {
                    let nm = if (self.closure() >> f) & 1 == 1 {
                        s.known | (1u32 << f)
                    } else {
                        s.known
                    };
                    v[nm as usize] != INF && c + v[nm as usize] == cur
                }
            };
            if ok {
                out.push(a);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------------
// the generator
// ---------------------------------------------------------------------------------

/// The frozen generator version.
pub const M_VERSION: u32 = 1;
/// The frozen master seed.
pub const M_SEED: u64 = 0x5231_3133_1313;

/// The splits, in report order.
pub const SPLITS: [&str; 5] = [
    "train",
    "test",
    "depth_holdout",
    "composition_holdout",
    "budget_holdout",
];

/// The families, in report order.
pub const FAMILIES: [&str; 4] = ["chain", "diamond", "decoy", "underivable"];

/// A generation configuration.
#[derive(Clone, Copy)]
pub struct Cfg {
    /// Number of facts.
    pub n: u8,
    /// Depth of the derivation chain from the axioms to the target.
    pub depth: u8,
    /// Number of cheap decoy facts.
    pub decoys: u8,
    /// Whether a second (more expensive) derivation of the first subgoal is added.
    pub diamond: bool,
    /// Whether the rule that derives the target is removed (an underivable instance).
    pub underivable: bool,
    /// The slack of the budget over the exact optimal cost (negative: an insufficient
    /// budget, where the only justified outcome is an abstention).
    pub slack: i32,
    /// An offset added to every chain rule cost (makes the derivation more expensive
    /// than the decisive check).
    pub cost_shift: u8,
}

/// Build one instance from a configuration and an rng.
pub fn build(rng: &mut SplitMix64, cfg: &Cfg, id: String, split: &str, family: &str) -> Instance {
    let n = cfg.n.max(4);
    let depth = cfg.depth.max(1).min(n.saturating_sub(3));
    let mut rules: Vec<Rule> = Vec::new();
    // chain: fact depth-1 is derived from the two axioms; fact i is derived from i+1
    let ax0 = depth;
    let ax1 = depth + 1;
    let axioms = vec![ax0, ax1];
    // the rule that derives the last chain fact from the axioms
    let shift = cfg.cost_shift as u16;
    rules.push(Rule {
        prem: vec![ax0, ax1],
        concl: depth - 1,
        cost: 1 + shift + rng.below(2) as u16,
    });
    for i in 0..depth.saturating_sub(1) {
        rules.push(Rule {
            prem: vec![i + 1],
            concl: i,
            cost: 2 + shift + rng.below(2) as u16,
        });
    }
    if cfg.diamond && depth >= 3 {
        // a join: the target needs both subgoals 1 and 2 (a shared subgoal dependency)
        for r in rules.iter_mut() {
            if r.concl == 0 && r.prem.len() == 1 {
                r.prem = vec![1, 2];
            }
        }
    }
    // cheap decoy rules: they look like progress and never reach the target
    let first_decoy = depth + 2;
    for k in 0..cfg.decoys {
        let f = first_decoy + k;
        if f >= n {
            break;
        }
        rules.push(Rule {
            prem: vec![ax0],
            concl: f,
            cost: 1,
        });
        if f + 1 < n && first_decoy + k + 1 < n {
            rules.push(Rule {
                prem: vec![f],
                concl: f + 1,
                cost: 1,
            });
        }
    }
    if cfg.underivable {
        // drop the rule that derives the target
        rules.retain(|r| r.concl != 0);
    }
    Instance {
        id: id.to_string(),
        split: split.to_string(),
        family: family.to_string(),
        n,
        target: 0,
        axioms,
        rules,
        budget: 0,
    }
}

/// A cell of the frozen split plan: `(split, family, cfg, count)`.
pub fn plan() -> Vec<(&'static str, &'static str, Cfg, usize)> {
    let base = |n, depth, decoys, diamond, underivable, slack| Cfg {
        n,
        depth,
        decoys,
        diamond,
        underivable,
        slack,
        cost_shift: 0,
    };
    let costly = |n, depth, decoys, diamond, underivable, slack, shift| Cfg {
        n,
        depth,
        decoys,
        diamond,
        underivable,
        slack,
        cost_shift: shift,
    };
    vec![
        ("train", "chain", base(8, 2, 2, false, false, 0), 20),
        ("train", "chain", base(8, 2, 2, false, false, 1), 20),
        ("train", "chain", base(8, 3, 2, false, false, 1), 30),
        ("train", "diamond", base(8, 3, 1, true, false, 1), 30),
        ("train", "decoy", base(8, 3, 4, false, false, 1), 30),
        ("train", "underivable", base(8, 3, 3, false, true, 1), 30),
        ("train", "underivable", base(8, 3, 3, false, true, 2), 20),
        ("train", "chain", costly(8, 3, 2, false, false, 1, 2), 30),
        ("train", "diamond", costly(8, 3, 1, true, false, 1, 2), 20),
        ("test", "chain", base(8, 2, 2, false, false, 0), 20),
        ("test", "chain", base(8, 2, 2, false, false, 1), 20),
        ("test", "chain", base(8, 3, 2, false, false, 1), 30),
        ("test", "diamond", base(8, 3, 1, true, false, 1), 30),
        ("test", "decoy", base(8, 3, 4, false, false, 1), 30),
        ("test", "underivable", base(8, 3, 3, false, true, 1), 30),
        ("test", "underivable", base(8, 3, 3, false, true, 2), 20),
        ("test", "chain", costly(8, 3, 2, false, false, 1, 2), 30),
        ("test", "diamond", costly(8, 3, 1, true, false, 1, 2), 20),
        ("depth_holdout", "chain", base(11, 5, 2, false, false, 1), 30),
        ("depth_holdout", "diamond", base(11, 5, 2, true, false, 1), 20),
        ("depth_holdout", "underivable", base(11, 5, 3, false, true, 1), 20),
        ("composition_holdout", "decoy", base(11, 4, 6, true, false, 1), 30),
        ("composition_holdout", "underivable", base(11, 4, 6, true, true, 1), 20),
        ("budget_holdout", "chain", base(8, 3, 2, false, false, 4), 20),
        ("budget_holdout", "chain", base(8, 3, 2, false, false, -1), 20),
        ("budget_holdout", "underivable", base(8, 3, 3, false, true, -2), 20),
        ("budget_holdout", "diamond", base(8, 3, 1, true, false, 6), 20),
    ]
}

/// Generate a whole split plan into instances.
///
/// The budget of every instance is fixed **relative to its exact optimal cost**
/// (`budget = max(0, optimal + slack)`), so a slack of zero means that any wasted unit of
/// computation loses the episode and a negative slack means that the only justified
/// outcome is an abstention.
pub fn generate_all() -> Vec<Instance> {
    let mut out: Vec<Instance> = Vec::new();
    for (ci, (split, family, cfg, count)) in plan().into_iter().enumerate() {
        let mut rng = SplitMix64::new(
            M_SEED ^ ((ci as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        for k in 0..count {
            let id = format!("m13/{}/{}/c{}/{}", split, family, ci, k);
            let mut inst = build(&mut rng, &cfg, id, split, family);
            let opt = inst.optimal_cost() as i32;
            inst.budget = (opt + cfg.slack).max(0) as u16;
            out.push(inst);
        }
    }
    out
}

/// A canonical fingerprint of an instance.
pub fn fingerprint(inst: &Instance) -> String {
    let mut s = String::new();
    s.push_str(&format!("n{}|t{}|a{:?}|b{}|", inst.n, inst.target, inst.axioms, inst.budget));
    for r in inst.rules.iter() {
        s.push_str(&format!("{:?}>{}/{};", r.prem, r.concl, r.cost));
    }
    format!("{:016x}", super::alg::fnv1a(&s))
}

/// `(split, count)` over a generated suite.
pub fn split_counts(suite: &[Instance]) -> Vec<(String, usize)> {
    SPLITS
        .iter()
        .map(|s| {
            (
                s.to_string(),
                suite.iter().filter(|i| i.split == *s).count(),
            )
        })
        .collect()
}

/// `(family, count)` over a generated suite.
pub fn family_counts(suite: &[Instance]) -> Vec<(String, usize)> {
    FAMILIES
        .iter()
        .map(|f| {
            (
                f.to_string(),
                suite.iter().filter(|i| i.family == *f).count(),
            )
        })
        .collect()
}

/// A digest of one split.
pub fn split_digest(suite: &[Instance], split: &str) -> String {
    let mut texts: Vec<String> = suite
        .iter()
        .filter(|i| i.split == split)
        .map(|i| format!("{}|{}", i.id, fingerprint(i)))
        .collect();
    texts.sort();
    super::rep::digest(&texts)
}
