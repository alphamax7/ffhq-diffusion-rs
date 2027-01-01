//! R2-07 — causal and counterfactual reasoning: the symbolic environment.
//!
//! A **structural causal model** (SCM) is a finite, fully specified causal system:
//!
//! * endogenous variables `X_0 .. X_{n-1}`, each Boolean, in a fixed topological order
//!   `topo`;
//! * for every variable one independent exogenous noise bit `U_i ~ Uniform{0,1}`;
//! * a structural equation `X_i = f_i(parents(X_i), U_i)`, where `f_i` is given as a
//!   complete truth table over the (at most two) parents and the noise bit.
//!
//! Nothing is estimated and nothing is continuous: the whole joint distribution is a
//! finite uniform distribution over the `2^n` noise assignments, so every query below has
//! an exact rational answer obtained by enumeration.
//!
//! ## The three semantics (explicit)
//!
//! | query | meaning | how it is computed |
//! | --- | --- | --- |
//! | `obs_marginal` | `P(Y = 1)` | enumerate `u`, propagate the *unmodified* equations |
//! | `obs_conditional` | `P(Y = 1 | E = e)` | enumerate `u`, keep only those whose propagated state matches the evidence |
//! | `interventional` | `P(Y = 1 | do(X = x))` | replace the equation of `X` by the constant `x` (cut its incoming edges), enumerate `u` |
//! | `counterfactual` | `P(Y_{do(X=x)} = 1 | E = e)` with `E` a *full* assignment | abduction: keep the `u` consistent with the observed state `e`; action: cut the equation of `X`; prediction: propagate the same `u` |
//!
//! The distinction matters: conditioning on `X` re-weights the noise according to the
//! observed value, while `do(X = x)` replaces the mechanism that produced `X`. The
//! generator keeps both, and the split `matched_confounding` contains pairs of instances
//! that differ **only** in this semantics and have different answers.
//!
//! ## The answer
//!
//! Every query answers `p = P(Y = 1 | context)` as an exact rational `numer/denom`.
//! Because `n <= 5`, `denom` divides `2^n` for the observational and interventional
//! queries, so `16 * p` is an integer: the answer class is `j = 16 * p` in `0..=16`.
//! Counterfactual queries in this benchmark are posed on a *fully specified unit* whose
//! noise is uniquely identifiable (see `cf_gen`), so their answer is the exact value
//! `j = 0` or `j = 16`. One answer alphabet (`0..=16`) covers all four query types.
//!
//! This module is the reference: [`evaluate`] computes the answer by enumerating the
//! noise. It never sees a learned model. `cf_check` re-derives the same answer from the
//! serialised text by a different algorithm (joint-assignment enumeration).

/// Largest number of endogenous variables.
pub const MAX_VARS: usize = 5;
/// Number of answer classes: `j = 16 * P(Y = 1)`, `j` in `0..=16`.
pub const N_ANS: usize = 17;
/// The class that corresponds to probability one half.
pub const ANS_HALF: usize = 8;

/// The largest number of parents a variable may have.
pub const MAX_PARENTS: usize = 2;

/// One structural equation `X_i = f_i(parents, u)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Node {
    /// Parent node indices, at most [`MAX_PARENTS`], in truth-table bit order.
    pub parents: Vec<usize>,
    /// The truth table. Length `2^(parents.len() + 1)`; index
    /// `(u << parents.len()) | parent_bits`, where `parent_bits` has bit `s` set when
    /// parent slot `s` takes the value 1.
    pub table: Vec<u8>,
}

impl Node {
    /// Evaluate the equation for the given parent values and noise bit.
    pub fn eval(&self, pbits: usize, u: u8) -> u8 {
        let k = self.parents.len();
        self.table[(u as usize) << k | pbits]
    }
    /// `P(X_i = 1 | parents = pbits)`, as the count of noise values that produce 1 out of 2.
    pub fn one_count(&self, pbits: usize) -> u32 {
        (0..2u8).filter(|u| self.eval(pbits, *u) == 1).count() as u32
    }
    /// Number of parents.
    pub fn arity(&self) -> usize {
        self.parents.len()
    }
}

/// A structural causal model in **serialisation order** (the node indices carry no
/// topological information) plus one topological order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scm {
    /// The equations, indexed by node.
    pub nodes: Vec<Node>,
    /// A topological order: `topo[k]` is the node whose parents all appear earlier.
    pub topo: Vec<usize>,
    /// Randomised display names (one per node).
    pub names: Vec<String>,
}

impl Scm {
    /// Number of variables.
    pub fn n(&self) -> usize {
        self.nodes.len()
    }
    /// Check that `topo` is a valid topological order of the graph.
    pub fn topo_valid(&self) -> bool {
        let mut seen = vec![false; self.n()];
        for &v in &self.topo {
            for &p in &self.nodes[v].parents {
                if !seen[p] {
                    return false;
                }
            }
            seen[v] = true;
        }
        seen.iter().all(|x| *x)
    }
    /// Number of edges.
    pub fn edges(&self) -> usize {
        self.nodes.iter().map(|x| x.parents.len()).sum()
    }
    /// Children lists.
    pub fn children(&self) -> Vec<Vec<usize>> {
        let mut c = vec![Vec::new(); self.n()];
        for (i, nd) in self.nodes.iter().enumerate() {
            for &p in &nd.parents {
                c[p].push(i);
            }
        }
        c
    }
    /// Depth of every node (roots have depth 0).
    pub fn depths(&self) -> Vec<usize> {
        let mut d = vec![0usize; self.n()];
        for &v in &self.topo {
            let mut m = 0;
            for &p in &self.nodes[v].parents {
                m = m.max(d[p] + 1);
            }
            d[v] = m;
        }
        d
    }
    /// Whether some node has at least two parents (a collider / interaction).
    pub fn has_collider(&self) -> bool {
        self.nodes.iter().any(|x| x.parents.len() >= 2)
    }
    /// Ancestors of `v` (excluding `v`).
    pub fn ancestors(&self, v: usize) -> Vec<bool> {
        let mut a = vec![false; self.n()];
        let mut stack = vec![v];
        while let Some(x) = stack.pop() {
            for &p in &self.nodes[x].parents {
                if !a[p] {
                    a[p] = true;
                    stack.push(p);
                }
            }
        }
        a
    }
    /// Descendants of `v` (excluding `v`).
    pub fn descendants(&self, v: usize) -> Vec<bool> {
        let ch = self.children();
        let mut d = vec![false; self.n()];
        let mut stack = vec![v];
        while let Some(x) = stack.pop() {
            for &c in &ch[x] {
                if !d[c] {
                    d[c] = true;
                    stack.push(c);
                }
            }
        }
        d
    }

    /// Propagate one noise assignment through the equations.
    ///
    /// `do_var = Some((x, v))` replaces the equation of node `x` by the constant `v`
    /// (the incoming edges of `x` are cut). The returned vector is the value of every
    /// endogenous variable.
    pub fn eval(&self, u: &[u8], do_var: Option<(usize, u8)>) -> Vec<u8> {
        let n = self.n();
        let mut x = vec![0u8; n];
        for &v in &self.topo {
            if let Some((d, val)) = do_var {
                if d == v {
                    x[v] = val;
                    continue;
                }
            }
            let mut bits = 0usize;
            for (s, &p) in self.nodes[v].parents.iter().enumerate() {
                if x[p] == 1 {
                    bits |= 1 << s;
                }
            }
            x[v] = self.nodes[v].eval(bits, u[v]);
        }
        x
    }

    /// `P(X_v = 1)` as (count of noise assignments, `2^n`).
    pub fn marginal(&self, v: usize) -> (u64, u64) {
        let n = self.n();
        let mut c = 0u64;
        for mask in 0..(1u32 << n) {
            let u: Vec<u8> = (0..n).map(|i| ((mask >> i) & 1) as u8).collect();
            c += self.eval(&u, None)[v] as u64;
        }
        (c, 1u64 << n)
    }

    /// The canonical text of the model (equations in serialisation order, with names).
    pub fn to_text(&self) -> String {
        let mut s = format!("n {}\n", self.n());
        for (i, nd) in self.nodes.iter().enumerate() {
            let ps: Vec<String> = nd.parents.iter().map(|p| p.to_string()).collect();
            let ts: Vec<String> = nd.table.iter().map(|t| t.to_string()).collect();
            s.push_str(&format!(
                "node {} {} parents {} table {}\n",
                i,
                self.names[i],
                if ps.is_empty() {
                    "-".to_string()
                } else {
                    ps.join(",")
                },
                ts.join("")
            ));
        }
        s
    }
}

/// The four query semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// `P(Y = 1)`.
    ObsMarginal,
    /// `P(Y = 1 | E = e)`.
    ObsConditional,
    /// `P(Y = 1 | do(X = x))`.
    Interventional,
    /// `P(Y_{do(X=x)} = 1 | E = e)`, `E` a full assignment (a specified unit).
    Counterfactual,
}

/// All query kinds, in report order.
pub const KINDS: [Kind; 4] = [
    Kind::ObsMarginal,
    Kind::ObsConditional,
    Kind::Interventional,
    Kind::Counterfactual,
];

impl Kind {
    /// The name used in reports and JSON.
    pub fn name(self) -> &'static str {
        match self {
            Kind::ObsMarginal => "obs_marginal",
            Kind::ObsConditional => "obs_conditional",
            Kind::Interventional => "interventional",
            Kind::Counterfactual => "counterfactual",
        }
    }
    /// Index in [`KINDS`].
    pub fn id(self) -> usize {
        match self {
            Kind::ObsMarginal => 0,
            Kind::ObsConditional => 1,
            Kind::Interventional => 2,
            Kind::Counterfactual => 3,
        }
    }
    /// The kind with index `i`.
    pub fn from_id(i: usize) -> Kind {
        KINDS[i]
    }
}

/// One query: what is asked of the model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Query {
    /// The semantics.
    pub kind: Kind,
    /// The queried variable `Y`.
    pub target: usize,
    /// Observed variables (conditioning). Empty for `ObsMarginal` and `Interventional`;
    /// a full assignment for `Counterfactual`.
    pub evidence: Vec<(usize, u8)>,
    /// The intervention `do(X = x)` for the interventional and counterfactual kinds.
    pub do_var: Option<(usize, u8)>,
}

impl Query {
    /// The canonical text of the query.
    pub fn to_text(&self) -> String {
        let ev: Vec<String> = self
            .evidence
            .iter()
            .map(|(v, x)| format!("{}={}", v, x))
            .collect();
        let d = match self.do_var {
            Some((v, x)) => format!("{}={}", v, x),
            None => "-".to_string(),
        };
        format!(
            "query kind {} target {} evidence {} do {}",
            self.kind.name(),
            self.target,
            if ev.is_empty() {
                "-".to_string()
            } else {
                ev.join(",")
            },
            d
        )
    }
}

/// An exact rational answer `numer / denom`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Answer {
    /// Numerator (count of consistent noise assignments that give `Y = 1`).
    pub numer: u64,
    /// Denominator (count of consistent noise assignments).
    pub denom: u64,
}

impl Answer {
    /// The answer class `j = 16 * p`, `0..=16`. Returns `None` when `16 * p` is not an
    /// integer (which the generator never produces).
    pub fn class(&self) -> Option<usize> {
        if self.denom == 0 {
            return None;
        }
        let num = self.numer * 16;
        if num % self.denom != 0 {
            return None;
        }
        Some((num / self.denom) as usize)
    }
    /// The probability as a float.
    pub fn p(&self) -> f64 {
        if self.denom == 0 {
            f64::NAN
        } else {
            self.numer as f64 / self.denom as f64
        }
    }
    /// The exact fraction in lowest terms, as text.
    pub fn text(&self) -> String {
        let g = gcd(self.numer, self.denom);
        format!("{}/{}", self.numer / g.max(1), self.denom / g.max(1))
    }
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The reference evaluator: enumerate the `2^n` noise assignments.
///
/// Returns `None` when the conditioning event has probability zero (the generator never
/// emits such a query).
pub fn evaluate(scm: &Scm, q: &Query) -> Option<Answer> {
    let n = scm.n();
    let mut numer = 0u64;
    let mut denom = 0u64;
    for mask in 0..(1u32 << n) {
        let u: Vec<u8> = (0..n).map(|i| ((mask >> i) & 1) as u8).collect();
        match q.kind {
            Kind::ObsMarginal => {
                let x = scm.eval(&u, None);
                denom += 1;
                numer += x[q.target] as u64;
            }
            Kind::ObsConditional => {
                let x = scm.eval(&u, None);
                if q.evidence.iter().all(|(v, val)| x[*v] == *val) {
                    denom += 1;
                    numer += x[q.target] as u64;
                }
            }
            Kind::Interventional => {
                let x = scm.eval(&u, q.do_var);
                denom += 1;
                numer += x[q.target] as u64;
            }
            Kind::Counterfactual => {
                let x = scm.eval(&u, None);
                if q.evidence.iter().all(|(v, val)| x[*v] == *val) {
                    denom += 1;
                    let xd = scm.eval(&u, q.do_var);
                    numer += xd[q.target] as u64;
                }
            }
        }
    }
    if denom == 0 {
        None
    } else {
        Some(Answer { numer, denom })
    }
}

/// The same enumeration as [`evaluate`], but returning the answer for **every** variable
/// as the target: `out[v] = P(X_v = 1 | context)`. Used as an intermediate supervision
/// signal; it is a pure function of the model and the query.
pub fn evaluate_all(scm: &Scm, q: &Query) -> Option<Vec<Answer>> {
    let n = scm.n();
    let mut numer = vec![0u64; n];
    let mut denom = 0u64;
    for mask in 0..(1u32 << n) {
        let u: Vec<u8> = (0..n).map(|i| ((mask >> i) & 1) as u8).collect();
        match q.kind {
            Kind::ObsMarginal => {
                let x = scm.eval(&u, None);
                denom += 1;
                for v in 0..n {
                    numer[v] += x[v] as u64;
                }
            }
            Kind::ObsConditional => {
                let x = scm.eval(&u, None);
                if q.evidence.iter().all(|(v, val)| x[*v] == *val) {
                    denom += 1;
                    for v in 0..n {
                        numer[v] += x[v] as u64;
                    }
                }
            }
            Kind::Interventional => {
                let x = scm.eval(&u, q.do_var);
                denom += 1;
                for v in 0..n {
                    numer[v] += x[v] as u64;
                }
            }
            Kind::Counterfactual => {
                let x = scm.eval(&u, None);
                if q.evidence.iter().all(|(v, val)| x[*v] == *val) {
                    denom += 1;
                    let xd = scm.eval(&u, q.do_var);
                    for v in 0..n {
                        numer[v] += xd[v] as u64;
                    }
                }
            }
        }
    }
    if denom == 0 {
        None
    } else {
        Some(
            numer
                .into_iter()
                .map(|k| Answer { numer: k, denom })
                .collect(),
        )
    }
}

/// The noise assignments consistent with a full observation `x` of every variable.
///
/// Because the noise enters each equation separately, consistency factorises: node `i`
/// admits the noise values `u` with `f_i(parents(x), u) = x_i`.
pub fn consistent_noise(scm: &Scm, x: &[u8]) -> Vec<Vec<u8>> {
    let n = scm.n();
    let mut out: Vec<Vec<u8>> = vec![vec![]];
    for &v in &scm.topo {
        let mut bits = 0usize;
        for (s, &p) in scm.nodes[v].parents.iter().enumerate() {
            if x[p] == 1 {
                bits |= 1 << s;
            }
        }
        let opts: Vec<u8> = (0..2u8)
            .filter(|u| scm.nodes[v].eval(bits, *u) == x[v])
            .collect();
        let mut next: Vec<Vec<u8>> = Vec::new();
        for pref in &out {
            for u in &opts {
                let mut w = pref.clone();
                w.push(*u);
                next.push(w);
            }
        }
        out = next;
        if out.is_empty() {
            return out;
        }
    }
    // the collected vectors are in topological order; convert to node-index order
    out.iter()
        .map(|u_topo| {
            let mut u = vec![0u8; n];
            for (k, &v) in scm.topo.iter().enumerate() {
                u[v] = u_topo[k];
            }
            u
        })
        .collect()
}

/// Advance to the next lexicographic permutation; false when the last one was reached.
fn next_permutation(p: &mut [usize]) -> bool {
    let n = p.len();
    if n < 2 {
        return false;
    }
    let mut i = n - 1;
    while i > 0 && p[i - 1] >= p[i] {
        i -= 1;
    }
    if i == 0 {
        return false;
    }
    let mut j = n - 1;
    while p[j] <= p[i - 1] {
        j -= 1;
    }
    p.swap(i - 1, j);
    p[i..].reverse();
    true
}

/// A canonical, name-free key for a (model, query) pair: the lexicographically smallest
/// serialisation over all permutations of the node indices. Two instances have the same
/// key exactly when they are the same causal system and query up to renaming.
pub fn canonical_key(scm: &Scm, q: &Query) -> String {
    let n = scm.n();
    let mut perm: Vec<usize> = (0..n).collect();
    let mut best: Option<String> = None;
    loop {
        let mut parts: Vec<String> = Vec::new();
        for i in 0..n {
            let nd = &scm.nodes[perm[i]];
            let ps: Vec<String> = nd
                .parents
                .iter()
                .map(|p| perm.iter().position(|x| x == p).unwrap().to_string())
                .collect();
            let ts: String = nd.table.iter().map(|t| t.to_string()).collect();
            parts.push(format!("{}({}){}", i, ps.join(","), ts));
        }
        let ev: Vec<String> = q
            .evidence
            .iter()
            .map(|(v, x)| format!("{}={}", perm.iter().position(|y| y == v).unwrap(), x))
            .collect();
        let d = match q.do_var {
            Some((v, x)) => format!("{}={}", perm.iter().position(|y| *y == v).unwrap(), x),
            None => "-".to_string(),
        };
        let s = format!(
            "{}|{}|{}|{}|{}|{}",
            parts.join(";"),
            q.kind.name(),
            perm.iter().position(|y| y == &q.target).unwrap(),
            ev.join(","),
            d,
            n
        );
        if best.as_ref().map_or(true, |b| s < *b) {
            best = Some(s);
        }
        if !next_permutation(&mut perm) {
            break;
        }
    }
    best.unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(parents: &[usize], table: &[u8]) -> Node {
        Node {
            parents: parents.to_vec(),
            table: table.to_vec(),
        }
    }

    #[test]
    fn table_index_convention() {
        // X = parent AND u  ->  table over (pa, u): idx = (u << 1) | pa
        let nd = node(&[0], &[0, 0, 0, 1]);
        assert_eq!(nd.eval(0, 0), 0);
        assert_eq!(nd.eval(1, 0), 0);
        assert_eq!(nd.eval(0, 1), 0);
        assert_eq!(nd.eval(1, 1), 1);
    }

    #[test]
    fn canonical_key_ignores_names_and_order() {
        let a = Scm {
            nodes: vec![node(&[], &[0, 1]), node(&[0], &[0, 1, 1, 0])],
            topo: vec![0, 1],
            names: vec!["a".into(), "b".into()],
        };
        let b = Scm {
            nodes: vec![node(&[1], &[0, 1, 1, 0]), node(&[], &[0, 1])],
            topo: vec![1, 0],
            names: vec!["q".into(), "z".into()],
        };
        let qa = Query {
            kind: Kind::ObsMarginal,
            target: 1,
            evidence: vec![],
            do_var: None,
        };
        let qb = Query {
            kind: Kind::ObsMarginal,
            target: 0,
            evidence: vec![],
            do_var: None,
        };
        assert_eq!(canonical_key(&a, &qa), canonical_key(&b, &qb));
    }
}
