//! R2-07 — the **independent** answer checker.
//!
//! It reads only the serialised text of the model and of the query, re-derives the
//! topological order itself, and computes the answer by a **different algorithm** than
//! the reference in `cf`:
//!
//! * the reference (`cf::evaluate`) enumerates the `2^n` noise assignments and propagates
//!   each one through the equations;
//! * this checker builds the conditional table `c_i(parents, x_i) = #{u_i : f_i = x_i}`
//!   of every node, enumerates the `2^n` **joint assignments of the endogenous variables**
//!   instead of the noise, and weights each by `prod_i c_i(...)` — the factorised joint
//!   distribution of the structural model. The intervention replaces the factor of the
//!   intervened node by the indicator `2 * [x_i = value]`.
//!
//! Counterfactuals are checked by **abduction first**: the per-node noise support
//! `S_i = {u_i : f_i(parents(e), u_i) = e_i}` is computed from the observed unit `e`, the
//! counterfactual distribution is uniform on the product of the supports, and the
//! interventional value of `Y` is read off the action-modified model for every element of
//! that product.
//!
//! It shares no arithmetic with `cf.rs`: no `Scm` value is ever constructed, every rule is
//! re-implemented from the text.

/// The answer the checker returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked {
    /// Numerator.
    pub numer: u64,
    /// Denominator.
    pub denom: u64,
}

impl Checked {
    /// The answer class `16 * p`.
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
}

/// One parsed equation.
#[derive(Clone, Debug)]
pub struct ParsedNode {
    /// Parent indices.
    pub parents: Vec<usize>,
    /// Truth table, index `(u << k) | parent_bits`.
    pub table: Vec<u8>,
}

/// A parsed model.
#[derive(Clone, Debug)]
pub struct ParsedScm {
    /// Number of variables.
    pub n: usize,
    /// The equations.
    pub nodes: Vec<ParsedNode>,
    /// A topological order derived by the checker itself.
    pub topo: Vec<usize>,
}

impl ParsedScm {
    /// `f_i(parent_bits, u)`.
    fn f(&self, i: usize, pbits: usize, u: usize) -> u8 {
        let k = self.nodes[i].parents.len();
        self.nodes[i].table[(u << k) | pbits]
    }
    /// Parent bits of node `i` under the joint assignment `x`.
    fn pbits(&self, i: usize, x: &[u8]) -> usize {
        let mut b = 0usize;
        for (s, &p) in self.nodes[i].parents.iter().enumerate() {
            if x[p] == 1 {
                b |= 1 << s;
            }
        }
        b
    }
    /// Propagate one noise assignment through the (optionally action-modified) model.
    fn propagate(&self, u: &[u8], do_var: Option<(usize, u8)>) -> Vec<u8> {
        let mut x = vec![0u8; self.n];
        for &v in &self.topo {
            if let Some((d, val)) = do_var {
                if d == v {
                    x[v] = val;
                    continue;
                }
            }
            let b = self.pbits(v, &x);
            x[v] = self.f(v, b, u[v] as usize);
        }
        x
    }
}

/// Parse the text produced by `Scm::to_text`.
pub fn parse_scm(text: &str) -> Result<ParsedScm, String> {
    let mut lines = text.lines();
    let head = lines.next().ok_or("empty model text")?;
    let n: usize = head
        .strip_prefix("n ")
        .ok_or("bad header")?
        .trim()
        .parse()
        .map_err(|_| "bad n")?;
    let mut nodes: Vec<Option<ParsedNode>> = vec![None; n];
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let toks: Vec<&str> = line.split_whitespace().collect();
        if toks.len() != 7 || toks[0] != "node" || toks[2].is_empty() {
            return Err(format!("bad node line: {}", line));
        }
        let idx: usize = toks[1].parse().map_err(|_| "bad node index")?;
        if toks[3] != "parents" || toks[5] != "table" {
            return Err(format!("bad node line: {}", line));
        }
        let parents: Vec<usize> = if toks[4] == "-" {
            Vec::new()
        } else {
            toks[4]
                .split(',')
                .map(|s| s.parse::<usize>().map_err(|_| "bad parent"))
                .collect::<Result<Vec<usize>, &str>>()?
        };
        let table: Vec<u8> = toks[6]
            .bytes()
            .map(|b| match b {
                b'0' => Ok(0u8),
                b'1' => Ok(1u8),
                _ => Err("bad table digit"),
            })
            .collect::<Result<Vec<u8>, &str>>()?;
        if table.len() != 1usize << (parents.len() + 1) {
            return Err(format!("table length {} for {} parents", table.len(), parents.len()));
        }
        if idx >= n {
            return Err("node index out of range".to_string());
        }
        nodes[idx] = Some(ParsedNode { parents, table });
    }
    let nodes: Vec<ParsedNode> = nodes
        .into_iter()
        .enumerate()
        .map(|(i, o)| o.ok_or_else(|| format!("missing node {}", i)))
        .collect::<Result<Vec<_>, String>>()?;
    // Kahn's algorithm: the checker derives the order itself.
    let mut indeg = vec![0usize; n];
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, nd) in nodes.iter().enumerate() {
        indeg[i] = nd.parents.len();
        for &p in &nd.parents {
            children[p].push(i);
        }
    }
    let mut topo = Vec::new();
    let mut ready: Vec<usize> = (0..n).filter(|i| indeg[*i] == 0).collect();
    while let Some(v) = ready.pop() {
        topo.push(v);
        for &c in &children[v] {
            indeg[c] -= 1;
            if indeg[c] == 0 {
                ready.push(c);
            }
        }
    }
    if topo.len() != n {
        return Err("the graph has a cycle".to_string());
    }
    Ok(ParsedScm { n, nodes, topo })
}

/// A parsed query.
#[derive(Clone, Debug)]
pub struct ParsedQuery {
    /// `obs_marginal` | `obs_conditional` | `interventional` | `counterfactual`.
    pub kind: String,
    /// Target variable.
    pub target: usize,
    /// Evidence.
    pub evidence: Vec<(usize, u8)>,
    /// Intervention.
    pub do_var: Option<(usize, u8)>,
}

/// Parse the text produced by `Query::to_text`.
pub fn parse_query(text: &str) -> Result<ParsedQuery, String> {
    let toks: Vec<&str> = text.split_whitespace().collect();
    if toks.len() != 9 || toks[0] != "query" || toks[1] != "kind" || toks[3] != "target" {
        return Err(format!("bad query text: {}", text));
    }
    if toks[5] != "evidence" || toks[7] != "do" {
        return Err(format!("bad query text: {}", text));
    }
    let kind = toks[2].to_string();
    let target: usize = toks[4].parse().map_err(|_| "bad target")?;
    let evidence: Vec<(usize, u8)> = if toks[6] == "-" {
        Vec::new()
    } else {
        toks[6]
            .split(',')
            .map(|kv| {
                let mut it = kv.split('=');
                let v: usize = it.next().ok_or("bad evidence")?.parse().map_err(|_| "bad ev var")?;
                let x: u8 = it.next().ok_or("bad evidence")?.parse().map_err(|_| "bad ev val")?;
                Ok((v, x))
            })
            .collect::<Result<Vec<_>, &str>>()?
    };
    let do_var = if toks[8] == "-" {
        None
    } else {
        let mut it = toks[8].split('=');
        let v: usize = it.next().ok_or("bad do")?.parse().map_err(|_| "bad do var")?;
        let x: u8 = it.next().ok_or("bad do")?.parse().map_err(|_| "bad do val")?;
        Some((v, x))
    };
    Ok(ParsedQuery {
        kind,
        target,
        evidence,
        do_var,
    })
}

/// Recompute the answer of a query from the serialised model and query texts.
pub fn check(scm_text: &str, query_text: &str) -> Result<Checked, String> {
    let scm = parse_scm(scm_text)?;
    let q = parse_query(query_text)?;
    let n = scm.n;
    let full = 1u32 << n;
    match q.kind.as_str() {
        "obs_marginal" | "obs_conditional" | "interventional" => {
            let mut numer = 0u64;
            let mut denom = 0u64;
            for mask in 0..full {
                let x: Vec<u8> = (0..n).map(|i| ((mask >> i) & 1) as u8).collect();
                // weight of this joint assignment = number of noise assignments giving it
                let mut w = 1u64;
                for i in 0..n {
                    if q.kind == "interventional" {
                        if let Some((d, val)) = q.do_var {
                            if d == i {
                                w *= if x[i] == val { 2 } else { 0 };
                                continue;
                            }
                        }
                    }
                    let b = scm.pbits(i, &x);
                    let c = (0..2usize).filter(|u| scm.f(i, b, *u) == x[i]).count() as u64;
                    w *= c;
                }
                if q.kind == "obs_conditional"
                    && !q.evidence.iter().all(|(v, val)| x[*v] == *val)
                {
                    continue;
                }
                denom += w;
                if x[q.target] == 1 {
                    numer += w;
                }
            }
            if denom == 0 {
                return Err("conditioning event has probability zero".to_string());
            }
            Ok(Checked { numer, denom })
        }
        "counterfactual" => {
            // abduction: the per-node noise support given the observed full assignment
            let mut e = vec![0u8; n];
            for (v, val) in &q.evidence {
                e[*v] = *val;
            }
            let mut support: Vec<Vec<u8>> = Vec::new();
            for i in 0..n {
                let b = scm.pbits(i, &e);
                let s: Vec<u8> = (0..2u8).filter(|u| scm.f(i, b, *u as usize) == e[i]).collect();
                if s.is_empty() {
                    return Err("the observed unit has zero probability".to_string());
                }
                support.push(s);
            }
            let mut numer = 0u64;
            let mut denom = 0u64;
            let mut u = vec![0u8; n];
            let mut idx = vec![0usize; n];
            loop {
                for i in 0..n {
                    u[i] = support[i][idx[i]];
                }
                let x = scm.propagate(&u, q.do_var);
                denom += 1;
                numer += x[q.target] as u64;
                // odometer over the product of the supports
                let mut k = 0usize;
                loop {
                    if k == n {
                        return Ok(Checked { numer, denom });
                    }
                    idx[k] += 1;
                    if idx[k] < support[k].len() {
                        break;
                    }
                    idx[k] = 0;
                    k += 1;
                }
            }
        }
        other => Err(format!("unknown query kind {}", other)),
    }
}
