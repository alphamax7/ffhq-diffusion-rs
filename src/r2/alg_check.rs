//! R2-08 — the independent trace checker.
//!
//! It takes only the **serialised text** of an instance and of a trace, and re-validates
//! every operation and the final result with its own parser and its own re-implementation
//! of the transition rules. It never constructs a [`crate::r2::alg::Instance`], never
//! calls [`crate::r2::alg::apply`] and never sees the reference oracle.
//!
//! A trace is accepted when
//!
//! 1. every line is a well-formed operation of the instance's task type,
//! 2. every operation is legal in the state it is applied to,
//! 3. the number of operations does not exceed the budget, and
//! 4. the trace ends with `stop` and the state at that point satisfies the goal.
//!
//! Instance text (one directive per line):
//!
//! ```text
//! task reach | shortest | seq | csp
//! n <int>                 (graph, csp)
//! start <int> | <string>  (graph | seq)
//! target <int> | <string> (graph | seq)
//! waypoint <int>          (graph, repeatable, in order)
//! edge <u> <v>            (graph, csp)
//! rule <lhs> -> <rhs>     (seq)
//! via <string>            (seq, optional)
//! k <int>                 (csp)
//! budget <int>
//! ```

/// What the checker found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    /// The task name from the instance text.
    pub task: String,
    /// Number of operations in the trace.
    pub steps: usize,
    /// Whether the trace ended with `stop`.
    pub stopped: bool,
    /// Whether the final state satisfies the goal.
    pub goal: bool,
}

impl Report {
    /// Accepted: every operation legal, the trace stopped, the goal holds.
    pub fn accepted(&self) -> bool {
        self.stopped && self.goal
    }
}

struct GraphText {
    n: usize,
    start: usize,
    target: usize,
    waypoints: Vec<usize>,
    edges: Vec<(usize, usize)>,
}

struct SeqText {
    rules: Vec<(String, String)>,
    start: String,
    target: String,
    via: Option<String>,
}

struct CspText {
    n: usize,
    k: usize,
    edges: Vec<(usize, usize)>,
}

fn num(tok: Option<&str>, what: &str) -> Result<usize, String> {
    tok.ok_or_else(|| format!("missing value for {}", what))?
        .parse::<usize>()
        .map_err(|_| format!("bad integer for {}", what))
}

/// Check a trace against an instance, both given as text.
pub fn check(instance_text: &str, trace_text: &str) -> Result<Report, String> {
    let mut task = String::new();
    let mut budget: Option<usize> = None;
    let mut n: Option<usize> = None;
    let mut k: Option<usize> = None;
    let mut gstart: Option<usize> = None;
    let mut gtarget: Option<usize> = None;
    let mut waypoints: Vec<usize> = Vec::new();
    let mut edges: Vec<(usize, usize)> = Vec::new();
    let mut sstart: Option<String> = None;
    let mut starget: Option<String> = None;
    let mut via: Option<String> = None;
    let mut rules: Vec<(String, String)> = Vec::new();

    for line in instance_text.lines() {
        let t: Vec<&str> = line.split_whitespace().collect();
        if t.is_empty() {
            continue;
        }
        match t[0] {
            "task" => task = t.get(1).copied().unwrap_or("").to_string(),
            "budget" => budget = Some(num(t.get(1).copied(), "budget")?),
            "n" => n = Some(num(t.get(1).copied(), "n")?),
            "k" => k = Some(num(t.get(1).copied(), "k")?),
            "start" => {
                if task == "seq" {
                    sstart = Some(t.get(1).copied().unwrap_or("").to_string());
                } else {
                    gstart = Some(num(t.get(1).copied(), "start")?);
                }
            }
            "target" => {
                if task == "seq" {
                    starget = Some(t.get(1).copied().unwrap_or("").to_string());
                } else {
                    gtarget = Some(num(t.get(1).copied(), "target")?);
                }
            }
            "waypoint" => waypoints.push(num(t.get(1).copied(), "waypoint")?),
            "edge" => {
                let u = num(t.get(1).copied(), "edge u")?;
                let v = num(t.get(2).copied(), "edge v")?;
                edges.push((u, v));
            }
            "via" => via = Some(t.get(1).copied().unwrap_or("").to_string()),
            "rule" => {
                // rule <lhs> -> <rhs>
                let lhs = t.get(1).copied().unwrap_or("").to_string();
                if t.get(2).copied() != Some("->") {
                    return Err("rule line without ->".to_string());
                }
                let rhs = t.get(3).copied().unwrap_or("").to_string();
                rules.push((lhs, rhs));
            }
            other => return Err(format!("unknown directive {}", other)),
        }
    }
    let budget = budget.ok_or_else(|| "no budget".to_string())?;

    // ---- replay
    let mut steps = 0usize;
    let mut stopped = false;
    let mut goal = false;

    match task.as_str() {
        "reach" | "shortest" => {
            let g = GraphText {
                n: n.ok_or_else(|| "no n".to_string())?,
                start: gstart.ok_or_else(|| "no start".to_string())?,
                target: gtarget.ok_or_else(|| "no target".to_string())?,
                waypoints,
                edges,
            };
            let mut cur = g.start;
            let mut phase = 0usize;
            while phase < g.waypoints.len() && g.waypoints[phase] == cur {
                phase += 1;
            }
            for line in trace_text.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                if t.is_empty() {
                    continue;
                }
                steps += 1;
                if steps > budget {
                    return Err("trace exceeds the budget".to_string());
                }
                match t[0] {
                    "stop" => {
                        stopped = true;
                        goal = cur == g.target && phase == g.waypoints.len();
                        break;
                    }
                    "goto" => {
                        let v = num(t.get(1).copied(), "goto")?;
                        if v >= g.n {
                            return Err(format!("goto {} is out of range", v));
                        }
                        if !g.edges.iter().any(|&(a, b)| a == cur && b == v) {
                            return Err(format!("goto {} is not an edge from {}", v, cur));
                        }
                        cur = v;
                        if phase < g.waypoints.len() && g.waypoints[phase] == v {
                            phase += 1;
                        }
                    }
                    other => return Err(format!("operation {} does not belong to {}", other, task)),
                }
            }
        }
        "seq" => {
            let q = SeqText {
                rules,
                start: sstart.ok_or_else(|| "no start".to_string())?,
                target: starget.ok_or_else(|| "no target".to_string())?,
                via,
            };
            let mut s: Vec<char> = q.start.chars().collect();
            let mut phase = match &q.via {
                Some(v) if *v == q.start => 1usize,
                _ => 0,
            };
            for line in trace_text.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                if t.is_empty() {
                    continue;
                }
                steps += 1;
                if steps > budget {
                    return Err("trace exceeds the budget".to_string());
                }
                match t[0] {
                    "stop" => {
                        stopped = true;
                        let cur: String = s.iter().collect();
                        goal = cur == q.target && (q.via.is_none() || phase == 1);
                        break;
                    }
                    "rewrite" => {
                        let r = num(t.get(1).copied(), "rewrite rule")?;
                        let i = num(t.get(2).copied(), "rewrite position")?;
                        let (lhs, rhs) = q
                            .rules
                            .get(r)
                            .ok_or_else(|| format!("no rule {}", r))?;
                        let l: Vec<char> = lhs.chars().collect();
                        let rr: Vec<char> = rhs.chars().collect();
                        if i + l.len() > s.len() {
                            return Err(format!("rewrite {} {} is out of range", r, i));
                        }
                        if s[i..i + l.len()] != l[..] {
                            return Err(format!("rule {} does not match at {}", r, i));
                        }
                        let nl = s.len() - l.len() + rr.len();
                        if nl > 9 {
                            return Err("rewrite exceeds the maximum string length".to_string());
                        }
                        let mut ns: Vec<char> = Vec::with_capacity(nl);
                        ns.extend_from_slice(&s[..i]);
                        ns.extend_from_slice(&rr);
                        ns.extend_from_slice(&s[i + l.len()..]);
                        s = ns;
                        if phase == 0 {
                            if let Some(v) = &q.via {
                                let cur: String = s.iter().collect();
                                if cur == *v {
                                    phase = 1;
                                }
                            }
                        }
                    }
                    other => return Err(format!("operation {} does not belong to seq", other)),
                }
            }
        }
        "csp" => {
            let c = CspText {
                n: n.ok_or_else(|| "no n".to_string())?,
                k: k.ok_or_else(|| "no k".to_string())?,
                edges,
            };
            let mut assign = vec![-1i32; c.n];
            let mut domains = vec![(1u32 << c.k) - 1; c.n];
            let nb = |x: usize| -> Vec<usize> {
                let mut v: Vec<usize> = Vec::new();
                for &(a, b) in &c.edges {
                    if a == x {
                        v.push(b);
                    }
                    if b == x {
                        v.push(a);
                    }
                }
                v
            };
            for line in trace_text.lines() {
                let t: Vec<&str> = line.split_whitespace().collect();
                if t.is_empty() {
                    continue;
                }
                steps += 1;
                if steps > budget {
                    return Err("trace exceeds the budget".to_string());
                }
                match t[0] {
                    "stop" => {
                        stopped = true;
                        goal = (0..c.n).all(|x| assign[x] >= 0);
                        break;
                    }
                    "assign" => {
                        let x = num(t.get(1).copied(), "assign variable")?;
                        let col = num(t.get(2).copied(), "assign colour")?;
                        if x >= c.n || col >= c.k {
                            return Err("assign is out of range".to_string());
                        }
                        if assign[x] >= 0 {
                            return Err(format!("variable {} is already assigned", x));
                        }
                        if (domains[x] >> col) & 1 == 0 {
                            return Err(format!("colour {} is not in the domain of {}", col, x));
                        }
                        for y in nb(x) {
                            if assign[y] == col as i32 {
                                return Err(format!("{} and {} would both be {}", x, y, col));
                            }
                            if assign[y] < 0 && (domains[y] & !(1u32 << col)) == 0 {
                                return Err(format!("assigning {} = {} empties the domain of {}", x, col, y));
                            }
                        }
                        assign[x] = col as i32;
                        domains[x] = 1u32 << col;
                        for y in nb(x) {
                            if assign[y] < 0 {
                                domains[y] &= !(1u32 << col);
                            }
                        }
                    }
                    other => return Err(format!("operation {} does not belong to csp", other)),
                }
            }
        }
        other => return Err(format!("unknown task {}", other)),
    }

    Ok(Report {
        task,
        steps,
        stopped,
        goal,
    })
}
