//! Shared command-line scanning for the binaries.
//!
//! One scanner, one rule for flags that take no value: the list is passed to
//! [`Scanner::next`] at the call site, so a new boolean flag cannot silently start
//! swallowing the next argument.

/// Walks `std::env::args().skip(1)`.
pub struct Scanner {
    argv: Vec<String>,
    pos: usize,
}

impl Scanner {
    pub fn new() -> Scanner {
        Scanner { argv: std::env::args().skip(1).collect(), pos: 0 }
    }

    /// The next `(key, value)` pair. `bools` are the flags that take no value; every
    /// other key consumes the following argument. `--key=value` is also accepted.
    pub fn next(&mut self, bools: &[&str]) -> Result<Option<(String, String)>, String> {
        if self.pos >= self.argv.len() {
            return Ok(None);
        }
        let raw = self.argv[self.pos].clone();
        self.pos += 1;
        let (key, inline) = match raw.split_once('=') {
            Some((k, v)) => (k.to_string(), Some(v.to_string())),
            None => (raw, None),
        };
        if let Some(v) = inline {
            return Ok(Some((key, v)));
        }
        if bools.contains(&key.as_str()) {
            return Ok(Some((key, String::new())));
        }
        match self.argv.get(self.pos) {
            Some(v) => {
                self.pos += 1;
                Ok(Some((key, v.clone())))
            }
            None => Err(format!("{key} needs a value")),
        }
    }
}

pub fn usize_arg(v: &str, what: &str) -> Result<usize, String> {
    v.parse::<usize>().map_err(|_| format!("bad {what}: {v}"))
}

pub fn u64_arg(v: &str, what: &str) -> Result<u64, String> {
    v.parse::<u64>().map_err(|_| format!("bad {what}: {v}"))
}

pub fn f32_arg(v: &str, what: &str) -> Result<f32, String> {
    v.parse::<f32>().map_err(|_| format!("bad {what}: {v}"))
}
