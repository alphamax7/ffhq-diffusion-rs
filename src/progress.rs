//! A tiny zero-dependency progress bar (tqdm-style) drawn on stderr.
//!
//! ```
//! use ffhq_diffusion_rs::progress::Progress;
//! let mut bar = Progress::new(100, "steps");
//! for s in 0..100 {
//!     bar.set_postfix(&format!("loss {:.4}", 1.0 / (s + 1) as f32));
//!     bar.inc(1);
//! }
//! bar.finish();
//! ```
//!
//! It rewrites one line in place with `\r`, throttles redraws to ~12 per second, and
//! disables itself (printing nothing but the final line) when stderr is not a terminal or
//! `NO_PROGRESS` is set in the environment. `println` prints a message above the bar
//! without smearing the line.

use std::io::{IsTerminal, Write};
use std::time::{Duration, Instant};

const BAR_WIDTH: usize = 24;
const MIN_INTERVAL: Duration = Duration::from_millis(80);

/// One progress bar. Dropping it finishes the bar.
pub struct Progress {
    label: String,
    total: usize,
    pos: usize,
    unit: &'static str,
    postfix: String,
    start: Instant,
    last_draw: Instant,
    drawn_once: bool,
    last_len: usize,
    enabled: bool,
    finished: bool,
}

impl Progress {
    /// A bar over `total` items labelled `label`.
    pub fn new(total: usize, label: &str) -> Progress {
        let enabled = std::env::var_os("NO_PROGRESS").is_none() && std::io::stderr().is_terminal();
        Progress {
            label: label.to_string(),
            total,
            pos: 0,
            unit: "it",
            postfix: String::new(),
            start: Instant::now(),
            last_draw: Instant::now(),
            drawn_once: false,
            last_len: 0,
            enabled,
            finished: false,
        }
    }

    /// A bar that never draws anything (for library code that wants the same API).
    pub fn hidden(total: usize, label: &str) -> Progress {
        let mut p = Progress::new(total, label);
        p.enabled = false;
        p
    }

    /// Unit name shown after the counts (default `it`).
    pub fn with_unit(mut self, unit: &'static str) -> Progress {
        self.unit = unit;
        self
    }

    /// Text appended to the right of the bar, e.g. `loss 0.0412`.
    pub fn set_postfix(&mut self, msg: &str) {
        self.postfix = msg.to_string();
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn total(&self) -> usize {
        self.total
    }

    /// Advance by `n` items (draws if enough time has passed).
    pub fn inc(&mut self, n: usize) {
        self.pos += n;
        self.maybe_draw();
    }

    /// Set the absolute position.
    pub fn set(&mut self, pos: usize) {
        self.pos = pos;
        self.maybe_draw();
    }

    /// Print a message above the bar (clears the line, prints, redraws).
    pub fn println(&mut self, msg: &str) {
        if !self.enabled {
            println!("{msg}");
            return;
        }
        self.clear_line();
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err, "{msg}");
        let _ = err.flush();
        self.last_len = 0;
        self.draw();
    }

    /// Finish the bar: draws the final state and moves to a new line.
    pub fn finish(&mut self) {
        if self.finished {
            return;
        }
        self.finished = true;
        if !self.enabled {
            return;
        }
        self.clear_line();
        self.draw_now(true);
        let mut err = std::io::stderr().lock();
        let _ = writeln!(err);
        let _ = err.flush();
    }

    fn clear_line(&mut self) {
        if self.last_len == 0 {
            return;
        }
        let mut err = std::io::stderr().lock();
        let _ = write!(err, "\r{}\r", " ".repeat(self.last_len));
        let _ = err.flush();
        self.last_len = 0;
    }

    fn maybe_draw(&mut self) {
        if !self.enabled {
            return;
        }
        if self.drawn_once && self.last_draw.elapsed() < MIN_INTERVAL && self.pos < self.total {
            return;
        }
        self.draw_now(false);
    }

    fn draw(&mut self) {
        if !self.enabled {
            return;
        }
        self.draw_now(false);
    }

    fn draw_now(&mut self, force: bool) {
        if !self.enabled || (self.finished && !force) {
            return;
        }
        self.last_draw = Instant::now();
        self.drawn_once = true;
        let line = self.render();
        let pad = self.last_len.saturating_sub(line.len());
        let mut err = std::io::stderr().lock();
        let _ = write!(err, "\r{}{}", line, " ".repeat(pad));
        let _ = err.flush();
        self.last_len = line.len();
    }

    fn render(&self) -> String {
        let frac = if self.total == 0 {
            0.0
        } else {
            (self.pos as f64 / self.total as f64).clamp(0.0, 1.0)
        };
        let filled = (frac * BAR_WIDTH as f64).round() as usize;
        let bar: String = std::iter::repeat('#')
            .take(filled.min(BAR_WIDTH))
            .chain(std::iter::repeat('-').take(BAR_WIDTH - filled.min(BAR_WIDTH)))
            .collect();
        let elapsed = self.start.elapsed().as_secs_f64().max(1e-9);
        let rate = self.pos as f64 / elapsed;
        let eta = if rate > 0.0 && self.total > self.pos {
            let secs = (self.total - self.pos) as f64 / rate;
            format!(" ETA {}", fmt_secs(secs))
        } else {
            String::new()
        };
        let counts = if self.total == 0 {
            format!("{} {}", self.pos, self.unit)
        } else {
            format!("{}/{} {}", self.pos, self.total, self.unit)
        };
        format!(
            "{} [{}] {:3.0}% {} {:.2}/s{} {}",
            self.label,
            bar,
            frac * 100.0,
            counts,
            rate,
            eta,
            self.postfix
        )
        .trim_end()
        .to_string()
    }
}

impl Drop for Progress {
    fn drop(&mut self) {
        if !self.finished {
            self.finish();
        }
    }
}

/// Format seconds as `mm:ss` (or `h:mm:ss`).
pub fn fmt_secs(secs: f64) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s % 3600) / 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

/// Format a byte count as `1.23 MB`.
pub fn fmt_bytes(bytes: f64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = bytes.max(0.0);
    let mut i = 0;
    while v >= 1024.0 && i + 1 < UNITS.len() {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{:.0} {}", v, UNITS[i])
    } else {
        format!("{:.2} {}", v, UNITS[i])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt_secs_and_bytes() {
        assert_eq!(fmt_secs(0.0), "00:00");
        assert_eq!(fmt_secs(61.0), "01:01");
        assert_eq!(fmt_secs(3600.0), "1:00:00");
        assert_eq!(fmt_bytes(512.0), "512 B");
        assert_eq!(fmt_bytes(1536.0), "1.50 KB");
        assert_eq!(fmt_bytes(5.0 * 1024.0 * 1024.0), "5.00 MB");
    }

    #[test]
    fn hidden_bar_never_draws() {
        let mut p = Progress::hidden(10, "x");
        p.inc(5);
        assert_eq!(p.pos(), 5);
        p.finish();
    }

    #[test]
    fn render_contains_counts_and_postfix() {
        let mut p = Progress::hidden(10, "steps");
        p.set_postfix("loss 1.0");
        p.inc(3);
        let line = p.render();
        assert!(line.starts_with("steps ["), "{line}");
        assert!(line.contains("3/10 it"), "{line}");
        assert!(line.contains("loss 1.0"), "{line}");
    }
}
