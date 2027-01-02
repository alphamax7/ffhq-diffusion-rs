//! R2 — a tiny deterministic parallel map for the manifest generators.
//!
//! The manifest generators spend almost all their time in independent exact oracles (one
//! per candidate instance). The oracle is a pure function of the candidate, so evaluating
//! a batch of candidates on several threads and then accepting them **in the original
//! order** produces exactly the same manifest as the sequential loop — the digests of
//! every split are unchanged. This module provides that map and the worker count.
//!
//! The worker count is the machine's parallelism (at most [`MAX_THREADS`]) and can be
//! overridden with the environment variable `R2_THREADS` (`1` forces the old sequential
//! path). It never exceeds the number of items.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

/// Items finished in the stage that is currently running (for a progress bar).
static DONE: AtomicUsize = AtomicUsize::new(0);
/// Items the stage is aiming for.
static TOTAL: AtomicUsize = AtomicUsize::new(0);
/// Name of the split the generator is currently filling (shown on the progress bar).
static STAGE: Mutex<String> = Mutex::new(String::new());

/// Set the split name shown on the progress bar.
pub fn progress_set_stage(name: &str) {
    if let Ok(mut g) = STAGE.lock() {
        g.clear();
        g.push_str(name);
    }
}

/// The split name shown on the progress bar.
pub fn progress_stage() -> String {
    STAGE.lock().map(|g| g.clone()).unwrap_or_default()
}

/// Reset the stage progress counter to `total`.
pub fn progress_reset(total: usize) {
    DONE.store(0, Ordering::Relaxed);
    TOTAL.store(total, Ordering::Relaxed);
}

/// Count `n` finished items of the running stage.
pub fn progress_add(n: usize) {
    DONE.fetch_add(n, Ordering::Relaxed);
}

/// Items finished so far in the running stage.
pub fn progress_done() -> usize {
    DONE.load(Ordering::Relaxed)
}

/// Items the running stage aims for.
pub fn progress_total() -> usize {
    TOTAL.load(Ordering::Relaxed)
}

/// The largest number of worker threads used by the generators.
pub const MAX_THREADS: usize = 8;

/// The number of worker threads for a batch of `n` items.
///
/// `R2_THREADS` overrides the default (the machine's parallelism, at most
/// [`MAX_THREADS`]); the result is clamped to `1..=n`.
pub fn worker_threads(n: usize) -> usize {
    let base = match std::env::var("R2_THREADS") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(k) if k >= 1 => k.min(64),
            _ => default_threads(),
        },
        Err(_) => default_threads(),
    };
    base.min(n.max(1)).max(1)
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|p| p.get())
        .unwrap_or(1)
        .min(MAX_THREADS)
}

/// Evaluate `f` on every item, on several threads, and return the results in the order of
/// `items`. With one worker (or one item) it is a plain sequential map.
pub fn par_map<T, R, F>(items: &[T], f: F) -> Vec<R>
where
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Sync,
{
    let n = items.len();
    if n == 0 {
        return Vec::new();
    }
    let threads = worker_threads(n);
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let r = f(&items[i]);
                *slots[i].lock().expect("slot") = Some(r);
            });
        }
    });
    slots
        .into_iter()
        .map(|m| m.into_inner().expect("slot").expect("slot filled"))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_map_preserves_order() {
        let items: Vec<usize> = (0..37).collect();
        let out = par_map(&items, |x| x * 3 + 1);
        let want: Vec<usize> = items.iter().map(|x| x * 3 + 1).collect();
        assert_eq!(out, want);
        assert_eq!(par_map::<usize, usize, _>(&[], |x| *x), Vec::<usize>::new());
    }
}
