//! Optional per-op profiling, enabled with `FFHQ_PROFILE=1`.
//!
//! Every timed op is followed by a `cuCtxSynchronize`, so the numbers are real kernel
//! times (at the cost of losing the overlap between launches). The table is printed by
//! [`report`] at the end of a run.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use crate::gpu::Gpu;

static INIT: AtomicBool = AtomicBool::new(false);
static ON: AtomicBool = AtomicBool::new(false);
static TABLE: Mutex<Option<HashMap<&'static str, (f64, usize)>>> = Mutex::new(None);

/// True when `FFHQ_PROFILE=1` is set (read once).
pub fn enabled() -> bool {
    if !INIT.load(Ordering::Relaxed) {
        INIT.store(true, Ordering::Relaxed);
        let on = matches!(std::env::var("FFHQ_PROFILE").as_deref(), Ok("1") | Ok("true"));
        ON.store(on, Ordering::Relaxed);
    }
    ON.load(Ordering::Relaxed)
}

/// Time `f` (and wait for the GPU) when profiling is on; otherwise just run it.
pub fn timed<T>(gpu: &Gpu, name: &'static str, f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let t0 = Instant::now();
    let out = f();
    let _ = gpu.synchronize();
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut g = TABLE.lock().unwrap();
    let e = g.get_or_insert_with(HashMap::new).entry(name).or_insert((0.0, 0));
    e.0 += ms;
    e.1 += 1;
    out
}

/// Clear the accumulated table.
pub fn reset() {
    let mut g = TABLE.lock().unwrap();
    *g = None;
}

/// Print the table, largest total first.
pub fn report(label: &str) {
    let g = TABLE.lock().unwrap();
    let Some(m) = g.as_ref() else {
        return;
    };
    let mut v: Vec<(&'static str, f64, usize)> = m.iter().map(|(k, (ms, n))| (*k, *ms, *n)).collect();
    v.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let total: f64 = v.iter().map(|x| x.1).sum();
    println!("profile {label}: {total:.1} ms over {} op kinds", v.len());
    for (k, ms, n) in v {
        println!(
            "  {k:<20} {ms:8.2} ms  {n:5} calls  {:6.2} ms/call  {:4.1} %",
            ms / n as f64,
            100.0 * ms / total.max(1e-9)
        );
    }
}
