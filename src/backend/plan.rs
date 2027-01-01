//! The immutable kernel plan (F11).
//!
//! Before F11 the choice of convolution kernel was made by three process-global
//! `AtomicU8` switches (`DB_MODE`, `F16_MODE`, `WINO_MODE`, read once from
//! `FFHQ_DB`/`FFHQ_F16`/`FFHQ_WINO` inside the library) plus a
//! `OnceLock<RwLock<Option<KernelPlan>>>` autotune table. Two plans could not coexist in
//! one process and a library call read the environment.
//!
//! [`KernelPlan`] is now a plain value. The caller builds it
//! ([`KernelPlan::default_f32`], [`KernelPlan::from_env`] — the only function here that
//! reads the environment, called once at a binary's `main` — or from an autotune run)
//! and passes it explicitly. [`KernelPlan::default_f32`] reproduces the pre-F11 default
//! exactly: fp32 gemm, no winograd, no f16, no double buffering, so the recorded parity
//! anchors keep matching.
//!
//! The deprecated `unet::set_db_mode` / `set_f16_mode` / `set_wino_mode` /
//! `set_kernel_plan` setters survive for one release window (QUALITY_GATE / architecture
//! §9.3: nothing is removed before F17). They mutate [`set_default_plan`], the single
//! process-wide compatibility default that only the *legacy* `unet::forward*` /
//! `unet::backward*` entry points consult. The plan-aware entry points
//! (`unet::forward_with_cache_ts_plan`, `unet::backward_into_plan`, …) never read it.

use std::collections::HashMap;
use std::sync::RwLock;

/// The stride-1 3x3 convolution kernel variants the autotuner chooses between.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Conv3Variant {
    Fp32,
    Tc,
    F16,
    Db,
}

impl Conv3Variant {
    pub const ALL: [Conv3Variant; 4] = [
        Conv3Variant::Fp32,
        Conv3Variant::Tc,
        Conv3Variant::F16,
        Conv3Variant::Db,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Conv3Variant::Fp32 => "fp32",
            Conv3Variant::Tc => "tc",
            Conv3Variant::F16 => "f16",
            Conv3Variant::Db => "tc-db",
        }
    }
}

/// An immutable description of which kernels to launch.
///
/// `conv3` is a per-shape table produced by the UNet autotuner (`unet::autotune_conv3`); when a shape
/// is not in the table the `db` / `f16` / `wino` modes below decide, exactly as the
/// global switches did before F11.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct KernelPlan {
    conv3: HashMap<(usize, usize), Conv3Variant>,
    db: bool,
    f16: bool,
    wino: u8,
}

impl KernelPlan {
    /// The pre-F11 default: fp32 gemm, no winograd, no f16, no double buffering, no
    /// autotuned table. Every recorded parity anchor was produced with this plan.
    pub fn default_f32() -> KernelPlan {
        KernelPlan { conv3: HashMap::new(), db: false, f16: false, wino: 0 }
    }

    /// Read `FFHQ_DB`, `FFHQ_F16` and `FFHQ_WINO` once, with the exact meanings they had
    /// before F11. This is the only place in the library that reads the environment; it
    /// is meant to be called from a binary's `main`.
    pub fn from_env() -> KernelPlan {
        KernelPlan::default_f32()
            .with_db(env_flag("FFHQ_DB"))
            .with_f16(env_flag("FFHQ_F16"))
            .with_wino(env_wino())
    }

    /// Double-buffered `cp.async` forward conv (`FFHQ_DB=1`).
    pub fn with_db(mut self, on: bool) -> KernelPlan {
        self.db = on;
        self
    }

    /// f16 tensor-core convs (`FFHQ_F16=1`).
    pub fn with_f16(mut self, on: bool) -> KernelPlan {
        self.f16 = on;
        self
    }

    /// Winograd mode: 0 = off, 1 = fused input transform, 2 = two-pass (`FFHQ_WINO`).
    pub fn with_wino(mut self, mode: u8) -> KernelPlan {
        self.wino = mode;
        self
    }

    /// Install one autotuned entry of the per-shape table.
    pub fn with_variant(mut self, cin: usize, cout: usize, v: Conv3Variant) -> KernelPlan {
        self.conv3.insert((cin, cout), v);
        self
    }

    /// The per-shape table, for logging an autotune result.
    pub fn conv3_table(&self) -> &HashMap<(usize, usize), Conv3Variant> {
        &self.conv3
    }

    /// The autotuned variant for this shape, if the table names one.
    pub fn variant(&self, cin: usize, cout: usize) -> Option<Conv3Variant> {
        self.conv3.get(&(cin, cout)).copied()
    }

    pub fn db_enabled(&self) -> bool {
        self.db
    }

    pub fn f16_enabled(&self) -> bool {
        self.f16
    }

    pub fn wino_mode(&self) -> u8 {
        self.wino
    }

    pub fn wino_enabled(&self) -> bool {
        self.wino != 0
    }

    /// Human-readable name of the winograd mode (for logs).
    pub fn wino_name(&self) -> &'static str {
        match self.wino {
            0 => "off",
            2 => "two-pass",
            _ => "fused",
        }
    }

    /// The variant chosen for a stride-1 3x3 forward conv of this shape, ignoring the
    /// winograd-only variants (which are a mode, not a [`Conv3Variant`]).
    pub fn conv3_variant(&self, cin: usize, cout: usize, tc: bool) -> Conv3Variant {
        if let Some(v) = self.variant(cin, cout) {
            return v;
        }
        if !tc {
            return Conv3Variant::Fp32;
        }
        if self.db {
            return Conv3Variant::Db;
        }
        if self.f16 {
            return Conv3Variant::F16;
        }
        Conv3Variant::Tc
    }
}

fn env_flag(name: &str) -> bool {
    match std::env::var(name).unwrap_or_default().as_str() {
        "" | "0" => false,
        _ => true,
    }
}

fn env_wino() -> u8 {
    match std::env::var("FFHQ_WINO").unwrap_or_default().as_str() {
        "" | "0" => 0,
        "2" => 2,
        _ => 1,
    }
}

// ---------------------------------------------------------------------------
// Deprecated process-wide compatibility default (removed in F12)
// ---------------------------------------------------------------------------

/// The compatibility default used by the deprecated setters and by the legacy
/// `unet::forward*` / `unet::backward*` entry points. `None` means
/// [`KernelPlan::default_f32`].
///
/// This is the *only* process-global numeric switch left after F11, it exists only so
/// the pre-F11 `set_*_mode` / `set_kernel_plan` API keeps its meaning for one release
/// window, and no plan-aware code path reads it.
static COMPAT_DEFAULT_PLAN: RwLock<Option<KernelPlan>> = RwLock::new(None);

/// Install the compatibility default (used by the deprecated `unet::set_kernel_plan`).
pub fn set_default_plan(plan: KernelPlan) {
    let mut g = match COMPAT_DEFAULT_PLAN.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *g = Some(plan);
}

/// Clear the compatibility default (used by the deprecated `unet::clear_kernel_plan`).
pub fn clear_default_plan() {
    let mut g = match COMPAT_DEFAULT_PLAN.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    *g = None;
}

/// The plan the legacy entry points run with: the compatibility default when one is
/// installed, [`KernelPlan::default_f32`] otherwise.
pub fn default_plan() -> KernelPlan {
    let g = match COMPAT_DEFAULT_PLAN.read() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    g.clone().unwrap_or_else(KernelPlan::default_f32)
}

/// Update the compatibility default in place (the deprecated `set_*_mode` shims).
pub fn update_default_plan(f: impl FnOnce(KernelPlan) -> KernelPlan) {
    let mut g = match COMPAT_DEFAULT_PLAN.write() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    let current = g.take().unwrap_or_else(KernelPlan::default_f32);
    *g = Some(f(current));
}
