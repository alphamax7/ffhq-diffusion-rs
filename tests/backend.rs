//! F11 — tests for the backend split: typed backend error, immutable kernel plan,
//! capability queries, kernel registry, and the structural rules of the split.
//!
//! Everything here runs on CPU with no GPU: the checks are value-level (error, plan,
//! capabilities, registry) or source-text level (where `unsafe` may live, that the
//! process-global mode statics are gone, that `backend` imports nothing above it).

use std::fs;
use std::path::{Path, PathBuf};

use ffhq_diffusion_rs::backend::capability::{self, Capabilities, Layout, Op, OP_KERNELS};
use ffhq_diffusion_rs::backend::error::{self, BackendError};
use ffhq_diffusion_rs::backend::plan::{self, Conv3Variant, KernelPlan};
use ffhq_diffusion_rs::backend::registry;

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn all_sources() -> Vec<(String, String)> {
    fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
        for e in fs::read_dir(dir).unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display())) {
            let p = e.expect("dir entry").path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().map(|x| x == "rs").unwrap_or(false) {
                out.push(p);
            }
        }
    }
    let mut files = Vec::new();
    walk(Path::new("src"), &mut files);
    files.sort();
    files
        .into_iter()
        .map(|p| {
            let t = fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            (p.to_string_lossy().replace('\\', "/"), t)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// typed backend error
// ---------------------------------------------------------------------------

#[test]
fn a_backend_error_keeps_the_driver_code_and_the_context() {
    let e = BackendError::new(error::CUDA_ERROR_OUT_OF_MEMORY, "cuMemAlloc", "out of memory");
    assert_eq!(e.code(), 2);
    assert_eq!(e.context(), "cuMemAlloc");
    assert_eq!(e.message(), "out of memory");
    assert!(e.has_driver_code());
    assert!(e.is_out_of_memory());
    assert!(!e.is_not_found());
    // the text is exactly what the pre-F11 string carried
    assert_eq!(e.to_string(), "cuMemAlloc failed: out of memory (code 2)");
    assert_eq!(String::from(e.clone()), e.to_string());
}

#[test]
fn a_driver_code_is_distinguishable_from_a_plain_message() {
    let e = BackendError::other("gemm", "bad shapes");
    assert_eq!(e.code(), error::NO_CUDA_CODE);
    assert!(!e.has_driver_code());
    assert!(!e.is_out_of_memory());
    assert_eq!(e.to_string(), "gemm failed: bad shapes (code -1)");

    // a legacy `Result<T, String>` error converts without losing its text
    let from_string: BackendError = "shape mismatch".to_string().into();
    assert_eq!(from_string.code(), error::NO_CUDA_CODE);
    assert_eq!(from_string.message(), "shape mismatch");
}

#[test]
fn the_step_helper_prefixes_the_context_and_keeps_the_code() {
    let e = BackendError::new(error::CUDA_ERROR_NOT_FOUND, "cuModuleGetFunction", "not found")
        .in_step("conv3");
    assert_eq!(e.code(), error::CUDA_ERROR_NOT_FOUND);
    assert_eq!(e.context(), "conv3: cuModuleGetFunction");
    assert!(e.is_not_found());
    assert!(e.to_string().starts_with("conv3: cuModuleGetFunction failed: "));
}

#[test]
fn error_conversion_round_trips_through_the_legacy_string() {
    // `?` in a `Result<T, String>` function still works: `From<BackendError> for String`.
    fn legacy() -> Result<u32, String> {
        let e = BackendError::new(error::CUDA_ERROR_INVALID_VALUE, "cuLaunchKernel", "invalid argument");
        Err(e)?
    }
    assert_eq!(legacy().unwrap_err(), "cuLaunchKernel failed: invalid argument (code 1)");

    let r: Result<u32, BackendError> = Err(BackendError::other("x", "y"));
    assert_eq!(error::into_legacy(r).unwrap_err(), "x failed: y (code -1)");

    let ok: Result<u32, String> = error::in_step(Ok(7), "gemm");
    assert_eq!(ok.unwrap(), 7);
    let bad: Result<u32, String> =
        error::in_step(Err("cuMemAlloc failed: oom (code 2)".to_string()), "gemm");
    assert_eq!(bad.unwrap_err(), "gemm: cuMemAlloc failed: oom (code 2)");
}

// ---------------------------------------------------------------------------
// the immutable kernel plan
// ---------------------------------------------------------------------------

#[test]
fn the_default_plan_is_the_pre_f11_default() {
    let p = KernelPlan::default_f32();
    assert!(!p.db_enabled());
    assert!(!p.f16_enabled());
    assert_eq!(p.wino_mode(), 0);
    assert!(!p.wino_enabled());
    assert_eq!(p.wino_name(), "off");
    assert!(p.conv3_table().is_empty());
    // no table, no modes: fp32 without tc, tc with it — exactly the old default branch
    assert_eq!(p.conv3_variant(64, 64, false), Conv3Variant::Fp32);
    assert_eq!(p.conv3_variant(64, 64, true), Conv3Variant::Tc);
}

#[test]
fn the_plan_builders_are_plain_values() {
    let base = KernelPlan::default_f32();
    let f16 = base.clone().with_f16(true);
    let wino = base.clone().with_wino(2);
    let db = base.clone().with_db(true);
    // building a derived plan never mutates the one it came from
    assert!(!base.f16_enabled() && !base.db_enabled() && base.wino_mode() == 0);
    assert!(f16.f16_enabled() && !f16.db_enabled());
    assert_eq!(wino.wino_mode(), 2);
    assert_eq!(wino.wino_name(), "two-pass");
    assert_eq!(base.clone().with_wino(1).wino_name(), "fused");
    assert!(db.db_enabled());

    // precedence, as in the pre-F11 dispatch: db, then f16, then tc
    assert_eq!(db.conv3_variant(32, 32, true), Conv3Variant::Db);
    assert_eq!(f16.conv3_variant(32, 32, true), Conv3Variant::F16);
    assert_eq!(f16.conv3_variant(32, 32, false), Conv3Variant::Fp32);

    // an autotuned entry overrides the modes for that shape only
    let tuned = db.with_variant(32, 32, Conv3Variant::Fp32);
    assert_eq!(tuned.variant(32, 32), Some(Conv3Variant::Fp32));
    assert_eq!(tuned.variant(16, 16), None);
    assert_eq!(tuned.conv3_variant(32, 32, true), Conv3Variant::Fp32);
    assert_eq!(tuned.conv3_variant(16, 16, true), Conv3Variant::Db);
    assert_eq!(tuned.conv3_table().len(), 1);
}

#[test]
fn two_plans_coexist_in_one_process() {
    // The pre-F11 globals allowed one mode per process. Two values must now be
    // independent: this is the whole point of the change.
    let a = KernelPlan::default_f32().with_wino(1);
    let b = KernelPlan::default_f32().with_f16(true);
    assert_eq!(a.wino_mode(), 1);
    assert_eq!(b.wino_mode(), 0);
    assert!(b.f16_enabled() && !a.f16_enabled());
}

#[test]
fn from_env_reads_the_three_variables_with_their_old_meaning() {
    // This test owns FFHQ_DB / FFHQ_F16 / FFHQ_WINO for the whole binary (it is the only
    // test here that touches the environment), so it restores them before returning.
    let saved: Vec<(&str, Option<String>)> = ["FFHQ_DB", "FFHQ_F16", "FFHQ_WINO"]
        .iter()
        .map(|k| (*k, std::env::var(k).ok()))
        .collect();
    let restore = |saved: &[(&str, Option<String>)]| {
        for (k, v) in saved {
            match v {
                Some(v) => std::env::set_var(k, v),
                None => std::env::remove_var(k),
            }
        }
    };

    for k in ["FFHQ_DB", "FFHQ_F16", "FFHQ_WINO"] {
        std::env::remove_var(k);
    }
    let p = KernelPlan::from_env();
    assert!(!p.db_enabled() && !p.f16_enabled() && p.wino_mode() == 0);

    std::env::set_var("FFHQ_DB", "1");
    std::env::set_var("FFHQ_F16", "0");
    std::env::set_var("FFHQ_WINO", "2");
    let p = KernelPlan::from_env();
    assert!(p.db_enabled());
    assert!(!p.f16_enabled());
    assert_eq!(p.wino_mode(), 2);

    // "" and "0" are off, anything else is on; FFHQ_WINO "2" is two-pass, other -> fused
    std::env::set_var("FFHQ_DB", "");
    std::env::set_var("FFHQ_F16", "yes");
    std::env::set_var("FFHQ_WINO", "1");
    let p = KernelPlan::from_env();
    assert!(!p.db_enabled());
    assert!(p.f16_enabled());
    assert_eq!(p.wino_mode(), 1);
    assert_eq!(p.wino_name(), "fused");

    restore(&saved);
}

// ---------------------------------------------------------------------------
// capability queries
// ---------------------------------------------------------------------------

#[test]
fn declared_capabilities_name_the_dtypes_layouts_and_ops() {
    let caps: Capabilities = capability::declared();
    assert_eq!(caps.dtypes(), &[ffhq_diffusion_rs::core::dtype::DType::F32]);
    assert!(caps.supports_dtype(ffhq_diffusion_rs::core::dtype::DType::F32));
    assert_eq!(caps.layouts().len(), 5);
    for l in Layout::ALL {
        assert!(caps.supports_layout(l), "layout {} must be declared", l.name());
    }
    // no device was queried: the declared capabilities are device-independent
    assert!(caps.device().is_none());

    for op in [
        Op::GEMM,
        Op::GEMM_TC,
        Op::CONV3X3,
        Op::CONV3X3_TC,
        Op::CONV3X3_F16,
        Op::CONV3X3_WINO,
        Op::GROUP_NORM,
        Op::GROUP_NORM_SILU,
        Op::ATTENTION,
        Op::ADAMW,
        Op::DDIM_STEP,
        Op::RMSNORM,
        Op::ROPE,
        Op::SWIGLU,
        Op::CROSS_ENTROPY,
    ] {
        assert!(caps.supports(op), "op {} should be supported", op.name());
    }
    assert_eq!(caps.ops().len(), OP_KERNELS.len());
}

#[test]
fn every_declared_op_names_kernels_that_are_in_the_registry() {
    for (op, files) in OP_KERNELS {
        assert!(!files.is_empty(), "op {} names no kernel", op.name());
        for f in *files {
            assert!(
                registry::find_by_file(f).is_some(),
                "op {} names ptx file `{f}` which is not in the registry",
                op.name()
            );
        }
    }
}

// ---------------------------------------------------------------------------
// kernel registry
// ---------------------------------------------------------------------------

/// `.visible .entry NAME` names in one PTX file.
fn ptx_entries(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find(".visible") {
        let after = rest[i + ".visible".len()..].trim_start();
        if let Some(tail) = after.strip_prefix(".entry") {
            let name: String = tail
                .trim_start()
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '$')
                .collect();
            if !name.is_empty() {
                out.push(name);
            }
        }
        rest = &after[..];
    }
    out
}

#[test]
fn the_registry_covers_every_ptx_entry_point() {
    let mut files: Vec<String> = fs::read_dir("ptx")
        .expect("read ptx dir")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "ptx").unwrap_or(false))
        .map(|p| p.file_stem().expect("stem").to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert!(files.len() >= 90, "expected the ptx sources, found {}", files.len());

    let mut missing: Vec<String> = Vec::new();
    let mut n_entries = 0usize;
    for f in &files {
        let body = fs::read_to_string(format!("ptx/{f}.ptx")).expect("read ptx");
        let entries = ptx_entries(&body);
        assert!(!entries.is_empty(), "ptx/{f}.ptx declares no entry point");
        for e in entries {
            n_entries += 1;
            match registry::find(f, &e) {
                None => missing.push(format!("{f}:{e}")),
                Some(id) => assert!(
                    id.ptx.contains(&format!(".entry {e}")) || id.ptx.contains(&e),
                    "registry row {f}:{e} embeds a PTX text that does not name the entry"
                ),
            }
        }
    }
    assert!(missing.is_empty(), "ptx entries with no registry row: {missing:?}");
    assert_eq!(n_entries, 101, "the ptx sources declare 101 entry points");
    assert_eq!(registry::KERNELS.len(), n_entries);
    assert_eq!(registry::file_count(), files.len());
}

#[test]
fn every_registry_row_names_a_real_file_and_entry() {
    for id in registry::KERNELS {
        let body = fs::read_to_string(format!("ptx/{}.ptx", id.file))
            .unwrap_or_else(|e| panic!("registry names missing ptx/{}.ptx: {e}", id.file));
        assert!(
            ptx_entries(&body).iter().any(|e| e == id.entry),
            "registry row {}.{} does not exist in the file",
            id.file,
            id.entry
        );
        assert_eq!(id.ptx, body, "registry embeds the wrong PTX text for {}", id.file);
        assert_eq!(id.path(), format!("ptx/{}.ptx", id.file));
    }
    assert!(registry::find("gemm_tc", "gemm_tc").is_some());
    assert!(registry::find("gemm_tc", "nope").is_none());
    assert_eq!(registry::entries_of("gemm_tc").len(), 1);
}

// ---------------------------------------------------------------------------
// structure of the split (source-text rules)
// ---------------------------------------------------------------------------

#[test]
fn the_process_global_kernel_mode_statics_are_gone() {
    let unet = fs::read_to_string("src/unet.rs").expect("read src/unet.rs");
    for forbidden in ["AtomicU8", "OnceLock", "static DB_MODE", "static F16_MODE", "static WINO_MODE", "static PLAN"] {
        assert!(
            !unet.contains(forbidden),
            "src/unet.rs still contains `{forbidden}`; the kernel mode must be an explicit plan value"
        );
    }
    // the dispatch path takes the plan as an argument
    assert!(
        unet.contains("plan: &KernelPlan"),
        "the conv dispatch must take the plan explicitly"
    );
    // and the plan-aware entry points exist
    for f in [
        "pub fn forward_with_cache_ts_plan(",
        "pub fn forward_with_cache_plan(",
        "pub fn backward_plan(",
        "pub fn backward_into_plan(",
    ] {
        assert!(unet.contains(f), "missing plan-aware entry point `{f}`");
    }
}

#[test]
fn the_library_reads_the_environment_only_in_the_plan() {
    // `KernelPlan::from_env` is the single environment reader in the library.
    for (path, text) in all_sources() {
        if !path.starts_with("src/") || path.starts_with("src/bin/") {
            continue;
        }
        if path == "src/backend/plan.rs" {
            continue;
        }
        if path == "src/prof.rs" || path == "src/progress.rs" {
            continue; // FFHQ_PROFILE / the progress-bar width, pre-existing readers
        }
        if path == "src/unet.rs" {
            // The one remaining read is `dbg_check`'s FFHQ_DEBUG: a debug-only finiteness
            // probe, not a numeric kernel switch (it cannot change any result). It is
            // recorded as an open item for F12, which migrates `unet` itself.
            let env_lines: Vec<&str> =
                text.lines().filter(|l| l.contains("std::env::var")).collect();
            assert_eq!(
                env_lines.len(),
                1,
                "src/unet.rs gained an environment read: {env_lines:?}"
            );
            assert!(
                env_lines[0].contains("FFHQ_DEBUG"),
                "the only environment read in src/unet.rs must be FFHQ_DEBUG, got {}",
                env_lines[0]
            );
            continue;
        }
        assert!(
            !text.contains("std::env::var"),
            "{path} reads the environment; only backend::plan::from_env may"
        );
    }
}

#[test]
fn unsafe_is_confined_to_the_cuda_shim() {
    let mut saw_shim = false;
    for (path, text) in all_sources() {
        let has_unsafe = text.lines().any(|l| {
            let t = l.trim_start();
            !t.starts_with("//") && t.contains("unsafe")
        });
        if path.starts_with("src/backend/cuda/") || path == "src/gpu.rs" {
            saw_shim |= has_unsafe;
            continue;
        }
        assert!(!has_unsafe, "{path} contains `unsafe`; only the CUDA shim may");
    }
    assert!(saw_shim, "expected the CUDA shim to still hold the FFI calls");
}

#[test]
fn no_module_declares_send_or_sync_unsafely() {
    for (path, text) in all_sources() {
        assert!(
            !text.contains("unsafe impl Send") && !text.contains("unsafe impl Sync"),
            "{path} declares a Send/Sync impl; the device is !Send and !Sync by design"
        );
    }
}

#[test]
fn the_raw_ffi_surface_is_one_private_module() {
    let ffi = fs::read_to_string("src/backend/cuda/ffi.rs").expect("read the ffi module");
    assert!(ffi.contains("mod loader"), "the platform loader must live in the ffi module");
    assert!(ffi.contains("macro_rules! load_fn"), "the symbol resolver must live in the ffi module");
    assert!(ffi.contains("pub(crate) type FnCuInit"), "the driver signatures are crate-private");
    // nothing else in the crate names the loader or a driver symbol table
    for (path, text) in all_sources() {
        if path == "src/backend/cuda/ffi.rs" || path == "src/backend/cuda/mod.rs" {
            continue;
        }
        assert!(!text.contains("dlsym") && !text.contains("LoadLibraryA"), "{path} loads driver symbols");
        assert!(!text.contains("FnCuLaunchKernel"), "{path} names a driver signature");
    }
}

#[test]
fn gpu_is_a_reexport_shim_and_the_kernels_keep_their_public_paths() {
    let gpu = fs::read_to_string("src/gpu.rs").expect("read src/gpu.rs");
    let code: Vec<&str> = gpu
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .filter(|l| !l.trim().is_empty())
        .collect();
    assert_eq!(code.len(), 1, "src/gpu.rs must be a pure re-export shim, got {code:?}");
    assert!(code[0].contains("pub use crate::backend::cuda::*;"));

    // every pre-F11 kernel path still resolves, with the same signature
    use ffhq_diffusion_rs::gpu::{Buffer, CUdeviceptr, Gpu};
    use ffhq_diffusion_rs::kernels;
    let _: fn(&Gpu, &[f32], &[f32], usize, usize, usize) -> Result<Vec<f32>, String> = kernels::gemm;
    let _: fn(&Gpu, &[f32], &[f32], &mut [f32]) -> Result<(), String> = kernels::vadd;
    let _: fn(&Gpu, &[f32]) -> Result<Vec<f32>, String> = kernels::silu;
    let _: fn(&Gpu, &mut [f32], &[f32], f32) -> Result<(), String> = kernels::ema_update;
    let _: fn(&[f32], usize, usize, usize, usize) -> Vec<f32> = kernels::nchw_to_nhwc;
    let _: fn(&Gpu, CUdeviceptr, CUdeviceptr, CUdeviceptr, usize) -> Result<(), String> =
        kernels::add_f32_raw;
    let _: fn(&Gpu, &[(usize, usize)]) -> Result<KernelPlan, String> =
        ffhq_diffusion_rs::unet::autotune_conv3;
    // the PTX constants are reachable from the same paths as before
    assert!(kernels::GEMM_PTX.contains(".entry gemm"));
    assert!(kernels::RMSNORM_FWD_PTX.contains(".entry"));
    assert!(ffhq_diffusion_rs::llm::RMSNORM_FWD_PTX.contains(".entry"));
    // the shim still exposes the CUDA handle type the callers use
    let _ = std::mem::size_of::<CUdeviceptr>();
    let _ = std::mem::size_of::<Buffer>();
}

#[test]
fn the_backend_layer_imports_nothing_above_it() {
    let allowed = ["backend", "core", "gpu", "kernels", "error", "plan", "capability", "registry", "cuda"];
    for (path, text) in all_sources() {
        if !path.starts_with("src/backend/") {
            continue;
        }
        let mut rest = text.as_str();
        while let Some(i) = rest.find("crate::") {
            let after = &rest[i + "crate::".len()..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            rest = after;
            if name.is_empty() {
                continue;
            }
            assert!(
                allowed.contains(&name.as_str()),
                "{path} refers to crate::{name}; the backend layer may not import above itself"
            );
        }
    }
}

#[test]
fn the_compat_default_plan_is_the_only_global_left_and_is_documented() {
    // The deprecated setters keep working for one release window; they mutate the
    // compatibility default that only the legacy entry points read.
    let before = plan::default_plan();
    assert_eq!(before, KernelPlan::default_f32(), "no default is installed at start");

    plan::set_default_plan(KernelPlan::default_f32().with_wino(1));
    assert_eq!(plan::default_plan().wino_mode(), 1);
    plan::update_default_plan(|p| p.with_f16(true));
    assert!(plan::default_plan().f16_enabled());
    assert_eq!(plan::default_plan().wino_mode(), 1, "update keeps the other fields");
    plan::clear_default_plan();
    assert_eq!(plan::default_plan(), KernelPlan::default_f32());

    let src = fs::read_to_string("src/backend/plan.rs").expect("read plan.rs");
    assert!(src.contains("COMPAT_DEFAULT_PLAN"), "the compatibility default must be named");
    assert!(
        src.contains("removed in F12"),
        "the compatibility default must be documented as scheduled for removal"
    );
}
