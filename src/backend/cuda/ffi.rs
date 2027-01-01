//! The raw CUDA driver FFI surface (F11).
//!
//! Everything that names a driver symbol, a `CUresult` code or an `unsafe extern`
//! function type lives here and nowhere else: the type aliases, the two platform
//! loaders, the `FnCu*` signatures and the `load_fn!` symbol resolver. The safe wrapper
//! types (`Cuda`, `Gpu`, `Buffer`, `Module`, `Function`) are in the parent module; this
//! module is private to it.
//!
//! No crate and no link-time dependency: the symbols come from the NVIDIA driver
//! (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux), loaded at runtime.

#![allow(non_snake_case)]

use std::ffi::c_void;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;

#[cfg(windows)]
pub(crate) mod loader {
    use std::ffi::c_void;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }

    /// `nvcuda.dll` ships with the NVIDIA driver - nothing to install.
    pub fn open() -> Option<*mut c_void> {
        let h = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr()) };
        if h.is_null() {
            None
        } else {
            Some(h)
        }
    }

    pub unsafe fn sym(module: *mut c_void, name: &str) -> *mut c_void {
        let c = std::ffi::CString::new(name).unwrap();
        GetProcAddress(module, c.as_ptr() as *const u8)
    }
}

#[cfg(unix)]
pub(crate) mod loader {
    use std::ffi::c_void;

    extern "C" {
        fn dlopen(filename: *const i8, flag: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const i8) -> *mut c_void;
    }

    const RTLD_NOW: i32 = 2;

    pub fn open() -> Option<*mut c_void> {
        for name in ["libcuda.so.1\0", "libcuda.so\0"] {
            let h = unsafe { dlopen(name.as_ptr() as *const i8, RTLD_NOW) };
            if !h.is_null() {
                return Some(h);
            }
        }
        None
    }

    pub unsafe fn sym(module: *mut c_void, name: &str) -> *mut c_void {
        let c = std::ffi::CString::new(name).unwrap();
        dlsym(module, c.as_ptr())
    }
}

pub(crate) type FnCuInit = unsafe extern "system" fn(u32) -> CUresult;
pub(crate) type FnCuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> CUresult;
pub(crate) type FnCuDeviceGet = unsafe extern "system" fn(*mut CUdevice, i32) -> CUresult;
pub(crate) type FnCuDeviceGetName = unsafe extern "system" fn(*mut i8, i32, CUdevice) -> CUresult;
pub(crate) type FnCuCtxCreate = unsafe extern "system" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
pub(crate) type FnCuCtxDestroy = unsafe extern "system" fn(CUcontext) -> CUresult;
pub(crate) type FnCuMemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
pub(crate) type FnCuMemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
pub(crate) type FnCuMemcpyHtoD = unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
pub(crate) type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
pub(crate) type FnCuMemcpyDtoD = unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
pub(crate) type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CUmodule,
    *const c_void,
    u32,
    *mut i32,
    *mut *mut c_void,
) -> CUresult;
pub(crate) type FnCuModuleUnload = unsafe extern "system" fn(CUmodule) -> CUresult;
pub(crate) type FnCuFuncGetAttribute =
    unsafe extern "system" fn(*mut i32, i32, CUfunction) -> CUresult;
pub(crate) type FnCuOccupancyMaxActiveBlocksPerMultiprocessor =
    unsafe extern "system" fn(*mut i32, CUfunction, i32, usize) -> CUresult;
pub(crate) type FnCuDeviceGetAttribute =
    unsafe extern "system" fn(*mut i32, i32, CUdevice) -> CUresult;
pub(crate) type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CUfunction, CUmodule, *const i8) -> CUresult;
pub(crate) type FnCuLaunchKernel = unsafe extern "system" fn(
    CUfunction,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CUresult;
pub(crate) type FnCuCtxSynchronize = unsafe extern "system" fn() -> CUresult;
pub(crate) type FnCuGetErrorString = unsafe extern "system" fn(CUresult, *mut *const i8) -> CUresult;

macro_rules! load_fn {
    ($lib:expr, $ty:ty, $names:expr) => {{
        let mut p = std::ptr::null_mut();
        for n in $names {
            p = unsafe { loader::sym($lib, n) };
            if !p.is_null() {
                break;
            }
        }
        if p.is_null() {
            return Err(format!(
                "CUDA driver symbol not found: {} (is the NVIDIA driver installed?)",
                $names[0]
            ));
        }
        unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
    }};
}

pub(crate) use load_fn;

