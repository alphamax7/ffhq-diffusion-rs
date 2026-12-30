//! Raw CUDA driver API bindings, loaded at runtime.
//!
//! No crates and no link-time dependency: the symbols come from the NVIDIA driver
//! (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux), which is already installed
//! on any machine with an NVIDIA GPU.

#![allow(non_snake_case)]

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::rc::Rc;

pub type CUresult = i32;
pub type CUdevice = i32;
pub type CUdeviceptr = u64;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;

pub const CUDA_SUCCESS: CUresult = 0;

#[cfg(windows)]
mod loader {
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
mod loader {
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

type FnCuInit = unsafe extern "system" fn(u32) -> CUresult;
type FnCuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> CUresult;
type FnCuDeviceGet = unsafe extern "system" fn(*mut CUdevice, i32) -> CUresult;
type FnCuDeviceGetName = unsafe extern "system" fn(*mut i8, i32, CUdevice) -> CUresult;
type FnCuCtxCreate = unsafe extern "system" fn(*mut CUcontext, u32, CUdevice) -> CUresult;
type FnCuCtxDestroy = unsafe extern "system" fn(CUcontext) -> CUresult;
type FnCuMemAlloc = unsafe extern "system" fn(*mut CUdeviceptr, usize) -> CUresult;
type FnCuMemFree = unsafe extern "system" fn(CUdeviceptr) -> CUresult;
type FnCuMemcpyHtoD = unsafe extern "system" fn(CUdeviceptr, *const c_void, usize) -> CUresult;
type FnCuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, CUdeviceptr, usize) -> CUresult;
type FnCuMemcpyDtoD = unsafe extern "system" fn(CUdeviceptr, CUdeviceptr, usize) -> CUresult;
type FnCuModuleLoadDataEx = unsafe extern "system" fn(
    *mut CUmodule,
    *const c_void,
    u32,
    *mut i32,
    *mut *mut c_void,
) -> CUresult;
type FnCuModuleUnload = unsafe extern "system" fn(CUmodule) -> CUresult;
type FnCuFuncGetAttribute =
    unsafe extern "system" fn(*mut i32, i32, CUfunction) -> CUresult;
type FnCuOccupancyMaxActiveBlocksPerMultiprocessor =
    unsafe extern "system" fn(*mut i32, CUfunction, i32, usize) -> CUresult;
type FnCuDeviceGetAttribute =
    unsafe extern "system" fn(*mut i32, i32, CUdevice) -> CUresult;
type FnCuModuleGetFunction =
    unsafe extern "system" fn(*mut CUfunction, CUmodule, *const i8) -> CUresult;
type FnCuLaunchKernel = unsafe extern "system" fn(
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
type FnCuCtxSynchronize = unsafe extern "system" fn() -> CUresult;
type FnCuGetErrorString = unsafe extern "system" fn(CUresult, *mut *const i8) -> CUresult;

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

/// The driver's function table. One instance per process is enough; `Gpu` owns it.
pub struct Cuda {
    #[allow(dead_code)] // kept alive so the library stays loaded
    lib: *mut c_void,
    cuInit: FnCuInit,
    cuDeviceGetCount: FnCuDeviceGetCount,
    cuDeviceGet: FnCuDeviceGet,
    cuDeviceGetName: FnCuDeviceGetName,
    cuCtxCreate: FnCuCtxCreate,
    cuCtxDestroy: FnCuCtxDestroy,
    cuMemAlloc: FnCuMemAlloc,
    cuMemFree: FnCuMemFree,
    cuMemcpyHtoD: FnCuMemcpyHtoD,
    cuMemcpyDtoH: FnCuMemcpyDtoH,
    cuMemcpyDtoD: FnCuMemcpyDtoD,
    cuModuleLoadDataEx: FnCuModuleLoadDataEx,
    cuModuleUnload: FnCuModuleUnload,
    cuModuleGetFunction: FnCuModuleGetFunction,
    cuFuncGetAttribute: FnCuFuncGetAttribute,
    cuOccupancyMaxActiveBlocksPerMultiprocessor: FnCuOccupancyMaxActiveBlocksPerMultiprocessor,
    cuDeviceGetAttribute: FnCuDeviceGetAttribute,
    cuLaunchKernel: FnCuLaunchKernel,
    cuCtxSynchronize: FnCuCtxSynchronize,
    cuGetErrorString: FnCuGetErrorString,
    /// Freed device blocks kept for reuse, indexed by their length in floats.
    pool: RefCell<HashMap<usize, Vec<CUdeviceptr>>>,
    /// Total floats currently sitting in the pool.
    pool_floats: Cell<usize>,
}

impl Cuda {
    /// A cached block of exactly `floats` floats, if one is free (O(1): the pool is
    /// indexed by size).
    fn pool_take(&self, floats: usize) -> Option<CUdeviceptr> {
        let mut pool = self.pool.borrow_mut();
        let ptr = pool.get_mut(&floats)?.pop()?;
        self.pool_floats.set(self.pool_floats.get().saturating_sub(floats));
        Some(ptr)
    }

    /// Return a block to the pool (or really free it when the pool is full).
    fn pool_give(&self, ptr: CUdeviceptr, floats: usize) {
        const POOL_FLOATS: usize = 192 * 1024 * 1024; // 768 MB (a batched LLM step frees ~420 MB of activations)
        if self.pool_floats.get() + floats > POOL_FLOATS {
            unsafe { (self.cuMemFree)(ptr) };
            return;
        }
        self.pool.borrow_mut().entry(floats).or_default().push(ptr);
        self.pool_floats.set(self.pool_floats.get() + floats);
    }

    fn load() -> Result<Cuda, String> {
        let lib = loader::open().ok_or_else(|| {
            "CUDA driver library not found (nvcuda.dll / libcuda.so.1)".to_string()
        })?;
        Ok(Cuda {
            lib,
            cuInit: load_fn!(lib, FnCuInit, ["cuInit"]),
            cuDeviceGetCount: load_fn!(lib, FnCuDeviceGetCount, ["cuDeviceGetCount"]),
            cuDeviceGet: load_fn!(lib, FnCuDeviceGet, ["cuDeviceGet"]),
            cuDeviceGetName: load_fn!(lib, FnCuDeviceGetName, ["cuDeviceGetName"]),
            cuCtxCreate: load_fn!(lib, FnCuCtxCreate, ["cuCtxCreate_v2", "cuCtxCreate"]),
            cuCtxDestroy: load_fn!(lib, FnCuCtxDestroy, ["cuCtxDestroy_v2", "cuCtxDestroy"]),
            cuMemAlloc: load_fn!(lib, FnCuMemAlloc, ["cuMemAlloc_v2", "cuMemAlloc"]),
            cuMemFree: load_fn!(lib, FnCuMemFree, ["cuMemFree_v2", "cuMemFree"]),
            cuMemcpyHtoD: load_fn!(lib, FnCuMemcpyHtoD, ["cuMemcpyHtoD_v2", "cuMemcpyHtoD"]),
            cuMemcpyDtoH: load_fn!(lib, FnCuMemcpyDtoH, ["cuMemcpyDtoH_v2", "cuMemcpyDtoH"]),
            cuMemcpyDtoD: load_fn!(lib, FnCuMemcpyDtoD, ["cuMemcpyDtoD_v2", "cuMemcpyDtoD"]),
            cuModuleLoadDataEx: load_fn!(lib, FnCuModuleLoadDataEx, ["cuModuleLoadDataEx"]),
            cuModuleUnload: load_fn!(lib, FnCuModuleUnload, ["cuModuleUnload"]),
            cuModuleGetFunction: load_fn!(lib, FnCuModuleGetFunction, ["cuModuleGetFunction"]),
            cuFuncGetAttribute: load_fn!(lib, FnCuFuncGetAttribute, ["cuFuncGetAttribute"]),
            cuOccupancyMaxActiveBlocksPerMultiprocessor: load_fn!(
                lib,
                FnCuOccupancyMaxActiveBlocksPerMultiprocessor,
                ["cuOccupancyMaxActiveBlocksPerMultiprocessor"]
            ),
            cuDeviceGetAttribute: load_fn!(lib, FnCuDeviceGetAttribute, ["cuDeviceGetAttribute"]),
            cuLaunchKernel: load_fn!(lib, FnCuLaunchKernel, ["cuLaunchKernel"]),
            cuCtxSynchronize: load_fn!(lib, FnCuCtxSynchronize, ["cuCtxSynchronize"]),
            cuGetErrorString: load_fn!(lib, FnCuGetErrorString, ["cuGetErrorString"]),
            pool: RefCell::new(HashMap::new()),
            pool_floats: Cell::new(0),
        })
    }

    fn check(&self, r: CUresult, what: &str) -> Result<(), String> {
        if r == CUDA_SUCCESS {
            return Ok(());
        }
        let mut s: *const i8 = std::ptr::null();
        unsafe { (self.cuGetErrorString)(r, &mut s) };
        let msg = if s.is_null() {
            format!("CUDA error {r}")
        } else {
            unsafe { CStr::from_ptr(s) }.to_string_lossy().into_owned()
        };
        Err(format!("{what} failed: {msg} (code {r})"))
    }
}

/// A CUDA context on device 0. Dropping it destroys the context and every buffer.
pub struct Gpu {
    cuda: Rc<Cuda>,
    ctx: CUcontext,
    pub dev: CUdevice,
    pub name: String,
    /// Loaded PTX modules, keyed by (PTX string address, length). The PTX constants are
    /// `&'static str`, so the key is stable and the module is loaded once per process.
    modules: Rc<RefCell<HashMap<(usize, usize), Module>>>,
    /// Kernel entry points, keyed by (CUmodule, name).
    functions: Rc<RefCell<HashMap<(usize, String), Function>>>,
}

impl Gpu {
    /// A device attribute (see the `CU_DEVICE_ATTRIBUTE_*` constants in this module).
    pub fn device_attr(&self, attr: i32) -> Result<i32, String> {
        let mut v: i32 = 0;
        self.cuda.check(
            unsafe { (self.cuda.cuDeviceGetAttribute)(&mut v, attr, self.dev) },
            "cuDeviceGetAttribute",
        )?;
        Ok(v)
    }

    /// Load the driver, init it, pick device 0 and create a context.
    pub fn new() -> Result<Gpu, String> {
        let cuda = Cuda::load()?;
        cuda.check(unsafe { (cuda.cuInit)(0) }, "cuInit")?;

        let mut count: i32 = 0;
        cuda.check(unsafe { (cuda.cuDeviceGetCount)(&mut count) }, "cuDeviceGetCount")?;
        if count <= 0 {
            return Err("no CUDA devices found".to_string());
        }

        let mut dev: CUdevice = 0;
        cuda.check(unsafe { (cuda.cuDeviceGet)(&mut dev, 0) }, "cuDeviceGet")?;

        let mut buf = [0i8; 128];
        cuda.check(
            unsafe { (cuda.cuDeviceGetName)(buf.as_mut_ptr(), 128, dev) },
            "cuDeviceGetName",
        )?;
        let name = unsafe { CStr::from_ptr(buf.as_ptr()) }
            .to_string_lossy()
            .into_owned();

        let mut ctx: CUcontext = std::ptr::null_mut();
        cuda.check(unsafe { (cuda.cuCtxCreate)(&mut ctx, 0, dev) }, "cuCtxCreate")?;

        Ok(Gpu {
            cuda: Rc::new(cuda),
            ctx,
            dev,
            name,
            modules: Rc::new(RefCell::new(HashMap::new())),
            functions: Rc::new(RefCell::new(HashMap::new())),
        })
    }

    pub fn alloc(&self, floats: usize) -> Result<Buffer, String> {
        // Reuse a cached block of the same size: cuMemAlloc/cuMemFree cost far more
        // than the small kernels we launch on them.
        if let Some(ptr) = self.cuda.pool_take(floats) {
            return Ok(Buffer { cuda: self.cuda.clone(), ptr, len: floats });
        }
        let mut ptr: CUdeviceptr = 0;
        self.cuda
            .check(unsafe { (self.cuda.cuMemAlloc)(&mut ptr, floats * 4) }, "cuMemAlloc")?;
        Ok(Buffer { cuda: self.cuda.clone(), ptr, len: floats })
    }

    pub fn module(&self, ptx: &str) -> Result<Module, String> {
        // Load each PTX blob once: cuModuleLoadDataEx is a per-launch cost otherwise.
        // The key is the string's address and length; callers pass `&'static str`
        // constants, so it is stable for the life of the process.
        let key = (ptx.as_ptr() as usize, ptx.len());
        if let Some(m) = self.modules.borrow().get(&key) {
            return Ok(m.clone());
        }
        let c = CString::new(ptx).map_err(|_| "PTX source contains a NUL byte".to_string())?;
        let mut m: CUmodule = std::ptr::null_mut();
        // cuModuleLoadDataEx with a JIT error-log buffer: without it the driver only says
        // "PTX JIT compilation failed" and the actual ptxas message is lost.
        let mut log = vec![0u8; 8192];
        let mut options: [i32; 2] = [5, 6]; // CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
        let mut values: [*mut c_void; 2] = [
            log.as_mut_ptr() as *mut c_void,
            log.len() as *mut c_void,
        ];
        let r = unsafe {
            (self.cuda.cuModuleLoadDataEx)(
                &mut m,
                c.as_ptr() as *const c_void,
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            )
        };
        if r != CUDA_SUCCESS {
            let log = String::from_utf8_lossy(&log);
            let log = log.trim_matches(char::from(0)).trim();
            return Err(format!("cuModuleLoadDataEx failed (code {r}): {log}"));
        }
        let m = Module {
            inner: Rc::new(ModuleInner { cuda: self.cuda.clone(), m }),
            functions: self.functions.clone(),
        };
        self.modules.borrow_mut().insert(key, m.clone());
        Ok(m)
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.cuda.check(unsafe { (self.cuda.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        // unload the cached modules while the context is still alive
        self.modules.borrow_mut().clear();
        self.functions.borrow_mut().clear();
        unsafe { (self.cuda.cuCtxDestroy)(self.ctx) };
    }
}

/// A device buffer of `len` f32 values. Drop frees it.
pub struct Buffer {
    cuda: Rc<Cuda>,
    ptr: CUdeviceptr,
    pub len: usize,
}

impl Buffer {
    pub fn from_slice(gpu: &Gpu, data: &[f32]) -> Result<Buffer, String> {
        let b = gpu.alloc(data.len())?;
        b.copy_from(data)?;
        Ok(b)
    }

    pub fn zeros(gpu: &Gpu, len: usize) -> Result<Buffer, String> {
        let b = gpu.alloc(len)?;
        let zeros = vec![0f32; len];
        b.copy_from(&zeros)?;
        Ok(b)
    }

    pub fn copy_from(&self, data: &[f32]) -> Result<(), String> {
        if data.len() != self.len {
            return Err(format!("copy_from: buffer holds {} floats, got {}", self.len, data.len()));
        }
        if data.is_empty() {
            return Ok(());
        }
        self.cuda.check(
            unsafe { (self.cuda.cuMemcpyHtoD)(self.ptr, data.as_ptr() as *const c_void, data.len() * 4) },
            "cuMemcpyHtoD",
        )
    }

    pub fn to_vec(&self) -> Result<Vec<f32>, String> {
        let mut out = vec![0f32; self.len];
        if !out.is_empty() {
            self.cuda.check(
                unsafe { (self.cuda.cuMemcpyDtoH)(out.as_mut_ptr() as *mut c_void, self.ptr, self.len * 4) },
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    /// Device-to-device copy into another buffer of the same length (no host round trip).
    pub fn copy_to(&self, dst: &Buffer) -> Result<(), String> {
        if dst.len != self.len {
            return Err(format!(
                "copy_to: source holds {} floats, destination {}",
                self.len, dst.len
            ));
        }
        if self.len == 0 {
            return Ok(());
        }
        self.cuda.check(
            unsafe { (self.cuda.cuMemcpyDtoD)(dst.ptr, self.ptr, self.len * 4) },
            "cuMemcpyDtoD",
        )
    }

    /// Device-to-device copy of `n` floats from `src_off` into `dst` at `dst_off`.
    pub fn copy_slice_to(
        &self,
        src_off: usize,
        dst: &Buffer,
        dst_off: usize,
        n: usize,
    ) -> Result<(), String> {
        if src_off + n > self.len || dst_off + n > dst.len {
            return Err(format!(
                "copy_slice_to: range [{src_off}, {}) does not fit ({}, {})",
                src_off + n,
                self.len,
                dst.len
            ));
        }
        if n == 0 {
            return Ok(());
        }
        self.cuda.check(
            unsafe {
                (self.cuda.cuMemcpyDtoD)(
                    dst.ptr + (dst_off * 4) as CUdeviceptr,
                    self.ptr + (src_off * 4) as CUdeviceptr,
                    n * 4,
                )
            },
            "cuMemcpyDtoD",
        )
    }

    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        self.cuda.pool_give(self.ptr, self.len);
    }
}

/// A loaded PTX module (shared: the Gpu keeps every module alive, so cloning a handle
/// never unloads it).
pub struct Module {
    inner: Rc<ModuleInner>,
    functions: Rc<RefCell<HashMap<(usize, String), Function>>>,
}

impl Clone for Module {
    fn clone(&self) -> Module {
        Module { inner: self.inner.clone(), functions: self.functions.clone() }
    }
}

struct ModuleInner {
    cuda: Rc<Cuda>,
    m: CUmodule,
}

impl Drop for ModuleInner {
    fn drop(&mut self) {
        unsafe { (self.cuda.cuModuleUnload)(self.m) };
    }
}

impl Module {
    pub fn function(&self, name: &str) -> Result<Function, String> {
        let key = (self.inner.m as usize, name.to_string());
        if let Some(f) = self.functions.borrow().get(&key) {
            return Ok(f.clone());
        }
        let c = CString::new(name).map_err(|_| "kernel name contains a NUL byte".to_string())?;
        let mut f: CUfunction = std::ptr::null_mut();
        self.inner.cuda.check(
            unsafe { (self.inner.cuda.cuModuleGetFunction)(&mut f, self.inner.m, c.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        let func = Function { cuda: self.inner.cuda.clone(), f };
        self.functions.borrow_mut().insert(key, func.clone());
        Ok(func)
    }
}

/// One kernel entry point.
#[derive(Clone)]
pub struct Function {
    cuda: Rc<Cuda>,
    f: CUfunction,
}

/// CUfunction_attribute values used by [`Function::num_regs`] and friends.
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: i32 = 0;
const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: i32 = 1;
const CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: i32 = 3;
const CU_FUNC_ATTRIBUTE_NUM_REGS: i32 = 4;

/// CUdevice_attribute values used by [`Gpu::device_attr`].
pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: i32 = 16;
pub const CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR: i32 = 39;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 81;
pub const CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR: i32 = 82;

impl Function {
    /// Registers per thread allocated by ptxas for this kernel.
    pub fn num_regs(&self) -> Result<i32, String> {
        let mut v: i32 = 0;
        self.cuda.check(
            unsafe { (self.cuda.cuFuncGetAttribute)(&mut v, CU_FUNC_ATTRIBUTE_NUM_REGS, self.f) },
            "cuFuncGetAttribute(num_regs)",
        )?;
        Ok(v)
    }

    /// Static shared memory the kernel uses, in bytes.
    pub fn shared_bytes(&self) -> Result<i32, String> {
        let mut v: i32 = 0;
        self.cuda.check(
            unsafe {
                (self.cuda.cuFuncGetAttribute)(
                    &mut v,
                    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
                    self.f,
                )
            },
            "cuFuncGetAttribute(shared)",
        )?;
        Ok(v)
    }

    /// Spill/local memory per thread, in bytes.
    pub fn local_bytes(&self) -> Result<i32, String> {
        let mut v: i32 = 0;
        self.cuda.check(
            unsafe {
                (self.cuda.cuFuncGetAttribute)(
                    &mut v,
                    CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,
                    self.f,
                )
            },
            "cuFuncGetAttribute(local)",
        )?;
        Ok(v)
    }

    /// Max threads per block the kernel allows.
    pub fn max_threads(&self) -> Result<i32, String> {
        let mut v: i32 = 0;
        self.cuda.check(
            unsafe {
                (self.cuda.cuFuncGetAttribute)(
                    &mut v,
                    CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
                    self.f,
                )
            },
            "cuFuncGetAttribute(max_threads)",
        )?;
        Ok(v)
    }

    /// How many blocks of `block` threads can be resident per SM (driver occupancy model).
    pub fn max_blocks_per_sm(&self, block: usize) -> Result<i32, String> {
        let mut n: i32 = 0;
        self.cuda.check(
            unsafe {
                (self.cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut n,
                    self.f,
                    block as i32,
                    0,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n)
    }

    /// `params` are pointers to the kernel arguments, in declaration order.
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        shared: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let r = unsafe {
            (self.cuda.cuLaunchKernel)(
                self.f,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                shared,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.cuda.check(r, "cuLaunchKernel")
    }

    pub fn synchronize(&self) -> Result<(), String> {
        self.cuda.check(unsafe { (self.cuda.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }
}
