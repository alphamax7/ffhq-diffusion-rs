//! Typed backend error (F11).
//!
//! Before F11 every fallible call returned `Result<T, String>` with the CUDA result code
//! flattened into the text (`"cuMemAlloc failed: out of memory (code 2)"`), so a caller
//! could not branch on the code without parsing the message. [`BackendError`] keeps the
//! numeric driver code and the name of the call that failed, and still converts to the
//! old string form (`impl From<BackendError> for String`), so the `?` operator keeps
//! working in every existing `Result<T, String>` function and the message text is
//! byte-identical to what it was before.

use std::fmt;

/// The numeric code of a `CUresult` produced by the CUDA driver.
pub type CudaCode = i32;

/// `CUDA_ERROR_OUT_OF_MEMORY`.
pub const CUDA_ERROR_OUT_OF_MEMORY: CudaCode = 2;
/// `CUDA_ERROR_INVALID_VALUE`.
pub const CUDA_ERROR_INVALID_VALUE: CudaCode = 1;
/// `CUDA_ERROR_NOT_FOUND`.
pub const CUDA_ERROR_NOT_FOUND: CudaCode = 500;
/// `CUDA_ERROR_INVALID_PTX`.
pub const CUDA_ERROR_INVALID_PTX: CudaCode = 218;
/// `CUDA_ERROR_NO_DEVICE`.
pub const CUDA_ERROR_NO_DEVICE: CudaCode = 100;
/// `CUDA_ERROR_INVALID_CONTEXT`.
pub const CUDA_ERROR_INVALID_CONTEXT: CudaCode = 201;
/// `CUDA_ERROR_INVALID_HANDLE`.
pub const CUDA_ERROR_INVALID_HANDLE: CudaCode = 400;

/// Code used when the failure did not come from the driver (a shape check, a missing
/// symbol, a driver library that is not installed).
pub const NO_CUDA_CODE: CudaCode = -1;

/// A backend failure: the driver result code, the call that failed and the driver's own
/// message.
///
/// `Display` is exactly the pre-F11 text, `"<context> failed: <message> (code <code>)"`,
/// so error messages recorded in tests and logs do not change.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendError {
    code: CudaCode,
    context: String,
    message: String,
}

impl BackendError {
    /// A driver error: `code` is the `CUresult`, `context` the driver call
    /// (e.g. `"cuMemAlloc"`), `message` the string from `cuGetErrorString`.
    pub fn new(code: CudaCode, context: impl Into<String>, message: impl Into<String>) -> BackendError {
        BackendError { code, context: context.into(), message: message.into() }
    }

    /// A failure that has no driver code (a rejected shape, a missing symbol, a missing
    /// driver library). `code` is [`NO_CUDA_CODE`].
    pub fn other(context: impl Into<String>, message: impl Into<String>) -> BackendError {
        BackendError::new(NO_CUDA_CODE, context, message)
    }

    /// The numeric `CUresult` (or [`NO_CUDA_CODE`]).
    pub fn code(&self) -> CudaCode {
        self.code
    }

    /// The driver call or backend step that failed.
    pub fn context(&self) -> &str {
        &self.context
    }

    /// The driver's own message for the code.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// True when this is a real driver error (`code >= 0`).
    pub fn has_driver_code(&self) -> bool {
        self.code >= 0
    }

    pub fn is_out_of_memory(&self) -> bool {
        self.code == CUDA_ERROR_OUT_OF_MEMORY
    }

    pub fn is_invalid_value(&self) -> bool {
        self.code == CUDA_ERROR_INVALID_VALUE
    }

    pub fn is_not_found(&self) -> bool {
        self.code == CUDA_ERROR_NOT_FOUND
    }

    /// Prefix the context with a step name, keeping the code and message:
    /// `err.in_step("gemm")` turns `cuLaunchKernel` into `gemm: cuLaunchKernel`.
    pub fn in_step(mut self, step: &str) -> BackendError {
        self.context = format!("{step}: {}", self.context);
        self
    }
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} failed: {} (code {})", self.context, self.message, self.code)
    }
}

impl std::error::Error for BackendError {}

/// The pre-F11 error text, unchanged: `"<context> failed: <message> (code <code>)"`.
impl From<BackendError> for String {
    fn from(e: BackendError) -> String {
        e.to_string()
    }
}

/// A `Result<T, String>` message that is not a driver error becomes a `BackendError`
/// with [`NO_CUDA_CODE`].
impl From<String> for BackendError {
    fn from(s: String) -> BackendError {
        BackendError::other("backend", s)
    }
}

impl From<&str> for BackendError {
    fn from(s: &str) -> BackendError {
        BackendError::other("backend", s)
    }
}

/// Convert a `Result<T, BackendError>` into the legacy `Result<T, String>`.
pub fn into_legacy<T>(r: Result<T, BackendError>) -> Result<T, String> {
    r.map_err(String::from)
}

/// Attach a step name to the context of a legacy `Result<T, String>` error, leaving a
/// success untouched. Used at the kernel-launch boundary so a caller sees which launch
/// failed without the kernels having to change their return type.
pub fn in_step<T>(r: Result<T, String>, step: &str) -> Result<T, String> {
    r.map_err(|e| {
        if e.contains(" failed: ") && e.ends_with(')') {
            format!("{step}: {e}")
        } else {
            e
        }
    })
}
