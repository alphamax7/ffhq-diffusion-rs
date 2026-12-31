//! The framework error type.
//!
//! The rest of the crate still returns `Result<T, String>`; `From<String>` and
//! `From<Error> for String` keep those signatures interoperable while new code
//! (F02 onward) returns [`Error`].

use std::fmt;

/// Every fallible framework boundary returns this type.
///
/// Variants are classified so callers can branch on the *kind* of failure instead of
/// parsing text. `Backend` keeps the numeric CUDA result code (`CUresult`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    /// A shape is malformed, does not match the data, or its element count overflows.
    Shape(String),
    /// The requested dtype is not supported by this build.
    Dtype(String),
    /// A device kind mismatch, a cross-device/cross-context operation, or a device
    /// operation that has no safe transfer.
    Device(String),
    /// A driver/backend call failed; `code` is the numeric driver result.
    Backend { code: i32, msg: String },
    /// A host I/O operation failed.
    Io(String),
    /// A serialized artifact could not be parsed.
    Format(String),
    /// An autograd operation was requested on a graph/node that cannot provide it.
    Autograd(String),
    /// A module's declared state is invalid: a duplicate, empty or dotted name, a
    /// conflicting registration, or a state tensor that is currently borrowed.
    State(String),
    /// The operation is not implemented for this dtype/device combination.
    Unsupported(String),
    /// Anything else, including errors converted from the legacy `String` results.
    Other(String),
}

/// Shorthand used across the framework.
pub type Result<T> = std::result::Result<T, Error>;

impl Error {
    /// A backend failure with its numeric driver code.
    pub fn backend(code: i32, what: &str, msg: &str) -> Error {
        Error::Backend { code, msg: format!("{what}: {msg}") }
    }

    /// Short, stable classification of the error, for logs and tests.
    pub fn kind(&self) -> &'static str {
        match self {
            Error::Shape(_) => "shape",
            Error::Dtype(_) => "dtype",
            Error::Device(_) => "device",
            Error::Backend { .. } => "backend",
            Error::Io(_) => "io",
            Error::Format(_) => "format",
            Error::Autograd(_) => "autograd",
            Error::State(_) => "state",
            Error::Unsupported(_) => "unsupported",
            Error::Other(_) => "other",
        }
    }

    /// The human-readable message without the classification prefix.
    pub fn message(&self) -> &str {
        match self {
            Error::Shape(m)
            | Error::Dtype(m)
            | Error::Device(m)
            | Error::Io(m)
            | Error::Format(m)
            | Error::Autograd(m)
            | Error::State(m)
            | Error::Unsupported(m)
            | Error::Other(m) => m,
            Error::Backend { msg, .. } => msg,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Shape(m) => write!(f, "shape error: {m}"),
            Error::Dtype(m) => write!(f, "dtype error: {m}"),
            Error::Device(m) => write!(f, "device error: {m}"),
            Error::Backend { code, msg } => write!(f, "backend error (code {code}): {msg}"),
            Error::Io(m) => write!(f, "io error: {m}"),
            Error::Format(m) => write!(f, "format error: {m}"),
            Error::Autograd(m) => write!(f, "autograd error: {m}"),
            Error::State(m) => write!(f, "state error: {m}"),
            Error::Unsupported(m) => write!(f, "unsupported: {m}"),
            Error::Other(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for Error {}

/// Legacy `Result<T, String>` callers keep compiling: a bare message becomes `Other`.
impl From<String> for Error {
    fn from(s: String) -> Error {
        Error::Other(s)
    }
}

impl From<&str> for Error {
    fn from(s: &str) -> Error {
        Error::Other(s.to_string())
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        Error::Io(e.to_string())
    }
}

/// The other direction of the legacy bridge: `?` in a `Result<T, String>` function.
impl From<Error> for String {
    fn from(e: Error) -> String {
        e.to_string()
    }
}
