//! Shape and stride metadata.
//!
//! A [`Shape`] is a list of `usize` dimensions; a [`Strides`] is the matching list of
//! element strides (in elements, not bytes). Layout is **contiguous row-major**: the
//! last dimension is the fastest moving and `strides[i] = product(shape[i+1..])`.
//! Non-contiguous tensors are not constructible in F02 — `Strides` exists so that
//! `is_contiguous` has a precise definition and later tasks (reshape/transpose) have a
//! type to build on.

use std::fmt;

use super::dtype::DType;
use super::error::{Error, Result};

/// The dimensions of a tensor. Rank is not capped by the type.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Shape(Vec<usize>);

impl Shape {
    /// Build a shape from anything that converts into `Vec<usize>`.
    pub fn new(dims: impl Into<Vec<usize>>) -> Shape {
        Shape(dims.into())
    }

    /// Build a shape by copying a slice of dimensions.
    pub fn from_slice(dims: &[usize]) -> Shape {
        Shape(dims.to_vec())
    }

    /// The rank-0 shape: exactly one element.
    pub fn scalar() -> Shape {
        Shape(Vec::new())
    }

    /// The dimensions as a slice.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// Alias of [`Shape::as_slice`].
    pub fn dims(&self) -> &[usize] {
        &self.0
    }

    /// Number of dimensions.
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Dimension `i`, or `None` when out of range.
    pub fn dim(&self, i: usize) -> Option<usize> {
        self.0.get(i).copied()
    }

    /// True when any dimension is zero (an empty tensor with `numel == 0`).
    pub fn has_zero_dim(&self) -> bool {
        self.0.iter().any(|&d| d == 0)
    }

    /// Number of elements: the checked product of the dimensions.
    ///
    /// A rank-0 shape has one element. Overflow is an [`Error::Shape`], never a wrap.
    pub fn numel(&self) -> Result<usize> {
        let mut n: usize = 1;
        for &d in &self.0 {
            n = n
                .checked_mul(d)
                .ok_or_else(|| Error::Shape(format!("element count overflow for shape {self}")))?;
        }
        Ok(n)
    }

    /// Byte size of the tensor's storage, with checked arithmetic.
    pub fn numel_bytes(&self, dtype: DType) -> Result<usize> {
        dtype.bytes_for(self.numel()?)
    }

    /// Contiguous row-major strides for this shape.
    ///
    /// Exact for every shape whose element count fits in `usize` (a shape that
    /// overflows `numel` cannot become a tensor); the product saturates rather than
    /// wrapping so `is_contiguous` can never report a false positive.
    pub fn contiguous_strides(&self) -> Strides {
        let mut s = vec![1usize; self.0.len()];
        let mut acc: usize = 1;
        for i in (0..self.0.len()).rev() {
            s[i] = acc;
            acc = acc.saturating_mul(self.0[i]);
        }
        Strides(s)
    }
}

impl fmt::Display for Shape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0.is_empty() {
            return f.write_str("()");
        }
        for (i, d) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str("x")?;
            }
            write!(f, "{d}")?;
        }
        Ok(())
    }
}

/// Element strides matching a [`Shape`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Strides(Vec<usize>);

impl Strides {
    /// Build strides from anything that converts into `Vec<usize>`.
    pub fn new(s: impl Into<Vec<usize>>) -> Strides {
        Strides(s.into())
    }

    /// Build strides by copying a slice.
    pub fn from_slice(s: &[usize]) -> Strides {
        Strides(s.to_vec())
    }

    /// The strides as a slice.
    pub fn as_slice(&self) -> &[usize] {
        &self.0
    }

    /// Number of strides (must equal the shape's rank).
    pub fn rank(&self) -> usize {
        self.0.len()
    }

    /// Contiguous row-major strides for `shape`.
    pub fn contiguous(shape: &Shape) -> Strides {
        shape.contiguous_strides()
    }

    /// A tensor with these strides is contiguous exactly when they equal the
    /// contiguous row-major strides of `shape`.
    pub fn is_contiguous(&self, shape: &Shape) -> bool {
        self.0 == shape.contiguous_strides().0
    }
}

impl fmt::Display for Strides {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(")?;
        for (i, s) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{s}")?;
        }
        f.write_str(")")
    }
}
