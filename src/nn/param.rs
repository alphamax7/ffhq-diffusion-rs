//! `Parameter` and `Buffer` — the two kinds of tensor a module may own.
//!
//! Both are **handles**: cloning one clones the `Rc`, never the data. Two handles to the
//! same `Parameter` are the same tensor (tied weights), which is what
//! [`crate::nn::named_parameters`] deduplicates on.
//!
//! Ownership rules (see `docs/MODULE_CONTRACT.md` §3):
//!
//! * a `Parameter` owns its tensor; the handle borrows it through a `RefCell`, so the
//!   module that holds the handle can be shared (`&self`) while the tensor is still
//!   writable (optimizer updates, state loading);
//! * a `Buffer` is the same thing without a `requires_grad` flag: non-trainable state
//!   (running statistics, masks, counters) that travels with the module but never
//!   appears in the optimizer parameter list;
//! * both only ever hold **host** tensors — `Tensor<'static>` is the host type, and the
//!   constructors reject a non-host tensor with [`Error::Device`];
//! * a borrow conflict is reported as [`Error::State`], never a panic.

use std::cell::{Ref, RefCell, RefMut};
use std::rc::Rc;

use crate::autograd::{Graph, Var};
use crate::core::{Error, Result, Shape};
use crate::tensor::Tensor;

/// The interior-mutable tensor cell shared by every handle to one state entry.
struct Shared {
    tensor: RefCell<Tensor<'static>>,
}

impl Shared {
    fn new(tensor: Tensor<'static>) -> Shared {
        Shared { tensor: RefCell::new(tensor) }
    }

    fn read(&self, what: &str) -> Result<Ref<'_, Tensor<'static>>> {
        self.tensor
            .try_borrow()
            .map_err(|_| Error::State(format!("{what} is already borrowed mutably")))
    }

    fn write(&self, what: &str) -> Result<RefMut<'_, Tensor<'static>>> {
        self.tensor
            .try_borrow_mut()
            .map_err(|_| Error::State(format!("{what} is already borrowed")))
    }
}

/// Reject anything that is not a host tensor, so a state entry can never hide a device
/// buffer that the framework cannot read.
fn require_host(tensor: &Tensor<'static>, what: &str) -> Result<()> {
    if tensor.is_host() {
        Ok(())
    } else {
        Err(Error::Device(format!(
            "{what}: a module state tensor must be a host tensor (shape {})",
            tensor.shape()
        )))
    }
}

/// A trainable tensor owned by a module.
///
/// `Parameter` is `Clone`, but the clone is a *handle*: both names refer to the same
/// storage, so a tied weight is updated once (see `docs/MODULE_CONTRACT.md` §5).
pub struct Parameter {
    inner: Rc<Shared>,
    requires_grad: bool,
}

impl Clone for Parameter {
    /// Cloning shares the tensor — this is how weights are tied, not how they are copied.
    fn clone(&self) -> Parameter {
        Parameter { inner: Rc::clone(&self.inner), requires_grad: self.requires_grad }
    }
}

impl Parameter {
    /// A trainable parameter (`requires_grad == true`) holding `tensor`.
    ///
    /// The tensor must be a host tensor; a device tensor is an [`Error::Device`].
    pub fn new(tensor: Tensor<'static>) -> Result<Parameter> {
        require_host(&tensor, "Parameter::new")?;
        Ok(Parameter { inner: Rc::new(Shared::new(tensor)), requires_grad: true })
    }

    /// A parameter that is registered as a parameter but never trained
    /// (`requires_grad == false`), e.g. a fixed projection.
    pub fn frozen(tensor: Tensor<'static>) -> Result<Parameter> {
        require_host(&tensor, "Parameter::frozen")?;
        Ok(Parameter { inner: Rc::new(Shared::new(tensor)), requires_grad: false })
    }

    /// Whether a gradient is requested for this parameter.
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// The shape of the tensor.
    pub fn shape(&self) -> Result<Shape> {
        Ok(self.tensor()?.shape().clone())
    }

    /// The number of elements.
    pub fn numel(&self) -> Result<usize> {
        Ok(self.tensor()?.numel())
    }

    /// A copy of the host elements.
    pub fn data(&self) -> Result<Vec<f32>> {
        Ok(self.tensor()?.host_data()?.to_vec())
    }

    /// Overwrite the elements in place (shape and length must match).
    pub fn copy_from_slice(&self, data: &[f32]) -> Result<()> {
        self.tensor_mut()?.copy_from_slice(data)
    }

    /// Overwrite the elements from another tensor (shape and device must match).
    pub fn copy_from(&self, src: &Tensor<'_>) -> Result<()> {
        self.tensor_mut()?.copy_from(src)
    }

    /// Read the tensor without copying it.
    ///
    /// The borrow is a `RefCell` guard: hold it briefly and never across a call that
    /// writes the same parameter, or the write returns [`Error::State`].
    pub fn tensor(&self) -> Result<Ref<'_, Tensor<'static>>> {
        self.inner.read("parameter")
    }

    /// A new leaf in `graph` carrying a copy of this parameter's value.
    ///
    /// F03's autograd owns its leaves (`Graph::leaf` takes the tensor), so the leaf is a
    /// snapshot: a backward pass writes the gradient into the graph, not into the
    /// parameter. Writing an update back is [`Parameter::copy_from_slice`]; applying
    /// gradients is F07's optimizer job.
    ///
    /// The leaf is **tagged** with [`Parameter::id`] (F07), so
    /// `optim::Gradients::from_graph` can find the gradient of every leaf a
    /// parameter produced without any layer having to hand out its leaf handles. The tag
    /// changes nothing about the value, the shape or the gradient.
    pub fn as_graph_leaf(&self, graph: &mut Graph) -> Result<Var> {
        let t = self.tensor()?;
        let copy = Tensor::from_vec(t.shape().clone(), t.host_data()?.to_vec())?;
        drop(t);
        Ok(graph.leaf_tagged(copy, self.requires_grad, self.id()))
    }

    /// Whether `other` is a handle to the same parameter (tied weights).
    pub fn is_same(&self, other: &Parameter) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    /// A stable identity for this parameter, unique while it is alive.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    fn tensor_mut(&self) -> Result<RefMut<'_, Tensor<'static>>> {
        self.inner.write("parameter")
    }
}

impl std::fmt::Debug for Parameter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.tensor() {
            Ok(t) => write!(
                f,
                "Parameter(shape={}, requires_grad={}, id={:#x})",
                t.shape(),
                self.requires_grad,
                self.id()
            ),
            Err(e) => write!(f, "Parameter(borrowed: {e})"),
        }
    }
}

/// Non-trainable state owned by a module (running statistics, masks, counters).
///
/// A buffer is never returned by [`crate::nn::named_parameters`], so an optimizer built
/// from the parameter list cannot touch it. Like `Parameter` it is a shareable handle
/// and holds a host tensor.
pub struct Buffer {
    inner: Rc<Shared>,
}

impl Clone for Buffer {
    fn clone(&self) -> Buffer {
        Buffer { inner: Rc::clone(&self.inner) }
    }
}

impl Buffer {
    /// A buffer holding `tensor`. The tensor must be a host tensor.
    pub fn new(tensor: Tensor<'static>) -> Result<Buffer> {
        require_host(&tensor, "Buffer::new")?;
        Ok(Buffer { inner: Rc::new(Shared::new(tensor)) })
    }

    /// The shape of the tensor.
    pub fn shape(&self) -> Result<Shape> {
        Ok(self.tensor()?.shape().clone())
    }

    /// The number of elements.
    pub fn numel(&self) -> Result<usize> {
        Ok(self.tensor()?.numel())
    }

    /// A copy of the host elements.
    pub fn data(&self) -> Result<Vec<f32>> {
        Ok(self.tensor()?.host_data()?.to_vec())
    }

    /// Overwrite the elements in place (shape and length must match).
    pub fn copy_from_slice(&self, data: &[f32]) -> Result<()> {
        self.tensor_mut()?.copy_from_slice(data)
    }

    /// Overwrite the elements from another tensor (shape and device must match).
    pub fn copy_from(&self, src: &Tensor<'_>) -> Result<()> {
        self.tensor_mut()?.copy_from(src)
    }

    /// Read the tensor without copying it.
    pub fn tensor(&self) -> Result<Ref<'_, Tensor<'static>>> {
        self.inner.read("buffer")
    }

    /// Whether `other` is a handle to the same buffer.
    pub fn is_same(&self, other: &Buffer) -> bool {
        Rc::ptr_eq(&self.inner, &other.inner)
    }

    /// A stable identity for this buffer, unique while it is alive.
    pub fn id(&self) -> usize {
        Rc::as_ptr(&self.inner) as usize
    }

    fn tensor_mut(&self) -> Result<RefMut<'_, Tensor<'static>>> {
        self.inner.write("buffer")
    }
}

impl std::fmt::Debug for Buffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.tensor() {
            Ok(t) => write!(f, "Buffer(shape={}, id={:#x})", t.shape(), self.id()),
            Err(e) => write!(f, "Buffer(borrowed: {e})"),
        }
    }
}
