//! The explicit autograd tape: nodes, operation context, parent edges, `Var` handles.
//!
//! ## Why there is no `no_grad` flag and no thread-local tape
//!
//! [`Graph`] *is* the recording context. Every differentiable operation is a method on
//! it (`graph.add(&a, &b)`), so a value is recorded exactly when the caller asks the
//! graph to compute it. Not recording means using [`crate::tensor::Tensor`] directly,
//! or calling [`Graph::detach`] to get a non-differentiable handle. There is no
//! process-global or thread-local "grad mode", so two graphs can be built
//! interleaved, and nothing in this module is shared mutable state.
//!
//! ## Ownership
//!
//! * The [`Graph`] owns every [`Node`], the values saved for backward, and the
//!   gradient buffers. Dropping the graph frees all of it.
//! * A [`Var`] is a handle: the tensor it holds (host memory, `Tensor<'static>`), the
//!   id of the node that produced it, and an `Rc` token identifying its graph. Passing
//!   a `Var` from another graph is an [`Error::Autograd`], never a silent mix-up.
//! * [`crate::tensor::Tensor`] is not `Clone`; a `Var` is not `Clone` either. Reuse a
//!   `Var` by reference (`&Var`) — that is what creates a shared subgraph, and the
//!   engine accumulates the contributions of every consumer.
//!
//! ## Scope
//!
//! Supported operations: `add`, `mul`, `matmul` (rank 2), `sum`, `mean` (full
//! reduction to a rank-0 scalar), `reshape` (contiguous, always valid here because
//! every F02 tensor is contiguous), `relu`, `silu`. Shapes must match exactly —
//! broadcasting is deliberately not implemented in F03. See
//! `docs/AUTOGRAD_CONTRACT.md` for the gradient formulas and the edge cases.

use std::rc::Rc;

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::ops;

/// Index of a node inside one [`Graph`].
pub type NodeId = usize;

/// The operation a node was produced by.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    /// An input, a parameter or a constant: no parents, no backward rule.
    Leaf,
    /// Elementwise addition of two equal shapes.
    Add,
    /// Elementwise multiplication of two equal shapes.
    Mul,
    /// Matrix product of two rank-2 tensors.
    MatMul,
    /// Sum of every element, to a rank-0 scalar.
    Sum,
    /// Arithmetic mean of every element, to a rank-0 scalar.
    Mean,
    /// Contiguous reshape.
    Reshape,
    /// `max(x, 0)`.
    Relu,
    /// `x * sigmoid(x)`.
    Silu,
    /// Multiply every element by a constant scalar (F06).
    MulScalar,
    /// General axis permutation of a contiguous buffer (F06).
    Permute,
    /// Batched matrix product of two rank-3 tensors (F06).
    Bmm,
    /// Softmax over the last axis (F06).
    Softmax,
    /// Add an additive `0`/`-inf` mask elementwise (F06).
    Mask,
    /// Add a rank-1 bias to every row of a rank-2 tensor (F06).
    AddBias,
    /// Row gather from a rank-2 weight matrix (F06).
    Gather,
    /// RMSNorm over the last axis, with an optional affine weight (F06).
    RmsNorm,
    /// LayerNorm over the last axis, with an affine weight and bias (F06).
    LayerNorm,
    /// Rotary position embedding, split-half layout (F06).
    Rope,
}

impl Op {
    /// Short stable name, used in error messages and tests.
    pub fn name(self) -> &'static str {
        match self {
            Op::Leaf => "leaf",
            Op::Add => "add",
            Op::Mul => "mul",
            Op::MatMul => "matmul",
            Op::Sum => "sum",
            Op::Mean => "mean",
            Op::Reshape => "reshape",
            Op::Relu => "relu",
            Op::Silu => "silu",
            Op::MulScalar => "mul_scalar",
            Op::Permute => "permute",
            Op::Bmm => "bmm",
            Op::Softmax => "softmax",
            Op::Mask => "mask",
            Op::AddBias => "add_bias",
            Op::Gather => "gather",
            Op::RmsNorm => "rms_norm",
            Op::LayerNorm => "layer_norm",
            Op::Rope => "rope",
        }
    }

    /// True for the operations that have a backward rule (everything but `Leaf`).
    pub fn is_differentiable(self) -> bool {
        !matches!(self, Op::Leaf)
    }
}

/// The values an operation saved at forward time for its backward rule.
///
/// Released by [`Graph::backward`] once the node's gradient has been produced, so the
/// memory a graph holds is proportional to the *unprocessed* part of the graph.
pub enum Saved {
    /// Nothing is needed (add, matmul saves both operands — see `Two`).
    None,
    /// One saved operand: the pre-activation of relu/silu.
    One(Tensor<'static>),
    /// Two saved operands: the inputs of mul and matmul.
    Two(Tensor<'static>, Tensor<'static>),
    /// The input shape of a shape-only operation (sum, mean, reshape).
    Shape(Shape),
    /// Three saved operands: the inputs of `layer_norm` (F06).
    Three(Tensor<'static>, Tensor<'static>, Tensor<'static>),
    /// A normalisation node: the input, the affine weight, an optional bias and `eps`
    /// (F06, `rms_norm` and `layer_norm`).
    Norm {
        x: Tensor<'static>,
        w: Tensor<'static>,
        b: Option<Tensor<'static>>,
        eps: f32,
    },
    /// A shape plus the operation's integer metadata: the axis permutation of `permute`
    /// and the indices of `gather` (F06).
    Meta(Shape, Vec<usize>),
    /// A constant scalar: the factor of `mul_scalar` (F06).
    Scalar(f32),
}

impl Saved {
    /// True when nothing is retained for backward.
    pub fn is_empty(&self) -> bool {
        matches!(self, Saved::None)
    }
}

impl std::fmt::Debug for Saved {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Saved::None => f.write_str("None"),
            Saved::One(t) => write!(f, "One({t:?})"),
            Saved::Two(a, b) => write!(f, "Two({a:?}, {b:?})"),
            Saved::Shape(s) => write!(f, "Shape({s})"),
            Saved::Three(a, b, c) => write!(f, "Three({a:?}, {b:?}, {c:?})"),
            Saved::Norm { x, w, b, eps } => write!(f, "Norm({x:?}, {w:?}, {b:?}, eps={eps})"),
            Saved::Meta(s, m) => write!(f, "Meta({s}, {m:?})"),
            Saved::Scalar(v) => write!(f, "Scalar({v})"),
        }
    }
}

/// One node of the tape: the operation, its parent edges and the saved values.
pub struct Node {
    pub(crate) op: Op,
    pub(crate) parents: Vec<NodeId>,
    pub(crate) shape: Shape,
    pub(crate) requires_grad: bool,
    pub(crate) saved: Saved,
    /// An opaque caller-chosen tag on a leaf (F07). `None` for every non-leaf and for
    /// a leaf made with [`Graph::leaf`]. A `Parameter` tags its leaf with its own
    /// identity so an optimizer can find the gradient of the leaf that came from it.
    pub(crate) tag: Option<usize>,
}

impl Node {
    /// The operation this node was produced by.
    pub fn op(&self) -> Op {
        self.op
    }

    /// Parent edges, in operand order (`add`/`mul`/`matmul` have two, `sum`/`mean`/
    /// `reshape`/`relu`/`silu` one, a leaf none).
    pub fn parents(&self) -> &[NodeId] {
        &self.parents
    }

    /// Shape of this node's output.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Whether a gradient is computed for this node.
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }

    /// The saved backward context (empty after backward released it).
    pub fn saved(&self) -> &Saved {
        &self.saved
    }

    /// The caller's tag on a leaf (`None` for a non-leaf and for an untagged leaf).
    ///
    /// The tag is opaque to the engine: it never affects a gradient, it is only a way
    /// for the caller to recognise the leaf afterwards (F07 uses it to map a leaf back
    /// to the `Parameter` it was made from).
    pub fn tag(&self) -> Option<usize> {
        self.tag
    }
}

impl std::fmt::Debug for Node {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Node(op={}, shape={}, requires_grad={}, parents={:?})",
            self.op.name(),
            self.shape,
            self.requires_grad,
            self.parents
        )
    }
}

/// A differentiable value: a host tensor plus the graph node that produced it.
///
/// Not `Clone` (like `Tensor`); pass it by reference to use it more than once, which
/// records a shared subgraph.
pub struct Var {
    tensor: Tensor<'static>,
    node: NodeId,
    requires_grad: bool,
    graph: Rc<()>,
}

impl Var {
    /// The value this handle carries (read-only).
    pub fn tensor(&self) -> &Tensor<'static> {
        &self.tensor
    }

    /// The host elements. An [`Error::Device`] cannot happen for a `Var` in F03 — a
    /// `Var` only holds host tensors — but the call stays fallible like `Tensor`'s.
    pub fn host_data(&self) -> Result<&[f32]> {
        self.tensor.host_data()
    }

    /// The shape of the value.
    pub fn shape(&self) -> &Shape {
        self.tensor.shape()
    }

    /// The number of elements.
    pub fn numel(&self) -> usize {
        self.tensor.numel()
    }

    /// The node id of this value inside its graph.
    pub fn node(&self) -> NodeId {
        self.node
    }

    /// Whether a gradient is computed for this value.
    pub fn requires_grad(&self) -> bool {
        self.requires_grad
    }
}

impl std::fmt::Debug for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Var(node={}, shape={}, requires_grad={})",
            self.node,
            self.tensor.shape(),
            self.requires_grad
        )
    }
}

/// The explicit tape: the recording context, the node store and the gradient store.
pub struct Graph {
    /// Identity token shared with every `Var` this graph produced (`Rc::ptr_eq`).
    token: Rc<()>,
    pub(crate) nodes: Vec<Node>,
    pub(crate) grads: Vec<Option<Tensor<'static>>>,
    pub(crate) backwarded: bool,
}

impl Default for Graph {
    fn default() -> Graph {
        Graph::new()
    }
}

impl Graph {
    /// An empty graph.
    pub fn new() -> Graph {
        Graph {
            token: Rc::new(()),
            nodes: Vec::new(),
            grads: Vec::new(),
            backwarded: false,
        }
    }

    /// Number of nodes recorded so far.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when no node has been recorded.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// The node with this id, if it belongs to this graph.
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.nodes.get(id)
    }

    /// True once [`Graph::backward`] has run: the graph is closed for recording and
    /// cannot be backwarded again (retain-graph is deliberately not supported).
    pub fn has_backwarded(&self) -> bool {
        self.backwarded
    }

    /// The gradient of `v` after a backward pass, or `None` when no gradient reached
    /// it (a disconnected value, a value with `requires_grad == false`, or a non-leaf
    /// whose gradient was released — only leaves keep theirs).
    ///
    /// An [`Error::Autograd`] when `v` belongs to a different graph.
    pub fn grad(&self, v: &Var) -> Result<Option<&Tensor<'static>>> {
        self.check(v, "grad")?;
        Ok(self.grads.get(v.node).and_then(|g| g.as_ref()))
    }

    /// The gradient of the node with this id after a backward pass, or `None` when no
    /// gradient reached it (or the id is not a node of this graph).
    ///
    /// The id-indexed form of [`Graph::grad`]: it is what a caller that kept only a
    /// [`NodeId`] (for example a tagged leaf, see [`Node::tag`]) uses.
    pub fn grad_at(&self, id: NodeId) -> Option<&Tensor<'static>> {
        self.grads.get(id).and_then(|g| g.as_ref())
    }

    // ---- recording -----------------------------------------------------------------

    /// A leaf: an input, a parameter or a constant.
    ///
    /// `requires_grad` decides whether a gradient is computed and kept for it. The
    /// tensor must be a host tensor — build it with `Tensor::from_vec`,
    /// `Tensor::from_slice` or `Tensor::zeros_host`; those are the only constructors
    /// that return the `Tensor<'static>` a `Var` holds.
    ///
    /// A leaf may still be created on a graph that has already been backwarded, but
    /// such a graph can neither record an operation nor be backwarded again, so the
    /// new leaf stays inert.
    pub fn leaf(&mut self, tensor: Tensor<'static>, requires_grad: bool) -> Var {
        self.leaf_inner(tensor, requires_grad, None)
    }

    /// A leaf that carries an opaque `tag` (F07).
    ///
    /// Same as [`Graph::leaf`] plus a caller-chosen identity stored on the node and
    /// readable with [`Node::tag`]. `nn::Parameter::as_graph_leaf` tags its leaf
    /// with the parameter's id, which is how `optim::Gradients::from_graph`
    /// finds the gradient belonging to a parameter without changing any layer.
    ///
    /// The tag is metadata only: it changes no value, no shape and no gradient, and a
    /// graph made without tags behaves exactly as it did before F07.
    pub fn leaf_tagged(&mut self, tensor: Tensor<'static>, requires_grad: bool, tag: usize) -> Var {
        self.leaf_inner(tensor, requires_grad, Some(tag))
    }

    fn leaf_inner(&mut self, tensor: Tensor<'static>, requires_grad: bool, tag: Option<usize>) -> Var {
        let shape = tensor.shape().clone();
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: Op::Leaf,
            parents: Vec::new(),
            shape,
            requires_grad,
            saved: Saved::None,
            tag,
        });
        self.grads.push(None);
        Var { tensor, node: id, requires_grad, graph: self.token.clone() }
    }

    /// A detached copy of `v`: a new leaf with `requires_grad == false` and no parent
    /// edge, so nothing flows back through it. This is the explicit form of "do not
    /// record this value".
    pub fn detach(&mut self, v: &Var) -> Result<Var> {
        self.check(v, "detach")?;
        let data = v.host_data()?.to_vec();
        let t = Tensor::from_vec(v.shape().clone(), data)?;
        Ok(self.leaf(t, false))
    }

    /// Elementwise `a + b`. Shapes must be equal (no broadcasting).
    pub fn add(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.check2(a, b, "add")?;
        if a.shape() != b.shape() {
            return Err(Error::Shape(format!(
                "add: shapes {} and {} differ; broadcasting is not supported in F03",
                a.shape(),
                b.shape()
            )));
        }
        let out = ops::add(a.host_data()?, b.host_data()?);
        self.record(Op::Add, &[a, b], a.shape().clone(), out, Saved::None)
    }

    /// Elementwise `a * b`. Shapes must be equal (no broadcasting).
    pub fn mul(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.check2(a, b, "mul")?;
        if a.shape() != b.shape() {
            return Err(Error::Shape(format!(
                "mul: shapes {} and {} differ; broadcasting is not supported in F03",
                a.shape(),
                b.shape()
            )));
        }
        let (ad, bd) = (a.host_data()?, b.host_data()?);
        let out = ops::mul(ad, bd);
        let saved = Saved::Two(
            Tensor::from_slice(a.shape().clone(), ad)?,
            Tensor::from_slice(b.shape().clone(), bd)?,
        );
        self.record(Op::Mul, &[a, b], a.shape().clone(), out, saved)
    }

    /// Rank-2 matrix product `a @ b`: `a` is `[m, k]`, `b` is `[k, n]`, output `[m, n]`.
    pub fn matmul(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.check2(a, b, "matmul")?;
        let (m, k) = rank2(a.shape(), "matmul", "left operand")?;
        let (k2, n) = rank2(b.shape(), "matmul", "right operand")?;
        if k != k2 {
            return Err(Error::Shape(format!(
                "matmul: inner dimensions differ ({} @ {})",
                a.shape(),
                b.shape()
            )));
        }
        let (ad, bd) = (a.host_data()?, b.host_data()?);
        let out = ops::matmul(ad, bd, m, k, n);
        let saved = Saved::Two(
            Tensor::from_slice(a.shape().clone(), ad)?,
            Tensor::from_slice(b.shape().clone(), bd)?,
        );
        self.record(Op::MatMul, &[a, b], Shape::new(vec![m, n]), out, saved)
    }

    /// Sum of every element, to a rank-0 scalar.
    ///
    /// The sum of a zero-element tensor is `0.0` and its gradient is an empty tensor of
    /// the input shape.
    pub fn sum(&mut self, a: &Var) -> Result<Var> {
        self.check(a, "sum")?;
        let out = vec![ops::sum_all(a.host_data()?)];
        let saved = Saved::Shape(a.shape().clone());
        self.record(Op::Sum, &[a], Shape::scalar(), out, saved)
    }

    /// Arithmetic mean of every element, to a rank-0 scalar.
    ///
    /// A zero-element tensor has no mean: [`Error::Shape`].
    pub fn mean(&mut self, a: &Var) -> Result<Var> {
        self.check(a, "mean")?;
        let d = a.host_data()?;
        if d.is_empty() {
            return Err(Error::Shape(
                "mean: the mean of a zero-element tensor is undefined".to_string(),
            ));
        }
        let out = vec![ops::mean_all(d)];
        let saved = Saved::Shape(a.shape().clone());
        self.record(Op::Mean, &[a], Shape::scalar(), out, saved)
    }

    /// Contiguous reshape. The element count must be unchanged.
    pub fn reshape(&mut self, a: &Var, shape: Shape) -> Result<Var> {
        self.check(a, "reshape")?;
        let want = shape.numel()?;
        if want != a.numel() {
            return Err(Error::Shape(format!(
                "reshape: {} has {} elements, requested shape {} has {want}",
                a.shape(),
                a.numel(),
                shape
            )));
        }
        let out = a.host_data()?.to_vec();
        let saved = Saved::Shape(a.shape().clone());
        self.record(Op::Reshape, &[a], shape, out, saved)
    }

    /// `max(x, 0)` elementwise.
    pub fn relu(&mut self, a: &Var) -> Result<Var> {
        self.check(a, "relu")?;
        let ad = a.host_data()?;
        let out = ops::relu(ad);
        let saved = Saved::One(Tensor::from_slice(a.shape().clone(), ad)?);
        self.record(Op::Relu, &[a], a.shape().clone(), out, saved)
    }

    /// `x * sigmoid(x)` elementwise.
    pub fn silu(&mut self, a: &Var) -> Result<Var> {
        self.check(a, "silu")?;
        let ad = a.host_data()?;
        let out = ops::silu(ad);
        let saved = Saved::One(Tensor::from_slice(a.shape().clone(), ad)?);
        self.record(Op::Silu, &[a], a.shape().clone(), out, saved)
    }

    // ---- F06: the differentiable primitives the layer set needs --------------------

    /// Multiply every element by a constant scalar `s`.
    ///
    /// The scalar is not differentiable; it is saved for the VJP (`g * s`).
    pub fn mul_scalar(&mut self, a: &Var, s: f32) -> Result<Var> {
        self.check(a, "mul_scalar")?;
        let out = ops::scale(a.host_data()?, s);
        self.record(Op::MulScalar, &[a], a.shape().clone(), out, Saved::Scalar(s))
    }

    /// Permute the axes of `a`. `dims[k]` is the input axis that becomes output axis
    /// `k`; `dims` must be a permutation of `0..a.rank()`.
    pub fn permute(&mut self, a: &Var, dims: &[usize]) -> Result<Var> {
        self.check(a, "permute")?;
        check_perm(dims, a.shape(), "permute")?;
        let in_shape = a.shape().clone();
        let out_shape: Vec<usize> = dims.iter().map(|&d| in_shape.as_slice()[d]).collect();
        let out = ops::permute(a.host_data()?, in_shape.as_slice(), dims);
        let saved = Saved::Meta(in_shape, dims.to_vec());
        self.record(Op::Permute, &[a], Shape::new(out_shape), out, saved)
    }

    /// Batched matrix product: `a: [batch, m, k]`, `b: [batch, k, n]` → `[batch, m, n]`.
    pub fn bmm(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.check2(a, b, "bmm")?;
        let (ba, m, k) = rank3(a.shape(), "bmm", "left operand")?;
        let (bb, k2, n) = rank3(b.shape(), "bmm", "right operand")?;
        if ba != bb || k != k2 {
            return Err(Error::Shape(format!(
                "bmm: incompatible shapes {} and {} (need equal batch and inner dims)",
                a.shape(),
                b.shape()
            )));
        }
        let (ad, bd) = (a.host_data()?, b.host_data()?);
        let out = ops::bmm(ad, bd, ba, m, k, n);
        let saved = Saved::Two(
            Tensor::from_slice(a.shape().clone(), ad)?,
            Tensor::from_slice(b.shape().clone(), bd)?,
        );
        self.record(Op::Bmm, &[a, b], Shape::new(vec![ba, m, n]), out, saved)
    }

    /// Softmax over the **last** axis of any rank. The output is saved for the VJP.
    pub fn softmax(&mut self, a: &Var) -> Result<Var> {
        self.check(a, "softmax")?;
        let (rows, cols) = last_axis(a.shape(), "softmax")?;
        let out = ops::softmax_rows(a.host_data()?, rows, cols);
        let saved = Saved::One(Tensor::from_slice(a.shape().clone(), &out)?);
        self.record(Op::Softmax, &[a], a.shape().clone(), out, saved)
    }

    /// Add an additive mask: `y = a + mask`.
    ///
    /// The mask is a constant (not a parent) holding `0.0` (keep) or `-inf` (block)
    /// entries. Its shape must be `a`'s shape or its trailing axes: a `[T, T]` mask
    /// applies to a `[H, T, T]` score block, broadcasting over the leading axes.
    pub fn mask(&mut self, a: &Var, mask: &Tensor<'_>) -> Result<Var> {
        self.check(a, "mask")?;
        let a_dims = a.shape().dims();
        let m_dims = mask.shape().dims();
        if m_dims.is_empty() || m_dims.len() > a_dims.len() {
            return Err(Error::Shape(format!(
                "mask: mask shape {} cannot apply to the input shape {}",
                mask.shape(),
                a.shape()
            )));
        }
        let tail = &a_dims[a_dims.len() - m_dims.len()..];
        if tail != m_dims {
            return Err(Error::Shape(format!(
                "mask: mask shape {} is not the trailing shape of the input {}",
                mask.shape(),
                a.shape()
            )));
        }
        let md = mask.host_data()?;
        let out = ops::mask_add(a.host_data()?, md);
        let saved = Saved::One(Tensor::from_slice(mask.shape().clone(), md)?);
        self.record(Op::Mask, &[a], a.shape().clone(), out, saved)
    }

    /// Add a rank-1 bias to every row of a rank-2 tensor: `y[i, j] = a[i, j] + b[j]`.
    pub fn add_bias(&mut self, a: &Var, b: &Var) -> Result<Var> {
        self.check2(a, b, "add_bias")?;
        let (rows, cols) = rank2(a.shape(), "add_bias", "input")?;
        if b.shape().as_slice() != [cols] {
            return Err(Error::Shape(format!(
                "add_bias: bias shape {} must be [{cols}] for input {}",
                b.shape(),
                a.shape()
            )));
        }
        let out = ops::add_bias(a.host_data()?, b.host_data()?, rows, cols);
        let saved = Saved::Shape(a.shape().clone());
        self.record(Op::AddBias, &[a, b], a.shape().clone(), out, saved)
    }

    /// Row gather: `y[i, :] = w[indices[i], :]` for a rank-2 `w: [vocab, dim]`.
    ///
    /// The indices are integers, not a differentiable value, so `w` is the only parent.
    /// An out-of-range index is an [`Error::Shape`].
    pub fn gather(&mut self, w: &Var, indices: &[usize]) -> Result<Var> {
        self.check(w, "gather")?;
        let (vocab, dim) = rank2(w.shape(), "gather", "weight")?;
        for &i in indices {
            if i >= vocab {
                return Err(Error::Shape(format!(
                    "gather: index {i} is out of range for a weight matrix with {vocab} rows"
                )));
            }
        }
        let out = ops::gather_rows(w.host_data()?, indices, dim);
        let saved = Saved::Meta(w.shape().clone(), indices.to_vec());
        self.record(
            Op::Gather,
            &[w],
            Shape::new(vec![indices.len(), dim]),
            out,
            saved,
        )
    }

    /// RMSNorm over the last axis: `y = x · rsqrt(mean(x²) + eps) · w`.
    ///
    /// `w` must have shape `[last]` (the affine weight of the normalised axis).
    pub fn rms_norm(&mut self, x: &Var, w: &Var, eps: f32) -> Result<Var> {
        self.check2(x, w, "rms_norm")?;
        let (rows, d) = last_axis(x.shape(), "rms_norm")?;
        if w.shape().as_slice() != [d] {
            return Err(Error::Shape(format!(
                "rms_norm: weight shape {} must be [{d}] for input {}",
                w.shape(),
                x.shape()
            )));
        }
        if d == 0 {
            return Err(Error::Shape("rms_norm: the last axis is empty".to_string()));
        }
        let out = ops::rms_norm(x.host_data()?, w.host_data()?, rows, d, eps);
        let saved = Saved::Norm {
            x: Tensor::from_slice(x.shape().clone(), x.host_data()?)?,
            w: Tensor::from_slice(w.shape().clone(), w.host_data()?)?,
            b: None,
            eps,
        };
        self.record(Op::RmsNorm, &[x, w], x.shape().clone(), out, saved)
    }

    /// LayerNorm over the last axis: `x̂ = (x − μ)·rsqrt(σ² + eps)`, `y = x̂·w + b`.
    pub fn layer_norm(&mut self, x: &Var, w: &Var, b: &Var, eps: f32) -> Result<Var> {
        self.check(x, "layer_norm")?;
        self.check2(w, b, "layer_norm")?;
        let (rows, d) = last_axis(x.shape(), "layer_norm")?;
        for (name, v) in [("weight", w), ("bias", b)] {
            if v.shape().as_slice() != [d] {
                return Err(Error::Shape(format!(
                    "layer_norm: {name} shape {} must be [{d}] for input {}",
                    v.shape(),
                    x.shape()
                )));
            }
        }
        if d == 0 {
            return Err(Error::Shape("layer_norm: the last axis is empty".to_string()));
        }
        let out = ops::layer_norm(
            x.host_data()?,
            w.host_data()?,
            b.host_data()?,
            rows,
            d,
            eps,
        );
        let saved = Saved::Norm {
            x: Tensor::from_slice(x.shape().clone(), x.host_data()?)?,
            w: Tensor::from_slice(w.shape().clone(), w.host_data()?)?,
            b: Some(Tensor::from_slice(b.shape().clone(), b.host_data()?)?),
            eps,
        };
        self.record(Op::LayerNorm, &[x, w, b], x.shape().clone(), out, saved)
    }

    /// Rotary position embedding, split-half layout (see [`ops::rope`]).
    ///
    /// `x` is `[rows, d]`; `cos` and `sin` are `[rows, d/2]` constants (not parents).
    pub fn rope(&mut self, x: &Var, cos: &Tensor<'_>, sin: &Tensor<'_>) -> Result<Var> {
        self.check(x, "rope")?;
        let (rows, d) = rank2(x.shape(), "rope", "input")?;
        if d % 2 != 0 {
            return Err(Error::Shape(format!(
                "rope: the head dim must be even, got {d}"
            )));
        }
        let half = d / 2;
        for (name, t) in [("cos", cos), ("sin", sin)] {
            if t.shape().as_slice() != [rows, half] {
                return Err(Error::Shape(format!(
                    "rope: {name} shape {} must be [{rows}, {half}] for input {}",
                    t.shape(),
                    x.shape()
                )));
            }
        }
        let out = ops::rope(x.host_data()?, cos.host_data()?, sin.host_data()?, rows, d);
        let saved = Saved::Two(
            Tensor::from_slice(cos.shape().clone(), cos.host_data()?)?,
            Tensor::from_slice(sin.shape().clone(), sin.host_data()?)?,
        );
        self.record(Op::Rope, &[x], x.shape().clone(), out, saved)
    }

    // ---- internals -----------------------------------------------------------------

    /// Check that `v` was produced by this graph.
    pub(crate) fn check(&self, v: &Var, what: &str) -> Result<()> {
        if !Rc::ptr_eq(&self.token, &v.graph) {
            return Err(Error::Autograd(format!(
                "{what}: var (node {}) belongs to a different graph",
                v.node
            )));
        }
        if v.node >= self.nodes.len() {
            return Err(Error::Autograd(format!(
                "{what}: node {} is not in this graph ({} nodes)",
                v.node,
                self.nodes.len()
            )));
        }
        Ok(())
    }

    fn check2(&self, a: &Var, b: &Var, what: &str) -> Result<()> {
        self.check(a, what)?;
        self.check(b, what)
    }

    fn record(
        &mut self,
        op: Op,
        parents: &[&Var],
        shape: Shape,
        data: Vec<f32>,
        saved: Saved,
    ) -> Result<Var> {
        if self.backwarded {
            return Err(Error::Autograd(format!(
                "{}: this graph has already been backwarded and cannot record new nodes; \
                 build a new graph (retain_graph is not supported in F03)",
                op.name()
            )));
        }
        let tensor = Tensor::from_vec(shape.clone(), data)?;
        let requires_grad = parents.iter().any(|p| p.requires_grad());
        let id = self.nodes.len();
        self.nodes.push(Node {
            op,
            parents: parents.iter().map(|p| p.node()).collect(),
            shape,
            requires_grad,
            saved,
            tag: None,
        });
        self.grads.push(None);
        Ok(Var { tensor, node: id, requires_grad, graph: self.token.clone() })
    }
}

/// The `[batch, m, n]` of a rank-3 shape, or a clear [`Error::Shape`].
pub(crate) fn rank3(shape: &Shape, op: &str, what: &str) -> Result<(usize, usize, usize)> {
    match shape.dims() {
        [b, m, n] => Ok((*b, *m, *n)),
        _ => Err(Error::Shape(format!(
            "{op}: {what} must be rank 3, got shape {shape}"
        ))),
    }
}

/// `(rows, cols)` for an operation over the last axis: `cols` is the last dimension and
/// `rows` is the product of the others.
pub(crate) fn last_axis(shape: &Shape, op: &str) -> Result<(usize, usize)> {
    let dims = shape.dims();
    if dims.is_empty() {
        return Err(Error::Shape(format!(
            "{op}: the input must have rank >= 1, got a scalar"
        )));
    }
    let cols = dims[dims.len() - 1];
    let total = shape.numel()?;
    let rows = if cols == 0 { 0 } else { total / cols };
    Ok((rows, cols))
}

/// Check that `dims` is a permutation of `0..shape.rank()`.
pub(crate) fn check_perm(dims: &[usize], shape: &Shape, op: &str) -> Result<()> {
    let rank = shape.rank();
    if dims.len() != rank {
        return Err(Error::Shape(format!(
            "{op}: expected {rank} dims (a permutation of 0..{rank}), got {}",
            dims.len()
        )));
    }
    let mut seen = vec![false; rank];
    for &d in dims {
        if d >= rank {
            return Err(Error::Shape(format!(
                "{op}: dim {d} is out of range for rank {rank}"
            )));
        }
        if seen[d] {
            return Err(Error::Shape(format!("{op}: dim {d} appears twice in {dims:?}")));
        }
        seen[d] = true;
    }
    Ok(())
}

/// The `[rows, cols]` of a rank-2 shape, or a clear [`Error::Shape`].
pub(crate) fn rank2(shape: &Shape, op: &str, what: &str) -> Result<(usize, usize)> {
    match shape.dims() {
        [m, n] => Ok((*m, *n)),
        _ => Err(Error::Shape(format!(
            "{op}: {what} must be rank 2, got shape {shape}"
        ))),
    }
}
