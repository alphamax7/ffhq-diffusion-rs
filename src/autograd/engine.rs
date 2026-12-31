//! The backward engine: topological order, gradient accumulation, memory release.
//!
//! # Policy (see `docs/AUTOGRAD_CONTRACT.md` for the derivation)
//!
//! * **Explicit seed.** [`Graph::backward`] takes a scalar root (`numel == 1`) and
//!   seeds it with `1.0`. A non-scalar output needs an explicit reduction: call
//!   [`Graph::sum`] / [`Graph::mean`] first, or call [`Graph::backward_with_grad`]
//!   with a seed of the root's shape. There is no implicit reduction.
//! * **One backward per graph.** `retain_graph` is deliberately not implemented: a
//!   backward pass releases every saved operand and every non-leaf gradient, and marks
//!   the graph as spent. A second `backward` on the same graph is an
//!   [`Error::Autograd`], and so is recording a new node into a spent graph. Build a
//!   new graph for a new backward pass.
//! * **Leaf gradients survive.** `Graph::grad(&v)` returns the accumulated gradient of
//!   a leaf after backward; a non-leaf's gradient is released as soon as it has been
//!   consumed (it is an intermediate), and a value that no path from the root reaches
//!   keeps `None`.
//! * **Accumulation.** A value consumed by several operations receives the sum of
//!   their contributions; the sum is taken in the deterministic order of the reverse
//!   topological walk (no atomics, no threads).
//! * **Validation.** Every contribution is checked against the shape recorded for its
//!   parent node before it is accumulated; a mismatch is an [`Error::Autograd`].
//!   A `Var` from another graph, a root that does not require grad, a seed of the
//!   wrong shape and a spent graph are all rejected.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::graph::{Graph, NodeId, Op, Saved, Var};
use super::ops;

impl Graph {
    /// Backward from a scalar root, seeded with `1.0`.
    ///
    /// Errors: [`Error::Autograd`] when `root` does not require grad, when `root` is
    /// not a scalar (`numel != 1` — reduce with `sum`/`mean` or use
    /// [`Graph::backward_with_grad`]), when `root` belongs to another graph, or when
    /// this graph has already been backwarded.
    pub fn backward(&mut self, root: &Var) -> Result<()> {
        self.check(root, "backward")?;
        if !root.requires_grad() {
            return Err(Error::Autograd(format!(
                "backward: node {} does not require grad",
                root.node()
            )));
        }
        if root.numel() != 1 {
            return Err(Error::Autograd(format!(
                "backward: root has shape {} ({} elements); a scalar root is required. \
                 Reduce with sum()/mean() or pass an explicit seed with backward_with_grad()",
                root.shape(),
                root.numel()
            )));
        }
        let seed = Tensor::from_slice(root.shape().clone(), &[1.0f32])?;
        self.run(root.node(), seed)
    }

    /// Backward from any output with an explicit upstream gradient `seed`.
    ///
    /// `seed` must have exactly the root's shape — that check is the "validate the
    /// gradient shape" requirement of F03.
    pub fn backward_with_grad(&mut self, root: &Var, seed: &Tensor<'_>) -> Result<()> {
        self.check(root, "backward_with_grad")?;
        if !root.requires_grad() {
            return Err(Error::Autograd(format!(
                "backward_with_grad: node {} does not require grad",
                root.node()
            )));
        }
        if seed.shape() != root.shape() {
            return Err(Error::Shape(format!(
                "backward_with_grad: seed shape {} does not match root shape {}",
                seed.shape(),
                root.shape()
            )));
        }
        let data = seed.host_data()?.to_vec();
        let seed = Tensor::from_vec(root.shape().clone(), data)?;
        self.run(root.node(), seed)
    }

    fn run(&mut self, root: NodeId, seed: Tensor<'static>) -> Result<()> {
        if self.backwarded {
            return Err(Error::Autograd(
                "backward: this graph has already been backwarded; retain_graph is not \
                 supported in F03, build a new graph"
                    .to_string(),
            ));
        }
        let order = topo_order(self, root)?;
        for g in self.grads.iter_mut() {
            *g = None;
        }
        self.grads[root] = Some(seed);

        // Reverse post-order: a node is visited only after every consumer of it.
        for &id in order.iter().rev() {
            let g = match self.grads[id].take() {
                Some(t) => t,
                None => continue, // no gradient reached this node
            };
            let (op, parents, saved) = {
                let node = &mut self.nodes[id];
                (node.op, node.parents.clone(), std::mem::replace(&mut node.saved, Saved::None))
            };
            let contribs = vjp(op, &parents, &saved, &g)?;
            for (p, grad) in contribs {
                // A parent that does not require grad receives no gradient buffer.
                if !self.nodes[p].requires_grad {
                    continue;
                }
                let want = self.nodes[p].shape.clone();
                accumulate(&mut self.grads, p, grad, &want)?;
            }
            if op == Op::Leaf {
                // Leaf gradients are the result of the pass: keep them.
                self.grads[id] = Some(g);
            }
            // A non-leaf gradient is an intermediate: it is dropped here.
        }

        // Release the saved operands of every node, including unreachable ones.
        for node in self.nodes.iter_mut() {
            node.saved = Saved::None;
        }
        self.backwarded = true;
        Ok(())
    }
}

/// Iterative post-order walk over the parent edges (no recursion: a long chain cannot
/// overflow the stack). Returns the nodes reachable from `root`, parents before
/// children. A cycle is an [`Error::Autograd`] — a tape built by this module is a DAG
/// by construction, so this can only fire on a corrupted graph.
fn topo_order(graph: &Graph, root: NodeId) -> Result<Vec<NodeId>> {
    if root >= graph.nodes.len() {
        return Err(Error::Autograd(format!(
            "backward: node {root} is not in this graph ({} nodes)",
            graph.nodes.len()
        )));
    }
    let mut state = vec![0u8; graph.nodes.len()]; // 0 = new, 1 = on the stack, 2 = done
    let mut order: Vec<NodeId> = Vec::new();
    let mut stack: Vec<(NodeId, usize)> = vec![(root, 0)];
    state[root] = 1;
    while !stack.is_empty() {
        let top = stack.len() - 1;
        let (id, next) = stack[top];
        let parents_len = graph.nodes[id].parents.len();
        if next < parents_len {
            stack[top].1 = next + 1;
            let p = graph.nodes[id].parents[next];
            if p >= graph.nodes.len() {
                return Err(Error::Autograd(format!(
                    "backward: node {id} has parent {p} outside the graph ({} nodes)",
                    graph.nodes.len()
                )));
            }
            match state[p] {
                0 => {
                    state[p] = 1;
                    stack.push((p, 0));
                }
                1 => {
                    return Err(Error::Autograd(format!(
                        "backward: cycle detected at node {p}"
                    )))
                }
                _ => {}
            }
        } else {
            state[id] = 2;
            order.push(id);
            stack.pop();
        }
    }
    Ok(order)
}

/// Add `grad` into the gradient buffer of node `p`, after checking its shape.
fn accumulate(
    grads: &mut [Option<Tensor<'static>>],
    p: NodeId,
    grad: Tensor<'static>,
    want: &Shape,
) -> Result<()> {
    if grad.shape() != want {
        return Err(Error::Autograd(format!(
            "backward: gradient shape {} does not match the recorded shape {} of node {p}",
            grad.shape(),
            want
        )));
    }
    match grads[p].as_mut() {
        Some(existing) => {
            let dst = existing.host_data_mut()?;
            let src = grad.host_data()?;
            if dst.len() != src.len() {
                return Err(Error::Autograd(format!(
                    "backward: gradient length {} does not match the accumulated length {} at node {p}",
                    src.len(),
                    dst.len()
                )));
            }
            for (d, s) in dst.iter_mut().zip(src) {
                *d += *s;
            }
            Ok(())
        }
        None => {
            grads[p] = Some(grad);
            Ok(())
        }
    }
}

/// One node's vector-Jacobian product: the gradient contributions to its parents.
fn vjp(
    op: Op,
    parents: &[NodeId],
    saved: &Saved,
    g: &Tensor<'static>,
) -> Result<Vec<(NodeId, Tensor<'static>)>> {
    let gd = g.host_data()?;
    let gs = g.shape().clone();
    match op {
        Op::Leaf => Ok(Vec::new()),

        Op::Add => {
            let (a, b) = two_parents(op, parents)?;
            Ok(vec![
                (a, Tensor::from_slice(gs.clone(), gd)?),
                (b, Tensor::from_slice(gs, gd)?),
            ])
        }

        Op::Mul => {
            let (a, b) = two_parents(op, parents)?;
            let (av, bv) = two_saved(op, saved)?;
            let (ad, bd) = (av.host_data()?, bv.host_data()?);
            let da = Tensor::from_slice(av.shape().clone(), &ops::mul_vjp(gd, bd))?;
            let db = Tensor::from_slice(bv.shape().clone(), &ops::mul_vjp(gd, ad))?;
            Ok(vec![(a, da), (b, db)])
        }

        Op::MatMul => {
            let (a, b) = two_parents(op, parents)?;
            let (av, bv) = two_saved(op, saved)?;
            let (m, k) = shape2(av.shape(), op.name(), "left operand")?;
            let (k2, n) = shape2(bv.shape(), op.name(), "right operand")?;
            if k != k2 {
                return Err(Error::Autograd(format!(
                    "backward: matmul saved an inconsistent pair of shapes {} and {}",
                    av.shape(),
                    bv.shape()
                )));
            }
            let (ad, bd) = (av.host_data()?, bv.host_data()?);
            let da = ops::matmul_vjp_a(gd, bd, m, k, n);
            let db = ops::matmul_vjp_b(ad, gd, m, k, n);
            Ok(vec![
                (a, Tensor::from_vec(av.shape().clone(), da)?),
                (b, Tensor::from_vec(bv.shape().clone(), db)?),
            ])
        }

        Op::Sum | Op::Mean => {
            let (a,) = one_parent(op, parents)?;
            let in_shape = saved_shape(op, saved)?;
            let n = in_shape.numel()?;
            let scale = match op {
                // the sum of a zero-element tensor is 0.0 and its gradient is empty
                Op::Sum => gd[0],
                _ => {
                    if n == 0 {
                        return Err(Error::Autograd(
                            "backward: mean of a zero-element tensor has no gradient".to_string(),
                        ));
                    }
                    gd[0] / n as f32
                }
            };
            Ok(vec![(a, Tensor::from_vec(in_shape, ops::fill(scale, n))?)])
        }

        Op::Reshape => {
            let (a,) = one_parent(op, parents)?;
            let in_shape = saved_shape(op, saved)?;
            Ok(vec![(a, Tensor::from_vec(in_shape, gd.to_vec())?)])
        }

        Op::Relu => {
            let (a,) = one_parent(op, parents)?;
            let x = one_saved(op, saved)?;
            let dx = ops::relu_vjp(gd, x.host_data()?);
            Ok(vec![(a, Tensor::from_vec(x.shape().clone(), dx)?)])
        }

        Op::Silu => {
            let (a,) = one_parent(op, parents)?;
            let x = one_saved(op, saved)?;
            let dx = ops::silu_vjp(gd, x.host_data()?);
            Ok(vec![(a, Tensor::from_vec(x.shape().clone(), dx)?)])
        }
    }
}

fn two_parents(op: Op, parents: &[NodeId]) -> Result<(NodeId, NodeId)> {
    match parents {
        [a, b] => Ok((*a, *b)),
        _ => Err(Error::Autograd(format!(
            "backward: {} expects 2 parents, node records {}",
            op.name(),
            parents.len()
        ))),
    }
}

fn one_parent(op: Op, parents: &[NodeId]) -> Result<(NodeId,)> {
    match parents {
        [a] => Ok((*a,)),
        _ => Err(Error::Autograd(format!(
            "backward: {} expects 1 parent, node records {}",
            op.name(),
            parents.len()
        ))),
    }
}

fn two_saved(op: Op, saved: &Saved) -> Result<(&Tensor<'static>, &Tensor<'static>)> {
    match saved {
        Saved::Two(a, b) => Ok((a, b)),
        _ => Err(Error::Autograd(format!(
            "backward: {} has no saved operands (graph already released them)",
            op.name()
        ))),
    }
}

fn one_saved(op: Op, saved: &Saved) -> Result<&Tensor<'static>> {
    match saved {
        Saved::One(x) => Ok(x),
        _ => Err(Error::Autograd(format!(
            "backward: {} has no saved operand (graph already released it)",
            op.name()
        ))),
    }
}

fn saved_shape(op: Op, saved: &Saved) -> Result<Shape> {
    match saved {
        Saved::Shape(s) => Ok(s.clone()),
        _ => Err(Error::Autograd(format!(
            "backward: {} has no saved input shape (graph already released it)",
            op.name()
        ))),
    }
}

fn shape2(shape: &Shape, op: &str, what: &str) -> Result<(usize, usize)> {
    match shape.dims() {
        [m, n] => Ok((*m, *n)),
        _ => Err(Error::Autograd(format!(
            "backward: {op} {what} must be rank 2, saved shape is {shape}"
        ))),
    }
}
