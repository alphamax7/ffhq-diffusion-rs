//! F16 — writing your own model: a decoder block on the framework.
//!
//! ```text
//! cargo run --example decoder_block
//! ```
//!
//! It builds a decoder block out of the public layer set — pre-attention RMSNorm, causal
//! multi-head self-attention with RoPE, a residual add, pre-MLP RMSNorm, a SwiGLU MLP, a
//! down projection and a second residual add — as a `Module` + `Layer`, then runs one
//! training step (forward, loss, backward, AdamW) and reports the parameter names and
//! the shapes.
//!
//! This is the template for a custom model: implement [`Module`] (declare the state and
//! the children in `register`) and [`Layer`] (write `forward_var`), and everything else
//! in the framework — `named_parameters`, `set_mode`, checkpoints, the `Trainer` —
//! works on it without changes.
//!
//! **CPU only** and deterministic: fixed seeds, no GPU, no environment, no global state.

use ffhq_diffusion_rs::autograd::{Graph, Var};
use ffhq_diffusion_rs::core::error::Result;
use ffhq_diffusion_rs::core::shape::Shape;
use ffhq_diffusion_rs::nn::layers::{
    AttentionConfig, Layer, Linear, LinearConfig, MultiHeadAttention, RmsNorm, RmsNormConfig,
    SwiGlu,
};
use ffhq_diffusion_rs::nn::module::{ForwardCtx, Mode, ModeCell};
use ffhq_diffusion_rs::nn::{named_parameters, set_mode, Module, Registrar};
use ffhq_diffusion_rs::optim::{AdamW, AdamWConfig, Gradients};
use ffhq_diffusion_rs::tensor::Tensor;

// =====================================================================================
// the model
// =====================================================================================

/// Pre-norm decoder block: `x + attn(norm(x))`, then `h + down(swiglu(norm(h)))`.
struct DecoderBlock {
    attn_norm: RmsNorm,
    attn: MultiHeadAttention,
    mlp_norm: RmsNorm,
    mlp: SwiGlu,
    down: Linear,
    mode: ModeCell,
}

impl DecoderBlock {
    fn new(d_model: usize, n_heads: usize, d_ff: usize, max_seq: usize, seed: u64) -> Result<Self> {
        Ok(DecoderBlock {
            attn_norm: RmsNorm::new(RmsNormConfig::new(d_model))?,
            attn: MultiHeadAttention::new(AttentionConfig::new(d_model, n_heads, max_seq), seed)?,
            mlp_norm: RmsNorm::new(RmsNormConfig::new(d_model))?,
            mlp: SwiGlu::new(d_model, d_ff, seed.wrapping_add(1))?,
            down: Linear::new(
                LinearConfig { in_features: d_ff, out_features: d_model, bias: false },
                seed.wrapping_add(2),
            )?,
            mode: ModeCell::new(),
        })
    }
}

impl Module for DecoderBlock {
    fn module_type(&self) -> &'static str {
        "DecoderBlock"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    /// Declare the children, in order. The names are local; the framework prefixes the
    /// path of the enclosing module, so `attn.wq.weight` is the full name.
    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("attn_norm", self.attn_norm.as_module())?;
        reg.submodule("attn", self.attn.as_module())?;
        reg.submodule("mlp_norm", self.mlp_norm.as_module())?;
        reg.submodule("mlp", self.mlp.as_module())?;
        reg.submodule("down", self.down.as_module())
    }
}

impl Layer for DecoderBlock {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        // attention half: h = x + attn(rmsnorm(x))
        let h = self.attn_norm.forward_var(ctx, x)?;
        let a = self.attn.forward_var(ctx, &h)?;
        let x_mid = ctx.graph().add(x, &a)?;
        // mlp half: y = h + down(swiglu(rmsnorm(h)))
        let h2 = self.mlp_norm.forward_var(ctx, &x_mid)?;
        let m = self.mlp.forward_var(ctx, &h2)?;
        let d = self.down.forward_var(ctx, &m)?;
        ctx.graph().add(&x_mid, &d)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}

// =====================================================================================
// the program
// =====================================================================================

fn main() -> Result<()> {
    let d_model = 8usize;
    let n_heads = 2usize;
    let d_ff = 12usize;
    let seq = 6usize;
    let seed = 421u64;

    // 1. the model, its parameters and their shapes
    let block = DecoderBlock::new(d_model, n_heads, d_ff, seq, seed)?;
    let params = named_parameters(&block)?;
    println!("{} — {} parameter tensors", block.module_type(), params.len());
    let mut total = 0usize;
    for (name, p) in &params {
        let n = p.numel()?;
        total += n;
        println!("  {name:<16} {:?}  ({n})", p.shape()?.dims());
    }
    println!("  {total} trainable scalars");
    set_mode(&block, Mode::Train)?;

    // 2. a fixed input and a fixed target: [seq, d_model]
    let x_data: Vec<f32> = (0..seq * d_model)
        .map(|i| ((i % 7) as f32 - 3.0) * 0.125)
        .collect();
    let y_data: Vec<f32> = (0..seq * d_model)
        .map(|i| (((i * 3) % 5) as f32 - 2.0) * 0.1)
        .collect();
    let x_shape = Shape::new(vec![seq, d_model]);

    // 3. one training step: forward -> mse loss -> backward -> gradients -> AdamW
    let mut opt = AdamW::new(AdamWConfig::new(0.02))?;
    let mut last_loss = 0.0f32;
    for step in 0..=30usize {
        let mut g = Graph::new();
        let x = g.leaf(Tensor::from_vec(x_shape.clone(), x_data.clone())?, false);
        let out = block.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
        let target = g.leaf(Tensor::from_vec(x_shape.clone(), y_data.clone())?, false);
        let neg = g.mul_scalar(&target, -1.0)?;
        let diff = g.add(&out, &neg)?;
        let sq = g.mul(&diff, &diff)?;
        let loss = g.mean(&sq)?;
        last_loss = loss.host_data()?[0];
        if step % 10 == 0 {
            println!("step {step:>3}  mse {last_loss:.6}  out[0] = {:.6}", out.host_data()?[0]);
        }
        g.backward(&loss)?;
        let grads = Gradients::from_graph(&g, &params)?;
        let report = opt.step(&params, &grads)?;
        if step == 0 {
            println!(
                "  step 0: updated {}, grad_norm {:.4}, applied {}",
                report.updated, report.grad_norm, report.applied
            );
        }
    }
    assert!(last_loss.is_finite(), "the loss must stay finite");

    // 4. eval mode is a mode switch, not a new model
    set_mode(&block, Mode::Eval)?;
    let mut g = Graph::new();
    let x = g.leaf(Tensor::from_vec(x_shape.clone(), x_data.clone())?, false);
    let out = block.forward_var(&mut ForwardCtx::new(&mut g), &x)?;
    println!(
        "eval forward: shape {:?}, first value {:.6}",
        out.shape().dims(),
        out.host_data()?[0]
    );

    // 5. a wrong rank is a shape error, not a panic
    let flat = Tensor::from_vec(Shape::new(vec![seq * d_model]), x_data.clone())?;
    let mut g = Graph::new();
    let v = g.leaf(flat, false);
    match block.forward_var(&mut ForwardCtx::new(&mut g), &v) {
        Ok(_) => println!("rank-1 input accepted (unexpected)"),
        Err(e) => println!("rank-1 input -> {} ({})", e.kind(), e.message()),
    }

    println!("\nok: the decoder block ran forward, backward and an optimizer step on the CPU");
    Ok(())
}
