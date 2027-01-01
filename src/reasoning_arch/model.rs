//! F14 — [`ReasoningNet`]: the modular multi-domain reasoning architecture.
//!
//! One model type, built from a [`ArchConfig`](super::config::ArchConfig). Every
//! component the task asks for is a module of the F04 `Module` trait that can be
//! switched off in the configuration, so the baseline and the hybrid candidate are the
//! same code:
//!
//! | component | module | what it does |
//! | --- | --- | --- |
//! | token encoder | `embed`, `pos` | byte embedding + learned position embedding of the canonical problem text |
//! | attention | `attn` ([`AttentionBlock`]) | causal multi-head self-attention + LayerNorm + projection, residual |
//! | recurrence | `cell` ([`RecurrentCell`]) | `h ← h + W2·silu(W1·h + b1)` applied `recurrence_steps` times |
//! | working memory | `memory` ([`WorkingMemory`]) | `memory_slots × d` state with an explicit read (attention over slots) and write (gated outer-product update) inside every refinement step |
//! | halting | `ArchConfig::halt_threshold` | confidence-based early exit inside the refinement loop (inference only) |
//! | answer head | `head` ([`AnswerHead`]) | structured decoder: `answer_slots × answer_classes` logits, shared or one per domain |
//!
//! ## Shapes
//!
//! * problem tokens: `[L]`, `1 <= L <= max_seq`;
//! * embedding: `[L, d_model]`; attention: `[L, d_model]`;
//! * pooled state `h`: `[1, d_model]` (the mean over the `L` positions);
//! * refinement: `[1, d_model]` → `[1, d_model]`;
//! * working memory: `[memory_slots, d_model]`, read → `[1, d_model]`;
//! * head: `[1, d_model]` → `[answer_slots, answer_classes]`.
//!
//! Every shape the model cannot accept is an [`Error::Shape`], never a panic.
//!
//! ## What this model is not
//!
//! * **not a general reasoning system.** It is a small supervised classifier over a
//!   fixed-width answer alphabet, trained on oracle-verified records from F13. Nothing
//!   here claims general intelligence, chain-of-thought, or any ability the ablations
//!   do not measure.
//! * **not a device model.** Every parameter is a host tensor (F04) and every layer is
//!   host-only (F06); there is no CUDA path and no GPU claim.
//! * **no data for seven of the nine domains.** Only `arithmetic` and `algebra` have an
//!   F13 generator and oracle, so a per-domain head exists only for those two; any
//!   other domain is an [`Error::State`].
//!
//! The contract is `docs/REASONING_ARCH_CONTRACT.md`.

use crate::autograd::Var;
use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::layers::{Layer, LayerNorm, Linear, LinearConfig, MultiHeadAttention, AttentionConfig};
use crate::nn::module::{ForwardCtx, ModeCell, Module, Registrar};
use crate::nn::{Embedding, EmbeddingConfig, Parameter};
use crate::reasoning::schema::Domain;
use crate::tensor::Tensor;

use super::config::ArchConfig;
use super::encoding::EncodedProblem;

/// The domains that have an F13 generator, an oracle and therefore a head, in head
/// order. The other seven domains have no verified data and no head.
pub const HEAD_DOMAINS: [Domain; 2] = [Domain::Arithmetic, Domain::Algebra];

/// The head index of a domain, or [`Error::State`] when the domain has no head.
pub fn head_index(domain: Domain) -> Result<usize> {
    match HEAD_DOMAINS.iter().position(|d| *d == domain) {
        Some(i) => Ok(i),
        None => Err(Error::State(format!(
            "no answer head for domain `{}`: F13 has no verified data for it",
            domain.name()
        ))),
    }
}

/// The causal attention block: `x + proj(layernorm(attention(x)))`.
pub struct AttentionBlock {
    attn: MultiHeadAttention,
    norm: LayerNorm,
    proj: Linear,
    mode: ModeCell,
}

impl AttentionBlock {
    fn new(cfg: &ArchConfig, seed: u64) -> Result<AttentionBlock> {
        let attn = MultiHeadAttention::new(
            AttentionConfig::new(cfg.d_model, cfg.n_heads, cfg.max_seq),
            seed,
        )?;
        let norm = LayerNorm::new(crate::nn::layers::LayerNormConfig::new(cfg.d_model))?;
        let proj = Linear::new(LinearConfig::new(cfg.d_model, cfg.d_model), seed.wrapping_add(1))?;
        Ok(AttentionBlock { attn, norm, proj, mode: ModeCell::new() })
    }
}

impl std::fmt::Debug for AttentionBlock {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AttentionBlock").field("attn", &self.attn).finish()
    }
}

impl Module for AttentionBlock {
    fn module_type(&self) -> &'static str {
        "AttentionBlock"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("attn", &self.attn)?;
        reg.submodule("norm", &self.norm)?;
        reg.submodule("proj", &self.proj)
    }
}

impl Layer for AttentionBlock {
    fn forward_var(&self, ctx: &mut ForwardCtx<'_>, x: &Var) -> Result<Var> {
        let a = self.attn.forward_var(ctx, x)?;
        let n = self.norm.forward_var(ctx, &a)?;
        let p = self.proj.forward_var(ctx, &n)?;
        ctx.graph().add(x, &p)
    }

    fn as_module(&self) -> &dyn Module {
        self
    }
}

/// The recurrent refinement cell: `h ← h + W2·silu(W1·h + b1)`.
pub struct RecurrentCell {
    w1: Linear,
    w2: Linear,
    mode: ModeCell,
}

impl RecurrentCell {
    fn new(cfg: &ArchConfig, seed: u64) -> Result<RecurrentCell> {
        let w1 = Linear::new(LinearConfig::new(cfg.d_model, cfg.d_model), seed)?;
        let w2 = Linear::new(LinearConfig::new(cfg.d_model, cfg.d_model), seed.wrapping_add(1))?;
        Ok(RecurrentCell { w1, w2, mode: ModeCell::new() })
    }
}

impl std::fmt::Debug for RecurrentCell {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RecurrentCell").finish()
    }
}

impl Module for RecurrentCell {
    fn module_type(&self) -> &'static str {
        "RecurrentCell"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("w1", &self.w1)?;
        reg.submodule("w2", &self.w2)
    }
}

impl RecurrentCell {
    /// One refinement step: `h' = h + W2·silu(W1·h + b1)`.
    fn refine(&self, ctx: &mut ForwardCtx<'_>, h: &Var) -> Result<Var> {
        let a = self.w1.forward_var(ctx, h)?;
        let s = ctx.graph().silu(&a)?;
        let b = self.w2.forward_var(ctx, &s)?;
        ctx.graph().add(h, &b)
    }
}

/// The working memory: a `[memory_slots, d_model]` state with an explicit read and an
/// explicit write.
///
/// * **read** — keys `K = M·Wk`, scores `h·Kᵀ/√d`, weights `α = softmax(scores)` over
///   the slots, read vector `r = α·M`;
/// * **write** — candidate `u = h·Wv`, gate `g = silu(h·Wg)`, update
///   `M ← M + αᵀ ⊗ (g ⊙ u)` (the read weights decide which slots are written).
///
/// The memory state is a *value inside one forward pass* (starting from the trainable
/// `slots` parameter), never a mutated parameter, so two forward passes cannot see each
/// other and the autograd tape is the only place the intermediate lives.
pub struct WorkingMemory {
    slots: Parameter,
    wk: Linear,
    wv: Linear,
    wg: Linear,
    mode: ModeCell,
}

impl WorkingMemory {
    fn new(cfg: &ArchConfig, seed: u64) -> Result<WorkingMemory> {
        if cfg.memory_slots == 0 {
            return Err(Error::Shape(
                "WorkingMemory: memory_slots must be >= 1".to_string(),
            ));
        }
        // The initial memory is small and deterministic: uniform in [-0.02, 0.02).
        let n = cfg.memory_slots * cfg.d_model;
        let mut state = seed.wrapping_mul(2) | 1;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let bits = (state >> 33) as u32;
            let u = (bits as f32 / 2147483648.0) * 2.0 - 1.0;
            data.push(u * 0.02);
        }
        let slots = Parameter::new(Tensor::from_vec(
            Shape::new(vec![cfg.memory_slots, cfg.d_model]),
            data,
        )?)?;
        let lin = LinearConfig::new(cfg.d_model, cfg.d_model);
        let wk = Linear::new(lin, seed.wrapping_add(1))?;
        let wv = Linear::new(lin, seed.wrapping_add(2))?;
        let wg = Linear::new(lin, seed.wrapping_add(3))?;
        Ok(WorkingMemory { slots, wk, wv, wg, mode: ModeCell::new() })
    }

    /// The initial memory state of a forward pass, as a graph leaf.
    fn initial(&self, ctx: &mut ForwardCtx<'_>) -> Result<Var> {
        self.slots.as_graph_leaf(ctx.graph())
    }

    /// One step: read from the current memory, then write the new state.
    ///
    /// Returns `(h + read, new_memory)`.
    fn step(&self, ctx: &mut ForwardCtx<'_>, m: &Var, h: &Var) -> Result<(Var, Var)> {
        let slots = m.shape().dims().first().copied().unwrap_or(0);
        let d = h.shape().dims().last().copied().unwrap_or(0);
        if slots == 0 || d == 0 {
            return Err(Error::Shape(
                "WorkingMemory: the memory or the state has an empty axis".to_string(),
            ));
        }
        // read
        let keys = self.wk.forward_var(ctx, m)?; // [slots, d]
        let kt = ctx.graph().permute(&keys, &[1, 0])?; // [d, slots]
        let scores = ctx.graph().matmul(h, &kt)?; // [1, slots]
        let scale = 1.0f32 / (d as f32).sqrt();
        let scores = ctx.graph().mul_scalar(&scores, scale)?;
        let alpha = ctx.graph().softmax(&scores)?; // [1, slots]
        let read = ctx.graph().matmul(&alpha, m)?; // [1, d]
        let h_new = ctx.graph().add(h, &read)?;
        // write
        let u = self.wv.forward_var(ctx, &h_new)?; // [1, d]
        let g = self.wg.forward_var(ctx, &h_new)?;
        let g = ctx.graph().silu(&g)?; // [1, d]
        let gu = ctx.graph().mul(&g, &u)?; // [1, d]
        let alpha_t = ctx.graph().reshape(&alpha, Shape::new(vec![slots, 1]))?; // [slots, 1]
        let update = ctx.graph().matmul(&alpha_t, &gu)?; // [slots, d]
        let m_new = ctx.graph().add(m, &update)?;
        Ok((h_new, m_new))
    }
}

impl std::fmt::Debug for WorkingMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkingMemory").finish()
    }
}

impl Module for WorkingMemory {
    fn module_type(&self) -> &'static str {
        "WorkingMemory"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.parameter("slots", &self.slots)?;
        reg.submodule("wk", &self.wk)?;
        reg.submodule("wv", &self.wv)?;
        reg.submodule("wg", &self.wg)
    }
}

/// The structured answer head: `[1, d] → [answer_slots, answer_classes]` logits.
///
/// `per_domain_heads = false` is one shared decoder; `true` is one decoder per domain
/// (`HEAD_DOMAINS` order), selected by the example's domain. Both interfaces are the
/// same: [`AnswerHead::logits`] takes the domain and returns the logits.
pub struct AnswerHead {
    shared: Option<Linear>,
    per_domain: Vec<Linear>,
    answer_slots: usize,
    answer_classes: usize,
    mode: ModeCell,
}

impl AnswerHead {
    fn new(cfg: &ArchConfig, seed: u64) -> Result<AnswerHead> {
        let out = cfg.answer_slots * cfg.answer_classes;
        let lin = LinearConfig::new(cfg.d_model, out);
        let mut per_domain = Vec::new();
        let shared = if cfg.per_domain_heads {
            for (i, _) in HEAD_DOMAINS.iter().enumerate() {
                per_domain.push(Linear::new(lin, seed.wrapping_add(i as u64))?);
            }
            None
        } else {
            Some(Linear::new(lin, seed)?)
        };
        Ok(AnswerHead {
            shared,
            per_domain,
            answer_slots: cfg.answer_slots,
            answer_classes: cfg.answer_classes,
            mode: ModeCell::new(),
        })
    }

    /// The logits for a pooled state `h: [1, d]` in `domain`.
    pub fn logits(&self, ctx: &mut ForwardCtx<'_>, h: &Var, domain: Domain) -> Result<Var> {
        let layer = match &self.shared {
            Some(l) => l,
            None => {
                let i = head_index(domain)?;
                self.per_domain.get(i).ok_or_else(|| {
                    Error::State(format!("AnswerHead: no head at index {i}"))
                })?
            }
        };
        let flat = layer.forward_var(ctx, h)?; // [1, slots*classes]
        ctx.graph()
            .reshape(&flat, Shape::new(vec![self.answer_slots, self.answer_classes]))
    }
}

impl std::fmt::Debug for AnswerHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnswerHead")
            .field("shared", &self.shared.is_some())
            .field("per_domain", &self.per_domain.len())
            .finish()
    }
}

impl Module for AnswerHead {
    fn module_type(&self) -> &'static str {
        "AnswerHead"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        match &self.shared {
            Some(l) => reg.submodule("shared", l),
            None => {
                for (i, l) in self.per_domain.iter().enumerate() {
                    reg.submodule(&format!("domain_{i}"), l)?;
                }
                Ok(())
            }
        }
    }
}

/// The output of one forward pass.
pub struct ModelOutput {
    /// `[answer_slots, answer_classes]` logits.
    pub logits: Var,
    /// How many refinement steps the pass actually used (`0` when there is no
    /// recurrence; fewer than `recurrence_steps` when the early exit fired).
    pub steps_used: usize,
}

/// The modular reasoning model.
pub struct ReasoningNet {
    cfg: ArchConfig,
    embed: Embedding,
    pos: Embedding,
    attn: Vec<AttentionBlock>,
    cell: Option<RecurrentCell>,
    memory: Option<WorkingMemory>,
    head: AnswerHead,
    mode: ModeCell,
}

impl ReasoningNet {
    /// Build the model from `cfg` with deterministic initialisation.
    pub fn new(cfg: ArchConfig) -> Result<ReasoningNet> {
        cfg.validate()?;
        let seed = cfg.seed;
        let embed = Embedding::new(EmbeddingConfig::new(cfg.vocab, cfg.d_model), seed)?;
        let pos = Embedding::new(
            EmbeddingConfig::new(cfg.max_seq, cfg.d_model),
            seed.wrapping_add(0x100),
        )?;
        // Block `i` keeps the F14 seed of block 0 when i == 0, so `attention_blocks = 1`
        // builds exactly the F14 model (same weights, same parameter names).
        let mut attn: Vec<AttentionBlock> = Vec::new();
        if cfg.use_attention {
            for i in 0..cfg.attention_blocks {
                attn.push(AttentionBlock::new(
                    &cfg,
                    seed.wrapping_add(0x200).wrapping_add((i as u64).wrapping_mul(0x40_0000)),
                )?);
            }
        }
        let cell = if cfg.recurrence_steps > 0 {
            Some(RecurrentCell::new(&cfg, seed.wrapping_add(0x300))?)
        } else {
            None
        };
        let memory = if cfg.memory_slots > 0 {
            Some(WorkingMemory::new(&cfg, seed.wrapping_add(0x400))?)
        } else {
            None
        };
        let head = AnswerHead::new(&cfg, seed.wrapping_add(0x500))?;
        Ok(ReasoningNet { cfg, embed, pos, attn, cell, memory, head, mode: ModeCell::new() })
    }

    /// The configuration the model was built from.
    pub fn config(&self) -> &ArchConfig {
        &self.cfg
    }

    /// The configuration as checkpoint `config` pairs.
    pub fn config_pairs(&self) -> Vec<(String, String)> {
        self.cfg.to_pairs()
    }

    /// Number of trainable scalars.
    pub fn n_params(&self) -> Result<usize> {
        let mut n = 0usize;
        for (_, p) in crate::nn::named_parameters(self)? {
            n = n
                .checked_add(p.numel()?)
                .ok_or_else(|| Error::Shape("ReasoningNet: parameter count overflow".to_string()))?;
        }
        Ok(n)
    }

    /// The token embedding table (`[vocab, d]`).
    pub fn embed(&self) -> &Embedding {
        &self.embed
    }

    /// Run the model on one encoded problem, recording into `ctx.graph()`.
    ///
    /// The early-exit policy of the configuration is applied here: with
    /// `halt_threshold = Some(t)` the refinement loop stops after the first step whose
    /// minimum per-slot softmax confidence is `>= t`, and `steps_used` reports the
    /// compute actually spent.
    pub fn forward_problem(
        &self,
        ctx: &mut ForwardCtx<'_>,
        problem: &EncodedProblem,
    ) -> Result<ModelOutput> {
        let l = problem.tokens.len();
        if l == 0 || l > self.cfg.max_seq {
            return Err(Error::Shape(format!(
                "ReasoningNet: the problem has {l} tokens, the model accepts 1..={}",
                self.cfg.max_seq
            )));
        }
        let x = self.embed.forward_tokens(ctx, &problem.tokens)?; // [L, d]
        let positions: Vec<usize> = (0..l).collect();
        let pos = self.pos.forward_tokens(ctx, &positions)?; // [L, d]
        let x = ctx.graph().add(&x, &pos)?;
        let mut x = x;
        for a in &self.attn {
            x = a.forward_var(ctx, &x)?;
        }
        // Pool over the L positions: the mean over all positions plus the last position
        // ([1, L] @ [L, d] = [1, d], and a gather of row L-1). Both are rank-2 and the
        // addition is elementwise, so no broadcasting is needed.
        let weights = Tensor::from_vec(Shape::new(vec![1, l]), vec![1.0f32 / l as f32; l])?;
        let w = ctx.graph().leaf(weights, false);
        let mean = ctx.graph().matmul(&w, &x)?;
        let last = ctx.graph().gather(&x, &[l - 1])?;
        let mut h = ctx.graph().add(&mean, &last)?;
        let mut memory = match &self.memory {
            Some(m) => Some(m.initial(ctx)?),
            None => None,
        };
        let mut steps_used = 0usize;
        let mut logits: Option<Var> = None;
        if self.cfg.recurrence_steps > 0 {
            for _ in 0..self.cfg.recurrence_steps {
                if let Some(cell) = &self.cell {
                    h = cell.refine(ctx, &h)?;
                }
                if let (Some(mem), Some(m)) = (&self.memory, memory.as_ref()) {
                    let (h_new, m_new) = mem.step(ctx, m, &h)?;
                    h = h_new;
                    memory = Some(m_new);
                }
                steps_used += 1;
                if let Some(threshold) = self.cfg.halt_threshold {
                    let lg = self.head.logits(ctx, &h, problem.domain)?;
                    if confidence(&lg)? >= threshold {
                        logits = Some(lg);
                        break;
                    }
                }
            }
        }
        let logits = match logits {
            Some(lg) => lg,
            None => self.head.logits(ctx, &h, problem.domain)?,
        };
        Ok(ModelOutput { logits, steps_used })
    }
}

/// The minimum over the answer slots of the largest softmax probability.
///
/// This is the confidence the early-exit policy compares with the threshold: the pass
/// stops only when **every** slot is confident.
pub fn confidence(logits: &Var) -> Result<f32> {
    let dims = logits.shape().dims().to_vec();
    if dims.len() != 2 {
        return Err(Error::Shape(format!(
            "confidence: expected rank-2 logits [slots, classes], got {dims:?}"
        )));
    }
    let (slots, classes) = (dims[0], dims[1]);
    if slots == 0 || classes == 0 {
        return Err(Error::Shape(
            "confidence: the logits have an empty axis".to_string(),
        ));
    }
    let data = logits.host_data()?;
    let mut min_conf = f32::INFINITY;
    for s in 0..slots {
        let row = &data[s * classes..(s + 1) * classes];
        let mut max = f32::NEG_INFINITY;
        for &v in row {
            if v > max {
                max = v;
            }
        }
        let mut sum = 0f32;
        for &v in row {
            sum += (v - max).exp();
        }
        let p = 1.0 / sum;
        if p < min_conf {
            min_conf = p;
        }
    }
    Ok(min_conf)
}

impl std::fmt::Debug for ReasoningNet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReasoningNet")
            .field("d_model", &self.cfg.d_model)
            .field("attention", &self.attn.len())
            .field("recurrence_steps", &self.cfg.recurrence_steps)
            .field("memory_slots", &self.cfg.memory_slots)
            .field("per_domain_heads", &self.cfg.per_domain_heads)
            .finish()
    }
}

impl Module for ReasoningNet {
    fn module_type(&self) -> &'static str {
        "ReasoningNet"
    }

    fn mode_cell(&self) -> &ModeCell {
        &self.mode
    }

    fn register<'a>(&'a self, reg: &mut Registrar<'a>) -> Result<()> {
        reg.submodule("embed", &self.embed)?;
        reg.submodule("pos", &self.pos)?;
        if self.attn.len() == 1 {
            // one block keeps the F14 parameter name `attn.*`
            reg.submodule("attn", &self.attn[0])?;
        } else {
            // a stack is `attn_0`, `attn_1`, ...
            for (i, a) in self.attn.iter().enumerate() {
                reg.submodule(&format!("attn_{i}"), a)?;
            }
        }
        if let Some(c) = &self.cell {
            reg.submodule("cell", c)?;
        }
        if let Some(m) = &self.memory {
            reg.submodule("memory", m)?;
        }
        reg.submodule("head", &self.head)
    }
}
