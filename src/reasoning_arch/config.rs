//! F14 — the architecture configuration, the presets and the resource estimator.
//!
//! Every component of [`super::model::ReasoningNet`] is switchable from one
//! [`ArchConfig`], which is what makes an ablation a change of a field rather than a
//! different program: the baseline and the hybrid candidate are built by the same code
//! from the same configuration type, so a comparison between them holds the data,
//! the seed, the optimiser and the training budget fixed.
//!
//! A config is an ordinary value. It is never learned state, it never appears in
//! `named_state`, and a checkpoint stores it in its `config` section
//! (`ReasoningNet::config_pairs` / [`ArchConfig::from_pairs`]).
//!
//! ## What the estimator is, and what it is not
//!
//! [`ResourceEstimate`] is a *count*, not a benchmark: the parameter count is exact
//! (it comes from the built module's `named_parameters`), while the multiply-accumulate
//! count and the activation bytes are closed-form estimates from the configuration
//! (documented in `docs/REASONING_ARCH_CONTRACT.md` §5). Real step time is *measured*,
//! not estimated — [`super::eval::measure_forward_millis`] times an actual forward pass.

use crate::core::{Error, Result};

use super::encoding::{ANSWER_CLASSES, PAD_CLASS, PROBLEM_VOCAB};

/// A named size preset. A preset is a starting point that is hardware-feasible on a
/// CPU host; it is not a claim about capability.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum Preset {
    /// The smallest configuration that can train end to end in seconds on a CPU host.
    Small,
    /// A larger host configuration (about 10x the parameters of [`Preset::Small`]).
    Medium,
}

impl Preset {
    /// The preset's name, as written in a checkpoint config section.
    pub fn name(self) -> &'static str {
        match self {
            Preset::Small => "small",
            Preset::Medium => "medium",
        }
    }

    /// Parse a preset name.
    pub fn parse(name: &str) -> Result<Preset> {
        match name {
            "small" => Ok(Preset::Small),
            "medium" => Ok(Preset::Medium),
            other => Err(Error::Format(format!("unknown preset `{other}`"))),
        }
    }

    /// Every preset, in increasing size order.
    pub fn all() -> [Preset; 2] {
        [Preset::Small, Preset::Medium]
    }
}

/// The full configuration of one [`super::model::ReasoningNet`].
///
/// The first block is fixed by the encoding (the problem vocabulary, the answer
/// alphabet and its pad class); the rest are the architecture choices the ablations
/// vary.
#[derive(Clone, Debug, PartialEq)]
pub struct ArchConfig {
    /// Problem vocabulary: the 256 byte values of the canonical problem text.
    pub vocab: usize,
    /// Longest problem, in bytes, the encoder accepts.
    pub max_seq: usize,
    /// Model width.
    pub d_model: usize,
    /// Attention heads (must divide `d_model`, and the head width must be even).
    pub n_heads: usize,
    /// Answer slots the structured head predicts (one class per slot).
    pub answer_slots: usize,
    /// Answer classes per slot (the alphabet plus the pad class).
    pub answer_classes: usize,
    /// Attention block over the token sequence (contextual integration).
    pub use_attention: bool,
    /// How many attention blocks are stacked (the **depth** axis of F15's scaling sweep).
    ///
    /// F14 built exactly one block, so `attention_blocks = 1` is the F14 architecture
    /// unchanged: the same seeds, the same parameter names and the same parameter
    /// counts. A depth above 1 stacks further `AttentionBlock`s, each with its own
    /// parameters, in the same residual stream. With `use_attention = false` the field
    /// has no effect and only `1` is accepted.
    pub attention_blocks: usize,
    /// Recurrent latent-state refinement steps (`0` = none, a single feed-forward pass).
    pub recurrence_steps: usize,
    /// Working-memory slots (`0` = no memory).
    pub memory_slots: usize,
    /// One head per domain (true) or one shared head (false).
    pub per_domain_heads: bool,
    /// Confidence threshold for the early-exit policy (`None` = fixed compute).
    pub halt_threshold: Option<f32>,
    /// Initialisation seed: the same config always builds the same model.
    pub seed: u64,
}

impl ArchConfig {
    /// The smallest host-feasible configuration: one attention block, two refinement
    /// steps, four memory slots, per-domain heads, fixed compute.
    pub fn small(seed: u64) -> ArchConfig {
        ArchConfig {
            vocab: PROBLEM_VOCAB,
            max_seq: 24,
            d_model: 24,
            n_heads: 2,
            answer_slots: 6,
            answer_classes: ANSWER_CLASSES,
            use_attention: true,
            attention_blocks: 1,
            recurrence_steps: 2,
            memory_slots: 4,
            per_domain_heads: true,
            halt_threshold: None,
            seed,
        }
    }

    /// A larger host configuration: twice the width, four refinement steps, eight
    /// memory slots.
    pub fn medium(seed: u64) -> ArchConfig {
        ArchConfig {
            vocab: PROBLEM_VOCAB,
            max_seq: 24,
            d_model: 48,
            n_heads: 4,
            answer_slots: 6,
            answer_classes: ANSWER_CLASSES,
            use_attention: true,
            attention_blocks: 1,
            recurrence_steps: 4,
            memory_slots: 8,
            per_domain_heads: true,
            halt_threshold: None,
            seed,
        }
    }

    /// A preset configuration.
    pub fn preset(preset: Preset, seed: u64) -> ArchConfig {
        match preset {
            Preset::Small => ArchConfig::small(seed),
            Preset::Medium => ArchConfig::medium(seed),
        }
    }

    /// The baseline: a single feed-forward encoder with a shared answer head — no
    /// attention block, no recurrence, no memory, no halting. This is the comparison
    /// every added component has to beat at matched compute.
    pub fn baseline(seed: u64) -> ArchConfig {
        let mut cfg = ArchConfig::small(seed);
        cfg.use_attention = false;
        cfg.recurrence_steps = 0;
        cfg.memory_slots = 0;
        cfg.per_domain_heads = false;
        cfg.halt_threshold = None;
        cfg
    }

    /// The hybrid candidate: the same width as the baseline, with attention, recurrent
    /// refinement, working memory and per-domain heads all enabled (fixed compute).
    pub fn hybrid(seed: u64) -> ArchConfig {
        let mut cfg = ArchConfig::small(seed);
        cfg.use_attention = true;
        cfg.recurrence_steps = 2;
        cfg.memory_slots = 4;
        cfg.per_domain_heads = true;
        cfg.halt_threshold = None;
        cfg
    }

    /// Reject a configuration the model cannot be built from.
    ///
    /// Checked here, once, so a model constructor and a training task can trust a
    /// validated config instead of repeating the checks.
    pub fn validate(&self) -> Result<()> {
        if self.vocab != PROBLEM_VOCAB {
            return Err(Error::Shape(format!(
                "ArchConfig: the problem vocabulary is the {PROBLEM_VOCAB} byte values, got {}",
                self.vocab
            )));
        }
        if self.answer_classes != ANSWER_CLASSES {
            return Err(Error::Shape(format!(
                "ArchConfig: the answer alphabet has {ANSWER_CLASSES} classes, got {}",
                self.answer_classes
            )));
        }
        if PAD_CLASS + 1 != ANSWER_CLASSES {
            return Err(Error::State(
                "ArchConfig: the pad class must be the last answer class".to_string(),
            ));
        }
        if self.max_seq == 0 {
            return Err(Error::Shape("ArchConfig: max_seq must be >= 1".to_string()));
        }
        if self.d_model == 0 {
            return Err(Error::Shape("ArchConfig: d_model must be >= 1".to_string()));
        }
        if self.n_heads == 0 || self.d_model % self.n_heads != 0 {
            return Err(Error::Shape(format!(
                "ArchConfig: d_model {} must be divisible by n_heads {}",
                self.d_model, self.n_heads
            )));
        }
        if self.attention_blocks == 0 {
            return Err(Error::Shape(
                "ArchConfig: attention_blocks must be >= 1".to_string(),
            ));
        }
        if !self.use_attention && self.attention_blocks != 1 {
            return Err(Error::Shape(format!(
                "ArchConfig: attention_blocks {} needs use_attention (otherwise the depth \
                 would be silently ignored)",
                self.attention_blocks
            )));
        }
        if self.use_attention && (self.d_model / self.n_heads) % 2 != 0 {
            return Err(Error::Shape(format!(
                "ArchConfig: the attention head width {} must be even (RoPE rotates pairs)",
                self.d_model / self.n_heads
            )));
        }
        if self.answer_slots == 0 {
            return Err(Error::Shape("ArchConfig: answer_slots must be >= 1".to_string()));
        }
        if self.memory_slots > 0 && self.recurrence_steps == 0 {
            return Err(Error::Shape(
                "ArchConfig: working memory is read and written inside a refinement step, \
                 so memory_slots > 0 needs recurrence_steps >= 1"
                    .to_string(),
            ));
        }
        if let Some(t) = self.halt_threshold {
            if !t.is_finite() || t <= 0.0 || t > 1.0 {
                return Err(Error::Shape(format!(
                    "ArchConfig: the halt threshold {t} must be in (0, 1]"
                )));
            }
            if self.recurrence_steps == 0 {
                return Err(Error::Shape(
                    "ArchConfig: an early-exit threshold needs recurrence_steps >= 1".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// The config as ordered `key=value` pairs for a checkpoint's `config` section.
    pub fn to_pairs(&self) -> Vec<(String, String)> {
        let halt = match self.halt_threshold {
            Some(t) => format!("{t}"),
            None => "none".to_string(),
        };
        vec![
            ("arch".to_string(), "ReasoningNet".to_string()),
            ("vocab".to_string(), self.vocab.to_string()),
            ("max_seq".to_string(), self.max_seq.to_string()),
            ("d_model".to_string(), self.d_model.to_string()),
            ("n_heads".to_string(), self.n_heads.to_string()),
            ("answer_slots".to_string(), self.answer_slots.to_string()),
            ("answer_classes".to_string(), self.answer_classes.to_string()),
            ("use_attention".to_string(), self.use_attention.to_string()),
            ("attention_blocks".to_string(), self.attention_blocks.to_string()),
            ("recurrence_steps".to_string(), self.recurrence_steps.to_string()),
            ("memory_slots".to_string(), self.memory_slots.to_string()),
            ("per_domain_heads".to_string(), self.per_domain_heads.to_string()),
            ("halt_threshold".to_string(), halt),
            ("seed".to_string(), self.seed.to_string()),
        ]
    }

    /// Rebuild a config from a checkpoint's `config` section. A missing or malformed
    /// entry is [`Error::Format`]; the result is validated.
    pub fn from_pairs(pairs: &[(String, String)]) -> Result<ArchConfig> {
        fn get<'a>(pairs: &'a [(String, String)], key: &str) -> Result<&'a str> {
            pairs
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .ok_or_else(|| Error::Format(format!("missing config key `{key}`")))
        }
        fn num(pairs: &[(String, String)], key: &str) -> Result<usize> {
            let v = get(pairs, key)?;
            v.parse::<usize>()
                .map_err(|_| Error::Format(format!("config `{key}` is not a number: `{v}`")))
        }
        fn flag(pairs: &[(String, String)], key: &str) -> Result<bool> {
            match get(pairs, key)? {
                "true" => Ok(true),
                "false" => Ok(false),
                other => Err(Error::Format(format!(
                    "config `{key}` is not a boolean: `{other}`"
                ))),
            }
        }
        let halt = match get(pairs, "halt_threshold")? {
            "none" => None,
            v => Some(v.parse::<f32>().map_err(|_| {
                Error::Format(format!("config `halt_threshold` is not a number: `{v}`"))
            })?),
        };
        let cfg = ArchConfig {
            vocab: num(pairs, "vocab")?,
            max_seq: num(pairs, "max_seq")?,
            d_model: num(pairs, "d_model")?,
            n_heads: num(pairs, "n_heads")?,
            answer_slots: num(pairs, "answer_slots")?,
            answer_classes: num(pairs, "answer_classes")?,
            use_attention: flag(pairs, "use_attention")?,
            attention_blocks: num(pairs, "attention_blocks")?,
            recurrence_steps: num(pairs, "recurrence_steps")?,
            memory_slots: num(pairs, "memory_slots")?,
            per_domain_heads: flag(pairs, "per_domain_heads")?,
            halt_threshold: halt,
            seed: get(pairs, "seed")?
                .parse::<u64>()
                .map_err(|_| Error::Format("config `seed` is not a number".to_string()))?,
        };
        cfg.validate()?;
        Ok(cfg)
    }
}

/// The estimated resources of one configuration.
///
/// `params` is exact (counted from the built module); `macs_per_example` and
/// `activation_bytes_per_example` are closed-form estimates from the config — see
/// `docs/REASONING_ARCH_CONTRACT.md` §5 for the formulas and their limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResourceEstimate {
    /// Trainable scalars.
    pub params: usize,
    /// Multiply-accumulate operations of one forward pass at `seq_len`.
    pub macs_per_example: u64,
    /// Estimated peak activation bytes of one forward pass at `seq_len`.
    pub activation_bytes_per_example: u64,
    /// The sequence length the two estimates assume.
    pub seq_len: usize,
}

/// The closed-form multiply-accumulate estimate of one forward pass.
///
/// Deliberately simple and documented: embedding lookup `L·d`, attention projections
/// `4·L·d²`, attention scores/values `2·L²·d`, each refinement step `4·d²`, each
/// working-memory read/write `slots·d² + 2·d² + 3·slots·d`, pooling `L·d` and the head
/// `d·slots·classes`. No attention block contributes nothing, no step contributes
/// nothing, no memory contributes nothing.
pub fn estimate_macs(cfg: &ArchConfig, seq_len: usize) -> u64 {
    let l = seq_len as u64;
    let d = cfg.d_model as u64;
    let slots = cfg.memory_slots as u64;
    let steps = cfg.recurrence_steps as u64;
    let mut m = l * d; // embedding lookup
    if cfg.use_attention {
        // every stacked attention block costs its own projections and scores
        m += cfg.attention_blocks as u64 * (4 * l * d * d + 2 * l * l * d);
    }
    m += l * d; // mean pooling
    m += steps * 4 * d * d;
    if slots > 0 {
        m += steps * (slots * d * d + 2 * d * d + 3 * slots * d);
    }
    let heads = if cfg.per_domain_heads { 2 } else { 1 };
    m += d * (cfg.answer_slots as u64) * (cfg.answer_classes as u64);
    // one head is used per example; the per-domain variant does not run both
    let _ = heads;
    m
}

/// The closed-form peak-activation estimate of one forward pass: the token sequence
/// (`L·d`), the attention score block (`L²`) and the working memory (`slots·d`), times
/// the f32 size, times the 4 graph buffers the tape keeps (value, saved operand, VJP
/// input, output) — a factor of 4, stated so it can be checked.
pub fn estimate_activation_bytes(cfg: &ArchConfig, seq_len: usize) -> u64 {
    let l = seq_len as u64;
    let d = cfg.d_model as u64;
    let slots = cfg.memory_slots as u64;
    let mut floats = l * d + slots * d + 1;
    if cfg.use_attention {
        // one L x L score block per stacked attention block (the L x d stream is counted
        // once, above); `attention_blocks = 1` is F14's formula unchanged
        floats += cfg.attention_blocks as u64 * l * l;
    }
    if cfg.recurrence_steps > 0 {
        floats += cfg.recurrence_steps as u64 * (2 * d + 1);
    }
    floats * 4 * 4
}

/// Estimate the resources of `cfg` at `seq_len`.
pub fn estimate(cfg: &ArchConfig, seq_len: usize) -> Result<ResourceEstimate> {
    cfg.validate()?;
    if seq_len == 0 || seq_len > cfg.max_seq {
        return Err(Error::Shape(format!(
            "estimate: seq_len {seq_len} is outside 1..={}",
            cfg.max_seq
        )));
    }
    // The exact parameter count comes from the built module, so the estimator cannot
    // drift from the model it describes.
    let model = super::model::ReasoningNet::new(cfg.clone())?;
    let params = model.n_params()?;
    Ok(ResourceEstimate {
        params,
        macs_per_example: estimate_macs(cfg, seq_len),
        activation_bytes_per_example: estimate_activation_bytes(cfg, seq_len),
        seq_len,
    })
}
