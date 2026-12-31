//! An exponential moving average of the parameters (F07).
//!
//! The update is the legacy one (`ptx/ema.ptx`, `kernels::ema_update`):
//!
//! ```text
//! shadow ← decay · shadow + (1 − decay) · param
//! ```
//!
//! with one shadow vector per parameter, keyed by the same stable name the optimizer
//! uses. A parameter seen for the first time is copied into its shadow (a shadow of
//! zeros would drag the average towards zero, which is not what an EMA of a trained
//! weight means).
//!
//! The shadow is host memory here. The legacy device path (`kernels::ema_update_raw`,
//! the fused `adamw_ema_multi_raw` launch used by `src/bin/train.rs`) is untouched.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::nn::Parameter;

/// One shadow vector.
#[derive(Clone, Debug, PartialEq)]
pub struct EmaSlot {
    /// The parameter name.
    pub name: String,
    /// The shape of the averaged parameter.
    pub shape: Shape,
    /// The averaged values.
    pub data: Vec<f32>,
}

/// The exponential moving average of a parameter list.
pub struct Ema {
    decay: f32,
    slots: Vec<EmaSlot>,
}

impl Ema {
    /// An EMA with `decay` in `[0, 1]` (`Error::Other` otherwise).
    pub fn new(decay: f32) -> Result<Ema> {
        if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
            return Err(Error::Other(format!("Ema: decay must be in [0, 1], got {decay}")));
        }
        Ok(Ema { decay, slots: Vec::new() })
    }

    /// The decay factor.
    pub fn decay(&self) -> f32 {
        self.decay
    }

    /// Change the decay factor (`Error::Other` outside `[0, 1]`).
    pub fn set_decay(&mut self, decay: f32) -> Result<()> {
        if !decay.is_finite() || !(0.0..=1.0).contains(&decay) {
            return Err(Error::Other(format!("Ema: decay must be in [0, 1], got {decay}")));
        }
        self.decay = decay;
        Ok(())
    }

    /// Fold `params` into the shadow. Returns the number of parameters folded.
    ///
    /// A parameter that has no slot yet gets a copy of its current value. A parameter
    /// whose shape disagrees with its slot is an [`Error::Shape`].
    pub fn update(&mut self, params: &[(String, Parameter)]) -> Result<usize> {
        let mut n = 0usize;
        for (name, param) in params {
            let shape = param.shape()?;
            let data = param.data()?;
            match self.slots.iter_mut().find(|s| s.name == *name) {
                Some(slot) => {
                    if slot.shape != shape {
                        return Err(Error::Shape(format!(
                            "Ema::update: slot `{name}` has shape {} but the parameter is {shape}",
                            slot.shape
                        )));
                    }
                    for (s, v) in slot.data.iter_mut().zip(data.iter()) {
                        *s = self.decay * *s + (1.0 - self.decay) * *v;
                    }
                }
                None => self.slots.push(EmaSlot {
                    name: name.clone(),
                    shape,
                    data,
                }),
            }
            n += 1;
        }
        Ok(n)
    }

    /// The shadow of `name`, when it exists.
    pub fn shadow(&self, name: &str) -> Option<&[f32]> {
        self.slots.iter().find(|s| s.name == name).map(|s| s.data.as_slice())
    }

    /// Every slot.
    pub fn slots(&self) -> &[EmaSlot] {
        &self.slots
    }

    /// Copy every shadow back into its parameter (the usual "evaluate the EMA weights").
    ///
    /// A parameter with no shadow is skipped; a shape mismatch is an [`Error::Shape`].
    pub fn copy_into(&self, params: &[(String, Parameter)]) -> Result<usize> {
        let mut n = 0usize;
        for (name, param) in params {
            let slot = match self.slots.iter().find(|s| s.name == *name) {
                Some(s) => s,
                None => continue,
            };
            if slot.shape != param.shape()? {
                return Err(Error::Shape(format!(
                    "Ema::copy_into: slot `{name}` has shape {} but the parameter is {}",
                    slot.shape,
                    param.shape()?
                )));
            }
            param.copy_from_slice(&slot.data)?;
            n += 1;
        }
        Ok(n)
    }
}
