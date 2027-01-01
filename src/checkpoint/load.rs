//! Loading a state dict into a module: an explicit device map, strict or partial.
//!
//! * **Strict** ([`load_state_dict`] with [`LoadOptions::strict`], the default) requires
//!   the checkpoint and the module to name exactly the same tensors: a key the module has
//!   and the checkpoint does not, or the other way round, is an error and nothing is
//!   written.
//! * **Partial** ([`load_state_dict_partial`]) is the only way to load a subset. It
//!   writes every key both sides share and returns a [`LoadReport`] naming what was
//!   loaded, what the module has but the checkpoint lacks (`missing`) and what the
//!   checkpoint has but the module lacks (`unexpected`). Nothing is loaded silently.
//! * **Device map.** [`DeviceMap`] says where each tensor should land. This layer holds
//!   host tensors only (F04/F06), so `cpu` is the only destination it can materialize;
//!   asking for `cuda` is a clear [`Error::Unsupported`], not a silent fallback. No
//!   device pointer, handle or address is ever read from a file.
//!
//! Every check runs before the first write, so a rejected load leaves the module
//! untouched.

use crate::core::{DeviceKind, Error, Result};
use crate::nn::{load_state, named_state, Module};

use super::state_dict::StateDict;

/// Where the tensors of a load should land.
///
/// Rules are matched by name prefix (longest prefix wins) and fall back to `default`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceMap {
    default: DeviceKind,
    rules: Vec<(String, DeviceKind)>,
}

impl DeviceMap {
    /// Every tensor to the host (`cpu`).
    pub fn cpu() -> DeviceMap {
        DeviceMap { default: DeviceKind::Cpu, rules: Vec::new() }
    }

    /// A map with an explicit default destination.
    pub fn new(default: DeviceKind) -> DeviceMap {
        DeviceMap { default, rules: Vec::new() }
    }

    /// Send every tensor whose name starts with `prefix` to `kind`.
    pub fn with(mut self, prefix: &str, kind: DeviceKind) -> DeviceMap {
        self.rules.push((prefix.to_string(), kind));
        self
    }

    /// The destination for `name` (longest matching prefix, else the default).
    pub fn resolve(&self, name: &str) -> DeviceKind {
        let mut best: Option<(usize, DeviceKind)> = None;
        for (prefix, kind) in &self.rules {
            if name.starts_with(prefix.as_str())
                && best.map(|(len, _)| prefix.len() > len).unwrap_or(true)
            {
                best = Some((prefix.len(), *kind));
            }
        }
        match best {
            Some((_, kind)) => kind,
            None => self.default,
        }
    }

    /// The destination for `name`, or an error when this layer cannot materialize it.
    pub fn check(&self, name: &str) -> Result<DeviceKind> {
        match self.resolve(name) {
            DeviceKind::Cpu => Ok(DeviceKind::Cpu),
            DeviceKind::Cuda => Err(Error::Unsupported(format!(
                "tensor `{name}` is mapped to device `cuda`, but this layer holds host \
                 (cpu) tensors only — the device backend is F11 and the model migration is F12"
            ))),
        }
    }

    /// Parse a device spec: `cpu`, `cpu:0`, `cuda`, `cuda:0`.
    ///
    /// Parsing succeeds for `cuda` too — the refusal happens at [`DeviceMap::check`],
    /// where the tensor name is known and the message can name it.
    pub fn parse(spec: &str) -> Result<DeviceMap> {
        let s = spec.trim();
        let (head, index) = match s.split_once(':') {
            Some((h, i)) => (h, Some(i)),
            None => (s, None),
        };
        let kind = match head {
            "cpu" => DeviceKind::Cpu,
            "cuda" => DeviceKind::Cuda,
            other => {
                return Err(Error::Device(format!(
                    "unknown device spec `{other}`; expected `cpu` or `cuda`"
                )))
            }
        };
        if let Some(i) = index {
            if i.parse::<usize>().is_err() {
                return Err(Error::Device(format!(
                    "device spec `{s}`: `{i}` is not a device index"
                )));
            }
        }
        Ok(DeviceMap::new(kind))
    }
}

impl Default for DeviceMap {
    fn default() -> DeviceMap {
        DeviceMap::cpu()
    }
}

/// How a load should behave: where tensors go, and whether keys must match exactly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadOptions {
    /// The destination of every tensor.
    pub device_map: DeviceMap,
    /// When true, a missing or an unexpected key is an error.
    pub strict: bool,
}

impl LoadOptions {
    /// Strict, host destination — the default.
    pub fn strict() -> LoadOptions {
        LoadOptions { device_map: DeviceMap::cpu(), strict: true }
    }

    /// Partial: load the keys both sides share and report the rest.
    pub fn partial() -> LoadOptions {
        LoadOptions { device_map: DeviceMap::cpu(), strict: false }
    }

    /// Replace the device map.
    pub fn with_device_map(mut self, device_map: DeviceMap) -> LoadOptions {
        self.device_map = device_map;
        self
    }
}

impl Default for LoadOptions {
    fn default() -> LoadOptions {
        LoadOptions::strict()
    }
}

/// What a load did: the keys written, the keys the module has but the checkpoint does
/// not, and the keys the checkpoint has but the module does not.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LoadReport {
    /// Keys written into the module, in module traversal order.
    pub loaded: Vec<String>,
    /// Module keys the checkpoint did not supply.
    pub missing: Vec<String>,
    /// Checkpoint keys the module does not have.
    pub unexpected: Vec<String>,
}

impl LoadReport {
    /// True when every key of the checkpoint was written and the module wanted nothing
    /// else.
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty() && self.unexpected.is_empty()
    }
}

fn list(names: &[String]) -> String {
    let shown: Vec<&str> = names.iter().take(5).map(|s| s.as_str()).collect();
    let more = names.len().saturating_sub(shown.len());
    if more > 0 {
        format!("{} (+{more} more)", shown.join(", "))
    } else {
        shown.join(", ")
    }
}

/// Load `dict` into the module tree `root`.
///
/// With `options.strict` (the default) the key sets must match exactly. Otherwise every
/// shared key is written and the report names the rest — this is the explicit partial
/// load path.
pub fn load_state_dict(
    root: &dyn Module,
    dict: &StateDict,
    options: &LoadOptions,
) -> Result<LoadReport> {
    dict.validate()?;
    let state = named_state(root)?;

    let mut missing: Vec<String> = Vec::new();
    let mut plan: Vec<(String, Vec<f32>, usize)> = Vec::new();
    for (name, item) in &state {
        match dict.get(name) {
            Some(entry) => {
                let want = item.shape()?;
                if entry.shape != want {
                    return Err(Error::Shape(format!(
                        "state `{name}`: the module has shape {want}, the checkpoint has {}",
                        entry.shape
                    )));
                }
                options.device_map.check(name)?;
                plan.push((name.clone(), entry.data.clone(), item.id()));
            }
            None => missing.push(name.clone()),
        }
    }
    let mut unexpected: Vec<String> = Vec::new();
    for e in dict.entries() {
        if !state.iter().any(|(n, _)| *n == e.name) {
            unexpected.push(e.name.clone());
        }
    }

    if options.strict && (!missing.is_empty() || !unexpected.is_empty()) {
        return Err(Error::State(format!(
            "state dict does not match the module: missing [{}], unexpected [{}] \
             (use the partial load API to load a subset)",
            list(&missing),
            list(&unexpected)
        )));
    }

    // Two names for the same tensor (a tied weight) must carry the same values; loading
    // two different values into one tensor would silently pick whichever came last.
    for i in 0..plan.len() {
        for j in 0..i {
            if plan[i].2 == plan[j].2 && plan[i].1 != plan[j].1 {
                return Err(Error::State(format!(
                    "states `{}` and `{}` are the same tensor with different checkpoint \
                     values",
                    plan[j].0, plan[i].0
                )));
            }
        }
    }

    let pairs: Vec<(String, Vec<f32>)> = plan
        .iter()
        .map(|(name, data, _)| (name.clone(), data.clone()))
        .collect();
    load_state(root, &pairs)?;

    Ok(LoadReport {
        loaded: plan.into_iter().map(|(name, _, _)| name).collect(),
        missing,
        unexpected,
    })
}

/// The explicit partial load: write every key the module and the checkpoint share and
/// report the rest. Never an error for a missing or an unexpected key.
pub fn load_state_dict_partial(
    root: &dyn Module,
    dict: &StateDict,
    device_map: &DeviceMap,
) -> Result<LoadReport> {
    load_state_dict(
        root,
        dict,
        &LoadOptions { device_map: device_map.clone(), strict: false },
    )
}
