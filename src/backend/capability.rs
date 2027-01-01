//! Backend capability queries (F11).
//!
//! What the backend can do, as data: the dtypes it stores, the tensor layouts its
//! kernels understand, which operations have a kernel, and the properties of the CUDA
//! device when one is present.
//!
//! [`declared`] answers the first three without touching a driver, so it is usable (and
//! testable) on a machine with no GPU. [`query_device`] reads the device properties
//! through the driver and therefore needs a real device; it returns
//! [`DeviceProperties`] or the driver's error, never a fabricated answer.

use crate::backend::error::BackendError;
use crate::core::dtype::DType;
use crate::gpu::{
    Gpu, CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
    CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
};

/// A tensor layout the backend's kernels understand. Every kernel takes a contiguous
/// buffer; these are the meanings the kernels give to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// `[n, c, h, w]` channels-first (host path).
    Nchw,
    /// `[n, h, w, c]` channels-last (device path).
    Nhwc,
    /// `[n * heads, m, n]` attention blocks.
    Bhnd,
    /// Row-major 2-D `[rows, cols]`.
    RowMajor,
    /// im2col matrix `[c * 9, h * w]`.
    Col,
}

impl Layout {
    pub const ALL: [Layout; 5] = [
        Layout::Nchw,
        Layout::Nhwc,
        Layout::Bhnd,
        Layout::RowMajor,
        Layout::Col,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Layout::Nchw => "nchw",
            Layout::Nhwc => "nhwc",
            Layout::Bhnd => "bhnd",
            Layout::RowMajor => "row-major",
            Layout::Col => "col",
        }
    }
}

/// An operation family the backend can launch, named by the PTX kernel files that
/// implement it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Op(pub &'static str);

impl Op {
    pub const VADD: Op = Op("vadd");
    pub const GEMM: Op = Op("gemm");
    pub const GEMM_TC: Op = Op("gemm_tc");
    pub const CONV2D: Op = Op("conv2d");
    pub const CONV3X3: Op = Op("conv3");
    pub const CONV3X3_TC: Op = Op("conv3_tc");
    pub const CONV3X3_F16: Op = Op("conv3_f16");
    pub const CONV3X3_WINO: Op = Op("conv3_wino");
    pub const CONV1X1: Op = Op("conv1x1");
    pub const CONV3X3_S2: Op = Op("conv3x3_s2");
    pub const UPSAMPLE2X: Op = Op("upsample2x");
    pub const IM2COL: Op = Op("im2col");
    pub const GROUP_NORM: Op = Op("group_norm");
    pub const GROUP_NORM_SILU: Op = Op("group_norm_silu");
    pub const SILU: Op = Op("silu");
    pub const ATTENTION: Op = Op("attention");
    pub const TRANSPOSE: Op = Op("transpose");
    pub const CONCAT_CH: Op = Op("concat_ch");
    pub const SLICE_CH: Op = Op("slice_ch");
    pub const BIAS_ADD: Op = Op("bias_add");
    pub const ADAMW: Op = Op("adamw");
    pub const EMA: Op = Op("ema");
    pub const DDIM_STEP: Op = Op("ddim_step");
    pub const RMSNORM: Op = Op("rmsnorm");
    pub const ROPE: Op = Op("rope");
    pub const SWIGLU: Op = Op("swiglu");
    pub const SOFTMAX_ROWS: Op = Op("softmax_rows");
    pub const CROSS_ENTROPY: Op = Op("cross_entropy");
    pub const CAUSAL_MASK: Op = Op("causal_mask");
    pub const EMBED: Op = Op("embed");
    pub const FILL: Op = Op("fill");
    pub const SUMSQ: Op = Op("sumsq");

    pub const fn name(self) -> &'static str {
        self.0
    }
}

/// Op family -> the PTX kernel files that must exist for it to be launchable.
///
/// The registry check in `tests/backend.rs` fails if an op names a file that is not in
/// the registry, so this table cannot drift away from the shipped kernels.
pub const OP_KERNELS: &[(Op, &[&str])] = &[
    (Op::VADD, &["vadd"]),
    (Op::GEMM, &["gemm"]),
    (Op::GEMM_TC, &["gemm_tc"]),
    (Op::CONV2D, &["conv_fwd", "conv_bwd_input", "conv_bwd_weight", "conv_bwd_bias"]),
    (Op::CONV3X3, &["conv3_nhwc_fwd", "conv3_nhwc_dx", "conv3_nhwc_dw", "conv3_nhwc_db"]),
    (
        Op::CONV3X3_TC,
        &["conv3_nhwc_fwd_tc", "conv3_nhwc_dx_tc", "conv3_nhwc_dw_tc"],
    ),
    (Op::CONV3X3_F16, &["conv3_nhwc_fwd_f16", "conv3_nhwc_dx_f16", "conv3_nhwc_dw_f16"]),
    (Op::CONV3X3_WINO, &["wino_in", "wino_out", "wino_gemm", "wino_gemm_fused"]),
    (Op::CONV1X1, &["conv1x1_nhwc_fwd", "conv1x1_nhwc_dx", "conv1x1_nhwc_dw"]),
    (
        Op::CONV3X3_S2,
        &[
            "conv3x3_s2_nhwc_fwd",
            "conv3x3_s2_nhwc_dx",
            "conv3x3_s2_nhwc_dw",
            "conv3x3_s2_nhwc_fwd_tc",
            "conv3x3_s2_nhwc_dx_tc",
            "conv3x3_s2_nhwc_dw_tc",
        ],
    ),
    (Op::UPSAMPLE2X, &["upsample2x_nhwc", "upsample2x_bwd_nhwc"]),
    (Op::IM2COL, &["im2col", "im2col_t", "col2im"]),
    (Op::GROUP_NORM, &["gn_fwd", "gn_bwd_dx", "gn_bwd_params"]),
    (Op::GROUP_NORM_SILU, &["gn_silu_nhwc_fwd", "gn_silu_nhwc_bwd"]),
    (Op::SILU, &["silu_fwd", "silu_bwd"]),
    (Op::ATTENTION, &["attn_fwd", "attn_bwd"]),
    (Op::TRANSPOSE, &["transpose"]),
    (Op::CONCAT_CH, &["concat_ch", "concat_ch_nhwc"]),
    (Op::SLICE_CH, &["slice_ch_nhwc"]),
    (Op::BIAS_ADD, &["bias_add", "bias_add_nhwc", "bias_add_nhwc_ps"]),
    (Op::ADAMW, &["adamw", "adamw_ema_multi"]),
    (Op::EMA, &["ema"]),
    (Op::DDIM_STEP, &["ddim_step"]),
    (Op::RMSNORM, &["rmsnorm_fwd", "rmsnorm_bwd"]),
    (Op::ROPE, &["rope_fwd", "rope_bwd"]),
    (Op::SWIGLU, &["swiglu_fwd", "swiglu_bwd"]),
    (Op::SOFTMAX_ROWS, &["softmax_rows", "softmax_bwd"]),
    (Op::CROSS_ENTROPY, &["cross_entropy"]),
    (Op::CAUSAL_MASK, &["causal_mask"]),
    (Op::EMBED, &["embed_gather", "embed_scatter"]),
    (Op::FILL, &["fill_f32"]),
    (Op::SUMSQ, &["sumsq_f32"]),
];

/// Properties of the CUDA device the backend is running on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceProperties {
    /// `cuDeviceGetName`, e.g. `"NVIDIA GeForce RTX 3050"`.
    pub name: String,
    /// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
    pub multiprocessors: u32,
    /// `CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR`.
    pub max_threads_per_multiprocessor: u32,
    /// `CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR`, in bytes.
    pub max_shared_memory_per_multiprocessor: u32,
    /// `CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR`.
    pub max_registers_per_multiprocessor: u32,
}

/// What the backend supports. `device` is `None` when no CUDA device was queried (the
/// declared capabilities are device-independent).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Capabilities {
    pub dtypes: Vec<DType>,
    pub layouts: Vec<Layout>,
    pub ops: Vec<Op>,
    pub device: Option<DeviceProperties>,
}

impl Capabilities {
    /// The dtype list the storage layer supports.
    pub fn dtypes(&self) -> &[DType] {
        &self.dtypes
    }

    pub fn layouts(&self) -> &[Layout] {
        &self.layouts
    }

    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    pub fn device(&self) -> Option<&DeviceProperties> {
        self.device.as_ref()
    }

    /// True when this op has a kernel in the registry.
    pub fn supports(&self, op: Op) -> bool {
        self.ops.contains(&op)
    }

    pub fn supports_dtype(&self, dt: DType) -> bool {
        self.dtypes.contains(&dt)
    }

    pub fn supports_layout(&self, l: Layout) -> bool {
        self.layouts.contains(&l)
    }
}

/// The capabilities this build declares: f32 only, the five layouts above, and every op
/// whose PTX kernels are in the registry.
pub fn declared() -> Capabilities {
    let mut ops = Vec::new();
    for (op, kernels) in OP_KERNELS {
        if kernels.iter().all(|k| crate::backend::registry::find_by_file(k).is_some()) {
            ops.push(*op);
        }
    }
    Capabilities {
        dtypes: DType::ALL.to_vec(),
        layouts: Layout::ALL.to_vec(),
        ops,
        device: None,
    }
}

/// Read the CUDA device properties. Needs a real device: with no driver this returns
/// the driver error from `Gpu::device_attr`.
pub fn query_device(gpu: &Gpu) -> Result<DeviceProperties, BackendError> {
    let attr = |a: i32| -> Result<u32, BackendError> {
        let v = gpu.device_attr(a)?;
        Ok(v.max(0) as u32)
    };
    Ok(DeviceProperties {
        name: gpu.name.clone(),
        multiprocessors: attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)?,
        max_threads_per_multiprocessor: attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)?,
        max_shared_memory_per_multiprocessor: attr(
            CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
        )?,
        max_registers_per_multiprocessor: attr(CU_DEVICE_ATTRIBUTE_MAX_REGISTERS_PER_MULTIPROCESSOR)?,
    })
}

/// The declared capabilities plus the device properties of `gpu`.
pub fn capabilities(gpu: &Gpu) -> Result<Capabilities, BackendError> {
    let mut caps = declared();
    caps.device = Some(query_device(gpu)?);
    Ok(caps)
}
