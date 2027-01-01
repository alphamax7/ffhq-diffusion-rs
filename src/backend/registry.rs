//! The kernel registry (F11).
//!
//! One entry per PTX entry point: the PTX file it lives in, the `&'static str` PTX
//! source the binary embeds, and the entry name to look up with `Module::function`.
//! The table is generated from `ptx/*.ptx` — `tests/backend.rs` checks that it covers
//! every `.visible .entry` in every PTX file and that every row names a real entry, so
//! it cannot drift away from the shipped kernels.
//!
//! The registry is data only: it holds no device handles and no cached `Function`. A
//! caller loads a module with the device object it owns
//! (`gpu.module(id.ptx)?.function(id.entry)?`), which is the same caching path the
//! launchers use today.

use crate::kernels::ptx;

/// A kernel entry point: where it lives and what to load.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelId {
    /// The PTX file name without the `.ptx` suffix (e.g. `"conv3_nhwc_fwd_tc"`).
    pub file: &'static str,
    /// The PTX source text embedded in the binary.
    pub ptx: &'static str,
    /// The `.visible .entry` name inside that file.
    pub entry: &'static str,
}

impl KernelId {
    /// The `ptx/<file>.ptx` path this entry comes from.
    pub fn path(&self) -> String {
        format!("ptx/{}.ptx", self.file)
    }
}

/// Every kernel entry point in the crate, sorted by file then entry.
pub const KERNELS: &[KernelId] = &[
    KernelId { file: "adamw", ptx: ptx::ADAMW_PTX, entry: "adamw_step" },
    KernelId { file: "adamw_ema_multi", ptx: ptx::ADAMW_EMA_MULTI_PTX, entry: "adamw_ema_multi" },
    KernelId { file: "add_f32", ptx: ptx::ADD_F32_PTX, entry: "add_f32" },
    KernelId { file: "attn_bwd", ptx: ptx::ATTN_BWD_PTX, entry: "attn_bwd" },
    KernelId { file: "attn_fwd", ptx: ptx::ATTN_FWD_PTX, entry: "attn_fwd" },
    KernelId { file: "bhnd_to_nchw", ptx: ptx::BHND_TO_NCHW_PTX, entry: "bhnd_to_nchw" },
    KernelId { file: "bhnd_to_nhwc", ptx: ptx::BHND_TO_NHWC_PTX, entry: "bhnd_to_nhwc" },
    KernelId { file: "bias_add", ptx: ptx::BIAS_ADD_PTX, entry: "bias_add" },
    KernelId { file: "bias_add_nhwc", ptx: ptx::BIAS_ADD_NHWC_PTX, entry: "bias_add_nhwc" },
    KernelId { file: "bias_add_nhwc_ps", ptx: ptx::BIAS_ADD_NHWC_PS_PTX, entry: "bias_add_nhwc_ps" },
    KernelId { file: "causal_mask", ptx: ptx::CAUSAL_MASK_PTX, entry: "causal_mask" },
    KernelId { file: "col2im", ptx: ptx::COL2IM_PTX, entry: "col2im" },
    KernelId { file: "colsum_rows", ptx: ptx::COLSUM_ROWS_PTX, entry: "colsum_rows" },
    KernelId { file: "concat_ch", ptx: ptx::CONCAT_CH_PTX, entry: "concat_ch" },
    KernelId { file: "concat_ch", ptx: ptx::CONCAT_CH_PTX, entry: "slice_ch" },
    KernelId { file: "concat_ch", ptx: ptx::CONCAT_CH_PTX, entry: "copy_f32" },
    KernelId { file: "concat_ch_nhwc", ptx: ptx::CONCAT_CH_NHWC_PTX, entry: "concat_ch_nhwc" },
    KernelId { file: "conv1x1", ptx: ptx::CONV1X1_PTX, entry: "conv1x1" },
    KernelId { file: "conv1x1_bwd_b", ptx: ptx::CONV1X1_BWD_B_PTX, entry: "conv1x1_bwd_b" },
    KernelId { file: "conv1x1_bwd_dx", ptx: ptx::CONV1X1_BWD_DX_PTX, entry: "conv1x1_bwd_dx" },
    KernelId { file: "conv1x1_bwd_w", ptx: ptx::CONV1X1_BWD_W_PTX, entry: "conv1x1_bwd_w" },
    KernelId { file: "conv1x1_nhwc_dw", ptx: ptx::CONV1X1_NHWC_DW_PTX, entry: "conv1x1_nhwc_dw" },
    KernelId { file: "conv1x1_nhwc_dx", ptx: ptx::CONV1X1_NHWC_DX_PTX, entry: "conv1x1_nhwc_dx" },
    KernelId { file: "conv1x1_nhwc_fwd", ptx: ptx::CONV1X1_NHWC_FWD_PTX, entry: "conv1x1_nhwc_fwd" },
    KernelId { file: "conv3_nhwc_db", ptx: ptx::CONV3_NHWC_DB_PTX, entry: "conv3_nhwc_db" },
    KernelId { file: "conv3_nhwc_dw", ptx: ptx::CONV3_NHWC_DW_PTX, entry: "conv3_nhwc_dw" },
    KernelId { file: "conv3_nhwc_dw_f16", ptx: ptx::CONV3_NHWC_DW_F16_PTX, entry: "conv3_nhwc_dw_f16" },
    KernelId { file: "conv3_nhwc_dw_tc", ptx: ptx::CONV3_NHWC_DW_TC_PTX, entry: "conv3_nhwc_dw_tc" },
    KernelId { file: "conv3_nhwc_dw_tc_split", ptx: ptx::CONV3_NHWC_DW_TC_SPLIT_PTX, entry: "conv3_nhwc_dw_tc_split" },
    KernelId { file: "conv3_nhwc_dx", ptx: ptx::CONV3_NHWC_DX_PTX, entry: "conv3_nhwc_dx" },
    KernelId { file: "conv3_nhwc_dx_f16", ptx: ptx::CONV3_NHWC_DX_F16_PTX, entry: "conv3_nhwc_dx_f16" },
    KernelId { file: "conv3_nhwc_dx_tc", ptx: ptx::CONV3_NHWC_DX_TC_PTX, entry: "conv3_nhwc_dx_tc" },
    KernelId { file: "conv3_nhwc_fwd", ptx: ptx::CONV3_NHWC_FWD_PTX, entry: "conv3_nhwc_fwd" },
    KernelId { file: "conv3_nhwc_fwd_f16", ptx: ptx::CONV3_NHWC_FWD_F16_PTX, entry: "conv3_nhwc_fwd_f16" },
    KernelId { file: "conv3_nhwc_fwd_tc", ptx: ptx::CONV3_NHWC_FWD_TC_PTX, entry: "conv3_nhwc_fwd_tc" },
    KernelId { file: "conv3_nhwc_fwd_tc_db", ptx: ptx::CONV3_NHWC_FWD_TC_DB_PTX, entry: "conv3_nhwc_fwd_tc_db" },
    KernelId { file: "conv3_nhwc_fwd_tc_res", ptx: ptx::CONV3_NHWC_FWD_TC_RES_PTX, entry: "conv3_nhwc_fwd_tc_res" },
    KernelId { file: "conv3x3_s2", ptx: ptx::CONV3X3_S2_PTX, entry: "conv3x3_s2" },
    KernelId { file: "conv3x3_s2_bwd_b", ptx: ptx::CONV3X3_S2_BWD_B_PTX, entry: "conv3x3_s2_bwd_b" },
    KernelId { file: "conv3x3_s2_bwd_dx", ptx: ptx::CONV3X3_S2_BWD_DX_PTX, entry: "conv3x3_s2_bwd_dx" },
    KernelId { file: "conv3x3_s2_bwd_w", ptx: ptx::CONV3X3_S2_BWD_W_PTX, entry: "conv3x3_s2_bwd_w" },
    KernelId { file: "conv3x3_s2_nhwc_dw", ptx: ptx::CONV3X3_S2_NHWC_DW_PTX, entry: "conv3x3_s2_nhwc_dw" },
    KernelId { file: "conv3x3_s2_nhwc_dw_tc", ptx: ptx::CONV3X3_S2_NHWC_DW_TC_PTX, entry: "conv3x3_s2_nhwc_dw_tc" },
    KernelId { file: "conv3x3_s2_nhwc_dx", ptx: ptx::CONV3X3_S2_NHWC_DX_PTX, entry: "conv3x3_s2_nhwc_dx" },
    KernelId { file: "conv3x3_s2_nhwc_dx_tc", ptx: ptx::CONV3X3_S2_NHWC_DX_TC_PTX, entry: "conv3x3_s2_nhwc_dx_tc" },
    KernelId { file: "conv3x3_s2_nhwc_fwd", ptx: ptx::CONV3X3_S2_NHWC_FWD_PTX, entry: "conv3x3_s2_nhwc_fwd" },
    KernelId { file: "conv3x3_s2_nhwc_fwd_tc", ptx: ptx::CONV3X3_S2_NHWC_FWD_TC_PTX, entry: "conv3x3_s2_nhwc_fwd_tc" },
    KernelId { file: "conv_bwd_bias", ptx: ptx::CONV_BWD_BIAS_PTX, entry: "conv_bwd_bias" },
    KernelId { file: "conv_bwd_input", ptx: ptx::CONV_BWD_INPUT_PTX, entry: "conv_bwd_input" },
    KernelId { file: "conv_bwd_weight", ptx: ptx::CONV_BWD_WEIGHT_PTX, entry: "conv_bwd_weight" },
    KernelId { file: "conv_fwd", ptx: ptx::CONV_FWD_PTX, entry: "conv_fwd" },
    KernelId { file: "cosine_rows", ptx: ptx::COSINE_ROWS_PTX, entry: "cosine_rows" },
    KernelId { file: "cross_entropy", ptx: ptx::CROSS_ENTROPY_PTX, entry: "cross_entropy" },
    KernelId { file: "ddim_step", ptx: ptx::DDIM_STEP_PTX, entry: "ddim_step" },
    KernelId { file: "ema", ptx: ptx::EMA_PTX, entry: "ema_update" },
    KernelId { file: "embed_gather", ptx: ptx::EMBED_GATHER_PTX, entry: "embed_gather" },
    KernelId { file: "embed_scatter", ptx: ptx::EMBED_SCATTER_PTX, entry: "embed_scatter_add" },
    KernelId { file: "fill_f32", ptx: ptx::FILL_F32_PTX, entry: "fill_f32" },
    KernelId { file: "gemm", ptx: ptx::GEMM_PTX, entry: "gemm" },
    KernelId { file: "gemm_tc", ptx: ptx::GEMM_TC_PTX, entry: "gemm_tc" },
    KernelId { file: "gemm_tc_split", ptx: ptx::GEMM_TC_SPLIT_PTX, entry: "gemm_tc_split" },
    KernelId { file: "gn_bwd_dx", ptx: ptx::GN_BWD_DX_PTX, entry: "gn_bwd_dx" },
    KernelId { file: "gn_bwd_params", ptx: ptx::GN_BWD_PARAMS_PTX, entry: "gn_bwd_params" },
    KernelId { file: "gn_fwd", ptx: ptx::GN_FWD_PTX, entry: "gn_fwd" },
    KernelId { file: "gn_silu_bwd_dx", ptx: ptx::GN_SILU_BWD_DX_PTX, entry: "gn_silu_bwd_dx" },
    KernelId { file: "gn_silu_bwd_params", ptx: ptx::GN_SILU_BWD_PARAMS_PTX, entry: "gn_silu_bwd_params" },
    KernelId { file: "gn_silu_fwd", ptx: ptx::GN_SILU_FWD_PTX, entry: "gn_silu_fwd" },
    KernelId { file: "gn_silu_nhwc_bwd", ptx: ptx::GN_SILU_NHWC_BWD_PTX, entry: "gn_silu_nhwc_bwd" },
    KernelId { file: "gn_silu_nhwc_fwd", ptx: ptx::GN_SILU_NHWC_FWD_PTX, entry: "gn_silu_nhwc_fwd" },
    KernelId { file: "im2col", ptx: ptx::IM2COL_PTX, entry: "im2col" },
    KernelId { file: "im2col_t", ptx: ptx::IM2COL_T_PTX, entry: "im2col_t" },
    KernelId { file: "nchw_to_bhnd", ptx: ptx::NCHW_TO_BHND_PTX, entry: "nchw_to_bhnd" },
    KernelId { file: "nhwc_to_bhnd", ptx: ptx::NHWC_TO_BHND_PTX, entry: "nhwc_to_bhnd" },
    KernelId { file: "rmsnorm_bwd", ptx: ptx::RMSNORM_BWD_PTX, entry: "rmsnorm_bwd" },
    KernelId { file: "rmsnorm_fwd", ptx: ptx::RMSNORM_FWD_PTX, entry: "rmsnorm_fwd" },
    KernelId { file: "rope_bwd", ptx: ptx::ROPE_BWD_PTX, entry: "rope_bwd" },
    KernelId { file: "rope_fwd", ptx: ptx::ROPE_FWD_PTX, entry: "rope_fwd" },
    KernelId { file: "scale_f32", ptx: ptx::SCALE_F32_PTX, entry: "scale_f32" },
    KernelId { file: "silu_bwd", ptx: ptx::SILU_BWD_PTX, entry: "silu_bwd" },
    KernelId { file: "silu_fwd", ptx: ptx::SILU_FWD_PTX, entry: "silu_fwd" },
    KernelId { file: "slice_ch_nhwc", ptx: ptx::SLICE_CH_NHWC_PTX, entry: "slice_ch_nhwc" },
    KernelId { file: "softmax_bwd", ptx: ptx::SOFTMAX_BWD_PTX, entry: "softmax_bwd" },
    KernelId { file: "softmax_rows", ptx: ptx::SOFTMAX_ROWS_PTX, entry: "softmax_rows" },
    KernelId { file: "sum_ch", ptx: ptx::SUM_CH_PTX, entry: "sum_ch" },
    KernelId { file: "sum_ps_nhwc", ptx: ptx::SUM_PS_NHWC_PTX, entry: "sum_ps_nhwc" },
    KernelId { file: "sumsq_f32", ptx: ptx::SUMSQ_F32_PTX, entry: "sumsq_f32" },
    KernelId { file: "swiglu_bwd", ptx: ptx::SWIGLU_BWD_PTX, entry: "swiglu_bwd" },
    KernelId { file: "swiglu_fwd", ptx: ptx::SWIGLU_FWD_PTX, entry: "swiglu_fwd" },
    KernelId { file: "transpose", ptx: ptx::TRANSPOSE_PTX, entry: "transpose" },
    KernelId { file: "upsample2x", ptx: ptx::UPSAMPLE2X_PTX, entry: "upsample2x" },
    KernelId { file: "upsample2x_bwd", ptx: ptx::UPSAMPLE2X_BWD_PTX, entry: "upsample2x_bwd" },
    KernelId { file: "upsample2x_bwd_nhwc", ptx: ptx::UPSAMPLE2X_BWD_NHWC_PTX, entry: "upsample2x_bwd_nhwc" },
    KernelId { file: "upsample2x_nhwc", ptx: ptx::UPSAMPLE2X_NHWC_PTX, entry: "upsample2x_nhwc" },
    KernelId { file: "vadd", ptx: ptx::VADD_PTX, entry: "vadd" },
    KernelId { file: "wino_gemm", ptx: ptx::WINO_GEMM_PTX, entry: "wino_gemm" },
    KernelId { file: "wino_gemm_fused", ptx: ptx::WINO_GEMM_FUSED_PTX, entry: "wino_gemm_fused" },
    KernelId { file: "wino_in", ptx: ptx::WINO_IN_PTX, entry: "wino_in" },
    KernelId { file: "wino_out", ptx: ptx::WINO_OUT_PTX, entry: "wino_out" },
    KernelId { file: "wt_conv3_dev", ptx: ptx::WT_CONV3_DEV_PTX, entry: "wt_conv3_dev" },
    KernelId { file: "wt_conv3_dev", ptx: ptx::WT_CONV3_DEV_PTX, entry: "wt_dx3_dev" },
    KernelId { file: "wt_conv3_dev", ptx: ptx::WT_CONV3_DEV_PTX, entry: "wt_1x1_dev" },
];

/// The first registry entry that comes from `file` (a PTX file name without `.ptx`).
pub fn find_by_file(file: &str) -> Option<&'static KernelId> {
    KERNELS.iter().find(|k| k.file == file)
}

/// The registry entry for one `(file, entry)` pair.
pub fn find(file: &str, entry: &str) -> Option<&'static KernelId> {
    KERNELS.iter().find(|k| k.file == file && k.entry == entry)
}

/// Every registry entry that comes from `file`.
pub fn entries_of(file: &str) -> Vec<&'static KernelId> {
    KERNELS.iter().filter(|k| k.file == file).collect()
}

/// The number of distinct PTX files the registry covers.
pub fn file_count() -> usize {
    let mut files: Vec<&str> = KERNELS.iter().map(|k| k.file).collect();
    files.sort_unstable();
    files.dedup();
    files.len()
}
