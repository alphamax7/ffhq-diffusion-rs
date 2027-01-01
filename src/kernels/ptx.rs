//! PTX source constants — one `include_str!` per file in `ptx/`.
//!
//! This is the single place where the kernel sources are pulled into the binary, so a
//! PTX file is always included from a predictable location (`ptx/<name>.ptx`).

/// out[i] = a[i] + b[i]. One thread per element.
///
/// Milestone m2: proves the whole chain works (driver load, module load, launch,
/// memory copy). Every later kernel follows the same shape.
pub const VADD_PTX: &str = include_str!("../../ptx/vadd.ptx");

/// C = A @ B. A: M x K row-major, B: K x N row-major, C: M x N row-major.
///
/// 16x16 threads per block, 16x16 shared tiles, one fp32 accumulator per thread.
/// Milestone m5: plain fp32 SIMT - correct first, tensor cores (mma.sync) later.
pub const GEMM_PTX: &str = include_str!("../../ptx/gemm.ptx");

/// 3x3 convolution, stride 1, padding 1, NCHW.
/// x: (n, c, h, wd), w: (oc, c, 3, 3), b: (oc) -> y: (n, oc, h, wd).
///
/// Milestone m6. One thread per output element, direct triple loop (ic, ky, kx).
pub const CONV_FWD_PTX: &str = include_str!("../../ptx/conv_fwd.ptx");

pub const CONV_BWD_INPUT_PTX: &str = include_str!("../../ptx/conv_bwd_input.ptx");

pub const CONV_BWD_WEIGHT_PTX: &str = include_str!("../../ptx/conv_bwd_weight.ptx");

pub const CONV_BWD_BIAS_PTX: &str = include_str!("../../ptx/conv_bwd_bias.ptx");

// ---------------------------------------------------------------- m7: GroupNorm + SiLU

pub const SILU_FWD_PTX: &str = include_str!("../../ptx/silu_fwd.ptx");

pub const SILU_BWD_PTX: &str = include_str!("../../ptx/silu_bwd.ptx");

pub const GN_FWD_PTX: &str = include_str!("../../ptx/gn_fwd.ptx");

pub const GN_BWD_DX_PTX: &str = include_str!("../../ptx/gn_bwd_dx.ptx");

pub const GN_BWD_PARAMS_PTX: &str = include_str!("../../ptx/gn_bwd_params.ptx");

// ---------------------------------------------------------------- m8: attention

pub const ATTN_FWD_PTX: &str = include_str!("../../ptx/attn_fwd.ptx");

pub const ATTN_BWD_PTX: &str = include_str!("../../ptx/attn_bwd.ptx");

pub const ADAMW_PTX: &str = include_str!("../../ptx/adamw.ptx");

pub const EMA_PTX: &str = include_str!("../../ptx/ema.ptx");

pub const DDIM_STEP_PTX: &str = include_str!("../../ptx/ddim_step.ptx");

// ---------------------------------------------------------------- m9: UNet helpers

pub const CONV1X1_PTX: &str = include_str!("../../ptx/conv1x1.ptx");

pub const CONV3X3_S2_PTX: &str = include_str!("../../ptx/conv3x3_s2.ptx");

pub const UPSAMPLE2X_PTX: &str = include_str!("../../ptx/upsample2x.ptx");

pub const NCHW_TO_BHND_PTX: &str = include_str!("../../ptx/nchw_to_bhnd.ptx");

pub const BHND_TO_NCHW_PTX: &str = include_str!("../../ptx/bhnd_to_nchw.ptx");

// ---------------------------------------------------------------- m12: backward helpers

pub const CONV1X1_BWD_DX_PTX: &str = include_str!("../../ptx/conv1x1_bwd_dx.ptx");

pub const CONV1X1_BWD_W_PTX: &str = include_str!("../../ptx/conv1x1_bwd_w.ptx");

pub const CONV1X1_BWD_B_PTX: &str = include_str!("../../ptx/conv1x1_bwd_b.ptx");

pub const CONV3X3_S2_BWD_DX_PTX: &str = include_str!("../../ptx/conv3x3_s2_bwd_dx.ptx");

pub const CONV3X3_S2_BWD_W_PTX: &str = include_str!("../../ptx/conv3x3_s2_bwd_w.ptx");

pub const CONV3X3_S2_BWD_B_PTX: &str = include_str!("../../ptx/conv3x3_s2_bwd_b.ptx");

pub const UPSAMPLE2X_BWD_PTX: &str = include_str!("../../ptx/upsample2x_bwd.ptx");

// ---------------------------------------------------------------- fused GroupNorm + SiLU

pub const GN_SILU_FWD_PTX: &str = include_str!("../../ptx/gn_silu_fwd.ptx");

pub const GN_SILU_BWD_DX_PTX: &str = include_str!("../../ptx/gn_silu_bwd_dx.ptx");

pub const GN_SILU_BWD_PARAMS_PTX: &str = include_str!("../../ptx/gn_silu_bwd_params.ptx");

// ---------------------------------------------------------------- tensor-core GEMM (tf32)

pub const GEMM_TC_PTX: &str = include_str!("../../ptx/gemm_tc.ptx");

pub const COLSUM_ROWS_PTX: &str = include_str!("../../ptx/colsum_rows.ptx");

pub const GEMM_TC_SPLIT_PTX: &str = include_str!("../../ptx/gemm_tc_split.ptx");

// ---------------------------------------------------------------- implicit-GEMM conv (tf32)

pub const IM2COL_PTX: &str = include_str!("../../ptx/im2col.ptx");

// ---------------------------------------------------------------- implicit-GEMM conv backward

pub const IM2COL_T_PTX: &str = include_str!("../../ptx/im2col_t.ptx");

pub const COL2IM_PTX: &str = include_str!("../../ptx/col2im.ptx");

// ---------------------------------------------------------------- device-side tc conv

pub const BIAS_ADD_PTX: &str = include_str!("../../ptx/bias_add.ptx");

// ---------------------------------------------------------------- device-side (arena) ops

pub const ADD_F32_PTX: &str = include_str!("../../ptx/add_f32.ptx");

pub const SUM_CH_PTX: &str = include_str!("../../ptx/sum_ch.ptx");

pub const TRANSPOSE_PTX: &str = include_str!("../../ptx/transpose.ptx");

pub const SCALE_F32_PTX: &str = include_str!("../../ptx/scale_f32.ptx");

pub const CONCAT_CH_PTX: &str = include_str!("../../ptx/concat_ch.ptx");

// ---------------------------------------------------------------- NHWC implicit-GEMM conv

pub const CONV3_NHWC_FWD_PTX: &str = include_str!("../../ptx/conv3_nhwc_fwd.ptx");

pub const CONV3_NHWC_DX_PTX: &str = include_str!("../../ptx/conv3_nhwc_dx.ptx");

pub const CONV3_NHWC_DW_PTX: &str = include_str!("../../ptx/conv3_nhwc_dw.ptx");

pub const CONV3_NHWC_DB_PTX: &str = include_str!("../../ptx/conv3_nhwc_db.ptx");

// ---------------------------------------------------------------- NHWC helper ops

pub const BIAS_ADD_NHWC_PTX: &str = include_str!("../../ptx/bias_add_nhwc.ptx");

pub const CONCAT_CH_NHWC_PTX: &str = include_str!("../../ptx/concat_ch_nhwc.ptx");

pub const SLICE_CH_NHWC_PTX: &str = include_str!("../../ptx/slice_ch_nhwc.ptx");

pub const UPSAMPLE2X_NHWC_PTX: &str = include_str!("../../ptx/upsample2x_nhwc.ptx");

pub const UPSAMPLE2X_BWD_NHWC_PTX: &str = include_str!("../../ptx/upsample2x_bwd_nhwc.ptx");

pub const NHWC_TO_BHND_PTX: &str = include_str!("../../ptx/nhwc_to_bhnd.ptx");

pub const BHND_TO_NHWC_PTX: &str = include_str!("../../ptx/bhnd_to_nhwc.ptx");

// ---------------------------------------------------------------- NHWC conv1x1 / groupnorm

pub const CONV1X1_NHWC_FWD_PTX: &str = include_str!("../../ptx/conv1x1_nhwc_fwd.ptx");

pub const CONV1X1_NHWC_DX_PTX: &str = include_str!("../../ptx/conv1x1_nhwc_dx.ptx");

pub const CONV1X1_NHWC_DW_PTX: &str = include_str!("../../ptx/conv1x1_nhwc_dw.ptx");

pub const GN_SILU_NHWC_FWD_PTX: &str = include_str!("../../ptx/gn_silu_nhwc_fwd.ptx");

pub const GN_SILU_NHWC_BWD_PTX: &str = include_str!("../../ptx/gn_silu_nhwc_bwd.ptx");

// ---------------------------------------------------------------- NHWC stride-2 conv

pub const CONV3X3_S2_NHWC_FWD_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_fwd.ptx");

pub const CONV3X3_S2_NHWC_DX_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_dx.ptx");

pub const CONV3X3_S2_NHWC_DW_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_dw.ptx");

// ---------------------------------------------------------------- NHWC conv, tf32 tensor cores

pub const CONV3_NHWC_FWD_TC_PTX: &str = include_str!("../../ptx/conv3_nhwc_fwd_tc.ptx");

pub const CONV3_NHWC_FWD_TC_RES_PTX: &str = include_str!("../../ptx/conv3_nhwc_fwd_tc_res.ptx");

pub const CONV3_NHWC_DX_TC_PTX: &str = include_str!("../../ptx/conv3_nhwc_dx_tc.ptx");

pub const CONV3_NHWC_DW_TC_PTX: &str = include_str!("../../ptx/conv3_nhwc_dw_tc.ptx");

pub const CONV3_NHWC_DW_TC_SPLIT_PTX: &str = include_str!("../../ptx/conv3_nhwc_dw_tc_split.ptx");

// ---------------------------------------------------------------- stride-2 conv on tensor cores

pub const CONV3X3_S2_NHWC_FWD_TC_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_fwd_tc.ptx");

pub const CONV3X3_S2_NHWC_DX_TC_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_dx_tc.ptx");

pub const CONV3X3_S2_NHWC_DW_TC_PTX: &str = include_str!("../../ptx/conv3x3_s2_nhwc_dw_tc.ptx");

// ---------------------------------------------------------------- per-sample time bias
// With one timestep per image the time projection gives a per-sample bias vector (n, c).

pub const BIAS_ADD_NHWC_PS_PTX: &str = include_str!("../../ptx/bias_add_nhwc_ps.ptx");

pub const SUM_PS_NHWC_PTX: &str = include_str!("../../ptx/sum_ps_nhwc.ptx");

// ---------------------------------------------------------------- Winograd transforms

pub const WINO_IN_PTX: &str = include_str!("../../ptx/wino_in.ptx");

pub const WINO_OUT_PTX: &str = include_str!("../../ptx/wino_out.ptx");

pub const WINO_GEMM_PTX: &str = include_str!("../../ptx/wino_gemm.ptx");

pub const WINO_GEMM_FUSED_PTX: &str = include_str!("../../ptx/wino_gemm_fused.ptx");

// ---------------------------------------------------------------- f16 conv (m16n8k16)

pub const CONV3_NHWC_FWD_F16_PTX: &str = include_str!("../../ptx/conv3_nhwc_fwd_f16.ptx");

pub const CONV3_NHWC_DX_F16_PTX: &str = include_str!("../../ptx/conv3_nhwc_dx_f16.ptx");

pub const CONV3_NHWC_DW_F16_PTX: &str = include_str!("../../ptx/conv3_nhwc_dw_f16.ptx");

pub const WT_CONV3_DEV_PTX: &str = include_str!("../../ptx/wt_conv3_dev.ptx");

pub const CONV3_NHWC_FWD_TC_DB_PTX: &str = include_str!("../../ptx/conv3_nhwc_fwd_tc_db.ptx");

pub const ADAMW_EMA_MULTI_PTX: &str = include_str!("../../ptx/adamw_ema_multi.ptx");

// ---------------------------------------------------------------------------------------
// JEPA side-loss kernels (device-resident predictor)
// ---------------------------------------------------------------------------------------

pub const COSINE_ROWS_PTX: &str = include_str!("../../ptx/cosine_rows.ptx");

// ---------------------------------------------------------------------------------------
// Device optimiser helpers (LLM trainer: zero the gradients, global norm)
// ---------------------------------------------------------------------------------------

pub const FILL_F32_PTX: &str = include_str!("../../ptx/fill_f32.ptx");

pub const SUMSQ_F32_PTX: &str = include_str!("../../ptx/sumsq_f32.ptx");

// Language-model kernels (the launchers live in `src/llm.rs`; the PTX sources are kept
// in the same place as every other kernel source, F11).
pub const RMSNORM_FWD_PTX: &str = include_str!("../../ptx/rmsnorm_fwd.ptx");
pub const RMSNORM_BWD_PTX: &str = include_str!("../../ptx/rmsnorm_bwd.ptx");
pub const ROPE_FWD_PTX: &str = include_str!("../../ptx/rope_fwd.ptx");
pub const ROPE_BWD_PTX: &str = include_str!("../../ptx/rope_bwd.ptx");
pub const SWIGLU_FWD_PTX: &str = include_str!("../../ptx/swiglu_fwd.ptx");
pub const SWIGLU_BWD_PTX: &str = include_str!("../../ptx/swiglu_bwd.ptx");
pub const SOFTMAX_ROWS_PTX: &str = include_str!("../../ptx/softmax_rows.ptx");
pub const CROSS_ENTROPY_PTX: &str = include_str!("../../ptx/cross_entropy.ptx");
pub const CAUSAL_MASK_PTX: &str = include_str!("../../ptx/causal_mask.ptx");
pub const SOFTMAX_BWD_PTX: &str = include_str!("../../ptx/softmax_bwd.ptx");
pub const EMBED_GATHER_PTX: &str = include_str!("../../ptx/embed_gather.ptx");
pub const EMBED_SCATTER_PTX: &str = include_str!("../../ptx/embed_scatter.ptx");
