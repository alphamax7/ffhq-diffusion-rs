//! LLM building blocks on the same raw driver layer as the diffusion kernels.
//!
//! Everything here is a hand-written PTX kernel plus a host wrapper that takes and returns
//! `Vec<f32>` (or device buffers), in the style of `kernels.rs`:
//!
//! - [`rmsnorm_fwd`] / [`rmsnorm_bwd`]   row-wise RMSNorm (Llama-style, no mean subtraction)
//! - [`rope_fwd`] / [`rope_bwd`]         rotary position embedding, rotate-half layout
//! - [`swiglu_fwd`] / [`swiglu_bwd`]     gated MLP: silu(gate) * up
//! - [`softmax_rows`]                    row-wise softmax (attention rows, sampling)
//! - [`cross_entropy`]                   fused log-softmax + NLL loss and dlogits
//! - [`argmax_rows`]                     greedy token pick per row
//!
//! Shapes are row-major: `[rows, d]` with `rows = tokens * heads` for RoPE.

use std::ffi::c_void;

use crate::gpu::{Buffer, CUdeviceptr, Function, Gpu};

fn launch_1d_llm(func: &Function, total: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    let block: u32 = 256;
    let grid: u32 = ((total as u32) + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, params)?;
    Ok(())
}



pub const RMSNORM_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry rmsnorm_fwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 y,
    .param .u64 rstd,
    .param .u32 rows,
    .param .u32 d,
    .param .f32 eps
)
.maxntid 256
{
    .shared .align 4 .f32 red[256];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [y];
    ld.param.u64 %rd4, [rstd];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];
    ld.param.f32 %f1, [eps];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra rms_end;

    mul.lo.u32 %r6, %r3, %r2;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r7, %r4;
rms_sum:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra rms_sum_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r7, %r7, %r5;
    bra rms_sum;
rms_sum_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r9;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f32 [%rd9], %f2;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra rms_bcast;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r10, 0;
rms_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra rms_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r11;
    add.u64 %rd9, %rd7, %rd8;
    ld.shared.f32 %f5, [%rd9];
    add.f32 %f4, %f4, %f5;
    add.u32 %r10, %r10, 1;
    bra rms_red;
rms_red_done:
    cvt.rn.f32.u32 %f5, %r2;
    div.rn.f32 %f5, %f4, %f5;
    add.f32 %f5, %f5, %f1;
    rsqrt.approx.f32 %f6, %f5;
    st.shared.f32 [%rd7], %f6;
    mul.wide.u32 %rd10, %r3, 4;
    add.u64 %rd11, %rd4, %rd10;
    st.global.f32 [%rd11], %f6;
rms_bcast:
    bar.sync 0;
    mov.u64 %rd7, red;
    ld.shared.f32 %f6, [%rd7];

    mov.u32 %r7, %r4;
rms_norm:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra rms_end;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f7, [%rd6];
    mul.f32 %f8, %f3, %f6;
    mul.f32 %f8, %f8, %f7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd3, %rd5;
    st.global.f32 [%rd6], %f8;
    add.u32 %r7, %r7, %r5;
    bra rms_norm;
rms_end:
    ret;
}
"#;
pub const RMSNORM_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry rmsnorm_bwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 dy,
    .param .u64 dx,
    .param .u64 dw,
    .param .u64 rstd,
    .param .u32 rows,
    .param .u32 d
)
.maxntid 256
{
    .shared .align 4 .f32 red[256];
    .reg .pred %p<4>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [dy];
    ld.param.u64 %rd4, [dx];
    ld.param.u64 %rd5, [dw];
    ld.param.u64 %rd6, [rstd];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra rmb_end;

    mul.lo.u32 %r6, %r3, %r2;
    mul.wide.u32 %rd7, %r3, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.global.f32 %f1, [%rd8];          // rstd

    mov.f32 %f2, 0f00000000;            // sum_i x_i * dy_i * w_i
    mov.u32 %r7, %r4;
rmb_sum:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra rmb_sum_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];          // x
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f4, [%rd8];          // dy
    mul.wide.u32 %rd7, %r7, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f5, [%rd8];          // w
    mul.f32 %f6, %f3, %f4;
    fma.rn.f32 %f2, %f6, %f5, %f2;
    add.u32 %r7, %r7, %r5;
    bra rmb_sum;
rmb_sum_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd9, red;
    cvt.u64.u32 %rd10, %r9;
    add.u64 %rd11, %rd9, %rd10;
    st.shared.f32 [%rd11], %f2;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra rmb_bcast;
    mov.f32 %f7, 0f00000000;
    mov.u32 %r10, 0;
rmb_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra rmb_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd9, red;
    cvt.u64.u32 %rd10, %r11;
    add.u64 %rd11, %rd9, %rd10;
    ld.shared.f32 %f8, [%rd11];
    add.f32 %f7, %f7, %f8;
    add.u32 %r10, %r10, 1;
    bra rmb_red;
rmb_red_done:
    // c = rstd^2 * s / d
    mul.f32 %f8, %f1, %f1;
    mul.f32 %f8, %f8, %f7;
    cvt.rn.f32.u32 %f9, %r2;
    div.rn.f32 %f8, %f8, %f9;
    st.shared.f32 [%rd9], %f8;
rmb_bcast:
    bar.sync 0;
    mov.u64 %rd9, red;
    ld.shared.f32 %f8, [%rd9];          // c

    mov.u32 %r7, %r4;
rmb_apply:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra rmb_end;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd7, %r8, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];          // x
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f4, [%rd8];          // dy
    mul.wide.u32 %rd12, %r7, 4;
    add.u64 %rd8, %rd2, %rd12;
    ld.global.f32 %f5, [%rd8];          // w
    mul.f32 %f6, %f4, %f5;              // g = dy * w
    mul.f32 %f10, %f3, %f8;             // x * c
    sub.f32 %f11, %f6, %f10;
    mul.f32 %f11, %f11, %f1;            // dx = rstd * (g - x*c)
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
    // dw += dy * x * rstd
    mul.f32 %f12, %f4, %f3;
    mul.f32 %f12, %f12, %f1;
    add.u64 %rd8, %rd5, %rd12;
    atom.global.add.f32 %f13, [%rd8], %f12;
    add.u32 %r7, %r7, %r5;
    bra rmb_apply;
rmb_end:
    ret;
}
"#;
pub const ROPE_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry rope_fwd(
    .param .u64 x,
    .param .u64 cos,
    .param .u64 sin,
    .param .u64 y,
    .param .u32 rows,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [cos];
    ld.param.u64 %rd3, [sin];
    ld.param.u64 %rd4, [y];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];

    shr.u32 %r3, %r2, 1;                // half
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;      // idx
    mul.lo.u32 %r8, %r1, %r3;           // rows * half
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra rp_end;

    div.u32 %r9, %r7, %r3;              // row
    rem.u32 %r10, %r7, %r3;             // i
    mul.lo.u32 %r11, %r9, %r2;          // row * d
    add.u32 %r12, %r11, %r10;           // pos of a
    add.u32 %r13, %r12, %r3;            // pos of b

    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];          // a
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];          // b

    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f3, [%rd6];          // c
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f4, [%rd6];          // s

    mul.f32 %f5, %f1, %f3;
    mul.f32 %f6, %f2, %f4;
    sub.f32 %f5, %f5, %f6;              // a*c - b*s
    mul.f32 %f7, %f1, %f4;
    fma.rn.f32 %f7, %f2, %f3, %f7;      // a*s + b*c

    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f5;
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f7;
rp_end:
    ret;
}
"#;
pub const ROPE_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry rope_bwd(
    .param .u64 dy,
    .param .u64 cos,
    .param .u64 sin,
    .param .u64 dx,
    .param .u32 rows,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [cos];
    ld.param.u64 %rd3, [sin];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];

    shr.u32 %r3, %r2, 1;
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    mul.lo.u32 %r8, %r1, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra rpb_end;

    div.u32 %r9, %r7, %r3;
    rem.u32 %r10, %r7, %r3;
    mul.lo.u32 %r11, %r9, %r2;
    add.u32 %r12, %r11, %r10;
    add.u32 %r13, %r12, %r3;

    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];          // da
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];          // db

    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f3, [%rd6];          // c
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f4, [%rd6];          // s

    mul.f32 %f5, %f1, %f3;
    fma.rn.f32 %f5, %f2, %f4, %f5;      // da*c + db*s
    mul.f32 %f6, %f2, %f3;
    mul.f32 %f7, %f1, %f4;
    sub.f32 %f6, %f6, %f7;              // db*c - da*s

    mul.wide.u32 %rd5, %r12, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f5;
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f6;
rpb_end:
    ret;
}
"#;
pub const SWIGLU_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry swiglu_fwd(
    .param .u64 g,
    .param .u64 u,
    .param .u64 y,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u64 %rd1, [g];
    ld.param.u64 %rd2, [u];
    ld.param.u64 %rd3, [y];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra sg_end;

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];          // gate
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];          // up

    mul.f32 %f3, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f3, %f3;
    add.f32 %f3, %f3, 0f3F800000;
    rcp.rn.f32 %f3, %f3;                // sigmoid
    mul.f32 %f4, %f1, %f3;              // silu
    mul.f32 %f5, %f4, %f2;              // silu(g) * u
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f5;
sg_end:
    ret;
}
"#;
pub const SWIGLU_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry swiglu_bwd(
    .param .u64 g,
    .param .u64 u,
    .param .u64 dy,
    .param .u64 dg,
    .param .u64 du,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [g];
    ld.param.u64 %rd2, [u];
    ld.param.u64 %rd3, [dy];
    ld.param.u64 %rd4, [dg];
    ld.param.u64 %rd5, [du];
    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra sgb_end;

    mul.wide.u32 %rd6, %r5, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f1, [%rd7];          // gate
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];          // up
    add.u64 %rd7, %rd3, %rd6;
    ld.global.f32 %f3, [%rd7];          // dy

    mul.f32 %f4, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f4, %f4;
    add.f32 %f4, %f4, 0f3F800000;
    rcp.rn.f32 %f4, %f4;                // s = sigmoid(g)
    mul.f32 %f5, %f1, %f4;              // silu
    sub.f32 %f6, 0f3F800000, %f4;       // 1 - s
    fma.rn.f32 %f7, %f1, %f6, 0f3F800000;  // 1 + g*(1-s)
    mul.f32 %f8, %f4, %f7;              // silu'
    mul.f32 %f9, %f3, %f2;
    mul.f32 %f9, %f9, %f8;              // dg = dy * u * silu'
    mul.f32 %f10, %f3, %f5;             // du = dy * silu

    add.u64 %rd7, %rd4, %rd6;
    st.global.f32 [%rd7], %f9;
    add.u64 %rd7, %rd5, %rd6;
    st.global.f32 [%rd7], %f10;
sgb_end:
    ret;
}
"#;
pub const SOFTMAX_ROWS_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry softmax_rows(
    .param .u64 x,
    .param .u64 y,
    .param .u32 rows,
    .param .u32 d
)
.maxntid 256
{
    .shared .align 4 .f32 red[256];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<12>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra sm_end;

    mul.lo.u32 %r6, %r3, %r2;

    // ---- row max
    mov.f32 %f1, 0fFF7FFFFF;            // -3.4e38
    mov.u32 %r7, %r4;
sm_max:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra sm_max_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    max.f32 %f1, %f1, %f2;
    add.u32 %r7, %r7, %r5;
    bra sm_max;
sm_max_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd5, red;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f1;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra sm_max_bcast;
    mov.f32 %f3, 0fFF7FFFFF;
    mov.u32 %r10, 0;
sm_max_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra sm_max_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd5, red;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
    max.f32 %f3, %f3, %f4;
    add.u32 %r10, %r10, 1;
    bra sm_max_red;
sm_max_red_done:
    st.shared.f32 [%rd5], %f3;
sm_max_bcast:
    bar.sync 0;
    mov.u64 %rd5, red;
    ld.shared.f32 %f3, [%rd5];          // row max

    // ---- sum of exp(x - max)
    mov.f32 %f5, 0f00000000;
    mov.u32 %r7, %r4;
sm_exp:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra sm_exp_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    sub.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, 0f3FB8AA3B;       // log2(e)
    ex2.approx.f32 %f2, %f2;
    add.f32 %f5, %f5, %f2;
    add.u32 %r7, %r7, %r5;
    bra sm_exp;
sm_exp_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd5, red;
    cvt.u64.u32 %rd6, %r9;
    add.u64 %rd7, %rd5, %rd6;
    st.shared.f32 [%rd7], %f5;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra sm_sum_bcast;
    mov.f32 %f6, 0f00000000;
    mov.u32 %r10, 0;
sm_sum_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra sm_sum_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd5, red;
    cvt.u64.u32 %rd6, %r11;
    add.u64 %rd7, %rd5, %rd6;
    ld.shared.f32 %f4, [%rd7];
    add.f32 %f6, %f6, %f4;
    add.u32 %r10, %r10, 1;
    bra sm_sum_red;
sm_sum_red_done:
    st.shared.f32 [%rd5], %f6;
sm_sum_bcast:
    bar.sync 0;
    mov.u64 %rd5, red;
    ld.shared.f32 %f6, [%rd5];          // sum

    // ---- normalise
    mov.u32 %r7, %r4;
sm_norm:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra sm_end;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    sub.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    div.rn.f32 %f2, %f2, %f6;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f2;
    add.u32 %r7, %r7, %r5;
    bra sm_norm;
sm_end:
    ret;
}
"#;
pub const CROSS_ENTROPY_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry cross_entropy(
    .param .u64 logits,
    .param .u64 targets,
    .param .u64 loss,
    .param .u64 dlogits,
    .param .u32 rows,
    .param .u32 v
)
.maxntid 256
{
    .shared .align 4 .f32 red[256];
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<14>;

    ld.param.u64 %rd1, [logits];
    ld.param.u64 %rd2, [targets];
    ld.param.u64 %rd3, [loss];
    ld.param.u64 %rd4, [dlogits];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [v];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra ce_end;

    mul.lo.u32 %r6, %r3, %r2;           // row base

    // row max
    mov.f32 %f1, 0fFF7FFFFF;
    mov.u32 %r7, %r4;
ce_max:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra ce_max_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    max.f32 %f1, %f1, %f2;
    add.u32 %r7, %r7, %r5;
    bra ce_max;
ce_max_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r9;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f32 [%rd9], %f1;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra ce_max_bcast;
    mov.f32 %f3, 0fFF7FFFFF;
    mov.u32 %r10, 0;
ce_max_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra ce_max_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r11;
    add.u64 %rd9, %rd7, %rd8;
    ld.shared.f32 %f4, [%rd9];
    max.f32 %f3, %f3, %f4;
    add.u32 %r10, %r10, 1;
    bra ce_max_red;
ce_max_red_done:
    st.shared.f32 [%rd7], %f3;
ce_max_bcast:
    bar.sync 0;
    mov.u64 %rd7, red;
    ld.shared.f32 %f3, [%rd7];          // max

    // sum of exp(x - max)
    mov.f32 %f5, 0f00000000;
    mov.u32 %r7, %r4;
ce_exp:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra ce_exp_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    sub.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f5, %f5, %f2;
    add.u32 %r7, %r7, %r5;
    bra ce_exp;
ce_exp_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r9;
    add.u64 %rd9, %rd7, %rd8;
    st.shared.f32 [%rd9], %f5;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra ce_sum_bcast;
    mov.f32 %f6, 0f00000000;
    mov.u32 %r10, 0;
ce_sum_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra ce_sum_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd7, red;
    cvt.u64.u32 %rd8, %r11;
    add.u64 %rd9, %rd7, %rd8;
    ld.shared.f32 %f4, [%rd9];
    add.f32 %f6, %f6, %f4;
    add.u32 %r10, %r10, 1;
    bra ce_sum_red;
ce_sum_red_done:
    // loss_row = log(sum) + max - logit[target]
    mul.wide.u32 %rd10, %r3, 4;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.u32 %r12, [%rd11];        // target
    add.u32 %r13, %r6, %r12;
    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f7, [%rd6];          // logit[target]
    lg2.approx.f32 %f8, %f6;
    mul.f32 %f8, %f8, 0f3F317218;       // ln(2)
    add.f32 %f8, %f8, %f3;
    sub.f32 %f8, %f8, %f7;
    cvt.rn.f32.u32 %f9, %r1;
    div.rn.f32 %f8, %f8, %f9;           // mean over rows
    add.u64 %rd11, %rd3, %rd10;
    st.global.f32 [%rd11], %f8;
    st.shared.f32 [%rd7], %f6;          // broadcast sum
ce_sum_bcast:
    bar.sync 0;
    mov.u64 %rd7, red;
    ld.shared.f32 %f6, [%rd7];

    // dlogits = (softmax - onehot) / rows
    mul.wide.u32 %rd10, %r3, 4;
    add.u64 %rd11, %rd2, %rd10;
    ld.global.u32 %r12, [%rd11];
    cvt.rn.f32.u32 %f9, %r1;
    mov.u32 %r7, %r4;
ce_grad:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra ce_end;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f2, [%rd6];
    sub.f32 %f2, %f2, %f3;
    mul.f32 %f2, %f2, 0f3FB8AA3B;
    ex2.approx.f32 %f2, %f2;
    div.rn.f32 %f2, %f2, %f6;
    setp.eq.u32 %p3, %r7, %r12;
    selp.f32 %f10, 0f3F800000, 0f00000000, %p3;
    sub.f32 %f2, %f2, %f10;
    div.rn.f32 %f2, %f2, %f9;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f2;
    add.u32 %r7, %r7, %r5;
    bra ce_grad;
ce_end:
    ret;
}
"#;

fn launch_rows(func: &Function, rows: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    func.launch((rows as u32, 1, 1), (256, 1, 1), 0, params)
}

/// Row-wise RMSNorm forward: y = x * rsqrt(mean(x^2) + eps) * w. Returns (y, rstd).
pub fn rmsnorm_fwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    rows: usize,
    d: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if x.len() != rows * d || w.len() != d {
        return Err("rmsnorm_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let br = Buffer::zeros(gpu, rows)?;
    let module = gpu.module(RMSNORM_FWD_PTX)?;
    let func = module.function("rmsnorm_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut py = by.ptr();
    let mut pr = br.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    Ok((by.to_vec()?, br.to_vec()?))
}

/// RMSNorm backward: dx and the weight gradient (accumulated with atomics).
pub fn rmsnorm_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    rstd: &[f32],
    rows: usize,
    d: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if x.len() != rows * d || dy.len() != rows * d || w.len() != d || rstd.len() != rows {
        return Err("rmsnorm_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, rows * d)?;
    let bdw = Buffer::zeros(gpu, d)?;
    let br = Buffer::from_slice(gpu, rstd)?;
    let module = gpu.module(RMSNORM_BWD_PTX)?;
    let func = module.function("rmsnorm_bwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pdy = bdy.ptr();
    let mut pdx = bdx.ptr();
    let mut pdw = bdw.ptr();
    let mut pr = br.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    Ok((bdx.to_vec()?, bdw.to_vec()?))
}

/// Rotary position embedding forward (rotate-half layout, cos/sin are [rows, d/2]).
pub fn rope_fwd(
    gpu: &Gpu,
    x: &[f32],
    cos: &[f32],
    sin: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if d % 2 != 0 || x.len() != rows * d || cos.len() != rows * (d / 2) || sin.len() != cos.len() {
        return Err("rope_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bc = Buffer::from_slice(gpu, cos)?;
    let bs = Buffer::from_slice(gpu, sin)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(ROPE_FWD_PTX)?;
    let func = module.function("rope_fwd")?;
    let mut px = bx.ptr();
    let mut pc = bc.ptr();
    let mut ps = bs.ptr();
    let mut py = by.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)?;
    by.to_vec()
}

/// Rotary position embedding backward (the transpose of the rotation).
pub fn rope_bwd(
    gpu: &Gpu,
    dy: &[f32],
    cos: &[f32],
    sin: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if d % 2 != 0 || dy.len() != rows * d || cos.len() != rows * (d / 2) || sin.len() != cos.len() {
        return Err("rope_bwd: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bc = Buffer::from_slice(gpu, cos)?;
    let bs = Buffer::from_slice(gpu, sin)?;
    let bdx = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(ROPE_BWD_PTX)?;
    let func = module.function("rope_bwd")?;
    let mut pdy = bdy.ptr();
    let mut pc = bc.ptr();
    let mut ps = bs.ptr();
    let mut pdx = bdx.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * (d / 2), &mut params)?;
    bdx.to_vec()
}

/// SwiGLU forward: y = silu(gate) * up.
pub fn swiglu_fwd(gpu: &Gpu, gate: &[f32], up: &[f32]) -> Result<Vec<f32>, String> {
    if gate.len() != up.len() {
        return Err("swiglu_fwd: bad shapes".to_string());
    }
    let bg = Buffer::from_slice(gpu, gate)?;
    let bu = Buffer::from_slice(gpu, up)?;
    let by = Buffer::zeros(gpu, gate.len())?;
    let module = gpu.module(SWIGLU_FWD_PTX)?;
    let func = module.function("swiglu_fwd")?;
    let mut pg = bg.ptr();
    let mut pu = bu.ptr();
    let mut py = by.ptr();
    let mut n: u32 = gate.len() as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, gate.len(), &mut params)?;
    by.to_vec()
}

/// SwiGLU backward: (dgate, dup) given dy.
pub fn swiglu_bwd(
    gpu: &Gpu,
    gate: &[f32],
    up: &[f32],
    dy: &[f32],
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if gate.len() != up.len() || gate.len() != dy.len() {
        return Err("swiglu_bwd: bad shapes".to_string());
    }
    let bg = Buffer::from_slice(gpu, gate)?;
    let bu = Buffer::from_slice(gpu, up)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdg = Buffer::zeros(gpu, gate.len())?;
    let bdu = Buffer::zeros(gpu, gate.len())?;
    let module = gpu.module(SWIGLU_BWD_PTX)?;
    let func = module.function("swiglu_bwd")?;
    let mut pg = bg.ptr();
    let mut pu = bu.ptr();
    let mut pdy = bdy.ptr();
    let mut pdg = bdg.ptr();
    let mut pdu = bdu.ptr();
    let mut n: u32 = gate.len() as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pu as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdg as *mut CUdeviceptr as *mut c_void,
        &mut pdu as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, gate.len(), &mut params)?;
    Ok((bdg.to_vec()?, bdu.to_vec()?))
}

/// Row-wise softmax over [rows, d].
pub fn softmax_rows(gpu: &Gpu, x: &[f32], rows: usize, d: usize) -> Result<Vec<f32>, String> {
    if x.len() != rows * d {
        return Err("softmax_rows: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(SOFTMAX_ROWS_PTX)?;
    let func = module.function("softmax_rows")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    by.to_vec()
}

/// Fused cross-entropy: returns the mean NLL loss over rows and dlogits = (softmax - onehot)/rows.
pub fn cross_entropy(
    gpu: &Gpu,
    logits: &[f32],
    targets: &[u32],
    rows: usize,
    v: usize,
) -> Result<(f32, Vec<f32>), String> {
    if logits.len() != rows * v || targets.len() != rows {
        return Err("cross_entropy: bad shapes".to_string());
    }
    let bl = Buffer::from_slice(gpu, logits)?;
    let tbits: Vec<f32> = targets.iter().map(|&t| f32::from_bits(t)).collect();
    let bt = Buffer::from_slice(gpu, &tbits)?;
    let bloss = Buffer::zeros(gpu, rows)?;
    let bdl = Buffer::zeros(gpu, rows * v)?;
    let module = gpu.module(CROSS_ENTROPY_PTX)?;
    let func = module.function("cross_entropy")?;
    let mut pl = bl.ptr();
    let mut pt = bt.ptr();
    let mut plo = bloss.ptr();
    let mut pdl = bdl.ptr();
    let mut prows: u32 = rows as u32;
    let mut pv: u32 = v as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pl as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut CUdeviceptr as *mut c_void,
        &mut plo as *mut CUdeviceptr as *mut c_void,
        &mut pdl as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pv as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    let loss = bloss.to_vec()?;
    Ok((loss.iter().sum::<f32>(), bdl.to_vec()?))
}

/// Greedy argmax per row, on the host (the logits are already downloaded).
pub fn argmax_rows(logits: &[f32], rows: usize, d: usize) -> Vec<u32> {
    let mut out = vec![0u32; rows];
    for r in 0..rows {
        let mut best = f32::NEG_INFINITY;
        let mut bi = 0u32;
        for i in 0..d {
            let v = logits[r * d + i];
            if v > best {
                best = v;
                bi = i as u32;
            }
        }
        out[r] = bi;
    }
    out
}

/// Build the cos/sin tables for RoPE: rows = positions, d/2 entries each.
pub fn rope_tables(positions: &[usize], d: usize, base: f32) -> (Vec<f32>, Vec<f32>) {
    let half = d / 2;
    let mut cos = Vec::with_capacity(positions.len() * half);
    let mut sin = Vec::with_capacity(positions.len() * half);
    for &p in positions {
        for i in 0..half {
            let freq = base.powf(-(2.0 * i as f32) / d as f32);
            let ang = p as f32 * freq;
            cos.push(ang.cos());
            sin.push(ang.sin());
        }
    }
    (cos, sin)
}


pub const CAUSAL_MASK_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry causal_mask(
    .param .u64 s,
    .param .u32 rows,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [s];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [n];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra cm_end;

    rem.u32 %r8, %r6, %r2;              // col
    div.u32 %r9, %r6, %r2;              // row
    rem.u32 %r10, %r9, %r2;             // position in the sequence
    setp.le.u32 %p1, %r8, %r10;
    @%p1 bra cm_end;
    mul.wide.u32 %rd2, %r6, 4;
    add.u64 %rd3, %rd1, %rd2;
    mov.f32 %f1, 0fFF800000;
    st.global.f32 [%rd3], %f1;
cm_end:
    ret;
}
"#;
pub const SOFTMAX_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry softmax_bwd(
    .param .u64 p,
    .param .u64 dp,
    .param .u64 ds,
    .param .u32 rows,
    .param .u32 d
)
.maxntid 256
{
    .shared .align 4 .f32 red[256];
    .reg .pred %p<4>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<10>;

    ld.param.u64 %rd1, [p];
    ld.param.u64 %rd2, [dp];
    ld.param.u64 %rd3, [ds];
    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [d];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ntid.x;
    setp.ge.u32 %p1, %r3, %r1;
    @%p1 bra sb_end;

    mul.lo.u32 %r6, %r3, %r2;

    mov.f32 %f1, 0f00000000;            // dot = sum(p * dp)
    mov.u32 %r7, %r4;
sb_dot:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra sb_dot_done;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r7, %r7, %r5;
    bra sb_dot;
sb_dot_done:
    shl.b32 %r9, %r4, 2;
    mov.u64 %rd6, red;
    cvt.u64.u32 %rd7, %r9;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f1;
    bar.sync 0;

    setp.ne.u32 %p3, %r4, 0;
    @%p3 bra sb_bcast;
    mov.f32 %f4, 0f00000000;
    mov.u32 %r10, 0;
sb_red:
    setp.ge.u32 %p3, %r10, 256;
    @%p3 bra sb_red_done;
    shl.b32 %r11, %r10, 2;
    mov.u64 %rd6, red;
    cvt.u64.u32 %rd7, %r11;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];
    add.f32 %f4, %f4, %f5;
    add.u32 %r10, %r10, 1;
    bra sb_red;
sb_red_done:
    st.shared.f32 [%rd6], %f4;
sb_bcast:
    bar.sync 0;
    mov.u64 %rd6, red;
    ld.shared.f32 %f4, [%rd6];

    mov.u32 %r7, %r4;
sb_apply:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra sb_end;
    add.u32 %r8, %r6, %r7;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];          // p
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f3, [%rd5];          // dp
    sub.f32 %f6, %f3, %f4;
    mul.f32 %f6, %f2, %f6;              // p * (dp - dot)
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f6;
    add.u32 %r7, %r7, %r5;
    bra sb_apply;
sb_end:
    ret;
}
"#;
pub const EMBED_GATHER_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry embed_gather(
    .param .u64 table,
    .param .u64 tokens,
    .param .u64 out,
    .param .u32 n,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [table];
    ld.param.u64 %rd2, [tokens];
    ld.param.u64 %rd3, [out];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [d];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra eg_end;

    div.u32 %r8, %r6, %r2;              // token index
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.u32 %r9, [%rd5];          // token id
    mad.lo.u32 %r10, %r9, %r2, 0;
    rem.u32 %r11, %r6, %r2;
    add.u32 %r10, %r10, %r11;
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f1;
eg_end:
    ret;
}
"#;
pub const EMBED_SCATTER_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry embed_scatter_add(
    .param .u64 table,
    .param .u64 tokens,
    .param .u64 dout,
    .param .u32 n,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<3>;

    ld.param.u64 %rd1, [table];
    ld.param.u64 %rd2, [tokens];
    ld.param.u64 %rd3, [dout];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [d];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra es_end;

    div.u32 %r8, %r6, %r2;
    mul.wide.u32 %rd4, %r8, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.u32 %r9, [%rd5];
    mad.lo.u32 %r10, %r9, %r2, 0;
    rem.u32 %r11, %r6, %r2;
    add.u32 %r10, %r10, %r11;
    mul.wide.u32 %rd4, %r6, 4;
    add.u64 %rd5, %rd3, %rd4;
    ld.global.f32 %f1, [%rd5];
    mul.wide.u32 %rd4, %r10, 4;
    add.u64 %rd5, %rd1, %rd4;
    atom.global.add.f32 %f2, [%rd5], %f1;
es_end:
    ret;
}
"#;

/// Zero out (set to -inf) the strictly upper triangle of every [n, n] score block.
/// `scores` is [rows, n] with rows = batch * heads * n.
pub fn causal_mask(gpu: &Gpu, scores: &[f32], rows: usize, n: usize) -> Result<Vec<f32>, String> {
    if scores.len() != rows * n {
        return Err("causal_mask: bad shapes".to_string());
    }
    let bs = Buffer::from_slice(gpu, scores)?;
    let module = gpu.module(CAUSAL_MASK_PTX)?;
    let func = module.function("causal_mask")?;
    let mut ps = bs.ptr();
    let mut prows: u32 = rows as u32;
    let mut pn: u32 = n as u32;
    let mut params: [*mut c_void; 3] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, rows * n, &mut params)?;
    bs.to_vec()
}

/// Row-wise softmax backward: ds = p * (dp - sum(p * dp)).
pub fn softmax_bwd(
    gpu: &Gpu,
    p: &[f32],
    dp: &[f32],
    rows: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if p.len() != rows * d || dp.len() != p.len() {
        return Err("softmax_bwd: bad shapes".to_string());
    }
    let bp = Buffer::from_slice(gpu, p)?;
    let bdp = Buffer::from_slice(gpu, dp)?;
    let bds = Buffer::zeros(gpu, rows * d)?;
    let module = gpu.module(SOFTMAX_BWD_PTX)?;
    let func = module.function("softmax_bwd")?;
    let mut pp = bp.ptr();
    let mut pdp = bdp.ptr();
    let mut pds = bds.ptr();
    let mut prows: u32 = rows as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pdp as *mut CUdeviceptr as *mut c_void,
        &mut pds as *mut CUdeviceptr as *mut c_void,
        &mut prows as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_rows(&func, rows, &mut params)?;
    bds.to_vec()
}

/// Embedding lookup: out[t] = table[tokens[t]].
pub fn embed_gather(
    gpu: &Gpu,
    table: &[f32],
    tokens: &[u32],
    n: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if table.len() % d != 0 || tokens.len() != n {
        return Err("embed_gather: bad shapes".to_string());
    }
    let btab = Buffer::from_slice(gpu, table)?;
    let tbits: Vec<f32> = tokens.iter().map(|&t| f32::from_bits(t)).collect();
    let btok = Buffer::from_slice(gpu, &tbits)?;
    let bout = Buffer::zeros(gpu, n * d)?;
    let module = gpu.module(EMBED_GATHER_PTX)?;
    let func = module.function("embed_gather")?;
    let mut ptab = btab.ptr();
    let mut ptok = btok.ptr();
    let mut pout = bout.ptr();
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pout as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)?;
    bout.to_vec()
}

/// Embedding backward: table[tokens[t]] += dout[t].
pub fn embed_scatter_add(
    gpu: &Gpu,
    dtable: &mut [f32],
    tokens: &[u32],
    dout: &[f32],
    n: usize,
    d: usize,
) -> Result<(), String> {
    if dtable.len() % d != 0 || tokens.len() != n || dout.len() != n * d {
        return Err("embed_scatter_add: bad shapes".to_string());
    }
    let btab = Buffer::from_slice(gpu, dtable)?;
    let tbits: Vec<f32> = tokens.iter().map(|&t| f32::from_bits(t)).collect();
    let btok = Buffer::from_slice(gpu, &tbits)?;
    let bd = Buffer::from_slice(gpu, dout)?;
    let module = gpu.module(EMBED_SCATTER_PTX)?;
    let func = module.function("embed_scatter_add")?;
    let mut ptab = btab.ptr();
    let mut ptok = btok.ptr();
    let mut pd = bd.ptr();
    let mut pn: u32 = n as u32;
    let mut pdd: u32 = d as u32;
    let mut params: [*mut c_void; 5] = [
        &mut ptab as *mut CUdeviceptr as *mut c_void,
        &mut ptok as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdd as *mut u32 as *mut c_void,
    ];
    launch_1d_llm(&func, n * d, &mut params)?;
    dtable.copy_from_slice(&btab.to_vec()?);
    Ok(())
}
