//! Hand-written PTX kernels and their launch helpers.
//!
//! Each kernel is a PTX string embedded in the binary, loaded through the driver at
//! first use. `.target sm_86` is the RTX 3050 (Ampere). CUDA 13 dropped offline
//! compilation for sm_70/sm_72 (Volta), so the driver's JIT rejects a sm_70 module
//! with CUDA_ERROR_INVALID_PTX (code 218) - keep the target at sm_75 or newer.

use std::ffi::c_void;

use crate::gpu::{Buffer, Function, Gpu, CUdeviceptr};

/// out[i] = a[i] + b[i]. One thread per element.
///
/// Milestone m2: proves the whole chain works (driver load, module load, launch,
/// memory copy). Every later kernel follows the same shape.
pub const VADD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry vadd(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<5>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    ld.param.u32 %r1, [n];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r2, %r2, %r3, %r4;

    setp.ge.u32 %p1, %r2, %r1;
    @%p1 bra done;

    mul.wide.u32 %rd4, %r2, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];
    add.f32 %f3, %f1, %f2;
    add.u64 %rd5, %rd3, %rd4;
    st.global.f32 [%rd5], %f3;

done:
    ret;
}
"#;

/// Allocate on the GPU, copy in, run `vadd`, copy back.
pub fn vadd(gpu: &Gpu, a: &[f32], b: &[f32], out: &mut [f32]) -> Result<(), String> {
    if a.len() != b.len() || a.len() != out.len() {
        return Err("vadd: length mismatch".to_string());
    }
    if a.is_empty() {
        return Ok(());
    }

    let da = Buffer::from_slice(gpu, a)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dc = Buffer::zeros(gpu, out.len())?;

    let module = gpu.module(VADD_PTX)?;
    let func = module.function("vadd")?;

    let mut pa: CUdeviceptr = da.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut pc: CUdeviceptr = dc.ptr();
    let mut n: u32 = a.len() as u32;

    let mut params: [*mut c_void; 4] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];

    let block: u32 = 256;
    let grid: u32 = (a.len() as u32 + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, &mut params)?;

    out.copy_from_slice(&dc.to_vec()?);
    Ok(())
}

/// C = A @ B. A: M x K row-major, B: K x N row-major, C: M x N row-major.
///
/// 16x16 threads per block, 16x16 shared tiles, one fp32 accumulator per thread.
/// Milestone m5: plain fp32 SIMT - correct first, tensor cores (mma.sync) later.
pub const GEMM_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.shared .align 4 .f32 tileA[256];
.shared .align 4 .f32 tileB[256];

.visible .entry gemm(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 m,
    .param .u32 n,
    .param .u32 k
)
.maxntid 16, 16
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<20>;
    .reg .f32 %f<6>;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];
    ld.param.u32 %r1, [m];
    ld.param.u32 %r2, [n];
    ld.param.u32 %r3, [k];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %tid.y;
    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;

    shl.b32 %r8, %r7, 4;
    add.u32 %r8, %r8, %r5;
    shl.b32 %r9, %r6, 4;
    add.u32 %r9, %r9, %r4;

    shl.b32 %r10, %r5, 4;
    add.u32 %r10, %r10, %r4;
    shl.b32 %r10, %r10, 2;

    mov.u64 %rd4, tileA;
    mov.u64 %rd5, tileB;
    cvt.u64.u32 %rd6, %r10;
    add.u64 %rd4, %rd4, %rd6;
    add.u64 %rd5, %rd5, %rd6;

    shl.b32 %r17, %r5, 6;
    cvt.u64.u32 %rd13, %r17;
    mov.u64 %rd14, tileA;
    add.u64 %rd14, %rd14, %rd13;

    shl.b32 %r18, %r4, 2;
    cvt.u64.u32 %rd15, %r18;
    mov.u64 %rd16, tileB;
    add.u64 %rd16, %rd16, %rd15;

    mov.f32 %f3, 0f00000000;
    mov.u32 %r11, 0;

gemm_loop:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra gemm_done;

    add.u32 %r12, %r11, %r4;
    setp.lt.u32 %p2, %r8, %r1;
    setp.lt.u32 %p3, %r12, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f1, 0f00000000;
    @!%p2 bra gemm_skip_a;
    mul.lo.u32 %r13, %r8, %r3;
    add.u32 %r13, %r13, %r12;
    mul.wide.u32 %rd7, %r13, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f1, [%rd8];
gemm_skip_a:
    st.shared.f32 [%rd4], %f1;

    add.u32 %r14, %r11, %r5;
    setp.lt.u32 %p2, %r14, %r3;
    setp.lt.u32 %p3, %r9, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f2, 0f00000000;
    @!%p2 bra gemm_skip_b;
    mul.lo.u32 %r15, %r14, %r2;
    add.u32 %r15, %r15, %r9;
    mul.wide.u32 %rd9, %r15, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f2, [%rd10];
gemm_skip_b:
    st.shared.f32 [%rd5], %f2;

    bar.sync 0;

    ld.shared.f32 %f1, [%rd14 + 0];
    ld.shared.f32 %f2, [%rd16 + 0];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 4];
    ld.shared.f32 %f2, [%rd16 + 64];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 8];
    ld.shared.f32 %f2, [%rd16 + 128];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 12];
    ld.shared.f32 %f2, [%rd16 + 192];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 16];
    ld.shared.f32 %f2, [%rd16 + 256];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 20];
    ld.shared.f32 %f2, [%rd16 + 320];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 24];
    ld.shared.f32 %f2, [%rd16 + 384];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 28];
    ld.shared.f32 %f2, [%rd16 + 448];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 32];
    ld.shared.f32 %f2, [%rd16 + 512];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 36];
    ld.shared.f32 %f2, [%rd16 + 576];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 40];
    ld.shared.f32 %f2, [%rd16 + 640];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 44];
    ld.shared.f32 %f2, [%rd16 + 704];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 48];
    ld.shared.f32 %f2, [%rd16 + 768];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 52];
    ld.shared.f32 %f2, [%rd16 + 832];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 56];
    ld.shared.f32 %f2, [%rd16 + 896];
    fma.rn.f32 %f3, %f1, %f2, %f3;
    ld.shared.f32 %f1, [%rd14 + 60];
    ld.shared.f32 %f2, [%rd16 + 960];
    fma.rn.f32 %f3, %f1, %f2, %f3;

    bar.sync 0;
    add.u32 %r11, %r11, 16;
    bra gemm_loop;

gemm_done:
    setp.lt.u32 %p2, %r8, %r1;
    setp.lt.u32 %p3, %r9, %r2;
    and.pred %p2, %p2, %p3;
    @!%p2 bra gemm_end;
    mul.lo.u32 %r16, %r8, %r2;
    add.u32 %r16, %r16, %r9;
    mul.wide.u32 %rd11, %r16, 4;
    add.u64 %rd12, %rd3, %rd11;
    st.global.f32 [%rd12], %f3;
gemm_end:
    ret;
}
"#;

/// Compute C = A @ B on the GPU and copy the result back.
pub fn gemm(gpu: &Gpu, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
    if a.len() != m * k || b.len() != k * n {
        return Err(format!(
            "gemm: bad shapes, got |a|={} |b|={} for m={m} n={n} k={k}",
            a.len(),
            b.len()
        ));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(vec![0.0; m * n]);
    }

    let da = Buffer::from_slice(gpu, a)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dc = Buffer::zeros(gpu, m * n)?;

    let module = gpu.module(GEMM_PTX)?;
    let func = module.function("gemm")?;

    let mut pa: CUdeviceptr = da.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut pc: CUdeviceptr = dc.ptr();
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;

    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];

    let grid = (((n as u32) + 15) / 16, ((m as u32) + 15) / 16, 1);
    func.launch(grid, (16, 16, 1), 0, &mut params)?;

    dc.to_vec()
}


/// 3x3 convolution, stride 1, padding 1, NCHW.
/// x: (n, c, h, wd), w: (oc, c, 3, 3), b: (oc) -> y: (n, oc, h, wd).
///
/// Milestone m6. One thread per output element, direct triple loop (ic, ky, kx).
pub const CONV_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv_fwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 oc
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [oc];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r9, %r6, %r7, %r8;

    mul.lo.u32 %r10, %r1, %r5;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;
    setp.ge.u32 %p1, %r9, %r12;
    @%p1 bra cf_end;

    rem.u32 %r13, %r9, %r4;
    div.u32 %r14, %r9, %r4;
    rem.u32 %r15, %r14, %r3;
    div.u32 %r16, %r14, %r3;
    rem.u32 %r17, %r16, %r5;
    div.u32 %r18, %r16, %r5;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    mul.wide.u32 %rd5, %r17, 4;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];

    mov.u32 %r20, 0;
cf_ic:
    setp.ge.u32 %p1, %r20, %r2;
    @%p1 bra cf_store;

    mov.u32 %r21, 0;
cf_ky:
    setp.ge.u32 %p1, %r21, 3;
    @%p1 bra cf_ic_next;

    add.u32 %r22, %r15, %r21;
    setp.lt.u32 %p2, %r22, 1;
    @%p2 bra cf_ky_next;
    sub.u32 %r22, %r22, 1;
    setp.ge.u32 %p2, %r22, %r3;
    @%p2 bra cf_ky_next;

    mov.u32 %r23, 0;
cf_kx:
    setp.ge.u32 %p1, %r23, 3;
    @%p1 bra cf_ky_next;

    add.u32 %r24, %r13, %r23;
    setp.lt.u32 %p2, %r24, 1;
    @%p2 bra cf_kx_next;
    sub.u32 %r24, %r24, 1;
    setp.ge.u32 %p2, %r24, %r4;
    @%p2 bra cf_kx_next;

    mad.lo.u32 %r25, %r18, %r2, %r20;
    mad.lo.u32 %r26, %r25, %r3, %r22;
    mad.lo.u32 %r27, %r26, %r4, %r24;
    mul.wide.u32 %rd7, %r27, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];

    mad.lo.u32 %r28, %r17, %r2, %r20;
    mad.lo.u32 %r29, %r28, 3, %r21;
    mad.lo.u32 %r30, %r29, 3, %r23;
    mul.wide.u32 %rd9, %r30, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];

    fma.rn.f32 %f1, %f2, %f3, %f1;

cf_kx_next:
    add.u32 %r23, %r23, 1;
    bra cf_kx;

cf_ky_next:
    add.u32 %r21, %r21, 1;
    bra cf_ky;

cf_ic_next:
    add.u32 %r20, %r20, 1;
    bra cf_ic;

cf_store:
    mul.wide.u32 %rd11, %r9, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;

cf_end:
    ret;
}
"#;

pub const CONV_BWD_INPUT_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv_bwd_input(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 oc
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [oc];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r9, %r6, %r7, %r8;

    mul.lo.u32 %r10, %r1, %r2;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;
    setp.ge.u32 %p1, %r9, %r12;
    @%p1 bra cb_end;

    rem.u32 %r13, %r9, %r4;
    div.u32 %r14, %r9, %r4;
    rem.u32 %r15, %r14, %r3;
    div.u32 %r16, %r14, %r3;
    rem.u32 %r17, %r16, %r2;
    div.u32 %r18, %r16, %r2;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [dx];

    mov.f32 %f1, 0f00000000;

    mov.u32 %r20, 0;
cb_oc:
    setp.ge.u32 %p1, %r20, %r5;
    @%p1 bra cb_store;

    mov.u32 %r21, 0;
cb_ky:
    setp.ge.u32 %p1, %r21, 3;
    @%p1 bra cb_oc_next;

    add.u32 %r22, %r15, 1;
    setp.gt.u32 %p2, %r21, %r22;
    @%p2 bra cb_ky_next;
    sub.u32 %r22, %r22, %r21;
    setp.ge.u32 %p2, %r22, %r3;
    @%p2 bra cb_ky_next;

    mov.u32 %r23, 0;
cb_kx:
    setp.ge.u32 %p1, %r23, 3;
    @%p1 bra cb_ky_next;

    add.u32 %r24, %r13, 1;
    setp.gt.u32 %p2, %r23, %r24;
    @%p2 bra cb_kx_next;
    sub.u32 %r24, %r24, %r23;
    setp.ge.u32 %p2, %r24, %r4;
    @%p2 bra cb_kx_next;

    mad.lo.u32 %r25, %r18, %r5, %r20;
    mad.lo.u32 %r26, %r25, %r3, %r22;
    mad.lo.u32 %r27, %r26, %r4, %r24;
    mul.wide.u32 %rd4, %r27, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f2, [%rd5];

    mad.lo.u32 %r28, %r20, %r2, %r17;
    mad.lo.u32 %r29, %r28, 3, %r21;
    mad.lo.u32 %r30, %r29, 3, %r23;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;

cb_kx_next:
    add.u32 %r23, %r23, 1;
    bra cb_kx;

cb_ky_next:
    add.u32 %r21, %r21, 1;
    bra cb_ky;

cb_oc_next:
    add.u32 %r20, %r20, 1;
    bra cb_oc;

cb_store:
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;

cb_end:
    ret;
}
"#;

pub const CONV_BWD_WEIGHT_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv_bwd_weight(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 oc
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<34>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [oc];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ntid.x;
    mov.u32 %r8, %tid.x;
    mad.lo.u32 %r9, %r6, %r7, %r8;

    mul.lo.u32 %r10, %r5, %r2;
    mul.lo.u32 %r11, %r10, 9;
    setp.ge.u32 %p1, %r9, %r11;
    @%p1 bra cw_end;

    rem.u32 %r23, %r9, 3;
    div.u32 %r12, %r9, 3;
    rem.u32 %r21, %r12, 3;
    div.u32 %r13, %r12, 3;
    rem.u32 %r17, %r13, %r2;
    div.u32 %r18, %r13, %r2;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];

    mov.f32 %f1, 0f00000000;
    mov.u32 %r19, 0;
cw_n:
    setp.ge.u32 %p1, %r19, %r1;
    @%p1 bra cw_store;

    mov.u32 %r15, 0;
cw_y:
    setp.ge.u32 %p1, %r15, %r3;
    @%p1 bra cw_n_next;

    add.u32 %r22, %r15, %r21;
    setp.lt.u32 %p2, %r22, 1;
    @%p2 bra cw_y_next;
    sub.u32 %r22, %r22, 1;
    setp.ge.u32 %p2, %r22, %r3;
    @%p2 bra cw_y_next;

    mov.u32 %r16, 0;
cw_x:
    setp.ge.u32 %p1, %r16, %r4;
    @%p1 bra cw_y_next;

    add.u32 %r24, %r16, %r23;
    setp.lt.u32 %p2, %r24, 1;
    @%p2 bra cw_x_next;
    sub.u32 %r24, %r24, 1;
    setp.ge.u32 %p2, %r24, %r4;
    @%p2 bra cw_x_next;

    mad.lo.u32 %r25, %r19, %r5, %r18;
    mad.lo.u32 %r26, %r25, %r3, %r15;
    mad.lo.u32 %r27, %r26, %r4, %r16;
    mul.wide.u32 %rd4, %r27, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];

    mad.lo.u32 %r28, %r19, %r2, %r17;
    mad.lo.u32 %r29, %r28, %r3, %r22;
    mad.lo.u32 %r30, %r29, %r4, %r24;
    mul.wide.u32 %rd6, %r30, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;

cw_x_next:
    add.u32 %r16, %r16, 1;
    bra cw_x;

cw_y_next:
    add.u32 %r15, %r15, 1;
    bra cw_y;

cw_n_next:
    add.u32 %r19, %r19, 1;
    bra cw_n;

cw_store:
    mul.wide.u32 %rd8, %r9, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;

cw_end:
    ret;
}
"#;

pub const CONV_BWD_BIAS_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv_bwd_bias(
    .param .u64 dy,
    .param .u64 db,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 oc
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [oc];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra cbb_end;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [db];

    mul.lo.u32 %r9, %r2, %r3;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
cbb_n:
    setp.ge.u32 %p1, %r10, %r1;
    @%p1 bra cbb_store;

    mad.lo.u32 %r11, %r10, %r4, %r8;
    mul.lo.u32 %r12, %r11, %r9;

    mov.u32 %r13, 0;
cbb_i:
    setp.ge.u32 %p1, %r13, %r9;
    @%p1 bra cbb_n_next;

    add.u32 %r14, %r12, %r13;
    mul.wide.u32 %rd3, %r14, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;

    add.u32 %r13, %r13, 1;
    bra cbb_i;

cbb_n_next:
    add.u32 %r10, %r10, 1;
    bra cbb_n;

cbb_store:
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;

cbb_end:
    ret;
}
"#;


fn launch_1d(func: &Function, total: usize, params: &mut [*mut c_void]) -> Result<(), String> {
    let block: u32 = 256;
    let grid: u32 = ((total as u32) + block - 1) / block;
    func.launch((grid, 1, 1), (block, 1, 1), 0, params)?;
    Ok(())
}

/// 3x3 convolution forward. Returns y with shape (n, oc, h, wd).
pub fn conv2d_fwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> Result<Vec<f32>, String> {
    let total = n * oc * h * wd;
    if x.len() != n * c * h * wd || w.len() != oc * c * 9 || b.len() != oc {
        return Err("conv2d_fwd: bad shapes".to_string());
    }
    if total == 0 {
        return Ok(Vec::new());
    }

    let dx = Buffer::from_slice(gpu, x)?;
    let dw = Buffer::from_slice(gpu, w)?;
    let db = Buffer::from_slice(gpu, b)?;
    let dy = Buffer::zeros(gpu, total)?;

    let module = gpu.module(CONV_FWD_PTX)?;
    let func = module.function("conv_fwd")?;

    let mut px: CUdeviceptr = dx.ptr();
    let mut pw: CUdeviceptr = dw.ptr();
    let mut pb: CUdeviceptr = db.ptr();
    let mut py: CUdeviceptr = dy.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = oc as u32;

    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];

    launch_1d(&func, total, &mut params)?;
    dy.to_vec()
}

/// 3x3 convolution backward. Given x, w and dY returns (dX, dW, dB).
pub fn conv2d_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    oc: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || w.len() != oc * c * 9 || dy.len() != n * oc * h * wd {
        return Err("conv2d_bwd: bad shapes".to_string());
    }

    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * c * h * wd)?;
    let bdw = Buffer::zeros(gpu, oc * c * 9)?;
    let bdb = Buffer::zeros(gpu, oc)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = oc as u32;

    // dX
    let m_dx = gpu.module(CONV_BWD_INPUT_PTX)?;
    let f_dx = m_dx.function("conv_bwd_input")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * c * h * wd, &mut params_dx)?;

    // dW
    let m_dw = gpu.module(CONV_BWD_WEIGHT_PTX)?;
    let f_dw = m_dw.function("conv_bwd_weight")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, oc * c * 9, &mut params_dw)?;

    // dB
    let m_db = gpu.module(CONV_BWD_BIAS_PTX)?;
    let f_db = m_db.function("conv_bwd_bias")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, oc, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}


// ---------------------------------------------------------------- m7: GroupNorm + SiLU

pub const SILU_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry silu_fwd(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra sf_end;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];

    mul.f32 %f2, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.rn.f32 %f2, %f2;
    mul.f32 %f3, %f1, %f2;

    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f3;

sf_end:
    ret;
}
"#;

pub const SILU_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry silu_bwd(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dx,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<6>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<8>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra sb_end;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dx];
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f4, [%rd6];

    mul.f32 %f2, %f1, 0fBFB8AA3B;
    ex2.approx.f32 %f2, %f2;
    add.f32 %f2, %f2, 0f3F800000;
    rcp.rn.f32 %f2, %f2;
    sub.f32 %f3, 0f3F800000, %f2;
    mul.f32 %f5, %f1, %f3;
    add.f32 %f5, %f5, 0f3F800000;
    mul.f32 %f5, %f5, %f2;
    mul.f32 %f6, %f4, %f5;

    add.u64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f6;

sb_end:
    ret;
}
"#;

pub const GN_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_fwd(
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 beta,
    .param .u64 y,
    .param .u64 mean_out,
    .param .u64 rstd_out,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups,
    .param .f32 eps
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<12>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];
    ld.param.f32 %f9, [eps];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;

    div.u32 %r10, %r2, %r5;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;

    mul.lo.u32 %r13, %r9, %r10;
    mad.lo.u32 %r14, %r8, %r2, %r13;
    mul.lo.u32 %r15, %r14, %r11;

    ld.param.u64 %rd1, [x];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gf_sum_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gf_sum_done;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd7, %r17, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f1, %f1, %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r16, %r16, 256;
    bra gf_sum_loop;
gf_sum_done:

    mov.u64 %rd9, sbuf;
    mul.wide.u32 %rd10, %r7, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.shared.f32 [%rd11], %f1;
    add.u64 %rd12, %rd11, 1024;
    st.shared.f32 [%rd12], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gf_reduce_done;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r18, 0;
gf_red_loop:
    setp.ge.u32 %p2, %r18, 256;
    @%p2 bra gf_red_done;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd9, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.f32 %f4, %f4, %f3;
    add.u64 %rd15, %rd14, 1024;
    ld.shared.f32 %f6, [%rd15];
    add.f32 %f5, %f5, %f6;
    add.u32 %r18, %r18, 1;
    bra gf_red_loop;
gf_red_done:
    st.shared.f32 [%rd9], %f4;
    add.u64 %rd16, %rd9, 1024;
    st.shared.f32 [%rd16], %f5;
gf_reduce_done:
    bar.sync 0;

    ld.shared.f32 %f4, [%rd9];
    add.u64 %rd16, %rd9, 1024;
    ld.shared.f32 %f5, [%rd16];

    cvt.rn.f32.u32 %f6, %r12;
    div.rn.f32 %f7, %f4, %f6;
    div.rn.f32 %f8, %f5, %f6;
    mul.f32 %f3, %f7, %f7;
    sub.f32 %f8, %f8, %f3;
    add.f32 %f8, %f8, %f9;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, 0f3F800000, %f8;

    ld.param.u64 %rd17, [mean_out];
    ld.param.u64 %rd18, [rstd_out];
    mul.wide.u32 %rd19, %r6, 4;
    add.u64 %rd20, %rd17, %rd19;
    st.global.f32 [%rd20], %f7;
    add.u64 %rd21, %rd18, %rd19;
    st.global.f32 [%rd21], %f8;

    ld.param.u64 %rd2, [gamma];
    ld.param.u64 %rd3, [beta];
    ld.param.u64 %rd4, [y];

    mov.u32 %r16, %r7;
gf_norm_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gf_end;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd7, %r17, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd22, %r20, 4;
    add.u64 %rd23, %rd2, %rd22;
    ld.global.f32 %f10, [%rd23];
    add.u64 %rd23, %rd3, %rd22;
    ld.global.f32 %f11, [%rd23];

    sub.f32 %f3, %f3, %f7;
    mul.f32 %f3, %f3, %f8;
    mul.f32 %f3, %f3, %f10;
    add.f32 %f3, %f3, %f11;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f3;

    add.u32 %r16, %r16, 256;
    bra gf_norm_loop;
gf_end:
    ret;
}
"#;

pub const GN_BWD_DX_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_bwd_dx(
    .param .u64 dy,
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 mean_in,
    .param .u64 rstd_in,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<14>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;
    div.u32 %r10, %r2, %r5;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;
    mul.lo.u32 %r13, %r9, %r10;
    mad.lo.u32 %r14, %r8, %r2, %r13;
    mul.lo.u32 %r15, %r14, %r11;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [x];
    ld.param.u64 %rd3, [gamma];
    ld.param.u64 %rd4, [mean_in];
    ld.param.u64 %rd5, [rstd_in];
    ld.param.u64 %rd6, [dx];

    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f7, [%rd8];
    add.u64 %rd9, %rd5, %rd7;
    ld.global.f32 %f8, [%rd9];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gb1_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gb1_done;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd10, %r17, 4;
    add.u64 %rd11, %rd1, %rd10;
    ld.global.f32 %f3, [%rd11];
    add.u64 %rd12, %rd2, %rd10;
    ld.global.f32 %f4, [%rd12];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd14, %rd3, %rd13;
    ld.global.f32 %f5, [%rd14];

    sub.f32 %f6, %f4, %f7;
    mul.f32 %f6, %f6, %f8;
    mul.f32 %f9, %f3, %f5;
    add.f32 %f1, %f1, %f9;
    fma.rn.f32 %f2, %f9, %f6, %f2;

    add.u32 %r16, %r16, 256;
    bra gb1_loop;
gb1_done:

    mov.u64 %rd15, sbuf;
    mul.wide.u32 %rd16, %r7, 4;
    add.u64 %rd17, %rd15, %rd16;
    st.shared.f32 [%rd17], %f1;
    add.u64 %rd18, %rd17, 1024;
    st.shared.f32 [%rd18], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gb_reduce_done;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r18, 0;
gb_red_loop:
    setp.ge.u32 %p2, %r18, 256;
    @%p2 bra gb_red_done;
    mul.wide.u32 %rd19, %r18, 4;
    add.u64 %rd20, %rd15, %rd19;
    ld.shared.f32 %f3, [%rd20];
    add.f32 %f10, %f10, %f3;
    add.u64 %rd21, %rd20, 1024;
    ld.shared.f32 %f4, [%rd21];
    add.f32 %f11, %f11, %f4;
    add.u32 %r18, %r18, 1;
    bra gb_red_loop;
gb_red_done:
    st.shared.f32 [%rd15], %f10;
    add.u64 %rd22, %rd15, 1024;
    st.shared.f32 [%rd22], %f11;
gb_reduce_done:
    bar.sync 0;

    ld.shared.f32 %f10, [%rd15];
    add.u64 %rd22, %rd15, 1024;
    ld.shared.f32 %f11, [%rd22];

    cvt.rn.f32.u32 %f12, %r12;

    mov.u32 %r16, %r7;
gb2_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gb_end;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd10, %r17, 4;
    add.u64 %rd11, %rd1, %rd10;
    ld.global.f32 %f3, [%rd11];
    add.u64 %rd12, %rd2, %rd10;
    ld.global.f32 %f4, [%rd12];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd13, %r20, 4;
    add.u64 %rd14, %rd3, %rd13;
    ld.global.f32 %f5, [%rd14];

    sub.f32 %f6, %f4, %f7;
    mul.f32 %f6, %f6, %f8;
    mul.f32 %f9, %f3, %f5;

    fma.rn.f32 %f13, %f6, %f11, %f10;
    div.rn.f32 %f13, %f13, %f12;
    sub.f32 %f13, %f9, %f13;
    mul.f32 %f13, %f13, %f8;

    add.u64 %rd23, %rd6, %rd10;
    st.global.f32 [%rd23], %f13;

    add.u32 %r16, %r16, 256;
    bra gb2_loop;
gb_end:
    ret;
}
"#;

pub const GN_BWD_PARAMS_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_bwd_params(
    .param .u64 dy,
    .param .u64 x,
    .param .u64 mean_in,
    .param .u64 rstd_in,
    .param .u64 dgamma,
    .param .u64 dbeta,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<26>;
    .reg .f32 %f<14>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r10, %r2, %r5;
    div.u32 %r9, %r6, %r10;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r1, %r11;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [x];
    ld.param.u64 %rd3, [mean_in];
    ld.param.u64 %rd4, [rstd_in];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gp_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gp_done;

    div.u32 %r17, %r16, %r11;
    rem.u32 %r18, %r16, %r11;
    mad.lo.u32 %r19, %r17, %r2, %r6;
    mad.lo.u32 %r20, %r19, %r11, %r18;

    mul.wide.u32 %rd5, %r20, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f3, [%rd6];
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f4, [%rd7];

    mad.lo.u32 %r21, %r17, %r5, %r9;
    mul.wide.u32 %rd8, %r21, 4;
    add.u64 %rd9, %rd3, %rd8;
    ld.global.f32 %f5, [%rd9];
    add.u64 %rd10, %rd4, %rd8;
    ld.global.f32 %f6, [%rd10];

    sub.f32 %f7, %f4, %f5;
    mul.f32 %f7, %f7, %f6;
    fma.rn.f32 %f1, %f3, %f7, %f1;
    add.f32 %f2, %f2, %f3;

    add.u32 %r16, %r16, 256;
    bra gp_loop;
gp_done:

    mov.u64 %rd15, sbuf;
    mul.wide.u32 %rd16, %r7, 4;
    add.u64 %rd17, %rd15, %rd16;
    st.shared.f32 [%rd17], %f1;
    add.u64 %rd18, %rd17, 1024;
    st.shared.f32 [%rd18], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gp_reduce_done;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r22, 0;
gp_red_loop:
    setp.ge.u32 %p2, %r22, 256;
    @%p2 bra gp_red_done;
    mul.wide.u32 %rd19, %r22, 4;
    add.u64 %rd20, %rd15, %rd19;
    ld.shared.f32 %f3, [%rd20];
    add.f32 %f10, %f10, %f3;
    add.u64 %rd21, %rd20, 1024;
    ld.shared.f32 %f4, [%rd21];
    add.f32 %f11, %f11, %f4;
    add.u32 %r22, %r22, 1;
    bra gp_red_loop;
gp_red_done:
    ld.param.u64 %rd22, [dgamma];
    ld.param.u64 %rd23, [dbeta];
    mul.wide.u32 %rd24, %r6, 4;
    add.u64 %rd25, %rd22, %rd24;
    st.global.f32 [%rd25], %f10;
    add.u64 %rd25, %rd23, %rd24;
    st.global.f32 [%rd25], %f11;
gp_reduce_done:
    ret;
}
"#;


/// y = x * sigmoid(x), elementwise.
pub fn silu(gpu: &Gpu, x: &[f32]) -> Result<Vec<f32>, String> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let module = gpu.module(SILU_FWD_PTX)?;
    let func = module.function("silu_fwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut n: u32 = x.len() as u32;
    let mut params: [*mut c_void; 3] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, x.len(), &mut params)?;
    by.to_vec()
}

/// dL/dx for y = silu(x), given dL/dy.
pub fn silu_bwd(gpu: &Gpu, x: &[f32], dy: &[f32]) -> Result<Vec<f32>, String> {
    if x.len() != dy.len() {
        return Err("silu_bwd: length mismatch".to_string());
    }
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let module = gpu.module(SILU_BWD_PTX)?;
    let func = module.function("silu_bwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pdy: CUdeviceptr = bdy.ptr();
    let mut pdx: CUdeviceptr = bdx.ptr();
    let mut n: u32 = x.len() as u32;
    let mut params: [*mut c_void; 4] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut n as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, x.len(), &mut params)?;
    bdx.to_vec()
}

/// GroupNorm forward. x: (n, c, h, wd), gamma/beta: (c), `groups` divides c.
/// Returns (y, mean, rstd) with mean/rstd of shape (n * groups).
pub fn group_norm_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || gamma.len() != c || beta.len() != c {
        return Err("group_norm_fwd: bad shapes".to_string());
    }
    if c % groups != 0 {
        return Err("group_norm_fwd: groups must divide channels".to_string());
    }
    let ng = n * groups;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let bmean = Buffer::zeros(gpu, ng)?;
    let brstd = Buffer::zeros(gpu, ng)?;

    let module = gpu.module(GN_FWD_PTX)?;
    let func = module.function("gn_fwd")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pm: CUdeviceptr = bmean.ptr();
    let mut pr: CUdeviceptr = brstd.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;

    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];

    func.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params)?;

    Ok((by.to_vec()?, bmean.to_vec()?, brstd.to_vec()?))
}

/// GroupNorm backward: given dy, x, gamma and the saved mean/rstd returns (dx, dgamma, dbeta).
pub fn group_norm_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != x.len() || x.len() != n * c * h * wd || gamma.len() != c {
        return Err("group_norm_bwd: bad shapes".to_string());
    }
    let ng = n * groups;
    if mean.len() != ng || rstd.len() != ng {
        return Err("group_norm_bwd: mean/rstd length must be n*groups".to_string());
    }

    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bmean = Buffer::from_slice(gpu, mean)?;
    let brstd = Buffer::from_slice(gpu, rstd)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    // dX
    let m_dx = gpu.module(GN_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_g: CUdeviceptr = bg.ptr();
    let mut p_mean: CUdeviceptr = bmean.ptr();
    let mut p_rstd: CUdeviceptr = brstd.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    // dgamma, dbeta
    let m_p = gpu.module(GN_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_bwd_params")?;
    let mut p_dg: CUdeviceptr = bdg.ptr();
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_p: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)?;

    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}


// ---------------------------------------------------------------- m8: attention

pub const ATTN_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry attn_fwd(
    .param .u64 q,
    .param .u64 k,
    .param .u64 v,
    .param .u64 out,
    .param .u32 bh,
    .param .u32 n,
    .param .u32 d,
    .param .f32 scale
)
.maxntid 128
{
    .shared .align 4 .f32 srow[256];
    .shared .align 4 .f32 sred[128];

    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<14>;

    ld.param.u32 %r1, [bh];
    ld.param.u32 %r2, [n];
    ld.param.u32 %r3, [d];
    ld.param.f32 %f11, [scale];
    ld.param.u64 %rd1, [q];
    ld.param.u64 %rd2, [k];
    ld.param.u64 %rd3, [v];
    ld.param.u64 %rd4, [out];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;

    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r4, %r7;
    @%p1 bra af_end;

    rem.u32 %r8, %r4, %r2;
    div.u32 %r9, %r4, %r2;

    mad.lo.u32 %r10, %r9, %r2, %r8;
    mul.lo.u32 %r10, %r10, %r3;
    mul.lo.u32 %r11, %r9, %r2;
    mul.lo.u32 %r11, %r11, %r3;

    mov.u64 %rd5, srow;
    mov.u64 %rd6, sred;

    mov.f32 %f10, 0fFF800000;
    mov.u32 %r12, %r5;
af_sj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra af_sj_done;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
af_se:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra af_se_done;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra af_se;
af_se_done:
    mul.f32 %f1, %f1, %f11;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    st.shared.f32 [%rd12], %f1;
    max.f32 %f10, %f10, %f1;
    add.u32 %r12, %r12, 128;
    bra af_sj;
af_sj_done:

    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    st.shared.f32 [%rd12], %f10;
    bar.sync 0;
    mov.u32 %r17, 64;
af_mx:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra af_mx_done;
    setp.lt.u32 %p2, %r5, %r17;
    @!%p2 bra af_mx_skip;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u32 %r18, %r5, %r17;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.shared.f32 %f3, [%rd14];
    max.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd12], %f2;
af_mx_skip:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra af_mx;
af_mx_done:
    ld.shared.f32 %f10, [%rd6];
    bar.sync 0;

    mov.f32 %f9, 0f00000000;
    mov.u32 %r12, %r5;
af_ej:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra af_ej_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f1, [%rd12];
    sub.f32 %f1, %f1, %f10;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    st.shared.f32 [%rd12], %f1;
    add.f32 %f9, %f9, %f1;
    add.u32 %r12, %r12, 128;
    bra af_ej;
af_ej_done:

    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    st.shared.f32 [%rd12], %f9;
    bar.sync 0;
    mov.u32 %r17, 64;
af_sm:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra af_sm_done;
    setp.lt.u32 %p2, %r5, %r17;
    @!%p2 bra af_sm_skip;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u32 %r18, %r5, %r17;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd12], %f2;
af_sm_skip:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra af_sm;
af_sm_done:
    ld.shared.f32 %f9, [%rd6];
    bar.sync 0;

    mov.u32 %r12, %r5;
af_nj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra af_nj_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f1, [%rd12];
    div.rn.f32 %f1, %f1, %f9;
    st.shared.f32 [%rd12], %f1;
    add.u32 %r12, %r12, 128;
    bra af_nj;
af_nj_done:
    bar.sync 0;

    mov.u32 %r13, %r5;
af_oe:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra af_end;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, 0;
af_oj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra af_oj_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f2, [%rd12];
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r12, %r12, 1;
    bra af_oj;
af_oj_done:
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f1;
    add.u32 %r13, %r13, 128;
    bra af_oe;
af_end:
    ret;
}
"#;

pub const ATTN_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry attn_bwd(
    .param .u64 q,
    .param .u64 k,
    .param .u64 v,
    .param .u64 dout,
    .param .u64 dq,
    .param .u64 dk,
    .param .u64 dv,
    .param .u32 bh,
    .param .u32 n,
    .param .u32 d,
    .param .f32 scale
)
.maxntid 128
{
    .shared .align 4 .f32 srow[256];
    .shared .align 4 .f32 drow[256];
    .shared .align 4 .f32 sred[128];

    .reg .pred %p<4>;
    .reg .b32 %r<28>;
    .reg .b64 %rd<22>;
    .reg .f32 %f<16>;

    ld.param.u32 %r1, [bh];
    ld.param.u32 %r2, [n];
    ld.param.u32 %r3, [d];
    ld.param.f32 %f11, [scale];
    ld.param.u64 %rd1, [q];
    ld.param.u64 %rd2, [k];
    ld.param.u64 %rd3, [v];
    ld.param.u64 %rd4, [dout];
    ld.param.u64 %rd16, [dq];
    ld.param.u64 %rd17, [dk];
    ld.param.u64 %rd18, [dv];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;

    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r4, %r7;
    @%p1 bra ab_end;

    rem.u32 %r8, %r4, %r2;
    div.u32 %r9, %r4, %r2;

    mad.lo.u32 %r10, %r9, %r2, %r8;
    mul.lo.u32 %r10, %r10, %r3;
    mul.lo.u32 %r11, %r9, %r2;
    mul.lo.u32 %r11, %r11, %r3;

    mov.u64 %rd5, srow;
    mov.u64 %rd6, sred;
    mov.u64 %rd15, drow;

    mov.f32 %f10, 0fFF800000;
    mov.u32 %r12, %r5;
ab_sj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_sj_done;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
ab_se:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra ab_se_done;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd19, %rd2, %rd9;
    ld.global.f32 %f3, [%rd19];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra ab_se;
ab_se_done:
    mul.f32 %f1, %f1, %f11;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    st.shared.f32 [%rd12], %f1;
    max.f32 %f10, %f10, %f1;
    add.u32 %r12, %r12, 128;
    bra ab_sj;
ab_sj_done:

    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    st.shared.f32 [%rd12], %f10;
    bar.sync 0;
    mov.u32 %r17, 64;
ab_mx:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra ab_mx_done;
    setp.lt.u32 %p2, %r5, %r17;
    @!%p2 bra ab_mx_skip;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u32 %r18, %r5, %r17;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.shared.f32 %f3, [%rd14];
    max.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd12], %f2;
ab_mx_skip:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra ab_mx;
ab_mx_done:
    ld.shared.f32 %f10, [%rd6];
    bar.sync 0;

    mov.f32 %f9, 0f00000000;
    mov.u32 %r12, %r5;
ab_ej:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_ej_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f1, [%rd12];
    sub.f32 %f1, %f1, %f10;
    mul.f32 %f1, %f1, 0f3FB8AA3B;
    ex2.approx.f32 %f1, %f1;
    st.shared.f32 [%rd12], %f1;
    add.f32 %f9, %f9, %f1;
    add.u32 %r12, %r12, 128;
    bra ab_ej;
ab_ej_done:

    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    st.shared.f32 [%rd12], %f9;
    bar.sync 0;
    mov.u32 %r17, 64;
ab_sm:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra ab_sm_done;
    setp.lt.u32 %p2, %r5, %r17;
    @!%p2 bra ab_sm_skip;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u32 %r18, %r5, %r17;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd12], %f2;
ab_sm_skip:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra ab_sm;
ab_sm_done:
    ld.shared.f32 %f9, [%rd6];
    bar.sync 0;

    mov.u32 %r12, %r5;
ab_nj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_nj_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f1, [%rd12];
    div.rn.f32 %f1, %f1, %f9;
    st.shared.f32 [%rd12], %f1;
    add.u32 %r12, %r12, 128;
    bra ab_nj;
ab_nj_done:
    bar.sync 0;

    // dP[j] = sum_e dout[i][e] * v[j][e]
    mov.u32 %r12, %r5;
ab_dp:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_dp_done;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
ab_dpe:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra ab_dpe_done;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f2, [%rd8];
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd19, %rd3, %rd9;
    ld.global.f32 %f3, [%rd19];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra ab_dpe;
ab_dpe_done:
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd15, %rd11;
    st.shared.f32 [%rd12], %f1;
    add.u32 %r12, %r12, 128;
    bra ab_dp;
ab_dp_done:
    bar.sync 0;

    // rowsum = sum_j p[j] * dP[j]
    mov.f32 %f9, 0f00000000;
    mov.u32 %r12, %r5;
ab_rs:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_rs_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u64 %rd13, %rd15, %rd11;
    ld.shared.f32 %f3, [%rd13];
    fma.rn.f32 %f9, %f2, %f3, %f9;
    add.u32 %r12, %r12, 128;
    bra ab_rs;
ab_rs_done:

    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    st.shared.f32 [%rd12], %f9;
    bar.sync 0;
    mov.u32 %r17, 64;
ab_rsm:
    setp.eq.u32 %p1, %r17, 0;
    @%p1 bra ab_rsm_done;
    setp.lt.u32 %p2, %r5, %r17;
    @!%p2 bra ab_rsm_skip;
    mul.wide.u32 %rd11, %r5, 4;
    add.u64 %rd12, %rd6, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u32 %r18, %r5, %r17;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd6, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.f32 %f2, %f2, %f3;
    st.shared.f32 [%rd12], %f2;
ab_rsm_skip:
    bar.sync 0;
    shr.u32 %r17, %r17, 1;
    bra ab_rsm;
ab_rsm_done:
    ld.shared.f32 %f9, [%rd6];
    bar.sync 0;

    // dS[j] = p[j] * (dP[j] - rowsum)
    mov.u32 %r12, %r5;
ab_ds:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_ds_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f2, [%rd12];
    add.u64 %rd13, %rd15, %rd11;
    ld.shared.f32 %f3, [%rd13];
    sub.f32 %f3, %f3, %f9;
    mul.f32 %f3, %f2, %f3;
    st.shared.f32 [%rd13], %f3;
    add.u32 %r12, %r12, 128;
    bra ab_ds;
ab_ds_done:
    bar.sync 0;

    // dQ[i][e] = scale * sum_j dS[j] * k[j][e]
    mov.u32 %r13, %r5;
ab_dq:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra ab_dq_done;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r12, 0;
ab_dqj:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_dqj_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd13, %rd15, %rd11;
    ld.shared.f32 %f2, [%rd13];
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd19, %rd2, %rd9;
    ld.global.f32 %f3, [%rd19];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r12, %r12, 1;
    bra ab_dqj;
ab_dqj_done:
    mul.f32 %f1, %f1, %f11;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd16, %rd7;
    st.global.f32 [%rd8], %f1;
    add.u32 %r13, %r13, 128;
    bra ab_dq;
ab_dq_done:

    // dK[j][e] += scale * dS[j] * q[i][e]   (atomics)
    mov.u32 %r12, %r5;
ab_dk:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_dk_done;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd13, %rd15, %rd11;
    ld.shared.f32 %f2, [%rd13];
    mul.f32 %f2, %f2, %f11;
    mov.u32 %r13, 0;
ab_dke:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra ab_dk_next;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f4, %f2, %f3;
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd19, %rd17, %rd9;
    atom.global.add.f32 %f5, [%rd19], %f4;
    add.u32 %r13, %r13, 1;
    bra ab_dke;
ab_dk_next:
    add.u32 %r12, %r12, 128;
    bra ab_dk;
ab_dk_done:

    // dV[j][e] += p[j] * dout[i][e]   (atomics)
    mov.u32 %r12, %r5;
ab_dv:
    setp.ge.u32 %p1, %r12, %r2;
    @%p1 bra ab_end;
    mul.wide.u32 %rd11, %r12, 4;
    add.u64 %rd12, %rd5, %rd11;
    ld.shared.f32 %f2, [%rd12];
    mov.u32 %r13, 0;
ab_dve:
    setp.ge.u32 %p1, %r13, %r3;
    @%p1 bra ab_dv_next;
    add.u32 %r14, %r10, %r13;
    mul.wide.u32 %rd7, %r14, 4;
    add.u64 %rd8, %rd4, %rd7;
    ld.global.f32 %f3, [%rd8];
    mul.f32 %f4, %f2, %f3;
    mad.lo.u32 %r15, %r12, %r3, %r13;
    add.u32 %r16, %r11, %r15;
    mul.wide.u32 %rd9, %r16, 4;
    add.u64 %rd19, %rd18, %rd9;
    atom.global.add.f32 %f5, [%rd19], %f4;
    add.u32 %r13, %r13, 1;
    bra ab_dve;
ab_dv_next:
    add.u32 %r12, %r12, 128;
    bra ab_dv;
ab_end:
    ret;
}
"#;

pub const ADAMW_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry adamw_step(
    .param .u64 p,
    .param .u64 g,
    .param .u64 m,
    .param .u64 v,
    .param .u32 n,
    .param .f32 lr,
    .param .f32 b1,
    .param .f32 b2,
    .param .f32 eps,
    .param .f32 wd,
    .param .f32 bc1,
    .param .f32 bc2
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<24>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra aw_end;

    ld.param.u64 %rd1, [p];
    ld.param.u64 %rd2, [g];
    ld.param.u64 %rd3, [m];
    ld.param.u64 %rd4, [v];
    ld.param.f32 %f5, [lr];
    ld.param.f32 %f6, [b1];
    ld.param.f32 %f7, [b2];
    ld.param.f32 %f8, [eps];
    ld.param.f32 %f9, [wd];
    ld.param.f32 %f10, [bc1];
    ld.param.f32 %f11, [bc2];

    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd1, %rd5;
    ld.global.f32 %f1, [%rd6];
    add.u64 %rd7, %rd2, %rd5;
    ld.global.f32 %f2, [%rd7];
    add.u64 %rd8, %rd3, %rd5;
    ld.global.f32 %f3, [%rd8];
    add.u64 %rd9, %rd4, %rd5;
    ld.global.f32 %f4, [%rd9];

    sub.f32 %f12, 0f3F800000, %f6;
    mul.f32 %f13, %f6, %f3;
    fma.rn.f32 %f13, %f12, %f2, %f13;

    sub.f32 %f14, 0f3F800000, %f7;
    mul.f32 %f15, %f7, %f4;
    mul.f32 %f16, %f2, %f2;
    fma.rn.f32 %f15, %f14, %f16, %f15;

    div.rn.f32 %f17, %f13, %f10;
    div.rn.f32 %f18, %f15, %f11;
    sqrt.rn.f32 %f19, %f18;
    add.f32 %f19, %f19, %f8;
    div.rn.f32 %f20, %f17, %f19;

    mul.f32 %f21, %f5, %f9;
    sub.f32 %f21, 0f3F800000, %f21;
    mul.f32 %f1, %f1, %f21;
    mul.f32 %f22, %f5, %f20;
    sub.f32 %f1, %f1, %f22;
    st.global.f32 [%rd6], %f1;

    st.global.f32 [%rd8], %f13;
    st.global.f32 [%rd9], %f15;

aw_end:
    ret;
}
"#;

pub const EMA_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry ema_update(
    .param .u64 shadow,
    .param .u64 src,
    .param .u32 n,
    .param .f32 decay
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra em_end;

    ld.param.u64 %rd1, [shadow];
    ld.param.u64 %rd2, [src];
    ld.param.f32 %f1, [decay];

    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.u64 %rd5, %rd2, %rd3;
    ld.global.f32 %f3, [%rd5];

    sub.f32 %f4, 0f3F800000, %f1;
    mul.f32 %f2, %f2, %f1;
    fma.rn.f32 %f2, %f3, %f4, %f2;
    st.global.f32 [%rd4], %f2;

em_end:
    ret;
}
"#;

pub const DDIM_STEP_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry ddim_step(
    .param .u64 x,
    .param .u64 eps,
    .param .u64 out,
    .param .u32 n,
    .param .f32 s_one_minus_at,
    .param .f32 s_inv_sqrt_at,
    .param .f32 s_sqrt_ap,
    .param .f32 s_one_minus_ap,
    .param .u32 clip
)
.maxntid 256
{
    .reg .pred %p<3>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<12>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra dd_end;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [eps];
    ld.param.u64 %rd3, [out];
    ld.param.f32 %f1, [s_one_minus_at];
    ld.param.f32 %f2, [s_inv_sqrt_at];
    ld.param.f32 %f3, [s_sqrt_ap];
    ld.param.f32 %f4, [s_one_minus_ap];
    ld.param.u32 %r6, [clip];

    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f5, [%rd5];
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f6, [%rd6];

    mul.f32 %f9, %f1, %f6;
    sub.f32 %f7, %f5, %f9;
    mul.f32 %f7, %f7, %f2;

    setp.eq.u32 %p2, %r6, 0;
    @%p2 bra dd_noclip;
    max.f32 %f7, %f7, 0fBF800000;
    min.f32 %f7, %f7, 0f3F800000;
dd_noclip:

    mul.f32 %f8, %f3, %f7;
    fma.rn.f32 %f8, %f4, %f6, %f8;

    add.u64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f8;

dd_end:
    ret;
}
"#;


const ATTN_MAX_N: usize = 256;

/// Scaled dot-product attention forward.
/// q, k, v, out: (bh, n, d) with `bh` = batch * heads. scale is normally 1/sqrt(d).
pub fn attention_fwd(
    gpu: &Gpu,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    bh: usize,
    n: usize,
    d: usize,
) -> Result<Vec<f32>, String> {
    if q.len() != bh * n * d || k.len() != q.len() || v.len() != q.len() {
        return Err("attention_fwd: bad shapes".to_string());
    }
    if n > ATTN_MAX_N {
        return Err(format!("attention_fwd: n={n} exceeds the {ATTN_MAX_N} row buffer"));
    }
    let scale = 1.0f32 / (d as f32).sqrt();
    let bq = Buffer::from_slice(gpu, q)?;
    let bk = Buffer::from_slice(gpu, k)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let bo = Buffer::zeros(gpu, q.len())?;
    let module = gpu.module(ATTN_FWD_PTX)?;
    let func = module.function("attn_fwd")?;
    let mut pq: CUdeviceptr = bq.ptr();
    let mut pk: CUdeviceptr = bk.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut po: CUdeviceptr = bo.ptr();
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 8] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    bo.to_vec()
}

/// Attention backward: given dOut returns (dQ, dK, dV).
pub fn attention_bwd(
    gpu: &Gpu,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    dout: &[f32],
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if q.len() != bh * n * d || k.len() != q.len() || v.len() != q.len() || dout.len() != q.len() {
        return Err("attention_bwd: bad shapes".to_string());
    }
    if n > ATTN_MAX_N {
        return Err(format!("attention_bwd: n={n} exceeds the {ATTN_MAX_N} row buffer"));
    }
    let scale = 1.0f32 / (d as f32).sqrt();
    let bq = Buffer::from_slice(gpu, q)?;
    let bk = Buffer::from_slice(gpu, k)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let bdo = Buffer::from_slice(gpu, dout)?;
    let bdq = Buffer::zeros(gpu, q.len())?;
    let bdk = Buffer::zeros(gpu, q.len())?;
    let bdv = Buffer::zeros(gpu, q.len())?;
    let module = gpu.module(ATTN_BWD_PTX)?;
    let func = module.function("attn_bwd")?;
    let mut pq: CUdeviceptr = bq.ptr();
    let mut pk: CUdeviceptr = bk.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut pdo: CUdeviceptr = bdo.ptr();
    let mut pdq: CUdeviceptr = bdq.ptr();
    let mut pdk: CUdeviceptr = bdk.ptr();
    let mut pdv: CUdeviceptr = bdv.ptr();
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 11] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pdo as *mut CUdeviceptr as *mut c_void,
        &mut pdq as *mut CUdeviceptr as *mut c_void,
        &mut pdk as *mut CUdeviceptr as *mut c_void,
        &mut pdv as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    Ok((bdq.to_vec()?, bdk.to_vec()?, bdv.to_vec()?))
}

// ---------------------------------------------------------------- m10: AdamW + EMA

/// One AdamW step, in place on `p` and on the two moments.
/// Matches torch.optim.AdamW: p *= (1 - lr*wd); p -= lr * mhat / (sqrt(vhat) + eps).
pub fn adamw_step(
    gpu: &Gpu,
    p: &mut [f32],
    g: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
) -> Result<(), String> {
    let n = p.len();
    if g.len() != n || m.len() != n || v.len() != n {
        return Err("adamw_step: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(());
    }
    let bp = Buffer::from_slice(gpu, p)?;
    let bg = Buffer::from_slice(gpu, g)?;
    let bm = Buffer::from_slice(gpu, m)?;
    let bv = Buffer::from_slice(gpu, v)?;
    let module = gpu.module(ADAMW_PTX)?;
    let func = module.function("adamw_step")?;

    let mut pp: CUdeviceptr = bp.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pm: CUdeviceptr = bm.ptr();
    let mut pv: CUdeviceptr = bv.ptr();
    let mut pn: u32 = n as u32;
    let mut plr: f32 = lr;
    let mut pb1: f32 = b1;
    let mut pb2: f32 = b2;
    let mut peps: f32 = eps;
    let mut pwd: f32 = wd;
    let mut pbc1: f32 = 1.0 - b1.powi(step as i32);
    let mut pbc2: f32 = 1.0 - b2.powi(step as i32);

    let mut params: [*mut c_void; 12] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut plr as *mut f32 as *mut c_void,
        &mut pb1 as *mut f32 as *mut c_void,
        &mut pb2 as *mut f32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut pwd as *mut f32 as *mut c_void,
        &mut pbc1 as *mut f32 as *mut c_void,
        &mut pbc2 as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;

    p.copy_from_slice(&bp.to_vec()?);
    m.copy_from_slice(&bm.to_vec()?);
    v.copy_from_slice(&bv.to_vec()?);
    Ok(())
}

/// shadow = decay * shadow + (1 - decay) * src, in place on `shadow`.
pub fn ema_update(gpu: &Gpu, shadow: &mut [f32], src: &[f32], decay: f32) -> Result<(), String> {
    let n = shadow.len();
    if src.len() != n {
        return Err("ema_update: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(());
    }
    let bs = Buffer::from_slice(gpu, shadow)?;
    let bsrc = Buffer::from_slice(gpu, src)?;
    let module = gpu.module(EMA_PTX)?;
    let func = module.function("ema_update")?;
    let mut ps: CUdeviceptr = bs.ptr();
    let mut psrc: CUdeviceptr = bsrc.ptr();
    let mut pn: u32 = n as u32;
    let mut pdecay: f32 = decay;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut psrc as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdecay as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;
    shadow.copy_from_slice(&bs.to_vec()?);
    Ok(())
}

// ---------------------------------------------------------------- m11: DDIM step

/// One DDIM step (eta = 0): x_prev = sqrt(a_prev) * clamp(x0) + sqrt(1 - a_prev) * eps,
/// with x0 = (x - sqrt(1 - a_t) * eps) / sqrt(a_t).
pub fn ddim_step(
    gpu: &Gpu,
    x: &[f32],
    eps: &[f32],
    alpha_t: f32,
    alpha_prev: f32,
    clip: bool,
) -> Result<Vec<f32>, String> {
    let n = x.len();
    if eps.len() != n {
        return Err("ddim_step: bad shapes".to_string());
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let be = Buffer::from_slice(gpu, eps)?;
    let bo = Buffer::zeros(gpu, n)?;
    let module = gpu.module(DDIM_STEP_PTX)?;
    let func = module.function("ddim_step")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pe: CUdeviceptr = be.ptr();
    let mut po: CUdeviceptr = bo.ptr();
    let mut pn: u32 = n as u32;
    let mut s1: f32 = (1.0 - alpha_t).sqrt();
    let mut s2: f32 = 1.0 / alpha_t.sqrt();
    let mut s3: f32 = alpha_prev.sqrt();
    let mut s4: f32 = (1.0 - alpha_prev).sqrt();
    let mut pclip: u32 = if clip { 1 } else { 0 };

    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pe as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut s1 as *mut f32 as *mut c_void,
        &mut s2 as *mut f32 as *mut c_void,
        &mut s3 as *mut f32 as *mut c_void,
        &mut s4 as *mut f32 as *mut c_void,
        &mut pclip as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)?;
    bo.to_vec()
}

/// Full DDIM loop: `seq` is the list of timesteps (descending), `eps_fn(x, t)` predicts
/// the noise. The last step returns x0.
pub fn ddim_sample<F>(
    gpu: &Gpu,
    x_t: &[f32],
    seq: &[usize],
    alphas_cumprod: &[f64],
    eps_fn: F,
    clip: bool,
) -> Result<Vec<f32>, String>
where
    F: Fn(&[f32], usize) -> Vec<f32>,
{
    let mut x = x_t.to_vec();
    for i in 0..seq.len() {
        let t = seq[i];
        let eps = eps_fn(&x, t);
        if i + 1 == seq.len() {
            let a = alphas_cumprod[t] as f32;
            let s1 = (1.0 - a).sqrt();
            let s2 = 1.0 / a.sqrt();
            return Ok(x
                .iter()
                .zip(&eps)
                .map(|(xv, e)| {
                    let v = (xv - s1 * e) * s2;
                    if clip {
                        v.clamp(-1.0, 1.0)
                    } else {
                        v
                    }
                })
                .collect());
        }
        let t_prev = seq[i + 1];
        x = ddim_step(
            gpu,
            &x,
            &eps,
            alphas_cumprod[t] as f32,
            alphas_cumprod[t_prev] as f32,
            clip,
        )?;
    }
    Ok(x)
}


// ---------------------------------------------------------------- m9: UNet helpers

pub const CONV1X1_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 hw,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [cout];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    mul.lo.u32 %r9, %r1, %r4;
    mul.lo.u32 %r10, %r9, %r3;
    setp.ge.u32 %p1, %r8, %r10;
    @%p1 bra c1_end;

    rem.u32 %r11, %r8, %r3;
    div.u32 %r12, %r8, %r3;
    rem.u32 %r13, %r12, %r4;
    div.u32 %r14, %r12, %r4;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    mul.wide.u32 %rd5, %r13, 4;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];

    mov.u32 %r15, 0;
c1_loop:
    setp.ge.u32 %p1, %r15, %r2;
    @%p1 bra c1_store;
    mad.lo.u32 %r16, %r14, %r2, %r15;
    mad.lo.u32 %r17, %r16, %r3, %r11;
    mul.wide.u32 %rd7, %r17, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];
    mad.lo.u32 %r18, %r13, %r2, %r15;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r15, %r15, 1;
    bra c1_loop;
c1_store:
    mul.wide.u32 %rd11, %r8, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;
c1_end:
    ret;
}
"#;

pub const CONV3X3_S2_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [cout];

    shr.u32 %r6, %r3, 1;
    shr.u32 %r7, %r4, 1;

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    mul.lo.u32 %r12, %r1, %r5;
    mul.lo.u32 %r13, %r6, %r7;
    mul.lo.u32 %r14, %r12, %r13;
    setp.ge.u32 %p1, %r11, %r14;
    @%p1 bra cs_end;

    rem.u32 %r15, %r11, %r7;
    div.u32 %r16, %r11, %r7;
    rem.u32 %r17, %r16, %r6;
    div.u32 %r18, %r16, %r6;
    rem.u32 %r19, %r18, %r5;
    div.u32 %r20, %r18, %r5;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    mul.wide.u32 %rd5, %r19, 4;
    add.u64 %rd6, %rd3, %rd5;
    ld.global.f32 %f1, [%rd6];

    mov.u32 %r21, 0;
cs_ic:
    setp.ge.u32 %p1, %r21, %r2;
    @%p1 bra cs_store;

    mov.u32 %r22, 0;
cs_ky:
    setp.ge.u32 %p1, %r22, 3;
    @%p1 bra cs_ic_next;

    shl.b32 %r23, %r17, 1;
    add.u32 %r23, %r23, %r22;
    setp.lt.u32 %p2, %r23, 1;
    @%p2 bra cs_ky_next;
    sub.u32 %r23, %r23, 1;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra cs_ky_next;

    mov.u32 %r24, 0;
cs_kx:
    setp.ge.u32 %p1, %r24, 3;
    @%p1 bra cs_ky_next;

    shl.b32 %r25, %r15, 1;
    add.u32 %r25, %r25, %r24;
    setp.lt.u32 %p2, %r25, 1;
    @%p2 bra cs_kx_next;
    sub.u32 %r25, %r25, 1;
    setp.ge.u32 %p2, %r25, %r4;
    @%p2 bra cs_kx_next;

    mad.lo.u32 %r26, %r20, %r2, %r21;
    mad.lo.u32 %r27, %r26, %r3, %r23;
    mad.lo.u32 %r28, %r27, %r4, %r25;
    mul.wide.u32 %rd7, %r28, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f2, [%rd8];

    mad.lo.u32 %r29, %r19, %r2, %r21;
    mad.lo.u32 %r30, %r29, 3, %r22;
    mad.lo.u32 %r31, %r30, 3, %r24;
    mul.wide.u32 %rd9, %r31, 4;
    add.u64 %rd10, %rd2, %rd9;
    ld.global.f32 %f3, [%rd10];

    fma.rn.f32 %f1, %f2, %f3, %f1;

cs_kx_next:
    add.u32 %r24, %r24, 1;
    bra cs_kx;
cs_ky_next:
    add.u32 %r22, %r22, 1;
    bra cs_ky;
cs_ic_next:
    add.u32 %r21, %r21, 1;
    bra cs_ic;

cs_store:
    mul.wide.u32 %rd11, %r11, 4;
    add.u64 %rd12, %rd4, %rd11;
    st.global.f32 [%rd12], %f1;
cs_end:
    ret;
}
"#;

pub const UPSAMPLE2X_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry upsample2x(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<22>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];

    shl.b32 %r5, %r3, 1;
    shl.b32 %r6, %r4, 1;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mul.lo.u32 %r11, %r1, %r2;
    mul.lo.u32 %r12, %r5, %r6;
    mul.lo.u32 %r13, %r11, %r12;
    setp.ge.u32 %p1, %r10, %r13;
    @%p1 bra up_end;

    rem.u32 %r14, %r10, %r6;
    div.u32 %r15, %r10, %r6;
    rem.u32 %r16, %r15, %r5;
    div.u32 %r17, %r15, %r5;
    rem.u32 %r18, %r17, %r2;
    div.u32 %r19, %r17, %r2;

    shr.u32 %r16, %r16, 1;
    shr.u32 %r14, %r14, 1;

    mad.lo.u32 %r20, %r19, %r2, %r18;
    mad.lo.u32 %r20, %r20, %r3, %r16;
    mad.lo.u32 %r20, %r20, %r4, %r14;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    mul.wide.u32 %rd3, %r20, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
up_end:
    ret;
}
"#;

pub const NCHW_TO_BHND_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry nchw_to_bhnd(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 heads
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [heads];

    div.u32 %r6, %r2, %r5;
    mul.lo.u32 %r7, %r3, %r4;

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    mul.lo.u32 %r12, %r1, %r2;
    mul.lo.u32 %r12, %r12, %r7;
    setp.ge.u32 %p1, %r11, %r12;
    @%p1 bra nb_end;

    rem.u32 %r13, %r11, %r6;
    div.u32 %r14, %r11, %r6;
    rem.u32 %r15, %r14, %r7;
    div.u32 %r16, %r14, %r7;
    rem.u32 %r17, %r16, %r5;
    div.u32 %r18, %r16, %r5;

    div.u32 %r19, %r15, %r4;
    rem.u32 %r20, %r15, %r4;

    mad.lo.u32 %r21, %r18, %r2, 0;
    mad.lo.u32 %r22, %r17, %r6, %r13;
    add.u32 %r21, %r21, %r22;
    mad.lo.u32 %r21, %r21, %r3, %r19;
    mad.lo.u32 %r21, %r21, %r4, %r20;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    mul.wide.u32 %rd3, %r21, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
nb_end:
    ret;
}
"#;

pub const BHND_TO_NCHW_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry bhnd_to_nchw(
    .param .u64 x,
    .param .u64 y,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 heads
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [heads];

    div.u32 %r6, %r2, %r5;
    mul.lo.u32 %r7, %r3, %r4;

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    mul.lo.u32 %r12, %r1, %r2;
    mul.lo.u32 %r12, %r12, %r7;
    setp.ge.u32 %p1, %r11, %r12;
    @%p1 bra bn_end;

    rem.u32 %r13, %r11, %r4;
    div.u32 %r14, %r11, %r4;
    rem.u32 %r15, %r14, %r3;
    div.u32 %r16, %r14, %r3;
    rem.u32 %r17, %r16, %r2;
    div.u32 %r18, %r16, %r2;

    div.u32 %r19, %r17, %r6;
    rem.u32 %r20, %r17, %r6;

    mad.lo.u32 %r21, %r15, %r4, %r13;
    mad.lo.u32 %r22, %r18, %r5, %r19;
    mad.lo.u32 %r22, %r22, %r7, %r21;
    mad.lo.u32 %r22, %r22, %r6, %r20;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    mul.wide.u32 %rd3, %r22, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
bn_end:
    ret;
}
"#;


/// 1x1 convolution (NCHW): y[b, oc, i] = sum_ic w[oc, ic] * x[b, ic, i] + b[oc].
pub fn conv1x1(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let total = n * cout * hw;
    if x.len() != n * cin * hw || w.len() != cout * cin || b.len() != cout {
        return Err("conv1x1: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(CONV1X1_PTX)?;
    let func = module.function("conv1x1")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pw: CUdeviceptr = bw.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// 3x3 convolution, stride 2, padding 1. Output is (h/2, wd/2).
pub fn conv3x3_s2(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let total = n * cout * (h / 2) * (wd / 2);
    if x.len() != n * cin * h * wd || w.len() != cout * cin * 9 || b.len() != cout {
        return Err("conv3x3_s2: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(CONV3X3_S2_PTX)?;
    let func = module.function("conv3x3_s2")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pw: CUdeviceptr = bw.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// Nearest-neighbour 2x upsample of an NCHW tensor.
pub fn upsample2x(gpu: &Gpu, x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * c * 4 * h * wd;
    if x.len() != n * c * h * wd {
        return Err("upsample2x: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(UPSAMPLE2X_PTX)?;
    let func = module.function("upsample2x")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// (n, c, h, wd) -> (n * heads, h*wd, c/heads)
pub fn nchw_to_bhnd(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * c * h * wd || c % heads != 0 {
        return Err("nchw_to_bhnd: bad shapes".to_string());
    }
    let total = n * c * h * wd;
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(NCHW_TO_BHND_PTX)?;
    let func = module.function("nchw_to_bhnd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}

/// (n * heads, h*wd, c/heads) -> (n, c, h, wd)
pub fn bhnd_to_nchw(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * c * h * wd || c % heads != 0 {
        return Err("bhnd_to_nchw: bad shapes".to_string());
    }
    let total = n * c * h * wd;
    let bx = Buffer::from_slice(gpu, x)?;
    let by = Buffer::zeros(gpu, total)?;
    let module = gpu.module(BHND_TO_NCHW_PTX)?;
    let func = module.function("bhnd_to_nchw")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)?;
    by.to_vec()
}


// ---------------------------------------------------------------- m12: backward helpers

pub const CONV1X1_BWD_DX_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_bwd_dx(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 hw,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [cout];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    mul.lo.u32 %r9, %r1, %r2;
    mul.lo.u32 %r10, %r9, %r3;
    setp.ge.u32 %p1, %r8, %r10;
    @%p1 bra c1dx_end;

    rem.u32 %r11, %r8, %r3;
    div.u32 %r12, %r8, %r3;
    rem.u32 %r13, %r12, %r2;
    div.u32 %r14, %r12, %r2;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [dx];

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, 0;
c1dx_loop:
    setp.ge.u32 %p1, %r15, %r4;
    @%p1 bra c1dx_store;
    mad.lo.u32 %r16, %r15, %r2, %r13;
    mul.wide.u32 %rd4, %r16, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];
    mad.lo.u32 %r17, %r14, %r4, %r15;
    mad.lo.u32 %r17, %r17, %r3, %r11;
    mul.wide.u32 %rd6, %r17, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r15, %r15, 1;
    bra c1dx_loop;
c1dx_store:
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;
c1dx_end:
    ret;
}
"#;

pub const CONV1X1_BWD_W_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_bwd_w(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 hw,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [cout];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;

    mul.lo.u32 %r9, %r4, %r2;
    setp.ge.u32 %p1, %r8, %r9;
    @%p1 bra c1dw_end;

    div.u32 %r10, %r8, %r2;
    rem.u32 %r11, %r8, %r2;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];

    mul.lo.u32 %r12, %r1, %r3;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r13, 0;
c1dw_loop:
    setp.ge.u32 %p1, %r13, %r12;
    @%p1 bra c1dw_store;
    div.u32 %r14, %r13, %r3;
    rem.u32 %r15, %r13, %r3;
    mad.lo.u32 %r16, %r14, %r4, %r10;
    mad.lo.u32 %r16, %r16, %r3, %r15;
    mul.wide.u32 %rd4, %r16, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];
    mad.lo.u32 %r17, %r14, %r2, %r11;
    mad.lo.u32 %r17, %r17, %r3, %r15;
    mul.wide.u32 %rd6, %r17, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f3, [%rd7];
    fma.rn.f32 %f1, %f2, %f3, %f1;
    add.u32 %r13, %r13, 1;
    bra c1dw_loop;
c1dw_store:
    mul.wide.u32 %rd8, %r8, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;
c1dw_end:
    ret;
}
"#;

pub const CONV1X1_BWD_B_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_bwd_b(
    .param .u64 dy,
    .param .u64 db,
    .param .u32 n,
    .param .u32 hw,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [hw];
    ld.param.u32 %r3, [cout];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r3;
    @%p1 bra c1db_end;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [db];

    mul.lo.u32 %r8, %r1, %r2;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
c1db_loop:
    setp.ge.u32 %p1, %r9, %r8;
    @%p1 bra c1db_store;
    div.u32 %r10, %r9, %r2;
    rem.u32 %r11, %r9, %r2;
    mad.lo.u32 %r12, %r10, %r3, %r7;
    mad.lo.u32 %r12, %r12, %r2, %r11;
    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r9, %r9, 1;
    bra c1db_loop;
c1db_store:
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
c1db_end:
    ret;
}
"#;

pub const CONV3X3_S2_BWD_DX_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_bwd_dx(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [cout];

    shr.u32 %r6, %r3, 1;
    shr.u32 %r7, %r4, 1;

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    mul.lo.u32 %r12, %r1, %r5;
    mul.lo.u32 %r13, %r6, %r7;
    mul.lo.u32 %r14, %r12, %r13;
    setp.ge.u32 %p1, %r11, %r14;
    @%p1 bra s2dx_end;

    rem.u32 %r15, %r11, %r7;
    div.u32 %r16, %r11, %r7;
    rem.u32 %r17, %r16, %r6;
    div.u32 %r18, %r16, %r6;
    rem.u32 %r19, %r18, %r5;
    div.u32 %r20, %r18, %r5;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [dx];

    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];

    mov.u32 %r21, 0;
s2dx_ic:
    setp.ge.u32 %p1, %r21, %r2;
    @%p1 bra s2dx_end;

    mov.u32 %r22, 0;
s2dx_ky:
    setp.ge.u32 %p1, %r22, 3;
    @%p1 bra s2dx_ic_next;

    shl.b32 %r23, %r17, 1;
    add.u32 %r23, %r23, %r22;
    setp.lt.u32 %p2, %r23, 1;
    @%p2 bra s2dx_ky_next;
    sub.u32 %r23, %r23, 1;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra s2dx_ky_next;

    mov.u32 %r24, 0;
s2dx_kx:
    setp.ge.u32 %p1, %r24, 3;
    @%p1 bra s2dx_ky_next;

    shl.b32 %r25, %r15, 1;
    add.u32 %r25, %r25, %r24;
    setp.lt.u32 %p2, %r25, 1;
    @%p2 bra s2dx_kx_next;
    sub.u32 %r25, %r25, 1;
    setp.ge.u32 %p2, %r25, %r4;
    @%p2 bra s2dx_kx_next;

    mad.lo.u32 %r26, %r19, %r2, %r21;
    mad.lo.u32 %r27, %r26, 3, %r22;
    mad.lo.u32 %r28, %r27, 3, %r24;
    mul.wide.u32 %rd6, %r28, 4;
    add.u64 %rd7, %rd2, %rd6;
    ld.global.f32 %f2, [%rd7];

    mad.lo.u32 %r29, %r20, %r2, %r21;
    mad.lo.u32 %r30, %r29, %r3, %r23;
    mad.lo.u32 %r31, %r30, %r4, %r25;
    mul.wide.u32 %rd8, %r31, 4;
    add.u64 %rd9, %rd3, %rd8;
    mul.f32 %f3, %f1, %f2;
    atom.global.add.f32 %f4, [%rd9], %f3;

s2dx_kx_next:
    add.u32 %r24, %r24, 1;
    bra s2dx_kx;
s2dx_ky_next:
    add.u32 %r22, %r22, 1;
    bra s2dx_ky;
s2dx_ic_next:
    add.u32 %r21, %r21, 1;
    bra s2dx_ic;

s2dx_end:
    ret;
}
"#;

pub const CONV3X3_S2_BWD_W_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_bwd_w(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<6>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [cout];

    shr.u32 %r6, %r3, 1;
    shr.u32 %r7, %r4, 1;

    mov.u32 %r8, %ctaid.x;
    mov.u32 %r9, %ntid.x;
    mov.u32 %r10, %tid.x;
    mad.lo.u32 %r11, %r8, %r9, %r10;

    mul.lo.u32 %r12, %r5, %r2;
    mul.lo.u32 %r13, %r12, 9;
    setp.ge.u32 %p1, %r11, %r13;
    @%p1 bra s2dw_end;

    rem.u32 %r24, %r11, 3;
    div.u32 %r14, %r11, 3;
    rem.u32 %r22, %r14, 3;
    div.u32 %r15, %r14, 3;
    rem.u32 %r21, %r15, %r2;
    div.u32 %r19, %r15, %r2;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];

    mov.f32 %f1, 0f00000000;
    mov.u32 %r20, 0;
s2dw_b:
    setp.ge.u32 %p1, %r20, %r1;
    @%p1 bra s2dw_store;

    mov.u32 %r16, 0;
s2dw_oy:
    setp.ge.u32 %p1, %r16, %r6;
    @%p1 bra s2dw_b_next;

    shl.b32 %r23, %r16, 1;
    add.u32 %r23, %r23, %r22;
    setp.lt.u32 %p2, %r23, 1;
    @%p2 bra s2dw_oy_next;
    sub.u32 %r23, %r23, 1;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra s2dw_oy_next;

    mov.u32 %r17, 0;
s2dw_ox:
    setp.ge.u32 %p1, %r17, %r7;
    @%p1 bra s2dw_oy_next;

    shl.b32 %r25, %r17, 1;
    add.u32 %r25, %r25, %r24;
    setp.lt.u32 %p2, %r25, 1;
    @%p2 bra s2dw_ox_next;
    sub.u32 %r25, %r25, 1;
    setp.ge.u32 %p2, %r25, %r4;
    @%p2 bra s2dw_ox_next;

    mad.lo.u32 %r26, %r20, %r5, %r19;
    mad.lo.u32 %r27, %r26, %r6, %r16;
    mad.lo.u32 %r28, %r27, %r7, %r17;
    mul.wide.u32 %rd4, %r28, 4;
    add.u64 %rd5, %rd2, %rd4;
    ld.global.f32 %f2, [%rd5];

    mad.lo.u32 %r29, %r20, %r2, %r21;
    mad.lo.u32 %r30, %r29, %r3, %r23;
    mad.lo.u32 %r31, %r30, %r4, %r25;
    mul.wide.u32 %rd6, %r31, 4;
    add.u64 %rd7, %rd1, %rd6;
    ld.global.f32 %f3, [%rd7];

    fma.rn.f32 %f1, %f2, %f3, %f1;

s2dw_ox_next:
    add.u32 %r17, %r17, 1;
    bra s2dw_ox;
s2dw_oy_next:
    add.u32 %r16, %r16, 1;
    bra s2dw_oy;
s2dw_b_next:
    add.u32 %r20, %r20, 1;
    bra s2dw_b;

s2dw_store:
    mul.wide.u32 %rd8, %r11, 4;
    add.u64 %rd9, %rd3, %rd8;
    st.global.f32 [%rd9], %f1;
s2dw_end:
    ret;
}
"#;

pub const CONV3X3_S2_BWD_B_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_bwd_b(
    .param .u64 dy,
    .param .u64 db,
    .param .u32 n,
    .param .u32 hout,
    .param .u32 wout,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [hout];
    ld.param.u32 %r3, [wout];
    ld.param.u32 %r4, [cout];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ntid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r5, %r6, %r7;
    setp.ge.u32 %p1, %r8, %r4;
    @%p1 bra s2db_end;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [db];

    mul.lo.u32 %r9, %r2, %r3;
    mul.lo.u32 %r10, %r1, %r9;
    mov.f32 %f1, 0f00000000;
    mov.u32 %r11, 0;
s2db_loop:
    setp.ge.u32 %p1, %r11, %r10;
    @%p1 bra s2db_store;
    div.u32 %r12, %r11, %r9;
    rem.u32 %r13, %r11, %r9;
    mad.lo.u32 %r14, %r12, %r4, %r8;
    mad.lo.u32 %r14, %r14, %r9, %r13;
    mul.wide.u32 %rd3, %r14, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r11, %r11, 1;
    bra s2db_loop;
s2db_store:
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
s2db_end:
    ret;
}
"#;

pub const UPSAMPLE2X_BWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry upsample2x_bwd(
    .param .u64 dy,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];

    shl.b32 %r5, %r3, 1;
    shl.b32 %r6, %r4, 1;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mul.lo.u32 %r11, %r1, %r2;
    mul.lo.u32 %r12, %r3, %r4;
    mul.lo.u32 %r13, %r11, %r12;
    setp.ge.u32 %p1, %r10, %r13;
    @%p1 bra ub_end;

    rem.u32 %r14, %r10, %r4;
    div.u32 %r15, %r10, %r4;
    rem.u32 %r16, %r15, %r3;
    div.u32 %r17, %r15, %r3;
    rem.u32 %r18, %r17, %r2;
    div.u32 %r19, %r17, %r2;

    mad.lo.u32 %r20, %r19, %r2, %r18;
    shl.b32 %r21, %r16, 1;
    shl.b32 %r22, %r14, 1;
    mad.lo.u32 %r20, %r20, %r5, %r21;
    mad.lo.u32 %r20, %r20, %r6, %r22;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [dx];

    mul.wide.u32 %rd3, %r20, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd4, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd7, %rd4, 4;
    ld.global.f32 %f3, [%rd7];
    add.f32 %f1, %f1, %f3;
    add.u64 %rd8, %rd6, 4;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f1, %f1, %f3;

    mul.wide.u32 %rd9, %r10, 4;
    add.u64 %rd10, %rd2, %rd9;
    st.global.f32 [%rd10], %f1;
ub_end:
    ret;
}
"#;


/// 1x1 conv backward: returns (dX, dW, dB) for y = conv1x1(x, w, b).
pub fn conv1x1_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * cin * hw || dy.len() != n * cout * hw || w.len() != cout * cin {
        return Err("conv1x1_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * cin * hw)?;
    let bdw = Buffer::zeros(gpu, cout * cin)?;
    let bdb = Buffer::zeros(gpu, cout)?;

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV1X1_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv1x1_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 7] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * hw, &mut params_dx)?;

    let m_dw = gpu.module(CONV1X1_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv1x1_bwd_w")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin, &mut params_dw)?;

    let m_db = gpu.module(CONV1X1_BWD_B_PTX)?;
    let f_db = m_db.function("conv1x1_bwd_b")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}

/// 3x3 stride-2 conv backward: returns (dX, dW, dB).
pub fn conv3x3_s2_bwd(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let hout = h / 2;
    let wout = wd / 2;
    if x.len() != n * cin * h * wd || dy.len() != n * cout * hout * wout || w.len() != cout * cin * 9 {
        return Err("conv3x3_s2_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * cin * h * wd)?;
    let bdw = Buffer::zeros(gpu, cout * cin * 9)?;
    let bdb = Buffer::zeros(gpu, cout)?;

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut phout: u32 = hout as u32;
    let mut pwout: u32 = wout as u32;

    let m_dx = gpu.module(CONV3X3_S2_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv3x3_s2_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_w: CUdeviceptr = bw.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cout * hout * wout, &mut params_dx)?;

    let m_dw = gpu.module(CONV3X3_S2_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv3x3_s2_bwd_w")?;
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_dw: CUdeviceptr = bdw.ptr();
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV3X3_S2_BWD_B_PTX)?;
    let f_db = m_db.function("conv3x3_s2_bwd_b")?;
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phout as *mut u32 as *mut c_void,
        &mut pwout as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)?;

    Ok((bdx.to_vec()?, bdw.to_vec()?, bdb.to_vec()?))
}

/// Nearest-neighbour 2x upsample backward: sums each 2x2 block.
pub fn upsample2x_bwd(
    gpu: &Gpu,
    dy: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * c * 4 * h * wd {
        return Err("upsample2x_bwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, dy)?;
    let bdx = Buffer::zeros(gpu, n * c * h * wd)?;
    let module = gpu.module(UPSAMPLE2X_BWD_PTX)?;
    let func = module.function("upsample2x_bwd")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pdx: CUdeviceptr = bdx.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)?;
    bdx.to_vec()
}


// ---------------------------------------------------------------- fused GroupNorm + SiLU

pub const GN_SILU_FWD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_silu_fwd(
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 beta,
    .param .u64 y,
    .param .u64 mean_out,
    .param .u64 rstd_out,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups,
    .param .f32 eps
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<14>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];
    ld.param.f32 %f9, [eps];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;

    div.u32 %r10, %r2, %r5;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;

    mul.lo.u32 %r13, %r9, %r10;
    mad.lo.u32 %r14, %r8, %r2, %r13;
    mul.lo.u32 %r15, %r14, %r11;

    ld.param.u64 %rd1, [x];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gsf_sum_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gsf_sum_done;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd7, %r17, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f1, %f1, %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r16, %r16, 256;
    bra gsf_sum_loop;
gsf_sum_done:

    mov.u64 %rd9, sbuf;
    mul.wide.u32 %rd10, %r7, 4;
    add.u64 %rd11, %rd9, %rd10;
    st.shared.f32 [%rd11], %f1;
    add.u64 %rd12, %rd11, 1024;
    st.shared.f32 [%rd12], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gsf_reduce_done;
    mov.f32 %f4, 0f00000000;
    mov.f32 %f5, 0f00000000;
    mov.u32 %r18, 0;
gsf_red_loop:
    setp.ge.u32 %p2, %r18, 256;
    @%p2 bra gsf_red_done;
    mul.wide.u32 %rd13, %r18, 4;
    add.u64 %rd14, %rd9, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.f32 %f4, %f4, %f3;
    add.u64 %rd15, %rd14, 1024;
    ld.shared.f32 %f6, [%rd15];
    add.f32 %f5, %f5, %f6;
    add.u32 %r18, %r18, 1;
    bra gsf_red_loop;
gsf_red_done:
    st.shared.f32 [%rd9], %f4;
    add.u64 %rd16, %rd9, 1024;
    st.shared.f32 [%rd16], %f5;
gsf_reduce_done:
    bar.sync 0;

    ld.shared.f32 %f4, [%rd9];
    add.u64 %rd16, %rd9, 1024;
    ld.shared.f32 %f5, [%rd16];

    cvt.rn.f32.u32 %f6, %r12;
    div.rn.f32 %f7, %f4, %f6;
    div.rn.f32 %f8, %f5, %f6;
    mul.f32 %f3, %f7, %f7;
    sub.f32 %f8, %f8, %f3;
    add.f32 %f8, %f8, %f9;
    sqrt.rn.f32 %f8, %f8;
    div.rn.f32 %f8, 0f3F800000, %f8;

    ld.param.u64 %rd17, [mean_out];
    ld.param.u64 %rd18, [rstd_out];
    mul.wide.u32 %rd19, %r6, 4;
    add.u64 %rd20, %rd17, %rd19;
    st.global.f32 [%rd20], %f7;
    add.u64 %rd21, %rd18, %rd19;
    st.global.f32 [%rd21], %f8;

    ld.param.u64 %rd2, [gamma];
    ld.param.u64 %rd3, [beta];
    ld.param.u64 %rd4, [y];

    mov.u32 %r16, %r7;
gsf_norm_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gsf_end;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd7, %r17, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd22, %r20, 4;
    add.u64 %rd23, %rd2, %rd22;
    ld.global.f32 %f10, [%rd23];
    add.u64 %rd23, %rd3, %rd22;
    ld.global.f32 %f11, [%rd23];

    sub.f32 %f3, %f3, %f7;
    mul.f32 %f3, %f3, %f8;
    mul.f32 %f3, %f3, %f10;
    add.f32 %f3, %f3, %f11;

    mul.f32 %f12, %f3, 0fBFB8AA3B;
    ex2.approx.f32 %f12, %f12;
    add.f32 %f12, %f12, 0f3F800000;
    rcp.rn.f32 %f12, %f12;
    mul.f32 %f3, %f3, %f12;

    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f3;

    add.u32 %r16, %r16, 256;
    bra gsf_norm_loop;
gsf_end:
    ret;
}
"#;

pub const GN_SILU_BWD_DX_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_silu_bwd_dx(
    .param .u64 dy,
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 beta,
    .param .u64 mean_in,
    .param .u64 rstd_in,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<20>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r8, %r6, %r5;
    rem.u32 %r9, %r6, %r5;
    div.u32 %r10, %r2, %r5;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r10, %r11;
    mul.lo.u32 %r13, %r9, %r10;
    mad.lo.u32 %r14, %r8, %r2, %r13;
    mul.lo.u32 %r15, %r14, %r11;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [x];
    ld.param.u64 %rd3, [gamma];
    ld.param.u64 %rd4, [beta];
    ld.param.u64 %rd5, [mean_in];
    ld.param.u64 %rd6, [rstd_in];
    ld.param.u64 %rd7, [dx];

    mul.wide.u32 %rd8, %r6, 4;
    add.u64 %rd9, %rd5, %rd8;
    ld.global.f32 %f7, [%rd9];
    add.u64 %rd10, %rd6, %rd8;
    ld.global.f32 %f8, [%rd10];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gsb1_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gsb1_done;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd11, %r17, 4;
    add.u64 %rd12, %rd1, %rd11;
    ld.global.f32 %f3, [%rd12];
    add.u64 %rd13, %rd2, %rd11;
    ld.global.f32 %f4, [%rd13];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd14, %r20, 4;
    add.u64 %rd15, %rd3, %rd14;
    ld.global.f32 %f5, [%rd15];
    add.u64 %rd16, %rd4, %rd14;
    ld.global.f32 %f14, [%rd16];

    sub.f32 %f6, %f4, %f7;
    mul.f32 %f6, %f6, %f8;

    fma.rn.f32 %f15, %f6, %f5, %f14;
    mul.f32 %f16, %f15, 0fBFB8AA3B;
    ex2.approx.f32 %f16, %f16;
    add.f32 %f16, %f16, 0f3F800000;
    rcp.rn.f32 %f16, %f16;
    sub.f32 %f17, 0f3F800000, %f16;
    mul.f32 %f18, %f15, %f17;
    add.f32 %f18, %f18, 0f3F800000;
    mul.f32 %f18, %f18, %f16;
    mul.f32 %f3, %f3, %f18;

    mul.f32 %f9, %f3, %f5;
    add.f32 %f1, %f1, %f9;
    fma.rn.f32 %f2, %f9, %f6, %f2;

    add.u32 %r16, %r16, 256;
    bra gsb1_loop;
gsb1_done:

    mov.u64 %rd17, sbuf;
    mul.wide.u32 %rd18, %r7, 4;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f1;
    add.u64 %rd20, %rd19, 1024;
    st.shared.f32 [%rd20], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gsb_reduce_done;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.u32 %r18, 0;
gsb_red_loop:
    setp.ge.u32 %p2, %r18, 256;
    @%p2 bra gsb_red_done;
    mul.wide.u32 %rd21, %r18, 4;
    add.u64 %rd22, %rd17, %rd21;
    ld.shared.f32 %f3, [%rd22];
    add.f32 %f10, %f10, %f3;
    add.u64 %rd23, %rd22, 1024;
    ld.shared.f32 %f4, [%rd23];
    add.f32 %f11, %f11, %f4;
    add.u32 %r18, %r18, 1;
    bra gsb_red_loop;
gsb_red_done:
    st.shared.f32 [%rd17], %f10;
    add.u64 %rd24, %rd17, 1024;
    st.shared.f32 [%rd24], %f11;
gsb_reduce_done:
    bar.sync 0;

    ld.shared.f32 %f10, [%rd17];
    add.u64 %rd24, %rd17, 1024;
    ld.shared.f32 %f11, [%rd24];

    cvt.rn.f32.u32 %f12, %r12;

    mov.u32 %r16, %r7;
gsb2_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gsb_end;
    add.u32 %r17, %r15, %r16;
    mul.wide.u32 %rd11, %r17, 4;
    add.u64 %rd12, %rd1, %rd11;
    ld.global.f32 %f3, [%rd12];
    add.u64 %rd13, %rd2, %rd11;
    ld.global.f32 %f4, [%rd13];

    div.u32 %r19, %r16, %r11;
    mad.lo.u32 %r20, %r9, %r10, %r19;
    mul.wide.u32 %rd14, %r20, 4;
    add.u64 %rd15, %rd3, %rd14;
    ld.global.f32 %f5, [%rd15];
    add.u64 %rd16, %rd4, %rd14;
    ld.global.f32 %f14, [%rd16];

    sub.f32 %f6, %f4, %f7;
    mul.f32 %f6, %f6, %f8;

    fma.rn.f32 %f15, %f6, %f5, %f14;
    mul.f32 %f16, %f15, 0fBFB8AA3B;
    ex2.approx.f32 %f16, %f16;
    add.f32 %f16, %f16, 0f3F800000;
    rcp.rn.f32 %f16, %f16;
    sub.f32 %f17, 0f3F800000, %f16;
    mul.f32 %f18, %f15, %f17;
    add.f32 %f18, %f18, 0f3F800000;
    mul.f32 %f18, %f18, %f16;
    mul.f32 %f3, %f3, %f18;

    mul.f32 %f9, %f3, %f5;
    fma.rn.f32 %f13, %f6, %f11, %f10;
    div.rn.f32 %f13, %f13, %f12;
    sub.f32 %f13, %f9, %f13;
    mul.f32 %f13, %f13, %f8;

    add.u64 %rd25, %rd7, %rd11;
    st.global.f32 [%rd25], %f13;

    add.u32 %r16, %r16, 256;
    bra gsb2_loop;
gsb_end:
    ret;
}
"#;

pub const GN_SILU_BWD_PARAMS_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gn_silu_bwd_params(
    .param .u64 dy,
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 beta,
    .param .u64 mean_in,
    .param .u64 rstd_in,
    .param .u64 dgamma,
    .param .u64 dbeta,
    .param .u32 n,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 groups
)
.maxntid 256
{
    .shared .align 4 .f32 sbuf[512];

    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<30>;
    .reg .f32 %f<20>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];
    ld.param.u32 %r5, [groups];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;

    div.u32 %r10, %r2, %r5;
    div.u32 %r9, %r6, %r10;
    mul.lo.u32 %r11, %r3, %r4;
    mul.lo.u32 %r12, %r1, %r11;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [x];
    ld.param.u64 %rd3, [mean_in];
    ld.param.u64 %rd4, [rstd_in];
    ld.param.u64 %rd5, [gamma];
    ld.param.u64 %rd6, [beta];

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r16, %r7;
gsp_loop:
    setp.ge.u32 %p1, %r16, %r12;
    @%p1 bra gsp_done;

    div.u32 %r17, %r16, %r11;
    rem.u32 %r18, %r16, %r11;
    mad.lo.u32 %r19, %r17, %r2, %r6;
    mad.lo.u32 %r20, %r19, %r11, %r18;

    mul.wide.u32 %rd7, %r20, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.u64 %rd9, %rd2, %rd7;
    ld.global.f32 %f4, [%rd9];

    mad.lo.u32 %r21, %r17, %r5, %r9;
    mul.wide.u32 %rd10, %r21, 4;
    add.u64 %rd11, %rd3, %rd10;
    ld.global.f32 %f5, [%rd11];
    add.u64 %rd12, %rd4, %rd10;
    ld.global.f32 %f6, [%rd12];

    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd5, %rd13;
    ld.global.f32 %f7, [%rd14];
    add.u64 %rd15, %rd6, %rd13;
    ld.global.f32 %f8, [%rd15];

    sub.f32 %f9, %f4, %f5;
    mul.f32 %f9, %f9, %f6;

    fma.rn.f32 %f10, %f9, %f7, %f8;
    mul.f32 %f11, %f10, 0fBFB8AA3B;
    ex2.approx.f32 %f11, %f11;
    add.f32 %f11, %f11, 0f3F800000;
    rcp.rn.f32 %f11, %f11;
    sub.f32 %f12, 0f3F800000, %f11;
    mul.f32 %f13, %f10, %f12;
    add.f32 %f13, %f13, 0f3F800000;
    mul.f32 %f13, %f13, %f11;
    mul.f32 %f3, %f3, %f13;

    fma.rn.f32 %f1, %f3, %f9, %f1;
    add.f32 %f2, %f2, %f3;

    add.u32 %r16, %r16, 256;
    bra gsp_loop;
gsp_done:

    mov.u64 %rd17, sbuf;
    mul.wide.u32 %rd18, %r7, 4;
    add.u64 %rd19, %rd17, %rd18;
    st.shared.f32 [%rd19], %f1;
    add.u64 %rd20, %rd19, 1024;
    st.shared.f32 [%rd20], %f2;
    bar.sync 0;

    setp.ne.u32 %p1, %r7, 0;
    @%p1 bra gsp_reduce_done;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.u32 %r22, 0;
gsp_red_loop:
    setp.ge.u32 %p2, %r22, 256;
    @%p2 bra gsp_red_done;
    mul.wide.u32 %rd21, %r22, 4;
    add.u64 %rd22, %rd17, %rd21;
    ld.shared.f32 %f3, [%rd22];
    add.f32 %f14, %f14, %f3;
    add.u64 %rd23, %rd22, 1024;
    ld.shared.f32 %f4, [%rd23];
    add.f32 %f15, %f15, %f4;
    add.u32 %r22, %r22, 1;
    bra gsp_red_loop;
gsp_red_done:
    ld.param.u64 %rd24, [dgamma];
    ld.param.u64 %rd25, [dbeta];
    mul.wide.u32 %rd26, %r6, 4;
    add.u64 %rd27, %rd24, %rd26;
    st.global.f32 [%rd27], %f14;
    add.u64 %rd27, %rd25, %rd26;
    st.global.f32 [%rd27], %f15;
gsp_reduce_done:
    ret;
}
"#;


/// GroupNorm followed by SiLU in one kernel: y = silu(gamma * xhat + beta).
pub fn group_norm_silu_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * c * h * wd || gamma.len() != c || beta.len() != c {
        return Err("group_norm_silu_fwd: bad shapes".to_string());
    }
    let ng = n * groups;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = Buffer::zeros(gpu, x.len())?;
    let bmean = Buffer::zeros(gpu, ng)?;
    let brstd = Buffer::zeros(gpu, ng)?;
    let module = gpu.module(GN_SILU_FWD_PTX)?;
    let func = module.function("gn_silu_fwd")?;

    let mut px: CUdeviceptr = bx.ptr();
    let mut pg: CUdeviceptr = bg.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut py: CUdeviceptr = by.ptr();
    let mut pm: CUdeviceptr = bmean.ptr();
    let mut pr: CUdeviceptr = brstd.ptr();
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;

    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((by.to_vec()?, bmean.to_vec()?, brstd.to_vec()?))
}

/// Backward of `group_norm_silu_fwd`: dy is dL/d(silu(gn(x))); returns (dx, dgamma, dbeta).
pub fn group_norm_silu_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != x.len() || gamma.len() != c || beta.len() != c {
        return Err("group_norm_silu_bwd: bad shapes".to_string());
    }
    let ng = n * groups;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let bmean = Buffer::from_slice(gpu, mean)?;
    let brstd = Buffer::from_slice(gpu, rstd)?;
    let bdx = Buffer::zeros(gpu, x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;

    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_SILU_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_silu_bwd_dx")?;
    let mut p_dy: CUdeviceptr = bdy.ptr();
    let mut p_x: CUdeviceptr = bx.ptr();
    let mut p_g: CUdeviceptr = bg.ptr();
    let mut p_b: CUdeviceptr = bb.ptr();
    let mut p_mean: CUdeviceptr = bmean.ptr();
    let mut p_rstd: CUdeviceptr = brstd.ptr();
    let mut p_dx: CUdeviceptr = bdx.ptr();
    let mut params_dx: [*mut c_void; 12] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch((ng as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_SILU_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_silu_bwd_params")?;
    let mut p_dg: CUdeviceptr = bdg.ptr();
    let mut p_db: CUdeviceptr = bdb.ptr();
    let mut params_p: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)?;

    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}


// ---------------------------------------------------------------- tensor-core GEMM (tf32)

pub const GEMM_TC_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry gemm_tc(
    .param .u64 a,
    .param .u64 b,
    .param .u64 c,
    .param .u32 m,
    .param .u32 n,
    .param .u32 k
)
.maxntid 128
{
    .shared .align 16 .f32 sA[2112];
    .shared .align 16 .f32 sB[2112];

    .reg .pred %p<12>;
    .reg .b32 %r<56>;
    .reg .b64 %rd<24>;
    .reg .f32 %f<24>;

    ld.param.u32 %r1, [m];
    ld.param.u32 %r2, [n];
    ld.param.u32 %r3, [k];
    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [c];

    mov.u32 %r4, %tid.x;
    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %ctaid.y;

    shr.u32 %r7, %r4, 5;
    and.b32 %r8, %r4, 31;
    shr.u32 %r9, %r7, 1;
    and.b32 %r10, %r7, 1;
    shr.u32 %r13, %r8, 2;
    and.b32 %r14, %r8, 3;

    shl.b32 %r11, %r6, 5;
    shl.b32 %r12, %r5, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r40, 0;
    mov.u32 %r41, 0;

    // ---- issue global->shared loads for k-tile %r41, stage %r40 ----
    mul.lo.u32 %r50, %r40, 4224;
    cvt.u64.u32 %rd13, %r50;
    mov.u64 %rd10, sA;
    add.u64 %rd10, %rd10, %rd13;
    mov.u64 %rd11, sB;
    add.u64 %rd11, %rd11, %rd13;

    mov.u32 %r16, 0;
p0_a:
    setp.ge.u32 %p1, %r16, 8;
    @%p1 bra p0_a_done;
    mad.lo.u32 %r17, %r16, 128, %r4;
    shr.u32 %r18, %r17, 5;
    and.b32 %r19, %r17, 31;
    add.u32 %r20, %r11, %r18;
    add.u32 %r21, %r41, %r19;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r3;
    and.pred %p4, %p2, %p3;
    mul.wide.u32 %rd4, %r20, %r3;
    cvt.u64.u32 %rd5, %r21;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd1, %rd7;
    mad.lo.u32 %r22, %r18, 33, %r19;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd12, %rd10, %rd9;
    @%p4 cp.async.ca.shared.global [%rd12], [%rd8], 4;
    @!%p4 st.shared.f32 [%rd12], 0f00000000;
    add.u32 %r16, %r16, 1;
    bra p0_a;
p0_a_done:

    mov.u32 %r16, 0;
p0_b:
    setp.ge.u32 %p1, %r16, 8;
    @%p1 bra p0_b_done;
    mad.lo.u32 %r17, %r16, 128, %r4;
    shr.u32 %r18, %r17, 5;
    and.b32 %r19, %r17, 31;
    add.u32 %r20, %r41, %r18;
    add.u32 %r21, %r12, %r19;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p2, %p3;
    mul.wide.u32 %rd4, %r20, %r2;
    cvt.u64.u32 %rd5, %r21;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd2, %rd7;
    mad.lo.u32 %r22, %r18, 33, %r19;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd12, %rd11, %rd9;
    @%p4 cp.async.ca.shared.global [%rd12], [%rd8], 4;
    @!%p4 st.shared.f32 [%rd12], 0f00000000;
    add.u32 %r16, %r16, 1;
    bra p0_b;
p0_b_done:

    cp.async.commit_group;

kt_loop:
    setp.ge.u32 %p1, %r41, %r3;
    @%p1 bra kt_done;

    add.u32 %r42, %r41, 32;
    setp.lt.u32 %p5, %r42, %r3;
    @!%p5 bra kt_nonext;
    xor.b32 %r43, %r40, 1;

    // ---- issue global->shared loads for k-tile %r42, stage %r43 ----
    mul.lo.u32 %r50, %r43, 4224;
    cvt.u64.u32 %rd13, %r50;
    mov.u64 %rd10, sA;
    add.u64 %rd10, %rd10, %rd13;
    mov.u64 %rd11, sB;
    add.u64 %rd11, %rd11, %rd13;

    mov.u32 %r16, 0;
nx_a:
    setp.ge.u32 %p1, %r16, 8;
    @%p1 bra nx_a_done;
    mad.lo.u32 %r17, %r16, 128, %r4;
    shr.u32 %r18, %r17, 5;
    and.b32 %r19, %r17, 31;
    add.u32 %r20, %r11, %r18;
    add.u32 %r21, %r42, %r19;
    setp.lt.u32 %p2, %r20, %r1;
    setp.lt.u32 %p3, %r21, %r3;
    and.pred %p4, %p2, %p3;
    mul.wide.u32 %rd4, %r20, %r3;
    cvt.u64.u32 %rd5, %r21;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd1, %rd7;
    mad.lo.u32 %r22, %r18, 33, %r19;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd12, %rd10, %rd9;
    @%p4 cp.async.ca.shared.global [%rd12], [%rd8], 4;
    @!%p4 st.shared.f32 [%rd12], 0f00000000;
    add.u32 %r16, %r16, 1;
    bra nx_a;
nx_a_done:

    mov.u32 %r16, 0;
nx_b:
    setp.ge.u32 %p1, %r16, 8;
    @%p1 bra nx_b_done;
    mad.lo.u32 %r17, %r16, 128, %r4;
    shr.u32 %r18, %r17, 5;
    and.b32 %r19, %r17, 31;
    add.u32 %r20, %r42, %r18;
    add.u32 %r21, %r12, %r19;
    setp.lt.u32 %p2, %r20, %r3;
    setp.lt.u32 %p3, %r21, %r2;
    and.pred %p4, %p2, %p3;
    mul.wide.u32 %rd4, %r20, %r2;
    cvt.u64.u32 %rd5, %r21;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd2, %rd7;
    mad.lo.u32 %r22, %r18, 33, %r19;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd12, %rd11, %rd9;
    @%p4 cp.async.ca.shared.global [%rd12], [%rd8], 4;
    @!%p4 st.shared.f32 [%rd12], 0f00000000;
    add.u32 %r16, %r16, 1;
    bra nx_b;
nx_b_done:

    cp.async.commit_group;
    cp.async.wait_group 1;
    bra kt_ready;
kt_nonext:
    cp.async.wait_group 0;
kt_ready:
    bar.sync 0;

    mul.lo.u32 %r50, %r40, 4224;
    cvt.u64.u32 %rd13, %r50;
    mov.u64 %rd10, sA;
    add.u64 %rd10, %rd10, %rd13;
    mov.u64 %rd11, sB;
    add.u64 %rd11, %rd11, %rd13;

    mad.lo.u32 %r24, %r9, 16, %r13;
    add.u32 %r25, %r24, 8;
    mad.lo.u32 %r30, %r10, 16, %r13;
    add.u32 %r31, %r30, 8;

    mov.u32 %r23, 0;
kk_loop:
    setp.ge.u32 %p1, %r23, 4;
    @%p1 bra kk_done;

    shl.b32 %r26, %r23, 3;
    add.u32 %r27, %r26, %r14;
    add.u32 %r28, %r27, 4;

    mad.lo.u32 %r29, %r24, 33, %r27;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd10, %rd13;
    ld.shared.f32 %f0, [%rd14];

    mad.lo.u32 %r29, %r25, 33, %r27;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd10, %rd13;
    ld.shared.f32 %f1, [%rd14];

    mad.lo.u32 %r29, %r24, 33, %r28;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd10, %rd13;
    ld.shared.f32 %f2, [%rd14];

    mad.lo.u32 %r29, %r25, 33, %r28;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd10, %rd13;
    ld.shared.f32 %f3, [%rd14];

    mad.lo.u32 %r29, %r27, 33, %r30;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd11, %rd13;
    ld.shared.f32 %f4, [%rd14];

    mad.lo.u32 %r29, %r28, 33, %r30;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd11, %rd13;
    ld.shared.f32 %f5, [%rd14];

    mad.lo.u32 %r29, %r27, 33, %r31;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd11, %rd13;
    ld.shared.f32 %f6, [%rd14];

    mad.lo.u32 %r29, %r28, 33, %r31;
    mul.wide.u32 %rd13, %r29, 4;
    add.u64 %rd14, %rd11, %rd13;
    ld.shared.f32 %f7, [%rd14];

    cvt.rna.tf32.f32 %r32, %f0;
    cvt.rna.tf32.f32 %r33, %f1;
    cvt.rna.tf32.f32 %r34, %f2;
    cvt.rna.tf32.f32 %r35, %f3;
    cvt.rna.tf32.f32 %r36, %f4;
    cvt.rna.tf32.f32 %r37, %f5;
    cvt.rna.tf32.f32 %r38, %f6;
    cvt.rna.tf32.f32 %r39, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r32, %r33, %r34, %r35},
        {%r36, %r37},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r32, %r33, %r34, %r35},
        {%r38, %r39},
        {%f14, %f15, %f16, %f17};

    add.u32 %r23, %r23, 1;
    bra kk_loop;
kk_done:
    bar.sync 0;

    mov.u32 %r41, %r42;
    xor.b32 %r40, %r40, 1;
    bra kt_loop;
kt_done:

    add.u32 %r16, %r11, %r24;
    add.u32 %r17, %r11, %r25;
    mad.lo.u32 %r18, %r10, 16, 0;
    add.u32 %r19, %r12, %r18;
    shl.b32 %r20, %r14, 1;
    add.u32 %r23, %r19, %r20;
    add.u32 %r26, %r23, 1;
    add.u32 %r27, %r23, 8;
    add.u32 %r28, %r27, 1;

    setp.lt.u32 %p2, %r16, %r1;
    setp.lt.u32 %p3, %r17, %r1;
    setp.lt.u32 %p5, %r23, %r2;
    setp.lt.u32 %p6, %r26, %r2;
    setp.lt.u32 %p7, %r27, %r2;
    setp.lt.u32 %p8, %r28, %r2;

    and.pred %p4, %p2, %p5;
    mul.wide.u32 %rd4, %r16, %r2;
    cvt.u64.u32 %rd5, %r23;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f10;

    and.pred %p4, %p2, %p6;
    cvt.u64.u32 %rd5, %r26;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f11;

    and.pred %p4, %p3, %p5;
    mul.wide.u32 %rd4, %r17, %r2;
    cvt.u64.u32 %rd5, %r23;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f12;

    and.pred %p4, %p3, %p6;
    cvt.u64.u32 %rd5, %r26;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f13;

    and.pred %p4, %p2, %p7;
    mul.wide.u32 %rd4, %r16, %r2;
    cvt.u64.u32 %rd5, %r27;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f14;

    and.pred %p4, %p2, %p8;
    cvt.u64.u32 %rd5, %r28;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f15;

    and.pred %p4, %p3, %p7;
    mul.wide.u32 %rd4, %r17, %r2;
    cvt.u64.u32 %rd5, %r27;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f16;

    and.pred %p4, %p3, %p8;
    cvt.u64.u32 %rd5, %r28;
    add.u64 %rd6, %rd4, %rd5;
    shl.b64 %rd7, %rd6, 2;
    add.u64 %rd8, %rd3, %rd7;
    @%p4 st.global.f32 [%rd8], %f17;

    ret;
}
"#;


/// C = A @ B on tensor cores: mma.sync.m16n8k8 with tf32 inputs, fp32 accumulate.
/// A is (m, k) row-major, B is (k, n) row-major, C is (m, n).
/// 128 threads per block (4 warps, 2x2), each warp does a 16x16 tile -> 32x32 per block.
/// Inputs are rounded to tf32 (10 mantissa bits) by the instruction itself, so results
/// agree with fp32 only to ~1e-3 relative — use `gemm` when exact fp32 is required.
pub fn gemm_tc(gpu: &Gpu, a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Result<Vec<f32>, String> {
    if a.len() != m * k || b.len() != k * n {
        return Err("gemm_tc: bad shapes".to_string());
    }
    let ba = Buffer::from_slice(gpu, a)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let bc = Buffer::zeros(gpu, m * n)?;
    let module = gpu.module(GEMM_TC_PTX)?;
    let func = module.function("gemm_tc")?;

    let mut pa: CUdeviceptr = ba.ptr();
    let mut pb: CUdeviceptr = bb.ptr();
    let mut pc: CUdeviceptr = bc.ptr();
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 31) / 32, ((m as u32) + 31) / 32, 1);
    func.launch(grid, (128, 1, 1), 0, &mut params)?;
    bc.to_vec()
}


// ---------------------------------------------------------------- implicit-GEMM conv (tf32)

pub const IM2COL_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry im2col(
    .param .u64 x,
    .param .u64 col,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 batch
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [batch];

    mul.lo.u32 %r5, %r1, 9;
    mul.lo.u32 %r6, %r2, %r3;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mul.lo.u32 %r11, %r5, %r6;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra ic_end;

    rem.u32 %r12, %r10, %r6;
    div.u32 %r13, %r10, %r6;

    rem.u32 %r14, %r13, 9;
    div.u32 %r15, %r13, 9;
    div.u32 %r16, %r14, 3;
    rem.u32 %r17, %r14, 3;

    div.u32 %r18, %r12, %r3;
    rem.u32 %r19, %r12, %r3;

    add.u32 %r20, %r18, %r16;
    setp.lt.u32 %p2, %r20, 1;
    @%p2 bra ic_zero;
    sub.u32 %r20, %r20, 1;
    setp.ge.u32 %p2, %r20, %r2;
    @%p2 bra ic_zero;

    add.u32 %r21, %r19, %r17;
    setp.lt.u32 %p2, %r21, 1;
    @%p2 bra ic_zero;
    sub.u32 %r21, %r21, 1;
    setp.ge.u32 %p2, %r21, %r3;
    @%p2 bra ic_zero;

    mad.lo.u32 %r22, %r4, %r1, %r15;
    mad.lo.u32 %r22, %r22, %r2, %r20;
    mad.lo.u32 %r22, %r22, %r3, %r21;

    ld.param.u64 %rd1, [x];
    mul.wide.u32 %rd2, %r22, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    bra ic_store;

ic_zero:
    mov.f32 %f1, 0f00000000;

ic_store:
    ld.param.u64 %rd4, [col];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f1;
ic_end:
    ret;
}
"#;


/// im2col for a 3x3, stride 1, padding 1 conv: returns the (cin*9, h*wd) matrix
/// for one batch element, laid out row-major as [k][p] with k = ic*9 + ky*3 + kx.
pub fn im2col(gpu: &Gpu, x: &[f32], cin: usize, h: usize, wd: usize, batch: usize) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    let n_batches = x.len() / (cin * hw);
    if batch >= n_batches {
        return Err("im2col: batch out of range".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bcol = Buffer::zeros(gpu, k * hw)?;
    let module = gpu.module(IM2COL_PTX)?;
    let func = module.function("im2col")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pc: CUdeviceptr = bcol.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, k * hw, &mut params)?;
    bcol.to_vec()
}

// ---------------------------------------------------------------- implicit-GEMM conv backward

pub const IM2COL_T_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry im2col_t(
    .param .u64 x,
    .param .u64 col,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 batch
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [batch];

    mul.lo.u32 %r5, %r1, 9;
    mul.lo.u32 %r6, %r2, %r3;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;

    mul.lo.u32 %r11, %r5, %r6;
    setp.ge.u32 %p1, %r10, %r11;
    @%p1 bra it_end;

    rem.u32 %r13, %r10, %r5;
    div.u32 %r12, %r10, %r5;

    rem.u32 %r14, %r13, 9;
    div.u32 %r15, %r13, 9;
    div.u32 %r16, %r14, 3;
    rem.u32 %r17, %r14, 3;

    div.u32 %r18, %r12, %r3;
    rem.u32 %r19, %r12, %r3;

    add.u32 %r20, %r18, %r16;
    setp.lt.u32 %p2, %r20, 1;
    @%p2 bra it_zero;
    sub.u32 %r20, %r20, 1;
    setp.ge.u32 %p2, %r20, %r2;
    @%p2 bra it_zero;

    add.u32 %r21, %r19, %r17;
    setp.lt.u32 %p2, %r21, 1;
    @%p2 bra it_zero;
    sub.u32 %r21, %r21, 1;
    setp.ge.u32 %p2, %r21, %r3;
    @%p2 bra it_zero;

    mad.lo.u32 %r22, %r4, %r1, %r15;
    mad.lo.u32 %r22, %r22, %r2, %r20;
    mad.lo.u32 %r22, %r22, %r3, %r21;

    ld.param.u64 %rd1, [x];
    mul.wide.u32 %rd2, %r22, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];
    bra it_store;

it_zero:
    mov.f32 %f1, 0f00000000;

it_store:
    ld.param.u64 %rd4, [col];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd4, %rd5;
    st.global.f32 [%rd6], %f1;
it_end:
    ret;
}
"#;

pub const COL2IM_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry col2im(
    .param .u64 dcol,
    .param .u64 dx,
    .param .u32 cin,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 batch
)
.maxntid 256
{
    .reg .pred %p<4>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [batch];

    mul.lo.u32 %r5, %r2, %r3;
    mul.lo.u32 %r6, %r1, %r5;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra c2_end;

    rem.u32 %r11, %r10, %r3;
    div.u32 %r12, %r10, %r3;
    rem.u32 %r13, %r12, %r2;
    div.u32 %r14, %r12, %r2;

    ld.param.u64 %rd1, [dcol];
    ld.param.u64 %rd2, [dx];

    mov.f32 %f1, 0f00000000;
    mov.u32 %r15, 0;
c2_ky:
    setp.ge.u32 %p1, %r15, 3;
    @%p1 bra c2_store;

    add.u32 %r16, %r13, 1;
    setp.gt.u32 %p2, %r15, %r16;
    @%p2 bra c2_ky_next;
    sub.u32 %r16, %r16, %r15;
    setp.ge.u32 %p2, %r16, %r2;
    @%p2 bra c2_ky_next;

    mov.u32 %r17, 0;
c2_kx:
    setp.ge.u32 %p1, %r17, 3;
    @%p1 bra c2_ky_next;

    add.u32 %r18, %r11, 1;
    setp.gt.u32 %p2, %r17, %r18;
    @%p2 bra c2_kx_next;
    sub.u32 %r18, %r18, %r17;
    setp.ge.u32 %p2, %r18, %r3;
    @%p2 bra c2_kx_next;

    mad.lo.u32 %r19, %r14, 9, 0;
    mad.lo.u32 %r19, %r15, 3, %r19;
    add.u32 %r19, %r19, %r17;

    mad.lo.u32 %r20, %r16, %r3, %r18;
    mad.lo.u32 %r21, %r19, %r5, %r20;

    mul.wide.u32 %rd3, %r21, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;

c2_kx_next:
    add.u32 %r17, %r17, 1;
    bra c2_kx;
c2_ky_next:
    add.u32 %r15, %r15, 1;
    bra c2_ky;

c2_store:
    mad.lo.u32 %r22, %r4, %r1, %r14;
    mad.lo.u32 %r22, %r22, %r2, %r13;
    mad.lo.u32 %r22, %r22, %r3, %r11;
    mul.wide.u32 %rd5, %r22, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
c2_end:
    ret;
}
"#;


/// im2col transposed: the same (cin*9, h*wd) matrix but laid out [p][k],
/// which is what the dW GEMM wants as its right operand.
pub fn im2col_t(gpu: &Gpu, x: &[f32], cin: usize, h: usize, wd: usize, batch: usize) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    if batch >= x.len() / (cin * hw) {
        return Err("im2col_t: batch out of range".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bcol = Buffer::zeros(gpu, k * hw)?;
    let module = gpu.module(IM2COL_T_PTX)?;
    let func = module.function("im2col_t")?;
    let mut px: CUdeviceptr = bx.ptr();
    let mut pc: CUdeviceptr = bcol.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, k * hw, &mut params)?;
    bcol.to_vec()
}

/// col2im: gather dcol (cin*9, h*wd) back into dx (n, cin, h, wd) for one batch element.
pub fn col2im(
    gpu: &Gpu,
    dcol: &[f32],
    dx: &mut [f32],
    cin: usize,
    h: usize,
    wd: usize,
    batch: usize,
) -> Result<(), String> {
    let hw = h * wd;
    let n = dx.len() / (cin * hw);
    if dcol.len() != cin * 9 * hw || batch >= n {
        return Err("col2im: bad shapes".to_string());
    }
    let bdc = Buffer::from_slice(gpu, dcol)?;
    let bdx = Buffer::from_slice(gpu, dx)?;
    let module = gpu.module(COL2IM_PTX)?;
    let func = module.function("col2im")?;
    let mut pd: CUdeviceptr = bdc.ptr();
    let mut px: CUdeviceptr = bdx.ptr();
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * hw, &mut params)?;
    dx.copy_from_slice(&bdx.to_vec()?);
    Ok(())
}



// ---------------------------------------------------------------- device-side tc conv

pub const BIAS_ADD_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry bias_add(
    .param .u64 y,
    .param .u64 b,
    .param .u32 n,
    .param .u32 c,
    .param .u32 hw
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;

    mul.lo.u32 %r8, %r1, %r2;
    mul.lo.u32 %r8, %r8, %r3;
    setp.ge.u32 %p1, %r7, %r8;
    @%p1 bra ba_end;

    div.u32 %r9, %r7, %r3;
    rem.u32 %r10, %r9, %r2;

    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [b];
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
ba_end:
    ret;
}
"#;


/// y[b, c, i] += bias[c], in place on a device buffer.
pub fn bias_add_raw(gpu: &Gpu, y: CUdeviceptr, bias: CUdeviceptr, n: usize, c: usize, hw: usize) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_PTX)?;
    let func = module.function("bias_add")?;
    let mut py = y;
    let mut pb = bias;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * hw, &mut params)
}

/// C = A @ B on tensor cores, all operands already on the device (no copies).
pub fn gemm_tc_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: usize,
    n: usize,
    k: usize,
) -> Result<(), String> {
    let module = gpu.module(GEMM_TC_PTX)?;
    let func = module.function("gemm_tc")?;
    let mut pa = a;
    let mut pb = b;
    let mut pc = c;
    let mut pm: u32 = m as u32;
    let mut pn: u32 = n as u32;
    let mut pk: u32 = k as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pk as *mut u32 as *mut c_void,
    ];
    let grid = (((n as u32) + 31) / 32, ((m as u32) + 31) / 32, 1);
    func.launch(grid, (128, 1, 1), 0, &mut params)
}

pub fn im2col_raw(gpu: &Gpu, x: CUdeviceptr, col: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(IM2COL_PTX)?;
    let func = module.function("im2col")?;
    let mut px = x;
    let mut pc = col;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * 9 * h * wd, &mut params)
}

pub fn im2col_t_raw(gpu: &Gpu, x: CUdeviceptr, col: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(IM2COL_T_PTX)?;
    let func = module.function("im2col_t")?;
    let mut px = x;
    let mut pc = col;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * 9 * h * wd, &mut params)
}

pub fn col2im_raw(gpu: &Gpu, dcol: CUdeviceptr, dx: CUdeviceptr, cin: usize, h: usize, wd: usize, batch: usize) -> Result<(), String> {
    let module = gpu.module(COL2IM_PTX)?;
    let func = module.function("col2im")?;
    let mut pd = dcol;
    let mut px = dx;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pbatch: u32 = batch as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pbatch as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, cin * h * wd, &mut params)
}

/// 3x3 conv forward on tensor cores, device-side: x, w and b are uploaded once, the
/// im2col matrix never leaves the GPU, the result comes back once.
pub fn conv2d_fwd_tc(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    b: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let hw = h * wd;
    let k = cin * 9;
    if x.len() != n * cin * hw || w.len() != cout * k || b.len() != cout {
        return Err("conv2d_fwd_tc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = Buffer::zeros(gpu, n * cout * hw)?;
    let bcol = gpu.alloc(k * hw)?;
    for bi in 0..n {
        im2col_raw(gpu, bx.ptr(), bcol.ptr(), cin, h, wd, bi)?;
        let c_off = by.ptr() + (bi * cout * hw * 4) as CUdeviceptr;
        gemm_tc_raw(gpu, bw.ptr(), bcol.ptr(), c_off, cout, hw, k)?;
    }
    bias_add_raw(gpu, by.ptr(), bb.ptr(), n, cout, hw)?;
    by.to_vec()
}

/// 3x3 conv backward on tensor cores, device-side: returns (dX, dW, dB).
pub fn conv2d_bwd_tc(
    gpu: &Gpu,
    x: &[f32],
    w: &[f32],
    dy: &[f32],
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    let hw = h * wd;
    let k = cin * 9;
    if x.len() != n * cin * hw || w.len() != cout * k || dy.len() != n * cout * hw {
        return Err("conv2d_bwd_tc: bad shapes".to_string());
    }
    let mut wt = vec![0f32; k * cout];
    for oc in 0..cout {
        for kk in 0..k {
            wt[kk * cout + oc] = w[oc * k + kk];
        }
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bwt = Buffer::from_slice(gpu, &wt)?;
    let bdx = Buffer::zeros(gpu, n * cin * hw)?;
    let bcolt = gpu.alloc(k * hw)?;
    let bdcol = gpu.alloc(k * hw)?;
    let bdw = gpu.alloc(cout * k)?;

    let mut dw = vec![0f32; cout * k];
    let mut db = vec![0f32; cout];
    for bi in 0..n {
        let dy_off = bdy.ptr() + (bi * cout * hw * 4) as CUdeviceptr;
        im2col_t_raw(gpu, bx.ptr(), bcolt.ptr(), cin, h, wd, bi)?;
        gemm_tc_raw(gpu, dy_off, bcolt.ptr(), bdw.ptr(), cout, k, hw)?;
        let dw_b = bdw.to_vec()?;
        for i in 0..dw.len() {
            dw[i] += dw_b[i];
        }
        let dy_b = &dy[bi * cout * hw..(bi + 1) * cout * hw];
        for oc in 0..cout {
            let mut s = 0f32;
            for p in 0..hw {
                s += dy_b[oc * hw + p];
            }
            db[oc] += s;
        }
        gemm_tc_raw(gpu, bwt.ptr(), dy_off, bdcol.ptr(), k, hw, cout)?;
        col2im_raw(gpu, bdcol.ptr(), bdx.ptr(), cin, h, wd, bi)?;
    }
    Ok((bdx.to_vec()?, dw, db))
}


// ---------------------------------------------------------------- device-side (arena) ops

pub const ADD_F32_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry add_f32(
    .param .u64 a,
    .param .u64 b,
    .param .u64 out,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ad_end;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [out];
    mul.wide.u32 %rd4, %r5, 4;
    add.u64 %rd5, %rd1, %rd4;
    ld.global.f32 %f1, [%rd5];
    add.u64 %rd6, %rd2, %rd4;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    add.u64 %rd7, %rd3, %rd4;
    st.global.f32 [%rd7], %f1;
ad_end:
    ret;
}
"#;

pub const SUM_CH_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry sum_ch(
    .param .u64 x,
    .param .u64 out,
    .param .u32 n,
    .param .u32 c,
    .param .u32 hw
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r2;
    @%p1 bra sc_end;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [out];

    mov.f32 %f1, 0f00000000;
    mov.u32 %r9, 0;
sc_b:
    setp.ge.u32 %p1, %r9, %r1;
    @%p1 bra sc_store;
    mad.lo.u32 %r10, %r9, %r2, %r7;
    mul.lo.u32 %r10, %r10, %r3;
    mov.u32 %r11, 0;
sc_i:
    setp.ge.u32 %p1, %r11, %r3;
    @%p1 bra sc_b_next;
    add.u32 %r12, %r10, %r11;
    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r11, %r11, 1;
    bra sc_i;
sc_b_next:
    add.u32 %r9, %r9, 1;
    bra sc_b;
sc_store:
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
sc_end:
    ret;
}
"#;

pub const TRANSPOSE_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry transpose(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 rows,
    .param .u32 cols
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [rows];
    ld.param.u32 %r2, [cols];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra tr_end;

    div.u32 %r8, %r6, %r1;
    rem.u32 %r9, %r6, %r1;
    mad.lo.u32 %r10, %r9, %r2, %r8;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    mul.wide.u32 %rd3, %r10, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
tr_end:
    ret;
}
"#;


/// out[i] = a[i] + b[i] on device buffers (out may alias a or b).
pub fn add_f32_raw(gpu: &Gpu, a: CUdeviceptr, b: CUdeviceptr, out: CUdeviceptr, len: usize) -> Result<(), String> {
    let module = gpu.module(ADD_F32_PTX)?;
    let func = module.function("add_f32")?;
    let mut pa = a;
    let mut pb = b;
    let mut po = out;
    let mut pn: u32 = len as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, len, &mut params)
}

/// out[c] = sum over (n, hw) of x[n][c][hw].
pub fn sum_ch_raw(gpu: &Gpu, x: CUdeviceptr, out: CUdeviceptr, n: usize, c: usize, hw: usize) -> Result<(), String> {
    let module = gpu.module(SUM_CH_PTX)?;
    let func = module.function("sum_ch")?;
    let mut px = x;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, c, &mut params)
}

/// dst[c*rows + r] = src[r*cols + c].
pub fn transpose_raw(gpu: &Gpu, src: CUdeviceptr, dst: CUdeviceptr, rows: usize, cols: usize) -> Result<(), String> {
    let module = gpu.module(TRANSPOSE_PTX)?;
    let func = module.function("transpose")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pr: u32 = rows as u32;
    let mut pc: u32 = cols as u32;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, rows * cols, &mut params)
}

/// GroupNorm+SiLU forward into device buffers: y, mean and rstd are written in place.
pub fn gn_silu_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_FWD_PTX)?;
    let func = module.function("gn_silu_fwd")?;
    let mut px = x;
    let mut pg = gamma;
    let mut pb = beta;
    let mut py = y;
    let mut pm = mean;
    let mut pr = rstd;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// GroupNorm+SiLU backward into device buffers: dx, dgamma and dbeta are written in place.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_SILU_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_silu_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_g = gamma;
    let mut p_b = beta;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 12] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_SILU_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_silu_bwd_params")?;
    let mut p_dg = dgamma;
    let mut p_db = dbeta;
    let mut params_p: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)
}

/// 3x3 conv forward between device buffers (tc = tensor-core path).
#[allow(clippy::too_many_arguments)]
pub fn conv3_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        let hw = h * wd;
        let k = cin * 9;
        let bcol = gpu.alloc(k * hw)?;
        for bi in 0..n {
            im2col_raw(gpu, x, bcol.ptr(), cin, h, wd, bi)?;
            let c_off = y + (bi * cout * hw * 4) as CUdeviceptr;
            gemm_tc_raw(gpu, w, bcol.ptr(), c_off, cout, hw, k)?;
        }
        return bias_add_raw(gpu, y, b, n, cout, hw);
    }
    let module = gpu.module(CONV_FWD_PTX)?;
    let func = module.function("conv_fwd")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut poc: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut poc as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * h * wd, &mut params)
}

/// 3x3 conv backward between device buffers: dx, dw and db are written in place
/// (dw and db must start at zero when tc is true).
#[allow(clippy::too_many_arguments)]
pub fn conv3_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
    tc: bool,
) -> Result<(), String> {
    if tc {
        let hw = h * wd;
        let k = cin * 9;
        let bwt = gpu.alloc(k * cout)?;
        transpose_raw(gpu, w, bwt.ptr(), cout, k)?;
        let bcolt = gpu.alloc(k * hw)?;
        let bdcol = gpu.alloc(k * hw)?;
        let bdw = gpu.alloc(cout * k)?;
        for bi in 0..n {
            let dy_off = dy + (bi * cout * hw * 4) as CUdeviceptr;
            im2col_t_raw(gpu, x, bcolt.ptr(), cin, h, wd, bi)?;
            gemm_tc_raw(gpu, dy_off, bcolt.ptr(), bdw.ptr(), cout, k, hw)?;
            add_f32_raw(gpu, dw, bdw.ptr(), dw, cout * k)?;
            gemm_tc_raw(gpu, bwt.ptr(), dy_off, bdcol.ptr(), k, hw, cout)?;
            col2im_raw(gpu, bdcol.ptr(), dx, cin, h, wd, bi)?;
        }
        return sum_ch_raw(gpu, dy, db, n, cout, hw);
    }

    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV_BWD_INPUT_PTX)?;
    let f_dx = m_dx.function("conv_bwd_input")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * h * wd, &mut params_dx)?;

    let m_dw = gpu.module(CONV_BWD_WEIGHT_PTX)?;
    let f_dw = m_dw.function("conv_bwd_weight")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV_BWD_BIAS_PTX)?;
    let f_db = m_db.function("conv_bwd_bias")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}

/// 1x1 conv forward between device buffers.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_PTX)?;
    let func = module.function("conv1x1")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * hw, &mut params)
}

/// 1x1 conv backward between device buffers.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    hw: usize,
    cout: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut phw: u32 = hw as u32;
    let mut pcout: u32 = cout as u32;

    let m_dx = gpu.module(CONV1X1_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv1x1_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 7] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cin * hw, &mut params_dx)?;

    let m_dw = gpu.module(CONV1X1_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv1x1_bwd_w")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin, &mut params_dw)?;

    let m_db = gpu.module(CONV1X1_BWD_B_PTX)?;
    let f_db = m_db.function("conv1x1_bwd_b")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}


/// GroupNorm forward into device buffers.
#[allow(clippy::too_many_arguments)]
pub fn gn_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
    eps: f32,
) -> Result<(), String> {
    let module = gpu.module(GN_FWD_PTX)?;
    let func = module.function("gn_fwd")?;
    let mut px = x;
    let mut pg = gamma;
    let mut pb = beta;
    let mut py = y;
    let mut pm = mean;
    let mut pr = rstd;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut params: [*mut c_void; 12] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// GroupNorm backward into device buffers.
#[allow(clippy::too_many_arguments)]
pub fn gn_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    groups: usize,
) -> Result<(), String> {
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pgroups: u32 = groups as u32;

    let m_dx = gpu.module(GN_BWD_DX_PTX)?;
    let f_dx = m_dx.function("gn_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_g = gamma;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_g as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_dx.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params_dx)?;

    let m_p = gpu.module(GN_BWD_PARAMS_PTX)?;
    let f_p = m_p.function("gn_bwd_params")?;
    let mut p_dg = dgamma;
    let mut p_db = dbeta;
    let mut params_p: [*mut c_void; 11] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dg as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
    ];
    f_p.launch((c as u32, 1, 1), (256, 1, 1), 0, &mut params_p)
}

/// (n, c, h, wd) -> (n*heads, h*wd, c/heads) between device buffers.
pub fn nchw_to_bhnd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<(), String> {
    let module = gpu.module(NCHW_TO_BHND_PTX)?;
    let func = module.function("nchw_to_bhnd")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}

/// (n*heads, h*wd, c/heads) -> (n, c, h, wd) between device buffers.
pub fn bhnd_to_nchw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    heads: usize,
) -> Result<(), String> {
    let module = gpu.module(BHND_TO_NCHW_PTX)?;
    let func = module.function("bhnd_to_nchw")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pheads: u32 = heads as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}

/// Scaled dot-product attention forward between device buffers.
pub fn attention_fwd_raw(
    gpu: &Gpu,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    out: CUdeviceptr,
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let module = gpu.module(ATTN_FWD_PTX)?;
    let func = module.function("attn_fwd")?;
    let mut pq = q;
    let mut pk = k;
    let mut pv = v;
    let mut po = out;
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 8] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

/// Attention backward between device buffers (dq/dk/dv must start at zero).
#[allow(clippy::too_many_arguments)]
pub fn attention_bwd_raw(
    gpu: &Gpu,
    q: CUdeviceptr,
    k: CUdeviceptr,
    v: CUdeviceptr,
    dout: CUdeviceptr,
    dq: CUdeviceptr,
    dk: CUdeviceptr,
    dv: CUdeviceptr,
    bh: usize,
    n: usize,
    d: usize,
) -> Result<(), String> {
    let scale = 1.0f32 / (d as f32).sqrt();
    let module = gpu.module(ATTN_BWD_PTX)?;
    let func = module.function("attn_bwd")?;
    let mut pq = q;
    let mut pk = k;
    let mut pv = v;
    let mut pdo = dout;
    let mut pdq = dq;
    let mut pdk = dk;
    let mut pdv = dv;
    let mut pbh: u32 = bh as u32;
    let mut pn: u32 = n as u32;
    let mut pd: u32 = d as u32;
    let mut pscale: f32 = scale;
    let mut params: [*mut c_void; 11] = [
        &mut pq as *mut CUdeviceptr as *mut c_void,
        &mut pk as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pdo as *mut CUdeviceptr as *mut c_void,
        &mut pdq as *mut CUdeviceptr as *mut c_void,
        &mut pdk as *mut CUdeviceptr as *mut c_void,
        &mut pdv as *mut CUdeviceptr as *mut c_void,
        &mut pbh as *mut u32 as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
        &mut pscale as *mut f32 as *mut c_void,
    ];
    func.launch(((bh * n) as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

/// One AdamW step on device buffers (p, g, m, v already on the device).
#[allow(clippy::too_many_arguments)]
pub fn adamw_step_raw(
    gpu: &Gpu,
    p: CUdeviceptr,
    g: CUdeviceptr,
    m: CUdeviceptr,
    v: CUdeviceptr,
    n: usize,
    lr: f32,
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
    step: usize,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(ADAMW_PTX)?;
    let func = module.function("adamw_step")?;
    let mut pp = p;
    let mut pg = g;
    let mut pm = m;
    let mut pv = v;
    let mut pn: u32 = n as u32;
    let mut plr: f32 = lr;
    let mut pb1: f32 = b1;
    let mut pb2: f32 = b2;
    let mut peps: f32 = eps;
    let mut pwd: f32 = wd;
    let mut pbc1: f32 = 1.0 - b1.powi(step as i32);
    let mut pbc2: f32 = 1.0 - b2.powi(step as i32);
    let mut params: [*mut c_void; 12] = [
        &mut pp as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pv as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut plr as *mut f32 as *mut c_void,
        &mut pb1 as *mut f32 as *mut c_void,
        &mut pb2 as *mut f32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut pwd as *mut f32 as *mut c_void,
        &mut pbc1 as *mut f32 as *mut c_void,
        &mut pbc2 as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}

/// EMA update on device buffers: shadow = decay*shadow + (1-decay)*src.
pub fn ema_update_raw(
    gpu: &Gpu,
    shadow: CUdeviceptr,
    src: CUdeviceptr,
    n: usize,
    decay: f32,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    let module = gpu.module(EMA_PTX)?;
    let func = module.function("ema_update")?;
    let mut ps = shadow;
    let mut psrc = src;
    let mut pn: u32 = n as u32;
    let mut pdecay: f32 = decay;
    let mut params: [*mut c_void; 4] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut psrc as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pdecay as *mut f32 as *mut c_void,
    ];
    launch_1d(&func, n, &mut params)
}


pub const CONCAT_CH_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry concat_ch(
    .param .u64 a,
    .param .u64 b,
    .param .u64 out,
    .param .u32 n,
    .param .u32 ca,
    .param .u32 cb,
    .param .u32 hw
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [ca];
    ld.param.u32 %r3, [cb];
    ld.param.u32 %r4, [hw];
    add.u32 %r5, %r2, %r3;
    mul.lo.u32 %r6, %r1, %r5;
    mul.lo.u32 %r6, %r6, %r4;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra cc_end;

    rem.u32 %r11, %r10, %r4;
    div.u32 %r12, %r10, %r4;
    rem.u32 %r13, %r12, %r5;
    div.u32 %r14, %r12, %r5;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [out];

    setp.lt.u32 %p1, %r13, %r2;
    @%p1 bra cc_from_a;
    sub.u32 %r15, %r13, %r2;
    mad.lo.u32 %r16, %r14, %r3, %r15;
    mad.lo.u32 %r16, %r16, %r4, %r11;
    mul.wide.u32 %rd4, %r16, 4;
    add.u64 %rd5, %rd2, %rd4;
    bra cc_load;
cc_from_a:
    mad.lo.u32 %r16, %r14, %r2, %r13;
    mad.lo.u32 %r16, %r16, %r4, %r11;
    mul.wide.u32 %rd4, %r16, 4;
    add.u64 %rd5, %rd1, %rd4;
cc_load:
    ld.global.f32 %f1, [%rd5];
    mul.wide.u32 %rd6, %r10, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f1;
cc_end:
    ret;
}

.visible .entry slice_ch(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 n,
    .param .u32 c_total,
    .param .u32 c_off,
    .param .u32 c_sel,
    .param .u32 hw
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [c_total];
    ld.param.u32 %r3, [c_off];
    ld.param.u32 %r4, [c_sel];
    ld.param.u32 %r5, [hw];
    mul.lo.u32 %r6, %r1, %r4;
    mul.lo.u32 %r6, %r6, %r5;

    mov.u32 %r7, %ctaid.x;
    mov.u32 %r8, %ntid.x;
    mov.u32 %r9, %tid.x;
    mad.lo.u32 %r10, %r7, %r8, %r9;
    setp.ge.u32 %p1, %r10, %r6;
    @%p1 bra sl_end;

    rem.u32 %r11, %r10, %r5;
    div.u32 %r12, %r10, %r5;
    rem.u32 %r13, %r12, %r4;
    div.u32 %r14, %r12, %r4;

    add.u32 %r15, %r13, %r3;
    mad.lo.u32 %r16, %r14, %r2, %r15;
    mad.lo.u32 %r16, %r16, %r5, %r11;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    mul.wide.u32 %rd3, %r16, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r10, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
sl_end:
    ret;
}

.visible .entry copy_f32(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 n
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u32 %r1, [n];
    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra cp_end;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    add.u64 %rd5, %rd2, %rd3;
    st.global.f32 [%rd5], %f1;
cp_end:
    ret;
}
"#;


/// out = [a | b] along the channel axis: (n, ca, hw) + (n, cb, hw) -> (n, ca+cb, hw).
#[allow(clippy::too_many_arguments)]
pub fn concat_ch_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    ca: usize,
    b: CUdeviceptr,
    cb: usize,
    out: CUdeviceptr,
    n: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("concat_ch")?;
    let mut pa = a;
    let mut pb = b;
    let mut po = out;
    let mut pn: u32 = n as u32;
    let mut pca: u32 = ca as u32;
    let mut pcb: u32 = cb as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 7] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pca as *mut u32 as *mut c_void,
        &mut pcb as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * (ca + cb) * hw, &mut params)
}

/// dst = src[:, c_off .. c_off + c_sel, :].
#[allow(clippy::too_many_arguments)]
pub fn slice_ch_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    n: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("slice_ch")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pn: u32 = n as u32;
    let mut pct: u32 = c_total as u32;
    let mut pco: u32 = c_off as u32;
    let mut pcs: u32 = c_sel as u32;
    let mut phw: u32 = hw as u32;
    let mut params: [*mut c_void; 7] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
        &mut pco as *mut u32 as *mut c_void,
        &mut pcs as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c_sel * hw, &mut params)
}

/// dst = src (device to device).
pub fn copy_f32_raw(gpu: &Gpu, src: CUdeviceptr, dst: CUdeviceptr, len: usize) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_PTX)?;
    let func = module.function("copy_f32")?;
    let mut ps = src;
    let mut pd = dst;
    let mut pn: u32 = len as u32;
    let mut params: [*mut c_void; 3] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, len, &mut params)
}

/// Stride-2 3x3 conv forward between device buffers (output is h/2 x wd/2).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_PTX)?;
    let func = module.function("conv3x3_s2")?;
    let mut px = x;
    let mut pw = w;
    let mut pb = b;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * cout * (h / 2) * (wd / 2), &mut params)
}

/// Stride-2 3x3 conv backward between device buffers (dx, dw, db written in place;
/// dx must start at zero because the dx kernel scatters with atomics).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    cin: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let hout = h / 2;
    let wout = wd / 2;
    let mut pn: u32 = n as u32;
    let mut pcin: u32 = cin as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcout: u32 = cout as u32;
    let mut phout: u32 = hout as u32;
    let mut pwout: u32 = wout as u32;

    let m_dx = gpu.module(CONV3X3_S2_BWD_DX_PTX)?;
    let f_dx = m_dx.function("conv3x3_s2_bwd_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut params_dx: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dx, n * cout * hout * wout, &mut params_dx)?;

    let m_dw = gpu.module(CONV3X3_S2_BWD_W_PTX)?;
    let f_dw = m_dw.function("conv3x3_s2_bwd_w")?;
    let mut p_x = x;
    let mut p_dw = dw;
    let mut params_dw: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_dw, cout * cin * 9, &mut params_dw)?;

    let m_db = gpu.module(CONV3X3_S2_BWD_B_PTX)?;
    let f_db = m_db.function("conv3x3_s2_bwd_b")?;
    let mut p_db = db;
    let mut params_db: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut phout as *mut u32 as *mut c_void,
        &mut pwout as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    launch_1d(&f_db, cout, &mut params_db)
}

/// Nearest-neighbour 2x upsample between device buffers.
pub fn upsample2x_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_PTX)?;
    let func = module.function("upsample2x")?;
    let mut px = x;
    let mut py = y;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * 4 * h * wd, &mut params)
}

/// Upsample backward (2x2 block sum) between device buffers.
pub fn upsample2x_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_BWD_PTX)?;
    let func = module.function("upsample2x_bwd")?;
    let mut px = dy;
    let mut pdx = dx;
    let mut pn: u32 = n as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c * h * wd, &mut params)
}


// ---------------------------------------------------------------- NHWC implicit-GEMM conv

pub const CONV3_NHWC_FWD_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_fwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    add.u32 %r9, %r3, 31;
    shr.u32 %r9, %r9, 5;
    rem.u32 %r10, %r6, %r9;
    div.u32 %r11, %r6, %r9;
    rem.u32 %r12, %r11, %r2;
    div.u32 %r13, %r11, %r2;

    shl.b32 %r14, %r10, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mad.lo.u32 %r18, %r13, %r2, %r12;
    mul.lo.u32 %r18, %r18, %r3;

    mov.u32 %r20, 0;
tap_loop:
    setp.ge.u32 %p1, %r20, 9;
    @%p1 bra tap_done;
    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;
    add.s32 %r23, %r12, %r21;
    setp.lt.s32 %p2, %r23, 0;
    @%p2 bra tap_next;
    setp.ge.s32 %p2, %r23, %r2;
    @%p2 bra tap_next;

    mad.lo.u32 %r24, %r13, %r2, %r23;
    mul.lo.u32 %r24, %r24, %r3;
    mul.lo.u32 %r24, %r24, %r4;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r4;
    @%p1 bra tap_next;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    add.s32 %r30, %r30, %r22;
    add.u32 %r31, %r25, %r29;
    setp.lt.s32 %p2, %r30, %r3;
    setp.ge.s32 %p3, %r30, 0;
    setp.lt.u32 %p4, %r31, %r4;
    and.pred %p2, %p2, %p3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    add.u32 %r32, %r32, %r24;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r4;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r32, %r20, %r4, %r30;
    mad.lo.u32 %r33, %r32, %r5, %r31;
    mul.wide.u32 %rd7, %r33, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;

tap_next:
    add.u32 %r20, %r20, 1;
    bra tap_loop;
tap_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r5;
    @!%p1 bra epi_end;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f18, [%rd8];
    mul.lo.u32 %r32, %r18, %r5;
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f10, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f11, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f12, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f13, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f14, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f15, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f16, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f17, %f18;
    st.global.f32 [%rd8], %f1;

epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DX_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dx(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    add.u32 %r9, %r3, 31;
    shr.u32 %r9, %r9, 5;
    rem.u32 %r10, %r6, %r9;
    div.u32 %r11, %r6, %r9;
    rem.u32 %r12, %r11, %r2;
    div.u32 %r13, %r11, %r2;

    shl.b32 %r14, %r10, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mad.lo.u32 %r18, %r13, %r2, %r12;
    mul.lo.u32 %r18, %r18, %r3;

    mov.u32 %r20, 0;
tap_loop:
    setp.ge.u32 %p1, %r20, 9;
    @%p1 bra tap_done;
    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;
    sub.s32 %r23, %r12, %r21;
    setp.lt.s32 %p2, %r23, 0;
    @%p2 bra tap_next;
    setp.ge.s32 %p2, %r23, %r2;
    @%p2 bra tap_next;

    mad.lo.u32 %r24, %r13, %r2, %r23;
    mul.lo.u32 %r24, %r24, %r3;
    mul.lo.u32 %r24, %r24, %r5;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r5;
    @%p1 bra tap_next;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    sub.s32 %r30, %r30, %r22;
    add.u32 %r31, %r25, %r29;
    setp.lt.s32 %p2, %r30, %r3;
    setp.ge.s32 %p3, %r30, 0;
    setp.lt.u32 %p4, %r31, %r5;
    and.pred %p2, %p2, %p3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    add.u32 %r32, %r32, %r24;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r5;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    mad.lo.u32 %r32, %r32, 9, %r20;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;

tap_next:
    add.u32 %r20, %r20, 1;
    bra tap_loop;
tap_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r4;
    @!%p1 bra epi_end;
    mul.lo.u32 %r32, %r18, %r4;
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DW_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dw(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<8>;
    .reg .b32 %r<44>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r20, %ctaid.z;
    mov.u32 %r8, %tid.x;

    shl.b32 %r14, %r6, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mul.lo.u32 %r18, %r1, %r2;
    mul.lo.u32 %r18, %r18, %r3;

    mov.u32 %r25, 0;
p_loop:
    setp.ge.u32 %p1, %r25, %r18;
    @%p1 bra p_done;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r14, %r29;
    setp.lt.u32 %p2, %r30, %r18;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r18;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;

    rem.u32 %r32, %r30, %r3;
    div.u32 %r33, %r30, %r3;
    rem.u32 %r34, %r33, %r2;
    div.u32 %r35, %r33, %r2;
    add.s32 %r36, %r32, %r22;
    add.s32 %r37, %r34, %r21;
    setp.lt.s32 %p4, %r36, 0;
    setp.ge.s32 %p5, %r36, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r37, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r37, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra sb_store;
    mad.lo.u32 %r38, %r35, %r2, %r37;
    mul.lo.u32 %r38, %r38, %r3;
    add.u32 %r38, %r38, %r36;
    mad.lo.u32 %r38, %r38, %r4, %r31;
    mul.wide.u32 %rd7, %r38, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r39, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r39, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 3;
    mad.lo.u32 %r28, %r26, 32, %r28;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 1;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 2;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 3;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 4;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 5;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 6;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 7;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra p_loop;
p_done:

    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DB_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_db(
    .param .u64 dy,
    .param .u64 db,
    .param .u32 p,
    .param .u32 cout
)
.maxntid 128
{
    .reg .pred %p<3>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [db];
    ld.param.u32 %r1, [p];
    ld.param.u32 %r2, [cout];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 128, %r4;
    setp.lt.u32 %p1, %r5, %r2;
    @!%p1 bra db_end;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r6, 0;
db_loop:
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra db_done;
    mad.lo.u32 %r7, %r6, %r2, %r5;
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r6, %r6, 1;
    bra db_loop;
db_done:
    mul.wide.u32 %rd5, %r5, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
db_end:
    ret;
}
"#;


/// 3x3 conv forward on NHWC tensors: x (n, h, wd, cin) -> y (n, h, wd, cout).
/// `wt` is the transposed weight, shape (9*cin, cout), k = (ky*3 + kx)*cin + ci.
pub fn conv3_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || wt.len() != 9 * cin * cout || b.len() != cout {
        return Err("conv3_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * h * wd * cout)?;
    let module = gpu.module(CONV3_NHWC_FWD_PTX)?;
    let func = module.function("conv3_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    let nbx = (wd + 31) / 32;
    func.launch(
        ((nbx * h * n) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    by.to_vec()
}

/// 3x3 conv input gradient on NHWC tensors. `w` is the model weight, (cout, 9, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * h * wd * cout || w.len() != cout * 9 * cin {
        return Err("conv3_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    let module = gpu.module(CONV3_NHWC_DX_PTX)?;
    let func = module.function("conv3_nhwc_dx")?;
    let mut pdy = bdy.ptr();
    let mut pw = bw.ptr();
    let mut pdx = bdx.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    let nbx = (wd + 31) / 32;
    func.launch(
        ((nbx * h * n) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdx.to_vec()
}

/// 3x3 conv weight gradient on NHWC tensors, returned in the model layout (cout, 9, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || dy.len() != n * h * wd * cout {
        return Err("conv3_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    let module = gpu.module(CONV3_NHWC_DW_PTX)?;
    let func = module.function("conv3_nhwc_dw")?;
    let mut px = bx.ptr();
    let mut pdy = bdy.ptr();
    let mut pdw = bdw.ptr();
    let mut pn: u32 = n as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pn as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdw.to_vec()
}

/// 3x3 conv bias gradient: sum of dy over all pixels, per output channel.
pub fn conv3_nhwc_db(
    gpu: &Gpu,
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * h * wd * cout {
        return Err("conv3_nhwc_db: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdb = gpu.alloc(cout)?;
    let module = gpu.module(CONV3_NHWC_DB_PTX)?;
    let func = module.function("conv3_nhwc_db")?;
    let mut pdy = bdy.ptr();
    let mut pdb = bdb.ptr();
    let mut pp: u32 = (n * h * wd) as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdb as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 127) / 128) as u32, 1, 1), (128, 1, 1), 0, &mut params)?;
    bdb.to_vec()
}

/// Model weight (cout, 9, cin) -> transposed (9*cin, cout) for the NHWC forward kernel.
pub fn transpose_conv_weight(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 9 * cin * cout];
    for co in 0..cout {
        for tap in 0..9 {
            for ci in 0..cin {
                out[(tap * cin + ci) * cout + co] = w[(co * cin + ci) * 9 + tap];
            }
        }
    }
    out
}

/// NCHW (n, c, h, wd) -> NHWC (n, h, wd, c), host side (used by the layout switch).
pub fn nchw_to_nhwc(x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for b in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..wd {
                    out[((b * h + y) * wd + xx) * c + ch] = x[((b * c + ch) * h + y) * wd + xx];
                }
            }
        }
    }
    out
}

/// NHWC (n, h, wd, c) -> NCHW (n, c, h, wd), host side.
pub fn nhwc_to_nchw(x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for b in 0..n {
        for ch in 0..c {
            for y in 0..h {
                for xx in 0..wd {
                    out[((b * c + ch) * h + y) * wd + xx] = x[((b * h + y) * wd + xx) * c + ch];
                }
            }
        }
    }
    out
}


// ---------------------------------------------------------------- NHWC helper ops

pub const BIAS_ADD_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry bias_add_nhwc(
    .param .u64 y,
    .param .u64 bias,
    .param .u32 total,
    .param .u32 c
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<12>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [bias];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.u32 %r5, %r3, 256, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra ba_end;
    rem.u32 %r6, %r5, %r2;
    mul.wide.u32 %rd3, %r5, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r6, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
ba_end:
    ret;
}
"#;

pub const CONCAT_CH_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry concat_ch_nhwc(
    .param .u64 a,
    .param .u64 b,
    .param .u64 out,
    .param .u32 total,
    .param .u32 ca,
    .param .u32 ctot
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [a];
    ld.param.u64 %rd2, [b];
    ld.param.u64 %rd3, [out];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [ca];
    ld.param.u32 %r3, [ctot];

    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r4, 256, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra cc_end;

    rem.u32 %r7, %r6, %r3;
    div.u32 %r8, %r6, %r3;
    setp.lt.u32 %p1, %r7, %r2;
    @%p1 bra cc_a;
    sub.u32 %r9, %r7, %r2;
    sub.u32 %r10, %r3, %r2;
    mad.lo.u32 %r11, %r8, %r10, %r9;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd2, %rd4;
    bra cc_ld;
cc_a:
    mad.lo.u32 %r11, %r8, %r2, %r7;
    mul.wide.u32 %rd4, %r11, 4;
    add.u64 %rd5, %rd1, %rd4;
cc_ld:
    ld.global.f32 %f1, [%rd5];
    mul.wide.u32 %rd6, %r6, 4;
    add.u64 %rd7, %rd3, %rd6;
    st.global.f32 [%rd7], %f1;
cc_end:
    ret;
}
"#;

pub const SLICE_CH_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry slice_ch_nhwc(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 total,
    .param .u32 c_total,
    .param .u32 c_off,
    .param .u32 c_sel
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c_total];
    ld.param.u32 %r3, [c_off];
    ld.param.u32 %r4, [c_sel];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 256, %r6;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra sl_end;

    rem.u32 %r8, %r7, %r4;
    div.u32 %r9, %r7, %r4;
    add.u32 %r10, %r8, %r3;
    mad.lo.u32 %r11, %r9, %r2, %r10;
    mul.wide.u32 %rd3, %r11, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
sl_end:
    ret;
}
"#;

pub const UPSAMPLE2X_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry upsample2x_nhwc(
    .param .u64 x,
    .param .u64 y,
    .param .u32 total,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<20>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 256, %r6;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra up_end;

    rem.u32 %r8, %r7, %r2;
    div.u32 %r9, %r7, %r2;
    shl.b32 %r10, %r4, 1;
    rem.u32 %r11, %r9, %r10;
    div.u32 %r12, %r9, %r10;
    shl.b32 %r13, %r3, 1;
    rem.u32 %r14, %r12, %r13;
    div.u32 %r15, %r12, %r13;

    shr.u32 %r16, %r14, 1;
    shr.u32 %r17, %r11, 1;
    mad.lo.u32 %r18, %r15, %r3, %r16;
    mad.lo.u32 %r18, %r18, %r4, %r17;
    mad.lo.u32 %r18, %r18, %r2, %r8;
    mul.wide.u32 %rd3, %r18, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
up_end:
    ret;
}
"#;

pub const UPSAMPLE2X_BWD_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry upsample2x_bwd_nhwc(
    .param .u64 dy,
    .param .u64 dx,
    .param .u32 total,
    .param .u32 c,
    .param .u32 h,
    .param .u32 wd
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<24>;
    .reg .b64 %rd<10>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [dx];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [h];
    ld.param.u32 %r4, [wd];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r5, 256, %r6;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra ub_end;

    rem.u32 %r8, %r7, %r2;
    div.u32 %r9, %r7, %r2;
    rem.u32 %r10, %r9, %r4;
    div.u32 %r11, %r9, %r4;
    rem.u32 %r12, %r11, %r3;
    div.u32 %r13, %r11, %r3;

    shl.b32 %r14, %r4, 1;
    shl.b32 %r15, %r3, 1;
    shl.b32 %r16, %r12, 1;
    shl.b32 %r17, %r10, 1;

    mov.f32 %f1, 0f00000000;
    mov.u32 %r18, 0;
ub_row:
    setp.ge.u32 %p1, %r18, 2;
    @%p1 bra ub_done;
    mov.u32 %r19, 0;
ub_col:
    setp.ge.u32 %p1, %r19, 2;
    @%p1 bra ub_row_next;
    add.u32 %r20, %r16, %r18;
    add.u32 %r21, %r17, %r19;
    mad.lo.u32 %r22, %r13, %r15, %r20;
    mad.lo.u32 %r22, %r22, %r14, %r21;
    mad.lo.u32 %r22, %r22, %r2, %r8;
    mul.wide.u32 %rd3, %r22, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r19, %r19, 1;
    bra ub_col;
ub_row_next:
    add.u32 %r18, %r18, 1;
    bra ub_row;
ub_done:
    mul.wide.u32 %rd5, %r7, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
ub_end:
    ret;
}
"#;

pub const NHWC_TO_BHND_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry nhwc_to_bhnd(
    .param .u64 x,
    .param .u64 y,
    .param .u32 total,
    .param .u32 c,
    .param .u32 hw,
    .param .u32 heads,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [heads];
    ld.param.u32 %r5, [d];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r6, 256, %r7;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra tb_end;

    rem.u32 %r9, %r8, %r2;
    div.u32 %r10, %r8, %r2;
    rem.u32 %r11, %r10, %r3;
    div.u32 %r12, %r10, %r3;
    div.u32 %r13, %r9, %r5;
    rem.u32 %r14, %r9, %r5;

    mad.lo.u32 %r15, %r12, %r4, %r13;
    mad.lo.u32 %r15, %r15, %r3, %r11;
    mad.lo.u32 %r15, %r15, %r5, %r14;
    mul.wide.u32 %rd3, %r8, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r15, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
tb_end:
    ret;
}
"#;

pub const BHND_TO_NHWC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry bhnd_to_nhwc(
    .param .u64 x,
    .param .u64 y,
    .param .u32 total,
    .param .u32 c,
    .param .u32 hw,
    .param .u32 heads,
    .param .u32 d
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<18>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [heads];
    ld.param.u32 %r5, [d];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %tid.x;
    mad.lo.u32 %r8, %r6, 256, %r7;
    setp.ge.u32 %p1, %r8, %r1;
    @%p1 bra fb_end;

    rem.u32 %r9, %r8, %r2;
    div.u32 %r10, %r8, %r2;
    rem.u32 %r11, %r10, %r3;
    div.u32 %r12, %r10, %r3;
    div.u32 %r13, %r9, %r5;
    rem.u32 %r14, %r9, %r5;

    mad.lo.u32 %r15, %r12, %r4, %r13;
    mad.lo.u32 %r15, %r15, %r3, %r11;
    mad.lo.u32 %r15, %r15, %r5, %r14;
    mul.wide.u32 %rd3, %r15, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r8, 4;
    add.u64 %rd6, %rd2, %rd5;
    st.global.f32 [%rd6], %f1;
fb_end:
    ret;
}
"#;


fn grid_for(total: usize) -> u32 {
    ((total + 255) / 256) as u32
}

/// y[i] += bias[i % c] on a channels-last tensor.
pub fn bias_add_nhwc(gpu: &Gpu, y: &mut [f32], bias: &[f32], c: usize) -> Result<(), String> {
    if y.len() % c != 0 || bias.len() != c {
        return Err("bias_add_nhwc: bad shapes".to_string());
    }
    let by = Buffer::from_slice(gpu, y)?;
    let bb = Buffer::from_slice(gpu, bias)?;
    let module = gpu.module(BIAS_ADD_NHWC_PTX)?;
    let func = module.function("bias_add_nhwc")?;
    let mut py = by.ptr();
    let mut pb = bb.ptr();
    let mut pt: u32 = y.len() as u32;
    let mut pc: u32 = c as u32;
    let mut params: [*mut c_void; 4] = [
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(y.len()), 1, 1), (256, 1, 1), 0, &mut params)?;
    let v = by.to_vec()?;
    y.copy_from_slice(&v);
    Ok(())
}

/// Channel concat on channels-last tensors: (n, hw, ca) + (n, hw, cb) -> (n, hw, ca+cb).
pub fn concat_ch_nhwc(
    gpu: &Gpu,
    a: &[f32],
    ca: usize,
    b: &[f32],
    cb: usize,
    n: usize,
    hw: usize,
) -> Result<Vec<f32>, String> {
    let total = n * hw * (ca + cb);
    if a.len() != n * hw * ca || b.len() != n * hw * cb {
        return Err("concat_ch_nhwc: bad shapes".to_string());
    }
    let ba = Buffer::from_slice(gpu, a)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let bo = gpu.alloc(total)?;
    let module = gpu.module(CONCAT_CH_NHWC_PTX)?;
    let func = module.function("concat_ch_nhwc")?;
    let mut pa = ba.ptr();
    let mut pb = bb.ptr();
    let mut po = bo.ptr();
    let mut pt: u32 = total as u32;
    let mut pca: u32 = ca as u32;
    let mut pct: u32 = (ca + cb) as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pa as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut po as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pca as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    bo.to_vec()
}

/// Channel slice on channels-last tensors: dst = src[:, :, c_off .. c_off + c_sel].
pub fn slice_ch_nhwc(
    gpu: &Gpu,
    src: &[f32],
    n: usize,
    hw: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
) -> Result<Vec<f32>, String> {
    let total = n * hw * c_sel;
    if src.len() != n * hw * c_total {
        return Err("slice_ch_nhwc: bad shapes".to_string());
    }
    let bs = Buffer::from_slice(gpu, src)?;
    let bd = gpu.alloc(total)?;
    let module = gpu.module(SLICE_CH_NHWC_PTX)?;
    let func = module.function("slice_ch_nhwc")?;
    let mut ps = bs.ptr();
    let mut pd = bd.ptr();
    let mut pt: u32 = total as u32;
    let mut pct: u32 = c_total as u32;
    let mut pco: u32 = c_off as u32;
    let mut pcs: u32 = c_sel as u32;
    let mut params: [*mut c_void; 6] = [
        &mut ps as *mut CUdeviceptr as *mut c_void,
        &mut pd as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pct as *mut u32 as *mut c_void,
        &mut pco as *mut u32 as *mut c_void,
        &mut pcs as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    bd.to_vec()
}

/// Nearest-neighbour 2x upsample on channels-last tensors.
pub fn upsample2x_nhwc(gpu: &Gpu, x: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * 4 * h * wd * c;
    if x.len() != n * h * wd * c {
        return Err("upsample2x_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(UPSAMPLE2X_NHWC_PTX)?;
    let func = module.function("upsample2x_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// Upsample backward (2x2 block sum) on channels-last tensors.
pub fn upsample2x_bwd_nhwc(gpu: &Gpu, dy: &[f32], n: usize, c: usize, h: usize, wd: usize) -> Result<Vec<f32>, String> {
    let total = n * h * wd * c;
    if dy.len() != 4 * total {
        return Err("upsample2x_bwd_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, dy)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(UPSAMPLE2X_BWD_NHWC_PTX)?;
    let func = module.function("upsample2x_bwd_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut ph: u32 = h as u32;
    let mut pwd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut ph as *mut u32 as *mut c_void,
        &mut pwd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// (n, hw, c) -> (n*heads, hw, d) with c = heads*d.
pub fn nhwc_to_bhnd(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    hw: usize,
    c: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    let total = x.len();
    if total != n * hw * c || c % heads != 0 {
        return Err("nhwc_to_bhnd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(NHWC_TO_BHND_PTX)?;
    let func = module.function("nhwc_to_bhnd")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pheads: u32 = heads as u32;
    let mut pd: u32 = (c / heads) as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// (n*heads, hw, d) -> (n, hw, c) with c = heads*d.
pub fn bhnd_to_nhwc(
    gpu: &Gpu,
    x: &[f32],
    n: usize,
    hw: usize,
    c: usize,
    heads: usize,
) -> Result<Vec<f32>, String> {
    let total = x.len();
    if total != n * hw * c || c % heads != 0 {
        return Err("bhnd_to_nhwc: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let by = gpu.alloc(total)?;
    let module = gpu.module(BHND_TO_NHWC_PTX)?;
    let func = module.function("bhnd_to_nhwc")?;
    let mut px = bx.ptr();
    let mut py = by.ptr();
    let mut pt: u32 = total as u32;
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pheads: u32 = heads as u32;
    let mut pd: u32 = (c / heads) as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pt as *mut u32 as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pheads as *mut u32 as *mut c_void,
        &mut pd as *mut u32 as *mut c_void,
    ];
    func.launch((grid_for(total), 1, 1), (256, 1, 1), 0, &mut params)?;
    by.to_vec()
}


// ---------------------------------------------------------------- NHWC conv1x1 / groupnorm

pub const CONV1X1_NHWC_FWD_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_nhwc_fwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 p,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];
    ld.param.u32 %r1, [p];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;
    shl.b32 %r14, %r6, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r4;
    @%p1 bra kt_done;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    add.u32 %r31, %r25, %r29;
    setp.lt.u32 %p2, %r30, %r1;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r4;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r33, %r30, %r5, %r31;
    mul.wide.u32 %rd7, %r33, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;
kt_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r5;
    @!%p1 bra epi_end;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f18, [%rd8];
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f10, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f11, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f12, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f13, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f14, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f15, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f16, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f17, %f18;
    st.global.f32 [%rd8], %f1;

epi_end:
    ret;
}
"#;

pub const CONV1X1_NHWC_DX_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_nhwc_dx(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 p,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [p];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;
    shl.b32 %r14, %r6, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r5;
    @%p1 bra kt_done;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    add.u32 %r31, %r25, %r29;
    setp.lt.u32 %p2, %r30, %r1;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r5;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r33, %r30, %r4, %r31;
    mul.wide.u32 %rd7, %r33, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;
kt_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r4;
    @!%p1 bra epi_end;
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r1;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;

pub const CONV1X1_NHWC_DW_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv1x1_nhwc_dw(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 p,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [p];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;
    shl.b32 %r14, %r6, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.u32 %r25, 0;
p_loop:
    setp.ge.u32 %p1, %r25, %r1;
    @%p1 bra p_done;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r14, %r29;
    setp.lt.u32 %p2, %r30, %r1;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r1;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 3;
    mad.lo.u32 %r28, %r26, 32, %r28;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 1;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 2;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 3;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 4;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 5;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 6;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 7;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra p_loop;
p_done:

    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;

pub const GN_SILU_NHWC_FWD_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry gn_silu_nhwc_fwd(
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 beta,
    .param .u64 y,
    .param .u64 mean,
    .param .u64 rstd,
    .param .u32 c,
    .param .u32 hw,
    .param .u32 groups,
    .param .f32 eps,
    .param .u32 silu
)
.maxntid 256
{
    .shared .align 4 .f32 s1[256];
    .shared .align 4 .f32 s2[256];

    .reg .pred %p<3>;
    .reg .b32 %r<26>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<16>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [gamma];
    ld.param.u64 %rd3, [beta];
    ld.param.u64 %rd4, [y];
    ld.param.u64 %rd5, [mean];
    ld.param.u64 %rd6, [rstd];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [groups];
    ld.param.f32 %f15, [eps];
    ld.param.u32 %r20, [silu];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    div.u32 %r7, %r5, %r4;
    rem.u32 %r8, %r5, %r4;
    div.u32 %r9, %r2, %r4;
    mul.lo.u32 %r10, %r3, %r9;
    mul.lo.u32 %r11, %r7, %r3;
    mul.lo.u32 %r11, %r11, %r2;
    mad.lo.u32 %r11, %r8, %r9, %r11;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r12, %r6;
gf_p1:
    setp.ge.u32 %p1, %r12, %r10;
    @%p1 bra gf_p1_done;
    div.u32 %r13, %r12, %r9;
    rem.u32 %r14, %r12, %r9;
    mad.lo.u32 %r15, %r13, %r2, %r14;
    add.u32 %r15, %r15, %r11;
    mul.wide.u32 %rd7, %r15, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    add.f32 %f1, %f1, %f3;
    fma.rn.f32 %f2, %f3, %f3, %f2;
    add.u32 %r12, %r12, 256;
    bra gf_p1;
gf_p1_done:

    mov.u64 %rd9, s1;
    mov.u64 %rd10, s2;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd9, %rd7;
    st.shared.f32 [%rd8], %f1;
    add.u64 %rd8, %rd10, %rd7;
    st.shared.f32 [%rd8], %f2;
    bar.sync 0;

    mov.u32 %r16, 128;
gf_red:
    setp.eq.u32 %p1, %r16, 0;
    @%p1 bra gf_red_done;
    setp.lt.u32 %p2, %r6, %r16;
    @!%p2 bra gf_red_skip;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd9, %rd7;
    ld.shared.f32 %f3, [%rd8];
    add.u32 %r17, %r6, %r16;
    mul.wide.u32 %rd11, %r17, 4;
    add.u64 %rd8, %rd9, %rd11;
    ld.shared.f32 %f4, [%rd8];
    add.f32 %f3, %f3, %f4;
    mul.wide.u32 %rd7, %r6, 4;
    add.u64 %rd8, %rd9, %rd7;
    st.shared.f32 [%rd8], %f3;
    add.u64 %rd8, %rd10, %rd7;
    ld.shared.f32 %f3, [%rd8];
    add.u64 %rd8, %rd10, %rd11;
    ld.shared.f32 %f4, [%rd8];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd8, %rd10, %rd7;
    st.shared.f32 [%rd8], %f3;
gf_red_skip:
    bar.sync 0;
    shr.u32 %r16, %r16, 1;
    bra gf_red;
gf_red_done:

    ld.shared.f32 %f1, [%rd9];
    ld.shared.f32 %f2, [%rd10];
    cvt.rn.f32.u32 %f3, %r10;
    div.rn.f32 %f4, %f1, %f3;
    div.rn.f32 %f5, %f2, %f3;
    mul.f32 %f6, %f4, %f4;
    sub.f32 %f5, %f5, %f6;
    add.f32 %f5, %f5, %f15;
    rsqrt.approx.f32 %f5, %f5;

    setp.eq.u32 %p1, %r6, 0;
    @!%p1 bra gf_store_skip;
    mul.wide.u32 %rd7, %r5, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.global.f32 [%rd8], %f4;
    add.u64 %rd8, %rd6, %rd7;
    st.global.f32 [%rd8], %f5;
gf_store_skip:

    mov.u32 %r12, %r6;
gf_p2:
    setp.ge.u32 %p1, %r12, %r10;
    @%p1 bra gf_end;
    div.u32 %r13, %r12, %r9;
    rem.u32 %r14, %r12, %r9;
    mad.lo.u32 %r15, %r13, %r2, %r14;
    add.u32 %r15, %r15, %r11;
    mul.wide.u32 %rd7, %r15, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f3, [%rd8];
    sub.f32 %f3, %f3, %f4;
    mul.f32 %f3, %f3, %f5;
    mad.lo.u32 %r17, %r8, %r9, %r14;
    mul.wide.u32 %rd11, %r17, 4;
    add.u64 %rd8, %rd2, %rd11;
    ld.global.f32 %f8, [%rd8];
    add.u64 %rd8, %rd3, %rd11;
    ld.global.f32 %f9, [%rd8];
    fma.rn.f32 %f3, %f3, %f8, %f9;
    mov.f32 %f7, %f3;
    setp.eq.u32 %p1, %r20, 0;
    @%p1 bra gf_nosilu;
    mul.f32 %f7, %f3, 0fBFB8AA3B;
    ex2.approx.f32 %f7, %f7;
    add.f32 %f7, %f7, 0f3F800000;
    div.rn.f32 %f7, %f3, %f7;
gf_nosilu:
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f7;
    add.u32 %r12, %r12, 256;
    bra gf_p2;
gf_end:
    ret;
}
"#;

pub const GN_SILU_NHWC_BWD_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry gn_silu_nhwc_bwd(
    .param .u64 dy,
    .param .u64 x,
    .param .u64 gamma,
    .param .u64 mean,
    .param .u64 rstd,
    .param .u64 dx,
    .param .u64 dgamma,
    .param .u64 dbeta,
    .param .u64 beta,
    .param .u32 c,
    .param .u32 hw,
    .param .u32 groups,
    .param .u32 silu
)
.maxntid 256
{
    .shared .align 4 .f32 s1[256];
    .shared .align 4 .f32 s2[256];
    .shared .align 4 .f32 sdg[256];
    .shared .align 4 .f32 sdb[256];

    .reg .pred %p<3>;
    .reg .b32 %r<30>;
    .reg .b64 %rd<18>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [x];
    ld.param.u64 %rd3, [gamma];
    ld.param.u64 %rd4, [mean];
    ld.param.u64 %rd5, [rstd];
    ld.param.u64 %rd6, [dx];
    ld.param.u64 %rd7, [dgamma];
    ld.param.u64 %rd8, [dbeta];
    ld.param.u64 %rd16, [beta];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r4, [groups];
    ld.param.u32 %r20, [silu];

    mov.u32 %r5, %ctaid.x;
    mov.u32 %r6, %tid.x;
    div.u32 %r7, %r5, %r4;
    rem.u32 %r8, %r5, %r4;
    div.u32 %r9, %r2, %r4;
    mul.lo.u32 %r10, %r3, %r9;
    mul.lo.u32 %r11, %r7, %r3;
    mul.lo.u32 %r11, %r11, %r2;
    mad.lo.u32 %r11, %r8, %r9, %r11;

    mul.wide.u32 %rd9, %r5, 4;
    add.u64 %rd10, %rd4, %rd9;
    ld.global.f32 %f14, [%rd10];
    add.u64 %rd10, %rd5, %rd9;
    ld.global.f32 %f15, [%rd10];

    mov.u64 %rd11, sdg;
    mov.u64 %rd12, sdb;
    setp.lt.u32 %p1, %r6, %r9;
    @!%p1 bra gb_zero_skip;
    mul.wide.u32 %rd9, %r6, 4;
    add.u64 %rd10, %rd11, %rd9;
    st.shared.f32 [%rd10], 0f00000000;
    add.u64 %rd10, %rd12, %rd9;
    st.shared.f32 [%rd10], 0f00000000;
gb_zero_skip:
    bar.sync 0;

    mov.f32 %f1, 0f00000000;
    mov.f32 %f2, 0f00000000;
    mov.u32 %r12, %r6;
gb_p1:
    setp.ge.u32 %p1, %r12, %r10;
    @%p1 bra gb_p1_done;
    div.u32 %r13, %r12, %r9;
    rem.u32 %r14, %r12, %r9;
    mad.lo.u32 %r15, %r13, %r2, %r14;
    add.u32 %r15, %r15, %r11;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd10, %rd2, %rd13;
    ld.global.f32 %f3, [%rd10];
    sub.f32 %f3, %f3, %f14;
    mul.f32 %f3, %f3, %f15;
    mov.f32 %f4, %f3;
    mad.lo.u32 %r16, %r8, %r9, %r14;
    mul.wide.u32 %rd14, %r16, 4;
    add.u64 %rd10, %rd3, %rd14;
    ld.global.f32 %f8, [%rd10];
    add.u64 %rd10, %rd16, %rd14;
    ld.global.f32 %f9, [%rd10];
    fma.rn.f32 %f5, %f4, %f8, %f9;
    mov.f32 %f6, 0f3F800000;
    setp.eq.u32 %p1, %r20, 0;
    @%p1 bra gb_p1_nosilu;
    mul.f32 %f6, %f5, 0fBFB8AA3B;
    ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 0f3F800000;
    div.rn.f32 %f6, 0f3F800000, %f6;
    sub.f32 %f7, 0f3F800000, %f6;
    fma.rn.f32 %f7, %f5, %f7, 0f3F800000;
    mul.f32 %f6, %f6, %f7;
gb_p1_nosilu:
    add.u64 %rd10, %rd1, %rd13;
    ld.global.f32 %f7, [%rd10];
    mul.f32 %f7, %f7, %f6;
    mul.f32 %f7, %f7, %f8;
    add.f32 %f1, %f1, %f7;
    fma.rn.f32 %f2, %f7, %f4, %f2;
    add.u32 %r12, %r12, 256;
    bra gb_p1;
gb_p1_done:

    mov.u64 %rd9, s1;
    mov.u64 %rd10, s2;
    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd9, %rd13;
    st.shared.f32 [%rd14], %f1;
    add.u64 %rd14, %rd10, %rd13;
    st.shared.f32 [%rd14], %f2;
    bar.sync 0;

    mov.u32 %r16, 128;
gb_red:
    setp.eq.u32 %p1, %r16, 0;
    @%p1 bra gb_red_done;
    setp.lt.u32 %p2, %r6, %r16;
    @!%p2 bra gb_red_skip;
    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd9, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.u32 %r17, %r6, %r16;
    mul.wide.u32 %rd15, %r17, 4;
    add.u64 %rd14, %rd9, %rd15;
    ld.shared.f32 %f4, [%rd14];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd14, %rd9, %rd13;
    st.shared.f32 [%rd14], %f3;
    add.u64 %rd14, %rd10, %rd13;
    ld.shared.f32 %f3, [%rd14];
    add.u64 %rd14, %rd10, %rd15;
    ld.shared.f32 %f4, [%rd14];
    add.f32 %f3, %f3, %f4;
    add.u64 %rd14, %rd10, %rd13;
    st.shared.f32 [%rd14], %f3;
gb_red_skip:
    bar.sync 0;
    shr.u32 %r16, %r16, 1;
    bra gb_red;
gb_red_done:

    ld.shared.f32 %f1, [%rd9];
    ld.shared.f32 %f2, [%rd10];
    cvt.rn.f32.u32 %f3, %r10;
    div.rn.f32 %f1, %f1, %f3;
    div.rn.f32 %f2, %f2, %f3;

    mov.u32 %r12, %r6;
gb_p2:
    setp.ge.u32 %p1, %r12, %r10;
    @%p1 bra gb_p2_done;
    div.u32 %r13, %r12, %r9;
    rem.u32 %r14, %r12, %r9;
    mad.lo.u32 %r15, %r13, %r2, %r14;
    add.u32 %r15, %r15, %r11;
    mul.wide.u32 %rd13, %r15, 4;
    add.u64 %rd10, %rd2, %rd13;
    ld.global.f32 %f3, [%rd10];
    sub.f32 %f3, %f3, %f14;
    mul.f32 %f3, %f3, %f15;
    mov.f32 %f4, %f3;
    mad.lo.u32 %r16, %r8, %r9, %r14;
    mul.wide.u32 %rd14, %r16, 4;
    add.u64 %rd10, %rd3, %rd14;
    ld.global.f32 %f8, [%rd10];
    add.u64 %rd10, %rd16, %rd14;
    ld.global.f32 %f9, [%rd10];
    fma.rn.f32 %f5, %f4, %f8, %f9;
    mov.f32 %f6, 0f3F800000;
    setp.eq.u32 %p1, %r20, 0;
    @%p1 bra gb_p2_nosilu;
    mul.f32 %f6, %f5, 0fBFB8AA3B;
    ex2.approx.f32 %f6, %f6;
    add.f32 %f6, %f6, 0f3F800000;
    div.rn.f32 %f6, 0f3F800000, %f6;
    sub.f32 %f7, 0f3F800000, %f6;
    fma.rn.f32 %f7, %f5, %f7, 0f3F800000;
    mul.f32 %f6, %f6, %f7;
gb_p2_nosilu:
    add.u64 %rd10, %rd1, %rd13;
    ld.global.f32 %f7, [%rd10];
    mul.f32 %f9, %f7, %f6;
    mul.f32 %f10, %f9, %f8;
    fma.rn.f32 %f11, %f4, %f2, %f1;
    sub.f32 %f11, %f10, %f11;
    mul.f32 %f11, %f11, %f15;
    add.u64 %rd10, %rd6, %rd13;
    st.global.f32 [%rd10], %f11;
    mul.f32 %f12, %f9, %f4;
    mul.wide.u32 %rd14, %r14, 4;
    add.u64 %rd10, %rd11, %rd14;
    atom.shared.add.f32 %f13, [%rd10], %f12;
    add.u64 %rd10, %rd12, %rd14;
    atom.shared.add.f32 %f13, [%rd10], %f9;
    add.u32 %r12, %r12, 256;
    bra gb_p2;
gb_p2_done:
    bar.sync 0;

    setp.lt.u32 %p1, %r6, %r9;
    @!%p1 bra gb_end;
    mul.wide.u32 %rd13, %r6, 4;
    add.u64 %rd14, %rd11, %rd13;
    ld.shared.f32 %f12, [%rd14];
    add.u64 %rd14, %rd12, %rd13;
    ld.shared.f32 %f13, [%rd14];
    mad.lo.u32 %r18, %r8, %r9, %r6;
    mul.wide.u32 %rd15, %r18, 4;
    add.u64 %rd10, %rd7, %rd15;
    atom.global.add.f32 %f12, [%rd10], %f12;
    add.u64 %rd10, %rd8, %rd15;
    atom.global.add.f32 %f13, [%rd10], %f13;
gb_end:
    ret;
}
"#;


/// 1x1 conv forward on channels-last tensors: (P, cin) x wt(cin, cout) + b.
pub fn conv1x1_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != p * cin || wt.len() != cin * cout || b.len() != cout {
        return Err("conv1x1_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(p * cout)?;
    let module = gpu.module(CONV1X1_NHWC_FWD_PTX)?;
    let func = module.function("conv1x1_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pw = bw.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 7] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)?;
    by.to_vec()
}

/// 1x1 conv input gradient: dx = dy (P, cout) x w (cout, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != p * cout || w.len() != cout * cin {
        return Err("conv1x1_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(p * cin)?;
    let module = gpu.module(CONV1X1_NHWC_DX_PTX)?;
    let func = module.function("conv1x1_nhwc_dx")?;
    let mut pdy = bdy.ptr();
    let mut pw = bw.ptr();
    let mut pdx = bdx.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pw as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)?;
    bdx.to_vec()
}

/// 1x1 conv weight gradient: dw (cout, cin) = dy^T x.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != p * cin || dy.len() != p * cout {
        return Err("conv1x1_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * cin)?;
    let module = gpu.module(CONV1X1_NHWC_DW_PTX)?;
    let func = module.function("conv1x1_nhwc_dw")?;
    let mut px = bx.ptr();
    let mut pdy = bdy.ptr();
    let mut pdw = bdw.ptr();
    let mut pp: u32 = p as u32;
    let mut pcin: u32 = cin as u32;
    let mut pcout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut pdw as *mut CUdeviceptr as *mut c_void,
        &mut pp as *mut u32 as *mut c_void,
        &mut pcin as *mut u32 as *mut c_void,
        &mut pcout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )?;
    bdw.to_vec()
}

/// Transpose a 1x1 weight (cout, cin) -> (cin, cout) for the forward kernel.
pub fn transpose_conv1x1_weight(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; cin * cout];
    for co in 0..cout {
        for ci in 0..cin {
            out[ci * cout + co] = w[co * cin + ci];
        }
    }
    out
}

/// Fused GroupNorm + SiLU forward on channels-last tensors.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    n: usize,
    c: usize,
    hw: usize,
    groups: usize,
    eps: f32,
    silu: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if x.len() != n * hw * c || gamma.len() != c || beta.len() != c || c % groups != 0 {
        return Err("gn_silu_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bb = Buffer::from_slice(gpu, beta)?;
    let by = gpu.alloc(x.len())?;
    let bm = gpu.alloc(n * groups)?;
    let br = gpu.alloc(n * groups)?;
    let module = gpu.module(GN_SILU_NHWC_FWD_PTX)?;
    let func = module.function("gn_silu_nhwc_fwd")?;
    let mut px = bx.ptr();
    let mut pg = bg.ptr();
    let mut pb = bb.ptr();
    let mut py = by.ptr();
    let mut pm = bm.ptr();
    let mut pr = br.ptr();
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pgroups: u32 = groups as u32;
    let mut peps: f32 = eps;
    let mut psilu: u32 = silu as u32;
    let mut params: [*mut c_void; 11] = [
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pb as *mut CUdeviceptr as *mut c_void,
        &mut py as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut peps as *mut f32 as *mut c_void,
        &mut psilu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((by.to_vec()?, bm.to_vec()?, br.to_vec()?))
}

/// Fused GroupNorm + SiLU backward on channels-last tensors. dgamma/dbeta accumulate.
#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_bwd(
    gpu: &Gpu,
    dy: &[f32],
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    mean: &[f32],
    rstd: &[f32],
    n: usize,
    c: usize,
    hw: usize,
    groups: usize,
    silu: bool,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
    if dy.len() != n * hw * c || x.len() != dy.len() || gamma.len() != c || beta.len() != c {
        return Err("gn_silu_nhwc_bwd: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bx = Buffer::from_slice(gpu, x)?;
    let bg = Buffer::from_slice(gpu, gamma)?;
    let bbeta = Buffer::from_slice(gpu, beta)?;
    let bm = Buffer::from_slice(gpu, mean)?;
    let br = Buffer::from_slice(gpu, rstd)?;
    let bdx = gpu.alloc(x.len())?;
    let bdg = Buffer::zeros(gpu, c)?;
    let bdb = Buffer::zeros(gpu, c)?;
    let module = gpu.module(GN_SILU_NHWC_BWD_PTX)?;
    let func = module.function("gn_silu_nhwc_bwd")?;
    let mut pdy = bdy.ptr();
    let mut px = bx.ptr();
    let mut pg = bg.ptr();
    let mut pm = bm.ptr();
    let mut pr = br.ptr();
    let mut pdx = bdx.ptr();
    let mut pdg = bdg.ptr();
    let mut pdb = bdb.ptr();
    let mut pbeta = bbeta.ptr();
    let mut pc: u32 = c as u32;
    let mut phw: u32 = hw as u32;
    let mut pgroups: u32 = groups as u32;
    let mut psilu: u32 = silu as u32;
    let mut params: [*mut c_void; 13] = [
        &mut pdy as *mut CUdeviceptr as *mut c_void,
        &mut px as *mut CUdeviceptr as *mut c_void,
        &mut pg as *mut CUdeviceptr as *mut c_void,
        &mut pm as *mut CUdeviceptr as *mut c_void,
        &mut pr as *mut CUdeviceptr as *mut c_void,
        &mut pdx as *mut CUdeviceptr as *mut c_void,
        &mut pdg as *mut CUdeviceptr as *mut c_void,
        &mut pdb as *mut CUdeviceptr as *mut c_void,
        &mut pbeta as *mut CUdeviceptr as *mut c_void,
        &mut pc as *mut u32 as *mut c_void,
        &mut phw as *mut u32 as *mut c_void,
        &mut pgroups as *mut u32 as *mut c_void,
        &mut psilu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)?;
    Ok((bdx.to_vec()?, bdg.to_vec()?, bdb.to_vec()?))
}


// ---------------------------------------------------------------- NHWC stride-2 conv

pub const CONV3X3_S2_NHWC_FWD_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_fwd(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<46>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    shr.u32 %r40, %r2, 1;
    shr.u32 %r41, %r3, 1;

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    add.u32 %r9, %r41, 31;
    shr.u32 %r9, %r9, 5;
    rem.u32 %r10, %r6, %r9;
    div.u32 %r11, %r6, %r9;
    rem.u32 %r12, %r11, %r40;
    div.u32 %r13, %r11, %r40;

    shl.b32 %r14, %r10, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mad.lo.u32 %r18, %r13, %r40, %r12;
    mul.lo.u32 %r18, %r18, %r41;

    mov.u32 %r20, 0;
tap_loop:
    setp.ge.u32 %p1, %r20, 9;
    @%p1 bra tap_done;
    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r23, %r12, 1;
    add.s32 %r23, %r23, %r21;
    setp.lt.s32 %p2, %r23, 0;
    @%p2 bra tap_next;
    setp.ge.s32 %p2, %r23, %r2;
    @%p2 bra tap_next;

    mad.lo.u32 %r24, %r13, %r2, %r23;
    mul.lo.u32 %r24, %r24, %r3;
    mul.lo.u32 %r24, %r24, %r4;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r4;
    @%p1 bra tap_next;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    shl.b32 %r30, %r30, 1;
    add.s32 %r30, %r30, %r22;
    add.u32 %r31, %r25, %r29;
    setp.lt.s32 %p2, %r30, %r3;
    setp.ge.s32 %p3, %r30, 0;
    setp.lt.u32 %p4, %r31, %r4;
    and.pred %p2, %p2, %p3;
    and.pred %p2, %p2, %p4;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    add.u32 %r32, %r32, %r24;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r4;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r32, %r20, %r4, %r30;
    mad.lo.u32 %r33, %r32, %r5, %r31;
    mul.wide.u32 %rd7, %r33, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;

tap_next:
    add.u32 %r20, %r20, 1;
    bra tap_loop;
tap_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r5;
    @!%p1 bra epi_end;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd3, %rd7;
    ld.global.f32 %f18, [%rd8];
    mul.lo.u32 %r32, %r18, %r5;
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f10, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f11, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f12, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f13, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f14, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f15, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f16, %f18;
    st.global.f32 [%rd8], %f1;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r41;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r5, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    add.f32 %f1, %f17, %f18;
    st.global.f32 [%rd8], %f1;

epi_end:
    ret;
}
"#;

pub const CONV3X3_S2_NHWC_DX_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_dx(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<6>;
    .reg .b32 %r<48>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    shr.u32 %r40, %r2, 1;
    shr.u32 %r41, %r3, 1;

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    add.u32 %r9, %r3, 31;
    shr.u32 %r9, %r9, 5;
    rem.u32 %r10, %r6, %r9;
    div.u32 %r11, %r6, %r9;
    rem.u32 %r12, %r11, %r2;
    div.u32 %r13, %r11, %r2;

    shl.b32 %r14, %r10, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mad.lo.u32 %r18, %r13, %r2, %r12;
    mul.lo.u32 %r18, %r18, %r3;

    mov.u32 %r20, 0;
tap_loop:
    setp.ge.u32 %p1, %r20, 9;
    @%p1 bra tap_done;
    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;
    sub.s32 %r23, %r12, %r21;
    setp.lt.s32 %p2, %r23, 0;
    @%p2 bra tap_next;
    setp.ge.s32 %p2, %r23, %r2;
    @%p2 bra tap_next;
    and.b32 %r42, %r23, 1;
    setp.ne.u32 %p2, %r42, 0;
    @%p2 bra tap_next;
    shr.u32 %r23, %r23, 1;

    mad.lo.u32 %r24, %r13, %r40, %r23;
    mul.lo.u32 %r24, %r24, %r41;
    mul.lo.u32 %r24, %r24, %r5;

    mov.u32 %r25, 0;
kt_loop:
    setp.ge.u32 %p1, %r25, %r5;
    @%p1 bra tap_next;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 3;
    and.b32 %r29, %r27, 7;
    add.u32 %r30, %r14, %r28;
    sub.s32 %r30, %r30, %r22;
    setp.lt.s32 %p2, %r30, %r3;
    setp.ge.s32 %p3, %r30, 0;
    and.b32 %r43, %r30, 1;
    setp.eq.u32 %p4, %r43, 0;
    and.pred %p2, %p2, %p3;
    and.pred %p2, %p2, %p4;
    shr.u32 %r30, %r30, 1;
    add.u32 %r31, %r25, %r29;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    add.u32 %r32, %r32, %r24;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 8, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r5;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;
    mad.lo.u32 %r32, %r30, %r4, %r31;
    mad.lo.u32 %r32, %r32, 9, %r20;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r34, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r34, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 6;
    add.u32 %r28, %r28, %r26;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 8;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 16;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 24;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 32;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 40;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 48;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 56;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra kt_loop;

tap_next:
    add.u32 %r20, %r20, 1;
    bra tap_loop;
tap_done:

    add.u32 %r31, %r15, %r16;
    setp.lt.u32 %p1, %r31, %r4;
    @!%p1 bra epi_end;
    mul.lo.u32 %r32, %r18, %r4;
    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.ge.u32 %p2, %r34, %r3;
    @%p2 bra epi_end;
    mad.lo.u32 %r35, %r34, %r4, %r31;
    add.u32 %r35, %r35, %r32;
    mul.wide.u32 %rd7, %r35, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;

pub const CONV3X3_S2_NHWC_DW_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_dw(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 4 .f32 sA[256];
    .shared .align 4 .f32 sB[256];

    .reg .pred %p<8>;
    .reg .b32 %r<46>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<20>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    shr.u32 %r40, %r2, 1;
    shr.u32 %r41, %r3, 1;

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r20, %ctaid.z;
    mov.u32 %r8, %tid.x;

    shl.b32 %r14, %r6, 5;
    shl.b32 %r15, %r7, 5;
    and.b32 %r16, %r8, 31;
    shr.u32 %r17, %r8, 5;

    div.u32 %r21, %r20, 3;
    rem.u32 %r22, %r20, 3;
    sub.s32 %r21, %r21, 1;
    sub.s32 %r22, %r22, 1;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mul.lo.u32 %r18, %r1, %r40;
    mul.lo.u32 %r18, %r18, %r41;

    mov.u32 %r25, 0;
p_loop:
    setp.ge.u32 %p1, %r25, %r18;
    @%p1 bra p_done;

    mov.u32 %r26, 0;
sa_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sa_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r14, %r29;
    setp.lt.u32 %p2, %r30, %r18;
    setp.lt.u32 %p3, %r31, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_store;
    mad.lo.u32 %r32, %r30, %r5, %r31;
    mul.wide.u32 %rd7, %r32, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_store:
    mad.lo.u32 %r33, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r33, 4;
    add.u64 %rd10, %rd5, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sa_load;
sa_done:

    mov.u32 %r26, 0;
sb_load:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra sb_done;
    mad.lo.u32 %r27, %r26, 128, %r8;
    shr.u32 %r28, %r27, 5;
    and.b32 %r29, %r27, 31;
    add.u32 %r30, %r25, %r28;
    add.u32 %r31, %r15, %r29;
    setp.lt.u32 %p2, %r30, %r18;
    setp.lt.u32 %p3, %r31, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_store;

    rem.u32 %r32, %r30, %r41;
    div.u32 %r33, %r30, %r41;
    rem.u32 %r34, %r33, %r40;
    div.u32 %r35, %r33, %r40;
    shl.b32 %r36, %r32, 1;
    add.s32 %r36, %r36, %r22;
    shl.b32 %r37, %r34, 1;
    add.s32 %r37, %r37, %r21;
    setp.lt.s32 %p4, %r36, 0;
    setp.ge.s32 %p5, %r36, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r37, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r37, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra sb_store;
    mad.lo.u32 %r38, %r35, %r2, %r37;
    mul.lo.u32 %r38, %r38, %r3;
    add.u32 %r38, %r38, %r36;
    mad.lo.u32 %r38, %r38, %r4, %r31;
    mul.wide.u32 %rd7, %r38, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_store:
    mad.lo.u32 %r39, %r28, 32, %r29;
    mul.wide.u32 %rd9, %r39, 4;
    add.u64 %rd10, %rd6, %rd9;
    st.shared.f32 [%rd10], %f0;
    add.u32 %r26, %r26, 1;
    bra sb_load;
sb_done:

    bar.sync 0;

    mov.u32 %r26, 0;
acc_loop:
    setp.ge.u32 %p1, %r26, 8;
    @%p1 bra acc_done;
    mad.lo.u32 %r27, %r26, 32, %r16;
    mul.wide.u32 %rd9, %r27, 4;
    add.u64 %rd10, %rd6, %rd9;
    ld.shared.f32 %f0, [%rd10];
    shl.b32 %r28, %r17, 3;
    mad.lo.u32 %r28, %r26, 32, %r28;
    add.u32 %r29, %r28, 0;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f10, %f1, %f0, %f10;
    add.u32 %r29, %r28, 1;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f11, %f1, %f0, %f11;
    add.u32 %r29, %r28, 2;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f12, %f1, %f0, %f12;
    add.u32 %r29, %r28, 3;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f13, %f1, %f0, %f13;
    add.u32 %r29, %r28, 4;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f14, %f1, %f0, %f14;
    add.u32 %r29, %r28, 5;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f15, %f1, %f0, %f15;
    add.u32 %r29, %r28, 6;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f16, %f1, %f0, %f16;
    add.u32 %r29, %r28, 7;
    mul.wide.u32 %rd9, %r29, 4;
    add.u64 %rd10, %rd5, %rd9;
    ld.shared.f32 %f1, [%rd10];
    fma.rn.f32 %f17, %f1, %f0, %f17;

    add.u32 %r26, %r26, 1;
    bra acc_loop;
acc_done:

    bar.sync 0;
    add.u32 %r25, %r25, 8;
    bra p_loop;
p_done:

    mad.lo.u32 %r33, %r17, 8, 0;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
    mad.lo.u32 %r33, %r17, 8, 1;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
    mad.lo.u32 %r33, %r17, 8, 2;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
    mad.lo.u32 %r33, %r17, 8, 3;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
    mad.lo.u32 %r33, %r17, 8, 4;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
    mad.lo.u32 %r33, %r17, 8, 5;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
    mad.lo.u32 %r33, %r17, 8, 6;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
    mad.lo.u32 %r33, %r17, 8, 7;
    add.u32 %r34, %r14, %r33;
    setp.lt.u32 %p2, %r34, %r5;
    @!%p2 bra epi_end;
    add.u32 %r35, %r15, %r16;
    setp.lt.u32 %p3, %r35, %r4;
    @!%p3 bra epi_end;
    mad.lo.u32 %r36, %r34, %r4, %r35;
    mad.lo.u32 %r36, %r36, 9, %r20;
    mul.wide.u32 %rd7, %r36, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;

epi_end:
    ret;
}
"#;



// ---------------------------------------------------------------- NHWC raw launchers


#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_PTX)?;
    let func = module.function("conv3_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DX_PTX)?;
    let func = module.function("conv3_nhwc_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DW_PTX)?;
    let func = module.function("conv3_nhwc_dw")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_db_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    db: CUdeviceptr,
    pixels: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DB_PTX)?;
    let func = module.function("conv3_nhwc_db")?;
    let mut p_dy = dy;
    let mut p_db = db;
    let mut p_pixels: u32 = pixels as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_db as *mut CUdeviceptr as *mut c_void,
        &mut p_pixels as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 127) / 128) as u32, 1, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_FWD_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((((wd / 2) + 31) / 32) * (h / 2) * n) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DX_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(((((wd + 31) / 32) * h * n) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DW_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dw")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_FWD_PTX)?;
    let func = module.function("conv1x1_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dx_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_DX_PTX)?;
    let func = module.function("conv1x1_nhwc_dx")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_dw_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV1X1_NHWC_DW_PTX)?;
    let func = module.function("conv1x1_nhwc_dw")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_p: u32 = p as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_p as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch((((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1), (128, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    beta: CUdeviceptr,
    y: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    c: usize,
    hw: usize,
    groups: usize,
    eps: f32,
    silu: bool,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_NHWC_FWD_PTX)?;
    let func = module.function("gn_silu_nhwc_fwd")?;
    let mut p_x = x;
    let mut p_gamma = gamma;
    let mut p_beta = beta;
    let mut p_y = y;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_groups: u32 = groups as u32;
    let mut p_eps: f32 = eps;
    let mut p_silu: u32 = silu as u32;
    let mut params: [*mut c_void; 11] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_gamma as *mut CUdeviceptr as *mut c_void,
        &mut p_beta as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_groups as *mut u32 as *mut c_void,
        &mut p_eps as *mut f32 as *mut c_void,
        &mut p_silu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn gn_silu_nhwc_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    x: CUdeviceptr,
    gamma: CUdeviceptr,
    mean: CUdeviceptr,
    rstd: CUdeviceptr,
    dx: CUdeviceptr,
    dgamma: CUdeviceptr,
    dbeta: CUdeviceptr,
    beta: CUdeviceptr,
    c: usize,
    hw: usize,
    groups: usize,
    silu: bool,
    n: usize,
) -> Result<(), String> {
    let module = gpu.module(GN_SILU_NHWC_BWD_PTX)?;
    let func = module.function("gn_silu_nhwc_bwd")?;
    let mut p_dy = dy;
    let mut p_x = x;
    let mut p_gamma = gamma;
    let mut p_mean = mean;
    let mut p_rstd = rstd;
    let mut p_dx = dx;
    let mut p_dgamma = dgamma;
    let mut p_dbeta = dbeta;
    let mut p_beta = beta;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_groups: u32 = groups as u32;
    let mut p_silu: u32 = silu as u32;
    let mut params: [*mut c_void; 13] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_gamma as *mut CUdeviceptr as *mut c_void,
        &mut p_mean as *mut CUdeviceptr as *mut c_void,
        &mut p_rstd as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_dgamma as *mut CUdeviceptr as *mut c_void,
        &mut p_dbeta as *mut CUdeviceptr as *mut c_void,
        &mut p_beta as *mut CUdeviceptr as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_groups as *mut u32 as *mut c_void,
        &mut p_silu as *mut u32 as *mut c_void,
    ];
    func.launch(((n * groups) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn bias_add_nhwc_raw(
    gpu: &Gpu,
    y: CUdeviceptr,
    bias: CUdeviceptr,
    total: usize,
    c: usize,
) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_NHWC_PTX)?;
    let func = module.function("bias_add_nhwc")?;
    let mut p_y = y;
    let mut p_bias = bias;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_bias as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn concat_ch_nhwc_raw(
    gpu: &Gpu,
    a: CUdeviceptr,
    b: CUdeviceptr,
    out: CUdeviceptr,
    total: usize,
    ca: usize,
    ctot: usize,
) -> Result<(), String> {
    let module = gpu.module(CONCAT_CH_NHWC_PTX)?;
    let func = module.function("concat_ch_nhwc")?;
    let mut p_a = a;
    let mut p_b = b;
    let mut p_out = out;
    let mut p_total: u32 = total as u32;
    let mut p_ca: u32 = ca as u32;
    let mut p_ctot: u32 = ctot as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_a as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_out as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_ca as *mut u32 as *mut c_void,
        &mut p_ctot as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn slice_ch_nhwc_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    total: usize,
    c_total: usize,
    c_off: usize,
    c_sel: usize,
) -> Result<(), String> {
    let module = gpu.module(SLICE_CH_NHWC_PTX)?;
    let func = module.function("slice_ch_nhwc")?;
    let mut p_src = src;
    let mut p_dst = dst;
    let mut p_total: u32 = total as u32;
    let mut p_c_total: u32 = c_total as u32;
    let mut p_c_off: u32 = c_off as u32;
    let mut p_c_sel: u32 = c_sel as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_src as *mut CUdeviceptr as *mut c_void,
        &mut p_dst as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c_total as *mut u32 as *mut c_void,
        &mut p_c_off as *mut u32 as *mut c_void,
        &mut p_c_sel as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn upsample2x_nhwc_fwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_NHWC_PTX)?;
    let func = module.function("upsample2x_nhwc")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn upsample2x_nhwc_bwd_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    total: usize,
    c: usize,
    h: usize,
    wd: usize,
) -> Result<(), String> {
    let module = gpu.module(UPSAMPLE2X_BWD_NHWC_PTX)?;
    let func = module.function("upsample2x_bwd_nhwc")?;
    let mut p_dy = dy;
    let mut p_dx = dx;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn nhwc_to_bhnd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
    heads: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(NHWC_TO_BHND_PTX)?;
    let func = module.function("nhwc_to_bhnd")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_heads: u32 = heads as u32;
    let mut p_d: u32 = d as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_heads as *mut u32 as *mut c_void,
        &mut p_d as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

#[allow(clippy::too_many_arguments)]
pub fn bhnd_to_nhwc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    y: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
    heads: usize,
    d: usize,
) -> Result<(), String> {
    let module = gpu.module(BHND_TO_NHWC_PTX)?;
    let func = module.function("bhnd_to_nhwc")?;
    let mut p_x = x;
    let mut p_y = y;
    let mut p_total: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_heads: u32 = heads as u32;
    let mut p_d: u32 = d as u32;
    let mut params: [*mut c_void; 7] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_total as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_heads as *mut u32 as *mut c_void,
        &mut p_d as *mut u32 as *mut c_void,
    ];
    func.launch((((total + 255) / 256) as u32, 1, 1), (256, 1, 1), 0, &mut params)
}

/// Stride-2 3x3 conv forward on channels-last tensors; `wt` is the transposed weight (9*cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || wt.len() != 9 * cin * cout || b.len() != cout {
        return Err("conv3x3_s2_nhwc_fwd: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * (h / 2) * (wd / 2) * cout)?;
    conv3x3_s2_nhwc_fwd_raw(gpu, bx.ptr(), bw.ptr(), bb.ptr(), by.ptr(), n, h, wd, cin, cout)?;
    by.to_vec()
}

/// Stride-2 3x3 conv input gradient on channels-last tensors; `w` is (cout, cin, 3, 3).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if dy.len() != n * (h / 2) * (wd / 2) * cout || w.len() != cout * 9 * cin {
        return Err("conv3x3_s2_nhwc_dx: bad shapes".to_string());
    }
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bw = Buffer::from_slice(gpu, w)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    conv3x3_s2_nhwc_dx_raw(gpu, bdy.ptr(), bw.ptr(), bdx.ptr(), n, h, wd, cin, cout)?;
    bdx.to_vec()
}

/// Stride-2 3x3 conv weight gradient, returned in the model layout (cout, cin, 3, 3).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    if x.len() != n * h * wd * cin || dy.len() != n * (h / 2) * (wd / 2) * cout {
        return Err("conv3x3_s2_nhwc_dw: bad shapes".to_string());
    }
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    conv3x3_s2_nhwc_dw_raw(gpu, bx.ptr(), bdy.ptr(), bdw.ptr(), n, h, wd, cin, cout)?;
    bdw.to_vec()
}

/// 3x3 conv backward on channels-last tensors: dX, dW (model layout) and dB in one call.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3_nhwc_dx_raw(gpu, dy, w, dx, n, h, wd, cin, cout)?;
    conv3_nhwc_dw_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)
}

/// 1x1 conv backward on channels-last tensors: dX, dW (model layout) and dB in one call.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv1x1_nhwc_dx_raw(gpu, dy, w, dx, p, cin, cout)?;
    conv1x1_nhwc_dw_raw(gpu, x, dy, dw, p, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, p, cout)
}

/// Stride-2 3x3 conv backward on channels-last tensors: dX, dW (model layout) and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_bwd_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3x3_s2_nhwc_dx_raw(gpu, dy, w, dx, n, h, wd, cin, cout)?;
    conv3x3_s2_nhwc_dw_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * (h / 2) * (wd / 2), cout)
}


// ---------------------------------------------------------------- NHWC conv, tf32 tensor cores

pub const CONV3_NHWC_FWD_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_fwd_tc(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1152];
    .shared .align 16 .f32 sB[1152];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;          // lane
    shr.u32 %r10, %r8, 5;          // warp
    shr.u32 %r11, %r10, 1;         // warp_m
    and.b32 %r12, %r10, 1;         // warp_n
    shr.u32 %r13, %r9, 2;          // gid
    and.b32 %r14, %r9, 3;          // tig

    shl.b32 %r15, %r6, 5;          // p_base
    shl.b32 %r17, %r7, 5;          // co0
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P = n*h*wd

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r30, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r38, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r31, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r39, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r32, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r40, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r33, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r41, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r34, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r42, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r35, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r43, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r36, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r44, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r37, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r45, %r26, %r22;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r4;
    @%p1 bra tap_next;
    add.u32 %r28, %r21, 0;
    add.u32 %r29, %r21, %r9;
    // sA pixel 0: p = warp + 4*0
    and.b32 %r22, %r38, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r38, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_0;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r30;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 1: p = warp + 4*1
    and.b32 %r22, %r39, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r39, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_1;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r31;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 2: p = warp + 4*2
    and.b32 %r22, %r40, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r40, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r32;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 3: p = warp + 4*3
    and.b32 %r22, %r41, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r41, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_3;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r33;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 4: p = warp + 4*4
    and.b32 %r22, %r42, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r42, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_4;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r34;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 5: p = warp + 4*5
    and.b32 %r22, %r43, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r43, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_5;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r35;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 6: p = warp + 4*6
    and.b32 %r22, %r44, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r44, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_6;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r36;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 7: p = warp + 4*7
    and.b32 %r22, %r45, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r45, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_7;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r37;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*0, col = lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_0;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_0:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*1, col = lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_1;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_1:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*2, col = lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_2:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*3, col = lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_3;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_3:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*4, col = lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_4;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_4:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*5, col = lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_5;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_5:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*6, col = lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_6;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_6:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB row k = warp + 4*7, col = lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_7;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_7:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;      // row (pixel within the tile)
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;      // col0
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f10, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f11, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f12, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f13, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f14, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f15, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f16, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f17, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DX_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dx_tc(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1152];
    .shared .align 16 .f32 sB[1152];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r30, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r38, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r31, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r39, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r32, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r40, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r33, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r41, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r34, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r42, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r35, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r43, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r36, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r44, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r37, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r45, %r26, %r22;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r5;
    @%p1 bra tap_next;
    add.u32 %r29, %r21, %r9;
    // sA pixel 0 of dy (taps flipped)
    and.b32 %r22, %r38, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r38, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_0;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r30, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 1 of dy (taps flipped)
    and.b32 %r22, %r39, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r39, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_1;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r31, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 2 of dy (taps flipped)
    and.b32 %r22, %r40, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r40, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_2;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r32, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 3 of dy (taps flipped)
    and.b32 %r22, %r41, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r41, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_3;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r33, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 4 of dy (taps flipped)
    and.b32 %r22, %r42, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r42, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_4;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r34, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 5 of dy (taps flipped)
    and.b32 %r22, %r43, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r43, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_5;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r35, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 6 of dy (taps flipped)
    and.b32 %r22, %r44, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r44, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_6;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r36, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA pixel 7 of dy (taps flipped)
    and.b32 %r22, %r45, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    sub.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r45, 16;
    sub.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_7;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r37, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_0;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_0:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_1;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_1:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_2;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_2:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_3;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_3:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_4;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_4:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_5;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_5:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_6;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_6:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_7;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_7:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:
    ld.param.u64 %rd4, [dx];

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;      // row (pixel within the tile)
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;      // col0
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DW_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dw_tc(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1152];
    .shared .align 16 .f32 sB[1152];

    .reg .pred %p<8>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r18, %ctaid.z;        // tap
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;          // lane
    shr.u32 %r10, %r8, 5;          // warp
    shr.u32 %r11, %r10, 1;         // warp_m (co)
    and.b32 %r12, %r10, 1;         // warp_n (ci)
    shr.u32 %r13, %r9, 2;          // gid
    and.b32 %r14, %r9, 3;          // tig

    shl.b32 %r15, %r6, 5;          // co0
    shl.b32 %r17, %r7, 5;          // ci0
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P

    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r21, 0;               // p0
p_loop:
    setp.ge.u32 %p1, %r21, %r16;
    @%p1 bra p_done;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*0
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_0;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_0:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*1
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_1;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_1:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*2
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_2;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_2:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*3
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_3;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_3:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*4
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_4;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_4:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*5
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_5;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_5:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*6
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_6;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_6:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*7
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_7;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_7:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_0;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_0;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_0:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_1;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_1;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_1:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_2;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_2;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_2:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_3;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_3;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_3:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_4;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_4;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_4:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_5;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_5;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_5:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_6;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_6;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_6:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_7;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_7;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_7:
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;

    // A is (co, pixel) out of sA[pixel][co]; B is (pixel, ci) out of sB[pixel][ci]
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;

    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r28, 36, %r24;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r25;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r24;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r25;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra p_loop;
p_done:

    // epilogue: co = co0 + warp_m*16 + gid (+8), ci = ci0 + warp_n*16 + 2tig (+1, +8, +9)
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;


/// 3x3 conv forward on NHWC tensors, tf32 tensor cores (mma.sync.m16n8k8).
/// `wt` is the transposed weight (9*cin, cout).
pub fn conv3_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_TC_PTX)?;
    let func = module.function("conv3_nhwc_fwd_tc")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv input gradient on NHWC tensors, tf32 tensor cores.
/// `wdx` is the weight in the (9, cout, cin) layout (see `transpose_conv_weight_dx`).
pub fn conv3_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    wdx: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DX_TC_PTX)?;
    let func = module.function("conv3_nhwc_dx_tc")?;
    let mut p_dy = dy;
    let mut p_w = wdx;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv weight gradient on NHWC tensors, tf32 tensor cores; output is the model layout.
pub fn conv3_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DW_TC_PTX)?;
    let func = module.function("conv3_nhwc_dw_tc")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 conv backward with tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3_nhwc_dx_tc_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    conv3_nhwc_dw_tc_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)
}

/// Model weight (cout, cin, 3, 3) -> (9, cout, cin) for the tc dX kernel.
pub fn transpose_conv_weight_dx(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 9 * cout * cin];
    for co in 0..cout {
        for ci in 0..cin {
            for tap in 0..9 {
                out[(tap * cout + co) * cin + ci] = w[(co * cin + ci) * 9 + tap];
            }
        }
    }
    out
}

/// Host-level tf32 3x3 conv forward on NHWC tensors (for tests).
pub fn conv3_nhwc_fwd_tc(
    gpu: &Gpu,
    x: &[f32],
    wt: &[f32],
    b: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bx = Buffer::from_slice(gpu, x)?;
    let bw = Buffer::from_slice(gpu, wt)?;
    let bb = Buffer::from_slice(gpu, b)?;
    let by = gpu.alloc(n * h * wd * cout)?;
    conv3_nhwc_fwd_tc_raw(gpu, bx.ptr(), bw.ptr(), bb.ptr(), by.ptr(), n, h, wd, cin, cout)?;
    by.to_vec()
}

/// Host-level tf32 3x3 conv dX on NHWC tensors (for tests).
pub fn conv3_nhwc_dx_tc(
    gpu: &Gpu,
    dy: &[f32],
    w: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bdy = Buffer::from_slice(gpu, dy)?;
    let wdx = transpose_conv_weight_dx(w, cin, cout);
    let bw = Buffer::from_slice(gpu, &wdx)?;
    let bdx = gpu.alloc(n * h * wd * cin)?;
    conv3_nhwc_dx_tc_raw(gpu, bdy.ptr(), bw.ptr(), bdx.ptr(), n, h, wd, cin, cout)?;
    bdx.to_vec()
}

/// Host-level tf32 3x3 conv dW on NHWC tensors (for tests).
pub fn conv3_nhwc_dw_tc(
    gpu: &Gpu,
    x: &[f32],
    dy: &[f32],
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<Vec<f32>, String> {
    let bx = Buffer::from_slice(gpu, x)?;
    let bdy = Buffer::from_slice(gpu, dy)?;
    let bdw = gpu.alloc(cout * 9 * cin)?;
    conv3_nhwc_dw_tc_raw(gpu, bx.ptr(), bdy.ptr(), bdw.ptr(), n, h, wd, cin, cout)?;
    bdw.to_vec()
}

// ---------------------------------------------------------------- 1x1 conv on tensor cores
// A 1x1 conv in NHWC is a plain GEMM over the pixels, so the tested gemm_tc kernel does it.

/// 1x1 conv forward with tf32 tensor cores: y = x (P x cin) x wt (cin x cout) + b.
pub fn conv1x1_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wt: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    gemm_tc_raw(gpu, x, wt, y, p, cout, cin)?;
    bias_add_nhwc_raw(gpu, y, b, p * cout, cout)
}

/// 1x1 conv input gradient with tf32 tensor cores: dx = dy (P x cout) x w (cout x cin).
pub fn conv1x1_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    gemm_tc_raw(gpu, dy, w, dx, p, cin, cout)
}

/// 1x1 conv weight gradient with tf32 tensor cores: dw = dy^T x (cout x cin).
pub fn conv1x1_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let dyt = gpu.alloc(cout * p)?;
    transpose_raw(gpu, dy, dyt.ptr(), p, cout)?;
    gemm_tc_raw(gpu, dyt.ptr(), x, dw, cout, cin, p)
}

/// 1x1 conv backward with tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv1x1_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    p: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv1x1_nhwc_dx_tc_raw(gpu, dy, w, dx, p, cin, cout)?;
    conv1x1_nhwc_dw_tc_raw(gpu, x, dy, dw, p, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, p, cout)
}


// ---------------------------------------------------------------- stride-2 conv on tensor cores

pub const CONV3X3_S2_NHWC_FWD_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_fwd_tc(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1056];
    .shared .align 16 .f32 sB[1056];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;
    shr.u32 %r6, %r2, 1;           // ho
    shr.u32 %r7, %r3, 1;           // wo
    mul.lo.u32 %r16, %r1, %r6;
    mul.lo.u32 %r16, %r16, %r7;    // P_out = n*ho*wo

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r30, %r22;
    mov.u32 %r38, %r25;
    mov.u32 %r46, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r31, %r22;
    mov.u32 %r39, %r25;
    mov.u32 %r47, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r32, %r22;
    mov.u32 %r40, %r25;
    mov.u32 %r48, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r33, %r22;
    mov.u32 %r41, %r25;
    mov.u32 %r49, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r34, %r22;
    mov.u32 %r42, %r25;
    mov.u32 %r50, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r35, %r22;
    mov.u32 %r43, %r25;
    mov.u32 %r51, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r36, %r22;
    mov.u32 %r44, %r25;
    mov.u32 %r52, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r7;
    div.u32 %r24, %r23, %r7;
    rem.u32 %r25, %r24, %r6;
    div.u32 %r26, %r24, %r6;
    shl.b32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r37, %r22;
    mov.u32 %r45, %r25;
    mov.u32 %r53, %r24;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r4;
    @%p1 bra tap_next;
    add.u32 %r28, %r21, 0;
    add.u32 %r29, %r21, %r9;
    add.s32 %r22, %r30, %r20;
    add.s32 %r23, %r38, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_0;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r46;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r31, %r20;
    add.s32 %r23, %r39, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_1;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r47;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r32, %r20;
    add.s32 %r23, %r40, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r48;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r33, %r20;
    add.s32 %r23, %r41, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_3;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r49;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r34, %r20;
    add.s32 %r23, %r42, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_4;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r50;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r35, %r20;
    add.s32 %r23, %r43, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_5;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r51;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r36, %r20;
    add.s32 %r23, %r44, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_6;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r52;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.s32 %r22, %r37, %r20;
    add.s32 %r23, %r45, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_7;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r53;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_0;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_1;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_3;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_4;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_5;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_6;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_7;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f10, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f11, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f12, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f13, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f14, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f15, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f16, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f17, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3X3_S2_NHWC_DX_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_dx_tc(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1056];
    .shared .align 16 .f32 sB[1056];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;
    shr.u32 %r6, %r2, 1;           // ho
    shr.u32 %r7, %r3, 1;           // wo
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P = n*h*wd

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r30, %r22;
    mov.u32 %r38, %r25;
    mov.u32 %r46, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r31, %r22;
    mov.u32 %r39, %r25;
    mov.u32 %r47, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r32, %r22;
    mov.u32 %r40, %r25;
    mov.u32 %r48, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r33, %r22;
    mov.u32 %r41, %r25;
    mov.u32 %r49, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r34, %r22;
    mov.u32 %r42, %r25;
    mov.u32 %r50, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r35, %r22;
    mov.u32 %r43, %r25;
    mov.u32 %r51, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r36, %r22;
    mov.u32 %r44, %r25;
    mov.u32 %r52, %r26;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    div.u32 %r26, %r24, %r2;
    mul.lo.u32 %r26, %r26, %r6;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r26, 0;
    mov.u32 %r37, %r22;
    mov.u32 %r45, %r25;
    mov.u32 %r53, %r26;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r5;
    @%p1 bra tap_next;
    add.u32 %r29, %r21, %r9;
    sub.s32 %r22, %r30, %r20;
    sub.s32 %r23, %r38, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_0;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r46;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r31, %r20;
    sub.s32 %r23, %r39, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_1;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r47;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r32, %r20;
    sub.s32 %r23, %r40, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_2;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r48;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r33, %r20;
    sub.s32 %r23, %r41, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_3;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r49;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r34, %r20;
    sub.s32 %r23, %r42, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_4;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r50;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r35, %r20;
    sub.s32 %r23, %r43, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_5;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r51;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r36, %r20;
    sub.s32 %r23, %r44, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_6;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r52;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    sub.s32 %r22, %r37, %r20;
    sub.s32 %r23, %r45, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r22, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    and.b32 %r24, %r23, 1;
    setp.eq.u32 %p3, %r24, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_7;
    shr.u32 %r24, %r23, 1;
    shr.u32 %r25, %r22, 1;
    add.u32 %r24, %r24, %r53;
    mad.lo.u32 %r24, %r24, %r7, %r25;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_0;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_1;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_2;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_3;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_4;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_5;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_6;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_7;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3X3_S2_NHWC_DW_TC_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3x3_s2_nhwc_dw_tc(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1056];
    .shared .align 16 .f32 sB[1056];

    .reg .pred %p<8>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r18, %ctaid.z;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;
    shr.u32 %r60, %r2, 1;          // ho
    shr.u32 %r63, %r3, 1;          // wo
    mul.lo.u32 %r16, %r1, %r60;
    mul.lo.u32 %r16, %r16, %r63;   // P_out

    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r21, 0;
p_loop:
    setp.ge.u32 %p1, %r21, %r16;
    @%p1 bra p_done;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_0;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_1;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_2;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_3;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_4;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_5;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_6;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_7;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_0;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_0;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_1;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_1;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_2;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_2;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_3;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_3;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_4;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_4;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_5;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_5;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_6;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_6;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_7;
    rem.u32 %r24, %r22, %r63;
    div.u32 %r26, %r22, %r63;
    rem.u32 %r27, %r26, %r60;
    div.u32 %r28, %r26, %r60;
    shl.b32 %r29, %r24, 1;
    add.s32 %r29, %r29, %r20;
    shl.b32 %r30, %r27, 1;
    add.s32 %r30, %r30, %r19;
    setp.lt.s32 %p4, %r29, 0;
    setp.ge.s32 %p5, %r29, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r30, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r30, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_7;
    mad.lo.u32 %r31, %r28, %r2, %r30;
    mad.lo.u32 %r31, %r31, %r3, %r29;
    mad.lo.u32 %r31, %r31, %r4, %r23;
    mul.wide.u32 %rd7, %r31, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;

    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r28, 33, %r24;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r25;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r24;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r25;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r64, %f3;
    cvt.rna.tf32.f32 %r65, %f4;
    cvt.rna.tf32.f32 %r66, %f5;
    cvt.rna.tf32.f32 %r67, %f6;
    cvt.rna.tf32.f32 %r68, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r64},
        {%r65, %r66},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r64},
        {%r67, %r68},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra p_loop;
p_done:

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;


/// Stride-2 3x3 conv forward on tf32 tensor cores; `wt` is (9*cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_fwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_FWD_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_fwd_tc")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let ho = h / 2;
    let wo = wd / 2;
    let p = n * ho * wo;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv input gradient on tf32 tensor cores; `wdx` is (9, cout, cin).
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dx_tc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DX_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dx_tc")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv weight gradient on tf32 tensor cores; output is the model layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_dw_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3X3_S2_NHWC_DW_TC_PTX)?;
    let func = module.function("conv3x3_s2_nhwc_dw_tc")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// Stride-2 3x3 conv backward on tf32 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3x3_s2_nhwc_bwd_tc_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3x3_s2_nhwc_dx_tc_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    conv3x3_s2_nhwc_dw_tc_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * (h / 2) * (wd / 2), cout)
}

// ---------------------------------------------------------------- per-sample time bias
// With one timestep per image the time projection gives a per-sample bias vector (n, c).

pub const BIAS_ADD_NHWC_PS_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry bias_add_nhwc_ps(
    .param .u64 y,
    .param .u64 bias,
    .param .u32 total,
    .param .u32 c,
    .param .u32 hw
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [y];
    ld.param.u64 %rd2, [bias];
    ld.param.u32 %r1, [total];
    ld.param.u32 %r2, [c];
    ld.param.u32 %r3, [hw];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;
    setp.ge.u32 %p1, %r7, %r1;
    @%p1 bra baps_done;

    rem.u32 %r8, %r7, %r2;
    div.u32 %r9, %r7, %r2;
    div.u32 %r10, %r9, %r3;
    mad.lo.u32 %r11, %r10, %r2, %r8;

    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd5, %r11, 4;
    add.u64 %rd6, %rd2, %rd5;
    ld.global.f32 %f2, [%rd6];
    add.f32 %f1, %f1, %f2;
    st.global.f32 [%rd4], %f1;
baps_done:
    ret;
}
"#;

pub const SUM_PS_NHWC_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry sum_ps_nhwc(
    .param .u64 dy,
    .param .u64 out,
    .param .u32 n,
    .param .u32 hw,
    .param .u32 c
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<14>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<4>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [out];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r3, [hw];
    ld.param.u32 %r2, [c];
    mov.u32 %r4, %ctaid.x;
    mov.u32 %r5, %ntid.x;
    mov.u32 %r6, %tid.x;
    mad.lo.u32 %r7, %r4, %r5, %r6;      // idx = s*c + co
    mul.lo.u32 %r13, %r1, %r2;
    setp.ge.u32 %p1, %r7, %r13;
    @%p1 bra sps_done;

    rem.u32 %r9, %r7, %r2;              // co
    div.u32 %r8, %r7, %r2;              // s
    mul.lo.u32 %r11, %r8, %r3;          // s*hw
    mov.f32 %f1, 0f00000000;
    mov.u32 %r10, 0;
sps_loop:
    setp.ge.u32 %p1, %r10, %r3;
    @%p1 bra sps_store;
    add.u32 %r12, %r11, %r10;
    mad.lo.u32 %r12, %r12, %r2, %r9;
    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    add.f32 %f1, %f1, %f2;
    add.u32 %r10, %r10, 1;
    bra sps_loop;
sps_store:
    mul.wide.u32 %rd3, %r7, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f1;
sps_done:
    ret;
}
"#;

/// Per-sample bias add: y[p*c + co] += bias[(p/hw)*c + co].
pub fn bias_add_nhwc_ps_raw(
    gpu: &Gpu,
    y: CUdeviceptr,
    bias: CUdeviceptr,
    total: usize,
    c: usize,
    hw: usize,
) -> Result<(), String> {
    let module = gpu.module(BIAS_ADD_NHWC_PS_PTX)?;
    let func = module.function("bias_add_nhwc_ps")?;
    let mut p_y = y;
    let mut p_b = bias;
    let mut p_t: u32 = total as u32;
    let mut p_c: u32 = c as u32;
    let mut p_hw: u32 = hw as u32;
    let mut params: [*mut c_void; 5] = [
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_t as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)
}

/// Per-sample channel sum: out[s*c + co] = sum_p dy[(s*hw + p)*c + co].
pub fn sum_ps_nhwc_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    hw: usize,
    c: usize,
) -> Result<(), String> {
    let module = gpu.module(SUM_PS_NHWC_PTX)?;
    let func = module.function("sum_ps_nhwc")?;
    let mut p_dy = dy;
    let mut p_o = out;
    let mut p_n: u32 = n as u32;
    let mut p_hw: u32 = hw as u32;
    let mut p_c: u32 = c as u32;
    let mut params: [*mut c_void; 5] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_o as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_hw as *mut u32 as *mut c_void,
        &mut p_c as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, n * c, &mut params)
}


// ---------------------------------------------------------------- Winograd transforms

pub const WINO_IN_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry wino_in(
    .param .u64 x,
    .param .u64 v,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin
)
.maxntid 256
{
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<50>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [v];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];

    add.u32 %r5, %r2, 1;
    shr.u32 %r5, %r5, 1;
    add.u32 %r6, %r3, 1;
    shr.u32 %r6, %r6, 1;
    mul.lo.u32 %r7, %r5, %r6;
    mul.lo.u32 %r8, %r7, %r1;

    mov.u32 %r9, %ctaid.x;
    mov.u32 %r10, %ntid.x;
    mov.u32 %r11, %tid.x;
    mad.lo.u32 %r12, %r9, %r10, %r11;
    mul.lo.u32 %r13, %r8, %r4;
    setp.ge.u32 %p1, %r12, %r13;
    @%p1 bra win_done;

    rem.u32 %r14, %r12, %r4;
    div.u32 %r15, %r12, %r4;
    rem.u32 %r16, %r15, %r6;
    div.u32 %r17, %r15, %r6;
    rem.u32 %r18, %r17, %r5;
    div.u32 %r19, %r17, %r5;
    shl.b32 %r20, %r16, 1;
    sub.s32 %r20, %r20, 1;
    shl.b32 %r21, %r18, 1;
    sub.s32 %r21, %r21, 1;
    add.s32 %r30, %r21, 0;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f1, 0f00000000;
    @!%p4 bra win_skip_00;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
win_skip_00:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f2, 0f00000000;
    @!%p4 bra win_skip_01;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
win_skip_01:
    add.s32 %r32, %r20, 2;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f3, 0f00000000;
    @!%p4 bra win_skip_02;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f3, [%rd4];
win_skip_02:
    add.s32 %r32, %r20, 3;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f4, 0f00000000;
    @!%p4 bra win_skip_03;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f4, [%rd4];
win_skip_03:
    add.s32 %r30, %r21, 1;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f5, 0f00000000;
    @!%p4 bra win_skip_10;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f5, [%rd4];
win_skip_10:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f6, 0f00000000;
    @!%p4 bra win_skip_11;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f6, [%rd4];
win_skip_11:
    add.s32 %r32, %r20, 2;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f7, 0f00000000;
    @!%p4 bra win_skip_12;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f7, [%rd4];
win_skip_12:
    add.s32 %r32, %r20, 3;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f8, 0f00000000;
    @!%p4 bra win_skip_13;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f8, [%rd4];
win_skip_13:
    add.s32 %r30, %r21, 2;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f9, 0f00000000;
    @!%p4 bra win_skip_20;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f9, [%rd4];
win_skip_20:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f10, 0f00000000;
    @!%p4 bra win_skip_21;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f10, [%rd4];
win_skip_21:
    add.s32 %r32, %r20, 2;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f11, 0f00000000;
    @!%p4 bra win_skip_22;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f11, [%rd4];
win_skip_22:
    add.s32 %r32, %r20, 3;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f12, 0f00000000;
    @!%p4 bra win_skip_23;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f12, [%rd4];
win_skip_23:
    add.s32 %r30, %r21, 3;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f13, 0f00000000;
    @!%p4 bra win_skip_30;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f13, [%rd4];
win_skip_30:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f14, 0f00000000;
    @!%p4 bra win_skip_31;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f14, [%rd4];
win_skip_31:
    add.s32 %r32, %r20, 2;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f15, 0f00000000;
    @!%p4 bra win_skip_32;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f15, [%rd4];
win_skip_32:
    add.s32 %r32, %r20, 3;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    mov.f32 %f16, 0f00000000;
    @!%p4 bra win_skip_33;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f16, [%rd4];
win_skip_33:
    sub.f32 %f17, %f1, %f9;
    add.f32 %f21, %f5, %f9;
    sub.f32 %f25, %f9, %f5;
    sub.f32 %f29, %f5, %f13;
    sub.f32 %f18, %f2, %f10;
    add.f32 %f22, %f6, %f10;
    sub.f32 %f26, %f10, %f6;
    sub.f32 %f30, %f6, %f14;
    sub.f32 %f19, %f3, %f11;
    add.f32 %f23, %f7, %f11;
    sub.f32 %f27, %f11, %f7;
    sub.f32 %f31, %f7, %f15;
    sub.f32 %f20, %f4, %f12;
    add.f32 %f24, %f8, %f12;
    sub.f32 %f28, %f12, %f8;
    sub.f32 %f32, %f8, %f16;
    sub.f32 %f33, %f17, %f19;
    add.f32 %f34, %f18, %f19;
    sub.f32 %f35, %f19, %f18;
    sub.f32 %f36, %f18, %f20;
    sub.f32 %f37, %f21, %f23;
    add.f32 %f38, %f22, %f23;
    sub.f32 %f39, %f23, %f22;
    sub.f32 %f40, %f22, %f24;
    sub.f32 %f41, %f25, %f27;
    add.f32 %f42, %f26, %f27;
    sub.f32 %f43, %f27, %f26;
    sub.f32 %f44, %f26, %f28;
    sub.f32 %f45, %f29, %f31;
    add.f32 %f46, %f30, %f31;
    sub.f32 %f47, %f31, %f30;
    sub.f32 %f48, %f30, %f32;
    mad.lo.u32 %r34, %r8, 0, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f33;
    mad.lo.u32 %r34, %r8, 1, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f34;
    mad.lo.u32 %r34, %r8, 2, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f35;
    mad.lo.u32 %r34, %r8, 3, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f36;
    mad.lo.u32 %r34, %r8, 4, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f37;
    mad.lo.u32 %r34, %r8, 5, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f38;
    mad.lo.u32 %r34, %r8, 6, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f39;
    mad.lo.u32 %r34, %r8, 7, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f40;
    mad.lo.u32 %r34, %r8, 8, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f41;
    mad.lo.u32 %r34, %r8, 9, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f42;
    mad.lo.u32 %r34, %r8, 10, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f43;
    mad.lo.u32 %r34, %r8, 11, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f44;
    mad.lo.u32 %r34, %r8, 12, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f45;
    mad.lo.u32 %r34, %r8, 13, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f46;
    mad.lo.u32 %r34, %r8, 14, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f47;
    mad.lo.u32 %r34, %r8, 15, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f48;
win_done:
    ret;
}
"#;

pub const WINO_OUT_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry wino_out(
    .param .u64 m,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<8>;
    .reg .b32 %r<40>;
    .reg .b64 %rd<6>;
    .reg .f32 %f<32>;

    ld.param.u64 %rd1, [m];
    ld.param.u64 %rd2, [y];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cout];

    add.u32 %r5, %r2, 1;
    shr.u32 %r5, %r5, 1;
    add.u32 %r6, %r3, 1;
    shr.u32 %r6, %r6, 1;
    mul.lo.u32 %r7, %r5, %r6;
    mul.lo.u32 %r8, %r7, %r1;

    mov.u32 %r9, %ctaid.x;
    mov.u32 %r10, %ntid.x;
    mov.u32 %r11, %tid.x;
    mad.lo.u32 %r12, %r9, %r10, %r11;
    mul.lo.u32 %r13, %r8, %r4;
    setp.ge.u32 %p1, %r12, %r13;
    @%p1 bra wout_done;

    rem.u32 %r14, %r12, %r4;
    div.u32 %r15, %r12, %r4;
    rem.u32 %r16, %r15, %r6;
    div.u32 %r17, %r15, %r6;
    rem.u32 %r18, %r17, %r5;
    div.u32 %r19, %r17, %r5;
    shl.b32 %r20, %r16, 1;
    shl.b32 %r21, %r18, 1;
    mad.lo.u32 %r34, %r8, 0, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mad.lo.u32 %r34, %r8, 1, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f2, [%rd4];
    mad.lo.u32 %r34, %r8, 2, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f3, [%rd4];
    mad.lo.u32 %r34, %r8, 3, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f4, [%rd4];
    mad.lo.u32 %r34, %r8, 4, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f5, [%rd4];
    mad.lo.u32 %r34, %r8, 5, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f6, [%rd4];
    mad.lo.u32 %r34, %r8, 6, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f7, [%rd4];
    mad.lo.u32 %r34, %r8, 7, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f8, [%rd4];
    mad.lo.u32 %r34, %r8, 8, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f9, [%rd4];
    mad.lo.u32 %r34, %r8, 9, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f10, [%rd4];
    mad.lo.u32 %r34, %r8, 10, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f11, [%rd4];
    mad.lo.u32 %r34, %r8, 11, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f12, [%rd4];
    mad.lo.u32 %r34, %r8, 12, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f13, [%rd4];
    mad.lo.u32 %r34, %r8, 13, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f14, [%rd4];
    mad.lo.u32 %r34, %r8, 14, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f15, [%rd4];
    mad.lo.u32 %r34, %r8, 15, %r15;
    mad.lo.u32 %r34, %r34, %r4, %r14;
    mul.wide.u32 %rd3, %r34, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f16, [%rd4];
    add.f32 %f17, %f1, %f5;
    add.f32 %f17, %f17, %f9;
    sub.f32 %f21, %f5, %f9;
    sub.f32 %f21, %f21, %f13;
    add.f32 %f18, %f2, %f6;
    add.f32 %f18, %f18, %f10;
    sub.f32 %f22, %f6, %f10;
    sub.f32 %f22, %f22, %f14;
    add.f32 %f19, %f3, %f7;
    add.f32 %f19, %f19, %f11;
    sub.f32 %f23, %f7, %f11;
    sub.f32 %f23, %f23, %f15;
    add.f32 %f20, %f4, %f8;
    add.f32 %f20, %f20, %f12;
    sub.f32 %f24, %f8, %f12;
    sub.f32 %f24, %f24, %f16;
    add.f32 %f25, %f17, %f18;
    add.f32 %f25, %f25, %f19;
    sub.f32 %f26, %f18, %f19;
    sub.f32 %f26, %f26, %f20;
    add.f32 %f27, %f21, %f22;
    add.f32 %f27, %f27, %f23;
    sub.f32 %f28, %f22, %f23;
    sub.f32 %f28, %f28, %f24;
    add.s32 %r30, %r21, 0;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    @!%p4 bra wout_skip_00;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f25;
wout_skip_00:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    @!%p4 bra wout_skip_01;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f26;
wout_skip_01:
    add.s32 %r30, %r21, 1;
    setp.ge.s32 %p2, %r30, 0;
    setp.lt.s32 %p3, %r30, %r2;
    and.pred %p2, %p2, %p3;
    mad.lo.u32 %r31, %r19, %r2, %r30;
    mul.lo.u32 %r31, %r31, %r3;
    add.s32 %r32, %r20, 0;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    @!%p4 bra wout_skip_10;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f27;
wout_skip_10:
    add.s32 %r32, %r20, 1;
    setp.ge.s32 %p4, %r32, 0;
    setp.lt.s32 %p5, %r32, %r3;
    and.pred %p4, %p4, %p5;
    and.pred %p4, %p4, %p2;
    @!%p4 bra wout_skip_11;
    add.u32 %r33, %r31, %r32;
    mad.lo.u32 %r33, %r33, %r4, %r14;
    mul.wide.u32 %rd3, %r33, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f28;
wout_skip_11:
wout_done:
    ret;
}
"#;


// ---------------------------------------------------------------- Winograd F(2x2, 3x3) forward
// U = G g G^T (weight transform, host, cached), V = B^T d B (input transform kernel),
// M[p] = V[p] x U[p]^T (16 gemm_tc calls), Y = A^T M A (output transform kernel).

/// Winograd weight transform: returns U^T with layout (16, cin, cout).
pub fn wino_weight_host(w: &[f32], cin: usize, cout: usize) -> Vec<f32> {
    let mut out = vec![0f32; 16 * cin * cout];
    for co in 0..cout {
        for ci in 0..cin {
            let mut g = [[0f32; 3]; 3];
            for ky in 0..3 {
                for kx in 0..3 {
                    g[ky][kx] = w[(co * cin + ci) * 9 + ky * 3 + kx];
                }
            }
            let mut t = [[0f32; 3]; 4];
            for j in 0..3 {
                t[0][j] = g[0][j];
                t[1][j] = 0.5 * (g[0][j] + g[1][j] + g[2][j]);
                t[2][j] = 0.5 * (g[0][j] - g[1][j] + g[2][j]);
                t[3][j] = g[2][j];
            }
            for i in 0..4 {
                let u = [
                    t[i][0],
                    0.5 * (t[i][0] + t[i][1] + t[i][2]),
                    0.5 * (t[i][0] - t[i][1] + t[i][2]),
                    t[i][2],
                ];
                for j in 0..4 {
                    out[((i * 4 + j) * cin + ci) * cout + co] = u[j];
                }
            }
        }
    }
    out
}

pub fn wino_in_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    v: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_IN_PTX)?;
    let func = module.function("wino_in")?;
    let mut p_x = x;
    let mut p_v = v;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_v as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    launch_1d(&func, n * th * tw * cin, &mut params)
}

pub fn wino_out_raw(
    gpu: &Gpu,
    m: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_OUT_PTX)?;
    let func = module.function("wino_out")?;
    let mut p_m = m;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    launch_1d(&func, n * th * tw * cout, &mut params)
}

/// 3x3 stride-1 conv forward via Winograd F(2x2, 3x3) on tf32 tensor cores.
/// `u` is the transformed weight from `wino_weight_host` (16, cin, cout).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_wino_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    let v = gpu.alloc(16 * ntiles * cin)?;
    let m = gpu.alloc(16 * ntiles * cout)?;
    wino_in_raw(gpu, x, v.ptr(), n, h, wd, cin)?;
    wino_gemm_raw(gpu, v.ptr(), u, m.ptr(), ntiles, cin, cout)?;
    wino_out_raw(gpu, m.ptr(), y, n, h, wd, cout)?;
    bias_add_nhwc_raw(gpu, y, b, n * h * wd * cout, cout)
}


pub const WINO_GEMM_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry wino_gemm(
    .param .u64 v,
    .param .u64 u,
    .param .u64 m,
    .param .u32 ntiles,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1056];
    .shared .align 16 .f32 sB[1056];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [v];
    ld.param.u64 %rd2, [u];
    ld.param.u64 %rd3, [m];
    ld.param.u32 %r1, [ntiles];
    ld.param.u32 %r2, [cin];
    ld.param.u32 %r3, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r4, %ctaid.z;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;

    mul.lo.u32 %r18, %r4, %r1;
    mul.lo.u32 %r18, %r18, %r2;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd1, %rd1, %rd9;
    mul.lo.u32 %r18, %r4, %r2;
    mul.lo.u32 %r18, %r18, %r3;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd2, %rd2, %rd9;
    mul.lo.u32 %r18, %r4, %r1;
    mul.lo.u32 %r18, %r18, %r3;
    mul.wide.u32 %rd9, %r18, 4;
    add.u64 %rd3, %rd3, %rd9;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r2;
    @%p1 bra kt_done;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_0;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_1;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_2;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_3;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_4;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_5;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_6;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r15, %r25;
    add.u32 %r23, %r21, %r9;
    setp.lt.u32 %p2, %r22, %r1;
    setp.lt.u32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra ga_skip_7;
    mad.lo.u32 %r24, %r22, %r2, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
ga_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_0;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_1;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_2;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_3;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_4;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_5;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_6;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r2;
    setp.lt.u32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_7;
    mad.lo.u32 %r24, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;
kt_done:
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r1;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r3;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r3, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
    ret;
}
"#;

/// Winograd point-wise product for all 16 transform points in one launch:
/// M[p] = V[p] (ntiles x cin) x U[p]^T (cin x cout), p = blockIdx.z.
pub fn wino_gemm_raw(
    gpu: &Gpu,
    v: CUdeviceptr,
    u: CUdeviceptr,
    m: CUdeviceptr,
    ntiles: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_GEMM_PTX)?;
    let func = module.function("wino_gemm")?;
    let mut p_v = v;
    let mut p_u = u;
    let mut p_m = m;
    let mut p_nt: u32 = ntiles as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 6] = [
        &mut p_v as *mut CUdeviceptr as *mut c_void,
        &mut p_u as *mut CUdeviceptr as *mut c_void,
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_nt as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((ntiles + 31) / 32) as u32, ((cout + 31) / 32) as u32, 16u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}


pub const WINO_GEMM_FUSED_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry wino_gemm_fused(
    .param .u64 x,
    .param .u64 u,
    .param .u64 m,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[1056];
    .shared .align 16 .f32 sB[1056];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [u];
    ld.param.u64 %rd3, [m];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r18, %ctaid.z;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;

    add.u32 %r65, %r2, 1;
    shr.u32 %r65, %r65, 1;
    add.u32 %r66, %r3, 1;
    shr.u32 %r66, %r66, 1;
    mul.lo.u32 %r16, %r65, %r66;
    mul.lo.u32 %r16, %r16, %r1;

    shr.u32 %r19, %r18, 2;
    and.b32 %r20, %r18, 3;
    min.u32 %r67, %r19, 1;
    min.u32 %r69, %r20, 1;
    setp.eq.u32 %p1, %r19, 3;
    selp.u32 %r68, 3, 2, %p1;
    setp.eq.u32 %p1, %r20, 3;
    selp.u32 %r70, 3, 2, %p1;

    setp.eq.u32 %p1, %r19, 2;
    selp.f32 %f0, 0fBF800000, 0f3F800000, %p1;
    setp.eq.u32 %p1, %r20, 2;
    selp.f32 %f1, 0fBF800000, 0f3F800000, %p1;
    setp.eq.u32 %p1, %r19, 1;
    setp.eq.u32 %p2, %r19, 2;
    or.pred %p1, %p1, %p2;
    selp.f32 %f2, 0f3F800000, 0fBF800000, %p1;
    setp.eq.u32 %p1, %r20, 1;
    setp.eq.u32 %p2, %r20, 2;
    or.pred %p1, %p1, %p2;
    selp.f32 %f3, 0f3F800000, 0fBF800000, %p1;
    mul.f32 %f18, %f0, %f1;
    mul.f32 %f19, %f0, %f3;
    mul.f32 %f20, %f2, %f1;
    mul.f32 %f21, %f2, %f3;

    mul.lo.u32 %r22, %r18, %r4;
    mul.lo.u32 %r22, %r22, %r5;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd2, %rd2, %rd9;
    mul.lo.u32 %r22, %r18, %r16;
    mul.lo.u32 %r22, %r22, %r5;
    mul.wide.u32 %rd9, %r22, 4;
    add.u64 %rd3, %rd3, %rd9;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r30, %r22;
    mov.u32 %r38, %r25;
    mov.u32 %r46, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r31, %r22;
    mov.u32 %r39, %r25;
    mov.u32 %r47, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r32, %r22;
    mov.u32 %r40, %r25;
    mov.u32 %r48, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r33, %r22;
    mov.u32 %r41, %r25;
    mov.u32 %r49, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r34, %r22;
    mov.u32 %r42, %r25;
    mov.u32 %r50, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r35, %r22;
    mov.u32 %r43, %r25;
    mov.u32 %r51, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r36, %r22;
    mov.u32 %r44, %r25;
    mov.u32 %r52, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r66;
    div.u32 %r24, %r23, %r66;
    rem.u32 %r25, %r24, %r65;
    div.u32 %r26, %r24, %r65;
    shl.b32 %r22, %r22, 1;
    sub.s32 %r22, %r22, 1;
    shl.b32 %r25, %r25, 1;
    sub.s32 %r25, %r25, 1;
    mad.lo.u32 %r24, %r26, %r2, %r25;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r37, %r22;
    mov.u32 %r45, %r25;
    mov.u32 %r53, %r24;
    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r4;
    @%p1 bra kt_done;
    add.u32 %r29, %r21, %r9;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r38, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r30, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_0_0;
    mad.lo.u32 %r24, %r67, %r3, %r46;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_0_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r38, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r30, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_0_1;
    mad.lo.u32 %r24, %r67, %r3, %r46;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_0_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r38, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r30, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_0_2;
    mad.lo.u32 %r24, %r68, %r3, %r46;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_0_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r38, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r30, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_0_3;
    mad.lo.u32 %r24, %r68, %r3, %r46;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_0_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r39, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r31, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_1_0;
    mad.lo.u32 %r24, %r67, %r3, %r47;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_1_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r39, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r31, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_1_1;
    mad.lo.u32 %r24, %r67, %r3, %r47;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_1_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r39, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r31, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_1_2;
    mad.lo.u32 %r24, %r68, %r3, %r47;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_1_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r39, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r31, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_1_3;
    mad.lo.u32 %r24, %r68, %r3, %r47;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_1_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r40, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r32, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_2_0;
    mad.lo.u32 %r24, %r67, %r3, %r48;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_2_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r40, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r32, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_2_1;
    mad.lo.u32 %r24, %r67, %r3, %r48;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_2_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r40, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r32, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_2_2;
    mad.lo.u32 %r24, %r68, %r3, %r48;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_2_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r40, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r32, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_2_3;
    mad.lo.u32 %r24, %r68, %r3, %r48;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_2_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r41, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r33, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_3_0;
    mad.lo.u32 %r24, %r67, %r3, %r49;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_3_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r41, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r33, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_3_1;
    mad.lo.u32 %r24, %r67, %r3, %r49;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_3_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r41, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r33, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_3_2;
    mad.lo.u32 %r24, %r68, %r3, %r49;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_3_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r41, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r33, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_3_3;
    mad.lo.u32 %r24, %r68, %r3, %r49;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_3_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r42, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r34, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_4_0;
    mad.lo.u32 %r24, %r67, %r3, %r50;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_4_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r42, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r34, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_4_1;
    mad.lo.u32 %r24, %r67, %r3, %r50;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_4_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r42, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r34, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_4_2;
    mad.lo.u32 %r24, %r68, %r3, %r50;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_4_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r42, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r34, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_4_3;
    mad.lo.u32 %r24, %r68, %r3, %r50;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_4_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r43, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r35, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_5_0;
    mad.lo.u32 %r24, %r67, %r3, %r51;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_5_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r43, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r35, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_5_1;
    mad.lo.u32 %r24, %r67, %r3, %r51;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_5_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r43, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r35, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_5_2;
    mad.lo.u32 %r24, %r68, %r3, %r51;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_5_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r43, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r35, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_5_3;
    mad.lo.u32 %r24, %r68, %r3, %r51;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_5_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r44, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r36, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_6_0;
    mad.lo.u32 %r24, %r67, %r3, %r52;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_6_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r44, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r36, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_6_1;
    mad.lo.u32 %r24, %r67, %r3, %r52;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_6_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r44, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r36, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_6_2;
    mad.lo.u32 %r24, %r68, %r3, %r52;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_6_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r44, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r36, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_6_3;
    mad.lo.u32 %r24, %r68, %r3, %r52;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_6_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    mov.f32 %f8, 0f00000000;
    add.s32 %r22, %r45, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r37, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_7_0;
    mad.lo.u32 %r24, %r67, %r3, %r53;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_7_0:
    fma.rn.f32 %f8, %f9, %f18, %f8;
    add.s32 %r22, %r45, %r67;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r37, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_7_1;
    mad.lo.u32 %r24, %r67, %r3, %r53;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_7_1:
    fma.rn.f32 %f8, %f9, %f19, %f8;
    add.s32 %r22, %r45, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r37, %r69;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_7_2;
    mad.lo.u32 %r24, %r68, %r3, %r53;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_7_2:
    fma.rn.f32 %f8, %f9, %f20, %f8;
    add.s32 %r22, %r45, %r68;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r2;
    and.pred %p2, %p2, %p3;
    add.s32 %r23, %r37, %r70;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r3;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f9, 0f00000000;
    @!%p2 bra fsk_7_3;
    mad.lo.u32 %r24, %r68, %r3, %r53;
    add.u32 %r24, %r24, %r23;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f9, [%rd8];
fsk_7_3:
    fma.rn.f32 %f8, %f9, %f21, %f8;
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    st.shared.f32 [%rd8], %f8;
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_0;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_0:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_1;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_1:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_2;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_2:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_3;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_3:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_4;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_4:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_5;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_5:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_6;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_6:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra gb_skip_7;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
gb_skip_7:
    mad.lo.u32 %r25, %r25, 33, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    st.shared.f32 [%rd8], %f0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 33, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 33, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;
kt_done:
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
    ret;
}
"#;

/// Winograd point-wise product with the input transform fused into the A-tile load:
/// reads the NHWC input directly (4 patch values per tile and channel for a given
/// transform point), so V is never materialised. Grid z is the transform point.
#[allow(clippy::too_many_arguments)]
pub fn wino_gemm_fused_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    m: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(WINO_GEMM_FUSED_PTX)?;
    let func = module.function("wino_gemm_fused")?;
    let mut p_x = x;
    let mut p_u = u;
    let mut p_m = m;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_u as *mut CUdeviceptr as *mut c_void,
        &mut p_m as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    func.launch(
        (((ntiles + 31) / 32) as u32, ((cout + 31) / 32) as u32, 16u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv forward via Winograd F(2x2, 3x3) with the input transform fused
/// into the GEMM: fused point-wise product, then the output transform and bias.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_wino_fused_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    u: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let th = (h + 1) / 2;
    let tw = (wd + 1) / 2;
    let ntiles = n * th * tw;
    let m = gpu.alloc(16 * ntiles * cout)?;
    wino_gemm_fused_raw(gpu, x, u, m.ptr(), n, h, wd, cin, cout)?;
    wino_out_raw(gpu, m.ptr(), y, n, h, wd, cout)?;
    bias_add_nhwc_raw(gpu, y, b, n * h * wd * cout, cout)
}


// ---------------------------------------------------------------- f16 conv (m16n8k16)

pub const CONV3_NHWC_FWD_F16_PTX: &str = r#".version 8.1
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_fwd_f16(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .b16 sA[1088];
    .shared .align 16 .b16 sB[1088];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;
    .reg .b16 %h<4>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;          // lane
    shr.u32 %r10, %r8, 5;          // warp
    shr.u32 %r11, %r10, 1;         // warp_m
    and.b32 %r12, %r10, 1;         // warp_n
    shr.u32 %r13, %r9, 2;          // gid
    and.b32 %r14, %r9, 3;          // tig

    shl.b32 %r15, %r6, 5;          // p_base
    shl.b32 %r17, %r7, 5;          // co0
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P = n*h*wd

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r30, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r38, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r31, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r39, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r32, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r40, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r33, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r41, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r34, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r42, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r35, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r43, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r36, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r44, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r37, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r45, %r26, %r22;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r4;
    @%p1 bra tap_next;
    add.u32 %r28, %r21, 0;
    add.u32 %r29, %r21, %r9;
    // sA pixel 0: p = warp + 4*0
    and.b32 %r22, %r38, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r38, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_0;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r30;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 1: p = warp + 4*1
    and.b32 %r22, %r39, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r39, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_1;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r31;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 2: p = warp + 4*2
    and.b32 %r22, %r40, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r40, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r32;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 3: p = warp + 4*3
    and.b32 %r22, %r41, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r41, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_3;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r33;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 4: p = warp + 4*4
    and.b32 %r22, %r42, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r42, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_4;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r34;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 5: p = warp + 4*5
    and.b32 %r22, %r43, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r43, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_5;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r35;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 6: p = warp + 4*6
    and.b32 %r22, %r44, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r44, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_6;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r36;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 7: p = warp + 4*7
    and.b32 %r22, %r45, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r45, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sa_skip_7;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r37;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
sa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*0, col = lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_0;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_0:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*1, col = lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_1;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_1:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*2, col = lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_2:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*3, col = lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_3;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_3:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*4, col = lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_4;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_4:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*5, col = lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_5;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_5:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*6, col = lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_6;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_6:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB row k = warp + 4*7, col = lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra sb_skip_7;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
sb_skip_7:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r57, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r58, [%rd8];

    mad.lo.u32 %r54, %r24, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r59, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r60, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r61, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r62, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r63, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r64, [%rd8];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;      // row (pixel within the tile)
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;      // col0
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f10, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f11, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f12, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f13, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f14, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f15, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f16, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f17, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DX_F16_PTX: &str = r#".version 8.1
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dx_f16(
    .param .u64 dy,
    .param .u64 w,
    .param .u64 dx,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .b16 sA[1088];
    .shared .align 16 .b16 sB[1088];

    .reg .pred %p<6>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;
    .reg .b16 %h<4>;

    ld.param.u64 %rd1, [dy];
    ld.param.u64 %rd2, [w];
    ld.param.u64 %rd4, [dx];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;
    shr.u32 %r10, %r8, 5;
    shr.u32 %r11, %r10, 1;
    and.b32 %r12, %r10, 1;
    shr.u32 %r13, %r9, 2;
    and.b32 %r14, %r9, 3;

    shl.b32 %r15, %r6, 5;
    shl.b32 %r17, %r7, 5;
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r30, %r22;
    mov.u32 %r38, %r25;
    mov.u32 %r46, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r31, %r22;
    mov.u32 %r39, %r25;
    mov.u32 %r47, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r32, %r22;
    mov.u32 %r40, %r25;
    mov.u32 %r48, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r33, %r22;
    mov.u32 %r41, %r25;
    mov.u32 %r49, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r34, %r22;
    mov.u32 %r42, %r25;
    mov.u32 %r50, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r35, %r22;
    mov.u32 %r43, %r25;
    mov.u32 %r51, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r36, %r22;
    mov.u32 %r44, %r25;
    mov.u32 %r52, %r24;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0xFFFF0000;
    @!%p1 mov.u32 %r25, 0xFFFF0000;
    @!%p1 mov.u32 %r24, 0;
    mov.u32 %r37, %r22;
    mov.u32 %r45, %r25;
    mov.u32 %r53, %r24;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
kt_loop:
    setp.ge.u32 %p1, %r21, %r5;
    @%p1 bra tap_next;
    add.u32 %r29, %r21, %r9;
    // sA pixel 0 of dy (taps flipped)
    sub.s32 %r22, %r30, %r20;
    sub.s32 %r23, %r38, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_0;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r46, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_0:
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 1 of dy (taps flipped)
    sub.s32 %r22, %r31, %r20;
    sub.s32 %r23, %r39, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_1;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r47, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_1:
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 2 of dy (taps flipped)
    sub.s32 %r22, %r32, %r20;
    sub.s32 %r23, %r40, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_2;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r48, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_2:
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 3 of dy (taps flipped)
    sub.s32 %r22, %r33, %r20;
    sub.s32 %r23, %r41, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_3;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r49, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_3:
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 4 of dy (taps flipped)
    sub.s32 %r22, %r34, %r20;
    sub.s32 %r23, %r42, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_4;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r50, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_4:
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 5 of dy (taps flipped)
    sub.s32 %r22, %r35, %r20;
    sub.s32 %r23, %r43, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_5;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r51, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_5:
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 6 of dy (taps flipped)
    sub.s32 %r22, %r36, %r20;
    sub.s32 %r23, %r44, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_6;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r52, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_6:
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA pixel 7 of dy (taps flipped)
    sub.s32 %r22, %r37, %r20;
    sub.s32 %r23, %r45, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxa_skip_7;
    mul.lo.u32 %r24, %r19, %r3;
    sub.u32 %r24, %r53, %r24;
    add.u32 %r24, %r24, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r29;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dxa_skip_7:
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 34, %r9;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_0;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_0:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_1;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_1:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_2;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_2:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_3;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_3:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_4;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_4:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_5;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_5:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_6;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_6:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB: wdx[(tap*cout + co)*cin + ci], co = kt + k, ci = ci0 + lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r5;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dxb_skip_7;
    mad.lo.u32 %r24, %r18, %r5, %r22;
    mad.lo.u32 %r24, %r24, %r4, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dxb_skip_7:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;

    bar.sync 0;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r57, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r58, [%rd8];

    mad.lo.u32 %r54, %r24, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r59, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r60, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r61, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r62, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r63, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r64, [%rd8];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;      // row (pixel within the tile)
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;      // col0
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;

pub const CONV3_NHWC_DW_F16_PTX: &str = r#".version 8.1
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_dw_f16(
    .param .u64 x,
    .param .u64 dy,
    .param .u64 dw,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .b16 sA[1088];
    .shared .align 16 .b16 sB[1088];

    .reg .pred %p<8>;
    .reg .b32 %r<72>;
    .reg .b64 %rd<14>;
    .reg .f32 %f<22>;
    .reg .b16 %h<4>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [dy];
    ld.param.u64 %rd3, [dw];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r18, %ctaid.z;        // tap
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;          // lane
    shr.u32 %r10, %r8, 5;          // warp
    shr.u32 %r11, %r10, 1;         // warp_m (co)
    and.b32 %r12, %r10, 1;         // warp_n (ci)
    shr.u32 %r13, %r9, 2;          // gid
    and.b32 %r14, %r9, 3;          // tig

    shl.b32 %r15, %r6, 5;          // co0
    shl.b32 %r17, %r7, 5;          // ci0
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P

    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r21, 0;               // p0
p_loop:
    setp.ge.u32 %p1, %r21, %r16;
    @%p1 bra p_done;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*0
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_0;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_0:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*1
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_1;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_1:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*2
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_2;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_2:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*3
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_3;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_3:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*4
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_4;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_4:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*5
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_5;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_5:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*6
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_6;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_6:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sA[pixel k][co] = dy[(p0 + k)*cout + co0 + lane], k = warp + 4*7
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r15, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwa_skip_7;
    mad.lo.u32 %r24, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd8, %rd2, %rd7;
    ld.global.f32 %f0, [%rd8];
dwa_skip_7:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd5, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_0;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_0;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_0:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_1;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_1;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_1:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_2;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_2;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_2:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_3;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_3;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_3:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_4;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_4;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_4:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_5;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_5;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_5:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_6;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_6;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_6:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;
    // sB[pixel k][ci] = x[pixel k shifted by the tap, ci0 + lane]
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r21, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r16;
    setp.lt.u32 %p3, %r23, %r4;
    and.pred %p2, %p2, %p3;
    mov.f32 %f0, 0f00000000;
    @!%p2 bra dwb_skip_7;
    rem.u32 %r24, %r22, %r3;
    div.u32 %r26, %r22, %r3;
    rem.u32 %r27, %r26, %r2;
    add.s32 %r28, %r24, %r20;
    add.s32 %r29, %r27, %r19;
    setp.lt.s32 %p4, %r28, 0;
    setp.ge.s32 %p5, %r28, %r3;
    or.pred %p4, %p4, %p5;
    setp.lt.s32 %p5, %r29, 0;
    or.pred %p4, %p4, %p5;
    setp.ge.s32 %p5, %r29, %r2;
    or.pred %p4, %p4, %p5;
    @%p4 bra dwb_skip_7;
    add.u32 %r30, %r26, %r19;
    mad.lo.u32 %r30, %r30, %r3, %r28;
    mad.lo.u32 %r30, %r30, %r4, %r23;
    mul.wide.u32 %rd7, %r30, 4;
    add.u64 %rd8, %rd1, %rd7;
    ld.global.f32 %f0, [%rd8];
dwb_skip_7:
    mad.lo.u32 %r25, %r9, 34, %r25;
    mul.wide.u32 %rd7, %r25, 2;
    add.u64 %rd8, %rd6, %rd7;
    cvt.rn.satfinite.f16.f32 %h0, %f0;
    st.shared.b16 [%rd8], %h0;

    bar.sync 0;

    // A is (co, pixel) out of sA[pixel][co]; B is (pixel, ci) out of sB[pixel][ci]
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;

    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 2;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r57, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r58, [%rd8];

    mad.lo.u32 %r54, %r24, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r59, [%rd8];

    mad.lo.u32 %r54, %r25, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.b32 %r60, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r61, [%rd8];

    mad.lo.u32 %r54, %r55, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r62, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r63, [%rd8];

    mad.lo.u32 %r54, %r56, 17, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.b32 %r64, [%rd8];

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    bra p_loop;
p_done:

    // epilogue: co = co0 + warp_m*16 + gid (+8), ci = ci0 + warp_n*16 + 2tig (+1, +8, +9)
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f10;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f11;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f12;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f13;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f14;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f15;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f16;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r5;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r4;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r4, %r23;
    mad.lo.u32 %r54, %r54, 9, %r18;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd3, %rd7;
    st.global.f32 [%rd8], %f17;
epi_skip_7:
epi_end:
    ret;
}
"#;


/// 3x3 stride-1 conv forward on f16 tensor cores (m16n8k16, f32 accumulate).
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_f16_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_F16_PTX)?;
    let func = module.function("conv3_nhwc_fwd_f16")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv input gradient on f16 tensor cores; `w` is the (9, cout, cin) layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dx_f16_raw(
    gpu: &Gpu,
    dy: CUdeviceptr,
    w: CUdeviceptr,
    dx: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DX_F16_PTX)?;
    let func = module.function("conv3_nhwc_dx_f16")?;
    let mut p_dy = dy;
    let mut p_w = w;
    let mut p_dx = dx;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_dx as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cin + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv weight gradient on f16 tensor cores; output is the model layout.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_dw_f16_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    dy: CUdeviceptr,
    dw: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_DW_F16_PTX)?;
    let func = module.function("conv3_nhwc_dw_f16")?;
    let mut p_x = x;
    let mut p_dy = dy;
    let mut p_dw = dw;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 8] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_dy as *mut CUdeviceptr as *mut c_void,
        &mut p_dw as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    func.launch(
        (((cout + 31) / 32) as u32, ((cin + 31) / 32) as u32, 9u32),
        (128, 1, 1),
        0,
        &mut params,
    )
}

/// 3x3 stride-1 conv backward on f16 tensor cores: dX, dW and dB.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_bwd_f16_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    wdx: CUdeviceptr,
    dy: CUdeviceptr,
    dx: CUdeviceptr,
    dw: CUdeviceptr,
    db: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    conv3_nhwc_dx_f16_raw(gpu, dy, wdx, dx, n, h, wd, cin, cout)?;
    conv3_nhwc_dw_f16_raw(gpu, x, dy, dw, n, h, wd, cin, cout)?;
    conv3_nhwc_db_raw(gpu, dy, db, n * h * wd, cout)
}



pub const WT_CONV3_DEV_PTX: &str = r#"
.version 8.0
.target sm_86
.address_size 64

.visible .entry wt_conv3_dev(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [cout];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;      // idx
    mul.lo.u32 %r7, %r1, %r2;
    mul.lo.u32 %r7, %r7, 9;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra wtc_end;

    rem.u32 %r8, %r6, %r2;              // co
    div.u32 %r9, %r6, %r2;              // t
    rem.u32 %r10, %r9, %r1;             // ci
    div.u32 %r11, %r9, %r1;             // tap
    mul.lo.u32 %r12, %r8, %r1;          // co*cin
    add.u32 %r12, %r12, %r10;           // co*cin + ci
    mul.lo.u32 %r12, %r12, 9;
    add.u32 %r12, %r12, %r11;           // src index
    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f1;
wtc_end:
    ret;
}

.visible .entry wt_dx3_dev(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [cout];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    mul.lo.u32 %r7, %r7, 9;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra wtd_end;

    rem.u32 %r8, %r6, %r1;              // ci
    div.u32 %r9, %r6, %r1;              // t
    rem.u32 %r10, %r9, %r2;             // co
    div.u32 %r11, %r9, %r2;             // tap
    mul.lo.u32 %r12, %r10, %r1;         // co*cin
    add.u32 %r12, %r12, %r8;            // co*cin + ci
    mul.lo.u32 %r12, %r12, 9;
    add.u32 %r12, %r12, %r11;
    mul.wide.u32 %rd3, %r12, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f1;
wtd_end:
    ret;
}

.visible .entry wt_1x1_dev(
    .param .u64 src,
    .param .u64 dst,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 256
{
    .reg .pred %p<2>;
    .reg .b32 %r<16>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<2>;

    ld.param.u64 %rd1, [src];
    ld.param.u64 %rd2, [dst];
    ld.param.u32 %r1, [cin];
    ld.param.u32 %r2, [cout];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    mul.lo.u32 %r7, %r1, %r2;
    setp.ge.u32 %p1, %r6, %r7;
    @%p1 bra wto_end;

    rem.u32 %r8, %r6, %r2;              // co
    div.u32 %r9, %r6, %r2;              // ci
    mad.lo.u32 %r10, %r8, %r1, %r9;     // co*cin + ci
    mul.wide.u32 %rd3, %r10, 4;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.f32 %f1, [%rd4];
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd4, %rd2, %rd3;
    st.global.f32 [%rd4], %f1;
wto_end:
    ret;
}
"#;

/// Device-side weight transposes for the trainer: same layouts as
/// `transpose_conv_weight` / `transpose_conv_weight_dx` / `transpose_conv1x1_weight`
/// but reading the weight straight from a device buffer (no host round trip).
#[allow(clippy::too_many_arguments)]
fn wt_dev_raw(
    gpu: &Gpu,
    ptx: &str,
    entry: &str,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
    total: usize,
) -> Result<(), String> {
    let module = gpu.module(ptx)?;
    let func = module.function(entry)?;
    let mut p_src = src;
    let mut p_dst = dst;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 4] = [
        &mut p_src as *mut CUdeviceptr as *mut c_void,
        &mut p_dst as *mut CUdeviceptr as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    launch_1d(&func, total, &mut params)
}

/// w (cout, cin, 3, 3) -> (9*cin, cout), on device.
pub fn wt_conv3_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_conv3_dev", src, dst, cin, cout, 9 * cin * cout)
}

/// w (cout, cin, 3, 3) -> (9, cout, cin), on device.
pub fn wt_dx3_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_dx3_dev", src, dst, cin, cout, 9 * cin * cout)
}

/// w (cout, cin) -> (cin, cout), on device.
pub fn wt_1x1_dev_raw(
    gpu: &Gpu,
    src: CUdeviceptr,
    dst: CUdeviceptr,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    wt_dev_raw(gpu, WT_CONV3_DEV_PTX, "wt_1x1_dev", src, dst, cin, cout, cin * cout)
}



pub const CONV3_NHWC_FWD_TC_DB_PTX: &str = r#".version 8.0
.target sm_86
.address_size 64

.visible .entry conv3_nhwc_fwd_tc_db(
    .param .u64 x,
    .param .u64 w,
    .param .u64 b,
    .param .u64 y,
    .param .u32 n,
    .param .u32 h,
    .param .u32 wd,
    .param .u32 cin,
    .param .u32 cout
)
.maxntid 128
{
    .shared .align 16 .f32 sA[2304];
    .shared .align 16 .f32 sB[2304];

    .reg .pred %p<8>;
    .reg .b32 %r<80>;
    .reg .b64 %rd<16>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [x];
    ld.param.u64 %rd2, [w];
    ld.param.u32 %r1, [n];
    ld.param.u32 %r2, [h];
    ld.param.u32 %r3, [wd];
    ld.param.u32 %r4, [cin];
    ld.param.u32 %r5, [cout];

    mov.u32 %r6, %ctaid.x;
    mov.u32 %r7, %ctaid.y;
    mov.u32 %r8, %tid.x;

    and.b32 %r9, %r8, 31;          // lane
    shr.u32 %r10, %r8, 5;          // warp
    shr.u32 %r11, %r10, 1;         // warp_m
    and.b32 %r12, %r10, 1;         // warp_n
    shr.u32 %r13, %r9, 2;          // gid
    and.b32 %r14, %r9, 3;          // tig

    shl.b32 %r15, %r6, 5;          // p_base
    shl.b32 %r17, %r7, 5;          // co0
    mul.lo.u32 %r16, %r1, %r2;
    mul.lo.u32 %r16, %r16, %r3;    // P = n*h*wd

    mov.u64 %rd5, sA;
    mov.u64 %rd6, sB;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 0;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r30, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r38, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 4;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r31, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r39, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 8;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r32, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r40, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 12;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r33, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r41, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 16;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r34, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r42, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 20;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r35, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r43, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 24;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r36, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r44, %r26, %r22;
    add.u32 %r23, %r15, %r10;
    add.u32 %r23, %r23, 28;
    rem.u32 %r22, %r23, %r3;
    div.u32 %r24, %r23, %r3;
    rem.u32 %r25, %r24, %r2;
    mul.lo.u32 %r24, %r24, %r3;
    setp.lt.u32 %p1, %r23, %r16;
    @!%p1 mov.u32 %r22, 0x8AD0;
    @!%p1 mov.u32 %r25, 0x8AD0;
    add.u32 %r24, %r24, %r22;
    mov.u32 %r37, %r24;
    shl.b32 %r26, %r25, 16;
    and.b32 %r26, %r26, 0xFFFF0000;
    and.b32 %r22, %r22, 0x0000FFFF;
    or.b32 %r45, %r26, %r22;

    mov.f32 %f10, 0f00000000;
    mov.f32 %f11, 0f00000000;
    mov.f32 %f12, 0f00000000;
    mov.f32 %f13, 0f00000000;
    mov.f32 %f14, 0f00000000;
    mov.f32 %f15, 0f00000000;
    mov.f32 %f16, 0f00000000;
    mov.f32 %f17, 0f00000000;

    mov.u32 %r18, 0;
tap_loop:
    setp.ge.u32 %p1, %r18, 9;
    @%p1 bra tap_done;
    div.u32 %r19, %r18, 3;
    rem.u32 %r20, %r18, 3;
    sub.s32 %r19, %r19, 1;
    sub.s32 %r20, %r20, 1;

    mov.u32 %r21, 0;
    mov.u32 %r72, 0;
    mov.u64 %rd13, sA;
    mov.u64 %rd14, sB;
    mov.u32 %r28, 0;
    add.u32 %r29, %r9, 0;
    mul.wide.u32 %rd12, %r72, 4608;
    add.u64 %rd5, %rd13, %rd12;
    add.u64 %rd6, %rd14, %rd12;
    // sA pixel 0: p = warp + 4*0
    and.b32 %r22, %r38, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r38, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r30;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 1: p = warp + 4*1
    and.b32 %r22, %r39, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r39, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r31;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 2: p = warp + 4*2
    and.b32 %r22, %r40, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r40, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r32;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 3: p = warp + 4*3
    and.b32 %r22, %r41, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r41, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r33;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 4: p = warp + 4*4
    and.b32 %r22, %r42, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r42, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r34;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 5: p = warp + 4*5
    and.b32 %r22, %r43, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r43, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r35;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 6: p = warp + 4*6
    and.b32 %r22, %r44, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r44, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r36;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 7: p = warp + 4*7
    and.b32 %r22, %r45, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r45, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r37;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*0, col = lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*1, col = lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*2, col = lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*3, col = lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*4, col = lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*5, col = lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*6, col = lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*7, col = lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;

    cp.async.commit_group;
kt_loop:
    setp.ge.u32 %p1, %r21, %r4;
    @%p1 bra tap_next;
    add.u32 %r73, %r21, 32;
    setp.lt.u32 %p4, %r73, %r4;
    @!%p4 bra no_pf;
    xor.b32 %r74, %r72, 1;
    mov.u32 %r28, %r73;
    add.u32 %r29, %r73, %r9;
    mul.wide.u32 %rd12, %r74, 4608;
    add.u64 %rd5, %rd13, %rd12;
    add.u64 %rd6, %rd14, %rd12;
    // sA pixel 0: p = warp + 4*0
    and.b32 %r22, %r38, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r38, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r30;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 0;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 1: p = warp + 4*1
    and.b32 %r22, %r39, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r39, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r31;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 4;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 2: p = warp + 4*2
    and.b32 %r22, %r40, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r40, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r32;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 8;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 3: p = warp + 4*3
    and.b32 %r22, %r41, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r41, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r33;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 12;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 4: p = warp + 4*4
    and.b32 %r22, %r42, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r42, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r34;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 16;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 5: p = warp + 4*5
    and.b32 %r22, %r43, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r43, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r35;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 20;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 6: p = warp + 4*6
    and.b32 %r22, %r44, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r44, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r36;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 24;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sA pixel 7: p = warp + 4*7
    and.b32 %r22, %r45, 0xFFFF;
    shl.b32 %r22, %r22, 16;
    shr.s32 %r22, %r22, 16;
    add.s32 %r22, %r22, %r20;
    shr.s32 %r23, %r45, 16;
    add.s32 %r23, %r23, %r19;
    setp.ge.s32 %p2, %r22, 0;
    setp.lt.s32 %p3, %r22, %r3;
    and.pred %p2, %p2, %p3;
    setp.ge.s32 %p3, %r23, 0;
    and.pred %p2, %p2, %p3;
    setp.lt.s32 %p3, %r23, %r2;
    and.pred %p2, %p2, %p3;
    setp.lt.u32 %p3, %r29, %r4;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mul.lo.u32 %r24, %r19, %r3;
    add.u32 %r24, %r24, %r22;
    add.u32 %r24, %r24, %r37;
    mad.lo.u32 %r24, %r24, %r4, %r29;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd1, %rd7;
    add.u32 %r25, %r10, 28;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd5, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*0, col = lane
    add.u32 %r25, %r10, 0;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*1, col = lane
    add.u32 %r25, %r10, 4;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*2, col = lane
    add.u32 %r25, %r10, 8;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*3, col = lane
    add.u32 %r25, %r10, 12;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*4, col = lane
    add.u32 %r25, %r10, 16;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*5, col = lane
    add.u32 %r25, %r10, 20;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*6, col = lane
    add.u32 %r25, %r10, 24;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;
    // sB row k = warp + 4*7, col = lane
    add.u32 %r25, %r10, 28;
    add.u32 %r22, %r28, %r25;
    add.u32 %r23, %r17, %r9;
    setp.lt.u32 %p2, %r22, %r4;
    setp.lt.u32 %p3, %r23, %r5;
    and.pred %p2, %p2, %p3;
    selp.u32 %r26, 4, 0, %p2;
    mad.lo.u32 %r24, %r18, %r4, %r22;
    mad.lo.u32 %r24, %r24, %r5, %r23;
    @!%p2 mov.u32 %r24, 0;
    mul.wide.u32 %rd7, %r24, 4;
    add.u64 %rd9, %rd2, %rd7;
    mad.lo.u32 %r25, %r25, 36, %r9;
    mul.wide.u32 %rd7, %r25, 4;
    add.u64 %rd8, %rd6, %rd7;
    cp.async.ca.shared.global [%rd8], [%rd9], 4, %r26;

    cp.async.commit_group;
no_pf:
    @%p4 cp.async.wait_group 1;
    @!%p4 cp.async.wait_group 0;
    bar.sync 0;
    mul.wide.u32 %rd12, %r72, 4608;
    add.u64 %rd5, %rd13, %rd12;
    add.u64 %rd6, %rd14, %rd12;
    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;
    add.u32 %r25, %r24, 8;
    shl.b32 %r55, %r12, 4;
    add.u32 %r55, %r55, %r13;
    add.u32 %r56, %r55, 8;
    mov.u32 %r26, 0;
kk_loop:
    setp.ge.u32 %p1, %r26, 4;
    @%p1 bra kk_done;
    shl.b32 %r27, %r26, 3;
    add.u32 %r28, %r27, %r14;
    add.u32 %r29, %r28, 4;

    mad.lo.u32 %r54, %r24, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f0, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r28;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f1, [%rd8];

    mad.lo.u32 %r54, %r24, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f2, [%rd8];

    mad.lo.u32 %r54, %r25, 36, %r29;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd5, %rd7;
    ld.shared.f32 %f3, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f4, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r55;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f5, [%rd8];

    mad.lo.u32 %r54, %r28, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f6, [%rd8];

    mad.lo.u32 %r54, %r29, 36, %r56;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd6, %rd7;
    ld.shared.f32 %f7, [%rd8];

    cvt.rna.tf32.f32 %r57, %f0;
    cvt.rna.tf32.f32 %r58, %f1;
    cvt.rna.tf32.f32 %r59, %f2;
    cvt.rna.tf32.f32 %r60, %f3;
    cvt.rna.tf32.f32 %r61, %f4;
    cvt.rna.tf32.f32 %r62, %f5;
    cvt.rna.tf32.f32 %r63, %f6;
    cvt.rna.tf32.f32 %r64, %f7;

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f10, %f11, %f12, %f13},
        {%r57, %r58, %r59, %r60},
        {%r61, %r62},
        {%f10, %f11, %f12, %f13};

    mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {%f14, %f15, %f16, %f17},
        {%r57, %r58, %r59, %r60},
        {%r63, %r64},
        {%f14, %f15, %f16, %f17};

    add.u32 %r26, %r26, 1;
    bra kk_loop;
kk_done:

    bar.sync 0;
    add.u32 %r21, %r21, 32;
    xor.b32 %r72, %r72, 1;
    bra kt_loop;

tap_next:
    add.u32 %r18, %r18, 1;
    bra tap_loop;
tap_done:
    ld.param.u64 %rd3, [b];
    ld.param.u64 %rd4, [y];

    shl.b32 %r24, %r11, 4;
    add.u32 %r24, %r24, %r13;      // row (pixel within the tile)
    shl.b32 %r26, %r12, 4;
    shl.b32 %r27, %r14, 1;
    add.u32 %r26, %r26, %r27;      // col0
    add.u32 %r27, %r26, 1;
    add.u32 %r28, %r26, 8;
    add.u32 %r29, %r26, 9;
    add.u32 %r25, %r24, 8;
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_0;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_0;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f10, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_0:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_1;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_1;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f11, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_1:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_2;
    add.u32 %r23, %r17, %r26;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_2;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f12, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_2:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_3;
    add.u32 %r23, %r17, %r27;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_3;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f13, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_3:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_4;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_4;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f14, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_4:
    add.u32 %r22, %r15, %r24;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_5;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_5;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f15, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_5:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_6;
    add.u32 %r23, %r17, %r28;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_6;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f16, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_6:
    add.u32 %r22, %r15, %r25;
    setp.ge.u32 %p1, %r22, %r16;
    @%p1 bra epi_skip_7;
    add.u32 %r23, %r17, %r29;
    setp.ge.u32 %p2, %r23, %r5;
    @%p2 bra epi_skip_7;
    mad.lo.u32 %r54, %r22, %r5, %r23;
    mul.wide.u32 %rd7, %r54, 4;
    add.u64 %rd8, %rd4, %rd7;
    mul.wide.u32 %rd9, %r23, 4;
    add.u64 %rd10, %rd3, %rd9;
    ld.global.f32 %f18, [%rd10];
    add.f32 %f19, %f17, %f18;
    st.global.f32 [%rd8], %f19;
epi_skip_7:
epi_end:
    ret;
}
"#;

/// 3x3 stride-1 conv forward, tf32 tensor cores, **double-buffered**: the shared tiles are
/// 2 x 1056 floats and each k-chunk is prefetched with `cp.async` into the other buffer
/// while the current one is consumed by the mma loop.
#[allow(clippy::too_many_arguments)]
pub fn conv3_nhwc_fwd_tc_db_raw(
    gpu: &Gpu,
    x: CUdeviceptr,
    w: CUdeviceptr,
    b: CUdeviceptr,
    y: CUdeviceptr,
    n: usize,
    h: usize,
    wd: usize,
    cin: usize,
    cout: usize,
) -> Result<(), String> {
    let module = gpu.module(CONV3_NHWC_FWD_TC_DB_PTX)?;
    let func = module.function("conv3_nhwc_fwd_tc_db")?;
    let mut p_x = x;
    let mut p_w = w;
    let mut p_b = b;
    let mut p_y = y;
    let mut p_n: u32 = n as u32;
    let mut p_h: u32 = h as u32;
    let mut p_wd: u32 = wd as u32;
    let mut p_cin: u32 = cin as u32;
    let mut p_cout: u32 = cout as u32;
    let mut params: [*mut c_void; 9] = [
        &mut p_x as *mut CUdeviceptr as *mut c_void,
        &mut p_w as *mut CUdeviceptr as *mut c_void,
        &mut p_b as *mut CUdeviceptr as *mut c_void,
        &mut p_y as *mut CUdeviceptr as *mut c_void,
        &mut p_n as *mut u32 as *mut c_void,
        &mut p_h as *mut u32 as *mut c_void,
        &mut p_wd as *mut u32 as *mut c_void,
        &mut p_cin as *mut u32 as *mut c_void,
        &mut p_cout as *mut u32 as *mut c_void,
    ];
    let p = n * h * wd;
    func.launch(
        (((p + 31) / 32) as u32, ((cout + 31) / 32) as u32, 1),
        (128, 1, 1),
        0,
        &mut params,
    )
}
