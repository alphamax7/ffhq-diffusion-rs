//! Convolution and image layout operations used by the U-Net.
//!
//! Contract:
//!
//! * `conv2d(x, weight, bias, stride, padding)` — `x: [N, Cin, H, W]`,
//!   `weight: [Cout, Cin, KH, KW]` (both rank 4), optional `bias: [Cout]`,
//!   `stride = (sh, sw)` with both components ≥ 1, `padding = (ph, pw)` (zero
//!   padding). Output `[N, Cout, Hout, Wout]` with
//!   `Hout = (H + 2·ph − KH)/sh + 1` (the same for `W`). A non-positive stride, a
//!   kernel larger than the padded input, a channel mismatch, or a bias whose shape is
//!   not `[Cout]` is [`Error::Shape`]. **Dilation is 1** (there is no dilation
//!   argument in F05; `kernels::conv2d_fwd` is unchanged).
//! * `upsample_nearest2x(x)` — `[N, C, H, W]` → `[N, C, 2H, 2W]`, each source pixel
//!   repeated 2×2 (the nearest-neighbour upsampling of the U-Net decoder).
//! * `nchw_to_nhwc(x)` / `nhwc_to_nchw(x)` — layout transposes for `[N, C, H, W]` and
//!   `[N, H, W, C]`; the round trip is the identity.
//! * **dtype / device / layout** — f32, host tensors only, contiguous row-major out.
//! * **numerics** — the convolution accumulates `Σ_{cin, kh, kw} x·w` in f32 in
//!   increasing `cin`, then `kh`, then `kw` (a direct, unblocked loop; no im2col, no
//!   Winograd, no f16), the bias is added once after the sum. Deterministic. This is a
//!   **reference** implementation: it matches the mathematics of the existing PTX
//!   kernels, not their bit pattern (the kernels use a tiled gemm and, in some plans,
//!   a Winograd or f16 variant), so no bit-parity with `kernels::conv2d_fwd` is claimed
//!   — only parity with a hand-written reference convolution in `tests/functional.rs`.
//! * **gradient** — `dX = conv_transpose(dY, W)`, `dW[c_out, c_in, kh, kw] =
//!   Σ_{n,h,w} dY[n,c_out,h,w]·X[n,c_in, h·sh + kh − ph, w·sw + kw − pw]`,
//!   `dB[c_out] = Σ_{n,h,w} dY`. The existing `kernels::conv2d_bwd` / `im2col` /
//!   `col2im` kernels are unchanged.
//! * **limits** — O(N·Cout·Hout·Wout·Cin·KH·KW) work and one output buffer; no
//!   temporary of the im2col size is allocated. Intended for the small shapes of the
//!   unit tests and the CPU reference path, not as a performance path.

use crate::core::error::{Error, Result};
use crate::core::shape::Shape;
use crate::tensor::Tensor;

use super::{from_host, host_data};

/// Zero-padded 2-D convolution (`stride`, `padding`, dilation 1).
pub fn conv2d(
    x: &Tensor<'_>,
    weight: &Tensor<'_>,
    bias: Option<&Tensor<'_>>,
    stride: (usize, usize),
    padding: (usize, usize),
) -> Result<Tensor<'static>> {
    if x.rank() != 4 || weight.rank() != 4 {
        return Err(Error::Shape(format!(
            "conv2d: x and weight must be rank 4, got {} and {}",
            x.shape(),
            weight.shape()
        )));
    }
    let xd = x.shape().as_slice();
    let wd = weight.shape().as_slice();
    let (n, cin, h, w) = (xd[0], xd[1], xd[2], xd[3]);
    let (cout, wcin, kh, kw) = (wd[0], wd[1], wd[2], wd[3]);
    if cin != wcin {
        return Err(Error::Shape(format!(
            "conv2d: input has {cin} channels but the kernel expects {wcin}"
        )));
    }
    let (sh, sw) = stride;
    let (ph, pw) = padding;
    if sh == 0 || sw == 0 {
        return Err(Error::Shape(format!(
            "conv2d: stride must be >= 1, got ({sh}, {sw})"
        )));
    }
    if kh == 0 || kw == 0 || cout == 0 {
        return Err(Error::Shape(format!(
            "conv2d: empty kernel or output channels in {}",
            weight.shape()
        )));
    }
    let hpad = h + 2 * ph;
    let wpad = w + 2 * pw;
    if hpad < kh || wpad < kw {
        return Err(Error::Shape(format!(
            "conv2d: kernel ({kh}, {kw}) is larger than the padded input ({hpad}, {wpad})"
        )));
    }
    let hout = (hpad - kh) / sh + 1;
    let wout = (wpad - kw) / sw + 1;
    let b = match bias {
        None => None,
        Some(t) => {
            if t.rank() != 1 || t.shape().as_slice()[0] != cout {
                return Err(Error::Shape(format!(
                    "conv2d: bias must have shape [{cout}], got {}",
                    t.shape()
                )));
            }
            Some(host_data(t, "conv2d")?)
        }
    };
    let xs = host_data(x, "conv2d")?;
    let ws = host_data(weight, "conv2d")?;

    let mut out = vec![0f32; n * cout * hout * wout];
    for ni in 0..n {
        for co in 0..cout {
            let bv = match b {
                Some(bs) => bs[co],
                None => 0.0,
            };
            for oh in 0..hout {
                for ow in 0..wout {
                    let mut acc = 0f32;
                    for ci in 0..cin {
                        for kk in 0..kh {
                            let ih = oh * sh + kk;
                            if ih < ph || ih - ph >= h {
                                continue;
                            }
                            let ih = ih - ph;
                            for jj in 0..kw {
                                let iw = ow * sw + jj;
                                if iw < pw || iw - pw >= w {
                                    continue;
                                }
                                let iw = iw - pw;
                                let xv = xs[((ni * cin + ci) * h + ih) * w + iw];
                                let wv = ws[((co * cin + ci) * kh + kk) * kw + jj];
                                acc += xv * wv;
                            }
                        }
                    }
                    out[((ni * cout + co) * hout + oh) * wout + ow] = acc + bv;
                }
            }
        }
    }
    from_host(Shape::new(vec![n, cout, hout, wout]), out)
}

/// Nearest-neighbour 2× upsampling of `[N, C, H, W]` → `[N, C, 2H, 2W]`.
pub fn upsample_nearest2x(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    if x.rank() != 4 {
        return Err(Error::Shape(format!(
            "upsample_nearest2x: input must be rank 4 [N, C, H, W], got {}",
            x.shape()
        )));
    }
    let dims = x.shape().as_slice();
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let src = host_data(x, "upsample_nearest2x")?;
    let (h2, w2) = (2 * h, 2 * w);
    let mut out = vec![0f32; n * c * h2 * w2];
    for ni in 0..n {
        for ci in 0..c {
            for ih in 0..h {
                for iw in 0..w {
                    let v = src[((ni * c + ci) * h + ih) * w + iw];
                    for dh in 0..2 {
                        for dw in 0..2 {
                            out[((ni * c + ci) * h2 + 2 * ih + dh) * w2 + 2 * iw + dw] = v;
                        }
                    }
                }
            }
        }
    }
    from_host(Shape::new(vec![n, c, h2, w2]), out)
}

/// `[N, C, H, W]` → `[N, H, W, C]`.
pub fn nchw_to_nhwc(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    if x.rank() != 4 {
        return Err(Error::Shape(format!(
            "nchw_to_nhwc: input must be rank 4 [N, C, H, W], got {}",
            x.shape()
        )));
    }
    let dims = x.shape().as_slice();
    let (n, c, h, w) = (dims[0], dims[1], dims[2], dims[3]);
    let src = host_data(x, "nchw_to_nhwc")?;
    let mut out = vec![0f32; n * h * w * c];
    for ni in 0..n {
        for ci in 0..c {
            for hi in 0..h {
                for wi in 0..w {
                    out[((ni * h + hi) * w + wi) * c + ci] = src[((ni * c + ci) * h + hi) * w + wi];
                }
            }
        }
    }
    from_host(Shape::new(vec![n, h, w, c]), out)
}

/// `[N, H, W, C]` → `[N, C, H, W]`.
pub fn nhwc_to_nchw(x: &Tensor<'_>) -> Result<Tensor<'static>> {
    if x.rank() != 4 {
        return Err(Error::Shape(format!(
            "nhwc_to_nchw: input must be rank 4 [N, H, W, C], got {}",
            x.shape()
        )));
    }
    let dims = x.shape().as_slice();
    let (n, h, w, c) = (dims[0], dims[1], dims[2], dims[3]);
    let src = host_data(x, "nhwc_to_nchw")?;
    let mut out = vec![0f32; n * c * h * w];
    for ni in 0..n {
        for hi in 0..h {
            for wi in 0..w {
                for ci in 0..c {
                    out[((ni * c + ci) * h + hi) * w + wi] = src[((ni * h + hi) * w + wi) * c + ci];
                }
            }
        }
    }
    from_host(Shape::new(vec![n, c, h, w]), out)
}
