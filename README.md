# ffhq-diffusion-rs

Zero-dependency Rust port of `ffhq-ddpm-4gb`: a DDPM for FFHQ at 64x64, running on the
GPU through the NVIDIA driver's own API. No crates, no CUDA toolkit, no PyTorch.

The only external interface is the driver library that ships with the GPU:
`nvcuda.dll` (Windows) or `libcuda.so.1` (Linux), loaded at runtime in `src/gpu.rs`.

## Run the tests

```bash
cargo test -- --nocapture
```

The GPU tests print `SKIP ...` and pass when no CUDA driver is present, so the file is
safe to run anywhere. On the RTX 3050 machine they should print `device: NVIDIA GeForce RTX 3050 ...`
and `vadd: 4096 elements correct`.

## Files

| file | role |
| --- | --- |
| `src/gpu.rs` | raw CUDA driver API bindings: driver load, context, buffer, module, kernel launch |
| `src/kernels.rs` | hand-written PTX kernels (m2: vector add) |
| `src/diffusion.rs` | cosine beta schedule, alphas_cumprod, q_sample (pure CPU maths) |
| `tests/milestones.rs` | one test per milestone, plus the checklist |

## Milestones

| id | what | state |
| --- | --- | --- |
| m0 | crate builds with zero dependencies | done |
| m1 | CUDA driver loads, device name reported | done |
| m2 | PTX vector add on the GPU | done |
| m3 | cosine betas + alphas_cumprod match PyTorch | done |
| m4 | q_sample matches PyTorch | done |
| m5 | GEMM kernel matches a CPU reference | done |
| m6 | conv3x3 forward + backward | done |
| m7 | GroupNorm + SiLU forward + backward | done |
| m8 | scaled-dot-product attention forward + backward | done |
| m9 | UNet forward parity vs PyTorch (<1e-5) | done |
| m10 | AdamW + EMA step parity | done |
| m11 | DDIM sampler parity | done |
| m12 | training step parity: loss + weight deltas | done |

## How parity is defined

Same maths, not identical bits. Reference values come from PyTorch running the same
formula (`ffhq_diffusion/diffusion.py`); m3 and m4 compare against numbers PyTorch
produced. Later milestones compare tensor by tensor, tolerance 1e-5 for forward passes.

## Notes

- PTX targets `sm_86` (the RTX 3050). CUDA 13 dropped offline compilation for sm_70/sm_72
  (Volta), so the driver's JIT rejects a sm_70 module with CUDA_ERROR_INVALID_PTX (code 218).
  Keep the `.target` at sm_75 or newer.
- Module loading goes through `cuModuleLoadDataEx` with a JIT error-log buffer, so a bad
  kernel prints the ptxas message instead of only an error code.
- Every test run prints the build line first: `ffhq-diffusion-rs 0.1.0 (built 2026-12-27 06:40:00 UTC)`.
  The stamp comes from `build.rs` (std only) and changes on every rebuild.
- PTX note: `%tid.x` is a special register and cannot be an operand of `mad.lo`; copy it to a
  normal register first (`mov.u32 %r4, %tid.x;` then `mad.lo.u32 %r2, %r2, %r3, %r4;`).
- `tests/data/unet_parity.bin` (197 KB): a tiny PyTorch UNet (image 8, base 8, mults 1,2,
  res blocks 1, attention at 4, time_dim 32, heads 2, 48,851 params) dumped as
  config ints + tensors + input + t + expected output. `tests/milestones.rs` loads it with
  `include_bytes!` and compares the Rust forward against the torch output (m9).

- `tests/data/train_step.bin`: one torch training step on the same tiny UNet — x, noise, t, loss, all 128 gradients and the weights after one AdamW step (lr 1e-3, wd 0.01). Used by m12.

## Performance notes (applied)

- `[profile.release]`: opt-level 3, fat LTO, codegen-units 1 — build with `cargo test --release` / `cargo run --release`.
- No `cuCtxSynchronize` after each kernel launch: the default stream orders work, and the `cuMemcpyDtoH` in every `to_vec()` already waits for it.
- `.maxntid` launch bounds on every kernel (256 for the 1-D kernels, 16×16 for `gemm`) so ptxas can size registers to the block.
- Fused GroupNorm+SiLU kernels (`gn_silu_fwd`, `gn_silu_bwd_dx`, `gn_silu_bwd_params`): one launch and one round trip instead of two per norm+activation pair (resblocks and the final norm use them).

Not yet applied (the big ones): device-resident tensors (no per-op upload/download), tensor-core `mma.sync` + `ldmatrix` GEMM / implicit-GEMM conv, `cp.async` pipelining, CUDA graphs, pinned-memory async copies.

## Training (the `train` binary)

The Rust trainer reads a flat binary of 64x64 RGB images (no image codec needed on the
Rust side). Pack your image folder once with the Python script:

    python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin

then train (tensor-core path, batch 8, AdamW + EMA):

    cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 2000

Options: `--batch N`, `--lr F`, `--wd F`, `--ema F`, `--log-every N`, `--save-every N`,
`--sample-every N`, `--sample-steps N`, `--sample-count N`, `--seed N`, `--resume`.

`<out>/last.bin` is a checkpoint (weights + AdamW moments + EMA shadow); `--resume` continues
from it. `--sample-every` writes a DDIM sample grid as a PPM (`sample_XXXXXX.ppm`, P6).
