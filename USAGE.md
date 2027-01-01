# Using ffhq-diffusion-rs

A zero-dependency Rust crate that trains and samples the FFHQ-64 DDPM on the GPU through
the NVIDIA driver API only (no crates, no CUDA toolkit, no PyTorch). Everything below is
for the crate as it stands: 11 milestone tests plus the llm, llm_model and ptx_lint
suites, `train` and `sample` binaries, the tiny LLM trainer/sampler, and a library you can
call from your own Rust code.

---

## 1. Requirements

| need | notes |
| --- | --- |
| Rust (2021 edition) | stable toolchain, `cargo` |
| NVIDIA driver | `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux), loaded at runtime by `src/gpu.rs` |
| GPU | sm_75 or newer (developed on an RTX 3050 Laptop, sm_86); 4 GB is enough for 64x64 |
| No CUDA toolkit | the driver's own library is the only external interface |
| No crates | `Cargo.toml` has an empty `[dependencies]`; `m0_zero_dependencies` asserts it |

The GPU tests print `SKIP ...` and pass when no driver is present, so `cargo test` is safe
on a machine without a GPU.

---

## 2. Quick start

```bash
cargo test --release -- --nocapture          # milestones + llm + llm_model + ptx_lint
python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin
cargo run --release --bin train  -- --data data/ffhq64.bin --out runs/ffhq64 --steps 10000 --autotune
cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples --steps 100
```

A 10 000-step run at batch 8 takes about 52 minutes (311 ms/step).

The benches are `#[ignore]`d:

```bash
cargo test --release --test bench -- --ignored --nocapture --test-threads=1
```

`bench_sweep` times every combination of the switches (fp32, tc, tc+f16, tc+wino,
tc+wino2) on the real UNet shape and prints a ranking:

```bash
cargo test --release --test bench -- --ignored --nocapture --test-threads=1 bench_sweep
```

`diag_occupancy` prints what the driver reports for each kernel — registers, shared
memory, blocks per SM and occupancy:

```bash
cargo test --release --test bench -- --ignored --nocapture --test-threads=1 diag_occupancy
```

---

## 3. The `train` binary

```
cargo run --release --bin train -- --data data/ffhq64.bin --out runs/ffhq64 --steps 2000
```

One step: draw `--batch` images, draw **one timestep per image**, noise them with
`q_sample`, run the UNet (tensor cores by default), MSE loss against the noise, backward,
AdamW + EMA shadow update — the optimiser is a single `adamw_ema_multi` launch over all
268 tensors (descriptor arrays are built once at startup).

| flag | default | meaning |
| --- | --- | --- |
| `--data PATH` | `data/ffhq64.bin` | packed dataset (see section 5) |
| `--out DIR` | `runs/ffhq64` | checkpoint + sample output directory |
| `--steps N` | 1000 | total steps (counted from the resumed step) |
| `--batch N` | 8 | images per step |
| `--lr F` | 2e-4 | AdamW learning rate |
| `--warmup N` | 500 | linear LR warmup steps (0 = off) |
| `--wd F` | 0.0 | AdamW weight decay |
| `--ema F` | 0.9999 | EMA decay of the shadow weights |
| `--no-tc` | off | use the fp32 conv kernels instead of tf32 tensor cores |
| `--tc` | on | tf32 tensor-core convs (the default) |
| `--db` | off | double-buffered `cp.async` conv forward (shared tiles 2 x 1152 floats) |
| `--no-db` | | force the double-buffered kernel off (overrides `FFHQ_DB`) |
| `--autotune` | off | time the conv3 variants per (cin, cout) shape at startup and install the winning `KernelPlan`; a variant is rejected when it differs from fp32 by more than 2e-2 on data scaled to 4e5 (that is what keeps f16 out) |
| `--f16` | off | f16 tensor-core convs (`mma.m16n8k16`, f32 accumulate) for the stride-1 3x3 convs |
| `--no-f16` | | force f16 off (overrides `FFHQ_F16`) |
| `--wino` | off | Winograd F(2x2, 3x3) forward, input transform fused into the GEMM |
| `--wino2` | off | Winograd forward, two-pass (wino_in + wino_gemm) |
| `--no-wino` | | force Winograd off (overrides `FFHQ_WINO`) |
| `--log-every N` | 10 | log period |
| `--save-every N` | 500 | checkpoint period (0 = only at the end) |
| `--sample-every N` | 0 | write a DDIM sample grid every N steps |
| `--sample-steps N` | 50 | DDIM steps for that grid |
| `--sample-count N` | 16 | images in that grid |
| `--seed N` | 0 | RNG seed (init, noise, timesteps, samples) |
| `--resume` | off | load `<out>/last.bin` and continue from its step |
| `--help` | | usage |

Outputs:

- `<out>/last.bin` — checkpoint: `FFHQCHK2` magic, step, the sampler's RNG state (u64),
  tensor count, then four tensor sets (weights, AdamW `m`, AdamW `v`, EMA shadow).
  `FFHQCHK1` (no rng) is still read. Written to `last.bin.tmp` and renamed, so an
  interrupted save is harmless. Read/written by `ffhq_diffusion_rs::ckpt::{save, load}`.
  `--resume` is strict: a missing or mismatched checkpoint is an error, never a fresh
  start.
- `<out>/sample_XXXXXX.ppm` — DDIM grid from the EMA weights when `--sample-every` is set
  (P6, one tile per image).

Log line:

```
step    100  loss  49.5523    356.9 ms/step  t=71..773 (per image)  by t: low  51.960 | mid  49.264 | high  47.465  [fwd   84.3 bwd  203.6 opt   0.8 sync  11.0]  corr  0.412 p_rms  3.15  g 7.08e-2,5.40e-4,4.31e-4,7.07e-5 | w 9.98e-1,2.91e-2,2.89e-2,2.89e-2
```

`[fwd bwd opt sync]` splits the step: forward, backward, optimiser (AdamW + EMA) and the
host refresh of the 40 host-read tensors. The healthy profile is fwd ~65, bwd ~200,
opt ~1.5, sync ~9 ms. With `--autotune` the startup line also prints the plan, e.g.
`autotune (0.5 s): 3->64:tc 64->64:tc ... 384->128:tc-db`.

`t=lo..hi` is the range of the batch's timesteps, `by t:` is the per-sample loss split into
`t < 333`, `333..666`, `>= 666` (reset each log). On a non-finite loss the trainer stops
and prints how many of pred / grads / weights were non-finite.

`corr` is the correlation between the prediction and the noise for that step and `p_rms`
the prediction RMS: `corr ≈ 0` with `loss ≈ 1 + p_rms²` means the network outputs a
constant (a collapsed run) — a healthy run has `corr` climbing toward ~0.9 and the loss
falling below 1.0. `g` and `w` are the gradient and weight RMS of four tensors (slots 6,
8, 20, 100: `init_w`, a norm weight, a resblock conv weight, a late conv weight); `g`
falling to 1e-7 with `w` frozen is the other collapse signature.

---

## 4. The `sample` binary

```
cargo run --release --bin sample -- --ckpt runs/ffhq64/last.bin --out runs/ffhq64/samples
```

Loads the checkpoint, takes the EMA weights, runs DDIM from pure noise, writes
`sample_000.png` … and `grid.png` (all images tiled).

| flag | default | meaning |
| --- | --- | --- |
| `--ckpt PATH` | `runs/ffhq64/last.bin` | checkpoint to load |
| `--out DIR` | `runs/ffhq64/samples` | where the image files go |
| `--count N` | 16 | images to generate |
| `--steps N` | 50 | DDIM steps (the schedule is linear from t=999 down to 0) |
| `--seed N` | 0 | initial noise seed |
| `--weights ema\|raw` | `ema` | EMA shadow or the live weights |
| `--no-tc` | off | sample on the fp32 path |
| `--ppm` | off | write P6 PPM instead of PNG |

The PNG writer is part of the binary (about 40 lines of std): 8-bit truecolour, filter 0
per row, a zlib stream made of *stored* (uncompressed) deflate blocks, CRC-32 per chunk
and Adler-32 for the stream — valid PNG without any crate, just bigger than a compressed
one. `--ppm` writes the older P6 files (a header + raw RGB bytes).

---

## 5. Data preparation

`tools/export_bin.py` packs a folder of 64x64 images into the flat binary the Rust side
reads (no image codec on the Rust side):

```bash
python tools/export_bin.py --src data/ffhq64 --dst data/ffhq64.bin --size 64 --jobs 8
```

`--jobs` (default 4 x cores, capped at 32) runs decode/resize on a thread pool; images
already at the target size skip the resize. The output is byte-identical to the
single-threaded version. Needs Pillow (`pip install pillow`).

File layout (`src/data.rs`):

```
magic   "FFHQ64B\0"   (8 bytes)
u32     version = 1
u32     count
u32     h, w, c
count * h * w * c bytes of uint8 RGB, row-major, HWC
```

`data::Dataset::open(path)` → `.count`, `.h/.w/.c`, `.get(idx)` returns one image as CHW
floats in [-1, 1] (the same normalisation as the Python loader).

---

## 6. Library API

Add the crate as a path dependency (`ffhq_diffusion_rs = { path = "../ffhq-diffusion-rs" }`).

### `gpu` — the driver layer

```rust
use ffhq_diffusion_rs::gpu::{Buffer, Gpu};

let gpu = Gpu::new()?;                 // loads the driver, picks device 0
println!("{}", gpu.name);
let a = Buffer::from_slice(&gpu, &[1.0, 2.0, 3.0])?;  // upload
let b = gpu.alloc(3)?;                 // 3 floats from the pool (uninitialised)
let z = Buffer::zeros(&gpu, 3)?;       // zeroed
let v = a.to_vec()?;                   // download (synchronous)
b.copy_from(&[4.0, 5.0, 6.0])?;        // host -> device
let p = a.ptr();                       // CUdeviceptr for *_raw kernels
```

- `Gpu::alloc(floats)` hands out recycled memory from a pool (256 MB chunk); a `Buffer`
  returns its memory to the pool when dropped. Buffers written with atomics must start
  from `Buffer::zeros`.
- `gpu.module(ptx)` loads a PTX module **once** and caches it by (string address, length)
  — the PTX constants are `&'static str`, so call it per launch; `module.function("name")`
  is cached the same way (a load costs ~0.36 ms, the conv kernel itself 0.12 ms), and
  `func.launch((gx, gy, gz), (bx, by, bz), shared_bytes, &mut params)` calls
  `cuLaunchKernel` on the default stream. `params` is an array of pointers to the
  parameter values.
- `gpu.synchronize()` is only needed before timing or after a suspected fault; kernels on
  the default stream are ordered and `Buffer::to_vec()` already waits.

### `kernels` — hand-written PTX

Two flavours for most ops:

- **host wrappers** — take and return `Vec<f32>` (upload + launch + download):
  `conv2d_fwd`, `conv2d_bwd`, `conv3x3_s2`, `conv1x1`, `group_norm_fwd`, `group_norm_bwd`,
  `group_norm_silu_fwd`, `group_norm_silu_bwd`, `attention_fwd`, `attention_bwd`, `silu`,
  `silu_bwd`, `adamw_step`, `ema_update`, `gemm`, `gemm_tc`, `ddim_step`, `ddim_sample`,
  `upsample2x`, `nchw_to_bhnd`, `bhnd_to_nchw`, …
- **`*_raw` launchers** — take `CUdeviceptr`s and never copy:
  `conv3_nhwc_fwd_raw`, `conv3_nhwc_bwd_raw`, `conv3x3_s2_nhwc_*_raw`,
  `conv1x1_nhwc_*_raw`, `gn_silu_nhwc_fwd_raw`, `bias_add_nhwc_raw`, `concat_ch_nhwc_raw`,
  `slice_ch_nhwc_raw`, `upsample2x_nhwc_fwd_raw`, `attention_fwd_raw`, `adamw_step_raw`,
  `ema_update_raw`, `add_f32_raw`, `transpose_raw`, `conv3_nhwc_db_raw`, …
  The tensor-core convs are `conv3_nhwc_{fwd,dx,dw}_tc_raw`, `conv3x3_s2_nhwc_*_tc_raw`
  and `conv1x1_nhwc_*_tc_raw`.

Layout convention: **device activations are channels-last** `(n, h, wd, c)`;
index `((b*h + y)*wd + x)*c + ch`. Model weights stay in the PyTorch layout
`(cout, cin, 3, 3)` — `w[(co*cin + ci)*9 + tap]`, `tap = ky*3 + kx`. The conv forward
kernels take a **transposed** weight `(9*cin, cout)` and the tc dX kernel takes
`(9, cout, cin)`; `WeightCache` produces and caches all three layouts.

### `unet` — the model

```rust
use ffhq_diffusion_rs::unet::{self, WeightCache};

let cfg = unet::ffhq64_config();               // 64x64, base 64, 4 levels, attention at 16 and 8
let mut m = unet::random_unet(cfg, 0);         // seeded init
let w = unet::flatten_weights(&mut m);         // Vec<Vec<f32>>, the same order as UnetGrads
unet::set_weights(&mut m, &w)?;                // write weights back in
```

Forward / backward (device path, the one the trainer uses):

```rust
let mut wc = WeightCache::new();               // caches uploaded + transposed weights
let (pred, cache) = unet::forward_with_cache(&gpu, &m, &x, t, /*tc*/ true, &mut wc)?;
let grads = unet::backward(&gpu, &m, &cache, &d_pred, true, &mut wc)?;
let flat = grads.flatten();                    // Vec<Vec<f32>>, same order as flatten_weights
wc.clear();                                    // after the weights change (after AdamW)
```

- `x` and `pred` are NCHW `(n, 3, 64, 64)` floats in [-1, 1]; the conversion to NHWC and
  back happens inside.
- `t: f32` is one timestep for the whole batch. For one timestep per image use
  `unet::forward_with_cache_ts(&gpu, &m, &x, &ts, tc, &mut wc)` with `ts.len() == n`
  (that is what the trainer does).
- `tc = true` runs every conv on tf32 tensor cores; `false` runs the fp32 kernels (the
  parity oracle).
- `unet::forward(&gpu, &m, &x, t, tc)` is the simple host-path forward (no cache, no
  arena) — slower, used by the parity test and by `sample`.
- `unet::load_with_io(bytes)` reads the parity blob used by `tests/milestones.rs`.
- `unet::Rng::new(seed)` is a small xorshift RNG with `.normal()` and `.below(n)`.
- Per-shape kernel choice:

```rust
let shapes = unet::conv3_shapes(&model);        // distinct (cin, cout) of the 3x3 convs
let plan = unet::autotune_conv3(&gpu, &shapes)?; // times fp32 / tc / f16 / tc-db per shape
unet::set_kernel_plan(plan);                    // consulted before the global switches
```

- `flatten_weights`, `weight_addrs`, `host_read_flags` and `refresh_host_tensors` all walk
  the model through one `walk_tensors()`; they take `&mut Unet`.

### `diffusion` — the schedule

```rust
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas, q_sample};
let betas = cosine_betas(1000, 0.008);
let ab = alphas_cumprod(&betas);          // Vec<f64>, length 1000
let xt = q_sample(x0, noise, ab[t]);      // scalar, f64
```

### `ckpt` — checkpoints

```rust
use ffhq_diffusion_rs::ckpt;
ckpt::save("runs/ffhq64/last.bin", step, &weights, &m, &v, &ema)?;
let (step, weights, m, v, ema) = ckpt::load("runs/ffhq64/last.bin")?;
```

### `data` — the dataset

```rust
use ffhq_diffusion_rs::data::Dataset;
let mut ds = Dataset::open("data/ffhq64.bin")?;
let img = ds.get(0)?;                      // CHW f32 in [-1, 1]
println!("{} images of {}x{}x{}", ds.count, ds.c, ds.h, ds.w);
```

---

## 7. A training loop in ~40 lines

```rust
use ffhq_diffusion_rs::data::Dataset;
use ffhq_diffusion_rs::diffusion::{alphas_cumprod, cosine_betas, q_sample};
use ffhq_diffusion_rs::gpu::{Gpu, Buffer};
use ffhq_diffusion_rs::kernels;
use ffhq_diffusion_rs::unet;

fn main() -> Result<(), String> {
    let gpu = Gpu::new()?;
    let cfg = unet::ffhq64_config();
    let mut m = unet::random_unet(cfg.clone(), 0);
    let mut weights = unet::flatten_weights(&mut m);
    let n_params: usize = weights.iter().map(|t| t.len()).sum();
    let mut mm: Vec<Vec<f32>> = weights.iter().map(|t| vec![0.0; t.len()]).collect();
    let mut vv: Vec<Vec<f32>> = weights.iter().map(|t| vec![0.0; t.len()]).collect();

    // device-resident optimiser state, one buffer per tensor
    let w_dev: Vec<Buffer> = weights.iter().map(|t| Buffer::from_slice(&gpu, t)).collect::<Result<_, _>>()?;
    let m_dev: Vec<Buffer> = weights.iter().map(|t| Buffer::zeros(&gpu, t.len())).collect::<Result<_, _>>()?;
    let v_dev: Vec<Buffer> = weights.iter().map(|t| Buffer::zeros(&gpu, t.len())).collect::<Result<_, _>>()?;
    let g_dev: Vec<Buffer> = weights.iter().map(|t| gpu.alloc(t.len())).collect::<Result<_, _>>()?;

    let ab = alphas_cumprod(&cosine_betas(1000, 0.008));
    let mut ds = Dataset::open("data/ffhq64.bin")?;
    let mut rng = unet::Rng::new(0);
    let mut wc = unet::WeightCache::new();

    for step in 1..=1000usize {
        let batch = 8;
        let per = 3 * 64 * 64;
        let mut x0 = Vec::with_capacity(batch * per);
        for _ in 0..batch {
            x0.extend_from_slice(&ds.get(rng.below(ds.count))?);
        }
        let ts: Vec<f32> = (0..batch).map(|_| rng.below(1000) as f32).collect();
        let noise: Vec<f32> = (0..x0.len()).map(|_| rng.normal()).collect();
        let xt: Vec<f32> = (0..x0.len())
            .map(|i| q_sample(x0[i] as f64, noise[i] as f64, ab[ts[i / per] as usize]) as f32)
            .collect();

        wc.clear();
        let (pred, cache) = unet::forward_with_cache_ts(&gpu, &m, &xt, &ts, true, &mut wc)?;
        let n_el = pred.len() as f32;
        let loss: f32 = pred.iter().zip(&noise).map(|(p, q)| (p - q) * (p - q)).sum::<f32>() / n_el;
        let d_pred: Vec<f32> = pred.iter().zip(&noise).map(|(p, q)| 2.0 * (p - q) / n_el).collect();
        let grads = unet::backward(&gpu, &m, &cache, &d_pred, true, &mut wc)?.flatten();

        for i in 0..weights.len() {
            if weights[i].is_empty() { continue; }
            g_dev[i].copy_from(&grads[i])?;
            kernels::adamw_step_raw(&gpu, w_dev[i].ptr(), g_dev[i].ptr(), m_dev[i].ptr(),
                                    v_dev[i].ptr(), weights[i].len(), 2e-4, 0.9, 0.999, 1e-8, 0.0, step)?;
        }
        for i in 0..weights.len() {
            if weights[i].is_empty() { continue; }
            weights[i] = w_dev[i].to_vec()?;
        }
        unet::set_weights(&mut m, &weights)?;
        if step % 50 == 0 { println!("step {step}  loss {loss:.4}"); }
    }
    let _ = (mm, vv, n_params);
    Ok(())
}
```

`src/bin/train.rs` is the full version (EMA shadow, warmup, checkpoints, logging, sample
grids, per-tensor zero handling for empty tensors).

---

## 8. Sampling loop

```rust
let ab = alphas_cumprod(&cosine_betas(1000, 0.008));
let steps = 50usize;
let last = (ab.len() - 1) as f64;
let seq: Vec<usize> = (0..steps)
    .map(|i| ((1.0 - i as f64 / (steps.max(2) as f64 - 1.0)) * last).round() as usize)
    .collect();

let mut rng = unet::Rng::new(0);
let mut x: Vec<f32> = (0..16 * 3 * 64 * 64).map(|_| rng.normal()).collect();  // pure noise
for i in 0..seq.len() {
    let t = seq[i];
    let eps = unet::forward(&gpu, &m, &x, t as f32, true)?;
    x = if i + 1 == seq.len() {
        let a_t = ab[t] as f32;
        x.iter().zip(&eps)
            .map(|(xv, ev)| ((xv - (1.0 - a_t).sqrt() * ev) / a_t.sqrt()).clamp(-1.0, 1.0))
            .collect()
    } else {
        kernels::ddim_step(&gpu, &x, &eps, ab[t] as f32, ab[seq[i + 1]] as f32, true)?
    };
}
// x is 16 images, NCHW, floats in [-1, 1]
```

---

## 9. Parity with PyTorch

The parity tests are the contract; the numbers they print are in `FINDINGS.md`.

- fp32 kernels are the oracle: they match the PyTorch reference to ~1e-7…1e-6.
- tf32 (tensor cores) rounds inputs to 10 mantissa bits: ~1e-3 relative on the forward and
  ~4e-3…6e-3 on gradients. The tests allow 2e-3 / 1e-2.
- The parity blobs `tests/data/unet_parity.bin` and `tests/data/train_step.bin` were
  produced by the Python reference; `unet::load_with_io` reads the first one.

```bash
cargo test --release -- --nocapture        # 11 milestones + llm + llm_model + ptx_lint + doctest
```

---

## 10. Performance notes

- The trainer keeps the weights on the device: the `WeightCache` binds each model tensor
  to its device buffer (`unet::weight_addrs` + `WeightCache::bind_addr`) and builds the
  transposed layouts there with `wt_conv3_dev` / `wt_dx3_dev` / `wt_1x1_dev`, so there is
  no per-step host<->device weight copy (it was ~112 MB per step). Sub-slices (the
  attention q/k/v projections are slices of one `qkv_w`) resolve to the bound buffer plus
  an offset.
- The time embedding MLP is still computed on the host, so those 40 tensors
  (`unet::host_read_flags`) are refreshed each step (~4 MB instead of 56 MB) with
  `unet::refresh_host_tensors`. The per-resblock time projection moved to the device
  (`time_proj_forward` = gemm; backward = two gemms + `colsum_rows`), which removed 18
  host loops and 18 device-to-host syncs per backward; `tp_w` / `tp_b` stay in the
  host-refresh list because the bias add reads `tp_b` on the host. Everything else
  host-side is only refreshed when a checkpoint or a sample is written. Winograd still
  needs host weights and keeps the old sync path (`--wino`).
- Gradients are captured on the device too: `unet::backward_into(gpu, m, cache, d_out,
  tc, wc, &GradSink { bufs: &g_dev })` copies each finished gradient buffer into its
  device slot with `Buffer::copy_to` (`cuMemcpyDtoD`) instead of downloading it, so the
  trainer no longer moves ~112 MB of gradients per step. Only the host-computed
  gradients (the same 40 tensors) are uploaded. `unet::backward` keeps the old
  host-gradient behaviour for the tests.

- Tensor cores are the default (`--no-tc` for fp32). The convs are implicit GEMM on
  channels-last tensors, 32-pixel flattened tiles, 32-channel k-chunks (4 `mma` per
  `bar.sync`), shared tiles with a 36-float stride (conflict-free for the 8 rows x 4
  columns an mma fragment reads).
- The conv forward kernel is 56 registers -> 9 blocks/SM -> 75 % occupancy (it was 96
  registers, 5 blocks, 41.7 %); `diag_occupancy` prints the live numbers. The packed
  per-pixel coordinates (x0 and y0 in one word, `base = rowbase + x0`) and the epilogue
  pointer loads bought that.
- Every PTX module is loaded once per process (`gpu.module` caches), and the bench
  synchronises (`bench_sync`) so the kernel-only lines are real kernel time.
- Winograd F(2x2, 3x3) forward is available for the stride-1 3x3 convs and is **opt-in**:
  `--wino` (fused input transform) or `--wino2` (two-pass) on the trainer, or the
  `FFHQ_WINO` env var (`"1"` fused, `"2"` two-pass) as a fallback. The startup line prints
  `tc=... wino=fused|two-pass|off`. The weights are transformed once (G g G^T, cached in
  `WeightCache`), the input transform (B^T d B) is **fused into the GEMM's A-tile load**
  (each transform point is a 4-term combination of the 4x4 patch, so V is never
  materialised), all 16 point-wise products run in one `wino_gemm_fused` launch
  (blockIdx.z = the transform point), and the output transform (A^T M A) runs as a small
  kernel. The older two-pass variant (`wino_in` + `wino_gemm`) is still in the crate and
  benched as `WINO` next to the fused `WINO-F` line.
  The backward is still the direct tc conv. The numerics differ slightly (tf32 inside a
  Winograd transform), so it is off by default and the parity tests run the direct path.
- Weights are uploaded once per weight change (`WeightCache`, cleared after AdamW).
- `gpu.alloc` recycles buffers from a pool; the UNet forward/backward keeps its
  activations on device.
- Bench (`--ignored`): `bench_ops` (per-op), `bench_unet_64` (whole UNet, n=1),
  `diag_occupancy` (regs / shared / blocks per SM) and `diag_f16`.
  GPU clocks drift between runs, so compare ratios inside one run.
- The weight-gradient (dW) kernels are split over the pixel loop
  (`conv3_nhwc_dw_tc_split`, `gemm_tc_split`): the plain kernels loop over every pixel in
  one block (36 blocks for the 3x3 dW, 4 for the 1x1 on 14 SMs), the split ones launch
  `nsplit = ceil(128 / base_blocks)` blocks and accumulate with atomics. In-process A/B
  (`bench_dw_split`): 1.53x for the 3x3, 2.99x for the 1x1. The bias gradient is fused
  into the split dW kernel, so the separate `conv3_nhwc_db_raw` launch is gone when the
  split path is used (the `db` buffers are zero-initialised).
- `llmtrain` runs one batched forward/backward over the whole batch (`batch * seq` rows,
  `batch * heads` attention blocks) instead of one pass per sequence; the JEPA term stays
  per sequence (its target must not cross a sequence boundary).
- `llmtrain` keeps weights, gradients and the AdamW moments on the device: per step only
  two floats come back (the global gradient norm and the loss); the host `flat` copy is
  refreshed only for a checkpoint or a sample.
- `FFHQ_PROFILE=1` times 58 call sites (`src/prof.rs`) and prints a sorted table at the
  end of a training run. Every timed op is followed by a sync (~0.44 ms), so the profiled
  step time is ~220 ms longer than the real one: compare shares, not totals.
- LLM trainer: 347 ms/step at `--size large` batch 8 after the device-resident work
  (753 before), 54.8 ms at batch 1 (514 before); fixed cost 13 ms, per-sequence 41.8 ms.
- Current numbers: ~311 ms/step at batch 8 (fwd ~65, bwd ~200, opt 1.4, sync 9), though
  runs drift 30-50 % with GPU clocks; conv3 kernel-only 0.12 ms; see `FINDINGS.md` §6 for
  the full table and the per-op profile.

---

## 11. Troubleshooting

| message | cause / fix |
| --- | --- |
| `SKIP m6: no CUDA driver here (...)` | no `nvcuda.dll` / `libcuda.so.1` on the machine; GPU tests skip, CPU tests still run |
| `cuModuleLoadDataEx failed (code 218)` | PTX rejected by the JIT — the message includes the ptxas line; check `.reg` declarations cover the highest index used and that the target is sm_75+ |
| `cuModuleLoadDataEx failed (code 200) Can't load this binary kind` | the module has no `.version` / `.target` / `.address_size` header; `tests/ptx_lint.rs` checks every `ptx/*.ptx` for this |
| `Modifier '.satfinite' on 'cvt.f16.f32' requires PTX ISA .version 8.1` | the f16 kernels need `.version 8.1` (the rest are 8.0) |
| `cuLaunchKernel failed: invalid argument (code 1)` | block size larger than the kernel's `.maxntid`, or a zero grid dimension |
| `illegal memory access (code 700)` | an out-of-bounds index in a kernel; the context is dead afterwards, rerun |
| `cuMemAlloc failed` | pool exhausted (or the context already faulted); free buffers or raise the pool size in `gpu.rs` |
| stale results after `git pull` | `cargo clean` — extracted files can keep old mtimes and cargo reuses old binaries |
| `not an FFHQ64 binary` | repack the dataset with `tools/export_bin.py` |
| `error: copy_from: buffer holds N floats, got 0` | a device-computed gradient reached the host-grad upload with an empty vector; the trainer now uploads only when `grads[i].len() == weights[i].len()` |
| loss stuck near 1.69, `corr ≈ 0`, weights barely moving | the constant-output collapse: check the RNG (`next_u32` must return 32 bits, `normal()` variance 1) and that the weight init scales with fan_in |

---

## 11b. LLM building blocks (`src/llm.rs`)

The same zero-dependency GPU layer also carries the ops an LLM needs, each a hand-written
PTX kernel plus a host wrapper that takes and returns `Vec<f32>`:

| function | what it does |
| --- | --- |
| `llm::rmsnorm_fwd(gpu, x, w, rows, d, eps)` -> `(y, rstd)` | row-wise RMSNorm (Llama-style, no mean subtraction) |
| `llm::rmsnorm_bwd(gpu, x, w, dy, rstd, rows, d)` -> `(dx, dw)` | its backward (dw accumulates with atomics) |
| `llm::rope_fwd(gpu, x, cos, sin, rows, d)` | rotary position embedding, rotate-half layout |
| `llm::rope_bwd(gpu, dy, cos, sin, rows, d)` | the transpose rotation |
| `llm::rope_tables(positions, d, base)` -> `(cos, sin)` | builds the cos/sin tables for RoPE |
| `llm::swiglu_fwd(gpu, gate, up)` -> `y` | gated MLP: `silu(gate) * up` |
| `llm::swiglu_bwd(gpu, gate, up, dy)` -> `(dgate, dup)` | its backward |
| `llm::softmax_rows(gpu, x, rows, d)` -> `y` | row-wise softmax (attention rows, sampling) |
| `llm::cross_entropy(gpu, logits, targets, rows, v)` -> `(loss, dlogits)` | fused log-softmax + NLL, mean loss and `(softmax - onehot)/rows` |
| `llm::argmax_rows(logits, rows, d)` -> `Vec<u32>` | greedy token per row (host-side) |

All shapes are row-major `[rows, d]`; for RoPE `rows = tokens * heads`. Tests live in
`tests/llm.rs` (`cargo test --release --test llm -- --nocapture`), each kernel checked
against a CPU reference written in the test.

## 11c. Tiny LLM (`src/llm_model.rs`, `src/bin/llmtrain.rs`)

A decoder-only Llama-style model (RMSNorm, RoPE, causal attention, SwiGLU, tied
embeddings) built from the kernels in `src/llm.rs` and `kernels::gemm_tc`.

```
LlmConfig::tiny()   vocab 256, d_model 192, 4 layers, 6 heads (hd 32), d_ff 512, seq 128   ~1.8 M params
LlmConfig::small()  vocab 256, d_model 256, 6 layers, 8 heads (hd 32), d_ff 768, seq 128   ~5.2 M params
LlmConfig::medium() vocab 256, d_model 384, 6 layers, 6 heads (hd 64), d_ff 1536, seq 128  ~14.3 M params
LlmConfig::large()  vocab 256, d_model 512, 8 layers, 8 heads (hd 64), d_ff 2048, seq 128  ~33.7 M params
LlmConfig::xl()     vocab 256, d_model 768, 12 layers, 12 heads (hd 64), d_ff 3072, seq 128 ~113.5 M params
```

Pick one with `--size tiny|small|medium|large|xl` on `llmtrain` (the explicit `--layers` /
`--d-model` / `--heads` / `--d-ff` flags override the preset when they come after it);
`llmsample` reads the config from the checkpoint. Device memory (weights + gradients +
one sequence's activations) and cost per step at batch 8:

| size | params | device memory | GFLOP/step |
| --- | --- | --- | --- |
| tiny | 1.82 M | ~24 MB | 11 |
| small | 5.18 M | ~61 MB | 32 |
| medium | 14.3 M | ~144 MB | 88 |
| large | 33.7 M | ~323 MB | 207 |
| xl | 113.5 M | ~1.0 GB | 697 |

`xl` also wants ~1.8 GB of host RAM (flat parameter + AdamW moments + gradient vector) and
runs at ~3.5 s/step; `large` needs ~540 MB of host RAM and ~1.1 s/step.

All four fit a 4 GB card; `large` also needs ~540 MB of host RAM for the flat parameter,
AdamW moments and gradient vectors.

Model and training API:

| call | what it does |
| --- | --- |
| `LlmWeights::init(&cfg, seed)` | random init (embed, per-layer norms + q/k/v/o + gate/up/down, final norm) |
| `forward(gpu, cfg, w, tokens, targets)` -> `ForwardOut { loss, logits, cache }` | one sequence: embed -> layers -> final norm -> lm head -> cross-entropy |
| `backward(gpu, cfg, w, cache, targets)` -> `Vec<f32>` | gradients, flat, same order as `w.to_flat(&cfg)` |
| `adamw_step(params, grads, m, v, step, lr, b1, b2, eps, wd)` | one AdamW update |
| `w.to_flat(&cfg)` / `LlmWeights::from_flat(&cfg, &flat)` | checkpoint <-> weights |
| `LlmDev::upload(gpu, cfg, w)` | device copy of the weights (uploaded once per step) |
| `forward_dev(gpu, cfg, dev, tokens, targets)` -> `(loss, DevCache)` | the device-resident forward: activations stay in device buffers, one small download (the per-row losses) per sequence |
| `backward_dev(gpu, cfg, dev, cache, &mut grads)` | device-resident backward; `LlmDevGrads` accumulates across the batch |
| `LlmDevGrads::zeros(gpu, cfg)` / `.download()` | zero the device gradient buffers / one download per step, in `to_flat` order |

### JEPA side loss (experimental)

`--jepa-lambda F` turns on a second loss next to next-byte cross-entropy: a two-layer
predictor MLP maps the hidden state at position `t` (`cache.hf`, the post-final-RMSNorm
state) to a guess of the hidden state at `t + horizon`, scored with
`1 - cos(pred, sg(target))` (stop-gradient target, so only the `h_t` side moves).

```
loss = CE(next byte) + lambda * mean_t (1 - cos(P(h_t), sg(h_{t + horizon})))
```

- the term runs **on the device** (`jepa::jepa_term_dev`): `h` is `cache.hf` (a device
  buffer — never downloaded), the predictor forward is two `gemm_tc` calls plus `silu_fwd`
  and `bias_add_nhwc`, the loss is the `ptx/cosine_rows.ptx` kernel, and the gradient comes
  back as a `[t, d]` device buffer that is added to `d_hf` inside `backward_dev_with`.
  Only the loss (one float) and the predictor gradients (once per step) are downloaded
- the predictor has its own flat parameters, AdamW state (`m`, `v`) and file
  `<out>/jepa.bin` (`JEPA2` + d + hidden + n + weights + m + v), saved with the checkpoint
  and resumed with `--resume` (a missing file only warns, and starts a fresh predictor)
- the log line gains `  j 0.8123` (mean JEPA loss) when the term is on
- log `jepa::baseline_cosine` and `jepa::collapse_stats` on a sample of hidden states
  before trusting it: a baseline near 0.95 means the head has nothing to learn, and a
  falling per-dim std means the encoder collapsed

`llmtrain` uses the device-resident path (`forward_dev` / `backward_dev`): the host path
above uploads and downloads around every op (~330 ops per sequence, each with a
device-to-host sync), which is what made the LLM step take ~1 s. The host path is kept
for the parity tests (`device_path_matches_host` compares loss and gradients).

Dataset (byte-level tokens, vocab 256):

```bash
python tools/fetch_text.py --mb 200            # writes data/text.bin (TinyStories)
python tools/fetch_text.py --mb 1800           # the whole file: 1.92 GB (1835 MB) is the max
python tools/fetch_text.py --mb 4000 --url https://.../a.txt --url https://.../b.txt
```

`--url` may be repeated: the first source resumes from the current file size, the others
are appended from their start, so a corpus can be grown past 1.92 GB.

`fetch_text.py` streams `TinyStories-train.txt` (1,924,281,556 bytes = 1835 MB) with a
`Range: bytes=<size>-` header, so re-running with a larger `--mb` **appends** to the
existing `data/text.bin` instead of starting over. The trainer reads windows with
`seek`, not the whole file, so a 1.8 GB corpus costs no RAM; the last 2 % (at least
64 KB) is held out for validation. At seq 128 / batch 8 one epoch over 1.8 GB is
~14 M steps, so the dataset stops being the limit long before that.

Train:

```bash
cargo run --release --bin llmtrain -- --data data/text.bin --out runs/llm \
    --steps 2000 --batch 8 --seq 128 --lr 3e-4 --log-every 20
# bigger model: --size small | medium | large
# JEPA side loss: --jepa-lambda 0.1 [--jepa-horizon 8] [--jepa-hidden 256]
# resume: add --resume ; checkpoints: runs/llm/last.bin
# smaller model: --layers 2 --d-model 96 --heads 4 --d-ff 256
```

Sampling (KV-cached, greedy at `--temp 0`):

```bash
cargo run --release --bin llmsample -- --ckpt runs/llm/last.bin \
    --prompt "Once upon a time" --tokens 200 --temp 0.8 --top-k 40
```

Training details:

| flag | default | what it does |
| --- | --- | --- |
| `--warmup N` | 100 | linear LR warmup, then cosine decay to 5% of the base LR |
| `--val-every N` | 100 | held-out loss (last 2% of the corpus) and perplexity |
| `--sample-every N` | 0 (off) | print a 60-token sample from a fixed prompt during training |
| `--save-every N` | 200 | checkpoint to `<out>/last.bin` |

Gradients are clipped to global norm 1.0 before the AdamW step. The checkpoint
(`LLMCKPT3`) stores the model config (vocab, d_model, layers, heads, d_ff, seq), the step,
the schedule it was run with (total steps, warmup, lr), the sampler RNG state, and the
weights plus both AdamW moments `m` and `v` — so `--resume` continues exactly where it
stopped (`LLMCKPT2`, weights only, is still read, with the moments zero). It is written
to `last.bin.tmp` and renamed. `--resume` is strict: a missing checkpoint, a different
model shape or a different parameter count is an error (a changed `--steps`, `--warmup`
or `--lr` only prints a warning, because the LR schedule will differ).

`tests/llm_model.rs` runs a tiny config forward/backward and 25 AdamW steps on a fixed
batch, asserting the loss goes down.

### BPE tokens (vocab > 256)

The default corpus is byte-level (`data/text.bin`, one byte per token, vocab 256). For a
subword vocabulary, `tools/bpe.py` learns the merges and tokenizes the corpus:

```
cargo run --release --bin bpetool -- train  --text data/TinyStories-train.txt --out data/bpe --vocab 4096 --mb 40
cargo run --release --bin bpetool -- encode --text data/TinyStories-train.txt --bpe data/bpe --out data/tokens.u32 --jobs 8
cargo run --release --bin llmtrain -- --data ./data/tokens.u32 --out runs/llm_bpe --size large ^
  --vocab 4096 --bpe data/bpe --steps 20000 --batch 8 --seq 128 --lr 3e-4
cargo run --release --bin llmsample -- --ckpt runs/llm_bpe/last.bin --bpe data/bpe --prompt "Once upon a time"
```

`bpetool` is the Rust implementation (src/bpe.rs); `tools/bpe.py` is the Python one with
the same commands and the same file formats (`BPEV1` / `BPEM1`), kept as a reference —
either tool's vocabulary works with the other's token file.

- `--vocab N` sets the model's vocabulary; **N > 256 means the data file is a u32 token
  file** (4 bytes per token), otherwise it is the byte file.
- `--bpe DIR` (optional) loads `vocab.bin` / `merges.bin` for the sample prompt and the
  printed sample; `llmsample --bpe DIR` encodes the prompt and decodes the output.
- `encode` splits the file at newlines into 4 MB ranges and encodes them in a process pool
  (`--jobs N`, default all cores; the output is byte-identical to `--jobs 1`). `train`
  keeps the pair counts incrementally (a merge only touches the words that contain the
  pair) — 8x faster than the recount-every-word loop on a 2 MB sample.
- `vocab.bin`: `BPEV1`, u32 n, then n x (u32 len + bytes); `merges.bin`: `BPEM1`, u32 n,
  then n x (u32 a, u32 b) — merge i makes token `256 + i`. Ids 0..255 are the bytes.
- With a 4096-token vocabulary a 128-token window covers ~4x more text than 128 bytes, and
  the embedding grows to vocab x d (large: 4096 x 512 = 2.1 M params, +6 %); the lm-head
  gemm grows 16x in FLOPs (~4 % of a step). The val loss is then per token, not per byte.


## 11d. Progress bar (`src/progress.rs`)

A zero-dependency tqdm-style bar on stderr, used by `train`, `sample`, `llmtrain` and
`llmsample`:

```rust
use ffhq_diffusion_rs::progress::Progress;

let mut bar = Progress::new(steps, "train").with_unit("steps");
for s in 0..steps {
    bar.set_postfix(&format!("loss {:.4}", loss));
    bar.inc(1);
}
bar.println("a message above the bar");   // does not smear the line
bar.finish();
```

| call | what it does |
| --- | --- |
| `Progress::new(total, label)` | bar over `total` items; draws `label [####----] 42% 12/30 it 1.2/s ETA 00:14` |
| `Progress::hidden(total, label)` | same API, draws nothing |
| `.with_unit("steps")` | unit name after the counts |
| `.set_postfix("loss 0.04")` | text on the right of the bar |
| `.inc(n)` / `.set(pos)` / `.pos()` | advance / set / read the position |
| `.println(msg)` | print a message above the bar |
| `.finish()` | draw the final state and end the line (also done on drop) |

`fmt_secs(secs)` and `fmt_bytes(bytes)` format durations and sizes. The bar disables
itself when stderr is not a terminal or `NO_PROGRESS` is set in the environment.

## 12. File map

| file | what is in it |
| --- | --- |
| `src/gpu.rs` | re-export shim for `src/backend/cuda/`: driver bindings, `Gpu`, `Buffer`, `Module`, `Function`, allocation pool |
| `src/backend/` | typed backend error, immutable `KernelPlan`, capability queries, kernel registry (`cuda/` holds the only `unsafe`) |
| `src/kernels/` | host wrappers and `*_raw` launchers for the kernels in `ptx/`, one module per kernel family; `ptx.rs` is the single include site |
| `src/unet.rs` | UNet config/weights, forward/backward (device arena), `WeightCache`, RNG |
| `src/diffusion.rs` | cosine schedule, `q_sample` |
| `src/data.rs` | FFHQ64 binary dataset reader |
| `src/ckpt.rs` | checkpoint format |
| `ptx/` | one `.ptx` file per kernel (97 files, 101 entries), loaded with `include_str!` from `src/kernels/ptx.rs` only (F11); the registry in `src/backend/registry.rs` names every entry |
| `src/progress.rs` | zero-dependency tqdm-style progress bar (`Progress`, `fmt_secs`, `fmt_bytes`) |
| `src/cli.rs` | shared argument scanner for the five binaries (`Scanner`, `usize_arg`/`u64_arg`/`f32_arg`) |
| `src/jepa/` | JEPA side loss for the LLM: `predictor.rs` (two-layer MLP `h_t -> h_{t+horizon}`), `loss.rs` (cosine loss + gradient, `baseline_cosine`, `collapse_stats`), `device.rs` (the same on the GPU: `JepaDev`, `JepaDevGrads`, `jepa_term_dev`), `mod.rs` (`JepaConfig`, `jepa_term`) |
| `src/prof.rs` | optional per-op profile (`FFHQ_PROFILE=1`): conv / norm / attention / layout kernels |
| `src/llm.rs` | LLM ops: RMSNorm, RoPE, SwiGLU, softmax rows, fused cross-entropy, causal mask, softmax bwd, embedding gather/scatter |
| `src/llm_model.rs` | tiny decoder-only LLM: config, weights, forward, backward, AdamW, checkpoints (`LLMCKPT3`) |
| `src/k2/` | k2 (MicroMind): `graph.rs` (BFS oracle + reachability generator + split specs + adversarial holdouts), `data.rs` (node encoding + `K2D1` dataset file), `model.rs` (CLN-0, looped, deep), `cost.rs` (inference MACs + matched-triple search), `audit.rs` (split audit, exact isomorphism, leakage, shortcut baseline), `manifest.rs` + `json.rs` + `sha256.rs` (experiment manifest) |
| `src/bin/k2.rs` | `k2 gen`, `stats`, `cost`, `match`, `train`, `audit`, `eval`, `manifest` |
| `tools/k2_stats.py` | k2 confirmatory statistics: paired differences, hierarchical bootstrap, decision rule |
| `src/bpe.rs` | byte-level BPE: pre-tokenize, train, encode/decode, `vocab.bin`/`merges.bin` |
| `src/bin/bpetool.rs` | BPE trainer and tokenizer (`train`, `encode`, `--jobs` threads) |
| `src/bin/llmtrain.rs` | LLM trainer (byte-level tokens, warmup+cosine LR, grad clip, validation, checkpoints) |
| `src/bin/llmsample.rs` | KV-cached text generation from a checkpoint |
| `tools/fetch_text.py` | downloads ~200 MB of text (TinyStories) into `data/text.bin` |
| `src/bin/train.rs` | the trainer |
| `src/bin/sample.rs` | DDIM sampling from a checkpoint |
| `tests/{conv,norm,attn,optim,sampler,unet,milestones}.rs` | the 11 milestone tests, split per topic; shared helpers in `tests/common/mod.rs` |
| `tests/bench.rs` | `#[ignore]`d timing harness + `diag_occupancy` / `diag_f16` / `diag_shapes` / `bench_sample` / `bench_dw_split` |
| `tests/device_train.rs` | the trainer's own path (device-bound weights, GradSink, fused AdamW) vs the host reference |
| `tests/llm.rs` | 5 LLM kernel parity tests |
| `tests/llm_model.rs` | 10 tiny-LLM tests: host/device parity, finite differences, device AdamW, batched pass, JEPA, checkpoint round-trip |
| `tests/bpe.rs` | pre-tokenization, train/encode/decode round-trip, save/load |
| `tests/ptx_lint.rs` | static checks on every `ptx/*.ptx` (header, entry, `.maxntid`, labels, register bounds) |
| `AUDIT.md` | the architecture/performance audit and its ranked roadmap |
| `tools/export_bin.py` | image folder → `ffhq64.bin` (thread pool, `--jobs`) |
| `README.md` | project overview, layout, performance |
| `FINDINGS.md` | confirmed numbers, PTX rules, bug root causes |
