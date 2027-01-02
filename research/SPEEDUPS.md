# R2 speed-ups (byte-identical)

Branch `r2-14`. Nothing about a benchmark, a split or a model changed: every change below
keeps the generated manifests and the digests exactly as they were.

| change | file | why it is byte-identical |
| --- | --- | --- |
| the manifest generators evaluate the exact oracle of a batch of candidates on several threads, then accept them **in the original order** | `src/r2/par.rs`, `src/r2/expr_d_gen.rs` (`build_split`), `src/r2/proof_gen.rs` (`build_split`, `probe_seq`) | the oracle is a pure function of the candidate; the rng draws, the `used` de-duplication and the acceptance order are the same as the sequential loop |
| a state whose affine difference has no term in the solved variable is unsolvable (`0 = c`) or underdetermined (`0 = 0`), so `algebra_reference` returns `None` without running the 7–10 s oracle | `src/r2/ics.rs` (`algebra_reference`) | the oracle returns `None` for those states too (no sound rewrite reaches `x = const`) |
| a speed test binary | `src/bin/r2_speed.rs` | — |

The worker count is the machine's parallelism (at most 8) and can be forced with
`R2_THREADS` or the first argument: `cargo run --release --bin r2_speed -- 1` runs the old
sequential path.

## What was verified here

The sandbox has **one core**, so the parallel path falls back to one worker there and no
speed-up can be measured in it. Correctness was checked instead: the eight R2-04 proof
manifest split digests produced after the change are identical to the ones produced
before it, and the R2-12/R2-13/R2-14/ics/transfer digests frozen in the `results.json`
files are checked by `r2_speed`.

## What to run

```
cargo run --release --bin r2_speed            # all cores
cargo run --release --bin r2_speed -- 1       # one worker (the old path)
```

Each line is `ok` or `MISMATCH`; the two runs must print the same digests and the second
should be faster on the manifest stages.
