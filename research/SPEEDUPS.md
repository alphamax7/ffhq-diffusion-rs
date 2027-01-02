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

## Second round (commit after `b08c931`)

| change | file | why it is byte-identical |
| --- | --- | --- |
| FNV-1a hasher for the exact-search maps (the algebra oracle's `dist`/`rem`/reverse edges, the blocks-world BFS maps, the proof oracle memo, the algorithm oracle index and CSP memo) | `src/r2/fast.rs` (new), `expr_d.rs`, `plan.rs`, `proof.rs`, `alg.rs` | a hash map's hasher changes only the *iteration* order; no R2 oracle returns anything that depends on it (the two places that iterate a map compute distances, and the blocks-world BFS sorts its result before returning) |
| the two policy networks score a candidate without allocating its hidden vector (`forward_score` / `forward_into`, a stack array), and the training step reuses one scratch buffer instead of allocating a hidden matrix and three gradient vectors per sample | `src/r2/transfer.rs`, `src/r2/ics_learn.rs` | the arithmetic and its order are unchanged, so the floats are bit-identical; `Scratch` is zeroed and resized exactly where the old code allocated fresh vectors |
| `r2_speed` also times the R2-14 sequential training | `src/bin/r2_speed.rs` | — |

**These were not run in the sandbox** (it has one core and the instruction was not to run
tests there). `cargo build --release --bins` compiles cleanly. The digests printed by
`r2_speed` are the check: run it and every line must still be `ok`.

## Reverted: the FNV-1a hasher (round 2)

The host run after round 2 showed the **algebra manifest hanging** with one worker
(`r2_speed -- 1 algebra`) and the **proof manifest at 90.7 s with 8 workers**, against
30 s for the same proof stage on one sandbox core before round 2. The only round-2 change
that touches the oracle's hot maps is the FNV-1a hasher: `HashMap` uses the low bits of
the hash for the bucket index, and FNV-1a does not avalanche them, so the oracle's
`HashMap<StateD, usize>` and `HashMap<(Seq, usize), bool>` degrade towards linear
buckets. The hasher is reverted (back to the standard `HashMap`); the round-2 changes that
only remove allocations (the two policy networks) are kept.

Lesson recorded: a hasher is not a free change on a map whose keys are structured trees;
it has to be measured, not assumed.

## Progress bars (r2_speed)

Every stage of `r2_speed` now runs under the crate's tqdm-style `Progress` bar
(`src/progress.rs`): the manifest generators bump `r2::par::progress_add(1)` for each
accepted instance, and a small poller thread redraws the bar about eight times a second;
stages that do not count their items fill the bar when they return. `NO_PROGRESS=1` or a
non-terminal stderr disables the drawing, as everywhere else in the crate.

## Third round: the algebra oracle no longer re-expands the ball

`expr_d::oracle` ran the breadth-first search and then `remaining_distances` walked the
whole ball a **second time**, recomputing `candidates` and `apply` for every state with
depth < opt. The search now records the edges it traverses (state index → successor
index, as a flat `Vec<(u32, u32)>`), and the reverse breadth-first search walks those
edges instead: one candidate pass per state instead of two. The reverse adjacency is a
compressed row structure (offset array + one `u32` per edge), so the per-state `Vec`
allocations are gone too.

`opt`, `dist` and `rem` are unchanged; `tests/r2_oracle_equiv.rs` keeps the previous
algorithm as a reference and checks the two agree exactly (hand-checked cases plus random
states), and the manifest digests in `r2_speed` are the end-to-end check.

Also added: the progress bar shows the split being filled (`par::progress_set_stage`).
