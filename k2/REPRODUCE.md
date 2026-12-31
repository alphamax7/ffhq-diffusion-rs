# K2 — reproduction instructions (Cycle 010, final)

Everything below runs on the user's Windows machine with a Rust toolchain. The
implementation commit and the instruction commit are recorded in `LOOP.md`.

- Cycle 010 instruction: `unknown-xenon-star/ai_research` at `7a555fe`
- FFHQ implementation: `main`, the Cycle 010 commit (see `git log -1`)
- Manifest: `k2/CYCLE010_MANIFEST.json` (schema 2), hash in `k2/CYCLE010_MANIFEST.sha256`
- Protocol: `k2/PROTOCOL.md`

## 0. Tests (raw output is the authoritative Rust evidence)

```bash
cargo test --release --test k2 --test k2_model --test k2_cost --test k2_audit --test k2_manifest --test k2_final -- --nocapture
cargo run --release --bin k2 -- manifest --validate k2/CYCLE010_MANIFEST.json
cargo test --release -- --nocapture
```

The full suite still fails `tests/bpe.rs::train_encode_decode_roundtrip` (vocabulary 272
vs 300): a pre-existing, unrelated BPE failure, disclosed separately and not touched.

## 1. Data and audit (Gate A)

```bash
cargo run --release --bin k2 -- gen --out k2data --seed 1
cargo run --release --bin k2 -- audit --data k2data --seed 1 --regen --out k2/audit_report.json --commit <FFHQ_SHA>
```

`gen` writes the six primary splits (`train`, `val`, `test`, `val_len`, `test_len`,
`stress`) and then the four adversarial slices (`adv_cycles`, `adv_branch`,
`adv_highdeg`, `adv_degmatch`). The primary RNG stream is unchanged from Cycle 009.

Gate A passes when the audit reports: 0 label mismatches, 0 distance mismatches, 0
degree-mismatched pairs, 0 unpaired samples, 0 cross-split duplicates, 0 mismatches in
the regeneration check, every 1-WL relabel candidate decided exactly
(`relabel_candidates`), and every adversarial positive carrying its property.

## 2. Freeze (Gate B)

```bash
cargo run --release --bin k2 -- manifest --final --fill k2/audit_report.json --out k2/CYCLE010_MANIFEST.json --hash
```

This fills `measured.dataset_seed`, `measured.split_hashes_fnv1a64`,
`measured.adversarial_hashes_fnv1a64` and `measured.audit_report_sha256` from the audit
report and prints the manifest SHA-256. Nothing else is written: unmeasured fields stay
`null`.

## 3. Training (5 seeds × 3 families, test access off)

```bash
for S in 1 2 3 4 5; do
  cargo run --release --bin k2 -- train --data k2data --out runs/cln0_s$S  --model cln0   --d 16 --k 8 --heads 2 --cycles 14 --ff 32 --hops 2 --steps 2000 --batch 32 --lr 0.001 --seed $S --no-test
  cargo run --release --bin k2 -- train --data k2data --out runs/looped_s$S --model looped --d 16 --heads 2 --cycles 7 --ff 32 --hops 2 --steps 2000 --batch 32 --lr 0.001 --seed $S --no-test
  cargo run --release --bin k2 -- train --data k2data --out runs/deep_s$S  --model deep  --d 16 --heads 2 --layers 7 --ff 32 --hops 2 --steps 2000 --batch 32 --lr 0.001 --seed $S --no-test
done
```

Each run selects its checkpoint by validation accuracy (earliest step on ties) and
prints `selected checkpoint: step N (val acc ...)`. Keep the logs and the `*.bin`
checkpoints; they are not committed.

## 4. Frozen evaluation (once per selected checkpoint)

```bash
for S in 1 2 3 4 5; do
  for F in cln0 looped deep; do
    cargo run --release --bin k2 -- eval --data k2data --ckpt runs/${F}_s$S/${F}.bin --split test     --out runs/pred/${F}_seed${S}_test.json     --seed $S --allow-test
    cargo run --release --bin k2 -- eval --data k2data --ckpt runs/${F}_s$S/${F}.bin --split val_len  --out runs/pred/${F}_seed${S}_val_len.json  --seed $S --allow-test
    cargo run --release --bin k2 -- eval --data k2data --ckpt runs/${F}_s$S/${F}.bin --split test_len --out runs/pred/${F}_seed${S}_test_len.json --seed $S --allow-test
    cargo run --release --bin k2 -- eval --data k2data --ckpt runs/${F}_s$S/${F}.bin --split stress   --out runs/pred/${F}_seed${S}_stress.json   --seed $S --allow-test
    for A in adv_cycles adv_branch adv_highdeg adv_degmatch; do
      cargo run --release --bin k2 -- eval --data k2data --ckpt runs/${F}_s$S/${F}.bin --split $A --out runs/pred/${F}_seed${S}_${A}.json --seed $S --allow-test
    done
  done
done
```

`k2 eval` refuses every held-out split (anything except `train` and `val`) without
`--allow-test`. The primary endpoint is `test`; `val_len`, `test_len`, `stress` and the
four `adv_*` slices are secondary.

## 5. Statistics

```bash
python tools/k2_stats.py --pred-dir runs/pred --split test --out k2/stats_report.json
```

Reads `<family>_seed<N>_test.json`, pairs CLN-0 with each baseline on identical seeds
and examples, and applies the pre-registered rule with a 10,000-replicate hierarchical
bootstrap (seeds as clusters, then examples within the drawn seed; RNG seed
`0x5eed0101`).

## 6. Outcome

Fill `k2/CYCLE010_REPORT.md` with the evidence, set `outcome` in the manifest to `"A"`
(completed experiment) or `"B"` (inconclusive closeout), and report back. Cycle 010 is
the final cycle; no Cycle 011 is planned.
