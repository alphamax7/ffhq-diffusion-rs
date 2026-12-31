# K2 training-run report template

One file per run (one architecture, one seed). Copy this template, fill it from the
command output, and keep the raw terminal text.

```text
Run id:
Cycle: 9
Repository: alphamax7/ffhq-diffusion-rs
Branch:
Commit tested (full SHA):
Manifest: k2/EXPERIMENT_MANIFEST.json (schema 1, cycle 9)
Model family: cln0 | looped | deep
Seed:

Exact command (must include --no-test):
  cargo run --release --bin k2 -- train --data k2data --out runs/<name> --model <family> --seed <N> ...

Configuration (from the manifest candidate):
  d, heads, cycles|layers, ff, k, enc_hops:
  parameter count printed by the run:
  dense-equivalent MACs per example:
  nominal FLOPs per example:

Data:
  data directory:
  generation command and seed:
  train / val / test sample counts:
  split hashes (from k2 audit):
  slot-map RNG seed: seed ^ 0x5eed
  data-order RNG seed: seed ^ 0x9e3779b97f4a7c15

Environment:
  machine / GPU:
  Rust version:
  Cargo version:

Training curve (copy the printed eval lines):
  step, loss, train acc, val acc, seconds

Selected checkpoint: step ____, val accuracy ____ (rule: final step — no
validation-based selection is implemented yet)
Training compute: wall-clock ____ s, examples seen ____
Test split evaluated: NO (--no-test)

Raw output:
<terminal output here>

Failures / non-finite loss / early stop / anything unexpected:
```

Do not include secrets, access tokens or private credentials.
