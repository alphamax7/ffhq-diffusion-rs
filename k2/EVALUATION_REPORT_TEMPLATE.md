# K2 evaluation report template

One file per evaluation of a frozen checkpoint set. Copy this template, fill it from the
command output, and keep the raw terminal text and the prediction artifacts.

```text
Cycle: 9
Repository: alphamax7/ffhq-diffusion-rs
Branch:
Commit tested (full SHA):
Manifest: k2/EXPERIMENT_MANIFEST.json (schema 1, cycle 9)
Protocol: k2/PROTOCOL.md
Audit report: k2/audit_report.json (schema k2-audit-v1)

Frozen examples:
  split hashes (train / val / test / val_len / test_len / stress):
  generation seed:
  audit status (labels, pairs, duplicates, cross-split leakage, shortcut baseline):

Per-seed results (one row per seed and architecture):
  seed | family | checkpoint | primary acc (test) | reachable acc | unreachable acc
  ---- | ------ | ---------- | ------------------- | ------------- | ---------------

Per-size buckets (test):
  n | cln0 | looped | deep

Per-path buckets (test):
  p | cln0 | looped | deep

Secondary slices:
  path-length extrapolation (val_len, test_len):
  combined stress (scored separately, never merged into graph-size accuracy):
  adversarial holdout (not implemented yet — record as missing):

Paired differences (CLN-0 minus each baseline, per seed):
  baseline | seed | difference
  mean paired difference, 95 % hierarchical bootstrap interval, resampling unit (seed, then example):

Success criterion (k2/PROTOCOL.md section 5):
  mean paired gain >= +5 percentage points: PASS / FAIL
  95 % interval entirely above zero: PASS / FAIL
  at least 5 independent seeds: PASS / FAIL
  generator/oracle, leakage and shortcut checks pass: PASS / FAIL

Compute accounting (separate metrics, never merged):
  dense-equivalent MACs per example | graph-dependent encoder MACs + adds | parameters |
  training compute (wall clock, examples seen) | latency | throughput | peak memory

Raw prediction artifacts (per-seed, per-example; path or hash):
Raw output:
<terminal output here>

Anything unexpected:
```

Do not include secrets, access tokens or private credentials.
