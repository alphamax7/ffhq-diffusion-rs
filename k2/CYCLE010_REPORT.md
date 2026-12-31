# K2 — Cycle 010 final report (to be filled from the user-run evidence)

Cycle 010 is the **final** cycle. No Cycle 011 is planned. Fill this file from the raw
Windows output; do not write a number that was not measured.

```text
Cycle: 10 (final)
FFHQ implementation commit (full SHA):
FFHQ parent commit:
Cycle 010 instruction commit: 7a555fed16e43f5312ef88c1484cbc3f237177a5
Manifest: k2/CYCLE010_MANIFEST.json   sha256:
Protocol: k2/PROTOCOL.md

Tests (raw output attached):
  targeted suite (k2, k2_model, k2_cost, k2_audit, k2_manifest, k2_final): PASS / FAIL
  tests run / failures / ignored:
  full suite: PASS / PARTIAL / FAIL  (BPE 272-vs-300 failure disclosed separately: yes/no)

Gate A — integrity and audit:
  audit command and audit_report.json sha256:
  split counts, class balance, path buckets:
  label / distance / pair / duplicate / cross-split leakage results:
  1-WL relabel candidates and exact verdicts (same_query / same_graph_other_query / not_isomorphic):
  regeneration check mismatches:
  shortcut baseline accuracy and 95% intervals per split:
  adversarial slice coverage (positives carrying the property):
  Gate A: PASS / FAIL

Gate B — freeze:
  manifest sha256, protocol sha256:
  measured.dataset_seed, split hashes:
  checkpoint selection rule verified: yes/no
  test-access guard verified: yes/no
  Gate B: PASS / FAIL

Training (5 seeds x 3 families, --no-test):
  seed | family | selected step | val acc | final-step val acc | wall clock | notes
  failures / non-finite runs / replacements:

Frozen evaluation (primary = test, graph-size 24-32 nodes, path lengths 2,4,6,8):
  seed | cln0 acc | looped acc | deep acc
  mean paired difference cln0 - looped:  CI95:
  mean paired difference cln0 - deep:    CI95:
  seed-only sensitivity (mean, sd):
  secondary slices (val_len, test_len, stress, adv_cycles, adv_branch, adv_highdeg, adv_degmatch):

Decision rule:
  >= 5 valid seeds per architecture: PASS / FAIL
  mean paired gain >= +5pp over each baseline: PASS / FAIL
  95% CI entirely above zero for each baseline: PASS / FAIL
  Gate A passed: PASS / FAIL

Outcome: A (completed experiment) / B (evidence-based inconclusive closeout)
Conclusion (supported / not supported / inconclusive):
Limitations:
Artifacts (paths, sizes, sha256 of checkpoints and prediction files):
```
