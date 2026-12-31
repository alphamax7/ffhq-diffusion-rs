# The loop

Two repositories, two writers:

| repo | writer | role |
| --- | --- | --- |
| `unknown-xenon-star/ai_research` | ChatGPT | the research protocol, the proofs, and the instructions for the next edit |
| `alphamax7/ffhq-diffusion-rs` | Sarvam (the coding agent) | the k2 implementation (`src/k2/`, `src/bin/k2.rs`, `tests/k2*.rs`, `k2/README.md`) |

## One cycle

1. ChatGPT reads the latest `ffhq` changes and the test output the user pasted, then pushes
   instructions into `ai_research/instructions/`.
2. Sarvam reads the new instructions — on the user's "read new instructions", or from the
   scheduled check — implements them in `ffhq` as a small scoped edit with regression tests,
   pushes to `main`, and reports the commit plus the exact commands to run.
3. The user runs those commands on their machine and pastes the raw output to ChatGPT.
4. Repeat.

## Rules Sarvam follows (from `ai_research/instructions/AI_EDITING.md`)

- small scoped edits; a regression test for every fix; never weaken an assertion to make a
  test pass
- never claim a test passed unless it was executed and its output read; the user's machine
  is the authority (the sandbox has no Rust toolchain and no GPU)
- reply after an edit: Summary · Files changed · Key behaviour · Tests run · Not tested ·
  Risks · Commit
- hand the testing to the user: exact commands, and what to paste back
  (`TEST_REPORT_TEMPLATE.md`)

## State

last_processed_ai_research: 7a555fe
cycle: 010 (FINAL — no Cycle 011 is planned)
status: final cycle implemented; waiting on the user-run Windows test output and the
  confirmatory run (audit -> Gate A -> freeze -> Gate B -> 5 seeds x 3 models -> frozen
  evaluation -> tools/k2_stats.py -> outcome A or B)

The loop ends here. Cycle 010 is the last planned implementation/research cycle: the
research-side closeout (ai_research) is written by ChatGPT after the user reports the
evidence. No Cycle 011 exists.
