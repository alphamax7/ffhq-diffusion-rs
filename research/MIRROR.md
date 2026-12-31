# Mirrored instruction set (writable working copy)

This directory is a snapshot of the ChatGPT-maintained instruction repository
`unknown-xenon-star/ai_research` (branch `main`, commit `7ff9c99`), copied on
2026-12-31.

Why it lives here: the agent running the MicroMind framework refactor loop has
write access to `alphamax7/ffhq-diffusion-rs` only. `framework/PROGRESS.md`
must be updated after a task is verified, so the instruction set and progress
pointer are kept in this repository where they can be committed and pushed.

Layout (same as the source repository):

- `framework/README.md`, `framework/QUALITY_GATE.md`, `framework/PROGRESS.md`
- `framework/tasks/README.md` and `framework/tasks/F00..F17*.md`
- `instructions/` — AI editing rules and cycle handoffs
- `findings.md`, `procedure.md`, `proof/`, `research.md`, `src/`, `tests/`

`framework/PROGRESS.md` in this directory is the authoritative task pointer for
the scheduled agent. The upstream repository remains the place where ChatGPT
publishes new instructions; if upstream changes, re-sync this directory.
