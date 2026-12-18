# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** STOPPED (user, 2026-12-18: "Stop, freeze C0002")
- **lock:** held by live coordinator session since 2026-12-18T11:23Z (C0002 execution, user go-ahead; the earlier lock commit `4eb9645` was at 11:21Z, not 12:20Z as its text says)
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`.
- **final candidate:** E0073 EMA, development F1 0.9620315 (seed 7 look 4312 cutoff 0.62 `49ad3382…`, seed 17 look 4288 cutoff 0.60 `1ff96745…`).
- **count:** 7 (E0074–E0080) at the stop. Batch 16 reviewed ([reviews/batch-16.md](reviews/batch-16.md)); batch 17 will not run.
- **C0002:** frozen in [confirmation/C0002/freeze.md](confirmation/C0002/freeze.md). Policies: E0073 EMA (final), B0000 (reference), and E0066, E0058 and E0080 EMA (descriptive). Nothing is drawn, and the confirmation range is untouched.
- **in_flight:** C0002 runner fixes for the pre-draw audit's blocking findings B1–B3 (`C0002/pre-draw-audit/audit.md`, NOT CLEARED), fix worker dispatched 2026-12-18T11:55Z; then preflight-02, smoke-02 and a re-audit. The user gave the go-ahead for C0002 on 2026-12-18. Runner and preflight-01/smoke-01 passed (`1cae66d`).
- **next_action (needs the user's go-ahead):** run the freeze's ordered execution:
  1. A worker completes `confirmation/C0002/run_confirmation.py` and runs the no-draw preflight and replay gate.
  2. A read-only reviewer audits it before the draw.
  3. Draw, score once, seal.
  4. The coordinator publishes `confirmation/C0002/result.md` and the closing report.

  Scheduled sessions end at once while STOPPED. The user resumes this in a live session.
- **open items for the user:**
  - Go-ahead for C0002.
  - Which role instructions govern the C0002 worker and reviewer: `AGENTS.md` (Opus 5.5 / Sonnet 5.5 at `high`) or `CYCLE.md` / `AGENTS_claude.md` (Sonnet `low`, Opus `xhigh`). The default in the freeze is `CYCLE.md`.
  - The freeze uses E0039's generator with CausalSets.jl 67c21ae (as for A0001 and train-extra-04/05), not C0001's CausalSetZoology pilot generator, which is not set up on this host. A KS gate against the pilot checks the match.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user). It is unchanged and exits on STOPPED.
  - Tooling: `tools/recompute_primary.py` hard-codes `attempt-01/` and `validation_nll_by_epoch`; patch a scratch copy.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
