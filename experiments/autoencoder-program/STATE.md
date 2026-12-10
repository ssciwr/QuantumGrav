# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-10T06:27Z
- **user answer (2026-12-10):** option (a), "start a fresh one": dispatch a fresh H0001 worker as attempt-02, keeping attempt-01 and the partial untracked sources as-is.
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). Records up to E0071 ran on an arm64 host. [Batch 15 amendment 1](proposals/batch-15.md) registers the host change.
- **incumbent:** E0066 EMA, development F1 0.9565918 (arm64-scored). Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416. Manifest `019d7015…`. If H0001's S arm does not reproduce the archived grids bitwise, the control from E0072 on is E0066 re-scored on this host (amendment 1).
- **count:** 5 of 15 (E0067–E0071). H0001 is outside the count.
- **batch:** 15. E0071 recorded. Next after H0001: E0072, the linear cool-down on E0070's 483,840 state (`55dd8567…` / `10001997…`), with H0001's T arm as its matched reference. E0073–E0075 are re-checked against H0001's measured speed before planning. If a 276,480-update segment cannot fit 42,600 s at ×1.2, ask the user.
- **in_flight:** none. H0001 (host bridge), registered at `6f145d1` (plan SHA-256 `1cbcb79e…`), worker dispatched 2026-12-09T07:15Z, is **dead**: at 11:06Z `H0001/attempt-01/pipeline-status.json` still read `stage: "worker"` (started 07:13:53Z), no pipeline PID, no matching process, no `worker-report.md`, no manifest. Archive holds only `pipeline-status.json` and `historical-shim/analysis/` (08:17 local). Last worker writes: untracked `experiments/H0001/build_runner.py`, `e0071_patched.py`, `run_experiment.py` (latest 08:29 local = 07:29Z); no `pipeline.py`. Nothing launched, nothing sealed, nothing relaunched.
- **next_action:** **question for the user:** "H0001's worker died before launching its pipeline (no seal, no preflight report); how to proceed?" Options: (a) dispatch a fresh worker for H0001 as attempt-02, keeping attempt-01 and the partial untracked sources as-is; (b) let a worker resume from the partial sources in attempt-01; (c) skip H0001 and run E0072 on a host-scored E0066 control per amendment 1. Once answered, record the answer here, set status RUNNING; after H0001 seals, record it (no promotion, no count change) and then register E0072 per §2 under amendment 1. Use `QuantumGravPy/.venv-intel/bin/python` for `tools/recompute_primary.py`.
- **open items for the user (not blocking):** the 0.005 margin (review recommends keeping it); optional C0002 comparators (recommended E0058 EMA and the best sub-margin state, now E0071 EMA 0.9607507; optional E0055; C0002 checked against train-extra-03 too); early stop after batch 15 if the continuation stalls; the scheduled task's prompt still names the old checkout path `/Users/fabianwagner/…` (only the user can change scheduled tasks).
- **notes:**
  - E0071 selections: seed 7 EMA look 3883 cutoff 0.61 (`f2cc11a0…`), seed 17 EMA look 4243 cutoff 0.61 (`dea59365…`); raw 4074/0.56 and 4257/0.56; mean 0.9607507. Its resumable-state digests are in its result.
  - Open provenance item for the batch-15 review: the committed `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
  - E0070 selections: seed 7 EMA 2851/0.52 (`23e7ff2e…`), seed 17 EMA 2864/0.65 (`802f8c5d…`).
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`.
  - E0071's fits took 26,722 s on arm64.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
