# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session (Claude Opus 5.5), since 2026-12-16T05:07Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 3 (E0074, E0075, E0076). H0001 is recorded outside the count.
- **batch:** 16 ([proposals/batch-16.md](proposals/batch-16.md)); E0076 recorded (`e7b61c1`), E0077 registered (`47d64b6`). Batch 15 closed and reviewed ([reviews/batch-15.md](reviews/batch-15.md)).
- **in_flight:** E0077, worker dispatched 2026-12-15T02:13Z (Sonnet, low effort). Plan `experiments/E0077/plan.md` SHA-256 `526d96041827acdfef7e42730c2e671e833780a634616ecbe42be717f8471bd9`, launch commit `47d64b6a81d00b4b9e3d2c44da2feb5a60116ac5`. Status file `E0077/attempt-01/pipeline-status.json` in the archive. Projected fit about 24 h (86,262 s at ×1.2).
- **next_action:** record E0077 once sealed (§3; control E0073 attempt-02 EMA, cutoffs 0.62 / 0.60; matched reference E0076 EMA, seed 7 look 5649 cutoff 0.65 `ed638bc1…`, seed 17 look 5724 cutoff 0.56 `f7b0f0fd…`, F1 0.9631183, grids `cc17927d…`, `ac589a06…`). Record whether E0077 − E0076 is positive on both seeds: it sets B16 for E0078 and E0079's arm. Then register and dispatch E0078 (batch 16 item 3, scoring only).
- **open items for the user (not blocking):**
  - early stop and C0002 now, or the rest of batch 16 (E0076 did not trip the saturation trigger, so batch 16 continues);
  - C0002 comparators: recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA;
  - the 0.005 margin (the review recommends keeping it).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0076: +0.001087 [0.000030, 0.002142] against E0073 EMA, seeds +0.001328 / +0.000845, selections in own segment (EMA looks 5649 / 5724), valid non-improvement. Manifest `326747d5…` (638 artifacts), reproduced exactly by the coordinator.
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the curve key `validation_nll_by_epoch`. For E0077 patch a scratch copy: control path `E0073/attempt-02/`, curve file `{s}/spliced_curves.json` key `ema_nll_by_look` (5,761 looks). Add `--extra E0076:0.65,0.56` for the matched contrast (E0076 is under `attempt-01/`).
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`, E0076 `326747d5…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
