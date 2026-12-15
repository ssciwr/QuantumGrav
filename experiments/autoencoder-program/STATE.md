# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-15T02:07Z (recording E0076)
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 2 (E0074, E0075). H0001 is recorded outside the count.
- **batch:** 16, registered ([proposals/batch-16.md](proposals/batch-16.md)); E0076 registered (`316bcc4`), no record yet. Batch 15 closed and reviewed ([reviews/batch-15.md](reviews/batch-15.md), published in `e1ff983`).
- **in_flight:** E0076, worker dispatched 2026-12-14T02:10Z (Sonnet, low effort). Plan `experiments/E0076/plan.md` SHA-256 `5761053c0cf1d9fbfe1cc10ba86c4589faea7f7ac6c948d1341bf1769eaaea1b`, launch commit `316bcc4da008c1a6ef34bd04af6e596aba904c2e`. Status file `E0076/attempt-01/pipeline-status.json` in the archive. Projected fit about 25 h (91,570 s at ×1.2).
- **next_action:** record E0076 once sealed (§3; control E0073 attempt-02 EMA, cutoffs 0.62 / 0.60). Then apply the registered saturation trigger: if E0076 − E0073 is not positive with both seeds positive (a declared minimum in looks 0–4,320 on either seed included), set `WAITING_FOR_USER` with the early-stop question before E0077; otherwise register and dispatch E0077 (batch 16 item 2).
- **open items for the user (not blocking now):**
  - early stop and C0002 now, or batch 16 (becomes blocking if E0076 trips the saturation trigger; the review recommends running E0076 first);
  - C0002 comparators: recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA;
  - the 0.005 margin (the review recommends keeping it).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - Batch-15 review: all six records cleared with text corrections; no leakage; E0073's promotion stands but is narrow (leave-2-out +0.004802, per-graph median +0.004758, conditional estimate +0.0040). Corrections 1–27 applied exact-once. Coordinator spot checks reproduced the E0071 resume-script reversion (`5d52b388…`), E0073's median and leave-2-out, E0074's NLL minima gaps (2.352 / 1.488) and E0076's start digests, look-4,320 NLLs and raw hashes.
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/`, the arm64 control path and the curve key `validation_nll_by_epoch`; E0073's curves use `validation_nll_by_look` under `attempt-02/`. Patch a scratch copy when recording E0076 (control E0073 attempt-02; E0076's spliced curve has 5,761 looks).
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
