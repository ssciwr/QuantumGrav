# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-14T02:07:09Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 2 (E0074, E0075). H0001 is recorded outside the count.
- **batch:** 16, registered ([proposals/batch-16.md](proposals/batch-16.md)); no record yet. Batch 15 closed and reviewed ([reviews/batch-15.md](reviews/batch-15.md), published in `e1ff983`).
- **in_flight:** none.
- **next_action:** register and dispatch E0076 (§2): E0073's end state (`0c2138d1…`, `fef16ae3…`) resumed for updates 829,441–1,105,920 at 0.0005, as batch 16 item 1 specifies, with batch 16's standing additions (same-host references, bitwise loaded-state NLL gate, inherited gates listed by name, dense state archive every 12 looks). After recording E0076, apply the registered saturation trigger: if E0076 − E0073 is not positive with both seeds positive, set `WAITING_FOR_USER` with the early-stop question before E0077.
- **open items for the user (not blocking now):**
  - early stop and C0002 now, or batch 16 (becomes blocking if E0076 trips the saturation trigger; the review recommends running E0076 first);
  - C0002 comparators: recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA;
  - the 0.005 margin (the review recommends keeping it).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - Batch-15 review: all six records cleared with text corrections; no leakage; E0073's promotion stands but is narrow (leave-2-out +0.004802, per-graph median +0.004758, conditional estimate +0.0040). Corrections 1–27 applied exact-once. Coordinator spot checks reproduced the E0071 resume-script reversion (`5d52b388…`), E0073's median and leave-2-out, E0074's NLL minima gaps (2.352 / 1.488) and E0076's start digests, look-4,320 NLLs and raw hashes.
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/`, the arm64 control path and the curve key `validation_nll_by_epoch`; E0073's curves use `validation_nll_by_look` under `attempt-02/`. Patch a scratch copy when recording E0076 (control E0073 attempt-02).
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
