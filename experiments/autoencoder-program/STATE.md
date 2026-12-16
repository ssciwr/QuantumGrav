# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-16T08:08Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 4 (E0074, E0075, E0076, E0077). H0001 is recorded outside the count.
- **batch:** 16 ([proposals/batch-16.md](proposals/batch-16.md)); E0076 and E0077 recorded (E0077 `380c45c`), E0078 registered (`34ca614`). **B16 is E0076's lineage** (E0077 − E0076 −0.000524, both seeds negative), so E0079 takes the 24,576-pool arm. Batch 15 closed and reviewed ([reviews/batch-15.md](reviews/batch-15.md)).
- **in_flight:** E0078, worker dispatched 2026-12-16T05:12Z (Sonnet, low effort). Plan `experiments/E0078/plan.md` SHA-256 `83cb918ac81440d7f35db0e44527f2fb53fa0f9e6dd4523413fc03923e7f7a73`, launch commit `34ca614c013fdb79e1e4cc4109209f4b774c039b`. Status file `E0078/attempt-01/pipeline-status.json` in the archive. Scoring only: expected to seal within about an hour of launch.
- **next_action:** record E0078 once sealed (§3; control E0073 attempt-02 EMA, cutoffs 0.62 / 0.60; matched reference E0076 EMA, `--extra E0076:0.65,0.56`). Record whether E0078 − E0076 is positive on both seeds (Q16 input for E0080). Then register and dispatch E0079 (batch 16 item 4, the 24,576-pool arm: generate train-extra-04 and -05, generator seeds 111,905–124,192, under the user's 2026-12-03 rules with disjointness checks against pilot, development and train-extra-01–03; 276,480 updates at 0.0005 from E0073's end state on a fresh stream `manual_seed(20261216 + seed)`; matched reference E0076).
- **open items for the user (not blocking):**
  - early stop and C0002 now, or the rest of batch 16;
  - C0002 comparators: recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA;
  - the 0.005 margin (the review recommends keeping it).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0077: +0.000563 [−0.000776, 0.001878] against E0073 EMA, seeds +0.000745 / +0.000381, selections in own segment (EMA looks 5747 / 5711, cutoffs 0.51 / 0.55), valid non-improvement. Manifest `c07d6cf0…` (644 artifacts), reproduced exactly by the coordinator.
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the curve key `validation_nll_by_epoch`. Patch a scratch copy for the control path `E0073/attempt-02/`. E0078 has no curve (scoring only): its candidate grid is `{s}/ema/…` or as the worker names it; check the sealed summary for the path and adapt the scratch copy.
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`, E0076 `326747d5…`, E0077 `c07d6cf0…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
