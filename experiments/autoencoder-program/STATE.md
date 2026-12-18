# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-18T08:07Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 6 (E0074–E0079). H0001 is recorded outside the count.
- **batch:** 16 ([proposals/batch-16.md](proposals/batch-16.md)); E0076–E0079 recorded, E0080 registered (`463700c`, plan `8ef84ce2…`). Q16 is empty (E0077, E0078, E0079 all out), so E0080 is item 5 with B = E0076's lineage. Batch 15 reviewed ([reviews/batch-15.md](reviews/batch-15.md)).
- **in_flight:** E0080, worker dispatched 2026-12-17T11:12Z (Sonnet, low). It resumes E0076's end state for updates 1,105,921–1,382,400 at 0.0005 on the continued 20261215 stream, then launches the detached pipeline (about 22–27 h). Status: `E0080/attempt-01/pipeline-status.json`.
- **next_action:** record E0080 once sealed (§3): control E0073 EMA; matched reference E0076 EMA (looks 5,649 / 5,724, cutoffs 0.65 / 0.56, grids `cc17927d…`, `ac589a06…`); selection over 7,201 looks, a minimum in looks 0–5,760 is the declared valid non-improvement. E0080 is batch 16's fifth record, so after recording it dispatch the batch-16 review (§4.1) of E0076–E0080; the proposal says that review should recommend stopping and running C0002 if nothing was promoted (count 7). If the worker reports `preflight_failed`, record what is known and set WAITING_FOR_USER.
- **other open items for the user (not blocking):** C0002 comparators (recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA); the 0.005 margin (the review recommends keeping it); C0002's overlap check must include train-extra-04 (`fcd3e730…`) and -05 (`8bc58cec…`).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0079: +0.001059 [−0.000221, 0.002360] against E0073 EMA, seeds +0.001983 / +0.000135, looks 5,751 / 5,758, cutoffs 0.62 / 0.62; E0079 − E0076 −0.000028 (seeds split); manifest `6bc142b1…` (660 artifacts), reproduced exactly by the coordinator (scratch copy of `tools/recompute_primary.py` with control `attempt-02/` and curve key `validation_nll_by_look`).
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the curve key `validation_nll_by_epoch`; patch a scratch copy as above. For E0080 the own-curve index plus 5,761 is the look; check the 7,201-look selection in the sealed `summary.json`.
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`, E0076 `326747d5…`, E0077 `c07d6cf0…`, E0078 `a71d1a17…`, E0079 `6bc142b1…`; data train-extra-03 `0c1b6da9…`, -04 `fcd3e730…`, -05 `8bc58cec…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
