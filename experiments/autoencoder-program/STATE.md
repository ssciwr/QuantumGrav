# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-18T11:08Z (publishing batch-16 review)
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 7 (E0074–E0080). H0001 is recorded outside the count.
- **batch:** 16 ([proposals/batch-16.md](proposals/batch-16.md)) complete: E0076–E0080 recorded, nothing promoted, Q16 empty. Batch 15 reviewed ([reviews/batch-15.md](reviews/batch-15.md)).
- **in_flight:** batch-16 review (E0076–E0080), Opus reviewer (xhigh) dispatched 2026-12-18T08:10Z at HEAD `b3b2d56`. Draft: `reviews/batch-16/review-draft.md` in the archive.
- **next_action:** publish the batch-16 review once the draft is complete (§4.2): spot-check, publish as `reviews/batch-16.md`, apply its corrections, set the review column of E0076–E0080, and write `proposals/batch-17.md` from its follow-ups. The batch-16 proposal says the review should recommend stopping and running C0002 (count 7, nothing promoted); if it does, set WAITING_FOR_USER with the stop/C0002 question (C0002 needs the user). If the draft is missing more than 6 h after dispatch, set WAITING_FOR_USER per §1.
- **other open items for the user (not blocking):** C0002 comparators (recommended E0066 EMA and E0058 EMA; optional E0071 EMA and E0055 EMA); the 0.005 margin (the review recommends keeping it); C0002's overlap check must include train-extra-04 (`fcd3e730…`) and -05 (`8bc58cec…`).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0080: +0.001554 [0.000101, 0.002975] against E0073 EMA (resolved, 4.7 SE below the margin), seeds +0.001984 / +0.001125, looks 6,929 / 7,156, cutoffs 0.59 / 0.47; E0080 − E0076 +0.000468 [−0.000687, 0.001596] unresolved; manifest `5a28996f…` (641 artifacts), reproduced exactly by the coordinator (patched scratch copy of the tool). Recorded at `b3b2d56`.
  - E0079: +0.001059 [−0.000221, 0.002360] against E0073 EMA, seeds +0.001983 / +0.000135, looks 5,751 / 5,758, cutoffs 0.62 / 0.62; E0079 − E0076 −0.000028 (seeds split); manifest `6bc142b1…` (660 artifacts), reproduced exactly by the coordinator (scratch copy of `tools/recompute_primary.py` with control `attempt-02/` and curve key `validation_nll_by_look`).
  - Tooling (review finding 12): `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the curve key `validation_nll_by_epoch`; patch a scratch copy as above.
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`, E0076 `326747d5…`, E0077 `c07d6cf0…`, E0078 `a71d1a17…`, E0079 `6bc142b1…`, E0080 `5a28996f…`; data train-extra-03 `0c1b6da9…`, -04 `fcd3e730…`, -05 `8bc58cec…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
