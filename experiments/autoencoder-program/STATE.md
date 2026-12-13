# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-13T20:08Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. [Batch 15](proposals/batch-15.md) amendment 1 (host change) and amendment 2 (72-hour cap, run-stage deadline 258,600 s) apply.
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 1 (E0074). H0001 is recorded outside the count.
- **batch:** 15. E0071–E0074 recorded; E0075 is its fifth record. The batch-15 review follows E0075's record and also covers H0001 and amendments 1 and 2.
- **in_flight:** E0075 attempt-01, worker dispatched 2026-12-13T11:14Z (plan `b5dbec36…`, launch commit `449fc04`). Status file: `E0075/attempt-01/pipeline-status.json`. The fit is 69,120 updates per seed, projected at about 6.5 h (×1.2) after the worker's preflight.
- **next_action:** record E0075 once sealed (§3): `tools/recompute_primary.py` reads the control from `attempt-01/`, so recompute the primary independently from the sealed grids against E0073's attempt-02 grids at 0.62 / 0.60 with `default_rng(20261202)` (a patched copy pointing the control at `attempt-02/` and reading `validation_nll_by_look` with first look offset works); check the selection over the 4,321 spliced looks (E0070 0–2,880, E0073 2,881–3,960, own 3,961–4,320; declared case: a minimum in looks 0–3,960 is a valid non-improvement); commit E0075's sources; then, as the batch's fifth record, dispatch the batch-15 review (§4.1) covering E0071–E0075, H0001 and both amendments.
- **open items for the user (not blocking):**
  - the 0.005 margin (the review recommends keeping it);
  - the optional C0002 comparators: E0058 EMA and the best sub-margin state (E0071 EMA 0.9607507); E0055 is optional; C0002 is to be checked against train-extra-03 as well;
  - early stop after batch 15 if the continuation stalls.
- **items for the batch-15 review:**
  - confirm item 5's reading: rate 0.0005 was promoted, so it is base B (E0073) and not a Q15 factor; Q15 = {cool-down}; E0075's cool-down starts from B's rate 0.0005 (not 0.001), a coordinator choice;
  - E0075's look-3,960 NLL equality is registered as descriptive (same host, expected bitwise), not a gate;
  - E0074's seed-7 raw selection fell in E0068's looks (look 2,749), as the declared rule allows;
  - open provenance item: the committed E0071 `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0074 (manifest `4f304047…`): primary −0.002142 [−0.004303, −0.000017], seeds −0.002599 / −0.001685, resolved regression; E0074 − E0071 −0.000861 unresolved, seeds split (6,144 lineage not in Q15). Fit 77,817 s at 0.273–0.280 s per update, peak 16.1 GiB.
  - E0073 attempt-02 (manifest `f40072db…`): primary +0.005440 [0.003384, 0.007465] against E0066; 760,320 states `ad08bc37…`, `f234c3d1…` (E0075's start). Its attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - E0072 (manifest `4efdd95e…`): E0072 − T +0.001116 (unresolved; the cool-down entered Q15).
  - H0001 (manifest `1bfb0d3a…`): T − E0070 −0.000212 [−0.000524, 0.000019] at E0070's cutoffs.
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, H0001 `1bfb0d3a…`.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
