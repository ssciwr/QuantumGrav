# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-11T05:08Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. [Batch 15](proposals/batch-15.md) amendment 1 (host change) and amendment 2 (72-hour cap, run-stage deadline 258,600 s) apply.
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54, seed 17 look 2877 cutoff 0.57, F1 0.9528416. The control is scored on H0001's host grids (`H0001/attempt-02/sarm/E0066_{ema,raw}_{7,17}_host_grid.npy`; EMA `8c97a26e…`, `1db6966d…`).
- **count:** 6 of 15 (E0067–E0072). H0001 is recorded outside the count.
- **batch:** 15. E0071, E0072 recorded; E0073 is its third record. The batch-15 review follows E0075 and also covers H0001 and the amendments.
- **Q15 so far:** {cool-down} (E0072 − T +0.001116, both seeds positive). E0071 − E0070 was positive on both seeds, so E0075 takes the "otherwise" branch of item 5.
- **in_flight:** E0073, dispatched 2026-12-10T23:13Z (worker: Sonnet, low effort, background). Plan SHA-256 `d3adaddd…`, launch commit `822248d`. Status file: `E0073/attempt-01/pipeline-status.json` (apply §1). The fits should take about 21–26 h after launch.
- **next_action:** record E0073 once sealed (§3). `tools/recompute_primary.py` scores the control from the arm64 archive, so recompute the primary independently from the sealed grids against H0001's E0066 host grids at 0.61 / 0.59 with `default_rng(20261202)` (E0072's coordinator check is the model). Check the selection over the 4,321 spliced looks (E0070's curve for looks 0–2,880). Matched reference E0071 (host grids `H0001/attempt-02/sarm/E0071_ema_{7,17}_host_grid.npy`, cutoffs 0.61 / 0.61); report E0073 − E0071 next to H0001's host noise (−0.000212). Then register E0074 per §2 (the 6,144-graph lineage, E0068's end state, matched reference E0071).
- **open items for the user (not blocking):**
  - the 0.005 margin (the review recommends keeping it);
  - the optional C0002 comparators: E0058 EMA and the best sub-margin state, now E0071 EMA 0.9607507; E0055 is optional; C0002 is to be checked against train-extra-03 as well;
  - early stop after batch 15 if the continuation stalls.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0072 (manifest `4efdd95e…`): EMA 2851/0.51 (`0f65ed46…`) and 2872/0.57 (`a20f9316…`), mean 0.9601324; primary +0.003541 [0.001658, 0.005391]; E0072 − E0070 +0.000919 (unresolved); 0.258–0.278 s per update in the parallel fit, peak 17.5 GiB. Training-subset NLL at selected looks was not tabulated (E0073's plan now requires it).
  - H0001 (manifest `1bfb0d3a…`): T-arm EMA 2851/0.52 and 2864/0.67, mean 0.9590161; T − E0070 −0.000212 [−0.000524, 0.000019] at E0070's cutoffs, −0.000198 at own.
  - E0071 selections: seed 7 EMA look 3883 cutoff 0.61 (`f2cc11a0…`), seed 17 EMA look 4243 cutoff 0.61 (`dea59365…`); raw 4074/0.56 and 4257/0.56; mean 0.9607507.
  - Open provenance item for the batch-15 review: the committed E0071 `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`, E0072 `4efdd95e…`, H0001 `1bfb0d3a…`.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
