# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session, since 2026-12-10T23:07Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. [Batch 15](proposals/batch-15.md) amendment 1 (host change) and amendment 2 (72-hour cap, run-stage deadline 258,600 s) apply.
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54, seed 17 look 2877 cutoff 0.57, F1 0.9528416. **From E0072 on, the control is scored on H0001's host grids** (`H0001/attempt-02/sarm/E0066_{ema,raw}_{7,17}_host_grid.npy`; digests in [H0001's result](experiments/H0001/result.md)). The locked values are unchanged.
- **count:** 5 of 15 (E0067–E0071). H0001 is recorded outside the count.
- **batch:** 15. E0071 was its first record and E0072 is its second; the batch-15 review follows E0075 and also covers H0001 and the amendments. Host speed is 0.227 s per update per process, so a 276,480-update segment projects to about 75,300 s at ×1.2, inside the deadline. E0073 and E0074 therefore keep their registered sizes, and no user question is needed.
- **in_flight:** E0072, dispatched 2026-12-10T14:12Z (worker: Sonnet, low effort, background). Plan SHA-256 `a9e10419…`, launch commit `ad52308`. Status file: `E0072/attempt-01/pipeline-status.json` (apply §1). The pipeline should take about 5.2 h after launch.
- **next_action:** record E0072 once sealed (§3). Run `tools/recompute_primary.py` only if it supports host-grid controls; otherwise recompute the primary from the sealed grids against H0001's E0066 host grids at 0.61 / 0.59, with `default_rng(20261202)`. Matched reference: H0001's T arm. Report E0072 − E0070 next to H0001's host noise, −0.000212. A selection in looks 0–2,520 is a declared valid non-improvement. Then register E0073 (rate 0.0005 continuation, as E0071; matched reference E0071) per §2. Note that E0071's arm64 archive is the reference: decide its cross-host gates under amendment 1 item 3.
- **open items for the user (not blocking):**
  - the 0.005 margin (the review recommends keeping it);
  - the optional C0002 comparators: E0058 EMA and the best sub-margin state, now E0071 EMA 0.9607507; E0055 is optional; C0002 is to be checked against train-extra-03 as well;
  - early stop after batch 15 if the continuation stalls.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - H0001 (manifest `1bfb0d3a…`): T-arm EMA 2851/0.52 and 2864/0.67, mean 0.9590161; T − E0070 −0.000212 [−0.000524, 0.000019].
  - E0071 selections: seed 7 EMA look 3883 cutoff 0.61 (`f2cc11a0…`), seed 17 EMA look 4243 cutoff 0.61 (`dea59365…`); raw 4074/0.56 and 4257/0.56; mean 0.9607507. Its host re-score reproduced every locked F1.
  - Open provenance item for the batch-15 review: the committed `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
  - E0070 selections: seed 7 EMA 2851/0.52 (`23e7ff2e…`), seed 17 EMA 2864/0.65 (`802f8c5d…`).
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`, H0001 `1bfb0d3a…`.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
