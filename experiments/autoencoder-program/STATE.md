# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** free
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416 (exact 0.95284163). Manifest `019d7015…`.
- **count:** 4 of 15 (E0067, E0068, E0069, E0070); E0071 sealed, not yet recorded.
- **batch:** 15 ([proposal](proposals/batch-15.md)); E0071 registered at `474393a` (plan SHA-256 `51fc8324…`), no batch-15 record yet.
- **in_flight:** E0071, sealed 2026-12-09 after a user-authorised scoring-only resume of attempt-01 (`resume_pipeline.py`, no refit; manifest `73c0af6e…`, 458 artifacts, read-back passed; `pipeline-status.json` stage `sealed`). Deviation: the score stage got the unused active budget (42,600 s minus recorded stage seconds) instead of the wall-clock deadline exhausted by the host hang; recorded in the sealed `repair-log.json`. Prior failure files are in `attempt-01/prior-failure-01/`.
- **next_action:** record E0071 per §3: `tools/recompute_primary.py E0071 --control E0066 --control-cutoffs 0.61 0.59 --extra E0070:0.52,0.65` (a preliminary run gave primary +0.004159 [0.002322, 0.006029], seeds +0.005159 / +0.003159; E0071 − E0070 +0.001537 [−0.000028, 0.003067]; its seed-17 line printed cutoff 0.61, so check the selection against the sealed `summary.json`). Judge the resume deviation in the record. Then E0072 per batch 15 (branch (a) if E0071 is promoted; branch (b) if E0071 − E0070 is negative on both seeds, which drops E0073/E0074 and needs the early-stop question before E0075).
- **open items for the user (not blocking):** the 0.005 margin (review recommends keeping it); optional C0002 comparators (recommended E0058 EMA and the best sub-margin state; optional E0055; C0002 checked against train-extra-03 too); early stop after batch 15 if E0071 does not beat E0070.
- **notes:** E0070 selections: seed 7 EMA look 2851 cutoff 0.52 (`23e7ff2e…`), seed 17 EMA look 2864 cutoff 0.65 (`802f8c5d…`); raw 2848/0.59, 2792/0.59; mean 0.9592137. E0070 curve cutoffs: seed 7 at 0.54/0.52, seed 17 at 0.64/0.58. `recompute_primary.py` takes several extras under one `--extra` flag. Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`. The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone. E0071 worker sources and `resume_pipeline.py` are committed.
