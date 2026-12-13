# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-13T11:10Z
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. [Batch 15](proposals/batch-15.md) amendment 1 (host change) and amendment 2 (72-hour cap, run-stage deadline 258,600 s) apply.
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`). Previous incumbent E0066 EMA 0.9565918 (H0001 host grids).
- **count:** 0 (reset by E0073's promotion). H0001 is recorded outside the count.
- **batch:** 15. E0071, E0072, E0073 recorded; E0074 is its fourth record. The batch-15 review follows E0075 and also covers H0001 and the amendments.
- **Q15 / E0075:** Q15 so far {cool-down} (E0072). E0073 − E0071 was +0.001281 with both seeds positive, but rate 0.0005 was promoted, so under item 5 it is the base B (E0073) rather than a Q15 factor; flagged in E0073's result for the review to confirm. E0071 − E0070 was positive on both seeds, so E0075 takes item 5's "otherwise" branch with B = the incumbent: if E0074 is not promoted and E0074 − E0071 is positive with both seeds positive, Q15 also holds the 6,144 lineage (segment rerun rule); otherwise Q15 = {cool-down}: cool-down on E0073's 760,320 state (`ad08bc37…`, `f234c3d1…`).
- **in_flight:** E0074 attempt-01, worker dispatched 2026-12-12T11:14Z (plan `26afa9b2…`, launch commit `1a2f2ed`). Status file: `E0074/attempt-01/pipeline-status.json`. The fit is projected at about 22 h (×1.2).
- **next_action:** record E0074 once sealed (§3): recompute the primary independently from the sealed grids against E0073's sealed grids at 0.62 / 0.60 with `default_rng(20261202)` (`tools/recompute_primary.py` reads `attempt-01/` and the control's `attempt-01/`, so it does not fit E0073's attempt-02 control); check the selection over the 4,321 spliced looks (E0068's 0–2,880 + own); report E0074 − E0071 (H0001 host grids `H0001/attempt-02/sarm/E0071_ema_{7,17}_host_grid.npy`, cutoffs 0.61 / 0.61) next to H0001's host noise (−0.000212); commit E0074's sources; then register E0075 per item 5 (above).
- **open items for the user (not blocking):**
  - the 0.005 margin (the review recommends keeping it);
  - the optional C0002 comparators: E0058 EMA and the best sub-margin state (E0071 EMA 0.9607507 before E0073's promotion); E0055 is optional; C0002 is to be checked against train-extra-03 as well;
  - early stop after batch 15 if the continuation stalls.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0073 attempt-02 (manifest `f40072db…`): primary +0.005440 [0.003384, 0.007465], seeds +0.005874 / +0.005005, 46/18 graphs; 0.42 SE above the margin, conditional estimate +0.003979; control-locked threshold conventions +0.0049 / +0.0046. 0.235–0.241 s per update in the parallel fit, 66,880 s, peak 16.8 GiB. Its attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - E0072 (manifest `4efdd95e…`): mean 0.9601324; E0072 − T +0.001116 (unresolved).
  - H0001 (manifest `1bfb0d3a…`): T − E0070 −0.000212 [−0.000524, 0.000019] at E0070's cutoffs.
  - E0071 selections: seed 7 EMA look 3883 cutoff 0.61 (`f2cc11a0…`), seed 17 EMA look 4243 cutoff 0.61 (`dea59365…`); mean 0.9607507.
  - Open provenance item for the batch-15 review: the committed E0071 `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`, E0072 `4efdd95e…`, E0073 `f40072db…`, H0001 `1bfb0d3a…`.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
