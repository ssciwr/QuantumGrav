# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-13T23:08Z (publishing batch-15 review)
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. [Batch 15](proposals/batch-15.md) amendment 1 (host change) and amendment 2 (72-hour cap, run-stage deadline 258,600 s) apply.
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 2 (E0074, E0075). H0001 is recorded outside the count.
- **batch:** 15, complete: E0071–E0075 recorded (E0073 promoted). The batch-15 review covers E0071–E0075, H0001 and amendments 1 and 2.
- **in_flight:** batch-15 review, Opus reviewer dispatched 2026-12-13T20:40Z (reviewed commit `cca0cb5`). Draft: `reviews/batch-15/review-draft.md` in the archive; complete when its last line is `<!-- review complete -->`.
- **next_action:** publish the batch-15 review once the draft is complete (§4 step 2): spot-check its new claims, publish as `reviews/batch-15.md`, apply its corrections, set the review column of E0071–E0075 and H0001, write `proposals/batch-16.md` from its follow-ups, and set `WAITING_FOR_USER` if it makes a user decision blocking (for example early stop or C0002 freeze).
- **open items for the user (not blocking):**
  - the 0.005 margin (the review recommends keeping it);
  - the optional C0002 comparators: E0058 EMA and the best sub-margin state (E0071 EMA 0.9607507); E0055 is optional; C0002 is to be checked against train-extra-03 as well;
  - early stop after batch 15 if the continuation stalls.
- **items given to the batch-15 review (in its brief):**
  - confirm item 5's reading: rate 0.0005 was promoted, so it is base B (E0073) and not a Q15 factor; Q15 = {cool-down}; E0075's cool-down starts from B's rate 0.0005 (not 0.001), a coordinator choice;
  - E0075's look-3,960 NLL equality is registered as descriptive (same host, expected bitwise), not a gate;
  - E0074's seed-7 raw selection fell in E0068's looks (look 2,749), as the declared rule allows;
  - open provenance item: the committed E0071 `resume_pipeline.py` hashes `8381efb9…`, but the sealed repair log names `5d52b388…`.
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - E0075 (manifest `27fc53d1…`): primary −0.000381 [−0.001387, 0.000590], seeds −0.000170 / −0.000593, valid non-improvement (unresolved); the cool-down from 0.0005 lowered EMA NLL 0.11–0.13 and raw NLL 0.94 nats against E0073 without raising F1. Recomputed independently from sealed grids against E0073 attempt-02 (exact); spliced selections 4,240 / 4,292 (EMA), 4,307 / 4,280 (raw) re-checked. Fit 19,391 s, peak 17.5 GiB. Record commit `cca0cb5`.
  - E0074 (manifest `4f304047…`): primary −0.002142 [−0.004303, −0.000017], seeds −0.002599 / −0.001685, resolved regression; E0074 − E0071 −0.000861 unresolved, seeds split (6,144 lineage not in Q15). Fit 77,817 s at 0.273–0.280 s per update, peak 16.1 GiB.
  - E0073 attempt-02 (manifest `f40072db…`): primary +0.005440 [0.003384, 0.007465] against E0066; 760,320 states `ad08bc37…`, `f234c3d1…` (E0075's start). Its attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - E0072 (manifest `4efdd95e…`): E0072 − T +0.001116 (unresolved; the cool-down entered Q15).
  - H0001 (manifest `1bfb0d3a…`): T − E0070 −0.000212 [−0.000524, 0.000019] at E0070's cutoffs.
  - Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`, E0071 `73c0af6e…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, H0001 `1bfb0d3a…`, E0075 `27fc53d1…`.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
