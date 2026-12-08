# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-08T14:08Z (publishing batch-14 review)
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416 (exact 0.95284163). Manifest `019d7015…`.
- **count:** 4 of 15 (E0067, E0068, E0069, E0070)
- **batch:** 14 complete (E0066–E0070), [proposal](proposals/batch-14.md). E0070 recorded at `9aaa674`: +0.002622 [0.000888, 0.004400], seeds +0.003390 / +0.001854, not promoted; mean 0.9592137; interaction −0.000958 unresolved. Manifest `1a414a8f…`; EMA selections seed 7 look 2851 cutoff 0.52 (`23e7ff2e…`), seed 17 look 2864 cutoff 0.65 (`802f8c5d…`).
- **in_flight:** batch-14 review, Opus reviewer (xhigh) dispatched 2026-12-08T13:10Z. Draft `reviews/batch-14/review-draft.md` in the archive; complete when its last line is `<!-- review complete -->`.
- **next_action:** publish batch-14 review once the draft is complete (§4 step 2): spot-check, publish as `reviews/batch-14.md`, apply corrections, set the review column of E0066–E0070, write `proposals/batch-15.md` from its follow-ups, commit and push. If the draft is missing more than 6 hours after dispatch, set WAITING_FOR_USER per CYCLE.
- **review asks:** judge E0069's two registered checks made informational by its worker (coordinator accepted the run on look-0 identity, bitwise update-192 reproduction and bitwise resume equality); E0068/E0070 ratio tolerances; E0070 smoke repair R01 and deleted `.probe`; counting; batch-15 follow-ups with a closing rule; user items.
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote (E0067 +0.0010, E0068 +0.0025, E0070 +0.0026 are all sub-margin positives); optional descriptive C0002 comparators E0055, E0059, E0065 EMA and E0058.
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066–E0070's at both (seed 7 at 0.52/0.54, seed 17 at 0.58/0.64). E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. `--extra` takes one `RECORD:c7,c17` per run (a second `--extra` overrides the first; E0067: 0.58,0.64; E0068: 0.65,0.63; E0070: 0.52,0.65). The tool is `experiments/autoencoder-program/tools/recompute_primary.py`. Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`. The manifest plus `verify_seal.py` read-back is what decides sealed, not `stage` alone.
