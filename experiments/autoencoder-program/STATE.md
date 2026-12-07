# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-07T19:08Z
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416 (exact 0.95284163). Manifest `019d7015…`.
- **count:** 1 of 15 (E0067)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 promoted; E0067 recorded (+0.001032, in Q14). E0068 registered at `35036d6` (plan SHA-256 `ebadf288…`). Next E0069, then E0070. Review after E0070.
- **in_flight:** E0068, worker dispatched 2026-12-07T14:09Z (Sonnet, low; detached `pipeline.py`, status file `E0068/attempt-01/pipeline-status.json`).
- **next_action:** record E0068 once sealed (§3): `tools/recompute_primary.py E0068 --control E0066 --control-cutoffs 0.61 0.59`; descriptive E0068 − E0065 and EMA − own raw (E0066's +0.003750). Then E0069 (rate warm start 0.004 for updates 1–69,120 on the incumbent recipe, or the batch-14 replacement if E0066's interaction resolved above +0.003 — check the E0066 result).
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote (E0067 is another sub-margin positive); optional descriptive C0002 comparators E0055, E0059, E0065 EMA and E0058.
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066's and E0067's at both (seed 7 at 0.52/0.54, seed 17 at 0.58/0.64). E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. `--extra` takes `RECORD:c7,c17`. Pre-fit projections: multiply by 1.2 (E0066 15,014 s per seed fit; E0067 15,583 s fit stage). The manifest plus `verify_seal.py` read-back is what decides sealed, not `stage` alone.
