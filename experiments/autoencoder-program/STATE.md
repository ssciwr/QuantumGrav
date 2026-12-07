# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session, since 2026-12-07T14:07Z
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416 (exact 0.95284163; write 0.9528416 in plans, not 0.9528417). Manifest `019d7015…`.
- **count:** 1 of 15 (E0067)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 promoted; E0067 recorded at `63386c6` (+0.001032, unresolved, both seeds positive → in Q14). Next E0068, then E0069, E0070. Review after E0070.
- **in_flight:** none
- **next_action:** register and dispatch E0068 (§2): second-half rate 0.001, branched from E0065's end state with E0066's stream (E0059-trace gates as in E0066); matched reference and control E0066 EMA at 0.61/0.59; raw secondary E0066 raw at 0.54/0.57. Base on E0066's `run_experiment.py` (`e69e240c…`) and E0067's plan structure. Use the CYCLE.md worker template (detached `pipeline.py`, status file).
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote (E0067 is another sub-margin positive); optional descriptive C0002 comparators E0055, E0059, E0065 EMA and E0058.
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066's and E0067's at both (seed 7 at 0.52/0.54, seed 17 at 0.58/0.64). E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. `--extra` takes `RECORD:c7,c17` (e.g. `E0065:0.61,0.60`). Pre-fit projections: multiply by 1.2 (E0066 15,090 s actual; E0067 15,583 s fit stage). E0067's worker left `stage: worker` after sealing; the manifest plus `verify_seal.py` read-back is what decides sealed.
