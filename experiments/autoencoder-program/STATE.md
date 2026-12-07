# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** free
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528417. Manifest `019d7015…`.
- **count:** 0 of 15 (reset by E0066's promotion)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 done (promoted); next E0067, then E0068–E0070. Review after E0070.
- **in_flight:** E0067, registered at `5fadf6c` (plan SHA-256 `30933644…`), worker dispatched 2026-12-07T06:50Z; archive `E0067/attempt-01/`
- **next_action:** record E0067 once sealed. **Exception to CYCLE.md's in-flight check:** E0067 was dispatched under the old procedure and writes no `pipeline-status.json`. Treat it as still running until `E0067/attempt-01/artifact-manifest.json` exists. Once that file exists and reads back, take the lock and record it per CYCLE.md §3 (control and matched reference E0066 EMA at 0.61/0.59; raw secondary E0066 raw at 0.54/0.57; report in `worker-report.md`). If there is still no manifest after 2026-12-07T19:00Z, set `WAITING_FOR_USER` ("E0067 did not seal; how to proceed?"). From E0068 on, workers launch a detached `pipeline.py` and the new status file applies.
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote; optional descriptive C0002 comparators E0055, E0059 and E0065 EMA (now also E0058).
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066's at both. E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. Pre-fit projections: multiply by 1.2 (E0066's held: 15,090 s actual).
