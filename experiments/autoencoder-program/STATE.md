# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by coordinator session since 2026-12-07T12:07Z (E0067 scoring dispatch)
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528417. Manifest `019d7015…`.
- **count:** 0 of 15 (reset by E0066's promotion)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 done (promoted); next E0067, then E0068–E0070. Review after E0070.
- **in_flight:** E0067, registered at `5fadf6c` (plan SHA-256 `30933644…`). Preflight passed. The real fit was launched detached at 2026-12-07T07:13Z (launcher PID 17703; fit PIDs 17725 for seed 7 and 17748 for seed 17), expected to end around 11:30–12:00Z. The worker then stopped, blocked by a tool outage, before scoring and sealing. Its pre-launch notes are in its hand-back and the attempt directory: two deviations so far. First, the plan's E0066 raw mean 0.9528417 is a rounding of 0.95284163; the tolerance was set to 1e-7, and the failed smoke run is preserved as `smoke-test-failed-01`. Second, the global RNG state is restored on resume. The projection was 22,309 s after ×1.2.
- **next_action:** finish E0067 (exception to CYCLE.md's in-flight check; there is no `pipeline-status.json`).
  - While PID 17725 or 17748 is alive (`kill -0`), end at once.
  - Once both have exited, check `E0067/attempt-01/logs/fit-seed-{7,17}.log` and the fit outputs. If a fit ended without its outputs or with an error other than a recorded non-finite failure, set `WAITING_FOR_USER` ("E0067's fit died; how to proceed?").
  - Otherwise take the lock and dispatch a fresh worker (sonnet, low, background) to finish **without refitting**. It runs `.venv/bin/python -B experiments/autoencoder-program/experiments/E0067/launch.py score`, then `analysis_extra.py <attempt dir>`, then writes `worker-report.md` (including the two deviations above, and the smoke-test `analysis-extra.json`, which lacks its non-evidential marker), then `seal.py <attempt dir> > <file outside attempt dir>`, then `verify_seal.py`. Scoring takes minutes, so it may run in the worker itself; it writes `pipeline-status.json` stage `sealed` or `failed_sealed` when done.
  - Hand over with `next_action`: record E0067 once sealed (control and matched reference E0066 EMA at 0.61/0.59; raw secondary E0066 raw at 0.54/0.57).
  - If nothing is sealed by 2026-12-07T19:00Z, set `WAITING_FOR_USER`.
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote; optional descriptive C0002 comparators E0055, E0059 and E0065 EMA (now also E0058).
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066's at both. E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. Pre-fit projections: multiply by 1.2 (E0066's held: 15,090 s actual).
