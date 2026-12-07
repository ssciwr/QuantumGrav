# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by scheduled coordinator session since 2026-12-07T13:08Z
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528417. Manifest `019d7015…`.
- **count:** 0 of 15 (reset by E0066's promotion)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 done (promoted); E0067 in flight, then E0068–E0070. Review after E0070.
- **in_flight:** E0067 scoring and sealing, worker dispatched 2026-12-07T12:07Z (sonnet, low, background). Registered at `5fadf6c` (plan SHA-256 `30933644…`). Both fits finished cleanly at ~11:33Z (exit 0; 15,446 s seed 7, 15,453 s seed 17; projection 22,309 s). The worker runs `launch.py score`, `analysis_extra.py`, writes `worker-report.md` (four deviations: raw-mean tolerance 1e-7 with `smoke-test-failed-01`; RNG restored on resume; smoke `analysis-extra.json` lacks its non-evidential marker; scoring/sealing by a second worker), then `seal.py` and `verify_seal.py`, and sets `pipeline-status.json` stage `sealed` or `failed_sealed`. No pipeline PID: the worker runs scoring in-process.
- **next_action:** record E0067 once sealed (§3): control and matched reference E0066 EMA at 0.61/0.59; raw secondary E0066 raw at 0.54/0.57. Status rules: `stage: worker` less than 3 h after dispatch is still running; after that with no seal, dead → `WAITING_FOR_USER`.
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote; optional descriptive C0002 comparators E0055, E0059 and E0065 EMA (now also E0058).
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066's at both. E0059's seed-17 grids are in `*-score-retry-02/` directories, so `recompute_primary.py --extra E0059` fails; compute against those paths directly. Pre-fit projections: multiply by 1.2 (E0066's held: 15,090 s actual; E0067's: 15,453 s).
