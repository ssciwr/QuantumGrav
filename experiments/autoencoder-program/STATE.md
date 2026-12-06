# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** held by the interactive coordinator session, since 2026-12-06T10:05:00Z (E0066's worker reports there; it records E0066 and releases the lock)
- **incumbent:** E0058 EMA, development F1 0.9503455. Seed 7 look 1439 cutoff 0.52 (`512b18fc…`), seed 17 look 1376 cutoff 0.58 (`2d8ff0ef…`). Raw secondary: E0058 raw, seed 7 look 1360 cutoff 0.54, seed 17 look 1305 cutoff 0.54, F1 0.9465153.
- **count:** 7 of 15 (after E0065)
- **batch:** 14, [proposal](proposals/batch-14.md). E0066 in flight; then E0067–E0070.
- **in_flight:** E0066 (E0065's recipe resumed to 552,960 updates), plan commit `fe44a62`, plan SHA-256 `4c64522d…`, archive `E0066/attempt-01/`. The worker was briefed before the short-report rule; its report is long.
- **next_action:** record E0066. Then apply batch 14's conditional branch: if E0066 is not promoted and its primary mean is below +0.0035, set WAITING_FOR_USER with the early-stop question (stop and run C0002, or continue with E0069 and the cool-down on E0058's recipe). Otherwise register and dispatch E0067 (or re-base on E0066 if promoted).
- **open items for the user (not blocking):** the 0.005 margin makes stacked small gains hard to promote; optional descriptive C0002 comparators E0055, E0059 and E0065 EMA.
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64 (E0055's cutoffs), E0059's at 0.52/0.58. Pre-fit projections run ~15% low; multiply by 1.2.
