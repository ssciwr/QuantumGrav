# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** WAITING_FOR_USER
- **lock:** held by coordinator session since 2026-12-18T12:20Z (C0002 freeze on the user's stop)
- **host:** Intel i7-8700B Mac, 64 GB RAM, `QuantumGravPy/.venv-intel` (read `QuantumGravPy/use_on_this_machine.md` before any run). `analysis/` is absent here; runners use `H0001/attempt-02/historical-shim/`. Records up to E0071 ran on arm64. Cap 72 hours, run-stage deadline 258,600 s (batch 15 amendment 2, still in force).
- **incumbent:** E0073 EMA (promoted 2026-12-12), development F1 0.9620315. Seed 7 look 4312 cutoff 0.62 (`49ad3382…`), seed 17 look 4288 cutoff 0.60 (`1ff96745…`). Raw secondary: E0073 raw, seed 7 look 4208 cutoff 0.57 (`46101785…`), seed 17 look 4124 cutoff 0.54 (`871f9133…`), F1 0.9610461. Native host grids: `E0073/attempt-02/{7,17}/{ema,raw}/grid_f1_per_graph_99_thresholds.npy` (EMA `393a7b11…`, `95872d69…`; raw `21d979a0…`, `7cbe7a47…`).
- **count:** 7 (E0074–E0080). H0001 is recorded outside the count.
- **batch:** 16 complete and reviewed ([reviews/batch-16.md](reviews/batch-16.md), published at `88d365d`; corrections 1–20 applied). [proposals/batch-17.md](proposals/batch-17.md) is contingent on the user.
- **in_flight:** none.
- **question for the user (blocking):** The batch-16 review recommends stopping now and freezing C0002 with E0073 EMA as the final candidate and B0000 as the initial reference. Stop and freeze C0002 (which then needs your go-ahead to run), or continue with the contingent batch 17 (E0081 exposure-bias fine-tuning, E0082 branch widening, closing rule replacing the 15-count stop), or continue to the 15-count stop? Also needed for the freeze: C0002 comparators (recommended E0066 EMA, E0058 EMA, and new E0080 EMA; optional E0071 EMA, E0055 EMA) and confirmation of the overlap check (pilot, train-extra-01–05, A0001).
- **next_action:** on the user's answer, set `RUNNING` and either (stop) freeze C0002 per the ledger's procedure and batch-17 proposal, or (continue) register E0081 from proposals/batch-17.md.
- **other open items for the user (not blocking):** keep the 0.005 margin (review recommends yes); which role instructions govern — `AGENTS.md` (Opus 5.5 / Sonnet 5.5 at `high`) or `AGENTS_claude.md`, `guidelines_claude.md`, `CYCLE.md` (`medium` / `low`).
- **notes:**
  - The scheduled task runs every 3 hours from 2026-12-10 (user).
  - Batch-16 review spot-checked by the coordinator: E0079's row-group training losses (`train_loss_split_vs_E0076.json`, last 12 looks new 29.06 / 29.50, train-extra-03 29.14 / 29.54, original 28.63 / 29.04) and E0080's sealed `counting.criteria` (four keys, the fourth the declared-case condition) reproduce.
  - Tooling (review findings 9/12): `tools/recompute_primary.py` hard-codes `attempt-01/` for the control and the curve key `validation_nll_by_epoch`, and cannot score a raw secondary selected in a predecessor's looks; patch a scratch copy.
  - Manifests: E0071 `73c0af6e…`, H0001 `1bfb0d3a…`, E0072 `4efdd95e…`, E0073 `f40072db…`, E0074 `4f304047…`, E0075 `27fc53d1…`, E0076 `326747d5…`, E0077 `c07d6cf0…`, E0078 `a71d1a17…`, E0079 `6bc142b1…`, E0080 `5a28996f…`; data train-extra-03 `0c1b6da9…`, -04 `fcd3e730…`, -05 `8bc58cec…`.
  - E0073's attempt-01 untracked sources in `experiments/E0073/*.py` are kept unchanged and uncommitted.
  - The manifest plus `verify_seal.py` read-back decides sealed, not `stage` alone.
