# Coordinator state

Replaced in full at every hand-over. Procedure: [CYCLE.md](CYCLE.md).

- **status:** RUNNING
- **lock:** free
- **incumbent:** E0066 EMA, development F1 0.9565918. Seed 7 look 2817 cutoff 0.61 (`a14b38b6…`), seed 17 look 2837 cutoff 0.59 (`d49f7eaa…`). Raw secondary: E0066 raw, seed 7 look 2697 cutoff 0.54 (`c19c9542…`), seed 17 look 2877 cutoff 0.57 (`c5a3bb10…`), F1 0.9528416 (exact 0.95284163). Manifest `019d7015…`.
- **count:** 4 of 15 (E0067, E0068, E0069, E0070)
- **batch:** 14 reviewed and published at `0b967a6` ([review](reviews/batch-14.md): all five cleared with text corrections, no leakage, count 4 confirmed). Batch 15 registered in [proposals/batch-15.md](proposals/batch-15.md); no batch-15 record yet.
- **in_flight:** none
- **next_action:** register and dispatch E0071 (§2): E0070's end state (`6c76f5ea…`, `a506d69c…`) resumed for updates 552,961–829,440 at Adam 0.001 on E0067/E0070's 12,288-graph stream (passes 721–1,440 of `randperm(12288)` from `manual_seed(20261215 + seed)`), looks 2,881–4,320, selection over 4,321 looks; promotion against E0066 EMA, matched reference E0070. Apply batch 15's standing additions (gates are not relaxed; feasibility check of every registered equality; global RNG restored and gated on resume; nothing deleted or written to system temp; common-cutoff primary and end-of-budget slopes reported). Base the plan on E0070's plan and runner.
- **open items for the user (not blocking):** the 0.005 margin (review recommends keeping it; any change registered prospectively at a batch boundary); optional C0002 comparators (recommended E0058 EMA and the best sub-margin state; optional E0055; C0002 checked against train-extra-03 too); early stop after batch 15 if E0071 does not beat E0070. Batch 15's conditional branch (b) and the E0075 fallback require putting the early-stop question to the user.
- **notes:** curve cutoffs differ by record: E0058's and E0065's sealed curves are at 0.54/0.64, E0059's at 0.52/0.58, E0066–E0070's at both (seed 7 at 0.52/0.54, seed 17 at 0.58/0.64). E0059's seed-17 grids are only in `*-score-retry-02/`. `recompute_primary.py` takes several extras under one `--extra` flag (`--extra A:c7,c17 B:c7,c17`); a repeated flag overrides. E0070 selections: seed 7 look 2851 cutoff 0.52 (`23e7ff2e…`), seed 17 look 2864 cutoff 0.65 (`802f8c5d…`); mean 0.9592137. Manifests: E0067 `4757bc3d…`, E0068 `2674df0f…`, E0069 `6d6ba6a1…`, E0070 `1a414a8f…`. The manifest plus `verify_seal.py` read-back is what decides sealed, not `stage` alone.
