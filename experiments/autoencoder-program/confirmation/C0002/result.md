# C0002 fresh confirmation: result and closing report

**Confirmed.** E0073 EMA, the program's final candidate, scored **0.961861** [0.959561, 0.964093] in free ordered cover-link F1 on 256 fresh graphs, against 0.9620315 on the 64 development graphs (−0.00017). The primary, E0073 EMA − B0000, is **+0.213792** [0.209586, 0.217975]: positive on both seeds, with the lower endpoint far above zero. C0002 was drawn once and scored once under the [freeze](freeze.md), which fixed the final candidate before the draw. Nothing here is used for selection, and no outcome below changes the final candidate.

## Run

- **Inputs.** Freeze commit `c271029` (`freeze.md` `a9992b62…`); launch commit `46649ef`; runner `run_confirmation.py` `bcea515d…`, `gen.sh` `f6182675…`, bound to preflight-02 (`preflight.json` `d272bbf2…`).
- **Draw.** At 2026-12-18T12:19:07Z the runner drew base seed **236,036,634** with `secrets.randbelow(1999000001) + 1000000` and recorded it before generation. Seeds 236,036,635–236,036,890 gave 256 graphs of 64 atoms.
- **Generator.** E0039's `generate.jl` with CausalSets.jl `67c21ae`, on the host's Julia 1.13.2.
- **Execution.** One launch, about 40 s from draw to seal. There was no resume and no redraw.
- **Path to the draw.** C0002 ran on the user's go-ahead of 2026-12-18, after these steps:
  - a no-draw preflight that replayed all ten policy-seed pairs exactly on the development graphs;
  - two non-evidential 8-graph smoke runs;
  - pre-draw audit 1, which returned NOT CLEARED with three blocking failure-, resume- and redraw-handling findings, since fixed;
  - pre-draw audit 2, which returned CLEARED FOR DRAW.

  See [execution-notes.md](execution-notes.md).
- **Roles.** Coordinator: Claude Opus 5.5. Runner completion and fixes: Claude Sonnet 5.5 at `low`. Both audits: fresh read-only Claude Opus 5.5 subagents at `xhigh`.

## Data checks (all passed)

- **Thread invariance and validity.** The thread-invariance check passed, and all 256 covers are valid.
- **Overlap.** By ordered-cover and dual fingerprint, the cohort shares no graph with the 512 pilot graphs (split-file fingerprints only), train-extra-01 to -05, or A0001's 256 graphs. It contains no duplicates and no self-duals.
- **KS against the 384 pilot training graphs.** Link count p = 0.915, maximum in-degree p = 0.9997, maximum out-degree p = 0.354, longest chain p = 1.0.

## Scores

All values are seed-averaged per graph, with a graph-paired bootstrap: `default_rng(20261202)`, 10,000 resamples of `integers(0, 256, 256)`, 95% percentile intervals.

| Policy | C0002 F1 [95% interval] | Seed 7 / 17 | Development | C0002 − development |
| --- | --- | --- | ---: | ---: |
| **E0073 EMA (final candidate)** | **0.961861** [0.959561, 0.964093] | 0.962061 / 0.961662 | 0.9620315 | −0.000170 |
| B0000 (initial reference) | 0.748070 [0.743741, 0.752310] | 0.747598 / 0.748541 | 0.7568212 | −0.008751 |
| E0066 EMA (comparator) | 0.957142 [0.954675, 0.959603] | 0.957671 / 0.956612 | 0.9565918 | +0.000550 |
| E0058 EMA (comparator) | 0.952129 [0.949422, 0.954874] | 0.950661 / 0.953597 | 0.9503455 | +0.001783 |
| E0080 EMA (comparator) | 0.962926 [0.960590, 0.965232] | 0.962733 / 0.963120 | 0.9635859 | −0.000660 |

All 2,560 rollouts produced valid covers. The shuffled-code control (E0073 EMA, codes shifted by one graph) gave matched − shuffled of +0.831 on both seeds, well above the ratified 0.3 flag.

| Contrast | C0002 [95% interval] | Seeds 7 / 17 | Graphs favouring first / second | Development |
| --- | --- | --- | --- | ---: |
| **E0073 − B0000 (primary)** | **+0.213792** [0.209586, 0.217975] | +0.214463 / +0.213120 | — | +0.205210 |
| E0073 − E0066 | +0.004720 [0.003755, 0.005694] | +0.004390 / +0.005050 | 187 / 67 | +0.005440 |
| E0066 − E0058 | +0.005013 [0.003577, 0.006410] | +0.007010 / +0.003016 | 173 / 83 | +0.006246 |
| E0080 − E0073 | +0.001065 [0.000264, 0.001864] | +0.000672 / +0.001458 | 144 / 110 | +0.001554 |

The coordinator recomputed every mean, contrast and interval above from `scores/per_graph_rows.csv`, and all reproduced exactly. The runner's independent rescore from the archived cover tensors agrees within 1e-6.

## Reading

- **The final candidate's development level holds on fresh graphs.** E0073 EMA lost 0.00017, well inside its ±0.0023 interval. B0000, which was never iterated on, lost 0.0088. So about 80 records reusing the 64 development graphs left no measurable optimism in E0073's level. A single cohort cannot separate a shared cohort offset from model-specific optimism, as A0001 noted.
- **The last two promotions replicate.** Both are resolved above zero on both seeds, with point estimates within about 0.001 of their development values:
  - E0073 over E0066: +0.0047 against +0.0054 on development;
  - E0066 over E0058: +0.0050 against +0.0062.

  Against the 0.005 margin, E0073 − E0066's interval [0.0038, 0.0057] contains it, and so does E0066 − E0058's. Both promotions were narrow on development, and on fresh graphs they are about at the margin, close to batch 15's conditional estimate for E0073 (+0.0040).
- **The incumbent lineage's sub-margin continuation also holds.** E0080 − E0073 is +0.0011 [0.0003, 0.0019] on fresh graphs, both seeds positive, against +0.0016 on development. It is resolved above zero and far below the 0.005 margin, so the decision not to promote E0080 stands. E0080 remains a descriptive comparator and does not replace E0073 (freeze).
- **Caveats** (pre-draw audit 1 N8, audit 2 R13):
  - The intervals cover graph sampling only. They are conditional on the two fixed checkpoints per policy and do not include retraining variance.
  - Development values carry selection optimism. The smoke results (16 graphs) are not evidence and are not cited.

## Closing report

The continuous autoencoder program on `autoencoder-audit-fixes` ends here.
- **Stop.** The user stopped development on 2026-12-18 after the batch-16 review, with the count at 7 after E0073's promotion on 2026-12-12.
- **Final candidate.** E0073 EMA, which reconstructs directed cover links from the 64 × 16 code by free greedy rollout.
- **Results.** It scores 0.9620 on development and **0.9619 on 256 fresh confirmation graphs**, against 0.748 for the initial nonlinear reference B0000 on the same graphs.
- **Earlier audit.** A0001 confirmed E0055's level on fresh graphs on 2026-12-05.
- **Open items for the user**, none affecting this result:
  - which role file governs the model effort (`AGENTS.md` `high` against `CYCLE.md` `low`);
  - the deferred latent-bottleneck track (user note of 2026-12-04).

## Archive

The coordinator re-hashed every listed artifact under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`:
- `C0002/attempt-01/artifact-manifest.json`, SHA-256 `8627b2c5b4ee3accb97e33b2feb0efcdb54831658b4887310f6ccd63cc92da50`. Status `complete`, 38 artifacts, 1,052,530 bytes, freeze and launch commits recorded.
- `data/confirmation-02/artifact-manifest.json`, SHA-256 `c3ed8daa1f187ae6ac15229facaed177bb322cbebce45f760084ff6bb51b52f6` (2 artifacts).
- Audits: `C0002/pre-draw-audit/audit.md` (NOT CLEARED) and `C0002/pre-draw-audit-2/audit.md` (CLEARED FOR DRAW).
- Preflights `C0002/preflight-01/` and `C0002/preflight-02/`; smoke runs `C0002/smoke-01/` and `C0002/smoke-02/` (non-evidential).

The confirmation seeds 236,036,635–236,036,890 are spent. Never redraw or rescore C0002.
