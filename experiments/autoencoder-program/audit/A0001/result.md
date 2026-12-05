# A0001 one-shot audit cohort: result

**Descriptive only.** This audit is never used for selection: not for promotion, set Q, cutoffs, checkpoints, the non-improvement count or the batch-12 order. It is not confirmation; C0002 keeps its own range. It was drawn once and scored once, as the [plan](plan.md) registered.

## Main finding

E0055's development level holds on fresh graphs (E0055 was the incumbent when A0001 ran; E0058 was not audited). E0055 EMA scored **0.944751** [0.942183, 0.947261] on 256 new graphs, against 0.944872 on the 64 development graphs: a difference of −0.000121 [−0.002689, +0.002389]. The older frozen models lost 0.004–0.006 on fresh graphs. Every successive gain in the chain is positive in both seeds on the audit cohort, with its interval above zero.

| Model | Audit seed 7 / 17 | Audit mean [95% interval] | Development mean | Audit − development |
| --- | --- | ---: | ---: | ---: |
| B0000 nonlinear | 0.752096 / 0.748965 | 0.750531 [0.746044, 0.755010] | 0.756821 | −0.006291 [−0.010777, −0.001811] |
| E0048 EMA | 0.918548 / 0.917607 | 0.918078 [0.915106, 0.921036] | 0.922532 | −0.004454 [−0.007426, −0.001496] |
| E0051 EMA | 0.926214 / 0.925342 | 0.925778 [0.923140, 0.928309] | 0.931284 | −0.005506 [−0.008144, −0.002975] |
| E0055 EMA | 0.943143 / 0.946358 | 0.944751 [0.942183, 0.947261] | 0.944872 | −0.000121 [−0.002689, +0.002389] |

The audit − development intervals hold the development mean fixed, so they understate the uncertainty of the gap (the 64-graph development means have intervals about ±0.005 wide).

| Contrast | Audit [95% interval] | Seeds 7 / 17 | Development |
| --- | ---: | --- | ---: |
| E0048 − B0000 | +0.167547 [0.163339, 0.171823] | +0.166452 / +0.168642 | +0.165711 |
| E0051 − E0048 | +0.007700 [0.005842, 0.009543] | +0.007666 / +0.007735 | +0.008752 |
| E0055 − E0051 | +0.018972 [0.016673, 0.021348] | +0.016929 / +0.021016 | +0.013588 |
| E0055 − E0048 | +0.026673 [0.023950, 0.029428] | +0.024595 / +0.028751 | +0.022340 |

**Reading.**
- E0055's audit mean is within 0.0001 of its development mean. E0048 and E0051 scored about 0.005 lower on fresh graphs, and so did B0000 (−0.0063), which was never iterated on. The ±0.005 development sampling interval is shared by all models, so the audit cannot separate a common cohort offset from model-specific optimism, nor exclude a few thousandths of optimism for E0055. The paired steps are the informative comparison.
- E0051's gain over E0048 replicates at about its development size. E0055's gain over E0051 is larger on fresh graphs (+0.0190 against +0.0136). Neither promotion rests on development-specific noise. The larger audit step for E0055 − E0051 is the same observation as E0051's audit shortfall, not independent evidence.
- Errors on the audit cohort fall in the same order as on development: E0055 has about 12.4 missed and 7.4 false links per graph, against 17.1 and 9.3 for E0051.

## Checks

All gates passed; no retry, redraw or rescore.
- **Inference preflight before the draw.** All eight model-seed replays on the 64 development graphs equalled the archived per-graph values exactly (maximum difference 0.0); all covers valid.
- **Digests.** All four locked manifests, eight checkpoints and the sealed runners matched.
- **Data.** CausalSets.jl clean at 67c21ae, Julia 1.13.4, E0039's `generate.jl` byte-identical. Thread invariance on the first 64 samples; 256 valid 64-atom graphs; no collision with the 12,288-graph pool, its duals or the development graphs, no duplicates or self-duals. KS against the 384 pilot training graphs: p = 0.354 (links), 0.998 (max in-degree), 0.968 (max out-degree), 0.598 (longest chain). The pilot test fold was not read.
- **Scoring.** All 2,048 rollouts gave valid covers. E0055 matched minus shuffled was +0.813935 [0.809775, 0.818021].
- **Coordinator recomputation.** From `scores/per_graph_rows.csv`, the coordinator reproduced every audit mean, contrast, interval and seed delta exactly.

## Run

A fresh Claude Sonnet 5.5 worker at low effort ran the plan from launch commit `706f826` (plan SHA-256 `7328567b490a67af1c510e5ec6b1c3906a04f31b7df59effcd3c31fe38045c58`), concurrently with E0058's fit, using 2 Julia threads and 1 torch thread. Total runtime was about 157 s. No deviation from the plan; the shuffle control rescored the same rollouts against targets rolled by one graph, as in B0000's control.

**Archive** under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`:
- `A0001/attempt-01/artifact-manifest.json`, SHA-256 `958e35f80205e2c497f62a5a67c7f0d6e4c5795958678c7acab77dcede44e060`, 48 artifacts, re-verified by the coordinator; `launch_commit` 706f826.
- `data/audit-01/artifact-manifest.json`, SHA-256 `b8b332b52691b8a3da2e0a5c2134a8dd3269f1a1e1efa00e091556504ff882b7`. Seeds 200001–200256 are now spent.
