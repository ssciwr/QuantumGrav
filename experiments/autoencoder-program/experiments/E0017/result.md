# E0017 a second residual neighbor pass

The second residual pass yielded mean development F1 of 0.8450905. The gain over E0016 was 0.0051309 (paired 95% interval [0.0027776, 0.0076224]). Both seeds improved. E0017 becomes incumbent under the registered rule pending independent review. The consecutive valid non-improvement count is zero.

| Seed | E0016 F1 | Equal-budget continuation F1 | Candidate F1 | Candidate epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8415342 | 0.8462082 | 0.8469708 | 60 / 0.59 |
| 17 | 0.8383849 | 0.8428180 | 0.8432102 | 55 / 0.56 |

Candidate minus continued control was 0.0005774 (95% interval [−0.0013439, 0.0025923]). The continuation alone gained 0.0045536 over E0016. The checkpoint gain clears the registered bar; the extra pass's contribution remains uncertain.

Each fitted arm completed 720 updates per seed. The new zero-initialized matrix preserved the starting scores, received gradients and updated. Both seeds passed the orientation fixture, live versus stale validation, exact cached likelihood comparisons, strict reload and free target substitution. All 768 selected matched and donor-rotated covers across both seeds and three arms were valid ordered reductions, with zero exact matches. The worker saved fit durations in the final summary after scoring. It saved the checkpoints and update traces before scoring. The archived command list places the full-run command before the preflight command; the archived logs show the preflight ran first.

The [plan](plan.md) was pushed at `663bf22` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0017/attempt-01/` contains 57 listed artifacts. Manifest SHA-256 `f1d59a394d71702bba4330f9240896cfaf72192d442e961d53c9dcb01becee31`. The promoted checkpoints' digests are `a6dd5e779070919d173c5b0e4a9f0650727c64dea60e64ed9201bc2e68473102` for seed 7 and `423fecfdab8440d4a6df371aba483277f49ffff7122811b59ea92de99746904e` for seed 17.
