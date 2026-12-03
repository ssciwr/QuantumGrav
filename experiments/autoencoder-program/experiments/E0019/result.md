# E0019 continue the standard E0018 control

Further standard-rate fitting achieved mean development F1 of 0.8525616. The gain over E0017 was 0.0074711 (paired 95% interval [0.004878, 0.010096]). Both seeds improved. E0019 becomes incumbent under the registered rule pending independent review, resetting the consecutive valid non-improvement count to zero.

| Seed | E0017 F1 | E0018 starting F1 | Continued F1 | Selected epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8469708 | 0.8543964 | 0.8562337 | 60 / 0.60 |
| 17 | 0.8432102 | 0.8462764 | 0.8488895 | 51 / 0.57 |

The additional block gained 0.0022252 over its E0018 starting checkpoints (95% interval [0.000256, 0.004226]). E0018 standard continuation had gained 0.0052460 over E0017. Each seed completed one 720-update block from exactly the signed E0018 control with the same recorded order. Cumulative planned updates since E0017 were 1,440 per seed. The selected paths retained 1,332 and 1,284 updates for seeds 7 and 17.

The preflight likelihood comparisons and fixed references matched exactly. Strict reload and target substitution passed. All 768 selected matched and donor-rotated covers across both seeds and three arms were valid ordered reductions, with zero exact matches. The worker preserved the failed pre-fit launches and confirmed zero updates before the successful launch.

The [plan](plan.md) was pushed at `f4c0f00` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0019/attempt-01/` contains 73 listed artifacts. Manifest SHA-256 `0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4`. The promoted checkpoints' digests are `a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c` for seed 7 and `50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a` for seed 17. The archive includes exact source and command snapshots, update traces, timing and paired rows. The fit and scoring run took 45.54 seconds.
