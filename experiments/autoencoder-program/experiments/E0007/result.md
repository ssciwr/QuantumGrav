# E0007 standard-loss continuation at matched fitting budget

The standard-loss candidate achieved 0.8014836 mean development F1 after two new blocks. The difference from locked E0006 was −0.0028509 (paired 95% bootstrap interval [−0.0058540, 0.0001459]). Seed differences were −0.0039043 and −0.0017976. E0006 stays incumbent. The consecutive valid non-improvement count advances to one.

| Planned updates since E0002 | Standard-loss F1 | Reference F1 | Paired change and 95% interval |
| ---: | ---: | ---: | --- |
| 1,440 | 0.7963337 | 0.7973998 (E0004) | −0.0010661 [−0.0037479, 0.0014795] |
| 2,160 | 0.8014836 | 0.8043346 (E0006) | −0.0028509 [−0.0058540, 0.0001459] |

The standard-loss path recovered 94.4% of E0004's and 89.0% of E0006's observed mean gains over E0002. The intervals include zero for both comparisons. The comparison measures the combined recipe at the same planned budget. Effective updates carried into the two-block comparison were 1,368 vs 1,404 in seed 7 and 1,404 vs 1,368 in seed 17. In the three-block comparison they were 2,088 vs 2,088 and 2,112 vs 2,064.

All 512 evaluated candidate covers were valid ordered reductions, with zero exact matches. Cached and original likelihoods agreed bit for bit at initialization and selection in both folds. Sequential diagnostics passed. All four 720-update traces matched the archived minibatch order. Checkpoint reload and target substitution preserved predictions. The runner verified archived locked covers, scores and cohort. Fits took 8.37–9.04 seconds per block, with warm inference of 49–51 ms per 64-graph batch.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0007/attempt-01/` contains 30 listed artifacts. Its `artifact-manifest.json` digest is `9c51ddb18d4c7068be96858ec70b94e6e3dbac7c2fbfc649a53621c1c76fb2a8`. The archive contains both blocks' weights, per-graph rows and verification evidence. Block 2 checkpoint digests are `b445063f6ac2de81a8720219a342b2f14e89347569b5d7e2a2fde634165f1515` for seed 7 and `903e093d80633084650ef867a5c70b732519ad289227a27d6fd40a10fb2b6880` for seed 17.

[The plan](plan.md) was pushed before launch as `383983421f40f2b5e8e6f463e4d7d2511620245f`, SHA-256 `761c6a9acc76ca7ddf0b2c74dd151489803cf526df6b5ee5debacd8c7a088aff`. The worker executed `/bin/bash experiments/autoencoder-program/experiments/E0007/run_attempt.sh` from the audit worktree. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight. The worker reported no deviations.
