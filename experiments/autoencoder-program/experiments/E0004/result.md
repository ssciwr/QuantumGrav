# E0004 explicit birth-gap input for the parent scorer

The birth-gap candidate achieved mean development F1 of 0.7973998. Its gain over untouched E0003 was 0.0066308 (paired 95% bootstrap interval [0.0040816, 0.0091745]). Both seeds improved, so the candidate becomes the incumbent under the registered rule, pending independent batch review. The consecutive valid non-improvement count is zero.

| Seed | E0003 F1 | Budget-matched continuation F1 | Candidate F1 | Candidate epoch / threshold | Candidate precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.7926600 | 0.7980532 | 0.7994412 | 60 / 0.40 | 0.81247 / 0.78795 |
| 17 | 0.7888782 | 0.7959814 | 0.7953585 | 58 / 0.45 | 0.81783 / 0.77561 |

The continued control gained 0.0062482 over E0003 (95% interval [0.0038408, 0.0086114]). The candidate gained 0.0003825 over the continued control (95% interval [−0.0016199, 0.0024111]) and the seeds disagreed on direction. The contribution of the 32 birth-gap weights remains unresolved. Candidate teacher-forced link NLL was 138.5015 and 140.2789. All 768 selected predictions were valid ordered covers, with zero exact matches. Candidate fits took about 12.9 seconds each and median warm inference took 48–50 ms per 64-graph batch.

The two fitted arms started with identical scores, losses, and predictions and shared 720 actual minibatches per seed. The new zero-initialized weights received nonzero gradients. Frozen parameters stayed fixed. Swapping scoring targets left predictions unchanged with fixed codes. Reloading selected checkpoints into newly constructed models reproduced predictions exactly. The worker reported no protocol deviations.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0004/attempt-01/` contains 34 files. Its `artifact-manifest.json` digest is `498944ed176386588d01c7936422f4c92860f898fc50c86edcfd29cee40693f2`. The promoted checkpoints at `7/candidate/checkpoint.pt` and `17/candidate/checkpoint.pt` have digests `709b2daf19a11488599155ec24b219dad6351f89ee9b2662b0e94f5ff4851842` and `dd56525b1729f7f2063540f08ecd780b015bd14a803854804f72dca5b08d9d99`. Reload them with the `birth_gap_scorer` constructor in [run_experiment.py](run_experiment.py).

The worker executed `/bin/bash experiments/autoencoder-program/experiments/E0004/run_attempt.sh` from the audit worktree. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight. The [registered plan](plan.md) records the data, settings and selection rules.
