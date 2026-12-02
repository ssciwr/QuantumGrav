# E0005 code-predicted parent-count cap

Capping the parent's accepted link count from a train-fitted readout reduced mean development F1 from 0.7973998 to 0.7619467. The change was −0.0354531 (paired 95% bootstrap interval [−0.0394129, −0.0316045]). Both seeds regressed. E0004 remains incumbent. The consecutive valid non-improvement count advances to one and the first batch is due for independent review.

| Seed | Control F1 | Capped F1 | Paired change | Control / capped threshold | Capped precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.7994412 | 0.7592356 | −0.0402056 | 0.40 / 0.43 | 0.83371 / 0.69788 |
| 17 | 0.7953585 | 0.7646579 | −0.0307006 | 0.45 / 0.50 | 0.84665 / 0.69782 |

Capping raised precision by 0.02123 and 0.02882 but lowered recall by 0.09007 and 0.07779. Development count MAE was 0.4920 and 0.4687, and rounded caps matched the observed count for 60.5% and 62.5% of atoms. Capped matched codes outscored shuffled codes by 0.6395506 (95% interval [0.6280836, 0.6509111]). Shared teacher-forced link NLL was 138.5015 and 140.2789. All 512 selected predictions were valid ordered covers, with zero exact matches. Median warm rollout took 29–30 ms for the control and 33–34 ms for capping.

The readout was fitted on training codes and labels with frozen scorer weights. The unrestricted cap reproduced the original control bit for bit. Synthetic checks verified newest-first ordering, zero and maximal caps, and strict thresholding. Replacing scoring targets left both caps and predictions unchanged with fixed codes. The worker reported no protocol deviations.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0005/attempt-01/` contains 20 files. Its `artifact-manifest.json` digest is `dd48b8a0706017129b4ca5b0a4b9f96d0664efcc8e20d00614ca302c146cd658`. Readout digests at `7/readout.json` and `17/readout.json` are `81372f407e5e33f5502fe186aa052eae068e31b10f371797d56673411393626a` and `77b8cd94c0a8b78d1ac7451a3eda8c71abb6cd5bfddcbf957996f13c1e15c006`, respectively.

The worker executed `/bin/bash /private/tmp/quantumgrav-autoencoder-audit-fixes/experiments/autoencoder-program/experiments/E0005/run_attempt.sh` from the audit worktree. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight. The [registered plan](plan.md) records the data, settings and selection rules.
