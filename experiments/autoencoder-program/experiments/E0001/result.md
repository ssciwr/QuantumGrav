# E0001 score-ordered parent selection

Score-ordered parent selection reduced mean development F1 from 0.7568212 to 0.7426716. The paired change was −0.0141496 (95% bootstrap interval [−0.0190741, −0.0096874]). Both seeds reproduced the frozen B0000 control and selected the same threshold for the candidate. The candidate regressed, so B0000 remains incumbent. This is the first consecutive valid non-improvement and the first record awaiting the five-experiment review.

| Seed | Threshold | Control F1 | Candidate F1 | Paired change | Control → candidate precision | Control → candidate recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 0.44 | 0.7600284 | 0.7443271 | −0.0157013 | 0.76632 → 0.73156 | 0.75508 → 0.75938 |
| 17 | 0.50 | 0.7536141 | 0.7410162 | −0.0125979 | 0.78149 → 0.75285 | 0.72926 → 0.73154 |

The seed-level precision loss exceeded the recall gain in both seeds. The shuffled-code paired change was −0.0011662 (95% interval [−0.0031660, 0.0009505]). The frozen scorer's shared teacher-forced link NLL was 162.5650 and 163.4419. Both policies scored zero exact ordered matches. All 512 selected matched- and shuffled-code rollouts were valid ordered covers. The priority test checked both ancestry directions, newest-first ties and strict thresholding. Replacing scoring targets left both policies' predictions identical with fixed codes. Median rollout time went from 26.88 to 52.30 ms for seed 7 and from 27.99 to 55.13 ms for seed 17, within the registered runtime guardrail.

The worker executed `/bin/bash /private/tmp/quantumgrav-autoencoder-audit-fixes/experiments/autoencoder-program/experiments/E0001/run_attempt.sh` on the registered base. The first-line invocation, expanded commands, source and input digests, per-graph rows, both threshold sweeps, priority and timing checks, and full result files are in the verified external archive. Its directory is `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0001/attempt-01/`. The `artifact-manifest.json` digest is `f211cb00b707abd055a3fa962e819e9e2ed59f76d0bd03313769c878877a6aaa`. Read `commands.txt` for direct invocation of the evaluator in a new external attempt after rerunning storage preflight. The [registered plan](plan.md) gives the locked inputs and protocol. All artifact checks passed and no protocol deviations were reported.
