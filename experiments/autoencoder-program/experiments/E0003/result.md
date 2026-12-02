# E0003 training on negatives hidden by the true prefix

The added-penalty candidate achieved mean development F1 of 0.7907691. Its gain over untouched E0002 was 0.0123626 (paired 95% bootstrap interval [0.0093354, 0.0153444]). Both seeds improved, so the candidate becomes the incumbent under the registered rule, pending independent batch review. The consecutive valid non-improvement count is zero.

| Seed | E0002 F1 | Standard-loss continuation F1 | Candidate F1 | Candidate epoch / threshold | Candidate precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.7802869 | 0.7942117 | 0.7926600 | 57 / 0.49 | 0.81410 / 0.77364 |
| 17 | 0.7765262 | 0.7855074 | 0.7888782 | 56 / 0.45 | 0.80789 / 0.77229 |

The budget-matched control gained 0.0114531 over E0002 (95% interval [0.0084819, 0.0143627]). The candidate gained 0.0009095 over that control (95% interval [−0.0018194, 0.0036389]) and the seeds disagreed on direction. The evidence supports promotion relative to the locked incumbent and leaves the penalty's contribution uncertain. Matched candidate F1 exceeded the shuffled-code F1 of 0.12939 and 0.12876. Candidate teacher-forced link NLL was 143.0868 and 144.7424. All 768 selected predictions were valid ordered covers, with zero exact matches. Candidate fits took 11.92–12.06 seconds, and warm 64-graph inference medians were 47–49 ms.

The checks verified that all 318,210 omitted training decisions were negative cover targets and strict ancestors of observed cover parents. Cached and original likelihoods agreed exactly. Both arms used identical initialization, shared the same 720 actual minibatches per seed and preserved the frozen tensors. Swapping scoring targets left predictions unchanged with fixed codes. The worker reported no protocol deviations.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0003/attempt-01/` contains 34 files. Its `artifact-manifest.json` digest is `a1536c0670621101aea737ff174fe668c7660253298b454a4a71e7ce7f18e137`. The promoted checkpoints at `7/candidate/checkpoint.pt` and `17/candidate/checkpoint.pt` have digests `35b25d42657cac6c05cd7a491e5c13a736d7a7640e47d4ac8320033c5311c05b` and `171ec97004f00637410ae56eaba9ba3811cc280dee373b837f3e7fa12201e5af`, respectively.

The worker executed `/bin/bash experiments/autoencoder-program/experiments/E0003/run_attempt.sh` from the audit worktree. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight. The [registered plan](plan.md) records the data, settings and selection rules.
