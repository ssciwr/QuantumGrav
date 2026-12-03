# E0034 AdamW at E0033's update budget

AdamW with weight decay 0.01 yielded mean development free ordered cover-link F1 of 0.8937927 versus 0.8948696 for E0033 Adam. The paired difference was **−0.0010769** (95% interval [−0.0028298, 0.0006555]), with lower F1 in both seeds. E0033 remains incumbent. This valid result raises the consecutive non-improvement count to one.

| Seed | E0033 raw F1 | E0034 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8941284 | 0.8937204 | −0.0004079 | 1,425 / 0.61 | 0.8949950 / 1,440 / 0.55 |
| 17 | 0.8956108 | 0.8938650 | −0.0017459 | 1,389 / 0.59 | 0.8959920 / 1,440 / 0.52 |

Both seeds started from E0023 and matched E0033's 3,072 training graphs, 17,280 updates, 1,441 development looks, and exact ordered batch and original/dual traces. AdamW used one group at rate 0.001 with decay 0.01 on all E0033 trainable parameters, including biases. Both 24-update Adam probes exactly reproduced E0033's state hashes and raw/EMA validation NLL. Both raw control cutoff grids reproduced the archive bit for bit. Optimizer settings, frozen tensors, validation callback equivalence, checkpoint and cutoff ties, free target substitution, and ordered-cover validity passed. The pilot test payloads stayed unused.

The paired EMA difference from E0033 raw was 0.0006239 [−0.0013332, 0.0025479]. EMA minus its own raw was 0.0017008 [−0.0000127, 0.0034330], and raw matched minus shuffled was 0.7625299 [0.7540840, 0.7711077]. Threshold-only split-half cross-fitting gave −0.0010563 [−0.0029519, 0.0009248] against E0033 raw. Leave-one-out cutoff calibration gave −0.0009618 [−0.0027227, 0.0007960]. These diagnostics held the selected checkpoints fixed. At looks 1,320–1,440, median development NLL was 77.4917 versus 76.4441 for seed 7 and 75.5002 versus 75.1219 for seed 17.

The [registered plan](plan.md) was pushed at `4b5a704`. Two setup failures and a preflight source-pattern assertion failure after a 24-update Adam control probe were preserved and corrected before either AdamW fit. The fit times were 748.4 and 746.4 seconds in parallel. The full record finished in 1,271.7 seconds. [Batch 07](../../reviews/batch-07.md) cleared this development result.

The verified `E0034/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/` has SHA-256 `63f9658f31238ee021b237792f5db434ee9ac2650f1afe0988f2fcca44c79f68`. It covers 130 artifacts totaling 19,605,704 bytes, including executed launch code and commands, the paired summary, optimizer traces, checkpoints and per-graph grids. The successful runner SHA-256 is `eb67480379d9595ddf815e6e18d4c7e5d2709cbaad02eb5eea11e7cdaa870cdd`.
