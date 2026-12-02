# E0013 soft ordered cover-link F1 training term

Adding the soft F1 penalty yielded mean development F1 of 0.8346054, a gain of 0.0026057 over E0011 (paired 95% interval [0.000623, 0.004626]). Both seeds improved, but the gain fell below the registered 0.005 bar. E0011 stays incumbent. The consecutive valid non-improvement count advances to two, pending independent review.

| Seed | E0011 F1 | Equal-budget continuation F1 | Soft F1 candidate F1 | Candidate epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8351888 | 0.8390453 | 0.8365668 | 60 / 0.54 |
| 17 | 0.8288107 | 0.8334121 | 0.8326441 | 56 / 0.58 |

The candidate trailed the equal-budget control by 0.0016233 (95% interval [−0.003503, 0.000352]). The control improved 0.0042290 over E0011 (95% interval [0.001879, 0.006661]). The budget-matched result provides no evidence of a benefit from the registered soft F1 term. All four fits completed exactly 720 updates. Synthetic and real objective checks, current-code checkpoint diagnostics, strict reload, target substitution and validity checks passed. Candidate matched-minus-shuffled F1 was 0.706629 (95% interval [0.696326, 0.716907]).

The [plan](plan.md) was pushed at `05ac49d` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0013/attempt-01/` contains 55 artifacts, including exact launch bytes, commands, actual traces and timing. Its `artifact-manifest.json` digest is `3b57506401edd5c5821da4cebd5d79550750e3a57c3c7fc3d472c7cebd100f63`. Control checkpoint digests are `d9b684dc061c93b5a272ac649cdbfcb7715eaeb6b3baaa432846c74a3bda7f7c` (seed 7, epoch 58, cutoff 0.51) and `42e5a68841b0d5a6cbdc0f1eaff34d9e46277ff042c4d230ae5b072d603b8a4d` (seed 17, epoch 56, cutoff 0.53). Runtime was 104.3 seconds. No protocol deviations were reported.
