# E0006 continued fitting with the incumbent recipe

An additional 60 epochs of the E0004 recipe increased mean development F1 to 0.8043346, up 0.0069347 (paired 95% bootstrap interval [0.0045476, 0.0092848]). Both seeds improved. E0006 becomes the incumbent under the registered rule, pending the second independent batch review. The consecutive valid non-improvement count resets to zero.

| Seed | E0004 F1 | Continued F1 | Paired gain | Selected epoch / threshold | Continued precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.7994412 | 0.8078082 | 0.0083670 | 57 / 0.41 | 0.82507 / 0.79241 |
| 17 | 0.7953585 | 0.8008609 | 0.0055024 | 58 / 0.43 | 0.81929 / 0.78465 |

The continued candidate's matched-minus-shuffled F1 was 0.6739228 (95% interval [0.6625083, 0.6853177]). Teacher-forced link NLL was 134.4773 and 136.9317. All 512 selected covers were valid ordered reductions, with zero exact matches. Fits took 13.92 and 14.39 seconds and median warm inference took about 50 ms per 64-graph batch.

The reference replay matched both locked scores. Both continuations used 720 updates in the E0004 minibatch order and preserved the frozen base decoder and global latent. Cached and original likelihoods agreed exactly and the sequential diagnostic passed. Swapping scoring targets and reloading checkpoints preserved predictions. The worker reported no protocol deviations.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0006/attempt-01/` contains 24 listed artifacts. Its `artifact-manifest.json` digest is `265b2882ff2eef0cab34fcb2da17687a0a425f012e01a3f01b876baba07d620b`. The promoted checkpoints at `7/candidate/checkpoint.pt` and `17/candidate/checkpoint.pt` have digests `95a43562ef69bbf80059c0edd7d2c986bfd7c80b5a684bc328750b1f033b2f0c` and `a96051a7509415beebd91d94c3437b7ca27c0cc906aa61c1199c3bb91221a773`.

[The plan](plan.md) was committed and pushed before launch as `85d9af1647aef33529c36a2f02133585ccab87c3`, SHA-256 `e0fabf21e2b1943f84edd0c0d6d1bca074e97ca080ab6aed89abb3cb41482592`. The worker executed `/bin/bash /private/tmp/quantumgrav-autoencoder-audit-fixes/experiments/autoencoder-program/experiments/E0006/run_attempt.sh`. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight.
