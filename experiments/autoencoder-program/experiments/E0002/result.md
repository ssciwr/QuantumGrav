# E0002 joint refinement of the encoder and nonlinear scorer

Joint refinement raised the mean free ordered cover-link F1 to 0.7784065. The gain over B0000 was 0.0215853 (paired 95% bootstrap interval [0.0176787, 0.0254698]), with gains of 0.0202585 and 0.0229121 in the two seeds. E0002 becomes the incumbent pending independent batch review. The consecutive valid non-improvement count resets to zero.

| Seed | B0000 F1 | Frozen continuation F1 | Joint F1 | Joint epoch / threshold | Joint precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.7600284 | 0.7604779 | 0.7802869 | 58 / 0.53 | 0.79902 / 0.76369 |
| 17 | 0.7536141 | 0.7553755 | 0.7765262 | 59 / 0.52 | 0.80621 / 0.75038 |

Joint refinement gained 0.0204798 over the budget-matched frozen continuation (95% interval [0.0168619, 0.0240393]). Frozen continuation gained 0.0011055 over B0000 (95% interval [−0.0008990, 0.0030759]). Joint matched codes outscored their no-self shuffled control by 0.6505413 (95% interval [0.6397075, 0.6610203]). Joint teacher-forced link NLL was 147.5247 and 147.8825. All 768 matched and shuffled predictions were valid ordered covers, with zero exact matches. Joint fits took 8.50 and 8.72 seconds, and warm 64-graph inference medians were approximately 48 ms.

Both continued arms used the same 720 actual minibatches per seed. They started with equal states, losses, and predictions. The base decoder and global latent stayed fixed, the frozen-control encoder stayed fixed, and both joint encoder layers received gradients and updated. The cached and original batched likelihood checks agreed exactly on both folds, and the historical sequential check passed. Swapping scoring targets left predictions unchanged with fixed codes. The worker reported no protocol deviations.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0002/attempt-01/` contains 34 files. Its `artifact-manifest.json` digest is `46fde9d8f9b16765cd8aeb7b6eaf12094b9c26c8737e24c703ea668d7aaedd14`. The joint checkpoints at `7/joint/checkpoint.pt` and `17/joint/checkpoint.pt` have digests `6c6b86c52f8be66b4ad7424b2f6e5a797e00dca7f1e320933549a6b4cc486355` and `b9f5ac8ca27cbff1e6a5f2f20f402aa3b6aa701f259520eb1396a864659004d8`, respectively.

The worker executed `/bin/bash /private/tmp/quantumgrav-autoencoder-audit-fixes/experiments/autoencoder-program/experiments/E0002/run_attempt.sh` on the registered base. The external `commands.txt` records the exact child commands. Reproduction requires a new external attempt after storage preflight. The [registered plan](plan.md) records the data, settings, and selection rules.
