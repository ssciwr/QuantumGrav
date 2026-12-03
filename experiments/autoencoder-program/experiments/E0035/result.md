# E0035 late linear learning-rate decay at a fixed update budget

Late linear decay raised mean development free ordered cover-link F1 from 0.8948696 to 0.8964289. The paired gain was **0.0015593** (95% interval [−0.0001390, 0.0032457]). Both seeds improved, but the mean fell short of the 0.005 promotion threshold and the interval included zero. E0033 remains incumbent. This valid result raises the consecutive non-improvement count to two.

| Seed | E0033 raw F1 | E0035 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8941284 | 0.8965082 | +0.0023798 | 1,436 / 0.58 | 0.8956160 / 1,429 / 0.55 |
| 17 | 0.8956108 | 0.8963497 | +0.0007388 | 1,419 / 0.56 | 0.8955443 / 1,419 / 0.57 |

Both candidates reproduced E0033's raw hashes and raw and EMA development NLL at all 1,321 looks up to and including update 15,840. Each of the 15 initialized Adam states reported step 15,840 at the branch. Both continued with the same moments and decay from rate 0.001 to zero over the final 1,440 optimizer calls. The complete batch and original/dual traces, development recipients and 1,441 selection looks matched the control. Frozen tensors, archived cutoff grids, callback equivalence, free target substitution and cover validity passed. The pilot test payloads stayed unused.

Candidate EMA minus E0033 raw was 0.0007105 [−0.0007733, 0.0021999]. EMA minus its own raw was −0.0008488 [−0.0018687, 0.0001894]. Raw matched minus shuffled was 0.7650790 [0.7570003, 0.7732798]. Split-half cutoff cross-fitting gave 0.0018694 [0.0002118, 0.0035890] against E0033 raw. Leave-one-out cutoff calibration gave 0.0021502 [0.0004043, 0.0038495]. Both diagnostics held the development-selected checkpoints fixed. The median raw development NLL over looks 1,320–1,440 fell from 76.4441 to 75.1627 for seed 7 and from 75.1219 to 73.7185 for seed 17.

The [plan](plan.md) was pushed at the launch commit `34a6e6b`, whose parent `3cb0f1f` is the plan's stated base. The parallel fits took 601.3 and 599.1 seconds, with 854.6 seconds through scoring. [Batch 07](../../reviews/batch-07.md) cleared the result with one verification omission. The runner logged the 15 live step counts at the branch and all 17,280 optimizer calls, but omitted the final direct per-parameter step counts. The scalar probe reached 17,280. The archived `README.txt` carries a copied E0034 label. The manifest and experiment metadata identify E0035.

The verified `E0035/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/` has SHA-256 `9fe8c93076fe97ea16155937e3d84c8ad61dd2d1ba87beebb5cdc85294ad6522`. It covers 103 artifacts totaling 19,269,247 bytes, including optimizer and equivalence logs, the paired summary, launch snapshots, selected checkpoints and per-graph grids. The successful runner SHA-256 is `ed5ea96ea8f1e51cc4e1bce4bdd81568fbb5744d9e6dacf1f6754505fc751b1e`.
