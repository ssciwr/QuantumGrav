# E0020 graph-shared code-channel dropout

Both dropout candidates selected epoch zero. Their free covers and development F1 matched E0019 exactly, at mean 0.8525616. The paired change was 0.0000000 (95% interval [0, 0]). E0019 remains incumbent. The consecutive valid non-improvement count advances to one and the fourth batch is due for independent review.

| Seed | E0019 and candidate F1 | Standard continuation F1 | Candidate epoch / threshold |
| --- | ---: | ---: | --- |
| 7 | 0.8562337 | 0.8603423 | 0 / 0.60 |
| 17 | 0.8488895 | 0.8490129 | 0 / 0.57 |

Continued control gained 0.0021160 over E0019 (95% interval [0.0001186, 0.0041654]). Candidate minus control was −0.0021160 (95% interval [−0.0041654, −0.0001186]). The unmasked checkpoint rule discarded all trained dropout states. All four fits completed 720 updates. The candidate generated one graph-shared mask per update, with approximately 5% of channels dropped. The control and scoring paths generated zero masks. Fixed-mask loss, gradient, live-code, exact state restoration, strict reload, target-substitution and ordered-cover checks passed.

The first scoring process stopped on a missing reference directory after both seed-7 fits completed. The worker preserved the original launch and failed log, verified the completed fit traces and mask counts, then resumed scoring and fitted seed 17 once. No new seed-7 fit occurred. Reconstructing the mask stream matched every archived kept/dropped count and verified RNG state without consuming extra fit draws.

The [plan](plan.md) was pushed at `0586a78` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0020/attempt-01/` contains 65 listed artifacts. Manifest SHA-256 `98dcecc455d22f4728d3ac9439a9711cb12a24ed65a7a75b4cd822ac25c698ae`. Both source snapshots, exact commands, fit traces, mask counts, timing and per-graph rows are archived.

The [independent review](../../reviews/batch-04.md) verifies a frozen diagnostic supplement correcting donor labels, shuffled NLL and control epochs. The attempt-02 manifest digest is `d9b5ba529e9d3bbb03dddf7880c8a3195e323aa002e1b1623bed85df35c5fbda`. The original seal, free predictions and paired result are unchanged.
