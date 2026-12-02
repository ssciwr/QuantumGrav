# E0016 one more standard-rate continuation block

The unchanged recipe continued from each archived E0013 standard-rate control checkpoint. Both seeds completed one 60-epoch fit (720 optimizer updates) with fresh Adam at 0.001. The selected candidate gained 0.0079598 mean development free ordered cover-link F1 over E0011; seed-level gains were 0.0063454 and 0.0095742, with a paired 95% bootstrap interval [0.0055662, 0.0104132]. The mean development F1 is 0.8399596. E0016 becomes incumbent under the registered rule pending independent review, resetting the consecutive valid non-improvement count to zero.

| Seed | E0011 F1 | E0013 control F1 | E0016 F1 | Selected epoch / threshold | Eligible link NLL | Candidate checkpoint SHA-256 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| 7 | 0.8351888 | 0.8390453 | 0.8415342 | 60 / 0.56 | 108.4106 | `378e2a405116aacc30c94229101ac2a2b4c7432a21e3f48e041922143576f07c` |
| 17 | 0.8288107 | 0.8334121 | 0.8383849 | 56 / 0.52 | 115.3826 | `45c77ddad1fbcc2beea283b9e9eef05d8ec77ffb33cb445351aa41f5aa731198` |

Candidate minus E0013 control was 0.0037308 (95% interval [0.0017184, 0.0058362]). E0013 control minus E0011 was 0.0042290 (95% interval [0.0018789, 0.0066606]). The candidate matched-minus-donor-rotated F1 difference was 0.7114448 (95% interval [0.7014031, 0.7215160]). All 768 selected matched and donor-rotated covers across both seeds and three arms were valid ordered reductions, with zero exact matches. Selected teacher-forced link NLLs were 108.4106 and 115.3826. Median warm rollout times were 0.0491 and 0.0491 seconds.

The epoch-zero callbacks exactly matched each starting checkpoint scalar and per-graph reference vector for both seeds. The current-code perturbation test separated live from stale validation outputs. E0013 and E0011 references replayed at their locked thresholds within the required tolerance. Full cloned source states, update order, fixed base/global latent, strict reload, target-substitution invariance, and cached-versus-original likelihood checks passed. The archive used only the original 384 training and 64 development graphs. No test or confirmation graphs were read.

Planned total continuation since E0011 was 1,440 updates per seed (720 in E0013 plus 720 in E0016). Selected effective updates were 1,416 (696 through E0013 epoch 58, then 720 through E0016 epoch 60) for seed 7, and 1,344 (672 through E0013 epoch 56, then 672 through E0016 epoch 56) for seed 17.

The fit took 54.3 seconds including scoring and sealing. The sealed external attempt is `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0016/attempt-01/`; final archive-manifest SHA-256: `090c9627d9517e38eb125f7a18d7dd9180f5e7ba1392bfaa84cb3d1c471b4abb`. The archive contains 58 independently re-read artifacts totaling 5,475,921 bytes. The reused seal template initially labeled its provisional manifest E0011; those original bytes are preserved, and the final seal correctly labels E0016. No fit was rerun for this metadata correction. The exact fit runner and zero-update preflight runner bytes are archived with commands, traces, timing, checkpoints, and per-graph paired results.

The [registered plan](plan.md) was pushed before execution as `78bd6ae`.
