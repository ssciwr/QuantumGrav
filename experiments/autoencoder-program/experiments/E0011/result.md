# E0011 continue the E0009 encoder without a recipe change

Another 60 epochs of the E0009 recipe raised mean free ordered cover-link F1 to 0.8319997 on development. The gain was 0.0091437 (paired 95% bootstrap interval [0.0069650, 0.0112337]). Both seeds improved. E0011 becomes incumbent under the registered rule pending independent review, resetting the consecutive valid non-improvement count to zero.

| Seed | E0009 F1 | Continued F1 | Gain | Selected epoch / threshold | Precision / recall |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8258448 | 0.8351888 | 0.0093440 | 60 / 0.48 | 0.86602 / 0.80752 |
| 17 | 0.8198674 | 0.8288107 | 0.0089433 | 52 / 0.53 | 0.86307 / 0.79863 |

The candidate matched-minus-shuffled gain was 0.7034804 (95% interval [0.6924652, 0.7144359]). Candidate link NLL was 115.7686 and 120.6831. All 512 selected covers were valid ordered reductions, with zero exact matches. Each seed completed one fit and 720 updates in the E0009 order. Fit times were 14.79 and 14.59 seconds. At epoch zero the live validation vector and checkpoint mean matched the reference exactly for both seeds. Perturbing the encoder distinguished live from stale codes, and starting weights were restored before fitting. Cached likelihood, historical sequential diagnostics, target substitution and strict reload passed. The launcher initially used an incorrect main-checkout path and stopped before data access. The failed launcher and log were preserved, and the corrected launch completed the registered run.

The [plan](plan.md) was pushed before execution at `88a1402`. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0011/attempt-01/` contains 42 artifacts, including the exact launch bytes, commands, actual traces and timing. Its `artifact-manifest.json` digest is `7a3e28a718ab45bf42570ac8d7bd2ee54e4f5885de1288869a4a460c3331705d`. The promoted checkpoints at `7/candidate/checkpoint.pt` and `17/candidate/checkpoint.pt` have digests `8e4849e2031d4cfc10a4fa30c35ee7c3a0210ac8017caf4512ddc506cc3561a5` and `45a41fd0838fa78f1406771966c4afb301f929fd94fd3c5457c4d2c9e2e91119`.
