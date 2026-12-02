# Autoencoder research ledger

The campaign measures mean per-graph ordered cover-link F1 in free decoding on the original 64 development graphs. The original 384 training graphs are the fitting cohort. The pilot test results are historical. The final confirmation cohort has yet to be drawn.

| Record | Decision | Development F1 | Consecutive valid non-improvements | Review batch |
| --- | --- | ---: | ---: | --- |
| [B0000](baseline/README.md) | Reproduced and locked the initial nonlinear reference | 0.7568212 | 0 | Baseline outside the count |
| [E0001](experiments/E0001/result.md) | Score-ordered parent selection regressed | 0.7426716 | 1 | Pending, 1 of 5 |

The B0000 paired dot-product comparison averaged 0.6987679 F1. The nonlinear gain was 0.0580534 (paired 95% bootstrap interval [0.0528397, 0.0634930]). Two seeds, 7 and 17, share the same development recipients. Checkpoint and threshold selection used development scores. The current incumbent is B0000 with seed 7 at epoch 120 and threshold 0.44, and seed 17 at epoch 118 and threshold 0.50.

The verified external archive for B0000 is `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/B0000/attempt-01/`. The `artifact-manifest.json` digest is `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`. The [registered handoff](B0000-plan.md) records the protocol and reference targets. Use Git history for record publication commits.
