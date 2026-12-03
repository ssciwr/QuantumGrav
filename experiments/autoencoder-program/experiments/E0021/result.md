# E0021 result: further standard continuation from the E0020 control

**Decision: valid non-improvement, cleared by batch-05 review.** The candidate gained +0.0045677 mean development F1 over the E0019 incumbent. Both seeds favored it and the interval excludes zero, but the gain is below the 0.005 threshold. E0019 remains incumbent. The consecutive valid non-improvement count rises to 2.

## Run

- Handoff: [plan.md](plan.md) (SHA-256 `53923021…3559`) under [amendment.md](amendment.md) (SHA-256 `1f4ef80a…bf65`), launch HEAD `04e4674`. Worker: fresh Claude Sonnet 5.5 at low effort.
- Sources: `run_experiment.py` `5d5e73a2f0f81084c146767995e4eb5cf54a0d4b0803a1f779d19d848966fa7d`, `run_attempt.sh` `d0656230dc796181832cbf80eb9c61e71a1ed5e6bb8b017e45449c2dd3c19c7e`, `seal.py` `3e56cda08987058a744dafd64b0bd358dc0eba2dff851327c9b91ca401620c58`. It imports E0019/run_experiment.py unchanged (`3df74f63…1ab5`).
- Archive: `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0021/attempt-01/`, `artifact-manifest.json` SHA-256 `ada393e381fd2f8ed6093b4e703b85c473ab70f9efec9bbeff16a983c5e08b8d`. It lists 47 artifacts totaling 4,676,223 bytes, and every size and hash was independently read back. The fit and scoring run took 44.6 s.
- Preflight passed before fitting:
  - mount, device, capacity and write/fsync/read-back probe;
  - all manifest and checkpoint digests;
  - control epochs 49 and 56, read from the checkpoints;
  - locked F1 replay of E0019 and the E0020 control, with absolute error 0.0;
  - the epoch-zero callback against the original NLL vector (maximum error 0.0) and the saved scalar;
  - an encoder perturbation that changed the codes and validation, followed by exact weight restoration.

## Development results

Free ordered cover-link F1. Each entry gives the selected epoch / threshold, then the F1.

| Seed | Candidate | E0020 control | E0019 |
| --- | --- | --- | --- |
| 7 | 48 / 0.58 → 0.8627260 | 49 / 0.61 → 0.8603423 | 60 / 0.60 → 0.8562337 |
| 17 | 59 / 0.57 → 0.8515326 | 56 / 0.57 → 0.8490129 | 51 / 0.57 → 0.8488895 |
| Mean | 0.8571293 | 0.8546776 | 0.8525616 |

The paired contrasts average the seed deltas within each graph, then resample the 64 graphs 10,000 times with bootstrap seed 20261202.

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Candidate − E0019 (primary) | +0.0045677 | +0.0064923 | +0.0026432 | [0.0022849, 0.0069307] |
| Candidate − E0020 control | +0.0024517 | +0.0023837 | +0.0025197 | [0.0003849, 0.0045410] |
| E0020 control − E0019 | +0.0021160 | +0.0041085 | +0.0001234 | [0.0001186, 0.0041654] |
| Candidate matched − shuffled | +0.7288383 | +0.7337928 | +0.7238838 | [0.7194110, 0.7380360] |

- **Updates:** each seed executed 720 updates in the E0020 control order. Since the E0020 control, the selected checkpoints retained 576 (seed 7) and 708 (seed 17). Since E0019 they retained 1,164 and 1,380, of 1,440 planned.
- **Validity:** every arm had 64/64 valid ordered covers under both matched and shuffled codes, with zero exact matches.
- **Candidate checks:** the selected-state vector and scalar diagnostics, strict reload, sequential likelihood check and free target-substitution invariance all passed.
- **Reproduction:** the E0020 control − E0019 contrast reproduces E0020's +0.0021160.

## Deviations

- E0019's `create_model`, `train_batch` and `validation_loss` are closures inside its `main` and cannot be imported. The worker reimplemented them with the same logic, as E0020 did: eligible NLL plus 0.25 × omitted-train-negative NLL.
- The worker did not run a separate `verify_cached` train/development cache comparison. It ran the development callback against the original NLL vector and `verify_nll` on both folds. The batch-05 reviewer should check whether these are equivalent.

## Batch-05 review annotations

[Batch 05](../../reviews/batch-05.md) cleared this record. The runner hard-coded `target_substitution_predictions_unchanged`, which reflects rollout replay determinism only. The free rollout is target-free by static trace.
