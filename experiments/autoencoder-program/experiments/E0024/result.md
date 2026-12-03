# E0024 result: EMA continuation from the E0023 incumbent

**Decision: valid non-improvement, cleared by batch-05 review.** One more EMA block from E0023 gained +0.0009408 mean development F1, with interval [−0.0003092, 0.0022100], far below 0.005. E0023 remains incumbent. The consecutive valid non-improvement count rises to 1.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `6fdb02f1…b78e`) at launch HEAD `26c5d65`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `c092e08fb36e186e21f0f2ba0a86272cda4160358a93977b21c62fc5ad25c402`, byte-identical to its launch copy.
  - `run_attempt.sh` `152d4da346b38c6bef02bf5554ea363dfc7f5424335de5c739cd42b0e483b9c1`.
  - `seal.py` `7e10f99edb3188aef3188eacc24747805a18ad8ee6c0f9fc94db55a93caa0ac8`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0024/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `9b1f20176e1b4221402089abbe5b3891523b8101a206f0377869da6af2fc3735`. It lists 54 artifacts (4,937,632 bytes), all read back.
  - EMA checkpoints: `7/candidate/checkpoint.pt` `5944c1df…9115` and `17/candidate/checkpoint.pt` `e8c115ab…9b1b`.
  - Raw-control checkpoints: `7/raw/checkpoint.pt` `9d6403e2…2e55` and `17/raw/checkpoint.pt` `4d98c444…0b4a`.
  - Total runtime was 52.9 s.
- **Preflight:** passed.
  - Mount and write probe, and all digests.
  - E0023 and E0019 replays, with absolute error 0.0.
  - At epoch 0, the EMA and raw states equal the start state exactly, with identical callback vectors.
  - The swap restores exactly, a perturbed EMA changes the evaluation, and the encoder perturbation is restored.
- **Fit:** one fit per seed of 720 updates, with 720 EMA updates.
  - The raw validation vector is computed on the raw weights with no RNG under `no_grad` before the EMA swap. The raw state at its earliest minimum is saved separately.
  - The update traces equal E0023's, because the order generator is seeded per seed.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | EMA candidate | Raw control | E0023 |
| --- | --- | --- | --- |
| 7 | 60 / 0.58 → 0.8640684 | 35 / 0.60 → 0.8638842 | 60 / 0.56 → 0.8632742 |
| 17 | 60 / 0.55 → 0.8555703 | 59 / 0.50 → 0.8545967 | 59 / 0.56 → 0.8544829 |
| Mean | 0.8598193 | 0.8592404 | 0.8588785 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| EMA − E0023 (primary) | +0.0009408 | +0.0007942 | +0.0010874 | [−0.0003092, 0.0022100] |
| EMA − raw (equal trajectory) | +0.0005789 | +0.0001842 | +0.0009736 | [−0.0010147, 0.0021733] |
| Raw − E0023 | +0.0003619 | +0.0006100 | +0.0001138 | [−0.0012688, 0.0020538] |
| EMA matched − shuffled | +0.7297340 | +0.7343172 | +0.7251509 | [0.7204360, 0.7389869] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the seed differences within each graph.
- **Validity:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.
- **Selected-state checks:** the vector and scalar diagnostics passed on all three selected states.
- **Boundary selection:** the EMA selected the final epoch in both seeds, and E0023 did the same for seed 7. Averaged development NLL was still decreasing at the budget boundary.
- **EMA attribution:** on a fresh trajectory, the EMA-over-raw gain is again small and its interval spans zero.

## Deviations

- `e0002.fit` still writes a scratch `raw_fit/checkpoint.pt`, keyed by the EMA vector it receives. It is unused. The raw control comes from the worker's own earliest raw minimum.
- E0021's deviations are inherited: reimplemented E0019 closures and no separate `verify_cached` run.

## Batch-05 review annotations

[Batch 05](../../reviews/batch-05.md) cleared this record. The runner hard-coded `target_substitution_predictions_unchanged`, which reflects rollout replay determinism only. The free rollout is target-free by static trace. `summary.json` records `experiment_id` as E0023 in error. The manifest and path identify E0024.
