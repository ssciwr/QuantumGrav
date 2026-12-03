# E0025 result: 180-epoch extension of the E0024 EMA trajectory

**Decision: valid non-improvement, cleared by batch-05 review.** The 180-epoch EMA candidate gained +0.0040413 mean development F1 over E0023, with interval [0.0019085, 0.0062103]. Both seeds favored it, but the gain is below 0.005. E0023 remains incumbent. The consecutive valid non-improvement count rises to 2.

The longer budget itself helped. The same trajectory truncated at 60 epochs (E0024) trailed by 0.0031005 [0.0011417, 0.0050849]. EMA selection did not beat raw selection: candidate − raw was −0.0000374 [−0.0015003, 0.0015217]. EMA development NLL was still decreasing at epoch 180 in both seeds.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `e5836bff…34db`) at launch HEAD `efcba11`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `c54bdff34a1d800895ecade3e6cfe6c590f621b8ed1b5459abfe269819b3308e`, byte-identical to its launch copy.
  - `run_attempt.sh` `5430102c8659f14a05e49c92c63b6e60e1a01ca0ce05596dd006a494c85d42dd`.
  - `seal.py` `1671132b45d91424ed036ead39eff226313027578f542b3cf27f1c057cab128d`.
  - The runner sets the imported `e0002.EPOCHS` to 180, after asserting that it was 60. `e0002.fit` reads `EPOCHS` only in its epoch loop and its trace-length assertion. It has no scheduler and creates Adam once.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0025/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `5c60e7a5f0dd5f7a2495f636c5812c8a94c842ce9d345a7640a730dd2a82c68c`. It lists 62 artifacts (7,185,153 bytes), all read back.
  - EMA checkpoints: `7/candidate/checkpoint.pt` `cc65abbd…fab7` and `17/candidate/checkpoint.pt` `6f1ea1b9…a7ac`.
  - Raw checkpoints: `7/raw/checkpoint.pt` `11bbde9d…8517` and `17/raw/checkpoint.pt` `f54bde9c…44a3`.
  - The fits took 46.9 s and 48.7 s. Total runtime was 119.7 s.
- **Preflight:** passed.
  - Mount and write probe, and all digests.
  - Locked replays of E0019, E0023 and E0024.
  - Epoch-zero EMA and raw diagnostics, the swap checks, and the encoder perturbation and restore.
- **Nested identity with E0024:** all checks passed with `torch.equal`, for both seeds.
  - The first 720 trace batches are equal.
  - The raw state at epochs 35 and 59 equals E0024's raw checkpoints.
  - The EMA state at epoch 60 equals E0024's EMA checkpoints.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | EMA candidate | Raw arm | E0023 | E0024 EMA |
| --- | --- | --- | --- | --- |
| 7 | 180 / 0.61 → 0.8685897 | 173 / 0.53 → 0.8674640 | 60 / 0.56 → 0.8632742 | 60 / 0.58 → 0.8640684 |
| 17 | 180 / 0.57 → 0.8572499 | 165 / 0.51 → 0.8584504 | 59 / 0.56 → 0.8544829 | 60 / 0.55 → 0.8555703 |
| Mean | 0.8629198 | 0.8629572 | 0.8588785 | 0.8598193 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Candidate − E0023 (primary) | +0.0040413 | +0.0053155 | +0.0027671 | [0.0019085, 0.0062103] |
| Candidate − E0024 EMA (budget) | +0.0031005 | +0.0045214 | +0.0016797 | [0.0011417, 0.0050849] |
| Raw − E0023 | +0.0040787 | +0.0041898 | +0.0039676 | [0.0015480, 0.0066238] |
| Candidate − raw | −0.0000374 | +0.0011258 | −0.0012005 | [−0.0015003, 0.0015217] |
| Candidate matched − shuffled | +0.7332875 | +0.7392436 | +0.7273315 | [0.7242755, 0.7421469] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the seed differences within each graph.
- **Validity:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.
- **Selected-state checks:** the vector and scalar diagnostics passed for all four arms.
- **EMA development NLL:**

  | Seed | Epoch 150 | Epoch 170 | Epoch 180 |
  | --- | ---: | ---: | ---: |
  | 7 | 93.865 | 93.637 | 93.399 |
  | 17 | 103.284 | 102.961 | 102.804 |

- **Raw development NLL minima:** epoch 173 (93.788) for seed 7 and epoch 165 (103.270) for seed 17.

## Deviations

- `e0002.fit` still writes an unused scratch `raw_fit/checkpoint.pt`.
- The preflight JSONs are under `preflight/<seed>/`.
- E0021's deviations are inherited: reimplemented E0019 closures and no separate `verify_cached` run.

## Batch-05 review annotations

[Batch 05](../../reviews/batch-05.md) cleared this record. The runner hard-coded `target_substitution_predictions_unchanged`, which reflects rollout replay determinism only. The free rollout is target-free by static trace.
