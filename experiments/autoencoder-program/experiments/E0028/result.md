# E0028 result: 720-epoch constant-rate extension of E0027

**Decision: valid non-improvement, pending batch-06 review.** The registered primary is the raw-selected candidate minus the incumbent E0027 raw. That contrast is +0.0028404 [0.0003278, 0.0052829], and both seeds favor the candidate, but the gain is below 0.005. E0027 remains incumbent. The consecutive valid non-improvement count rises to 1.

The secondary EMA − E0027 EMA contrast of +0.0050754 [0.0029029, 0.0072274] exceeds 0.005, and the EMA − raw contrast reversed sign to +0.0012374 [−0.0001338, 0.0026604]. The registered rule names raw selection as primary, as batch 05 recommended. A secondary arm is not promoted after the fact. The batch-06 review is asked to weigh this.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `3db77c3b…9346`) at launch HEAD `8eb0632`. The worker was a fresh Claude Sonnet 5.5 at low effort. The attempt needed no pre-fit fixes or replacement fits.
- **Sources:**
  - `run_experiment.py` `2e001494ad1cb4c9d022b9a7b446fe21f90ab2a3e849ea2b173a3cc918960513`, byte-identical to the archived `launch-run_experiment.py` and `launch-runner.sha256`.
  - `run_attempt.sh` `03f54b7758478b434de5d8465a65ef4ce463621f7d6ffdb15afbe9195e07feb4`.
  - `seal.py` `70190e9eac2aaee04eaffd7aab5eeb3fdaf92478b93ec9a5ec01f8880006d9c0`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0028/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449`. It lists 70 artifacts (13,346,989 bytes), all read back.
  - Raw checkpoints: `7/raw/checkpoint.pt` `088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e` and `17/raw/checkpoint.pt` `c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78`.
  - EMA checkpoints: `7/ema/checkpoint.pt` `61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec` and `17/ema/checkpoint.pt` `68e8e522a6a3ea404d1083434e2a5fb094bdcdc501b523de751a7cfe2bd86884`.
  - The fits took 188.6 s and 189.5 s. Total runtime was 411.2 s.
- **Checks:**
  - **Preflight:** locked replays of E0019, E0023, E0027 raw and E0027 EMA, frozen tensors, epoch-zero diagnostics, swap checks, and encoder perturbation and restore.
  - **Nested identity with E0027 (epochs 0–360):** all computed flags were true for both seeds.
    - The first 4,320 trace entries are equal.
    - The raw state at epochs 340 and 356, and the EMA state at epochs 357 and 360, equal E0027's checkpoints.
    - The curves and per-epoch raw-state hashes are equal.
  - **Rate:** the learning rate was a constant 1e-3 over all 8,640 updates.
  - **Rescoring and tensors:** altered-target rescoring changed F1 in every arm, and frozen-tensor equality held everywhere.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | Raw candidate (primary) | EMA secondary | E0027 raw | E0027 EMA | E0023 |
| --- | --- | --- | --- | --- | --- |
| 7 | 610 / 0.45 → 0.8746603 | 615 / 0.52 → 0.8765562 | 340 / 0.54 → 0.8730547 | 357 / 0.58 → 0.8721536 | 60 / 0.56 → 0.8632742 |
| 17 | 709 / 0.58 → 0.8656154 | 718 / 0.60 → 0.8661943 | 356 / 0.62 → 0.8615403 | 360 / 0.59 → 0.8604461 | 59 / 0.56 → 0.8544829 |
| Mean | 0.8701378 | 0.8713753 | 0.8672975 | 0.8662999 | 0.8588785 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Raw − E0027 raw (primary, budget step 360 → 720) | +0.0028404 | +0.0016056 | +0.0040751 | [0.0003278, 0.0052829] |
| EMA − E0027 EMA | +0.0050754 | +0.0044026 | +0.0057482 | [0.0029029, 0.0072274] |
| EMA − raw | +0.0012374 | +0.0018960 | +0.0005789 | [−0.0001338, 0.0026604] |
| Raw − E0027 EMA | +0.0038380 | +0.0025066 | +0.0051693 | [0.0014261, 0.0061775] |
| Raw − E0023 | +0.0112593 | +0.0113860 | +0.0111326 | [0.0078759, 0.0146539] |
| EMA − E0023 | +0.0124968 | +0.0132820 | +0.0117115 | [0.0093367, 0.0157622] |
| Raw matched − shuffled | +0.7385050 | +0.7422010 | +0.7348090 | [0.7291560, 0.7478616] |

The intervals come from a 10,000-resample bootstrap over the 64 graphs at seed 20261202, after averaging the seed differences within each graph. Every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.

**Development NLL minima:**

| Seed | Curve | Minimum (epoch) | Minimum over epochs 0–360 | Value at 720 |
| --- | --- | --- | ---: | ---: |
| 7 | Raw | 91.822 (610) | 92.208 | 93.517 |
| 7 | EMA | 91.471 (615) | 91.762 | 91.864 |
| 17 | Raw | 97.365 (709) | 100.881 | 100.932 |
| 17 | EMA | 97.028 (718) | 100.397 | 97.077 |

The budget gains are diminishing:

| Budget step | Gain | Selection |
| --- | ---: | --- |
| 60 → 180 epochs | +0.0031 | EMA |
| 180 → 360 epochs | +0.0043 | Raw |
| 360 → 720 epochs | +0.0028 | Raw |

Seed 7 reaches its minimum near epoch 610. Seed 17 is still improving near epoch 720.

## Deviations

None.

## Batch-06 review annotation

[Batch 06](../../reviews/batch-06.md) finding 2: the +0.0050754 EMA figure compares E0028 EMA with E0027 EMA, which was never the incumbent. Against the incumbent E0027 raw, E0028 EMA gained +0.0040778 [0.0017851, 0.0063260], which would not qualify. Cross-fitted EMA − raw is +0.0001180 [−0.0014221, 0.0015623].
