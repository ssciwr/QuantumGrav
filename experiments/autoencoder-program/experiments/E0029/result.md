# E0029 result: 1,440-epoch constant-rate extension

**Decision: promoted under the standard rule, pending batch-06 review. This is a cumulative budget ratchet.** The raw-selected candidate gained +0.0054387 mean development F1 over the E0027 incumbent raw arm, with interval [0.0021181, 0.0087955]. Both seeds favored it and every check passed. E0029 becomes the incumbent at 0.8727362 and the consecutive valid non-improvement count resets to 0.

Batch-05 finding 7 asks for the incremental step to be reported. The step from 720 to 1,440 epochs on the identical trajectory (E0028 raw) was only +0.0025983 [−0.0001675, 0.0053968], and its interval spans zero. The promotion therefore rests on the cumulative budget increase from 360 to 1,440 epochs. The two steps after E0027 each fell short of 0.005 on their own. This follows the E0016/E0017/E0019 precedent, and the batch-06 reviewer is asked to judge it explicitly. The EMA secondary again did not beat raw selection: +0.0007071 [−0.0011104, 0.0024672].

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `678e0954…a179`) at launch HEAD `4f6e7a7`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `b3781d3b8f5c28b699c3f34909c7a07264028608ab9efa5b97077f3603564579`, byte-identical to the archived `launch-run_experiment.py` and `launch-runner.sha256`.
  - `run_attempt.sh` `9ec2f36b596258b7e68a6f7d6fd43e1f270221ab0f0a78d2a8f427cc09cfebe7`.
  - `seal.py` `95db69ca98d9d6918a81091a58773570dcc85c67fd285fc24d703a693e9f86fe`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0029/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `2097a923cabf1d038a15ec64442348c691d5236f2857072fe59697975147b2f9`. It lists 76 artifacts (21,084,417 bytes), all read back.
  - Raw checkpoints, the new incumbent: `7/raw/checkpoint.pt` `39bea61e314bb32cabadb6d34be9dc25e35a5bbabf254bad9233b3b74b9d42d8` and `17/raw/checkpoint.pt` `82d4e6b4cc687d3de957135f5d88bbc843aef833569e4c0327f8f7e35a7b53b9`.
  - EMA checkpoints: `7/ema/checkpoint.pt` `61d4472d…beec`, identical to E0028's EMA because the minimum stayed at epoch 615, and `17/ema/checkpoint.pt` `73729474…bc0c`.
  - The fits took 380.4 s and 392.9 s. Total runtime was 802.0 s.
- **Checks:**
  - **Preflight:** locked replays of E0019, E0023, E0027 raw, E0028 raw and E0028 EMA (absolute error 0.0); frozen tensors; epoch-zero diagnostics; swap checks; encoder perturbation and restore.
  - **Nested identity with E0028 (epochs 0–720):** all computed flags were true for both seeds.
    - The first 8,640 trace entries are equal.
    - The raw state at epochs 610 and 709, and the EMA state at epochs 615 and 718, equal E0028's checkpoints.
    - The curves and per-epoch raw-state hashes are equal.
    - The learning rate was a constant 1e-3 over all 17,280 updates.
  - **Rescoring and tensors:** altered-target rescoring changed F1 in every arm, and frozen-tensor equality held everywhere.

## Development results

Each cell gives the selected epoch / threshold → F1.

| Seed | Raw candidate (primary) | EMA secondary | E0028 raw | E0028 EMA | E0027 raw | E0023 |
| --- | --- | --- | --- | --- | --- | --- |
| 7 | 789 / 0.50 → 0.8765757 | 615 / 0.52 → 0.8765562 | 610 / 0.45 → 0.8746603 | 615 / 0.52 → 0.8765562 | 340 / 0.54 → 0.8730547 | 60 / 0.56 → 0.8632742 |
| 17 | 1169 / 0.64 → 0.8688967 | 1099 / 0.62 → 0.8703302 | 709 / 0.58 → 0.8656154 | 718 / 0.60 → 0.8661943 | 356 / 0.62 → 0.8615403 | 59 / 0.56 → 0.8544829 |
| Mean | 0.8727362 | 0.8734432 | 0.8701378 | 0.8713753 | 0.8672975 | 0.8588785 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Raw − E0027 raw (primary) | +0.0054387 | +0.0035210 | +0.0073564 | [0.0021181, 0.0087955] |
| Raw − E0028 raw (budget step 720 → 1,440) | +0.0025983 | +0.0019154 | +0.0032812 | [−0.0001675, 0.0053968] |
| EMA − E0028 EMA | +0.0020679 | 0.0000000 | +0.0041359 | [0.0003183, 0.0038068] |
| EMA − raw | +0.0007071 | −0.0000194 | +0.0014336 | [−0.0011104, 0.0024672] |
| EMA − E0027 raw | +0.0061458 | +0.0035016 | +0.0087899 | [0.0032255, 0.0090291] |
| Raw − E0023 | +0.0138576 | +0.0133015 | +0.0144138 | [0.0101147, 0.0176847] |
| Raw matched − shuffled | +0.7423592 | +0.7440561 | +0.7406624 | [0.7329453, 0.7518831] |

The intervals use a 10,000-resample bootstrap over the 64 graphs at seed 20261202, after averaging the seed differences within each graph. Every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.

**Development NLL minima:**

| Seed | Curve | Minimum (epoch) | Minimum over epochs 0–720 | Value at 1,440 |
| --- | --- | ---: | ---: | ---: |
| 7 | Raw | 91.785 (789) | 91.822 | 94.419 |
| 7 | EMA | 91.471 (615) | 91.471 | 93.720 |
| 17 | Raw | 95.428 (1169) | 97.365 | 97.259 |
| 17 | EMA | 95.407 (1099) | 97.028 | 96.219 |

Seed 7 has saturated and is now overfitting. Seed 17 kept improving to about epoch 1,100–1,170 and then turned up. As E0028's plan registered, this closes the budget axis.

## Deviations

- The worker's first patch of the runner aborted on a wrong replacement count before writing anything. It re-copied E0028's runner before preflight.
- The worker wrote a start-timestamp file and a copy of the fit's stdout to the system temporary directory (`/private/tmp/claude-501/e0029_start`, `e0029_fit.out`). These sit outside the archive and are not run outputs, but the guidelines keep run-owned files off the system temporary directory. This is a minor procedural deviation.

## Batch-06 review annotation

[Batch 06](../../reviews/batch-06.md) upheld the promotion. [E0031](../E0031/result.md) subsequently cross-fitted checkpoint and cutoff jointly and estimated a gain of +0.0048836 [0.0021245, 0.0075468] over E0027. This supports a positive direction on development data, with a mean below the 0.005 promotion margin.

- **Held-out threshold calibration:**
  - Preregistered split: +0.0041420 [0.0009850, 0.0071715].
  - Leave-one-out: +0.0037669 [0.0006, 0.0069].
  - Mean over 200 splits: +0.00507, with 52% of splits reaching 0.005.
- **Cross-fitted budget steps:**
  - 360 → 720 epochs: +0.0019894 [−0.00056, 0.00445].
  - 720 → 1,440 epochs: +0.0021527 [−0.00049, 0.00478].
- **Seed 7's 1,440-epoch selection** picks a low-NLL epoch on a worsening development plateau. E0031 measures checkpoint-selection optimism before any C0002 freeze.

Finding 4: the worker wrote two bookkeeping files, `/private/tmp/claude-501/e0029_start` and `e0029_fit.out`. Both duplicate archived records. The storage probe is misnamed `.e0028-probe`.

Finding 7 applies to E0026–E0029: `fit/raw_fit/checkpoint.pt` holds the raw weights at the EMA-selected epoch, and the `mean_validation_nll` column of `fit/raw_fit/learning_curve.csv` is the EMA curve. Scoring never used these files. A further correction: the sentence "As E0028's plan registered" refers to E0029's plan.
