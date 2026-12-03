# E0032 result: time-reversal (order-dual) training augmentation

**Decision: promoted under the standard rule and cleared by [batch 07](../../reviews/batch-07.md).** The raw-selected candidate beat the E0029 incumbent by +0.0102675 mean development F1, 95% interval [0.0060596, 0.0144760].

- Both seeds favor the candidate: +0.0084392 for seed 7 and +0.0120957 for seed 17.
- Every check passed.
- E0032 becomes the incumbent at 0.8830036.
- The count of consecutive valid non-improvements resets to 0.

Training used the order duals of the training graphs in alternate epochs. Budget, batch order and update count were the same as E0029's. With the duals, development NLL was 8–12 nats lower than E0029's late in training. E0029's development NLL had been rising there. This shows reduced overfitting.

The gain also clears the 0.005 margin under held-out threshold calibration. Both selected epochs, 1,402 and 1,415, fall near the end of the 1,440-epoch run. The development curve may not have reached its minimum.

## Run

- **Handoff.**
  - Plan: [plan.md](plan.md), SHA-256 `1d61fff6bd0bfccb0b1f63ea36835c703a101ae7d802632a71da7ff15816c1ac`, launch HEAD `7a80453`.
  - Amendment: [amendment.md](amendment.md), SHA-256 `0d4410c33ebcd5a1c528ea192960f5664a826635d9c4f1b410de495bb168129c`, launch HEAD `096bae7`.
  - Each attempt was run by a fresh Claude Sonnet 5.5 worker at low effort.
- **Attempt-01** used `run_experiment.py` `467fde3f07fbe893d78ce7d2a58296cab8141c4af539e2df9360b785e2c8e85a`, `run_attempt.sh` `255cd578825685f23971dcfe3273eac8a6d091cd88d3c957974fc0b46f4c52b2` and `seal.py` `6cbf7040dbb23c3b595dc889bd6b9635229bd4b84dbac8bfe07ecdb6769a9d7f`.
  - Seed 7 completed: fit, identity checks and scoring.
  - The host was heavily loaded by three unrelated Julia processes. The 1,740 s kill timer stopped seed 17 at epoch 1,420.
  - The attempt was sealed afterwards as `aborted-at-cap-seed-17` with `seal_attempt01_aborted.py` `864b70cbb253ecb7c5ecd310a2f910e4b45fd2202725a77ae977feda4220d717`. This sealer skips only the elapsed-time assertion.
  - Manifest `2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0`, 55 artifacts.
- **Attempt-02** completed seed 17 under the amendment.
  - Sources: `run_experiment_attempt02.py` `4c8ba6764300a43de0f353545d7a8c7d64e7ce79e8921cb004d096aa42dcd0bb`, `run_attempt_02.sh` `85b60c31f2ed32c28db8dd10160059d7047744475443dcfca880109ca654ebac` and `seal_02.py` `443546dfa97ddf3ec86127b5c0a7e0c5ded7840bd0016542bc8a0e0c70d86a81`.
  - Each source equals its launch copy.
  - Seed 7's files were loaded from the sealed attempt-01 after digest verification.
  - Manifest `149cf763253fb057de9cadffac998eeb9ef52100d845a38cda69384c643d244b`, 53 artifacts, 9,838,733 bytes.
  - Runtime was 798.6 s.
  - The coordinator re-verified every artifact in both attempts by size and SHA-256.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0032/attempt-01/` and `attempt-02/`.

Promoted checkpoints:

| Seed | Checkpoint | SHA-256 | Epoch | Threshold | Development F1 |
| --- | --- | --- | ---: | ---: | ---: |
| 7 | `attempt-01/7/raw/checkpoint.pt` | `0e773bc43c8e629d46104165f18f8a991b9ad50f2030b104ef777b1e59930bdf` | 1402 | 0.55 | 0.8850148404017091 |
| 17 | `attempt-02/17/raw/checkpoint.pt` | `2d3a67bccb24639e86e7d5e2dee27ce8c1df717c90a024bab505d52791d98848` | 1415 | 0.56 | 0.8809924004599452 |

EMA checkpoints:

| Seed | Checkpoint | SHA-256 | Epoch | Threshold | Development F1 |
| --- | --- | --- | ---: | ---: | ---: |
| 7 | `attempt-01/7/ema` | `e4e0898ff0bac086cf24b8f2889a342d56030540fe1c20a63c94a182f5e494dc` | 1405 | 0.57 | 0.8858136 |
| 17 | `attempt-02/17/ema` | `6abd98a8e602b4bea15f3808fec03f3e0bb161b2c2f4299d92138805e26e24eb` | 1418 | 0.53 | 0.8805588 |

## Checks

All computed flags were true.

- **Labelling.** CausalSets' `generate_sprinkling` returns atoms sorted by time. The pilot generator asserts that time increases along every cover link.
- **Dual checks.**
  - All 384 duals are valid ordered cover reductions with unchanged edge counts.
  - Taking the dual twice returns the original exactly.
  - No dual is self-dual, collides with another dual, or matches a training or development fingerprint.
- **Identity with E0029, per seed.**
  - The full 17,280-entry trace is equal.
  - The raw-state hashes at epochs 0 and 1 are equal, and epoch 2 differs.
  - The learning rate stayed constant at 1e-3.
  - The per-batch source log matches the dual/original epoch pattern.
  - The batch-count epoch agrees with the callback epoch.
- **Continuity between attempts.**
  - All 1,421 rows of attempt-01's partial seed-17 learning curve equal attempt-02's.
  - The dual-check, split and preflight files are equal.
  - Seed 7's re-scored F1s match attempt-01 with error 0.0.
- **Unchanged checks.** These were carried over from E0029:
  - locked replays to within 1e-6;
  - frozen-tensor equality;
  - altered-target rescoring that changes F1;
  - EMA swap and restore.

## Contrasts

Seed differences were averaged within each graph. The bootstrap used 10,000 resamples over the 64 graphs with seed 20261202.

| Contrast | Mean | 95% interval | Seed 7 | Seed 17 |
| --- | ---: | --- | ---: | ---: |
| **raw − E0029 raw (primary)** | **+0.0102675** | **[0.0060596, 0.0144760]** | +0.0084392 | +0.0120957 |
| EMA − E0029 raw | +0.0104501 | [0.0061945, 0.0145447] | +0.0092380 | +0.0116622 |
| EMA − raw | +0.0001826 | [−0.0011727, 0.0015309] | +0.0007988 | −0.0004336 |
| EMA − E0029 EMA | +0.0097430 | [0.0051502, 0.0141408] | +0.0092574 | +0.0102286 |
| raw matched − shuffled | +0.7516221 | [0.7429249, 0.7604521] | +0.7530484 | +0.7501957 |

Held-out threshold estimates of the primary contrast are descriptive only:

| Method | Mean | 95% interval | Seed 7 | Seed 17 |
| --- | ---: | --- | ---: | ---: |
| Cross-fitted (E0030's preregistered split) | +0.0111431 | [0.0068756, 0.0154070] | +0.0092662 | +0.0130199 |
| Leave-one-out | +0.0119393 | [0.0077007, 0.0161815] | +0.0084392 | +0.0154393 |

The checkpoints were still chosen on all 64 graphs. E0031 observed about 0.0025 checkpoint-selection optimism for seed 7 of E0029 on the registered split at the 1,440-epoch horizon. E0032's checkpoint-selection optimism remains unmeasured.

## NLL block medians

Each cell gives E0032 vs E0029.

| Seed | Measure | Epochs 600–720 | Epochs 1,320–1,440 |
| --- | --- | --- | --- |
| 7 | training | 77.76 vs 68.80 | 71.70 vs 62.83 |
| 7 | raw development | 85.25 vs 93.49 | 83.34 vs 95.07 |
| 7 | EMA development | 83.45 vs 91.74 | 81.40 vs 93.44 |
| 17 | training | 83.76 vs 76.73 | 75.03 vs 68.06 |
| 17 | raw development | 91.91 vs 99.23 | 86.42 vs 97.52 |
| 17 | EMA development | 89.85 vs 97.46 | 84.58 vs 96.01 |

E0032's training NLL includes the dual epochs, so it is not directly comparable with E0029's. Development NLL kept falling through the last block in both seeds.

## Deviations

1. **Attempt-01 was stopped by the cap.** The amendment completed seed 17 in attempt-02 rather than refitting seed 7. That decision was taken before seed 17's outcome was known and was triggered by the cap failure alone. Seed 7's evidence comes from the registered procedure, unchanged.
2. **The first launch of attempt-02 crashed in its preflight.** It failed after about 3 s on a variable-order bug and produced no results. The worker deleted that empty attempt directory before relaunching. The guidelines ask for failed launches to be preserved. The bug and its fix are recorded in the worker's report and in the final sources only.
3. **The sealer for attempt-01 skipped its time assertion.** The manifest records this.
4. **Attempt-02 has no mid-run time projection,** because it fitted a single seed.
