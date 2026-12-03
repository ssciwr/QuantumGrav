# E0030 result: split-half threshold-optimism diagnostic

**Decision: valid non-improvement. This diagnostic cannot qualify.** Nothing was fitted and no weights changed. E0029 remains the incumbent at 0.8727362. The consecutive valid non-improvement count becomes 1.

**Findings:**

- **Optimism is small.** Choosing the threshold on the scored graphs inflates locked development F1 by 0 to 0.0033 per state and seed on the preregistered split. Averaged over 200 random splits it is about 0.0011–0.0015 for every state.
- **The promotion chain holds under cross-fitting.** Every promotion since E0019 keeps a positive contrast, with both seeds positive and an interval above zero.
- **E0029's margin shrinks.** E0029 raw − E0027 raw falls from +0.00544 at the locked thresholds to +0.00414 [0.00099, 0.00717] cross-fitted. That is below the +0.005 promotion margin, which this diagnostic does not apply. Over 200 splits its cross-fitted mean is +0.00507 [0.00320, 0.00697].
- **EMA again shows no reliable advantage over raw selection,** consistent with batch 05.
- **Checkpoint-selection optimism is not measured.** Every checkpoint was also chosen by development NLL.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `cef01f6e318cd2d761c758c7140a0733c2b3e89bef6cb92a00df2960e23e9d6c`) at launch HEAD `9cb7132`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `788697a96318443841ed34f0611ef6945341a2fec70d0f68bc99274d494c83fe`. It is byte-identical to the archived `launch-run_experiment.py`, and the runner asserts this at start.
  - `run_attempt.sh` `87d3c994db94e0d58abb0a7ee48eb8e9a5ae21c8bae4dd4c137ae43f3cd5b36a`.
  - `seal.py` `575db56969b1371b6f95b6ea268af11c9791ccf1a9eccef0df652ae808efdcd0`.
  - All three source files are identical to their launch copies.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0030/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `56edfcb233eaefa30fe9b294ab7f411fc479cb0b25586a613780c979f1c73639`.
  - It lists 14 artifacts (2,938,975 bytes). The coordinator re-verified every size and digest.
  - TMPDIR and the cache pointed inside the attempt. Both are empty, and nothing was written to `/tmp`.
  - The runner took 54.6 s. The total, including the seal, was 56.8 s.
- **Checks:** all computed flags are true.
  - All 14 state-seed locked F1 values replayed with absolute error 0.0.
  - Frozen tensors equal the cache model for every state.
  - The altered-target rescore changed F1.
  - The E0029 EMA seed 7 grid equals the E0028 EMA seed 7 grid, because they are the same file.
  - Only the 64 development graphs were scored. `baseline.read_pilot` read and fingerprinted the 384 training payloads but did not prepare or use them. Test payloads were skipped.

## Optimism on the preregistered split

The split is `default_rng(20261204).permutation(64)`. Optimism is the locked F1 minus the cross-fitted F1.

| State | Seed | Locked | Cross-fitted | Optimism | t_A | t_B |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| E0019 | 7 | 0.856234 | 0.854952 | 0.001282 | 0.57 | 0.51 |
| E0019 | 17 | 0.848889 | 0.847966 | 0.000923 | 0.57 | 0.52 |
| E0023 | 7 | 0.863274 | 0.861371 | 0.001903 | 0.51 | 0.67 |
| E0023 | 17 | 0.854483 | 0.854483 | 0.000000 | 0.56 | 0.56 |
| E0027 raw | 7 | 0.873055 | 0.872270 | 0.000784 | 0.54 | 0.51 |
| E0027 raw | 17 | 0.861540 | 0.860880 | 0.000661 | 0.61 | 0.62 |
| E0028 raw | 7 | 0.874660 | 0.873814 | 0.000846 | 0.46 | 0.59 |
| E0028 raw | 17 | 0.865615 | 0.863314 | 0.002301 | 0.54 | 0.58 |
| E0028 EMA | 7 | 0.876556 | 0.874518 | 0.002038 | 0.52 | 0.61 |
| E0028 EMA | 17 | 0.866194 | 0.862846 | 0.003348 | 0.54 | 0.60 |
| E0029 raw | 7 | 0.876576 | 0.874868 | 0.001708 | 0.48 | 0.54 |
| E0029 raw | 17 | 0.868897 | 0.866566 | 0.002330 | 0.54 | 0.65 |
| E0029 EMA | 7 | 0.876556 | 0.874518 | 0.002038 | 0.52 | 0.61 |
| E0029 EMA | 17 | 0.870330 | 0.868975 | 0.001356 | 0.58 | 0.62 |

## Cross-fitted paired contrasts

Seed differences are averaged within each graph. The bootstrap uses 10,000 resamples over the 64 graphs, with seed 20261202.

| Contrast | Cross-fitted mean | 95% interval | Seeds positive | Locked-threshold contrast | Supported |
| --- | ---: | --- | ---: | ---: | --- |
| E0029 raw − E0027 raw | +0.0041420 | [0.0009850, 0.0071715] | 2/2 | +0.0054387 | yes |
| E0029 raw − E0019 | +0.0192579 | [0.0154922, 0.0231220] | 2/2 | +0.0201746 | yes |
| E0027 raw − E0023 | +0.0086481 | [0.0056412, 0.0116279] | 2/2 | +0.0084189 | yes |
| E0023 − E0019 | +0.0064677 | [0.0034253, 0.0095631] | 2/2 | +0.0063169 | yes |
| E0029 EMA − E0029 raw | +0.0010295 | [−0.0008147, 0.0029432] | 1/2 | +0.0007071 | no |
| E0028 EMA − E0028 raw | +0.0001180 | [−0.0014221, 0.0015623] | 1/2 | +0.0012374 | no |

The cross-fitted seed differences for E0029 raw − E0027 raw are +0.0025975 for seed 7 and +0.0056866 for seed 17.

## Sensitivity over 200 random splits

The splits come from `default_rng(20261205)`. These figures are descriptive only. The ranges are the 2.5 and 97.5 percentiles.

| State | Mean optimism | Range |
| --- | ---: | --- |
| E0019 | 0.00126 | [0.00030, 0.00286] |
| E0023 | 0.00147 | [0.00056, 0.00353] |
| E0027 raw | 0.00108 | [0.00000, 0.00285] |
| E0028 raw | 0.00122 | [0.00039, 0.00277] |
| E0028 EMA | 0.00107 | [0.00028, 0.00251] |
| E0029 raw | 0.00145 | [0.00029, 0.00295] |
| E0029 EMA | 0.00118 | [0.00017, 0.00235] |

| Contrast | Mean cross-fitted | Range | Fraction of splits positive |
| --- | ---: | --- | ---: |
| E0029 raw − E0027 raw | +0.00507 | [0.00320, 0.00697] | 1.00 |
| E0029 raw − E0019 | +0.01999 | [0.01820, 0.02185] | 1.00 |
| E0027 raw − E0023 | +0.00881 | [0.00678, 0.01139] | 1.00 |
| E0023 − E0019 | +0.00611 | [0.00421, 0.00773] | 1.00 |
| E0029 EMA − E0029 raw | +0.00098 | [−0.00063, 0.00271] | 0.89 |
| E0028 EMA − E0028 raw | +0.00139 | [−0.00014, 0.00282] | 0.97 |

## Interpretation

Threshold choice on the scored graphs adds about 0.001–0.0015 to every locked F1. The bias is similar across states, so it mostly cancels in paired contrasts. The promotions from E0019 through E0029 are not threshold artifacts.

E0029's promotion over E0027 is the thinnest link in the chain. Its locked margin of +0.0054 exceeds 0.005 by less than the typical optimism. On the preregistered split the cross-fitted gain is +0.0041, though its average over 200 splits is +0.0051. Together with E0029's cumulative-ratchet status, this goes to the batch-06 reviewer. No decision changes here.

## Deviations

- The runner has no separate preflight mode. The storage probe and every digest check run in the single launch before any model loads.
- The replay check runs after the grids are computed. The grids and `replay.json` are written before the assertion, so a failure would still have left evidence.
- E0029's fitting-path validation diagnostics were removed with the fitting, as the plan required. The training graphs were read by `read_pilot` but not prepared or used.

## Batch-06 review annotation

[Batch 06](../../reviews/batch-06.md) finding 5 reports three points:

- **Split-half calibration is pessimistic for the 64-graph rule.** With leave-one-out calibration the optimism is 0 for E0027 raw, E0028 EMA and E0029 EMA in both seeds. It is 0.0025 and 0.0004 for E0028 raw, and 0 and 0.0033 for E0029 raw (seeds 7 and 17).
- **The bias cancels only on average.** It does not cancel for E0029 − E0027, where leave-one-out gives +0.0037669 [0.0006, 0.0069].
- **The intervals understate uncertainty,** because they hold the cross-fitted thresholds fixed.
