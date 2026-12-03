# E0041 extend E0038's trajectory to 69,120 updates

**Decision: not promoted.** Continuing E0038's own trajectory to 69,120 updates raised mean development free ordered cover-link F1 from 0.9029020 to about 0.90517.

- The paired gain was **+0.002266**, 95% interval [−0.001147, 0.005656].
- Both seeds were positive: +0.003152 for seed 7 and +0.001381 for seed 17.
- The gain is below the 0.005 margin, and the interval includes zero.
- E0038 remains the incumbent. The count of consecutive valid non-improvements rises from two to three. This record opens batch 09.

| Seed | E0038 raw F1 | E0041 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9002168 | 0.90337 | +0.003152 | 1,381 / 0.58 | 0.90462 / 1,440 / 0.61 |
| 17 | 0.9055872 | 0.90697 | +0.001381 | 1,424 / 0.50 | 0.90713 / 1,434 / 0.52 |

Looks are 48 updates apart. The first 720 looks reproduce E0038's even looks bit for bit.

## F1 learning curve

This is the program's first direct F1 learning curve. It is descriptive and was not used in selection. Free F1 was measured at E0038's locked cutoffs at 121 points: every 576 updates.

| Seed | State | Look 0 | Maximum (look) | Look 1,440 |
| --- | --- | ---: | --- | ---: |
| 7 | raw | 0.86234 | 0.90345 (1,152) | 0.90102 |
| 7 | EMA | 0.86234 | 0.90489 (1,248) | 0.90422 |
| 17 | raw | 0.85392 | 0.90716 (1,224) | 0.90535 |
| 17 | EMA | 0.85392 | 0.90898 (1,056) | 0.90709 |

The single-point maxima fall at looks 1,056–1,248 (50,700–59,900 updates). Point-to-point noise is 0.002–0.004, and the curves are flat within about 0.002 from look 960 (46,000 updates) onward: seed 17 dips slightly at the end, and seed 7's raw curve still rises slightly. Development NLL is still falling, slowly. Over the last 240 looks the raw slope is −0.077 and −0.051 nats per 1,000 updates, against about −0.27 for E0038 over the same span of its own trajectory.

The curves support the batch-08 review's saturation reading. Under the frozen decoder and greedy decoding, F1 at a fixed cutoff stops improving at roughly 46,000–60,000 updates on this pool, while likelihood keeps improving. Further budget alone is unlikely to deliver a qualifying gain.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0038 raw | +0.002976 | [−0.000288, 0.006339] |
| EMA − own raw | +0.000710 | [−0.001203, 0.002653] |
| Raw matched − shuffled | +0.77304 | [0.7652, 0.7812] |
| Truncation: best of looks 0–720 − E0038 raw | −0.0000356 | [−0.001362, 0.001276] |
| Raw − E0038 raw, split-half cutoff cross-fit | +0.003119 | [−0.000261, 0.006437] |
| EMA − E0038 raw, split-half cutoff cross-fit | +0.003914 | [0.000668, 0.007162] |
| Raw − E0038 raw, leave-one-out cutoffs | +0.001166 | [−0.002303, 0.004594] |
| EMA − E0038 raw, leave-one-out cutoffs | +0.002585 | [−0.000617, 0.005867] |

The truncated arm reproduced E0038's selection for seed 7 exactly, and to within 0.00007 for seed 17, as expected.

**True-prefix diagnostic.** Teacher-forced cover-link F1 at each selected state's own cutoff was 0.91487 and 0.91945 for the candidate, against 0.91181 and 0.91724 for E0038. The candidate − E0038 difference was +0.002630 [−0.000238, 0.005414]. The free-rollout gap to true-prefix F1 is about 0.011–0.013 for both arms, so the extra updates did not narrow the exposure gap. This diagnostic was kept out of the free rollout and out of selection.

## NLL

| Seed | E0041 raw minimum (look) | E0041 EMA minimum | E0038 raw minimum (look) |
| --- | --- | ---: | --- |
| 7 | 64.500 (1,381) | 63.889 | 68.292 (1,428) |
| 17 | 63.826 (1,424) | 63.044 | 66.858 (1,383) |

## Checks

All gates passed.
- **Prefix equivalence.** The first 34,560 batches equal E0038's trace. The raw hashes at looks 0–720 equal E0038's looks 0, 2, …, 1,440, and raw and EMA NLL agree exactly over those looks.
- **Presentation schedule.** Each graph received 180 presentations per orientation. Every pass was a permutation.
- **Optimizer.** The run made 69,120 Adam steps on every parameter, with one group, zero weight decay and a constant rate of 0.001.
- **Frozen parts.** The decoder stayed bitwise frozen.
- **Validation.** Cached and uncached validation agreed under perturbation.
- **Replay.** E0038's grids and rows replayed exactly.
- **Scoring.** Callback equivalence, free target substitution and cover validity all passed.
- **Test data.** The pilot test payloads stayed unused.

## Run

The [plan](plan.md) was pushed at launch commit `6024043`, SHA-256 `92a1eb7752ebe7426dc9f2f55474748b7be8a9d118901d190ec578eb831ff5dc`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 86 s |
| Parallel fits | 1,482 s (about 1,424 s per seed) |
| Scoring | 60 s |

The wall clock was 1,635.6 s, consistent with the stages. There were no failed launches or repairs, and the sealed `deviations.json` is empty.

The coordinator re-verified `E0041/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `53abc7720bd535fe56532788782326b436d4e56912bf4e2e2737a4409b82f5a7`, and it covers 135 artifacts totalling 65,562,392 bytes, all verified.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `d08cbc9008cd7b20227989c67b1b979a6b7230016f3b5ef2ee5880c3876234e5` |
| `launch.py` | `c570c40adebcb9d9501ffbae73be36c1292492b02b97dab7519ca19d447833b2` |
| `seal.py` | `cffc414e9ef2bae8e561de96a56e739feb9f639ab03bbcaf8cb4fdce6494e22a` |
| `verify_seal.py` | `8f44b1531958faa6047428cc479b5002f08f6a7fb3f579b48c09518eaca47fdb` |
