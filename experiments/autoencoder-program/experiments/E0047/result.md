# E0047 function-preserving widening of the encoder hidden layer on E0044's recipe

**Decision: not promoted.** Adding 48 tanh hidden units to the encoder in a way that left the starting function unchanged raised mean development free ordered cover-link F1 from 0.9107084 to 0.9141495. The model was otherwise E0044's, at 69,120 updates.

- The paired gain was **+0.003441**, 95% interval [−0.000066, 0.006987].
- Both seeds gained: +0.004904 for seed 7 and +0.001979 for seed 17.
- The gain is below the 0.005 margin, and the interval lower bound is just below zero.
- E0044 remains the incumbent. The count of consecutive valid non-improvements rises from two to three.

| Seed | E0044 raw F1 | E0047 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9089860 | 0.9138895 | +0.004904 | 1,379 / 0.51 | 0.9163257 / 1,440 / 0.54 |
| 17 | 0.9124308 | 0.9144095 | +0.001979 | 1,431 / 0.54 | 0.9170018 / 1,435 / 0.59 |

**EMA arm.** For the third time in this program (after E0042 and E0046), the EMA arm is stronger than the raw arm and resolved:
- EMA − E0044 raw was +0.005955 [0.002584, 0.009299], positive in both seeds.
- It held under split-half cutoffs (+0.005185 [0.001854, 0.008516]) and leave-one-out cutoffs (+0.005285 [0.002154, 0.008478]).

The registered primary is the raw arm, and the EMA contrasts stay descriptive, so they do not qualify the record.

The widening is the largest single-factor raw gain over E0044 so far. Under leave-one-out cutoffs, its raw contrast has a positive lower bound: +0.003393 [0.000079, 0.006722].

## Plan-text error in the new layer's input width

The plan text gave `first_wide` as `nn.Linear(45, 48)` with 4,512 new values. That was a coordinator error. The plan also defines its input as `x = cat(features, incoming@features, outgoing@features)` "as the existing encoder builds it". That input is 15-wide, and the existing `first` layer is `nn.Linear(15, 48)`.

The worker implemented `first_wide` as `nn.Linear(15, 48)`. It was drawn from the dedicated generator seeded with 20261205 + seed, uniform on ±1/√15, weight before bias. This gives 3,072 new values: 720 + 48 in `first_wide`, and 2,304 in `second_wide`. There are 19 trainable tensors, as planned.

This construction is the one the plan describes: 48 new units parallel to the existing first layer. The coordinator accepts it without a rerun. It is recorded as a scientific protocol deviation in the sealed `deviations.json`.

## Behavior of the new parameters

- **Start identity.** The development encoder output after all three passes, and raw and EMA NLL at look 0, equal E0044's bitwise. The global RNG state after model construction equals E0044's.
- **Update 1.**
  - `second_wide` received a finite, nonzero gradient: norm 1.822 for seed 7 and 2.779 for seed 17.
  - `first_wide`'s gradient was exactly zero, as expected. `first_wide` became nonzero at update 2.
  - The clip was active at every update. The pre-clip norms at update 1 are below, with E0044 rebuilt in memory as the reference:

| Seed | Pre-clip norm | Clip coefficient | E0044's pre-clip norm | E0044's clip coefficient |
| --- | ---: | ---: | ---: | ---: |
| 7 | 535.14 | 0.018687 | 526.19 | 0.019005 |
| 17 | 375.43 | 0.026636 | 360.65 | 0.027728 |

- **Norms.** The Frobenius norm of `second_wide` rose to 6.88 and 7.21 by the end, still rising. The third-pass norm ended at 3.43 and 3.70, against E0044's 3.80 and 4.04 at the same update. `first_wide` grew from about 4.05 to 9.40 and 10.34.
- **Ablation.** Zeroing `second_wide` at the selected states lowered F1 by 0.49–0.59, to 0.33–0.42. The restore was exact. The network has co-adapted to the new units. This does not measure their marginal contribution, which the contrasts give.

## F1 learning curve and NLL

The descriptive F1 curve was measured at E0044's locked cutoff of 0.55 every 12th look, and was never used for selection. Slopes are per 10,000 updates over looks 960–1,440.

| Seed | State | Slope | E0044's slope | Maximum (look) |
| --- | --- | ---: | ---: | --- |
| 7 | raw | +0.002495 | +0.002334 | 0.915131 (1,440) |
| 7 | EMA | +0.001385 | +0.001610 | 0.916898 (1,416) |
| 17 | raw | +0.000606 | +0.000931 | 0.914919 (1,404) |
| 17 | EMA | +0.000450 | +0.000652 | 0.917281 (1,308) |

The widening lowered raw development NLL substantially:

| Seed | Raw median, looks 600–720: E0047 / E0044 | Raw median, looks 1,320–1,440: E0047 / E0044 | Raw minimum (look): E0047 / E0044 |
| --- | --- | --- | --- |
| 7 | 66.237 / 69.125 | 60.283 / 64.380 | 58.532 (1,379) / 63.003 (1,342) |
| 17 | 65.369 / 67.513 | 60.710 / 63.879 | 59.011 (1,431) / 61.932 (1,406) |

At 69,120 updates the widened model reaches about the raw NLL that E0046 reached at 138,240 updates: its minimum is lower for seed 7 (58.532 against 59.488) and slightly higher for seed 17 (59.011 against 58.909). Its F1 gain is about 1.7 times E0046's.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0044 raw | +0.005955 | [0.002584, 0.009299] |
| EMA − own raw | +0.002514 | [0.000379, 0.004699] |
| Raw matched − shuffled | +0.782929 | [0.775180, 0.790805] |
| Raw − E0044 raw, split-half cutoff cross-fit | +0.003104 | [−0.000247, 0.006463] |
| Raw − E0044 raw, leave-one-out cutoffs | +0.003393 | [0.000079, 0.006722] |
| EMA − E0044 raw, split-half cutoff cross-fit | +0.005185 | [0.001854, 0.008516] |
| EMA − E0044 raw, leave-one-out cutoffs | +0.005285 | [0.002154, 0.008478] |

## Checks

All gates passed on the first real launch.

- **Storage.** The mount, the distinct device and the free space were verified.
- **Optimizer.** One Adam group of 19 tensors, at a constant rate of 0.001 with zero weight decay. Every parameter's Adam step count is 69,120.
- **Training order.**
  - The full 69,120-update batch trace, and the orientation taken from the actual dual flags, equal E0044's.
  - Every pass covered all 6,144 rows, with 180 presentations per orientation.
- **Perturb-and-restore.**
  - Passed on all 19 parameters, with cached and uncached validation in exact agreement.
  - `first_wide` is inert while `second_wide` is zero and becomes active once `second_wide` is nonzero.
- **Inherited checks.**
  - E0044 raw replayed within 1e-6, with grids equal to the archive.
  - The decoder stayed bitwise frozen.
  - Callback equivalence, free target substitution, cyclic shuffle and cover validity passed. All 64 covers were valid in every arm.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `d7d54f7`, SHA-256 `4837719b05e605444a23968c072a5982bf35aaaf1a240bd88735ffd2bf1e9106`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 91.1 s |
| Parallel fits | 1,582.5 s (about 1,523 s per seed) |
| Scoring | 52.9 s |

The wall clock was 1,738 s, consistent with the stages.

**Real attempt.** It had no failed launches and no fit replacements. The only scientific deviation is the input width above.

**Smoke test.** The first non-evidential smoke preflight failed:
- **Cause.** `fit_pool` took a maximum over an empty encoder block while replaying the E0044 control, which lacks the new tensors.
- **Repair.** `fit_pool` now skips absent blocks.
- **Preservation lapse.** Against the preservation rule, the worker deleted that failed smoke directory before logging it. The error text is kept in the sealed `repair-log.json` and `deviations.json`. No real launch was affected.

## Archive

The coordinator re-verified `E0047/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `7809b71cbc88d35360687e98a9c8586e2157af3724ae73b5da9e708ffd1aab77`, and it covers 245 artifacts totalling 73,717,848 bytes, all verified.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 raw | `5436216975ab7f3f43bb9c5d6ae3c92b63b32e1b9c1832100a632baff38b8913` |
| Seed 7 EMA | `25597e423e359df1b0203b123cd346692c93b21d1df8b0ed94bc045d0727bb97` |
| Seed 17 raw | `99b1b65f1e815ef7307ea04e1856855f35ea41cef89609d283494423ea864c77` |
| Seed 17 EMA | `c1ce74a842df80ab3e80df4caa827eec52f8482594c90de69716bdab41060c1c` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `8559dcf8f2ef88f3e16c05bbb23dfcbec2237efd3a54f00315e30b149ed8c955` |
| `launch.py` | `2861175c8a9536d08021de79a3a9e8d4b3a98c394ebc5f4874ddda3757b86735` |
| `seal.py` | `0c35c7eb93eda84171404d4b720dfae20685e4c63292df1d6a563f1b0a90c74d` |
| `verify_seal.py` | `78826892a1f2a87d5e55bb54ecf76a080544c6df23f98d17d7022e57c5b72441` |
