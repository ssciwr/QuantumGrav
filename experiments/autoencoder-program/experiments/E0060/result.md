# E0060 EMA horizon 0.999, read from E0059's fit

**Decision: not promoted.** Over looks 0–1,440 of E0059's fit, which replay E0058 bitwise, an EMA tracker with decay 0.999 changed mean development free ordered cover-link F1 from 0.9503455 (E0058's 0.99 EMA) to 0.9503039.

- The paired change was **−0.000042**, with a 95% interval of [−0.000995, 0.000946].
- Both seeds were slightly negative: −0.000040 for seed 7 and −0.000043 for seed 17.
- E0058 remains the incumbent. The count of consecutive valid non-improvements rises from one to two.

E0059's prefix gate passed, so this is a valid single-factor record under the registered rule. The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **0.999 EMA, looks 0–1,440 (primary)** | 1,439 / 0.57 / 0.9501019 | 1,440 / 0.61 / 0.9505058 | 0.9503039 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| 0.999 EMA, all 2,881 looks (descriptive) | 2,863 / 0.58 / 0.953415 | 2,808 / 0.53 / 0.954092 | 0.953754 |
| E0059 0.99 EMA (descriptive reference) | 2,867 / 0.55 / 0.9530121 | 2,873 / 0.59 / 0.9538719 | 0.9534419 |

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **0.999 − E0058 EMA (primary)** | −0.000042 | [−0.000995, 0.000946] | −0.000040 / −0.000043 |
| 0.999 − E0058 raw | +0.003789 | [0.001745, 0.005797] | +0.003548 / +0.004029 |
| 0.999 over 2,881 looks − E0059 0.99 EMA (descriptive) | +0.000312 | [−0.000646, 0.001300] | +0.000403 / +0.000220 |
| 0.999 matched − shuffled | +0.8186 | [0.8107, 0.8264] | +0.8182 / +0.8189 |

Threshold cross-fits (sealed, reproduced by the batch-12 review): split-half +0.000565 [−0.000403, 0.001578] with the control re-calibrated and −0.000570 [−0.001618, 0.000550] with it locked; leave-one-out +0.000386 [−0.000587, 0.001422] and −0.000372 [−0.001340, 0.000640]. The free versus true-prefix gap of the selected 0.999 states was +0.006599 [0.005216, 0.008020], against +0.007184 for E0058.

**Reading.**
- At a matched budget, the 0.999 and 0.99 trackers select states of equal quality. Both earn the same margin over raw (+0.0038).
- The 0.999 NLL was marginally lower: 33.73 and 33.30 over looks 1,320–1,440, against 33.92 and 33.46.
- The longer horizon is boundary-limited inside the window. Its minima fall at looks 1,439 and 1,440, the last two looks, because its average lags the still-falling iterates.
- Over the full 2,881 looks the two trackers are again indistinguishable (+0.0003). Between decays 0.99 and 0.999 the averaging horizon is not a lever at this recipe; longer horizons and other averaging schemes were not tested.

## Checks

- **Validity.** E0059's prefix gate passed bitwise for both seeds (see [E0059's result](../E0059/result.md)).
- **Tracker isolation.** The 0.999 tracker uses the 0.99 tracker's code with only the decay changed. It leaves the raw and 0.99 states and the RNG unchanged.
- **Scoring.** Callback equivalence for the saved 0.999 states, replay of E0058 EMA equal to the archive, cover validity, target substitution and cyclic shuffle all passed. `all_checks_passed` is true.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `ab3a8df` (SHA-256 `94026aa9c32677ebdb45903c26c5e157ba91cb6a729ebfe38d687822a4c5169c`), before E0059 launched. The fit is E0059's. Scoring took 124 s.

**Deviation.** The first E0060 score launch failed. It read E0059's unsuffixed score files, whereas E0059's accepted score is `score-retry-02`. The repair added an `--e0059-score-suffix` argument and changed no scoring logic. The accepted score is `score-retry-02`, and it is recorded in the sealed repair log.

## Archive

The coordinator re-verified `E0060/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `e3ea52b98ffaf8293a09102aceb3a0337de2ece9760a1a1edcbe12935c8d8cc3`.
- It covers 180 artifacts totalling 20,971,381 bytes, all verified.
- Its base and launch commits are both `ab3a8df`. It records E0059's manifest digest `152e13d3…1b96`.

| 0.999 checkpoint | SHA-256 |
| --- | --- |
| Seed 7, looks 0–1,440 | `c1bee50a575006deb9c5bc68a44b15d66c1a097b072d39e0d43a2686e7473625` |
| Seed 17, looks 0–1,440 | `6eaee321e7309a176cf9865b3dc514da1f6019ce57baac11314b7a1fb06ab76f` |
| Seed 7, all looks | `7b179929e5b643681333e845610dc18fe09c659d908218308ac6ecace879541a` |
| Seed 17, all looks | `3aac88e704e7fa7179a7f99c589e7b5ae4a44b8eb529b5228338b8c71bf357e0` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `321307b346ea89698ff1e867dc1524bcd1fa3216cb72794efc6d9aae4e6d71b8` |
| `launch.py` | `0787e0c00f0defcb9fcd365b96fedfc3930af2595e0c34cc83fb4a65a9a69e59` |
| `seal.py` | `5360767625d86882cc54d1a813b9de7bae71cf8d6c419a8c7dd094f3d35a988c` |
| `verify_seal.py` | `b3eb62047e286787f943bedc50c379312c0caab1abf0ade13d784d7cdf345f30` |
