# E0046 extend E0044's trajectory to 138,240 updates

**Decision: not promoted.** Continuing E0044's own trajectory from 69,120 to 138,240 updates raised mean development free ordered cover-link F1 from 0.9107084 to about 0.91274.

- The paired gain was **+0.002030**, 95% interval [−0.001562, 0.005476].
- Both seeds were positive: +0.003214 for seed 7 and +0.000846 for seed 17.
- The gain is below the 0.005 margin, and the interval includes zero.
- E0044 remains the incumbent. The count of consecutive valid non-improvements rises from one to two. This record opens batch 10.

| Seed | E0044 raw F1 | E0046 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9089860 | 0.9121996 | +0.003214 | 1,371 / 0.53 | 0.9145229 / 1,436 / 0.53 |
| 17 | 0.9124308 | 0.9132770 | +0.000846 | 1,361 / 0.49 | 0.9161214 / 1,435 / 0.56 |

Looks are 96 updates apart. The first 720 looks reproduce E0044's even looks bit for bit.

The EMA secondary is stronger than the primary, as in E0042. EMA − E0044 raw was +0.004614 [0.001514, 0.007722], positive in both seeds, and EMA − own raw was +0.002584 [0.000766, 0.004481]. The registered primary is the raw arm, and the EMA contrasts stay descriptive, so they do not qualify the record.

## F1 learning curve

Free F1 was measured at E0044's locked cutoff (0.55 for both seeds) every 12th look, at 121 points. It is descriptive and was not used in selection. The slope is an ordinary least-squares fit over looks 960–1,440 (41 points), per 10,000 updates.

| Seed | State | Look 720 | Maximum (look) | Look 1,440 | Slope, looks 960–1,440 |
| --- | --- | ---: | --- | ---: | ---: |
| 7 | raw | 0.90708 | 0.91228 (1,200) | 0.90824 | +0.000414 |
| 7 | EMA | 0.91007 | 0.91369 (1,428) | 0.91318 | +0.000629 |
| 17 | raw | 0.90742 | 0.91295 (1,368) | 0.91230 | +0.001055 |
| 17 | EMA | 0.91276 | 0.91650 (1,416) | 0.91545 | +0.000792 |

Over the last third of E0044's own run the corresponding raw slopes were +0.002334 (seed 7, at its 0.60 cutoff) and +0.000931 (seed 17). The curves have flattened to 0.0004–0.0011 per 10,000 updates but are still rising slightly. Point-to-point noise is comparable to the total rise, so single-point maxima are not meaningful. Doubling the budget again moved the selected F1 by about 0.002, less than one bootstrap interval half-width. The budget lever is close to exhausted for the three-pass model.

**Third-pass norm.** The Frobenius norm grew from 3.80 and 4.04 at update 69,120 to 4.37 and 4.48 at the end, still rising slowly.

**Ablation.** Zeroing the trained third pass at the selected states lowered F1 by 0.85–0.91. The trained network has co-adapted to the pass, as in E0042 and E0044.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0044 raw | +0.004614 | [0.001514, 0.007722] |
| EMA − own raw | +0.002584 | [0.000766, 0.004481] |
| Raw matched − shuffled | +0.779939 | [0.772114, 0.787735] |
| Truncation: best of looks 0–720 − E0044 raw | 0 | [0, 0] |
| Raw − E0044 raw, split-half cutoff cross-fit | +0.002172 | [−0.001343, 0.005721] |
| Raw − E0044 raw, leave-one-out cutoffs | +0.000746 | [−0.002832, 0.004261] |
| EMA − E0044 raw, split-half cutoff cross-fit | +0.003950 | [0.000828, 0.007118] |
| EMA − E0044 raw, leave-one-out cutoffs | +0.003734 | [0.000397, 0.007047] |

The truncation arm selected candidate looks 671 and 703, which are E0044's selected looks 1,342 and 1,406, at the same cutoffs. It reproduces E0044's selection exactly, as the prefix gate requires. Under leave-one-out cutoffs the primary's seed deltas split: +0.003961 for seed 7 and −0.002469 for seed 17.

## NLL

| Seed | Raw median, looks 600–720 (E0044 at the same updates) | Raw median, looks 1,320–1,440 | Raw minimum (look) | EMA minimum (look) | E0044 raw minimum |
| --- | --- | ---: | --- | --- | ---: |
| 7 | 64.540 (64.642) | 61.472 | 59.488 (1,371) | 58.206 (1,436) | 63.003 |
| 17 | 64.061 (64.025) | 60.473 | 58.909 (1,361) | 57.630 (1,435) | 61.932 |

The extra budget lowered the raw development NLL minimum by 3.5 nats for seed 7 and 3.0 for seed 17, while the selected free F1 rose by only about 0.002. Likelihood and free F1 continue to decouple, as in E0041.

## Checks

All gates passed on the first real launch.

- **Storage.** The mount, a device distinct from the checkout's, and at least 500 MiB free were verified. The probe ran only inside `E0046/attempt-01/`.
- **Preflight.**
  - The first 24 and 48 updates' batches and orientation equal E0044's. The raw state hash at update 48 equals E0044's look 1. Raw and EMA NLL at look 0 equal E0044's.
  - The frozen-tensor and perturb-and-restore checks passed.
  - E0044 raw replayed at its locked cutoffs within 1e-6, and its 99-threshold grid equals the archive exactly.
- **Prefix gate at look 720 (update 69,120)**, logged per sub-check and true for both seeds:
  - the batch trace equals E0044's;
  - the orientation from the actual dual flags equals E0044's;
  - the raw state hash, raw NLL and EMA NLL at looks 0–720 equal E0044's looks 0, 2, …, 1,440;
  - all 16 Adam step counts are 69,120.
- **Post-fit.** Every parameter took 138,240 Adam steps in one group at a constant rate of 0.001 with zero weight decay. Every pass covered all 6,144 rows, with 360 presentations per orientation. The decoder stayed bitwise frozen.
- **Scoring.** Callback equivalence, free target substitution, cyclic shuffle and cover validity passed. All covers were valid.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `7b49ea2`, SHA-256 `e1213a331dd631e9fff14f4a400b462963828f98ef04dc3bf50e1ed5a8a442df`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 86.5 s |
| Parallel fits | 2,902 s (about 2,841 s per seed) |
| Scoring | 60.7 s |

The wall clock was 3,063 s, consistent with the stages.

The evidential attempt had no failed launches, repairs or protocol deviations. The non-evidential smoke test, preserved in `smoke-test/`, needed two harness repairs before it passed, and both are recorded in the sealed `deviations.json` and `repair-log.json`:

1. The launcher's gate check rejected the injected `non_evidential` marker. The launcher and the score-mode gate readers now ignore that key.
2. `argparse` read a `-retry-02` label as an option. The launcher now passes `--opt=value`.

The real launch used the final runner. Six smoke `calibration/validation_sweep.json` files lack the marker; every smoke summary and gate file carries it. Outputs use launch-specific paths, and post-fit checks are asserted only after all fit outputs are written.

## Archive

The coordinator re-verified `E0046/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `33b4fd4985b3bd6e8d1a9383efee81088fb18530bbc4b885bb01c29e3608dc82`, and it covers 307 artifacts totalling 132,294,412 bytes, all verified.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 raw | `2fecc3f5b18c9ebe4b8ac8d7b492b817f14a0f41f5530be9ef84f277c4c0050a` |
| Seed 7 EMA | `3e37975913b9239eef98c317bcaecd525db5c1e364d45b7fd7dbc9639f63e625` |
| Seed 17 raw | `26bab025fc9a335971c7b93d5d11420d9fd6c9f7f073623352d4d37235d04b60` |
| Seed 17 EMA | `79ac2e8415d2994891f079c49fe5177a1fe81189652f7e0ae4e1e733a9b6dd6b` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `85ab5f44a8640a8a9345d21811f02782fb0c856328d382df818c2cd5b1610fe5` |
| `launch.py` | `4571cb7e126db57334ac5571c4dde0e2cf731f68d8cf6e87da59062ba8ef8b8d` |
| `seal.py` | `03f25a74eaa7c99b7b6e24993d66ab6d8b6db3da71a80cd54ac6754e1d2d2f4a` |
| `verify_seal.py` | `9fe08d5ac7a1a1105faceb497a60d2fca26ef37899b9154533740493533d2fbc` |
