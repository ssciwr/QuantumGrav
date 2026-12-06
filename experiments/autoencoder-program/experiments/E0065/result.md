# E0065 the closing combination: second branch, second global block and clip 1,000, on E0058's recipe

**Decision: not promoted.** Combining batch 13's set Q (E0061's second pair-scorer branch, E0062's second global block and E0063's clip at 1,000) on E0058's recipe changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9539036.

- The paired gain was **+0.003558**, with a 95% interval of [0.000281, 0.006812].
- Both seeds were positive: +0.004385 for seed 7 and +0.002731 for seed 17.
- The interval excludes zero and both seeds favour the candidate, but the gain is below the 0.005 margin. E0058 remains the incumbent. The count of consecutive valid non-improvements rises from six to seven.
- This closes batch 13. The batch-13 review runs before any further experiment.

The coordinator re-verified the manifest and recomputed the primary, the additivity contrast and the three combined-minus-single contrasts from the sealed grids (E0061–E0063 at their own selected cutoffs), with the bootstrap `default_rng(20261202)`. All reproduced exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0065 EMA (primary)** | 1,365 / 0.61 / 0.9545268 | 1,436 / 0.60 / 0.9532804 | 0.9539036 |
| E0065 raw | 1,323 / 0.54 / 0.9509863 | 1,414 / 0.57 / 0.9480814 | 0.9495339 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.003558 | [0.000281, 0.006812] | +0.004385 / +0.002731 |
| Primary, split-half, control re-calibrated | +0.002951 | [−0.000254, 0.006322] | +0.003489 / +0.002413 |
| Primary, split-half, control locked | +0.001816 | [−0.001397, 0.005086] | +0.002869 / +0.000763 |
| Primary, leave-one-out, control re-calibrated | +0.004142 | [0.000987, 0.007309] | +0.004385 / +0.003900 |
| Primary, leave-one-out, control locked | +0.003384 | [0.000179, 0.006632] | +0.004385 / +0.002383 |
| Raw − E0058 raw (registered) | +0.003019 | [−0.000773, 0.006798] | +0.004433 / +0.001604 |
| EMA − own raw | +0.004370 | [0.002482, 0.006404] | +0.003541 / +0.005199 |
| Raw matched − shuffled | +0.8189 | [0.8103, 0.8275] | +0.8194 / +0.8183 |

**Descriptive: additivity and combined minus single.**

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| Sum of the three single-factor primaries | +0.004782 | | |
| Combined − additive prediction | −0.001224 | [−0.007194, 0.004644] | −0.000926 / −0.001521 |
| E0065 − E0061 | +0.001977 | [−0.000788, 0.004670] | +0.001918 / +0.002036 |
| E0065 − E0062 | +0.001913 | [−0.000885, 0.004838] | +0.002611 / +0.001215 |
| E0065 − E0063 | +0.002003 | [−0.001494, 0.005493] | +0.003314 / +0.000691 |

**Fragility (within 1 SE of the margin, so the standing block applies).** The primary is 0.87 bootstrap SE (0.001663) below the margin. Leave-one-out means range from +0.002918 to +0.004013. Removing the most favourable graphs gives +0.002918 (k = 1), +0.002418 (k = 2), +0.001979 (k = 3) and +0.001218 (k = 5): unlike E0061–E0063, the sign survives k = 5. Per-seed intervals were [0.000428, 0.008327] (seed 7) and [−0.002011, 0.007498] (seed 17). Per graph the candidate is favoured 34 to 29 (1 tie) on seed 7 and 39 to 24 (1 tie) on seed 17. The median-unbiased conditional estimate does not apply because the primary did not clear the margin. Both leave-one-out conventions keep the lower bound above zero (0.0010 re-calibrated, 0.0002 locked); both split-half intervals include zero (lower bounds −0.0003 re-calibrated and −0.0014 locked, the locked mean +0.0018).

**Reading.**
- **A resolved but sub-margin gain.** This is the first batch-13 record whose interval excludes zero. Against the sum of the single-factor gains (+0.0048) the combination is −0.0012 [−0.0072, +0.0046]: additivity is not rejected, nor is a combination worth little more than one factor. It is about +0.002 above each single factor, none resolved. All contrasts share E0058's locked states (per-graph correlation between records 0.38–0.64), so the single-factor gains are not independent and the additive prediction carries the control's noise three times.
- **Better fit throughout.** EMA development NLL over looks 1,320–1,440 was 32.67 and 32.60, against 33.92 and 33.46; the EMA minima, 32.28 and 31.97, are below E0058's (33.56 and 33.08); E0061's seed 7 (31.89) and E0059's 552,960-update states (31.33 and 31.60) went lower. Training loss was 2.7 and 1.3 nats lower and training-subset NLL 2.3 and 2.8 nats lower. The training-subset to development gap at the last block was 4.7 and 3.1 nats, against 3.6 and 1.1 for E0058 and 1.8–3.5 for E0061–E0063; the training-subset gains (2.3 and 2.8 nats) are about twice the development gains (1.2 and 0.9), so part of the extra fit does not transfer.
- **Errors.** The free versus true-prefix gap narrowed: −0.00139 [−0.00250, −0.00036]. Blocked misses fell to 513 from 601 and spacelike false proposals to 742 from 874; never-proposed misses rose to 787 from 726. These counts are at each state's selected cutoff (0.61 and 0.60 against the control's 0.52 and 0.58), so the shift is not attributable to the factors alone.
- **Curves.** At E0058's curve cutoffs, seed 7's EMA F1 slope was flat over looks 1,200–1,440 (−0.00003 per 10,000 updates) while seed 17's rose (+0.00031); there is no consistent plateau sign.
- **The trained network relies on every component.** Zeroing any of `second_glob2`, `second_glob`, `branch2_out` or `branch_out` costs 0.18–0.73 F1 on every graph; the seeds divide the work differently (seed 7 leans on `branch_out`, seed 17 on `branch2_out` and `second_glob2`). This measures co-adaptation; the matched contrasts E0065 − E0061, − E0062 and − E0063 (about +0.002 each, unresolved) are the attribution.
- **Clip.** The clip at 1,000 acted on 839 and 923 updates (about 0.3%); maxima 6.9 × 10⁴ and 3.4 × 10⁵; no value was non-finite.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No real launch failed and no fit was retried.

- **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the 25 shared tensors and the frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 shared-25 state hash and the global RNG state. `branch2_in` equals E0061's draw and `first_glob2` equals E0062's draw bitwise; `branch2_out` and `second_glob2` are zero.
- **Optimizer.** One Adam group of exactly 31 tensors at 0.002 with zero decay and `max_norm` 1,000.
- **Update 1.** The 25 shared pre-clip gradients and the loss vector equal E0058's bitwise; `branch2_out`'s and `second_glob2`'s gradients are finite and nonzero; `branch2_in`'s and `first_glob2`'s are exactly zero. Pre-clip norms 551.48 and 401.07 with clip coefficient 1.0 (E0058: 543.45 and 388.65 at 0.0184 and 0.0257). Step ratios to E0058's were 1.0 to 1.017.
- **Stream.** The first 192 updates and the full trace and orientation log equal E0058's archive; E0058 rebuilt for 192 updates reproduces its archived look 1.
- **Inherited checks.** Frozen tensors, closure and input gates; perturb-and-restore on all 31 parameters; replay of E0058 raw and EMA with grids equal to the archive; the resume-equality gate.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.002 with zero decay and `max_norm` 1,000; the decoder stayed frozen; 720 presentations per orientation.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity (64/64) passed.
- **Reference grids.** E0061–E0063's grids were verified against their manifests and their cutoffs against their sealed summaries.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `54e8d6e` (SHA-256 `59b40c5976e7befe0ed621a024629b8f70266e4167f959b3614f1f39fa24916b`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 175 s |
| Parallel fits | 14,827 s (14,757 and 14,743 s per seed) |
| Scoring | 76 s |

The pre-fit projection was 12,664 s per seed, against the 42,600 s run-stage deadline.

**Deviations.**
1. **A failed smoke directory was deleted (protocol breach, non-evidential).** The first smoke preflight failed because the merged `install_glob2` lacked `return model`. The worker fixed it and deleted that smoke directory before relaunching, against the plan's rule to preserve every failed launch directory. It happened before any real launch, and the failure is described in the sealed `repair-log.json`. It does not affect the evidence. The deletion falls between the plan commit (02:34:45Z) and the surviving smoke clock start (02:43:54Z); the real preflight began at 02:56:32Z with the committed runner.
2. **Two further smoke failures, preserved.** A stale 28-tensor optimizer assertion failed `smoke-test/launch-records/preflight` and `preflight-retry-02` (a macOS `sed -i` edit had not applied); after a fix, `preflight-retry-03`, the smoke fit and the smoke score passed. Both failed directories are preserved and named in `repair-log.json`.
3. The real runs used the final runner, unchanged since the passing smoke test.

## Archive

The coordinator re-verified `E0065/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b`.
- It covers 344 artifacts totalling 272,841,311 bytes, all verified.
- Its base and launch commits are both `54e8d6eb278e19bf45f71dc919b2e7cc35cc5393`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `b8dae9c459382951df37dbcbd98643cd55b11c7ed6239d90b8ab1433cceef223` |
| Seed 17 EMA | `7fcb48160efc272143cc4bff3c29cecea407c83882a3d85f648c5bccf49f4437` |
| Seed 7 raw | `a0b4c9c3eaa160b7cc2592d146593dd3c3a10b101f3595eff87a4ac4ff235c63` |
| Seed 17 raw | `9192a7b341162f0331a3181072adca683d2490d86136339ba149a1a01f1cd838` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `fbc39c54e93f99642635698dba2efbb739658e52b2b81fb2eda6721be3555fcc` |
| `launch.py` | `5bc2c1e76f8396a84f51bb047f25e9588c21f5a7acc94ff92362ff7d277b0f11` |
| `seal.py` | `b4550603aaa68a909ef3fe5f83cfa5e0f3dbe9a7f3dd91da4043055e88e6818e` |
| `verify_seal.py` | `682ab355676542d3032e4d617f729cf2b8ee76377f1b8efe25eb0e51b0ba7f22` |
| `analysis_extra.py` | `69e21698f72d7ff96fc1b48a05feb36c403fda430e118a0f7f0c75f94e2afe00` |
