# E0064 constant learning rate 0.004 on E0058's recipe

**Decision: not promoted (regression).** Doubling the constant Adam rate from 0.002 to 0.004 on E0058's recipe changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9478663.

- The paired change was **−0.002479**, with a 95% interval of [−0.006633, 0.001625].
- Both seeds were negative: −0.004376 for seed 7 and −0.000582 for seed 17.
- E0058 remains the incumbent. The count of consecutive valid non-improvements rises from five to six.
- The mean is negative, so the rate 0.004 does not enter E0065's set Q. Q stays at three factors: E0061's second pair-scorer branch, E0062's second global block and E0063's outlier-guard clip.

The coordinator re-verified the manifest and recomputed the primary contrast from the sealed grids: the earliest EMA-NLL minima (looks 1,385 and 1,397), the argmax over cutoffs with ties to the lowest, E0058's archived grids at its locked cutoffs (equal to this record's replay), and the bootstrap with `default_rng(20261202)`. It reproduced exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0064 EMA (primary)** | 1,385 / 0.60 / 0.9457656 | 1,397 / 0.65 / 0.9499669 | 0.9478663 |
| E0064 raw | 1,366 / 0.58 / 0.9420221 | 1,370 / 0.57 / 0.9434114 | 0.9427167 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | −0.002479 | [−0.006633, 0.001625] | −0.004376 / −0.000582 |
| Primary, split-half, control re-calibrated | −0.002613 | [−0.006576, 0.001365] | |
| Primary, split-half, control locked | −0.003748 | [−0.007938, 0.000374] | |
| Primary, leave-one-out, control re-calibrated | −0.002039 | [−0.006159, 0.001995] | |
| Primary, leave-one-out, control locked | −0.002798 | [−0.007022, 0.001313] | |
| Raw − E0058 raw (registered) | −0.003799 | [−0.007997, 0.000326] | −0.004531 / −0.003066 |
| EMA − own raw | +0.005150 | [0.002913, 0.007359] | +0.003744 / +0.006555 |
| E0058's own EMA − raw (reference) | +0.003830 | [0.001845, 0.005848] | +0.003589 / +0.004072 |
| Raw matched − shuffled | +0.8106 | [0.8027, 0.8183] | +0.8102 / +0.8110 |

The raw secondary is negative under all four cross-fit conventions; with the control locked its intervals exclude zero (split-half −0.005109 [−0.009348, −0.000930], leave-one-out −0.005302 [−0.009580, −0.001178]). Per graph the control is favoured 36 to 28 on seed 7 and the graphs split 32 to 32 on seed 17. The fragility block was not required and not run.

**Reading.**
- **Fast start, worse end.** At looks 300–360 the EMA development NLL was 3.5 and 4.0 nats below E0058's; by looks 660–720 it was 1.4 nats lower on seed 7 and 0.4 higher on seed 17, and over looks 1,320–1,440 it was 2.9 and 1.4 nats worse (36.81 and 34.89 against 33.92 and 33.46). Training loss over the last block was 6.4 and 4.7 nats higher. EMA training-subset NLL was 3.6 nats higher on seed 7 but level on seed 17 (+0.3), whose development NLL was 1.4 nats worse. At 0.004 the fit settles at a higher loss; seed 7 shows no over-fitting, while seed 17's train–development gap doubled (1.1 to 2.3 nats).
- **Curves.** On seed 7 the EMA F1 curve peaked at look 948 and declined (slope −0.0001 per 10,000 updates over looks 960–1,440, against +0.0006 for E0058); seed 17 matched E0058.
- **Noise.** EMA over raw widened again, to +0.0052 (E0058 +0.0038, E0053 +0.0044): the averaging recovers part of the loss, not all of it. Updates above a pre-clip norm of 10⁴ rose to 17 and 16 (E0058: 11 and 7), and seed 17's maximum reached 1.05 × 10⁶; no value was non-finite.
- **Errors.** The free versus true-prefix gap was unchanged (−0.000785 [−0.002304, 0.000790]). Never-proposed misses rose to 958 from 726 and spacelike false proposals fell to 782 from 874, at each state's selected cutoff (0.60 and 0.65 against the control's 0.52 and 0.58), so the shift is not attributable to the rate alone.
- **Rate curve** (comparison of contrasts, not a new test): 0.001 → 0.002 gave +0.002566 on E0051's recipe and +0.005473 on E0055's; 0.002 → 0.004 gives −0.002479 on E0058's. At this budget a constant 0.004 is too high; the constant-rate optimum lies below 0.004, at 0.002 or between 0.002 and 0.004 (untested). A schedule that starts high and decays was not tested; E0064's early lead had gone by looks 660–720 on seed 17.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No launch failed and no fit was retried.

- **Start identity against E0058,** built with E0058's sealed runner, all bitwise.
- **Optimizer.** One Adam group of exactly 25 tensors at 0.004 with zero decay and `max_norm` 10.
- **Update 1.** Pre-clip and post-clip gradients and the loss vector equal E0058's bitwise (norms 543.45 and 388.65, coefficients 0.0184 and 0.0257). Step-norm ratios to E0058's were 1.9999977 to 2.0000298 over the 19 tensors that stepped; the maximum parameter difference after update 1 was 0.0020.
- **Stream.** The first 192 updates and the full trace and orientation log equal E0058's archive; E0058 rebuilt for 192 updates reproduces its archived look 1.
- **Inherited checks.** Frozen tensors, closure and input gates; perturb-and-restore; replay of E0058 raw and EMA with grids equal to the archive; the resume-equality gate at the new rate.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.004 with zero decay; the decoder stayed frozen; 720 presentations per orientation.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity passed.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `40b3f2f` (SHA-256 `c307973dd85ce20488909d7c2a56cbccc64a278bc8998ff4a5007777db911264`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 155 s |
| Parallel fits | 10,463 s (10,394 s per seed) |
| Scoring | 67 s |

The pre-fit projection was 8,983 and 9,071 s, against the 42,600 s run-stage deadline.

**Deviations.**
1. The update-1 gate additionally required bitwise equality of the post-clip gradients (stricter than the plan).
2. `analysis_extra.py` was copied from E0063 but not run, because the primary is far from the margin; it is committed for completeness and produced no sealed output.
3. No `repair-log.json` was needed.

## Archive

The coordinator re-verified `E0064/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `975e746ab50ed0482e8f2559fd2dba8730fa8f3f8ebbac1ded072af2f117250c`.
- It covers 307 artifacts totalling 270,497,275 bytes, all verified.
- Its base and launch commits are both `40b3f2f293cbff0c4b57629faa548e7c6a5f95dd`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `380ef609e113e4a976f5df70757a9c74e3a24b83173092d6baea0f3cad7004b6` |
| Seed 17 EMA | `a938976822d5da8da4bc96b2e5612dd3501a63aa648f0cb80f33987590727748` |
| Seed 7 raw | `b5af5cb396b4d6ba8319c93716c2c70586ce6ca4c76fc1d2c8ce5fba14c7af88` |
| Seed 17 raw | `3a1ea0f04b4e463a7093f685ed7c2efeabee9bab6c0604f40d729a3a78bc5a9b` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `e53753bc368f9278ddba1970f19db03f0578feb895c5c29825dd9277b42196f0` |
| `launch.py` | `085eb904e2b41cc494537d12bc0ec5ee4f6ae6a9cbbe867bd833a622ee300fe7` |
| `seal.py` | `c58f1bd2fab02e925e2791ab52a3a9bdb1ce15f8a81a7b85b32715b8ab717a57` |
| `verify_seal.py` | `cbb244dae471331eb4eaaf86b8e06b8e6a49c447809f7af78abc9df2bb543c72` |
| `analysis_extra.py` (not run) | `f97bd19a744192b4fb0ca374473a4180378c073c6effcaf46c4951c3efe790e1` |
