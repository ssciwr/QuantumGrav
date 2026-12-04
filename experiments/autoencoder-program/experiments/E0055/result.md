# E0055 the pre-registered budget step: E0051 plus the pair-scorer branch at 276,480 updates

**Decision: promoted.** Doubling E0051's budget to 276,480 updates and adding E0052's pair-scorer branch, as the batch-11 rule required, raised mean development free ordered cover-link F1 on the EMA primary arm from 0.9312840 (E0051) to 0.9448721.

- The paired gain was **+0.013588**, with a 95% interval of [0.009118, 0.017797].
- Both seeds were positive: +0.011044 for seed 7 and +0.016132 for seed 17.
- The gain clears the 0.005 margin, both seeds favor the candidate, and the lower bound is positive. E0055 becomes the incumbent and the count of consecutive valid non-improvements resets from three to zero.

The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly. The recomputation covered the argmax over cutoffs with ties going to the lowest (0.54 and 0.64), E0051's grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0055 EMA (primary)** | 1,435 / 0.54 / 0.9435682 | 1,434 / 0.64 / 0.9461759 | 0.9448721 |
| E0055 raw | 1,420 / 0.66 / 0.9416936 | 1,371 / 0.52 / 0.9443437 | 0.9430187 |
| Truncation arm (looks 0–720) | 719 / 0.58 / 0.9344874 | 717 / 0.62 / 0.9342453 | 0.9343663 |
| E0051 EMA (control, locked) | 1,419 / 0.66 / 0.9325244 | 1,417 / 0.59 / 0.9300437 | 0.9312840 |
| E0051 raw (locked) | 1,426 / 0.64 / 0.9299470 | 1,288 / 0.48 / 0.9261218 | 0.9280344 |
| E0052 EMA (locked) | 1,438 / 0.58 / 0.9344874 | 1,434 / 0.62 / 0.9342453 | 0.9343663 |

E0055's looks are 192 updates apart; E0051's and E0052's are 96 updates apart.

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| EMA − E0051 EMA (primary) | +0.013588 | [0.009118, 0.017797] | +0.011044 / +0.016132 |
| Primary, split-half cutoffs | +0.013043 | [0.008388, 0.017498] | +0.01089 / +0.0152 |
| Primary, leave-one-out cutoffs | +0.012515 | [0.007893, 0.016805] | +0.01033 / +0.0147 |
| Raw − E0051 raw (registered) | +0.014984 | [0.009766, 0.019902] | +0.011747 / +0.018222 |
| Raw, split-half cutoffs | +0.014137 | [0.00895, 0.019084] | +0.00969 / +0.01859 |
| Raw, leave-one-out cutoffs | +0.014784 | [0.009492, 0.019761] | +0.0118 / +0.01777 |
| Truncation − E0051 EMA | +0.003082 | [0.000318, 0.005889] | +0.001963 / +0.004202 |
| EMA − truncation (second 138,240 updates) | +0.010506 | [0.006755, 0.014212] | +0.009081 / +0.011931 |
| EMA − E0052 EMA | +0.010506 | [0.006755, 0.014212] | +0.009081 / +0.011931 |
| EMA − own raw | +0.001853 | [0.00019, 0.003563] | +0.001875 / +0.001832 |
| Raw matched − shuffled | +0.8119 | [0.8043, 0.8194] | |

The split-half and leave-one-out rows also re-calibrate the control's cutoff. With E0051's cutoffs locked they give +0.012414 [0.007783, 0.016853] and +0.012388 [0.007775, 0.016693] (batch-11 review).

**Attribution.** The truncation arm reproduces E0052's sealed EMA selection exactly on both seeds: the look (times two), cutoff, F1, grid, checkpoint tensors and NLL. On the measured path, branch first and budget second, the branch step gave +0.0031 and the second 138,240 updates, with the branch present, +0.0105. The branch's effect at 276,480 updates, the budget's effect without it, and their interaction are unmeasured, so this is a sequential split, not an attribution. The second-half step alone, +0.010506 [0.006755, 0.014212], clears the margin, so the promotion does not rest on E0052's smaller gain.

**NLL and training loss.** Both kept falling through the second half. Over looks 1,320–1,440, the EMA development NLL medians were 38.56 and 36.51, against 44.49 and 46.30 at looks 660–720 (E0052's end). Training loss fell from 50.86 and 51.33 to 42.85 and 41.26. The EMA minima were 37.682 and 35.903, against 46.963 and 49.092 for E0051. The running training loss stays above raw development NLL, but the margin narrowed from 4.2 and 3.0 nats at looks 300–360 to 0.9 and 1.4 at looks 1,320–1,440, so the fit to training graphs is improving faster than to development graphs. The running loss mixes dual passes and moving iterates, so this is not a direct overfitting test. Development NLL was still falling at the end (raw slopes −1.9 and −0.8 nats per 100 looks).

**Curves.** Over looks 960–1,440, the EMA F1 slopes at E0051's cutoffs were +0.0006 and +0.0012 per 10,000 updates. Both curves were still rising at 276,480 updates, more slowly over looks 1,200–1,440 (+0.0005 and +0.0003 per 10,000 updates), and both EMA selections fell in the last ten looks.

**Diagnostics** (descriptive, E0051's definitions).
- The free versus true-prefix gap was +0.007487, against +0.008076 for E0051 and +0.008475 for E0052. E0055 − E0051 was −0.000589 [−0.001843, 0.000676], which is unresolved.
- Missed cover links fell from 2,024 (E0051) to 1,561, mostly never-proposed links (1,316 to 918). Spacelike false proposals fell from 1,020 to 882. Correct accepts rose from 21,018 to 21,481, and their median margin from 3.84 to 4.63.
- Zeroing `branch_out` lowers F1 by 0.43–0.50, so the trained scorer now depends on the branch; the restore was exact.
- Final raw norms: `branch_out` 9.85 and 10.90, `second_glob` 12.89 and 14.73, `second_wide` 9.83 and 9.94, third pass 4.30 and 4.54.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No real launch failed.

- **Start identity against E0052**, all bitwise: the model state after construction, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
- **E0051 equivalence.** With `branch_out` zero, the residual matrix equals E0051's.
- **Optimizer.** One Adam group of 25 tensors at 0.001. At update 1 `branch_out` had a nonzero gradient and `branch_in`'s was exactly zero.
- **First 192 updates.** The batches, orientation, raw hash, raw NLL and EMA NLL at look 1 equal E0052's look 2.
- **Stream.** The generator yields 1,440 passes; the first 720 equal E0052's archived trace.
- **Prefix gate at look 720.** The batch trace, orientation, raw hashes and raw and EMA NLL at looks 0–720 equal E0052's even looks, the look-720 raw state equals E0052's final raw state, and all 25 tensors had 138,240 Adam steps.
- **Post-fit.** 1,440 passes, each covering all 6,144 rows once, with 720 presentations per orientation. Every tensor took 276,480 steps at a constant 0.001 with zero decay, and the decoder stayed bitwise frozen.
- **Inherited checks.** Frozen tensors, closure and input gates, perturb-and-restore on all 25 parameters, and replays of E0051 raw and EMA and E0052 EMA with grids equal to the archive.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `232c1d7` (SHA-256 `a242d83c908d53ae26a018f92c080d7d43f865df969c61ca6ac8fb9588eaa86f`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 118 s |
| Parallel fits | 10,650 s (10,582 s per seed) |
| Scoring | 79 s |

The pre-fit projection was 10,254 s from the smoke timing and 12,366 s from E0052's rate, both within the 17,400 s run-stage deadline. The comparison is not compute-matched: E0055 took twice E0051's updates and 3.05 times its fit time per seed (10,582 against 3,473 s); the branch raises the cost per update by about 1.5 times. The user raised the time cap to 12 hours during the fit; the running launcher kept its 4 h 50 min deadline, which the run did not reach.

**Deviations**, all in the sealed `protocol-deviations.json` and `repair-log.json`:
1. **Smoke-only failure.** One smoke preflight failed a sanity assertion that E0052's EMA mean equal 0.9343663 within 5e-8; the true mean, 0.93436635, is 5.05e-8 away. The worker widened the tolerance to 1e-7. The failed directory is preserved and named in the repair log.
2. **Look-720 sub-checks** are recorded during the fit and enforced after it, so that every fit output is written first. Per-look mismatches against E0052 would have aborted the fit immediately; none occurred.
3. **First-192-update gate.** The candidate runs 192 updates against E0052, and E0051 is rebuilt for 48 updates.
4. **Comparator mapping.** E0051 and E0052 NLL and training-loss medians use their look 2k against this run's look k. The looks 1,320–1,440 block has no comparator.
5. **Extra descriptive outputs.** E0052 EMA diagnostics and an F1 slope over looks 480–720.

## Archive

The coordinator re-verified `E0055/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827`.
- It covers 350 artifacts totalling 274,845,619 bytes, all verified.
- Its base and launch commits are both `232c1d7563720bc7c18f78b449c34019db111e1e`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb` |
| Seed 17 EMA | `5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d` |
| Seed 7 raw | `558c22d43ce54697078ec355d20833c4cdb7b9ad3589d763301d9c9173131c55` |
| Seed 17 raw | `2e6e2adc3cc55ac6bf83fe64efee91b60b826512d44871d7680fbfa0244ff2a6` |
| Seed 7 truncation | `1e6d6215cd5051974d199e8b47320ab046c3be813db8628aaae18c6fc6b9669b` |
| Seed 17 truncation | `f720a3e46138dd8ffeaca17651c14d737cb4e981f14037930a3d9b20413df9e6` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `75a62e7888efc2c2e6487a6fcbe9cc33ea00276978f32fb1048bf9ce50289eb8` |
| `launch.py` | `fa47d7a96ee7fc643088cf8642d1a859b60abbe10673a48d0f59eccd04c7431e` |
| `seal.py` | `8a04c89d20ead01b9d581188656edc5271c596483895657357bceca12b1f44a1` |
| `verify_seal.py` | `00d2705ca3af91413d4b0da013edf059f4fa39d0f15973fb98fc291590f33f5e` |
