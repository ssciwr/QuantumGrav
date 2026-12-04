# E0048 extend E0047's widened trajectory to 138,240 updates

**Decision: promoted.** E0048 continued E0047's widened three-pass model from 69,120 to 138,240 updates. Mean development free ordered cover-link F1 rose from 0.9107084 (E0044) to 0.9198438.

- The paired gain was **+0.009135**, 95% interval [0.004953, 0.013269].
- Both seeds gained: +0.012509 for seed 7 and +0.005762 for seed 17.
- The gain clears the 0.005 margin, both seeds favor the candidate, and the interval's lower bound is positive.
- E0048 becomes the incumbent, and the count of consecutive valid non-improvements resets from three to zero.

The coordinator recomputed the primary contrast independently from the sealed grids and reproduced it exactly:
- the lowest-cutoff argmax for each seed;
- E0044's grid at cutoff 0.55, bit-equal to E0044's own archive;
- the 10,000-resample bootstrap with `default_rng(20261202)`.

The selected looks are the earliest raw-NLL minima over all 1,441 looks.

| Seed | E0044 raw F1 | E0048 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9089860 | 0.9214947 | +0.012509 | 1,370 / 0.64 | 0.924393 / 1,427 / 0.58 |
| 17 | 0.9124308 | 0.9181929 | +0.005762 | 1,320 / 0.66 | 0.920671 / 1,415 / 0.55 |

Looks are 96 updates apart. The first 720 looks reproduce E0047's even looks bit for bit.

The selected cutoffs moved up from 0.49–0.55 for the earlier arms to 0.64–0.66.

**The gain is robust to the cutoff rule.** With checkpoints fixed:
- under split-half cross-fitted cutoffs it is +0.009577 [0.005601, 0.013555];
- under leave-one-out cutoffs it is +0.009694 [0.005584, 0.013770].

## Attribution (descriptive)

Two factors changed together against E0044: the encoder hidden width (48 to 96 units, added function-preservingly) and the update budget (69,120 to 138,240). E0044, E0046, E0047 and E0048 form a 2×2 design. All four share graphs, seeds, pool and batch sequence.

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| Width at 138,240 updates: E0048 − E0046 | +0.007105 | [0.003504, 0.010669] | +0.009295 / +0.004916 |
| Budget with the widening: E0048 − E0047 | +0.005694 | [0.002226, 0.009067] | +0.007605 / +0.003783 |
| Interaction: E0048 − E0047 − E0046 + E0044 | +0.003664 | [−0.000754, 0.008147] | +0.004392 / +0.002937 |

Both single-factor steps into E0048 are resolved and positive in both seeds. Neither factor qualified on its own against E0044: E0046 gave +0.002030 and E0047 gave +0.003441.

The interaction is positive but unresolved. It is close in size to the +0.003554 found for the third pass and the budget in batch 09. Both point estimates suggest that extra capacity makes extra budget more valuable, but neither is resolved at the selected cutoffs, and the two share E0044 and the development graphs. With checkpoints fixed, this interaction is +0.004301 [−0.000094, 0.008706] under split-half cutoffs and +0.005555 [0.001131, 0.010030] under leave-one-out cutoffs.

The truncation arm is the earliest raw-NLL minimum within looks 0–720. Those looks are E0047's even looks, which the pre-launch amendment accounted for. The arm selected looks 648 and 706, as the amended plan required. On their own, these states gave +0.004478 [0.001309, 0.007706] over E0044. The second 69,120 updates added +0.004658 [0.000967, 0.008244] over the truncation arm.

## Secondary contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0044 raw | +0.011823 | [0.007908, 0.015553] |
| EMA − own raw | +0.002688 | [0.000709, 0.004681] |
| Raw matched − shuffled | +0.790418 | [0.782408, 0.798379] |
| EMA − E0044 raw, split-half cutoffs | +0.010341 | [0.006580, 0.014034] |
| EMA − E0044 raw, leave-one-out cutoffs | +0.012337 | [0.008512, 0.016035] |
| EMA − own raw, split-half cutoffs | +0.000764 | [−0.001343, 0.002857] |
| EMA − own raw, leave-one-out cutoffs | +0.002643 | [0.000672, 0.004646] |

The EMA arm again sits above the raw arm. It is the fourth record in a row, after E0045, E0046 and E0047, where EMA − own raw is resolved above zero, and both seeds have favored EMA in every constant-rate record since E0044. It is descriptive and does not change the promoted states, which are the raw-selected ones.

**Ablation.** Zeroing `second_wide` at the selected raw states lowered F1 to 0.209 for seed 7 and 0.297 for seed 17. The network has co-adapted to the added units. The contrasts above give their marginal contribution.

## Curves, norms and NLL

The descriptive F1 curve was measured at cutoff 0.55 every 12th look. It was never used for selection. Over looks 960–1,440 its slope was 0.0004–0.0008 per 10,000 updates for every seed and state. The curve is flattening, and it is measured at a cutoff well below the selected ones.

| Seed | Raw curve maximum (look) | EMA curve maximum (look) |
| --- | --- | --- |
| 7 | 0.922841 (1,416) | 0.924174 (1,368) |
| 17 | 0.917293 (1,416) | 0.920802 (1,440) |

The Frobenius norm of `second_wide` rose from 6.88 and 7.21 at update 69,120 to 8.84 and 9.46 at the end. It was still rising. The third-pass norm rose from 3.43 and 3.70 to 3.90 and 4.13.

| Seed | Raw minimum NLL (look): E0048 | E0047 | E0046 | E0044 | EMA minimum (look) |
| --- | --- | ---: | ---: | ---: | --- |
| 7 | 53.726 (1,370) | 58.532 | 59.488 | 63.003 | 52.134 (1,427) |
| 17 | 56.103 (1,320) | 59.011 | 58.909 | 61.932 | 54.364 (1,415) |

Over looks 1,320–1,440, the raw development NLL median was 55.449 and 57.562, against 61.472 and 60.473 for E0046 at the same updates.

## Checks

All gates passed on the first real launch.

- **Storage.**
  - The mount and the device were verified, with 347 GiB free.
  - The probe ran only inside `E0048/attempt-01/`.
- **Stale-label scan.** Before launch, every `experiment_id` label is E0048. The remaining old constants are legitimate references.
- **Preflight.**
  - **Start identity.** The development encoder output, raw and EMA NLL at look 0, and the widening tensors equal E0047's.
  - **First 48 updates.** The batches and orientation over the first 48 updates equal E0047's, and so does the raw state at update 48.
  - **Gradients at updates 1 and 2.** At update 1, `second_wide`'s gradient is nonzero and `first_wide`'s is exactly zero. Both are nonzero at update 2.
  - **Replays.** E0044, E0046 and E0047 raw replayed at their sealed cutoffs within 1e-6, with grids equal to their archives.
- **Prefix gate at look 720 (update 69,120).** Every sub-check passed for both seeds:
  - the batch trace equals E0047's;
  - the orientation from the actual dual flags equals E0047's;
  - the raw state hash, raw NLL and EMA NLL at looks 0–720 equal E0047's looks 0, 2, …, 1,440;
  - all 19 Adam step counts are 69,120.
- **Post-fit.**
  - All 19 tensors took 138,240 Adam steps in one group, at a constant rate of 0.001 with zero weight decay.
  - Every pass covered all 6,144 rows once, with 360 presentations per orientation.
  - The decoder stayed bitwise frozen.
- **Scoring.** Callback equivalence, free target substitution, cyclic shuffle and cover validity passed. All 64 covers were valid in every arm.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was first registered at `33fc46b`.

**Pre-launch amendment.** The first worker found that the original truncation-arm requirement could not be met. It required the arm to reproduce E0047's selection, but E0047's selected looks (1,379 and 1,431) are odd, while this run's looks 0–720 fall on E0047's even looks only. The worker stopped before writing any source or launching anything. The coordinator replaced the requirement with an even-look check and pushed the amended plan at launch commit `69d37fd` (SHA-256 `7b1a6b55e64c65b4802cdcfb9eb4a9bdd807dc05fe72d9b72b9eb6cbf033fecd`). The same Claude Sonnet 5.5 worker, at low effort, then ran it. The amendment is recorded in the sealed `deviations.json`.

| Stage | Time |
| --- | ---: |
| Preflight | 95 s |
| Parallel fits | 3,037 s (about 2,974 s per seed) |
| Scoring | 71 s |

The wall clock was 3,210 s, consistent with the stages.

**Launches and repairs.** There were no failed real launches and no fit replacements. The only repair is smoke-only: the historical calibration helper wrote six smoke `validation_sweep.json` files without the `non_evidential` marker. The worker added the marker in place and logged it in `repair-log.json`.

**Input width.** `first_wide` takes the 15-wide encoder input, as in E0047. E0047's record documents the plan-text error behind this. E0048's plan states the width correctly.

## Archive

The coordinator re-verified `E0048/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6`, and it covers 305 artifacts totalling 143,891,063 bytes, all verified.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 raw (promoted) | `ba0b929bb3e4ddcce091023e0dcb9114c39bf554243b9ab1aa4abee69935c6dd` |
| Seed 17 raw (promoted) | `bf2633fccdc20ecbbbc2aae5d54390914c5bb5cc42b139445985aab03cef6f1b` |
| Seed 7 EMA | `8eb857946a22c8535932a055f93486eef794190a12824ff046d049e3348f3454` |
| Seed 17 EMA | `856e25706fd2ad3a330c526fa44a6fa11bcefdfc36851475af1377e876f382d2` |
| Seed 7 truncation | `9a610942cc387670beb7fba134e4fb1672960c35dda8e2eab02903aa884e211c` |
| Seed 17 truncation | `53c279bf15269222e057941770b3d113a63fdf6e9856c92f991df8d40e1152be` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139` |
| `launch.py` | `80f12b083fad1e2f47f0cc60e2defdea9846dc570ab029c405c4b59c41174597` |
| `seal.py` | `5998309df8f906f44cf309b7bc411f6a336d80802a9f2b16e87b62d2408e4b92` |
| `verify_seal.py` | `2e47091742e9e64bf14ec8d64ab6efff9c5305a6b160cfce71db70ad3743d3ee` |
