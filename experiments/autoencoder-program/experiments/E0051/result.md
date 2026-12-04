# E0051 a global causal-order input block on E0048's recipe

**Decision: promoted.** E0051 is the first record under the EMA-primary amendment. It added one encoder block that reads global causal-order inputs: the sizes of each atom's causal past and causal future, and the mean features over each. This raised mean development free ordered cover-link F1 from 0.9225319 (E0048 EMA) to 0.9312840 (E0051 EMA).

- The paired gain was **+0.008752**, 95% interval [0.005230, 0.012260].
- Both seeds gained: +0.008132 for seed 7 and +0.009372 for seed 17.
- The gain clears the 0.005 margin, both seeds favor the candidate, and the interval's lower bound is positive.
- E0051 becomes the incumbent through its EMA states. The count of consecutive valid non-improvements resets from two to zero.

The coordinator recomputed the primary contrast independently from the sealed grids and reproduced it exactly:
- the earliest EMA development-NLL minima, read from the sealed curves (looks 1,419 and 1,417);
- the lowest-cutoff argmax for each seed;
- E0048's EMA grids at the locked cutoffs, bit-equal to E0048's own archive;
- the 10,000-resample bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0051 EMA (primary)** | 1,419 / 0.66 / 0.932524 | 1,417 / 0.59 / 0.930044 | 0.931284 |
| E0051 raw | 1,426 / 0.64 / 0.929947 | 1,288 / 0.48 / 0.926122 | 0.928035 |
| E0048 EMA (control, locked) | 1,427 / 0.58 / 0.924393 | 1,415 / 0.55 / 0.920671 | 0.922532 |
| E0048 raw (locked) | 1,370 / 0.64 / 0.921495 | 1,320 / 0.66 / 0.918193 | 0.919844 |
| E0050 EMA (locked) | 1,440 / 0.59 / 0.924904 | 1,440 / 0.59 / 0.920609 | 0.922756 |

**The gain is robust to the cutoff rule.** With checkpoints fixed:
- under split-half cross-fitted cutoffs it is +0.010493 [0.006929, 0.014117];
- under leave-one-out cutoffs it is +0.008939 [0.005471, 0.012427].

Both cross-fits also re-calibrate the control's cutoff. With E0048's cutoffs locked they give +0.008123 [0.004514, 0.011688] and +0.008625 [0.005143, 0.012102] (batch-11 review).

## Secondary contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| Raw − E0048 raw (registered) | +0.008191 | [0.004144, 0.012261] | +0.008452 / +0.007929 |
| EMA − E0050 EMA (information effect, descriptive) | +0.008528 | [0.004677, 0.012490] | +0.007620 / +0.009435 |
| EMA − own raw | +0.003250 | [0.001273, 0.005248] | +0.002577 / +0.003922 |
| Raw matched − shuffled | +0.795199 | [0.788268, 0.802309] | |
| Raw − E0048 raw, split-half cutoffs | +0.007603 | [0.003698, 0.011529] | |
| Raw − E0048 raw, leave-one-out cutoffs | +0.007561 | [0.003591, 0.011561] | |

The registered raw secondary would also have qualified, so the amendment did not decide this promotion.

**Information, not capacity.** E0050 added a block of the same size (48 units and a 16 × 144 projection) that read local inputs, and gained nothing. E0051's block reads global causal-order inputs and gains +0.0085 over E0050 at approximately matched added capacity (3,360 against 3,072 new values), with both seeds positive and the interval above zero. This is the largest single-factor gain since E0033 (+0.011866); E0038 (+0.008032) changed pool and budget together.

**Ablation (descriptive).** Zeroing `second_glob` at the selected states lowered F1 by 0.38 and 0.59 (EMA) and by 0.34 and 0.56 (raw), and the restore was exact. The network co-adapts to the new block. The contrasts above give its marginal contribution.

## NLL, training loss and curves

The development NLL dropped by about 5 nats at both seeds (EMA medians over looks 1,320–1,440). Unlike E0050, training loss and development NLL fell together.

| Seed | Arm | Raw dev NLL, looks 600–720 / 1,320–1,440 | EMA dev NLL | Train loss |
| --- | --- | --- | --- | --- |
| 7 | E0051 | 54.46 / 50.82 | 50.93 / 47.30 | 59.23 / 54.41 |
| 7 | E0048 | 60.69 / 55.45 | 57.57 / 52.48 | 64.45 / 59.62 |
| 7 | E0050 | 59.61 / 55.92 | 56.08 / 52.45 | 62.62 / 58.12 |
| 17 | E0051 | 56.40 / 52.69 | 53.01 / 49.43 | 59.81 / 54.98 |
| 17 | E0048 | 60.99 / 57.56 | 57.87 / 54.67 | 64.72 / 60.14 |
| 17 | E0050 | 59.13 / 57.83 | 55.84 / 54.53 | 62.51 / 58.33 |

| Seed | E0051 raw min (look) | E0051 EMA min (look) | E0048 raw | E0048 EMA | E0050 raw | E0050 EMA |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 7 | 48.626 (1,426) | 46.963 (1,419) | 53.726 | 52.134 | 54.182 | 52.051 |
| 17 | 51.277 (1,288) | 49.092 (1,417) | 56.103 | 54.364 | 55.676 | 54.142 |

The descriptive F1 curves at E0048's EMA cutoffs (0.58 and 0.55, every 12th look) had slopes of 0.0003–0.0009 per 10,000 updates over looks 960–1,440, close to E0048's. They were never used for selection.

The Frobenius norms of `second_glob` (9.15 and 9.55 at the end) and `second_wide` (7.83 and 8.56) were still rising at look 1,440. `first_glob` grew from about 4.1 to 22.1 and 21.3. The third pass ended at 3.83 and 4.03.

## Diagnostics on E0048's frozen EMA states (descriptive)

These were measured at E0048's locked EMA cutoffs and never used for selection.

1. **Ridge probe.** A two-fold cross-fitted ridge probe (folds from `default_rng(20261209)`, penalty 1e-3, 4,096 atoms, pooled out-of-fold R²) recovers |past|/63 and |future|/63 from E0048's 16-dimensional codes with R² of 0.887 and 0.898 (seed 7) and 0.891 and 0.892 (seed 17). The codes carried most, but not all, of this information linearly. Supplying it directly still helped by +0.0088.
2. **Exposure gap.** True-prefix F1 exceeds free-rollout F1 by **+0.010176** [0.008485, 0.011989]: +0.009407 (seed 7, 0.933799 against 0.924393) and +0.010946 (seed 17, 0.931617 against 0.920671). This is in line with the roughly 0.012 measured on E0038 and E0041.
3. **Error taxonomy.** Pooled over seeds, the margin |s| = |ℓ + r − logit(q)| at each decision:

   | Category | Count | Mean | q25 | Median | q75 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | Missed cover links | 2,159 | 1.707 | 0.567 | 1.393 | 2.545 |
   | – blocked by an earlier accept | 898 | 2.324 | 1.218 | 2.219 | 3.186 |
   | – never proposed | 1,261 | 1.269 | 0.390 | 0.898 | 1.827 |
   | False proposals, spacelike | 1,268 | 1.411 | 0.515 | 1.129 | 2.079 |
   | False proposals, comparable non-cover | 97 | 1.117 | 0.440 | 0.991 | 1.463 |
   | False proposals that blocked a true parent | 387 | 1.285 | 0.511 | 1.040 | 1.839 |
   | Correct accepted cover links | 20,883 | 3.934 | 2.552 | 3.856 | 5.155 |
   | Correct rejections of non-cover pairs | 233,641 | 18.372 | 12.543 | 18.447 | 23.892 |

   Wrong decisions are made at clearly smaller margins than correct accepts (medians about 0.9–1.4 against 3.9). This bears on the question the batch-10 review left open about E0049: the errors are not confidently wrong, since their median margins (0.9–1.4) are well below those of correct accepts (3.9). Why the width-4 beam still rarely leaves the greedy path was not measured, and these margins come from E0048's EMA states, while E0049 decoded its raw states. Most false proposals (1,268 of 1,365) are spacelike pairs, the relation the global inputs target. Of the 2,159 misses, 898 come from blocking after an earlier accept and 1,261 were never proposed. The decoder under-produces links: 11,074 and 11,174 predicted against 11,521 true per seed.

The batch-12 condition for E0059 (a free versus true-prefix gap of at least 0.01, with misses or blocking errors at small margins) is met on E0048. Whether it holds on E0051 has not been measured. The batch-12 condition for E0057's global message-passing branch (E0051 favors the candidate in both seeds) is met.

## Checks

All gates passed for both seeds on the first real launch.

- **Storage.** The mount, a distinct device, and the write probe inside `E0051/attempt-01/` were verified. Every `experiment_id` label was E0051 before launch, and the stale-name scan was clean.
- **Closure and input gates.**
  - The encoder's closure equals an independent Warshall closure on all 6,144 pool graphs, their 6,144 duals and the 64 development graphs.
  - Its transitive reduction equals the input cover, and C is strictly upper-triangular in atom order.
  - x_g computed in the encoder equals x_g computed from the cover alone.
  - Pool |past| counts: median 12, interquartile range 4–24, mean 15.78. |future| is the same within noise.
- **Start identity against E0048, bitwise.** The three-pass encoder output, look-0 raw and EMA NLL, and the global RNG state after construction all match. `first_wide` equals E0048's draw, `first_glob` equals its own draw, and `second_glob` is zero.
- **Optimizer.** One Adam group of 22 tensors, 3,360 new values.
- **Update 1.**
  - `second_glob`'s gradient is finite and nonzero, and `first_glob`'s is exactly zero.
  - Pre-clip norms were 543.14 and 388.49 (E0048 rebuilt: 535.14 and 375.43), with clip coefficients 0.0184 and 0.0257.
  - The batches and orientation of the first 48 updates equal E0048's.
- **Post-fit.**
  - The full 138,240-update trace and orientation equal E0048's.
  - Every pass covers all 6,144 rows once.
  - All 22 tensors took 138,240 Adam steps at a constant 0.001 with zero weight decay.
  - The decoder stayed bitwise frozen.
- **Perturb-and-restore** passed on all 22 parameters.
- **Replays.** E0048 raw, E0048 EMA and E0050 EMA reproduce their locked F1 with zero error, and their 99-threshold grids equal their archives.
- **Scoring.** Callback equivalence, free target substitution, cyclic shuffle and cover validity passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `dc0ae81` (SHA-256 `bcaf676476cbcb5521f863b2531e406cb67ef921da1c125393780b05a647e0b8`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 102 s |
| Parallel fits | 3,538 s (3,473 and 3,474 s per seed) |
| Scoring | 66 s |

The wall clock was 3,718 s.

**Deviations**, all recorded in the sealed `protocol-deviations.json`. None is scientific.
1. The closure is computed inside the encoder's forward pass from the cover, not precomputed. The plan allowed either.
2. The dual's closure is computed from the dual cover directly. It equals the original closure transposed and re-indexed into the dual's atom order. The plan's "the transpose" omitted the re-indexing, and a plain transpose would not be upper-triangular.
3. E0050's second-block code survives only as a comparator loader for replaying E0050's EMA states.
4. The worker fixed diagnostic details the plan left open:
   - **Probe:** atoms are the samples, the intercept is unpenalized through centering, and R² is pooled out of fold.
   - **Taxonomy:** the category definitions are those in the table above.

**Launches and repairs.** One non-evidential smoke scoring launch failed because the diagnostic code called `.numpy()` on a tensor that required grad. The worker wrapped the code in `no_grad` and reran the smoke scoring stage. The failed directory is preserved and named in `repair-log.json`. No real launch failed. All 78 smoke JSON files carry `"non_evidential": true`.

## Archive

The coordinator re-verified `E0051/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab`, and it covers 320 artifacts totalling 146,925,269 bytes, all verified. Its `base_commit` and `launch_commit` are both `dc0ae817a387992bf416f43c616d05ccd0b15268`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA (promoted) | `decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533` |
| Seed 17 EMA (promoted) | `725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714` |
| Seed 7 raw | `27cad0df0f2eb408f5e27382f53d7090c5d23b7d192f826c5afef50743ac8eae` |
| Seed 17 raw | `6fa4ea3dfc6ec8f78f452cf3b3e3ca7060a00a205bd259b15d07511f0819bedd` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `1d3f64c9a8e5e8b862e31a5bb3465589c663ebf7daf251ea0d16869bd22c0e7f` |
| `launch.py` | `463dc8780ed9fc0bcfed0b67d4c59abeed64f27541b1dd42017855fd09de74bf` |
| `seal.py` | `9753cb713551f735a4c85475f58de280f37b66b41414e4a0c2897907362d0d86` |
| `verify_seal.py` | `f0a31567375131e0215480edea84212dd2dbc684c9c48953f847dc60783ba9e5` |
