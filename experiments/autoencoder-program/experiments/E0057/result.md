# E0057 the branch-removal corner: E0051's recipe at 276,480 updates

**Decision: not promoted.** Removing the pair-scorer branch from E0055's recipe, which leaves E0051's model trained for 276,480 updates, changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9448721 (E0055) to 0.9340860.

- The paired change was **−0.010786**, with a 95% interval of [−0.015063, −0.006636].
- Both seeds were negative: −0.008902 for seed 7 and −0.012671 for seed 17.
- E0055 remains the incumbent. The count of consecutive valid non-improvements rises from one to two.
- The mean is negative, so "remove the branch" does not enter E0059's set Q. E0059 keeps the branch.

The coordinator recomputed the primary contrast, the budget-without-branch contrast and the interaction from the sealed grids, and reproduced all three exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0057 EMA (primary)** | 1,424 / 0.61 / 0.9346666 | 1,439 / 0.59 / 0.9335054 | 0.9340860 |
| E0057 raw | 1,382 / 0.45 / 0.9323557 | 1,417 / 0.61 / 0.9304870 | 0.9314214 |
| E0057 truncation (looks 0–720) | 711 / 0.61 / 0.9321537 | 715 / 0.56 / 0.9297077 | 0.9309307 |
| E0055 EMA (control, locked) | 1,435 / 0.54 / 0.9435682 | 1,434 / 0.64 / 0.9461759 | 0.9448721 |
| E0055 raw (locked) | 1,420 / 0.66 / 0.9416936 | 1,371 / 0.52 / 0.9443437 | 0.9430187 |
| E0051 EMA (locked) | 1,419 / 0.66 / 0.9325244 | 1,417 / 0.59 / 0.9300437 | 0.9312840 |
| E0052 EMA (locked) | 1,438 / 0.58 / 0.9344874 | 1,434 / 0.62 / 0.9342453 | 0.9343663 |

## The branch × budget 2 × 2

All EMA, graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`.

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **E0057 − E0055 (primary)** | −0.010786 | [−0.015063, −0.006636] | −0.008902 / −0.012671 |
| Budget without the branch: E0057 − E0051 | +0.002802 | [0.000263, 0.005263] | +0.002142 / +0.003462 |
| Budget without the branch: E0057 − truncation | +0.003155 | [0.000681, 0.005545] | +0.002513 / +0.003798 |
| Branch at 138,240 updates: E0052 − E0051 | +0.003082 | [0.000318, 0.005889] | +0.001963 / +0.004202 |
| Branch at 276,480 updates: E0055 − E0057 | +0.010786 | [0.006636, 0.015063] | +0.008902 / +0.012671 |
| **Interaction: (E0055 − E0057) − (E0052 − E0051)** | +0.007704 | [0.003550, 0.012125] | +0.006939 / +0.008469 |
| Interaction, truncation in place of E0051 | +0.007350 | [0.003432, 0.011476] | +0.006568 / +0.008133 |
| Truncation − E0051 (selection effect) | −0.000353 | [−0.001596, 0.000914] | −0.000371 / −0.000336 |

**Reading.** The branch and the budget interact strongly and positively. Without the branch, doubling the budget gains only about +0.003, and E0051's model flattens: its EMA F1 slopes over looks 960–1,440 were +0.0002 per 10,000 updates at E0055's cutoffs, against +0.0006 and +0.0012 for E0055 at E0051's cutoffs; over looks 1,200–1,440, seed 17's slope (+0.0005) was not below E0055's (+0.0003). With the branch, the same doubling gains +0.0105. Equivalently, the branch is worth +0.0031 at 138,240 updates and +0.0108 at 276,480. So E0055's gain is not mostly "budget": it needs both, and the batch-11 review's caution about the sequential split was warranted. The 138,240-update cells were selected on a look grid twice as fine (measured selection effect −0.000353). All four cells are at rate 0.001, so the interaction at rate 0.002 is unmeasured.

This also settles the cost question for E0059. The branch makes each update 1.6 times slower (0.0383 against 0.0240 s per update per seed). But at equal wall-clock time, E0055 at about 2.9 hours per seed is far ahead of E0057 at about 1.8 hours. E0057's F1 curve is too flat for the extra 1.1 hours to close a 0.011 gap.

**NLL.** Over looks 1,320–1,440, E0057's EMA development NLL medians were 44.42 and 46.19, against 38.56 and 36.51 for E0055. Training loss was 50.51 and 51.70, against 42.85 and 41.26. The training-subset NLL (EMA) was 42.36 and 42.89, about 2–3 nats below development NLL; E0056's was 37.07 and 34.44. The branch lowers training loss by 7.7 and 10.4 nats, raw development NLL by 6.0 and 9.8, and EMA development NLL by 5.9 and 9.7 at this budget, so most of its gain is in fitting; like for like the train–development gap widens slightly (0.6–1.7 nats). E0055 has no training-subset NLL; E0056's is only a reference.

**Diagnostics** (descriptive, E0051's definitions). The free versus true-prefix gap was +0.008868, against +0.007487 for E0055 and +0.008076 for E0051. E0057 − E0055 was +0.001381 [−0.000004, 0.002776].

**Other contrasts.** The registered raw secondary was −0.011597 [−0.016259, −0.006970], seeds −0.009338 and −0.013857. EMA minus own raw was +0.002665 [0.000659, 0.004645]. Raw matched minus shuffled was +0.8002. All four cross-fit variants of the primary lie between −0.0101 and −0.0121, with both seeds negative.

## Checks

All gates passed for both seeds. No launch failed and no fit was retried.

- **Start identity against E0051,** built with E0051's own sealed installers, all bitwise: the model state, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the global RNG state, and the look-0 raw state hash against E0051's archive.
- **Optimizer.** One Adam group of exactly 22 tensors at 0.001 with zero decay; no branch tensors exist in the model or the optimizer.
- **First 192 updates.** The batches and orientation equal E0051's. The update-1 gradients of all 22 tensors equal E0051's bitwise. The raw hash, raw NLL and EMA NLL at look 1 equal E0051's look 2.
- **Stream.** 1,440 passes; the full trace equals E0055's archive, and its first 720 passes equal E0051's.
- **Prefix gate at look 720.** Looks 0–720 equal E0051's even looks bitwise in batch trace, orientation, raw hash, raw NLL and EMA NLL. The look-720 raw state equals E0051's final raw state, and all 22 tensors had 138,240 Adam steps. The truncation arm selected looks 711 and 715, not E0051's odd looks 1419 and 1417, as declared in advance.
- **Post-fit.** 720 presentations per orientation; every tensor took 276,480 steps at a constant 0.001 with zero decay; the decoder stayed bitwise frozen.
- **Inherited checks.** Frozen tensors, closure and input gates, perturb-and-restore, and the resume-equality gate. Replays of E0055 raw and EMA, E0051 raw and EMA and E0052 EMA matched the archive exactly.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `0896edb` (SHA-256 `5acf8af4480edd37743987639a7168bc0978ef5e520c1a50fe8f4069acaf9280`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 131 s |
| Parallel fits | 6,710 s (6,642 and 6,641 s per seed) |
| Scoring | 83 s |

**Deviations and notes.**
1. **Coordinator brief error.** The coordinator's dispatch said E0051's archived grids are 64 × 99. On disk, E0051's, E0052's and E0055's grids are all 99 × 64. The worker checked the shape, asserted it and compared in that orientation. E0057's own grids are 64 × 99. Results are unaffected; the coordinator's recomputation orients by shape.
2. **Look-1 equivalence.** The 192-update check compares against E0051's archived look 2 rather than an in-memory rebuild of E0051; the archive comparison is the stricter test. E0051 was rebuilt in memory for the start state and update-1 gradients.
3. **Extra descriptive outputs.** The selection-effect contrast and an interaction variant with the truncation arm.
4. No `repair-log.json` or `protocol-deviations.json` was needed; the smoke test ran 768 updates, non-evidential.

## Archive

The coordinator re-verified `E0057/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2`.
- It covers 380 artifacts totalling 281,005,604 bytes, all verified.
- Its base and launch commits are both `0896edb38340dda154fc4434012de5a749b396f2`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `bbdffed6a33af73a83c09db7ac4ed045e4f6a34910413fe01d765f2677f11654` |
| Seed 17 EMA | `ba51f6002c243911a9aa327713f9b3de61d0d3bf49d1b2c982ff4c06e6c07128` |
| Seed 7 raw | `d6cf26948faf1203da4521efb4c4c8e0419c7c33f1640a6e3901a6a065e115dd` |
| Seed 17 raw | `c5d23ce815b1bc875945317a4b23b1c1a8119ee9d3dda620fa0214dd55c2d87d` |
| Seed 7 truncation | `89a7bab3a722f7e14069114a8c17e5fd9c538e477f62d8ab8b6a73098b1975f7` |
| Seed 17 truncation | `145b2714f9777d65728075de74a7e61da0e2de4e221545a83f9d8254cd285d08` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `5d7eb5ade7db8c2b622e31de9709b79d821f4895f3486b6c79e85130123b4dee` |
| `launch.py` | `9599400b5472201db6cc89162b25237c711b8229426c8727bc4be9a0e50f3feb` |
| `seal.py` | `2a27831f65dab26d2230765a5730b489d022e8e728cc04bb7c70cf50146afd51` |
| `verify_seal.py` | `cc65d6d551cc9028a077032bdf3140cb85aa88dfde581ec9d4b8bb5e0b9b8783` |
