# E0052 a parallel pair-scorer branch on E0051's recipe

**Decision: not promoted.** A second pair-scorer branch, run in parallel with the existing one, raised mean development free ordered cover-link F1 on the EMA primary arm from 0.9312840 (E0051) to 0.9343663.

- The paired gain was **+0.003082**, 95% interval [0.000318, 0.005889].
- Both seeds gained: +0.001963 for seed 7 and +0.004202 for seed 17.
- The gain is resolved above zero but falls short of the 0.005 margin.
- E0051 remains the incumbent. The count of consecutive valid non-improvements rises from zero to one.
- Both seeds and the mean are positive, so the pair-scorer branch belongs to the set Q of E0055's pre-registered combination rule.

The coordinator recomputed the primary contrast independently from the sealed grids and reproduced it exactly. This covered the earliest EMA-NLL minima (looks 1,438 and 1,434), the lowest-cutoff argmax, E0051's grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`. E0052's sealed grids are stored as cutoffs × graphs, the transpose of E0051's layout.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0052 EMA (primary)** | 1,438 / 0.58 / 0.9344874 | 1,434 / 0.62 / 0.9342453 | 0.9343663 |
| E0052 raw | 1,347 / 0.56 / 0.9313454 | 1,413 / 0.59 / 0.9329809 | 0.9321632 |
| E0051 EMA (control, locked) | 1,419 / 0.66 / 0.9325244 | 1,417 / 0.59 / 0.9300437 | 0.9312840 |
| E0051 raw (locked) | 1,426 / 0.64 / 0.9299470 | 1,288 / 0.48 / 0.9261218 | 0.9280344 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| EMA − E0051 EMA (primary) | +0.003082 | [0.000318, 0.005889] | +0.001963 / +0.004202 |
| Primary, split-half cutoffs | +0.002960 | [0.000344, 0.005643] | +0.00206 / +0.00386 |
| Primary, leave-one-out cutoffs | +0.003026 | [0.000308, 0.005797] | +0.00160 / +0.00446 |
| Raw − E0051 raw (registered) | +0.004129 | [0.001328, 0.006962] | +0.001398 / +0.006859 |
| Raw − E0051 raw, split-half | +0.003944 | [0.001029, 0.006763] | +0.00101 / +0.00688 |
| Raw − E0051 raw, leave-one-out | +0.003561 | [0.000786, 0.006296] | −0.00086 / +0.00798 |
| EMA − own raw | +0.002203 | [0.000332, 0.004057] | +0.003142 / +0.001264 |
| Raw matched − shuffled | +0.801285 | [0.794246, 0.808399] | |

The gain is stable across cutoff rules at about +0.003. It is a real but small readout effect.

**NLL moved more than F1.** Development NLL and training loss both fell by about 2.5–3.5 nats against E0051. The EMA medians over looks 1,320–1,440 were 44.50 and 46.33, against 47.30 and 49.43. The EMA minima were 44.137 and 45.670, against 46.963 and 49.092. E0051's 5-nat drop came with +0.0088 F1, while this 3-nat drop came with +0.003. The extra capacity sharpens likelihoods more than it changes greedy decisions.

**Errors.** These are pooled over seeds and measured at each arm's own cutoffs, with E0051's taxonomy definitions:

| Category | E0051 EMA count / median margin | E0052 EMA count / median margin |
| --- | --- | --- |
| Missed cover links | 2,024 / 1.254 | 1,874 / 1.462 |
| – blocked | 708 / 2.151 | 724 / 2.552 |
| – never proposed | 1,316 / 0.884 | 1,150 / 0.953 |
| False proposals, spacelike | 1,020 / 1.140 | 1,017 / 1.115 |
| False proposals that blocked a true parent | 271 / 1.036 | 290 / 1.009 |
| Correct accepted links | 21,018 / 3.842 | 21,168 / 4.104 |

The branch recovered missed links that were never proposed, 166 fewer. It did not reduce spacelike false proposals.

**Exposure gap.** This is true-prefix F1 minus free F1. It was +0.008076 [0.006744, 0.009470] on E0051 EMA and +0.008475 [0.007040, 0.009943] on E0052 EMA. The difference is +0.000399 [−0.000543, 0.001352]. The gap on the incumbent is now about 0.008, below the 0.01 condition the batch-12 proposal set for E0059.

**Curves and norms.** The EMA F1 curves at E0051's locked cutoffs had slopes of 0.0008–0.0009 per 10,000 updates over looks 960–1,440 and were still rising. The final norms (seed 7 / seed 17) were:
- `branch_out`: 6.12 / 7.09;
- `branch_in`: 11.06 / 11.60;
- `second_glob`: 9.53 / 10.43;
- `second_wide`: 8.09 / 8.53.

All of these were still rising. The third pass was flat at 3.92 / 3.99.

**Ablation.** This is descriptive. Zeroing `branch_out` lowered F1 by about 0.34–0.38, and the restore was exact. The network co-adapts to the branch.

## Checks

All gates passed for both seeds, and no real launch failed.

- **Storage.** The mount and the write probe were checked, with 553 GiB free. Labels were set before launch.
- **Preflight.**
  - Bitwise start identity against E0051: the encoder output, the full development residual matrix `r`, look-0 raw and EMA NLL, the RNG state, the generator draws, and the zero `branch_out`.
  - One Adam group of 25 tensors.
  - At update 1, `branch_out` has a nonzero gradient and `branch_in`'s gradient is exactly zero.
  - Perturb-and-restore passed on all 25 parameters.
  - E0051 raw and EMA replayed, with grids equal to the archive.
- **Post-fit.**
  - The batch trace and orientation equal E0051's.
  - Every pass covers all 6,144 rows.
  - Every parameter took 138,240 Adam steps at 0.001 with no weight decay.
  - The decoder stayed bitwise frozen.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `a3251c1` (SHA-256 `56e11026d896307ba5e228c8afec4844df5b7e5bac614ffbb35e34fb9652903d`). A fresh Claude Sonnet 5.5 worker at low effort ran it. The branch input width read from the code is d = 48, which gives 1,600 new values.

| Stage | Time |
| --- | ---: |
| Preflight | about 122 s |
| Parallel fits | about 6,390 s (6,183 and 6,184 s per seed) |
| Scoring | about 66 s |

Scoring every pair twice made the fit about 1.8 times slower than E0051's.

The worker's session ended while the detached fits were still running. The fits completed with exit code 0. The coordinator then resumed the same worker for scoring and sealing. Nothing was relaunched.

**Deviations**, all in the sealed `protocol-deviations.json`. None is scientific.
1. **Birth-gap term.** The existing scorer adds a zero-initialized birth-gap term to the first layer's pre-activation, not to its input tensor. The coordinator ruled that this does not trigger the plan's stop rule. The branch takes the same 48-dimensional input tensor.
2. **Comparators.** The scoring comparators are E0051 raw and EMA only.
3. **Probe.** The ridge probe was not repeated, because the plan did not list it.
4. **F1-curve cutoffs.** E0051's archived F1 curve used cutoffs 0.58 and 0.55, so the slope comparison is across different cutoffs.
5. **Trainable list.** The trainable-prefix tuple in the loaded `e0002` module was extended with the branch's names.
6. **Failed smoke launches.** Two smoke preflights failed on coding errors. Both are preserved and logged in `repair-log.json`.

## Archive

The coordinator re-verified `E0052/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423`. It covers 305 artifacts totalling 143,713,173 bytes, all verified, and its base and launch commits are both `a3251c1f7068d2af0255060b26472e3836f74750`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `e3c14bf1fdb5a4a6dfcf65ab53e28984de98ba3805a8f649dad3b691db95d1d3` |
| Seed 17 EMA | `1014206726e2842cdb1f36c632f87717d8bbd91274a60eaaa3e8fa4fdc68c780` |
| Seed 7 raw | `7717cb51920c92325afcabafd99a726ec674f80bdd18f96f69243e60c68562ab` |
| Seed 17 raw | `e47a05030fcc7729f2fa9ad3d9c54163de4ab14ac3c92d76b9f7e77bc078327a` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `47af6a335b679515dd8eb55c936a40bd1e2f53443f06537310bb20499d2e9745` |
| `launch.py` | `16d7550576e19b237a61626864a4e14884c2dae991451f01649b28540172a329` |
| `seal.py` | `7a4ed2497d0d8ae8bee9bb369ae2e9a4cb32be552641529bccf372e9e101811e` |
| `verify_seal.py` | `ee225406d298b99d62811bbb05770f7d9da0a78e16f0b1a52429aa9bf2d85b4b` |
