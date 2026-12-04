# E0054 the 12,288-graph pool on E0051's recipe at a fixed budget

**Decision: not promoted.** Doubling the training pool from 6,144 to 12,288 graphs, while keeping the budget fixed at 138,240 updates, changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9312840 (E0051) to 0.9297388.

- The paired gain was **−0.001545**, with a 95% interval of [−0.003800, 0.000683].
- Both seeds were negative: −0.000206 for seed 7 and −0.002885 for seed 17.
- E0051 remains the incumbent. The count of consecutive valid non-improvements rises from two to three.
- The larger pool does not enter E0055's set Q.

The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly. The recomputation covered:
- the earliest EMA-NLL minima, at looks 1,430 and 1,434;
- the argmax over cutoffs, with ties going to the lowest;
- E0051's grids at its locked cutoffs;
- the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0054 EMA (primary)** | 1,430 / 0.60 / 0.9323188 | 1,434 / 0.65 / 0.9271588 | 0.9297388 |
| E0054 raw | 1,369 / 0.49 / 0.9286083 | 1,404 / 0.55 / 0.9260394 | 0.9273239 |
| E0051 EMA (control, locked) | 1,419 / 0.66 / 0.9325244 | 1,417 / 0.59 / 0.9300437 | 0.9312840 |
| E0051 raw (locked) | 1,426 / 0.64 / 0.9299470 | 1,288 / 0.48 / 0.9261218 | 0.9280344 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| EMA − E0051 EMA (primary) | −0.001545 | [−0.003800, 0.000683] | −0.000206 / −0.002885 |
| Primary, split-half cutoffs | −0.001621 | [−0.003843, 0.000533] | −0.000533 / −0.002709 |
| Primary, leave-one-out cutoffs | −0.002728 | [−0.005305, −0.000231] | −0.002136 / −0.003321 |
| Raw − E0051 raw (registered) | −0.000711 | [−0.003922, 0.002540] | −0.001339 / −0.000082 |
| EMA − own raw | +0.002415 | [−0.000094, 0.004906] | +0.003711 / +0.001119 |
| Raw matched − shuffled | +0.7958 | [0.7883, 0.8033] | |

**More data does not help at this budget.** At a fixed number of updates, the larger pool halves each graph's exposure, from 720 presentations (360 per orientation) to 360 (180 per orientation). Training loss rose against E0051. Over looks 1,320–1,440 the medians were 55.06 and 55.96, against 54.41 and 54.98. Development NLL was essentially unchanged: the EMA medians were 47.57 and 49.46, against 47.30 and 49.43, and the EMA minima were 47.058 and 49.095, against 46.963 and 49.092.

Training loss rose by 0.65 and 0.98 nats while development NLL did not change. E0051 therefore fits its repeated pool graphs somewhat better than graphs it sees half as often, but at this budget that costs no development NLL, so more data has nothing to recover. The running training loss mixes dual passes and moving raw iterates, so its level against development NLL is not a test of overfitting. Above 3,072 graphs, every fixed-budget pool contrast has been unresolved or negative: E0037, E0040 against E0038, E0039 against E0041 (descriptive) and E0054. Beyond 6,144 graphs at these budgets, data is not the binding constraint. The batch-12 condition for E0058 (data scale), that E0054 favor data, is not met.

**Diagnostics** (descriptive, using E0051's definitions):
- The free versus true-prefix gap was +0.008304 [0.006869, 0.009781], against +0.008076 for E0051.
- The taxonomy was nearly unchanged. Pooled counts, with median margins, were:
  - missed links 2,055 (1.259), against 2,024 (1.254);
  - spacelike false proposals 1,051 (1.165), against 1,020 (1.140).

**Curves and norms.** Over looks 960–1,440, the EMA F1 slopes at E0051's cutoffs were +0.0012 and +0.0003 per 10,000 updates. The seed 17 EMA curve peaked at look 1,164. The norms ended close to E0051's:
- `second_glob` 9.47 and 9.25;
- `first_glob` 22.7 and 21.7;
- `second_wide` 8.16 and 8.67.

## Checks

All gates passed for both seeds. No launch failed, including the smoke launches.

- **Data.**
  - Every train-extra-03 file matched its manifest.
  - The rows load as their generated covers, and every dual equals the original flipped and transposed.
  - The closure and input gates hold on all 12,288 graphs and their duals.
  - No graph is self-dual, and the overlaps between pool, duals and development set are zero.
- **Pool-restriction equivalence with E0051.** With the pool restricted to E0051's 6,144 rows and stream, the following equal E0051 bitwise:
  - the batches and orientation;
  - the raw state after update 48 and after update 96, which is look 1;
  - the look-0 and look-1 raw and EMA NLL.
- **Stream.**
  - The regenerated full-pool stream equals E0039's archived trace over all 69,120 of E0039's updates (180 passes), for both seeds.
  - After the fit, the full 138,240-update trace equals an independent regeneration (360 passes).
- **Start identity.** The model state, encoder output, residual matrix, look-0 NLL and RNG state equal E0051's, bitwise.
- **Optimizer.** One Adam group holds 22 tensors at 0.001. Every tensor took 138,240 steps, and the decoder stayed bitwise frozen.
- **Replays.** E0051 raw and EMA replayed, with grids equal to the archive.
- **Post-fit.** Every one of the 360 passes covers all 12,288 rows once.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `541a26c` (SHA-256 `cfa71007f23360df4efda007e67d2c11a060d2b9c8f17628f1eef4bb68308207`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 244 s |
| Parallel fits | 3,644 s (3,498 and 3,491 s per seed) |
| Scoring | 85 s |

**Deviations.** All are recorded in the sealed `protocol-deviations.json`.

1. **Plan error in exposure counts.** The plan said each graph gets 180 presentations, 90 per orientation, and that E0051 gave 360 and 180. Both figures were halved. At 138,240 updates of 32, the correct figures are 360 and 180 for E0054, and 720 and 360 for E0051. The plan's passes, batch counts and updates were correct, so the run was unaffected. The worker implemented and checked the correct counts and proceeded without stopping. Because the slip is descriptive and admits only one reading, the coordinator accepts this. The worker correctly noted that the stop rule strictly applied.
2. **Pool-restriction run length.** The equivalence run went 96 updates, not 48. This is a superset of the plan's check.
3. **Stream check.** The stream was checked against E0039's whole archived trace, not only the first 48 updates. This is also a superset.
4. **Manifest locks.** The sealer and launcher also lock the train-extra-03 and E0039 manifests.
5. **No E0039 raw states.** E0039's archive has no raw states, so state equality is checked against E0051.

## Archive

The coordinator re-verified `E0054/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `d9ce367545e73d90015f9ffa2d20ce5a356ff4067872ada85cc9a97f06223257`.
- It covers 279 artifacts totalling 145,240,708 bytes, all verified.
- Its base and launch commits are both `541a26c9d703a6d913a423fac5e073a7d8b1dcf0`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `a5c1ef56afd9b291ba43f3aeea5feaddb4d1d40dd2e842fa4f3889aff223d79f` |
| Seed 17 EMA | `8cbf85ff5d67cd843b0908d477d05caa3582588e48f9204a683440c998352f9b` |
| Seed 7 raw | `80e14bfe44dc05699204299f3f3d13d2cc93e13a032a83d0171ed89e033a7672` |
| Seed 17 raw | `bcb6fa3845102a5ab56bd3fda8f6c773ebde5b01b8e0c5caa535104129611ad6` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `55a926425ececd1521d05e33736c49855522e2a33ef7deb1676f5ac2e61b58a0` |
| `launch.py` | `65d15e988a66623fa64e9a49dcb89870fa6b2ae407f97627d96e3991372b0726` |
| `seal.py` | `4a5318f8b791e9a75ae1d6bcd403441fb842abda8bace90a1cb705d8c8b5f304` |
| `verify_seal.py` | `da40f098dbbb111fea65cac79bc3a50386af8d24e08f84f0fbd69a23c988045f` |
