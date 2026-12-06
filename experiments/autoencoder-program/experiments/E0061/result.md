# E0061 a second pair-scorer branch, on E0058's recipe

**Decision: not promoted.** Adding a second parallel pair-scorer branch to E0058's recipe changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9519266.

- The paired gain was **+0.001581**, with a 95% interval of [−0.001520, 0.004769].
- Both seeds were positive: +0.002467 for seed 7 and +0.000695 for seed 17.
- E0058 remains the incumbent. The count of consecutive valid non-improvements rises from two to three.
- The mean and both seeds are positive, so the second branch enters E0065's set Q.

The coordinator re-verified the manifest and recomputed the primary contrast from the sealed grids: the earliest EMA-NLL minima (looks 1,433 and 1,435), the argmax over cutoffs with ties to the lowest, E0058's archived grids at its locked cutoffs (equal to this record's replay), and the bootstrap with `default_rng(20261202)`. It reproduced exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0061 EMA (primary)** | 1,433 / 0.65 / 0.9526091 | 1,435 / 0.61 / 0.9512441 | 0.9519266 |
| E0061 raw | 1,391 / 0.64 / 0.9478156 | 1,355 / 0.56 / 0.9479913 | 0.9479035 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.001581 | [−0.001520, 0.004769] | +0.002467 / +0.000695 |
| Primary, split-half, control re-calibrated | +0.002223 | [−0.000841, 0.005305] | +0.002310 / +0.002136 |
| Primary, split-half, control locked | +0.001088 | [−0.002083, 0.004297] | +0.001689 / +0.000487 |
| Primary, leave-one-out, control re-calibrated | +0.001822 | [−0.001166, 0.004908] | +0.002467 / +0.001176 |
| Primary, leave-one-out, control locked | +0.001063 | [−0.002053, 0.004254] | +0.002467 / −0.000341 |
| Raw − E0058 raw (registered) | +0.001388 | [−0.001826, 0.004657] | +0.001262 / +0.001514 |
| EMA − own raw | +0.004023 | [0.002124, 0.005970] | +0.004794 / +0.003253 |
| Raw matched − shuffled | +0.8165 | [0.8088, 0.8242] | +0.8174 / +0.8156 |

**Fragility.** The primary is 2.14 bootstrap SE (0.001596) below the 0.005 margin, so the registered within-1-SE block does not apply; it was computed descriptively. Leave-one-out means range from +0.001041 to +0.002054. Removing the most favourable graphs gives +0.001041 (k = 1), +0.000577 (k = 2), +0.000141 (k = 3) and −0.000543 (k = 5). Per graph, seed 7 favours the candidate 33 to 28 (3 ties) and seed 17 favours the control 32 to 31 (1 tie). The seed-17 sign rests on a small margin and flips under leave-one-out with the control locked.

**Reading.**
- A second branch is in use: zeroing `branch2_out` drops F1 to 0.12–0.38, and zeroing the first branch to 0.41–0.54. Zeroing a jointly trained branch measures co-adaptation, not its contribution to the gain.
- It fits the training data better: over looks 1,320–1,440 training loss was 37.99 and 38.84, against 39.39 and 39.52, and training-subset NLL fell by 1.4 and 1.5 nats. Development NLL fell on seed 7 only (32.38 against 33.92; seed 17 33.58 against 33.46). Seed 17's development advantage, large at looks 300–360 (−4.1 nats), had vanished by the end (minimum 33.22 against 33.08), so the extra capacity speeds early fitting more than it lowers the end point.
- The free versus true-prefix gap narrowed: +0.005587 against +0.007184 for E0058, a paired difference of −0.001597 [−0.002672, −0.000597]. The extra branch helps most where the rollout drifts from the true prefix. The gap is read at each state's selected cutoff (0.65 and 0.61 against the control's 0.52 and 0.58), so part of the narrowing may come from the higher cutoffs.
- Seed 17's F1 curve has flattened (seed 7's slope equals E0058's): over looks 960–1,440 the EMA slopes were +0.0006 (seed 7) and about 0.0000 (seed 17) per 10,000 updates at E0058's curve cutoffs, against +0.0006 and +0.0003 for E0058.
- The gain is resolved neither on development nor per seed. Capacity in the pair scorer is at most a small lever at this budget.

**Clip and norms.** Every update was clipped at 10, as in E0058. Median pre-clip norms were 422.9 and 470.0 (E0058: 434.7 and 463.1); 11 and 7 updates exceeded 10⁴, the same counts as E0058. No value was non-finite. Final norms of `branch_out` and `branch2_out` were 9.65 / 9.49 and 9.92 / 9.96; E0058's `branch_out` was 12.31 / 10.61.

## Checks

All gates passed for both seeds. No launch failed and no fit was retried.

- **Start identity against E0058,** built with E0058's sealed installers, all bitwise: the 25 shared tensors and the frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 state hash against E0058's archive, and the global RNG state. `branch2_in` equals its own generator draw (seed 20261213 + seed) and `branch2_out` is zero.
- **Optimizer.** One Adam group of exactly 28 tensors at 0.002 with zero decay.
- **Update 1.** The 25 shared pre-clip gradients equal E0058's bitwise. `branch2_out`'s gradient is finite and nonzero (18.33 and 12.08); `branch2_in`'s is exactly zero. Pre-clip norms were 543.76 and 388.84 (E0058: 543.45 and 388.65); post-clip gradients differ through the clip coefficient, as declared.
- **Stream.** The first 192 updates and the full 1,440-pass trace and orientation log equal E0058's archive. E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
- **Inherited checks.** Frozen tensors, closure and input gates; perturb-and-restore on all 28 parameters; replay of E0058 raw and EMA with grids equal to the archive; the resume-equality gate, bitwise.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.002 with zero decay; the decoder stayed frozen; 720 presentations per orientation.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity (64/64) passed.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `ed313ca` (SHA-256 `323aad319c3e8fd35200544006c3c56989e59cce293bad4b5272b35ab061fb2d`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 172 s |
| Parallel fits | 14,236 s per seed |
| Scoring | 72 s |

The pre-fit projection was about 12,440 s, against the 42,600 s run-stage deadline.

**Deviations.**
1. **Curve cutoffs (coordinator plan error).** The plan asked for F1 slopes against E0058's at E0058's selected cutoffs (0.52 and 0.58), but E0058's archived curve was recorded at 0.54 and 0.64 (E0055's EMA cutoffs, as `cutoff_source` in E0058's sealed curve states). The worker recorded E0061's curve at both sets; the like-for-like slopes above use 0.54 and 0.64. Descriptive only; the primary is unaffected.
2. **Extra analysis.** `analysis_extra.py` computed the fragility block although the primary is not within 1 SE of the margin. Its output `analysis-extra.json` is sealed. Descriptive only.
3. **Rate-ratio gates removed.** The update-1 gate is pre-clip gradient equality, as the plan states; post-clip gradients differ by design.
4. Smoke test at 768 updates, non-evidential. No `repair-log.json` was needed.

## Archive

The coordinator re-verified `E0061/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f`.
- It covers 305 artifacts totalling 270,743,549 bytes, all verified.
- Its base and launch commits are both `ed313cadede0bbbce794bdc51c670f268ee3cf84`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `dba7b7546e05fddcd7c0b152d88eb0a5b855078d7f5688177654cfe708fd7646` |
| Seed 17 EMA | `18ab22761ceca537037faa4f6b1b41ef8b101ad5a38072a1de1f0995573d2207` |
| Seed 7 raw | `44fb4d7dbae499974f48ad68a1f50e542214f826948aede8aaf88d2d19a7ca78` |
| Seed 17 raw | `c716e74003c8192f163c8ac5ffc81316bd2df3ab8e4db1b3d69d96d46ffec223` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `d98e89634a6613a4f0385a27bb71c88f62f3756d9e7f9f44b1bf07f0c4d661f9` |
| `launch.py` | `5375fcbc9d33a0ae2d5f0d0ce926021ea4330879a0b3b4111a3ee973277c07f0` |
| `seal.py` | `e500a551e4d78fd7a850150d6cfc5df7a8fb57ff4326021d55a83085e22fa4f9` |
| `verify_seal.py` | `43aea24569ff80feef2a55574be45d55ebeede13f5a9c8da912d1fd30c218f62` |
| `analysis_extra.py` | `16990f75876969d208fd8c28223f200561a742ea93d14d178c3f3b758752ab9e` |
