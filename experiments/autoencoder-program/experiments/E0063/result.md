# E0063 gradient clip as an outlier guard (maximum norm 10 → 1,000), on E0058's recipe

**Decision: not promoted.** Raising the gradient clip's maximum norm from 10 to 1,000 on E0058's recipe changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9519011.

- The paired gain was **+0.001556**, with a 95% interval of [−0.001408, 0.004561].
- Both seeds were positive: +0.001070 for seed 7 and +0.002041 for seed 17.
- E0058 remains the incumbent. The count of consecutive valid non-improvements rises from four to five.
- The mean and both seeds are positive, so the outlier-guard clip enters E0065's set Q, which now holds three factors: E0061's second pair-scorer branch, E0062's second global block and this clip.

The coordinator re-verified the manifest and recomputed the primary contrast from the sealed grids: the earliest EMA-NLL minima (looks 1,407 and 1,438), the argmax over cutoffs with ties to the lowest, E0058's archived grids at its locked cutoffs (equal to this record's replay), and the bootstrap with `default_rng(20261202)`. It reproduced exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0063 EMA (primary)** | 1,407 / 0.65 / 0.9512124 | 1,438 / 0.59 / 0.9525897 | 0.9519011 |
| E0063 raw | 1,344 / 0.58 / 0.9467168 | 1,435 / 0.60 / 0.9475386 | 0.9471277 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.001556 | [−0.001408, 0.004561] | +0.001070 / +0.002041 |
| Primary, split-half, control re-calibrated | +0.001301 | [−0.001629, 0.004360] | +0.000041 / +0.002561 |
| Primary, split-half, control locked | +0.000166 | [−0.002877, 0.003255] | −0.000579 / +0.000912 |
| Primary, leave-one-out, control re-calibrated | +0.001798 | [−0.001063, 0.004742] | +0.000038 / +0.003558 |
| Primary, leave-one-out, control locked | +0.001039 | [−0.001877, 0.004009] | +0.000038 / +0.002041 |
| Raw − E0058 raw (registered) | +0.000612 | [−0.002506, 0.003861] | +0.000163 / +0.001062 |
| EMA − own raw | +0.004773 | [0.003166, 0.006424] | +0.004496 / +0.005051 |
| E0058's own EMA − raw (reference) | +0.003830 | [0.001845, 0.005848] | +0.003589 / +0.004072 |
| Raw matched − shuffled | +0.8159 | [0.8083, 0.8235] | |

**Fragility.** The primary is 2.25 bootstrap SE (0.001533) below the margin; the within-1-SE block was computed descriptively. Leave-one-out means range from +0.001022 to +0.002011; removing the most favourable graphs gives +0.001022 (k = 1), +0.000554 (k = 2), +0.000138 (k = 3) and −0.000598 (k = 5). Per graph the candidate is favoured 36 to 28 (seed 7) and 36 to 26 with 2 ties (seed 17). Seed 7's gain vanishes under the threshold cross-fits (+0.00004) and turns negative with the control locked in split-half; the raw secondary is near zero and negative under three of four cross-fit conventions.

**Reading.**
- **What changed.** E0058's clip at 10 was active on every update. At 1,000 it acted on 996 and 884 updates (0.36% and 0.32%), 92% and 85% of them in the first 100 looks (19,200 updates), and 13 and 19 in looks 1,320–1,440, and caught every spike (maxima 2.4 × 10⁵ and 1.3 × 10⁵). No value was non-finite. As declared, Adam's update-1 step was within 1.7% of E0058's despite a gradient 54 and 39 times larger (seeds 7 and 17).
- **Effect.** Removing the always-on rescaling slowed early fitting (EMA development NLL at looks 660–720 was 1.05 and 0.70 nats higher; training-subset NLL 2.1 and 0.3 higher) but ended level: over looks 1,320–1,440 the EMA development medians were 33.55 and 33.58, against 33.92 and 33.46. F1 curves at E0058's curve cutoffs were flatter late on seed 7 (EMA slope +0.0002 against +0.0006 per 10,000 updates over looks 960–1,440).
- **EMA over raw widened** to +0.0048 (from +0.0038), so the unclipped iterates are noisier and the averaging absorbs more of it; the raw gain alone is +0.0006.
- **Free versus true-prefix gap** narrowed slightly: −0.001134 [−0.002280, 0.000041]. False proposals fell (802 against 948 pooled) and never-proposed misses rose (883 against 726). These counts are at each state's selected cutoff; seed 7's rose from the control's 0.52 to 0.65, where the control's F1 profile is flat to within 0.0008 over 0.52–0.66, so the shift is not attributable to the clip alone.
- Removing the clip-at-10 per-update reweighting gave +0.0016 [−0.0014, +0.0046], unresolved; a handicap of up to about 0.004 is not excluded.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No real launch failed and no fit was retried.

- **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the model state and frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 state hash against the archive, and the global RNG state.
- **Optimizer.** One Adam group of exactly 25 tensors at 0.002 with zero decay, betas (0.9, 0.999), eps 1e-8, and `max_norm` 1,000.
- **Update 1.** All 25 pre-clip gradients and the loss vector equal E0058's bitwise. Pre-clip norms 543.45 and 388.65; clip coefficients 1.0 (E0063) against 0.0184 and 0.0257 (E0058). Step-norm ratios to E0058's were 1.0 to 1.017 (seed 7) and 1.0 to 1.010 (seed 17) over the 19 tensors that stepped; the maximum parameter difference after update 1 was 1.19 × 10⁻³ and 1.01 × 10⁻³.
- **Stream.** The first 192 updates and the full trace and orientation log equal E0058's archive; E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
- **Inherited checks.** Frozen tensors, closure and input gates; perturb-and-restore; replay of E0058 raw and EMA with grids equal to the archive; the resume-equality gate at the new clip.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.002 with zero decay and `max_norm` 1,000; the decoder stayed frozen; 720 presentations per orientation.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity (64/64) passed.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `0a657d4` (SHA-256 `dca04e64078cc9931ebaff73dabc5e4345ab2a1ac0296e58f12a3279043cae50`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 154 s |
| Parallel fits | 10,462 s (10,393 and 10,392 s per seed) |
| Scoring | 66 s |

The pre-fit projection was 8,930 and 8,992 s, against the 42,600 s run-stage deadline.

**Deviations.**
1. **Smoke-only failure.** The first smoke preflight failed on a renamed key; it was fixed, the retry passed, and the failure is preserved and named in the sealed `repair-log.json`.
2. **Extra outputs.** `analysis_extra.py` computed the fragility block descriptively; per-look clip files add percentiles and update-1 step ratios.
3. The worker's report said the count of five triggers the batch review. It does not: the batch-13 review runs after E0065, as registered.

## Archive

The coordinator re-verified `E0063/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb`.
- It covers 326 artifacts totalling 270,703,364 bytes, all verified.
- Its base and launch commits are both `0a657d42bbcd9683d2fdc5ad1ba6cd73da8dee8d`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `c07089ebf13d1432ca36493bcd7cea93a8bca73922c1b797e22406215e98f439` |
| Seed 17 EMA | `455959d596e7027bce6b78bbd0ec445c120ae27c2049c2f94a8dad6e01f59a37` |
| Seed 7 raw | `dd78eac952fd202c1e00d9f4b65b112b1448f55770c2d0bf4c902b2550176d55` |
| Seed 17 raw | `2391a6cbfe80c4cb271509405fd4a7c32122d8ef949cb15221edde27946ad4c0` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `17d0ce8f322647f804e762b786a18934cf62da413d16d1df17e5017b1a70853f` |
| `launch.py` | `f862139fd005bb76e8614ed15e67bdf63f9b0c39b3b4b6c569ed71391454ef26` |
| `seal.py` | `e02bfaf0eae24719959c2e8615e193ef3078ea93a8a5057b5a71f077b3179842` |
| `verify_seal.py` | `39c8d4aacd0326ddff7166dd767023312c9950828d310aa9673e0b5a8508465e` |
| `analysis_extra.py` | `abd26263a5a11958926661555cd65e79221552bb889f9916c97a40a50dc2a424` |
