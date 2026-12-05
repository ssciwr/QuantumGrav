# E0058 constant learning rate 0.002 on E0055's recipe

**Decision: promoted.** Doubling the constant Adam rate from 0.001 to 0.002 on E0055's recipe raised mean development free ordered cover-link F1 on the EMA primary arm from 0.9448721 (E0055) to 0.9503455.

- The paired gain was **+0.005473**, with a 95% interval of [0.002190, 0.008697].
- Both seeds were positive: +0.006574 for seed 7 and +0.004373 for seed 17.
- The gain clears the 0.005 margin, both seeds favor the candidate, and the lower bound is positive. E0058 becomes the incumbent and the count of consecutive valid non-improvements resets from two to zero.

The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly: the earliest EMA-NLL minima (looks 1,439 and 1,376), the argmax over cutoffs with ties to the lowest, E0055's archived 99 × 64 grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0058 EMA (primary)** | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |
| E0055 EMA (control, locked) | 1,435 / 0.54 / 0.9435682 | 1,434 / 0.64 / 0.9461759 | 0.9448721 |
| E0055 raw (locked) | 1,420 / 0.66 / 0.9416936 | 1,371 / 0.52 / 0.9443437 | 0.9430187 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0055 EMA (primary)** | +0.005473 | [0.002190, 0.008697] | +0.006574 / +0.004373 |
| Primary, split-half, control re-calibrated | +0.005513 | [0.002204, 0.008713] | +0.006755 / +0.004270 |
| Primary, split-half, control locked | +0.004339 | [0.001127, 0.007497] | +0.005953 / +0.002724 |
| Primary, leave-one-out, control re-calibrated | +0.005915 | [0.002704, 0.009125] | +0.007290 / +0.004540 |
| Primary, leave-one-out, control locked | +0.004715 | [0.001495, 0.007891] | +0.006574 / +0.002856 |
| Raw − E0055 raw (registered) | +0.003497 | [0.000007, 0.006909] | +0.004860 / +0.002133 |
| EMA − own raw | +0.003830 | [0.001845, 0.005848] | +0.003589 / +0.004072 |
| Raw matched − shuffled | +0.81485 | [0.806857, 0.823042] | |

**The promotion is narrow.** The gain clears the margin by 0.000473, 0.28 bootstrap SE. Every cross-fit variant keeps both seeds positive and the lower bound above zero. The symmetric variants, which re-calibrate the control too, give +0.005513 and +0.005915; the control-locked variants, which remove only the candidate's cutoff optimism, give +0.004339 and +0.004715. Leaving out the most favourable graph gives +0.005003, the two most favourable +0.004548. Seed 17 alone is +0.004373 [−0.000130, 0.008721]. The candidate leads at every common cutoff from 0.50 to 0.66 in both seeds. The median-unbiased estimate conditional on clearing the margin is about +0.0018. The direction is robust; whether the effect reaches 0.005 is not established. It counts as a promotion under the registered rule; the no-re-adjudication clause applies.

**Reading.**
- **Rate effect against E0053.** At 138,240 updates on E0051's recipe, the same factor gave +0.002566 with split seeds. At 276,480 updates with the branch it gives +0.005473 with both seeds positive. These are two primary contrasts, not a direct E0058 − E0053 contrast.
- **Fitting, again.** Over looks 1,320–1,440 the EMA development NLL medians fell from 38.56 and 36.51 (E0055) to 33.92 and 33.46. Training loss fell from 42.85 and 41.26 to 39.38 and 39.52. The training-subset NLL (EMA) was 30.28 and 32.33, about 1–3.6 nats below development NLL, a gap similar to E0056's (2.9 and 3.5) and E0057's (2.1 and 3.3); E0055 has no training-subset NLL. Like for like, raw development NLL fell 3.45 and 1.67 nats and training loss 3.47 and 1.74, so the faster rate buys more fit without a wider gap. The EMA-NLL lead over E0055 narrowed for seed 17 from 10.0 nats (looks 660–720) to 3.0 (looks 1,320–1,440): part of the gain is speed.
- **Curves.** Seed 7's EMA F1 is still rising (+0.0008 per 10,000 updates over looks 1,200–1,440, and its EMA-NLL minimum is at look 1,439, one before the end). Seed 17 has flattened (+0.0002, minimum at look 1,376).
- **Clip.** Every update was clipped at 10 in both runs. Median pre-clip norms were lower than E0055's (435 and 463, against 517 and 542), but the early maxima were larger (254,060 and 126,865; 11 and 7 updates above 10⁴, against 3 and 1). No value was non-finite.
- **Norms.** The global block grew most: final `first_glob` norms 45.98 and 44.82, against 31.17 and 28.12 for E0055.

**Diagnostics** (descriptive, E0051's definitions). The free versus true-prefix gap was +0.007184 [0.005798, 0.008650], against +0.007487 for E0055, still below the 0.01 exposure-bias condition.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No launch failed and no fit was retried.

- **Start identity against E0055,** built with E0055's sealed runner, all bitwise: the model state, encoder output, development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
- **Optimizer.** One Adam group of 25 tensors at 0.002 with zero decay.
- **Update 1.** The gradients of all 25 tensors equal E0055's rebuilt in memory bitwise (pre-clip norms 543.45 and 388.65, clip coefficients 0.018401 and 0.025730). Tensor-level step-norm ratios to E0055's lay between 1.99990 and 2.00001; six tensors (`first_wide`, `first_glob` and `branch_in`, weights and biases) had zero step at update 1.
- **Stream.** The first 192 updates and the full 1,440-pass trace and orientation log equal E0055's archive; 720 presentations per orientation.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.002 with zero decay; the decoder stayed bitwise frozen.
- **Inherited checks.** Frozen tensors, closure and input gates, perturb-and-restore, and the resume-equality gate. E0055 raw and EMA replayed with grids equal to the archive.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `3119589` (SHA-256 `2d9a0006e244e5eb32b9f334719c4e98bcad885a94e2360c520bd57792f817ca`). A fresh Claude Sonnet 5.5 worker at low effort ran it. A0001 ran concurrently on separate files and threads.

| Stage | Time |
| --- | ---: |
| Preflight | 154 s |
| Parallel fits | 10,470 s (10,388 and 10,402 s per seed) |
| Scoring | 66 s |

**Deviations and notes.**
1. **E0057 manifest.** The plan's locked-manifest table omitted E0057's, which is needed for the training-subset NLL reference. The worker verified it against the digest recorded in E0057's result (`d229c617…b4c2`).
2. **Removed E0056-only code.** The third pass uses E0055's `install_third_local`. E0056's causal-means installer, its closure gate on P̄ and F̄ for the third pass and its swap-back ablation were removed; the plan does not request them. P̄ and F̄ remain in E0051's global block, as in E0055.
3. **Control rate.** The in-memory E0055 control is built at 0.001 for the update-1 comparison. `fit_pool` now requires an explicit optimizer factory. E0053's numerical-failure writer was ported and not triggered.
4. **Per-entry ratios.** Individual entries with near-zero steps deviate from 2 (up to 0.2); the tensor-level check passes.
5. **Grids** are saved as 64 × 99; E0055's 99 × 64 grids were compared in their own layout.
6. The smoke test is non-evidential. There is no `repair-log.json` entry.

## Archive

The coordinator re-verified `E0058/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94`.
- It covers 297 artifacts totalling 269,784,151 bytes, all verified.
- Its base and launch commits are both `3119589f8a54493783fa2b7938456cc6632b5047`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` |
| Seed 17 EMA | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` |
| Seed 7 raw | `26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9` |
| Seed 17 raw | `10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a` |
| `launch.py` | `7e6a0bb93d37ccab378cfa055c5a772cfb4a6335c19faa10048f718f90a9555b` |
| `seal.py` | `d679df494dbed28f2f0ab70c7601757bdd9c86f6fc5541296a95087526fda257` |
| `verify_seal.py` | `9923dc5e439cd1b1751effcf5530f8a9bbe4a75b654e73bc2cf629d9a8aa2d60` |
