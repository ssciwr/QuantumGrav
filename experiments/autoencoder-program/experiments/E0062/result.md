# E0062 a second global causal-order block, on E0058's recipe

**Decision: not promoted.** Adding a second parallel global block to E0058's recipe changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9503455 (E0058) to 0.9519906.

- The paired gain was **+0.001645**, with a 95% interval of [−0.001032, 0.004450].
- Both seeds were positive: +0.001773 for seed 7 and +0.001517 for seed 17.
- E0058 remains the incumbent. The count of consecutive valid non-improvements rises from three to four.
- The mean and both seeds are positive, so the second global block enters E0065's set Q, which now holds two factors (E0061's second pair-scorer branch and this block).

The coordinator re-verified the manifest and recomputed the primary contrast from the sealed grids: the earliest EMA-NLL minima (looks 1,417 and 1,341), the argmax over cutoffs with ties to the lowest, E0058's archived grids at its locked cutoffs (equal to this record's replay), and the bootstrap with `default_rng(20261202)`. It reproduced exactly.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0062 EMA (primary)** | 1,417 / 0.60 / 0.9519155 | 1,341 / 0.58 / 0.9520658 | 0.9519906 |
| E0062 raw | 1,417 / 0.56 / 0.9478028 | 1,330 / 0.54 / 0.9471989 | 0.9475009 |
| E0058 EMA (control, locked) | 1,439 / 0.52 / 0.9501421 | 1,376 / 0.58 / 0.9505489 | 0.9503455 |
| E0058 raw (locked) | 1,360 / 0.54 / 0.9465535 | 1,305 / 0.54 / 0.9464771 | 0.9465153 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| **EMA − E0058 EMA (primary)** | +0.001645 | [−0.001032, 0.004450] | +0.001773 / +0.001517 |
| Primary, split-half, control re-calibrated | +0.001546 | [−0.001108, 0.004280] | +0.000676 / +0.002416 |
| Primary, split-half, control locked | +0.000411 | [−0.002264, 0.003242] | +0.000056 / +0.000767 |
| Primary, leave-one-out, control re-calibrated | +0.002018 | [−0.000497, 0.004665] | +0.001003 / +0.003034 |
| Primary, leave-one-out, control locked | +0.001260 | [−0.001341, 0.004013] | +0.001003 / +0.001517 |
| Raw − E0058 raw (registered) | +0.000986 | [−0.002130, 0.004287] | +0.001249 / +0.000722 |
| EMA − own raw | +0.004490 | [0.002564, 0.006346] | +0.004113 / +0.004867 |
| Raw matched − shuffled | +0.8154 | [0.8076, 0.8233] | |

**Fragility.** The primary is 2.39 bootstrap SE (0.001406) below the margin; the within-1-SE block was computed descriptively. Leave-one-out means range from +0.001189 to +0.002068; removing the most favourable graphs gives +0.001189 (k = 1), +0.000775 (k = 2), +0.000357 (k = 3) and −0.000364 (k = 5). Per graph the control is favoured slightly more often (seed 7: 30 to 32 with 2 ties; seed 17: 30 to 34), so the positive mean comes from a minority of graphs with larger gains. The locked split-half and the raw secondary under the locked conventions are near zero.

**Reading.**
- The trained network relies on both blocks: zeroing `second_glob2` costs 0.28–0.38 F1 and zeroing `second_glob` 0.28–0.40, on every graph. This shows co-adaptation, not added information; both blocks read the same 21 inputs. The first block's output weights shrank when the second was added (`second_glob` 13.4 against E0058's 17.9 and 19.4).
- The NLL change is small and uneven: over looks 1,320–1,440 the EMA development medians were 32.91 and 33.45, against 33.92 and 33.46 for E0058 (−1.0 on seed 7, zero on seed 17); the EMA minima were 32.39 against 33.56 and 33.06 against 33.08. Training loss did not fall; training-subset NLL rose on seed 7 (31.07 against 30.28) and fell on seed 17 (31.65 against 32.33). Development NLL moved about as much as with E0061's branch (−1.0 and 0.0 nats against −1.5 and +0.1); unlike the branch, the block did not lower training loss.
- The free versus true-prefix gap was unchanged: the paired difference was −0.000606 [−0.001709, 0.000452].
- The F1 curves at E0058's curve cutoffs (0.54, 0.64; these are E0055's EMA cutoffs, at which E0058's curve was recorded) were flatter than E0058's: EMA slopes over looks 960–1,440 of +0.00048 and +0.00012 per 10,000 updates, against +0.00064 and +0.00033.
- Together with E0061, two capacity additions of different kinds each gave about +0.0016, neither resolved. A second parallel block over the same 21 global inputs adds at most a small, unresolved gain at 276,480 updates; this tests capacity on fixed global inputs, not richer global information.

**Clip and norms.** Every update was clipped at 10. Median pre-clip norms were 421.6 and 467.3 (E0058: 434.7 and 463.1); the maxima were 1.40 × 10⁵ and 3.88 × 10⁵; 8 and 6 updates exceeded 10⁴ (E0058: 11 and 7). No value was non-finite.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No real launch failed and no fit was retried.

- **Start identity against E0058,** built with E0058's sealed runner, all bitwise: the 25 shared tensors and the frozen decoder, the encoder output, the development residual matrix, look-0 raw and EMA NLL, the look-0 shared-25 state hash, and the global RNG state. `first_glob2` equals its own generator draw (seed 20261214 + seed) and `second_glob2` is zero.
- **Optimizer.** One Adam group of exactly 28 tensors at 0.002 with zero decay (3,360 new values).
- **Update 1.** The 25 shared pre-clip gradients equal E0058's bitwise. `second_glob2`'s gradient is finite and nonzero (91.94 and 98.28); `first_glob2`'s is exactly zero. Pre-clip norms were 551.18 and 400.89 (E0058: 543.45 and 388.65); post-clip gradients differ through the clip coefficient, as declared.
- **Stream.** The first 192 updates and the full trace and orientation log equal E0058's archive; E0058 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
- **Inherited checks.** Frozen tensors, closure and input gates; perturb-and-restore on all 28 parameters; replay of E0058 raw and EMA with grids equal to the archive; the resume-equality gate.
- **Post-fit.** Every tensor took 276,480 steps at a constant 0.002 with zero decay; the decoder stayed frozen; 720 presentations per orientation.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity (64/64) passed.
- **Test data.** The pilot test payloads and the A0001 cohort stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `9213c67` (SHA-256 `1eff42b915d370b3408af97867e897705ce5cd995281f6ed5366813b2dcac895`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 158 s |
| Parallel fits | 11,126 s (11,055 s per seed) |
| Scoring | 70 s |

The pre-fit projection was 9,642 and 9,782 s, against the 42,600 s run-stage deadline.

**Deviations.**
1. **Smoke-only failure.** The first smoke score launch failed on a looks-equality assertion that cannot hold at the smoke curve cadence; the check was made real-run only, the smoke retry passed, and the failure is preserved and named in the sealed `repair-log.json`. The real run used the final runner.
2. **Extra analysis.** `analysis_extra.py` computed the fragility block descriptively (sealed as `analysis-extra.json`).
3. The F1 curve ran only at E0058's archived curve cutoffs, as the plan specifies.

## Archive

The coordinator re-verified `E0062/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7`.
- It covers 343 artifacts totalling 274,915,466 bytes, all verified.
- Its base and launch commits are both `9213c67b9a09e7c2fd48017654d99ec27263af5c`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `aa8fe2cb0ca685c3a19b1d0e62b0029e2766f0f68bb4bbb56ec94c2c55f35621` |
| Seed 17 EMA | `07de93488d33e22464b81922a0559254087b5789682b2923bc7487c7b65c330a` |
| Seed 7 raw | `274b68b246caa74e8acbd1c0ea2664691b43eaa37fbeaacbb4a274bf7894378f` |
| Seed 17 raw | `c49616a40c868ed5411f9694c18314ecacb00ff8827adbb3e98a88ca31be67a3` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `8e4542ed72f31b08168c90c8c482599eacbebfe18363ca3dd090ecff268e90c2` |
| `launch.py` | `09cc4ddc99ea049404ff8663249dc53803284eb0b1f67a94e4c0f5e60cffaf8a` |
| `seal.py` | `ec3b5df1987cda3b0532ab96cdc5bf7e4b2f4a13eee0f6bca210c766e3fe5cae` |
| `verify_seal.py` | `59b0fd096f21cd9aaef3edf4ed652fd590d4ed11cc0f02cde32bf35fa869edcd` |
| `analysis_extra.py` | `2727f6a05bfe42520f49864b7bd688391d9b90c47728780c07a84ac873a43b17` |
