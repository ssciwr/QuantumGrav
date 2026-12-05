# E0056 global message passing in the third residual pass, on E0055's recipe

**Decision: not promoted.** Replacing the third residual pass's cover-neighbor messages with means over the causal past and future changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9448721 (E0055) to 0.9443121.

- The paired gain was **−0.000560**, with a 95% interval of [−0.003335, 0.002272].
- The seeds split: −0.002024 for seed 7 and +0.000905 for seed 17.
- E0055 remains the incumbent. The count of consecutive valid non-improvements rises from zero to one.
- The mean is negative, so global message passing does not enter E0059's set Q.

The coordinator recomputed the primary contrast from the sealed grids and reproduced it exactly: the earliest EMA-NLL minima (looks 1,435 and 1,428), the argmax over cutoffs with ties to the lowest, E0055's grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0056 EMA (primary)** | 1,435 / 0.58 / 0.9415438 | 1,428 / 0.58 / 0.9470805 | 0.9443121 |
| E0056 raw | 1,388 / 0.62 / 0.9405721 | 1,402 / 0.56 / 0.9438414 | 0.9422068 |
| E0055 EMA (control, locked) | 1,435 / 0.54 / 0.9435682 | 1,434 / 0.64 / 0.9461759 | 0.9448721 |
| E0055 raw (locked) | 1,420 / 0.66 / 0.9416936 | 1,371 / 0.52 / 0.9443437 | 0.9430187 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| EMA − E0055 EMA (primary) | −0.000560 | [−0.003335, 0.002272] | −0.002024 / +0.000905 |
| Primary, split-half, control re-calibrated | +0.000614 | [−0.002254, 0.003515] | −0.001222 / +0.002451 |
| Primary, leave-one-out, control re-calibrated | +0.000477 | [−0.002291, 0.003281] | −0.001634 / +0.002589 |
| Primary, leave-one-out, control locked | −0.000723 | [−0.003581, 0.002137] | −0.002350 / +0.000905 |
| Raw − E0055 raw (registered) | −0.000812 | [−0.003501, 0.001929] | −0.001122 / −0.000502 |
| EMA − own raw | +0.002105 | [0.000317, 0.003895] | +0.000972 / +0.003239 |
| Raw matched − shuffled | +0.8117 | [0.8035, 0.8199] | |

With the control locked, the split-half primary equals the unadjusted value because the candidate's cutoff was the same on both halves.

**Reading.** Replacing the third pass's cover-neighbor messages with causal-past and causal-future means did not help. Whether E0051's global input block already supplies this information is untested: no additive global pass and no model without the global block were run. Development EMA NLL was worse at 99% (seed 7) and 78% (seed 17) of looks: over looks 1,320–1,440 the EMA medians were 40.00 and 37.94, against 38.56 and 36.51 for E0055, and the raw medians 43.22 and 41.90, against 41.99 and 39.90. Training loss was also slightly higher (43.78 and 41.84, against 42.85 and 41.26). The trained model does use the new messages: swapping them back to cover neighbors costs 0.19–0.22 F1, and zeroing the pass costs 0.54–0.84. But cover-neighbor messages in the third pass serve the decoder at least as well.

**Training-subset NLL** (first introduced here; descriptive). On the first 64 pool rows, over looks 1,320–1,440, the EMA medians were 37.07 and 34.44, against development EMA medians of 40.00 and 37.94: a gap of about 3–3.5 nats in favor of training graphs. There is no earlier record to compare it with.

**Curves.** Over looks 960–1,440, the EMA F1 slopes at E0055's cutoffs were +0.0006 and +0.0007 per 10,000 updates; over looks 1,200–1,440 they were +0.0004 and +0.0002.

**Diagnostics** (descriptive, E0051's definitions).
- The free versus true-prefix gap was +0.007336, against +0.007487 for E0055; the paired difference was −0.000151 [−0.001198, 0.000873].
- The taxonomy moved little. Missed links fell from 1,561 to 1,530, never-proposed misses from 918 to 889, and spacelike false proposals rose from 882 to 938.
- Final norms of `neighbor_residual_third` were 1.92 and 4.96, against 4.30 and 4.54 for E0055.

## Checks

All gates passed for both seeds, and `all_checks_passed` is true. No real launch failed.

- **Closure gate.** The closure equals the independent Warshall closure on every pool graph, dual and development graph; the rows of P̄ and F̄ sum to 1 where the past or future is nonempty and to 0 otherwise.
- **Start identity against E0055,** built with E0055's sealed runner, all bitwise: the model state, encoder output, development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
- **Update 1.** The 24 tensors other than `neighbor_residual_third` had gradients bitwise equal to E0055's; the third-pass gradient was nonzero and different (norms 127.84 and 80.18, against 123.69 and 87.15).
- **Stream.** The first 192 updates and the full 1,440-pass trace and orientation log equal E0055's archive. E0055 rebuilt for 192 updates reproduces its archived look-1 hash and NLLs.
- **Resume-equality gate.** The raw, EMA and Adam states, the stream generator state, the current-pass permutation and the next-batch indices were bitwise equal between the continuous and the saved-and-resumed runs, for both seeds.
- **Optimizer and post-fit.** One Adam group of 25 tensors at 0.001 with zero decay; every tensor took 276,480 steps; the decoder stayed bitwise frozen.
- **Replays.** E0055 raw and EMA replayed with grids equal to the archive.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `d978078` (SHA-256 `b3e737c06d1c885586fd978f8756b8471cf70e81f6f0b72f9199c9a055162c49`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 157 s |
| Parallel fits | 10,791 s (10,711 and 10,723 s per seed) |
| Scoring | 68 s |

The pre-fit projection was 10,872 s, against the 42,600 s run-stage deadline.

**Deviations**, all in the sealed `protocol-deviations.json` and `repair-log.json`:
1. **Smoke-only failures.** Three smoke preflights failed and are preserved: a look-offset assertion in a resumed segment, a resume-gate comparison of `looks_done` (which differs by design), and a syntax error. All were fixed before the real launch.
2. **Resume-gate cadence.** The segmented run in the resume gate takes one extra look at update 96; looks only observe, and the gate checks that `looks_done` differs by exactly one.
3. **Stricter gates and extra outputs.** The 192-update equivalence also checks E0055's archived look-1 hash; norms are recorded every look; E0055's EMA diagnostics were recomputed as a paired control; older locked replays were kept.
4. **Grid layout.** E0056 saves grids as 64 × 99. E0055's sealed grids are 99 × 64 and were compared in that layout before transposing.

## Archive

The coordinator re-verified `E0056/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961`.
- It covers 338 artifacts totalling 269,761,509 bytes, all verified.
- Its base and launch commits are both `d978078f0cbc6c137c501e67cdb637a516753d79`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `9c6220a65d15a95b5c5c0dadb521b85724ab4216731c574b7c823f03e64399c4` |
| Seed 17 EMA | `46b147ce11c7b679b12142dc693253525ad4d3729a10f0058133342e10133668` |
| Seed 7 raw | `6f34f4a879101bb297ba52fe5bd9e01f2524ccb5695b35315da439f85cd5175d` |
| Seed 17 raw | `d9a39be9c9ed63e98254c42a4d84c0dd6ff5294e5895190180f9478111e3884e` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `5082cd6f3eb351decda1bf36899f8b1d49a14057a08100436c8faa1197b697d1` |
| `launch.py` | `13ed9e18cfea3537d86ff8f4f5d792bac8414d4c360352174b6f43eb5279fd46` |
| `seal.py` | `ccc3c39b8a5b50f391e7086b77742709d6cdc3f14b4fcae512e967f46ef6914a` |
| `verify_seal.py` | `cd2495989d9a922e7d3e001840b49e0bbe075a9c79d51d0d62e26914bb52e24f` |
