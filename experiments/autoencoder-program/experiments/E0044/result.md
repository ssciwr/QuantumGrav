# E0044 third residual pass at 69,120 updates

**Decision: promoted, pending the batch-09 review.** E0042's third-pass model, trained on E0038's 6,144-graph pool for 69,120 updates, raised mean development free ordered cover-link F1 from 0.9029020 to 0.9107084.

- The paired gain over E0038 raw was **+0.0078064**, 95% interval [0.0044129, 0.0112315].
- Both seeds improved: +0.0087693 for seed 7 and +0.0068436 for seed 17.
- Every check passed on the first launch.
- E0044 becomes the incumbent, and the count of consecutive valid non-improvements resets to zero.

| Seed | E0038 raw F1 | E0042 raw F1 | E0044 raw F1 | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9002168 | 0.901266 | 0.9089860 | 1,342 / 0.55 | 0.909141 / 1,425 / 0.54 |
| 17 | 0.9055872 | 0.908510 | 0.9124308 | 1,406 / 0.55 | 0.912432 / 1,433 / 0.53 |

Looks are 48 updates apart. The first 720 looks reproduce E0042's trajectory bit for bit.

**Two factors.** Against the incumbent, the promotion covers two factors: the third pass and the doubled budget. E0044's first 34,560 updates are E0042's trajectory, so the descriptive contrast against E0042 is a pure budget doubling with the third pass present: +0.005820 [0.003162, 0.008432], with both seeds positive.

Without the third pass, the same budget doubling gave +0.002266 [−0.001147, 0.005656] in E0041. E0038, E0041, E0042 and E0044 form a 2×2 design on the same graphs, seeds, pool and batch sequence. At 69,120 updates the third pass gains +0.005540 [0.002175, 0.009007] over E0041, with both seeds positive. The interaction (budget effect with the third pass minus without it) is +0.003554 [−0.000233, 0.007291]. These contrasts were not registered and are descriptive. The three-pass model sits higher at 69,120 updates. Whether the third pass makes extra budget more valuable is unresolved.

**Cross-fitted cutoffs.** The gain holds under threshold-only cross-fitting with checkpoints fixed:

| Diagnostic | Gain | 95% interval |
| --- | ---: | --- |
| Split-half | +0.008952 | [0.005624, 0.012341] |
| Leave-one-out | +0.006979 | [0.003673, 0.010246] |

**Curves.** The descriptive free-F1 curves at E0038's locked cutoffs peaked at 0.90934 for seed 7 raw (look 1,284) and 0.91293 for seed 17 EMA (look 1,404). The last raw points sit below the single-point peaks, but all four curves still rise slowly over looks 960–1,440, by about 0.0007–0.0023 per 10,000 updates. EMA minus own raw was +0.0000784 [−0.001468, 0.001710].

**Third-pass norm.** The norm kept growing more slowly to 3.80 and 4.04, against 3.23 and 3.40 at 34,560 updates in E0042.

**Development NLL.** Raw development NLL reached minima of 63.003 (seed 7) and 61.932 (seed 17). E0038's were 68.292 and 66.858, and E0042's were 67.059 and 65.355.

## Checks

All gates passed. There were no failed launches, no repairs and no deviations.

- **Smoke test.** A non-evidential 384-update test of the whole pipeline ran first. It is archived in `smoke-test/`.
- **Start identity.**
  - Look-0 raw and EMA NLL equal E0038's and E0042's exactly.
  - The encoder output is bitwise equal to the two-pass encoder's.
  - A single Adam group holds every E0038 parameter plus the zero third pass, whose first gradient is finite and nonzero.
- **Prefix gate at look 720.** These were logged as separate sub-checks:
  - the trace equals E0042's;
  - the orientation, taken from the actual dual flags, equals E0042's;
  - raw state hashes and raw and EMA NLL at looks 0–720 equal E0042's at looks 0, 2, …, 1,440;
  - every one of the 16 parameters was at Adam step 34,560.
- **After the fit.**
  - Every pass covers all 6,144 rows, with 180 presentations per orientation.
  - Every parameter has 69,120 Adam steps, with constant rate 0.001 and zero weight decay.
  - The decoder stayed bitwise frozen.
- **Replays.** E0038 raw and E0042 raw replay exactly against their archives.
- **Scoring.** Callback equivalence, free target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unused.
- **Coordinator recomputation.** The coordinator independently recomputed the primary contrast, its bootstrap interval and both seed deltas from the sealed per-graph grids, and matched them exactly.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| **Raw − E0038 raw (primary)** | **+0.0078064** | **[0.0044129, 0.0112315]** |
| EMA − E0038 raw | +0.007885 | [0.004618, 0.011326] |
| EMA − own raw | +0.0000784 | [−0.001468, 0.001710] |
| Raw − E0042 raw (descriptive, budget effect with third pass) | +0.005820 | [0.003162, 0.008432] |
| Raw matched − shuffled | +0.77933 | [0.7713, 0.7877] |

Zeroing the trained third pass collapses F1 by about 0.87–0.89. As in E0042, this reflects co-adaptation, not the pass's marginal contribution.

## Run and archive

- **Plan.** The [plan](plan.md) was pushed at launch commit `b246650`, SHA-256 `312bc056ec2b02e617d3676c36f7b4356fc9bf3a7c2628388c0487cc16794407`.
- **Worker.** A fresh Claude Sonnet 5.5 worker at low effort ran it.
- **Timing.** Preflight took 87 s, the parallel fits 1,492 s (about 1,434 s per seed) and scoring 54 s, for a wall clock of 1,645 s.
- **Archive.** The coordinator re-verified `E0044/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0`. It covers 224 artifacts totalling 72,129,286 bytes, all verified.

Promoted checkpoints:

| Seed | Checkpoint | SHA-256 |
| --- | --- | --- |
| 7 | `E0044/attempt-01/7/raw/checkpoint.pt` | `7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d` |
| 17 | `E0044/attempt-01/17/raw/checkpoint.pt` | `8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc` |

EMA checkpoints:

| Seed | Checkpoint | SHA-256 |
| --- | --- | --- |
| 7 | `7/ema/checkpoint.pt` | `2c1822c3ec6d089697f32e8cae1de3cabfcd0f47272ac687a841a0629a5ba350` |
| 17 | `17/ema/checkpoint.pt` | `e7041b064797c79d19b5a9e259f38e50156335e3f69b7f93151a07f977d7abec` |

Sources:

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `82301f2e81b47a4b51451a84e68a037927ba7dc2cb44cbdbd07abeb471d46d56` |
| `launch.py` | `276e01713a789a22a564ed7e7137e20720befad410bb5d576259cd90787ca587` |
| `seal.py` | `3874cbf093e38c6036238c6bc50a46a458dbb34915791a026ad34d77b4e99799` |
| `verify_seal.py` | `7cd3ae0619d62674aab537a0955eb7c486b265523bf4daeee02d8a6461227b80` |
