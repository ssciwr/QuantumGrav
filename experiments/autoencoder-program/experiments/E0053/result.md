# E0053 constant learning rate 0.002 on E0051's recipe

**Decision: not promoted.** Doubling the constant Adam rate from 0.001 to 0.002 changed mean development free ordered cover-link F1 on the EMA primary arm from 0.9312840 (E0051) to 0.9338500.

- The paired gain was **+0.002566**, 95% interval [−0.000277, 0.005389].
- The seeds split: −0.000011 for seed 7 and +0.005143 for seed 17.
- The gain is below the 0.005 margin, seed 7 does not favor the candidate, and the interval includes zero.
- E0051 remains the incumbent. The count of consecutive valid non-improvements rises from one to two.
- Seed 7 is not positive, so the higher rate does not enter E0055's set Q.

The coordinator reproduced the primary contrast exactly from the sealed grids. The check covered the earliest EMA-NLL minima (looks 1,355 and 1,440), the lowest-cutoff argmax, E0051's grids at its locked cutoffs, and the bootstrap with `default_rng(20261202)`.

| Arm | Seed 7 look / cutoff / F1 | Seed 17 look / cutoff / F1 | Mean |
| --- | --- | --- | ---: |
| **E0053 EMA (primary)** | 1,355 / 0.62 / 0.9325132 | 1,440 / 0.62 / 0.9351868 | 0.9338500 |
| E0053 raw | 1,167 / 0.59 / 0.9298037 | 1,404 / 0.61 / 0.9291021 | 0.9294529 |
| E0051 EMA (control, locked) | 1,419 / 0.66 / 0.9325244 | 1,417 / 0.59 / 0.9300437 | 0.9312840 |
| E0051 raw (locked) | 1,426 / 0.64 / 0.9299470 | 1,288 / 0.48 / 0.9261218 | 0.9280344 |

## Contrasts

| Contrast | Mean | 95% interval | Seed 7 / 17 |
| --- | ---: | --- | --- |
| EMA − E0051 EMA (primary) | +0.002566 | [−0.000277, 0.005389] | −0.000011 / +0.005143 |
| Primary, split-half cutoffs | +0.002489 | [−0.000239, 0.005174] | |
| Primary, leave-one-out cutoffs | +0.002566 | [−0.000254, 0.005313] | |
| Raw − E0051 raw (registered) | +0.001419 | [−0.002218, 0.004962] | −0.000143 / +0.002980 |
| Raw − E0051 raw, split-half | +0.001771 | [−0.001747, 0.005179] | |
| Raw − E0051 raw, leave-one-out | +0.000834 | [−0.002736, 0.004305] | |
| EMA − own raw | +0.004397 | [0.002369, 0.006619] | +0.002710 / +0.006085 |
| Raw matched − shuffled | +0.7971 | [0.7903, 0.8040] | |

**The higher rate is noisier, and EMA absorbs the noise.** The raw arm gained almost nothing (+0.0014, unresolved). EMA minus own raw rose to +0.0044, the largest of any sealed record from E0033 onward. Selection was also less regular:
- The seed 7 raw minimum moved early, to look 1,167.
- The seed 7 EMA F1 curve peaked at look 1,188 (0.9327) and ended at 0.9308.
- The seed 17 EMA NLL and F1 were both still improving at look 1,440. Its F1 slope over looks 960–1,440 was +0.0016 per 10,000 updates, against +0.0003 for E0051.

**NLL.** EMA development NLL fell against E0051. Over looks 1,320–1,440 the medians were 45.78 and 46.78, against 47.30 and 49.43, and the EMA minima were 45.437 and 45.903, against 46.963 and 49.092. The raw medians moved less: 50.37 and 51.40, against 50.82 and 52.69. Training loss was about the same for seed 7 (54.88 against 54.41) and lower for seed 17 (53.79 against 54.98).

**Gradients.** The clip was active on every one of the 138,240 updates. The pre-clip gradient norm peaked at 253,223 for seed 7 and 126,978 for seed 17, so rare large spikes occur and the clip bounds them. There were no non-finite values. The final parameter norms are larger than E0051's. `first_glob` reached 32.3 and 35.2, against about 22.

**Diagnostics** (descriptive, E0051's definitions). The free versus true-prefix gap was +0.008136 [0.006688, 0.009668], against E0051's +0.008076. The taxonomy moved little. Never-proposed misses fell from 1,316 to 1,235, and spacelike false proposals from 1,020 to 981.

Pooled counts and median margins, E0051 → E0053:

| Category | E0051 | E0053 |
| --- | --- | --- |
| Missed cover links | 2,024 / 1.254 | 1,942 / 1.315 |
| – blocked | 708 / 2.151 | 707 / 2.352 |
| – never proposed | 1,316 / 0.884 | 1,235 / 0.942 |
| False proposals, spacelike | 1,020 / 1.140 | 981 / 1.106 |
| False proposals, comparable non-cover | 66 / 1.011 | 76 / 1.109 |
| False proposals that blocked a true parent | 271 / 1.036 | 284 / 1.058 |
| Correct accepted cover links | 21,018 / 3.842 | 21,100 / 3.945 |

The worker recomputed E0051's taxonomy in this run. It matches the E0051 values sealed by E0052.

**Reading.** At a fixed budget, the higher rate trades raw-arm stability for faster EMA progress. One seed gains about 0.005 and the other nothing. This does not support raising the rate as a standalone factor. Seed 17's still-rising EMA curve is consistent with the long-standing finding that the budget remains a lever.

## Checks

All gates passed for both seeds on the first launch. No smoke or real launch failed.

- **Storage.** The mount, distinct device, free space and write probe were verified.
- **Start identity.** Bitwise against E0051: the model state after construction, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
- **Optimizer.** One Adam group of 22 tensors at a constant 0.002, with zero weight decay.
- **Update 1.**
  - The gradients were bitwise equal to E0051's, rebuilt in memory, on all 22 tensors. The pre-clip norms and clip coefficients were equal too (543.14 and 0.018411; 388.49 and 0.025741).
  - Every stepped tensor diverged from E0051, as declared.
  - Per-tensor step-norm ratios were 1.99990–2.00001.
  - The first 48 batches and their orientations equal E0051's.
- **Replays.** E0051 raw and EMA replayed with grids equal to the archive.
- **Post-fit.**
  - The full batch trace and orientations equal E0051's.
  - Every pass covers all 6,144 rows.
  - Every tensor took 138,240 Adam steps at 0.002.
  - The decoder stayed bitwise frozen.
- **Scoring.** Callback equivalence, target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `9dc672b` (SHA-256 `0d703d4f48b95000465de962c073d56a37999f965f3b6ab568a191df025068e4`). A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 108 s |
| Parallel fits | 3,895 s (3,829 and 3,822 s per seed) |
| Scoring | 61 s |

**Deviations**, all in the sealed `protocol-deviations.json`.
1. **Source runner.** The plan named E0051's runner as the reference. The worker built the runner from E0052's runner instead, using the coordinator's pointer to E0052's scoring diagnostics. It removed the pair-scorer branch, its gates and its ablation. The bitwise start-identity, update-1 and full-trace gates against E0051 confirm that the trained model is E0051's architecture with only the rate changed. The deviation is procedural, not scientific.
2. **Added safeguards.**
   - A rate-0.001 factory used only to rebuild E0051 for the equivalence gate.
   - The update-1 gradient-equality and step-ratio gates.
   - A writer for numerical-failure records.
   - `fit_pool` now requires an explicit optimizer factory.
3. **Inherited preflight replays.** The E0048 and E0050 replays were kept as historical checks. An unused ridge constant and an assertion on the historical `e0002.LEARNING_RATE` of 0.001 remain; neither is in the training path.

## Archive

The coordinator re-verified `E0053/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.
- Its SHA-256 is `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed`.
- It covers 279 artifacts totalling 142,927,381 bytes, all verified.
- Its base and launch commits are both `9dc672bd658390fff29ea460a62404240276af50`.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 EMA | `c6672c356cd4532db845d85566324563c1d48ccae514161689e05dfd8863b74a` |
| Seed 17 EMA | `014d90002014bd2e65f1b0c4d8b5578f7819944f39b1ebecba6f138e050baa2f` |
| Seed 7 raw | `ae37c0d2241fcd0c6d9b7ea6a557defc22e2ccf3d5d04d098886fe1539eb0f16` |
| Seed 17 raw | `a9260a7f48272f4064c445d64c9b606ae63d9f55a913ec84c1c28d8e31a4ad2c` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `14dac84648de1e6cb77e83fd15d32fd0dda397e2847aefbd78042295b2e2e8e4` |
| `launch.py` | `20a1b744b20f6a1a2e237b6ccd8ed679a9b0f88ef56d026193bdbdbc2940c221` |
| `seal.py` | `b3c2cec56608c530f7e5859fec07c10ea7c959368dcf3a48e2e7e927de452f62` |
| `verify_seal.py` | `8314d791c24708ef0cbcbeb9324d22058c8bb6bca019892617939362ab96189b` |
