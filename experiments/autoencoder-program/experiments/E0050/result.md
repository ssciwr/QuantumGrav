# E0050 a second function-preserving widening block on E0048's recipe

**Decision: not promoted.** A second block of 48 hidden units took the encoder from 96 to 144 units, added so that the starting function was unchanged, on E0048's recipe at 138,240 updates. It left mean development free ordered cover-link F1 unchanged: 0.9198438 for E0048, 0.919916 for the candidate.

- The paired gain was **+0.000072**, with a 95% interval of [−0.003618, 0.003868].
- The seeds were +0.000166 for seed 7 and −0.000021 for seed 17.
- E0048 remains the incumbent. The count of consecutive valid non-improvements rises from one to two.

| Seed | E0048 raw (locked) look / cutoff / F1 | E0050 raw look / cutoff / F1 | E0050 EMA look / cutoff / F1 |
| --- | --- | --- | --- |
| 7 | 1,370 / 0.64 / 0.921495 | 1,440 / 0.62 / 0.921660 | 1,440 / 0.59 / 0.924904 |
| 17 | 1,320 / 0.66 / 0.918193 | 1,259 / 0.63 / 0.918172 | 1,440 / 0.59 / 0.920609 |

Three of the four selections fell at the last look: seed 7's raw and EMA states and seed 17's EMA state. Over looks 1,200–1,440 the raw NLL fell more slowly than E0048's (0.26 and 0.14 against 0.39 and 0.32 nats per 100 looks), so a longer run is unlikely to reverse the raw comparison, but the null is specific to this budget.

The first widening block (48 to 96 units) gained +0.007105 at this budget. The second gained nothing: on this pool and budget, development returns from hidden width stop at 96 units, although the second block keeps improving the fit to the training pool (below).

The second block is heavily used. Zeroing `second_wide2` at the selected states lowers F1 by 0.55–0.57, and zeroing `second_wide` lowers it by 0.35–0.40. The network has co-adapted to both blocks; the ablation does not measure either block's marginal contribution, which the primary contrast gives.

Development NLL shows where the gain stopped. At looks 600–720 the wider model ran 1.1–1.9 nats ahead of E0048. By looks 1,320–1,440 it was 0.3–0.5 nats behind. Its mean training loss stayed 1.5–2.2 nats below E0048's in both blocks, so the second block fit the training pool better throughout while its development advantage turned into a deficit. The first block had lowered both: at looks 1,320–1,440, E0048's training loss was 4.5–5.1 nats and its development NLL 2.9–6.0 nats below E0046's. The raw minima split by seed: 54.182 against 53.726 for seed 7, and 55.676 against 56.103 for seed 17. The F1 curves at cutoff 0.55 are flatter than E0048's over looks 960–1,440, at +0.00001 to +0.00027 per 10,000 updates, and have plateaued.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0048 raw | +0.002913 | [−0.000340, 0.006168] |
| EMA − own raw | +0.002840 | [0.000260, 0.005268] |
| Raw matched − shuffled | +0.789 | [0.781, 0.797] |
| Raw − E0048 raw, split-half cutoffs | −0.001083 | [−0.005085, 0.002896] |
| Raw − E0048 raw, leave-one-out cutoffs | −0.002521 | [−0.006370, 0.001345] |
| EMA − E0048 raw, split-half cutoffs | +0.001623 | [−0.001611, 0.004864] |
| EMA − E0048 raw, leave-one-out cutoffs | +0.003136 | [−0.000160, 0.006445] |

EMA − own raw is positive in both seeds again, as in every constant-rate training record since E0044. Here it is resolved under the registered rule and both cutoff cross-fits.

## Norms

The table gives the Frobenius norm of each raw block at look 720 and at the final look.

| Seed | `second_wide` | `second_wide2` | Third pass | `first_wide` | `first_wide2` |
| --- | --- | --- | --- | --- | --- |
| 7 | 6.05 → 7.76 | 6.09 → 7.80 | 3.38 → 3.85 | 12.54 → 14.51 | 9.24 → 12.39 |
| 17 | 6.30 → 8.06 | 6.58 → 8.44 | 3.62 → 4.24 | 10.63 → 13.44 | 8.82 → 11.21 |

## Checks

Every gate passed on the first real launch.

- **Start identity against E0048.** These were all equal:
  - the encoder output after the three passes, bitwise;
  - the look-0 raw and EMA NLL, exactly;
  - the global RNG state after construction.

  `first_wide` and `first_wide2` each equal their own generator draw, and `second_wide2` was zero.
- **Optimizer.** One Adam group of 22 tensors, at rate 0.001 with zero weight decay.
- **Update 1.**
  - `second_wide2`'s gradient was finite and nonzero, and `first_wide2`'s was exactly zero.
  - The clip coefficients were 0.018393 and 0.025733, against 0.018687 and 0.026636 for E0048 rebuilt in memory.
- **Batch trace.** The full 138,240-update trace and its orientation, taken from the actual dual flags, equal E0048's. Every pass covered all 6,144 rows once, with 360 presentations per orientation.
- **Adam steps.** All 22 tensors took 138,240 steps.
- **Decoder.** It stayed bitwise frozen.
- **Inherited checks.**
  - Perturb-and-restore covered all 22 parameters.
  - E0048 raw replayed within 1e-6, with its grid equal to the archive.
  - Callback equivalence, free target substitution, cyclic shuffle and cover validity passed, with 64 of 64 covers valid.
- **Smoke test.** It was marked non-evidential in all 60 of its JSON files.
- **Test data.** The pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `cd3be2c`, with SHA-256 `bcecae6a18fdaaa2604d3d493fd3b61f8a81b928ac9e768ff8113f83ddd0ea2d`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Time |
| --- | ---: |
| Preflight | 93 s |
| Parallel fits | 3,153 s (about 3,089 s per seed) |
| Scoring | 55 s |

The wall clock was 3,312 s, consistent with the stages. There were no failed launches and no repairs.

The sealed `protocol-deviations.json` records several descriptive points.

1. **Divergence at update 1 was overstated in the plan.** The plan said that every parameter diverges from E0048 from update 1. Adam's first step is nearly invariant to the gradient's scale, so some tensors stay equal: after update 1, `first_wide` (whose gradient is exactly zero in both runs), `mlp.2`, `mlp.0.bias`, `mlp.birth_gap_weight`, `query.bias` and `key.bias` are bitwise equal to E0048's. The others, including `first.weight`, `second.weight`, `key.weight`, `mlp.0.weight`, the three residual passes and `second_wide`, already differ, and `second_wide2` is nonzero, so the parameters and the function diverge from update 1. This was not a gate, and it does not affect the result.
2. **Unlisted manifests were consumed.** The setup also consumes the E0019, E0023, E0032 and B0000 manifests, which E0048's runner hard-codes to build the start state. The plan's table does not list them.
3. **Narrower replay.** The pool-gate full-grid replay covers E0048 raw only.
4. **Scratch files.** The worker overwrote some of its own older scratch files in the session scratchpad. They lie outside the repository and the archive.

## Archive

The coordinator re-verified `E0050/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `dda9805ae56ee79f5815894387d2b28200d5e8db05515006c8cd5ee18944afce`. It covers 245 artifacts totalling 136,055,014 bytes, all verified.

| Checkpoint | SHA-256 |
| --- | --- |
| Seed 7 raw | `73d5184e40edf32b4e6ad4a4f8bd1853c0a22d2af2e155f9c686a7cb1c581e73` |
| Seed 7 EMA | `5e5f1ed5959a38c91b780192e375d859c7fb2a67c175155381f6f919aeb71e25` |
| Seed 17 raw | `064b4ba20cd95a6fb1f706956a1fb7f57aaf062f02c9fde82b48369460cd6dc9` |
| Seed 17 EMA | `35d9559e4a26f482062c6df82aaa3d20dcb3fac4f0de23cea663479188acd093` |

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `9b1c2cf8aff5830655ddbdbb86c481b287486fa6dfbee7ff2c2ea0aeebbbdbb7` |
| `launch.py` | `5db57c38ce3784ec501a1ee24dc9f9a77628fa4a7929a479ed074cf29420eba5` |
| `seal.py` | `a9d8ac62a6cd138dc3c61e1308585008e80659ec7ee2a412c72419dc48aca2f4` |
| `verify_seal.py` | `6b4b99156b1b473d6068a70400af371be83e845957d1ea4f7fc4b48668dafd12` |
