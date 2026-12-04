# E0049 beam decoding within free rollout on E0048's frozen states

**Decision: not promoted.** A width-4 beam search over parent-set decisions, run within free rollout on E0048's frozen raw states, left mean development free ordered cover-link F1 unchanged at 0.9198438.

- The paired gain was **−0.000058**, 95% interval [−0.000763, 0.000643].
- The seeds split: +0.000207 for seed 7 and −0.000323 for seed 17.
- E0048 remains the incumbent.
- The count of consecutive valid non-improvements rises from zero to one.

| Seed | Greedy raw (locked) cutoff / F1 | Beam W = 4 raw cutoff / F1 | Beam W = 2 raw cutoff / F1 | Beam W = 4 EMA cutoff / F1 | Greedy EMA (locked) cutoff / F1 |
| --- | --- | --- | --- | --- | --- |
| 7 | 0.64 / 0.9214947 | 0.61 / 0.9217016 | 0.61 / 0.9214447 | 0.55 / 0.9242066 | 0.58 / 0.9243926 |
| 17 | 0.66 / 0.9181929 | 0.66 / 0.9178694 | 0.66 / 0.9181929 | 0.56 / 0.9207180 | 0.55 / 0.9206712 |

**The beam almost never leaves the greedy path.** At the selected cutoffs, the returned W = 4 path departs from greedy at 0.37% (seed 7) and 0.07% (seed 17) of the 63 child steps. The beam kept a full set of distinct hypotheses at almost every step, about 3.97 of 4 on average; only step 1 had 2. So the near-identity of the outputs is not a sign that the beam collapsed. Under the q-shifted Bernoulli score, the greedy path is almost always the best-scoring path.

So search under the model's own q-shifted score does not recover the free-rollout errors. Each flip costs its own margin |s_i| at once, so the beam leaves the greedy path only where later decisions become more confident by more than that margin. The null shows this rarely happens. It does not show that the erroneous decisions are made with high confidence, because their margins were not measured. The roughly 0.012 exposure gap between free and true-prefix F1, measured on E0038 and E0041, is not reachable through this search.

Both decoders produce too few links. The targets average 180.0 links per graph. Greedy raw averages 171.8 (seed 7) and 169.8 (seed 17), and beam W = 4 raw averages 173.1 and 169.7.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| Beam EMA − greedy raw | +0.002619 | [0.000688, 0.004588] |
| Beam EMA − greedy EMA | −0.000070 | [−0.000649, 0.000502] |
| Beam W = 2 raw − greedy raw | −0.000025 | [−0.000673, 0.000638] |
| Raw beam matched − shuffled | +0.7899 | [0.7818, 0.7979] |
| Primary, split-half cutoffs | −0.000162 | [−0.000655, 0.000313] |
| Primary, leave-one-out cutoffs | +0.000117 | [−0.000550, 0.000782] |
| Beam EMA − greedy EMA, leave-one-out cutoffs | −0.001623 | [−0.002156, −0.001101] |

The beam EMA gain over greedy raw is the EMA state's own advantage: greedy EMA − greedy raw is +0.002688. The beam adds nothing on top. The resolved leave-one-out value for beam EMA − greedy EMA comes from seed 7 (−0.003215; seed 17 −0.000030), where beam EMA's leave-one-out cutoffs move among 0.55, 0.58 and 0.62 while greedy EMA's stay at 0.58. Under split-half cutoffs the same contrast is +0.000256 [−0.000176, 0.000720]. The value reflects cutoff instability on a flat grid, not a cost of the beam.

## Checks

All gates passed for both seeds.

- **Greedy replay.** E0048 raw and EMA greedy replayed at their locked cutoffs with zero error. The 99-threshold grids were bitwise equal to E0048's archive.
- **Width-1 gate.** At W = 1, the beam reproduced greedy bitwise at all 99 cutoffs on all 64 graphs, for both the raw and the EMA states.
- **Determinism.** Repeated W = 4 runs gave identical matrices, scores and departures.
- **Score consistency.** On all 64 graphs and every beam arm, the beam's final score matched the recomputed sum of step scores along the returned path, within 1.1e-7.
- **Cover validity.** Every beam, shuffled and greedy output is a valid transitively reduced cover.
- **Target substitution.** Regenerated covers were identical, and rescoring against donor targets changed F1, which fell to about 0.13.
- **Callback equivalence.** The greedy callback equivalence passed.
- **Isolation.** No training took place. No data was generated, and the pilot test payloads stayed unread.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `186bd1c`, SHA-256 `ae26e39dceb61f9052b7d33eca8cd4e275814bc17fd91918f144e7628abae06d`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

**Interruption.** The worker hit an API usage limit before it had written anything under the attempt directory. The coordinator resumed it after the reset, and it started from scratch under new launch labels. It had seen no beam results before the interruption. Its non-evidential four-graph smoke test printed beam F1, and no decision was taken from it.

| Stage | Time |
| --- | ---: |
| Preflight | 23.7 s |
| Scoring | 37.2 s |
| Analysis | 7.5 s |

The wall clock was 76.9 s, consistent with the stages.

There are no scientific protocol deviations. The sealed `repair-log.json` records the interruption (R0) and three smoke-only repairs:

- **R1.** The first smoke launch stopped because the seal scripts did not yet exist.
- **R2.** The smoke label suffixes were mismatched across seed groups.
- **R3.** E0048's cross-fit helper assumed 64 graphs and failed on the 4-graph smoke cohort. It was replaced by generic helpers, which runtime asserts showed equal to E0048's on the full cohort.

All failed launch directories are preserved.

## Archive

The coordinator re-verified `E0049/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `3c4ea10d4709e521e47f8cbb1adb0b1690581e9f0c0d4577e777eff769088bf8`, and it covers 276 artifacts totalling 5,927,631 bytes, all verified.

| Source | SHA-256 |
| --- | --- |
| `beam.py` | `f8df1b65fc3009584d30cb1d1a01af14f0c6008d52c4795e42ff90349c75bcb7` |
| `run_experiment.py` | `34980cb0778557dc97ad717458367651c929e052f5c706af97ed469fb00bbf76` |
| `launch.py` | `d7dc050f2a4624a2ce75b0d384402e029ee9a4464054ec7ab3055b77993a972c` |
| `seal.py` | `43d856b1d4c966d4255c5d3aece4904ceb1cc249375d7b4a6645fba5d0922269` |
| `verify_seal.py` | `7daf26e6feb04b44626faea3af3a8afb8360724589ce8b29170d5f1c9760499d` |
