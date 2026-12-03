# E0039 4× training pool at matched per-graph exposure

**Decision: not promoted.** A 12,288-graph pool trained for 69,120 updates, with 90 presentations per graph in each orientation, changed mean development free ordered cover-link F1 from 0.9029020 to 0.9041822.

- The paired gain was **+0.0012802**, 95% interval [−0.0022711, 0.0047763].
- Both seeds were positive: +0.0020267 for seed 7 and +0.0005336 for seed 17.
- The gain is below the 0.005 margin, and the interval includes zero.
- E0038 remains the incumbent. This valid result raises the count of consecutive valid non-improvements from zero to one.

| Seed | E0038 raw F1 | E0039 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9002168 | 0.9022435 | +0.0020267 | 1,415 / 0.63 | 0.9041258 / 1,422 / 0.53 |
| 17 | 0.9055872 | 0.9061209 | +0.0005336 | 1,365 / 0.53 | 0.9076517 / 1,440 / 0.54 |

E0039's looks are 48 updates apart, E0038's 24.

Development NLL kept falling with scale, but F1 did not follow. Median raw development NLL over looks 1,320–1,440 fell from 70.10 to 66.33 (seed 7) and from 68.22 to 66.46 (seed 17). The minimum raw development NLL was 64.59 and 64.73. The F1 gain from doubling the pool and the update budget together again was small and not resolved. E0040 later put the pool's share at 34,560 updates at an unresolved +0.0011642, so this record mainly bounds the 34,560 to 69,120 budget step. This is the second time likelihood and F1 have diverged at a larger pool, after E0037.

## Data

`data/train-extra-03/` holds 6,144 new 64-atom sprinklings, seeds 105761–111904. The unchanged E0033 generator produced them on 6 threads, with Julia 1.13.4 and the clean local CausalSets.jl at `67c21ae`. All data checks passed:

- **Thread invariance.** The first 64 samples are byte-identical whether generated on one thread or six.
- **Validity.** All 6,144 graphs are valid ordered covers.
- **Disjointness.** Fingerprints showed no collision with:
  - another new graph;
  - the 6,144-graph E0038 pool or its duals;
  - the development graphs;
  - the new duals.

  There were no self-duals.
- **Distribution.** Two-sample KS p-values against the pilot training graphs:

  | Statistic | KS p-value |
  | --- | ---: |
  | Cover links | 0.6374 |
  | Maximum in-degree | 0.8231 |
  | Maximum out-degree | 0.4479 |
  | Longest chain | 1.0 |

## Checks

All gates passed.

- **Pool-size equivalence with E0038.** With the pool restricted to E0038's 6,144 rows, 24 updates per seed reproduced E0038's archive exactly: traces, state hashes, and raw and EMA NLL at looks 0–1.
- **Schedule.**
  - Every pass was a permutation of 0–12,287.
  - Each graph had 90 original and 90 dual presentations.
- **Optimizer.** 69,120 Adam steps on every parameter, with one group, no weight decay and a constant rate of 0.001.
- **Inherited checks.**
  - The decoder stayed bitwise frozen.
  - Cached and uncached validation vectors agreed under perturbation.
  - The locked references replayed. The E0038 raw grids and rows replayed exactly.
  - Callback equivalence, free target substitution and cover validity passed.
- **Test data.** The pilot test payloads stayed unused.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0038 raw | +0.0029868 | [−0.0008423, 0.0068498] |
| EMA − own raw | +0.0017066 | [−0.0000322, 0.0034413] |
| Raw matched − shuffled | +0.7713684 | [0.7630041, 0.7800279] |
| Raw − E0038 raw, split-half cutoff cross-fit | +0.0024427 | [−0.0009019, 0.0057705] |
| EMA − E0038 raw, split-half cutoff cross-fit | +0.0041053 | [0.0005477, 0.0076497] |
| Raw − E0038 raw, leave-one-out cutoffs | +0.0011198 | [−0.0024368, 0.0046325] |
| EMA − E0038 raw, leave-one-out cutoffs | +0.0017192 | [−0.0021524, 0.0055609] |

## Run

- **Plan.** [plan.md](plan.md), pushed at launch commit `672966e`, SHA-256 `1ee49f2f9b6c76c249e682c5ea5f5c942ac0b5801db4fe70034b1cf450a57237`.
- **Worker.** A fresh Claude Sonnet 5.5 worker at low effort ran the plan.
- **Stage times.**

  | Stage | Time |
  | --- | ---: |
  | Generation | 59 s |
  | Data checks | 11 s |
  | Preflight | 159 s |
  | Parallel fits | 1,544 s (about 1,435 s per seed) |
  | Scoring | 68 s |

  The run clock read 1,867 s, which is consistent with these stage times.
- **Failed launches.** None.
- **Implementation changes.** The worker changed only what the larger pool required:
  - preflight validates every 24 updates and the fit every 48;
  - E0038 raw replaced the E0033 and E0037 scoring arms;
  - the new data directory was added;
  - output directories are created up front.

  The sealer's stdout stayed outside the manifested set.

## Archive

The coordinator re-verified every size and digest in both manifests. Paths are relative to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

| Archive or source | SHA-256 |
| --- | --- |
| `data/train-extra-03/artifact-manifest.json` (`links.bin` 8,898,332 bytes) | `0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725` |
| `E0039/attempt-01/artifact-manifest.json` (175 artifacts, 65,745,402 bytes) | `15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db` |
| `generate.jl` | `d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3` |
| `check_data.py` | `fabdbd7c9d49a4c8d057a593a3141d294f1cbcaaf1aae711fc64eae5ccbe4892` |
| `pipeline.sh` | `c868c626bb603778d23d2e6fbd7499fbe1248fc8571a1ace6bd675354e316c1f` |
| `run_experiment.py` | `66f95a0b330955e66c39b87b05ac4b190d1f1c18c0dca18855eb752bff2699a0` |
| `launch.py` | `52edf3cc8e4bfcb804c6a26f9866c416f85e91527eed090eb843f2ff8f118e10` |
| `seal.py` | `3d2236b29b6fa65f8443d96d3e93e254ede3851850728037add65065d79344b0` |
| `verify_seal.py` | `2d1eefd74c78613061133fa8dc50ce6912629f3041e0ef2a33f8c9857dceb362` |

Any future C0002 cohort must be checked for overlap with train-extra-03 and its duals.
