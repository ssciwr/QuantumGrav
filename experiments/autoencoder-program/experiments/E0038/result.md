# E0038 doubled pool with matched per-graph exposure

**Decision: promoted, pending the batch-08 review.** Training on the 6,144-graph pool for 34,560 updates (90 presentations per graph in each orientation) raised mean development free ordered cover-link F1 from 0.8948696 to 0.9029020.

- The paired gain over E0033 raw was **+0.0080324**, 95% interval [0.0051831, 0.0108713].
- Both seeds improved: +0.0060884 for seed 7 and +0.0099764 for seed 17.
- Every check passed.
- E0038 becomes the incumbent, and the count of consecutive valid non-improvements resets to zero.

| Seed | E0033 raw F1 | E0037 raw F1 | E0038 raw F1 | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8941284 | 0.8923647 | 0.9002168 | 1,428 / 0.60 | 0.901626 / 1,424 / 0.53 |
| 17 | 0.8956108 | 0.8985943 | 0.9055872 | 1,383 / 0.55 | 0.906973 / 1,432 / 0.52 |

E0038's looks are 24 updates apart, so look 1,428 is update 34,272.

**What the promotion covers.** The promotion is for the joint recipe: 6,144 graphs at E0033's per-graph exposure. The update budget doubled together with the pool, so this record does not separate the two factors.

E0037 used the same pool at half the budget and gained only +0.0006. E0038 gained +0.0074225 [0.0050380, 0.0098574] over it. E0038's first 17,280 updates are bitwise E0037's trajectory, so this contrast is a pure budget doubling on the 6,144-graph pool. Development NLL fell well below both comparators. Over looks 1,320–1,440, median raw development NLL was:

| Seed | E0038 | E0033 | E0037 |
| --- | ---: | ---: | ---: |
| 7 | 70.10 | 76.44 | 75.95 |
| 17 | 68.22 | 75.12 | 74.02 |

The selected looks again fall late in the run.

**Attribution (batch-08 review).** E0040 ran E0033's 3,072-graph pool for the same 34,560 updates. The budget step gained +0.0068681 [0.0043922, 0.0092406] on the 3,072-graph pool and +0.0074225 [0.0050380, 0.0098574] on the 6,144-graph pool. At 34,560 updates the pool contributed an unresolved +0.0011642 [−0.0015726, 0.0038357]. The promotion stands under the registered rule against E0033, but its gain is mainly a budget gain. The plan's statement that E0033's budget series was flat rested on no measurement with the 3,072-graph pool.

## Checks

All gates passed.

- **Prefix equivalence with E0037.**
  - The first 24 batches, the state hashes and the raw/EMA NLL at looks 0–1 equal E0037's at its looks 0 and 2.
  - The complete batch trace over updates 1–17,280 equals E0037's archived trace.
- **Schedule.**
  - Every one of the 180 passes covers all 6,144 rows once.
  - Each graph has 90 original and 90 dual presentations.
- **Optimizer.** 34,560 Adam steps on every parameter, with one group, zero weight decay and a constant rate of 0.001.
- **Decoder.** It stayed bitwise frozen.
- **Validation and replays.**
  - Cached and uncached validation agreed under perturbation.
  - The E0033 grids replayed equal to the archive, and the E0037 rows within 1e-6.
- **Scoring.** Callback equivalence, free target substitution, cyclic shuffle and cover validity all passed.
- **Test data.** The pilot test payloads stayed unused.
- **Independent recomputation.** The coordinator recomputed the primary contrast and its bootstrap interval from the sealed per-graph grids, and both matched exactly.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| **Raw − E0033 raw (primary)** | **+0.0080324** | **[0.0051831, 0.0108713]** |
| EMA − E0033 raw | +0.009430 | [0.006363, 0.012545] |
| EMA − own raw | +0.001398 | [−0.000328, 0.003095] |
| Raw − E0037 raw (descriptive) | +0.007422 | [0.005038, 0.009857] |
| Raw matched − shuffled | +0.771043 | [0.763008, 0.779197] |

The threshold-only diagnostics hold the selected checkpoints fixed:

| Contrast | Split-half cutoff cross-fit | Leave-one-out cutoffs |
| --- | --- | --- |
| Raw − E0033 raw | +0.007079 [0.003980, 0.010209] | +0.008623 [0.005624, 0.011626] |
| EMA − E0033 raw | +0.008912 [0.005837, 0.012036] | +0.009195 [0.005965, 0.012504] |

Both diagnostics keep the lower bound positive. Under split-half cross-fitting the mean falls to +0.007079, still above the 0.005 margin.

## Run and deviations

The [plan](plan.md) was pushed at launch commit `3caaf03`, SHA-256 `f997fb3fbdf20909a665ffa5cac2446924e76ad995e970906c073013d4e19fd0`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

**Timings.** The run's clock and the four stage durations are consistent: 1,016 s on the clock against 983 s summed.

| Stage | Duration |
| --- | ---: |
| Preflight | 94 s |
| Fits, in parallel | 806 s (seed 7: 744 s, seed 17: 741 s) |
| Scoring | 55 s |

**Deviations.**
1. **Failed first scoring launch.** It crashed after 29 s with a `FileNotFoundError`, because the runner never created the `E0037_raw` output folder. The fits and gates were untouched. The worker added the missing `mkdir` and reran scoring.
   - The failed log, launch record and runner copy are preserved in the attempt.
   - The final runner differs from the fit-time runner by that one line.
2. **Sealer change.** The sealer was changed to take the latest scoring launch record.
3. **Seal output.** The sealer's stdout went to a scratch path outside both the manifested set and the repository.
4. **Under-recorded repair.** The sealed `deviations.json` lists no repairs. The failed scoring launch and its one-line fix are preserved in `launch-records/score`, `launch-records/score-retry-02` and `failed-score-run_experiment.py`. The manifest's `runner_sha256` names the final runner.

## Archive

`E0038/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/` has SHA-256 `41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498`. It covers 141 artifacts totalling 36,192,849 bytes. The coordinator re-verified every size and digest.

Promoted checkpoints:

| Seed | Checkpoint | SHA-256 |
| --- | --- | --- |
| 7 | `E0038/attempt-01/7/raw/checkpoint.pt` | `cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8` |
| 17 | `E0038/attempt-01/17/raw/checkpoint.pt` | `7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481` |

EMA checkpoints:

| Seed | Checkpoint | SHA-256 |
| --- | --- | --- |
| 7 | `7/ema/checkpoint.pt` | `d80f044a5ed1985be2f0967acb0202a815be49de58940565cb9b3f5b3a1fb72f` |
| 17 | `17/ema/checkpoint.pt` | `37ef9c2caacece0328f4e3d1fbf9ff53598158f5f9b96d4776f43be6fa7f2812` |

Sources:

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `ecd4419c6ea8e98d00b53675db252dc514fe2dd0418babbbc33842103be50ae8` |
| `launch.py` | `c836113599ad0ca03df2bb0e16d6d3e2a911b5d64882b157e047c83889ee98a3` |
| `seal.py` | `28178c36a89fab86f7a04b4a1efd1e8b70b2a126e136bf2a4e970251f5fe200d` |
| `verify_seal.py` | `281a8f6fb7de178b6b45b2072b6c1c2304ae22ebccaa099d6e35255073e46aaf` |
