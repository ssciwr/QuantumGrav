# E0040 budget-only control: E0033's pool at E0038's update budget

**Decision: valid non-improvement.** E0033's 3,072-graph pool trained for 34,560 updates reached mean development free ordered cover-link F1 0.9017377. That is −0.0011642 against E0038 raw, 95% interval [−0.0038357, 0.0015726]. Both seeds trail E0038. E0038 remains the incumbent, and the count of consecutive valid non-improvements rises from one to two. This record closes batch 08.

| Seed | E0033 raw | E0040 raw (look / cutoff) | E0040 EMA (look / cutoff) | E0038 raw |
| --- | ---: | --- | --- | ---: |
| 7 | 0.8941284 | 0.89941 (1,432 / 0.50) | 0.89962 (1,439 / 0.54) | 0.9002168 |
| 17 | 0.8956108 | 0.90407 (1,435 / 0.50) | 0.90564 (1,435 / 0.56) | 0.9055872 |

Looks are 24 updates apart, as in E0038.

## Attribution of E0038's gain

E0038 gained +0.0080 over E0033. Most of that gain comes from the doubled update budget, not from the doubled pool.

| Contrast (descriptive) | Mean | 95% interval | Seed 7 | Seed 17 |
| --- | ---: | --- | ---: | ---: |
| Budget effect: E0040 raw − E0033 raw (3,072 graphs, 34,560 vs 17,280 updates) | +0.006868 | [0.004392, 0.009241] | +0.005280 | +0.008456 |
| Pool effect: E0038 raw − E0040 raw (34,560 updates, 6,144 vs 3,072 graphs) | +0.001164 | [−0.001573, 0.003836] | +0.000808 | +0.001520 |

The budget effect holds under cutoff cross-fitting:
- split-half: +0.007180 [0.004956, 0.009343];
- leave-one-out: +0.007459 [0.004969, 0.009888].

The pool effect is positive in both seeds, but the interval includes zero. On development NLL the larger pool is better in both seeds.

| Seed | E0040 minimum raw NLL | E0038 minimum raw NLL | E0040 median, looks 1,320–1,440 | E0038 median, looks 1,320–1,440 |
| --- | ---: | ---: | ---: | ---: |
| 7 | 69.407 | 68.292 | 71.438 | 70.095 |
| 17 | 68.394 | 66.858 | 69.988 | 68.218 |

**Correction to the earlier expectation.** The ledger planned no further budget-only extensions, and the E0038 plan called E0033's budget series flat. No budget series had been run on the 3,072-graph pool. On that pool the extra updates gave a large F1 gain.

**Reading with E0037 and E0039.** At a fixed budget a larger pool mainly improved likelihood. Its F1 effect was +0.0006099 at 17,280 updates (E0037) and +0.0011642 at 34,560 updates (here), both unresolved. Doubling the budget from 17,280 to 34,560 updates gained +0.0068681 on the 3,072-graph pool and +0.0074225 on the 6,144-graph pool. E0039 doubled pool and budget together again, to 69,120 updates, and gained only +0.0012802 [−0.0022711, 0.0047763]. The next budget doubling is therefore likely to be worth much less than the first.

**Selection and E0038's status.** Selected looks remain late (1,432 and 1,435 of 1,440), so the 34,560-update runs may not have converged. E0038's promotion stands under the standard rule against E0033. Its gain should be read as mainly a budget gain.

## Other contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0038 raw | −0.000272 | [−0.002843, 0.002500] |
| EMA − own raw | +0.000892 | [−0.000984, 0.002734] |
| Raw matched − shuffled | +0.7696 | [0.7613, 0.7780] |
| Primary, split-half cutoff cross-fit | +0.000101 | [−0.002514, 0.002696] |
| Primary, leave-one-out cutoffs | −0.001164 | [−0.003836, 0.001573] |

Leave-one-out calibration picked the full-sample cutoff for every held-out graph in both arms. Its result therefore equals the primary contrast.

## Checks

All gates passed:
- **Prefix equivalence with E0033.** Over 24 updates per seed, batches, sources, state hashes and raw/EMA NLL all matched E0033 exactly.
- **Trace.** The first 17,280 batches and sources equal E0033's archived trace.
- **Schedule.** The run made 360 passes over all 3,072 rows. Each graph received 180 presentations in each orientation.
- **Optimizer.** 34,560 Adam steps on every parameter, with one group, zero weight decay and a constant rate of 0.001.
- **Frozen decoder.** It stayed bitwise frozen.
- **Validation under perturbation.** Cached and uncached validation agreed while perturbed.
- **Replay.** The E0033 raw and E0038 raw per-graph grids replayed exactly.
- **Scoring.** Callback equivalence, free target substitution and cover validity all passed.
- **Test fold.** The pilot test payloads stayed unused.

## Run

The [plan](plan.md) was pushed at launch commit `b27ad42`, SHA-256 `ad3c47e132dcccb3bacf3fd8dba41f1ce8f345860b56a0937d5043320f79ab50`. A fresh Claude Sonnet 5.5 worker at low effort ran it in 986.5 s:

| Stage | Time |
| --- | ---: |
| Preflight | 50 s |
| Parallel fits | 744 s |
| Scoring | 44 s |

There were no failed launches. The worker changed the code only as needed: it removed the second data directory, replayed two locked arms in the pool gate, and renamed outputs.

The coordinator re-verified `E0040/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `85130edb6a23b58f8125d3eb34a5099f7f13a9e267685c605b009408d1c59f72`, and it covers 126 artifacts totalling 35,547,599 bytes, every one checked.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `6e65a3702c4d92dd61913f9a5d56541de154956e2255a2b2d82ba47cdfc08b8b` |
| `launch.py` | `c49973eda3efb3b4cc2b368dd9d6b2536fb1f0f467b39f9bc3c57be35b317398` |
| `seal.py` | `a9e2f5d261ee4e21d6db1fe27b5c9b0f724f953fecb2d18a11596384512c14b5` |
| `verify_seal.py` | `3b9fbc2192f5040c9e10ecb175f0d29e946505551c6815bd20c0b121f6368e5b` |
