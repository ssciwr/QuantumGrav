# E0033 larger fresh training pool at E0032's update budget

The larger-pool recipe with 3,072 training graphs raised mean development free ordered cover-link F1 from 0.8830036 to 0.8948696 at the same update budget. The paired gain was **0.0118660** (95% interval [0.0078030, 0.0159409]), with both seeds improving. The recipe changed batches, repeat exposure, and the length of each orientation block from 12 to 96 updates. [Batch 07](../../reviews/batch-07.md) upheld the promotion. E0033 reset the consecutive valid non-improvement count to zero.

| Seed | E0032 raw F1 | E0033 raw F1 | Gain | Selected look / cutoff | E0033 EMA F1 |
| --- | ---: | ---: | ---: | --- | ---: |
| 7 | 0.8850148 | 0.8941284 | 0.0091135 | 1,425 / 0.60 | 0.8956173 |
| 17 | 0.8809924 | 0.8956108 | 0.0146184 | 1,434 / 0.56 | 0.8952658 |

Both seeds started from E0023 and executed 17,280 updates with constant Adam 0.001, batch 32, the same loss and frozen decoder as E0032, and order-dual input on even passes. E0033 made 180 passes through the larger pool and evaluated 1,441 development looks, one every 12 updates including look zero. The raw states were selected by earliest minimum development eligible NLL, then the existing 99-cutoff rule. The 24-update equivalence check on the original pool matched E0032's traces, dual schedule, state hashes and raw/EMA NLL exactly. Selection, frozen tensors, code perturbation, and valid-cover checks passed. The four-process cutoff grids reproduced E0032's archived grids exactly.

The EMA secondary gain over E0032 raw was 0.0124379 [0.0084988, 0.0164517]. EMA minus raw was 0.0005719 [−0.0008533, 0.0020052]. Raw matched minus shuffled was 0.7636519 [0.7553480, 0.7721899]. Threshold-only cross-fitting on fixed selected states gave a raw gain of 0.0119292 [0.0077671, 0.0160858]. Leave-one-out cutoff calibration gave 0.0112751 [0.0072026, 0.0154655]. These diagnostics leave checkpoint selection on the reused development cohort. Fresh confirmation remains pending.

Median raw development NLL for E0032 → E0033 fell from 85.2513 → 81.4432 and 91.9066 → 83.0100 over looks 600–720, in seed order 7/17. Over looks 1,320–1,440 it fell from 83.3391 → 76.4441 and 86.4211 → 75.1219. The 99-cutoff benchmark measured 5.34 s sequential CPU, 1.85 s on the four-process CPU pool, 3.60 s stacked CPU, and 5.80 s on the first stacked MPS call (1.10 s on the second). All benchmark grids matched the sequential scores. The 100-update benchmark took 3.02 s on CPU and 14.93 s on MPS. All evidential runs used CPU.

The external training archive contains 2,688 new 64-atom sprinklings from Julia 1.13.4 and the clean local CausalSets.jl checkout at `67c21ae`. Seeds were 100001–102688. Thread invariance, ordered validity, exact overlap with pilot train/development and duals, and internal disjointness all passed. There were zero self-dual graphs. The first 64 edge lists matched the pilot generator byte for byte. Two-sample KS p-values against original training were 0.81645 (link count), 0.99279 (maximum in-degree), 0.50413 (maximum out-degree), and 0.94588 (longest chain). The pilot test payloads stayed unused.

The [plan](plan.md) was pushed at `a44453f` and the [Julia cache amendment](amendment.md) at `0ebddf9`. The latter keeps Julia's build-only cache on a space-free internal path and generated data on the external volume. Failed startup and preflight logs and earlier launch snapshots were preserved. The successful fit and scoring pipeline completed in 1,134.3 seconds. Sealing during the Codex handoff finished within the five-hour cap with no replacement fit or new data generation.

| Verified archive or checkpoint | SHA-256 |
| --- | --- |
| `data/train-extra-01/artifact-manifest.json` | `b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e` |
| `E0033/attempt-01/artifact-manifest.json` | `bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98` |
| `E0033/attempt-01/7/raw/checkpoint.pt` | `a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b` |
| `E0033/attempt-01/17/raw/checkpoint.pt` | `ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0` |

Paths are relative to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. The attempt seal lists 189 verified artifacts totaling 28,886,856 bytes, including provenance, launch snapshots, commands, update traces, raw and EMA trajectories, cutoff grids, per-graph rows and results.
