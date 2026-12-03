# E0036 interleaved original/dual presentation at a fixed update budget

**Decision: not promoted.** Mixing the two orientations inside every batch left mean development free ordered cover-link F1 unchanged: 0.8948696 for E0033, 0.8944754 for the candidate.

- The paired gain was **−0.0003942**, 95% interval [−0.0027296, 0.0018478].
- The seeds disagree: −0.0019554 for seed 7, +0.0011671 for seed 17.
- E0033 remains the incumbent.
- This valid null raises the count of consecutive valid non-improvements from two to three.

| Seed | E0033 raw F1 | E0036 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.8941284 | 0.892173 | −0.001955 | 1,434 / 0.55 | 0.895537 / 1,427 / 0.56 |
| 17 | 0.8956108 | 0.896778 | +0.001167 | 1,419 / 0.59 | 0.896363 / 1,437 / 0.51 |

## Run

**Assignment.** The fixed assignment `A` comes from `default_rng(20261206)` and holds 1,536 rows, 182 of them pilot rows. On even passes its rows were presented as duals and the complement as originals. On odd passes the roles reversed. Every graph received 90 presentations in each orientation.

**Unchanged from E0033.** Everything else matched E0033, which the run checked:
- batch-index trace and update count (17,280);
- one Adam group with constant rate 0.001 and no weight decay;
- final step count 17,280 for all 15 initialized parameters;
- frozen decoder, development recipients and the 1,441 selection looks.

**Gates.** All passed:
- The null-assignment path reproduced E0033 exactly over 24 updates per seed: batches, sources, state hashes, and raw and EMA NLL at looks 0–2.
- Cached and uncached validation vectors agreed exactly while perturbed.
- Both E0033 raw states replayed at their locked cutoffs with per-graph grids equal to the archive.
- Callback equivalence, free target substitution and cover validity passed.
- The pilot test payloads stayed unused.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| EMA − E0033 raw | +0.001081 | [−0.000610, 0.002759] |
| EMA − own raw | +0.001475 | [−0.000051, 0.003064] |
| Raw matched − shuffled | +0.762685 | [0.754005, 0.771422] |

Two threshold diagnostics, both with the selected checkpoints held fixed, also gave nulls for the primary contrast:

| Method | Raw − E0033 raw |
| --- | ---: |
| Split-half cutoff cross-fit | +0.0000950 [−0.002070, 0.002205] |
| Leave-one-out | −0.000845 [−0.003008, 0.001296] |

## Development NLL

Median raw development NLL was equal or slightly worse than E0033's. Each cell gives E0036 vs E0033.

| Seed | Looks 600–720 | Looks 1,320–1,440 |
| --- | --- | --- |
| 7 | 81.4420 vs 81.4432 | 76.5212 vs 76.4441 |
| 17 | 83.5895 vs 83.0101 | 75.2241 vs 75.1219 |

The 96-update orientation blocks of E0033 therefore carry no measurable cost relative to within-batch mixing.

## Interpretations and deviations

1. **Null-assignment gate.** The worker read the null-assignment gate as "no row reversed relative to E0033". A literally empty `A` under the stated rule would make even passes all-original, which is not E0033.
2. **First-difference gate.** The plan ties the first-difference gate to the first batch containing a row of `A`. The reversed rows on pass 1 are the complement rows. Both first indices were update 1 for both seeds, so the two readings agree.
3. **Per-update hash comparison.** E0033 archives state hashes only at looks. The per-update hash comparison therefore used the null path, which equals E0033 at looks 0–2.
4. **Assignment balance check.** The 90/90 balance gate in preflight checked seed 7's trace. Seed 17's balance was checked in the fit identity checks.
5. **Sealer.** The sealer's copied `qualifies is False` assertion was removed so it could seal any outcome. Its stdout went to `seal-stdout.txt` in the repository folder, outside the manifested set.

## Archive

The plan was pushed at launch commit `6099feb`, SHA-256 `0b24568ceb5aca5ae8cbf4c4f575e69c66356126baa745fe93de03a7a49fb1c1`. A fresh Claude Sonnet 5.5 worker at low effort ran it. The two parallel fits took 388 s each, and the total runtime was 525.7 s.

`E0036/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/` has SHA-256 `ebfd4199046285534574594104c91a771f4df672847ade4402ff6ba50578c931`. It covers 118 artifacts totalling 19,809,143 bytes. The coordinator re-verified every size and digest.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` | `2ac81b74a2d7754835ba0073ad77003e92f8f06ecc0051e255640afa2819453d` |
| `launch.py` | `09dc8126eaa254f71e276d265822bcb14da719e62fbe7c691fee408b4bb2ab0c` |
| `seal.py` | `1c2be20e57fa8b86f4e3d53ea0c4c5f3203b1efc55ab2abf095ff86f8ab85983` |
| `verify_seal.py` | `c546decae344f568405fbbce1f1d18cd8c6df233b5c6b318a0611f3f7007934f` |
