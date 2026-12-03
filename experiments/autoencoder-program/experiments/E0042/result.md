# E0042 third zero-initialized neighbor-residual pass on E0038's recipe

**Decision: not promoted.** A third zero-initialized neighbor-residual pass, trained on E0038's recipe, raised mean development free ordered cover-link F1 from 0.9029020 to 0.9048880.

- The paired gain was **+0.001986**, with a 95% interval of [−0.001063, 0.005121].
- Both seeds gained: +0.001049 for seed 7 and +0.002923 for seed 17.
- E0038 remains the incumbent. This valid result raises the count of consecutive valid non-improvements from three to four.

| Seed | E0038 raw F1 | E0042 raw F1 | Raw gain | Raw look / cutoff | EMA F1 / look / cutoff |
| --- | ---: | ---: | ---: | --- | --- |
| 7 | 0.9002168 | 0.901266 | +0.001049 | 1,280 / 0.59 | 0.903156 / 1,423 / 0.58 |
| 17 | 0.9055872 | 0.908510 | +0.002923 | 1,409 / 0.58 | 0.910804 / 1,434 / 0.57 |

The EMA secondary is stronger than the primary. EMA − E0038 raw was +0.004078 [0.001034, 0.007096], positive in both seeds. EMA − own raw was +0.002092 [0.000410, 0.003787]. Under split-half cutoff cross-fitting, EMA − E0038 raw reached +0.005658 [0.002721, 0.008556]. The registered primary is the raw arm, and the EMA secondaries stay descriptive, so they do not qualify the record. They suggest the third pass carries a real but small gain that EMA averaging makes visible.

**Development NLL.** The third pass lowered raw development NLL by 0.6–2.0 nats in the median over looks 600–720 and by about 1.2 nats over looks 1,320–1,440. The free-F1 gain was much smaller.

| Seed | Raw NLL median, looks 1,320–1,440: E0042 / E0038 | Raw NLL minimum: E0042 / E0038 |
| --- | --- | --- |
| 7 | 68.855 / 70.095 | 67.059 / 68.292 |
| 17 | 66.969 / 68.218 | 65.355 / 66.858 |

**F1 curve.** The descriptive F1 curve was measured at E0038's locked cutoffs and never used for selection. It rose through looks 1,300–1,430, peaking at 0.90286 (seed 7 raw) and 0.91144 (seed 17 EMA), and flattened or dipped slightly by look 1,440.

**Third-pass norm.** The Frobenius norm of the third-pass matrix grew steadily and was still rising at the end of the run: 3.23 for seed 7 and 3.40 for seed 17.

**Ablation.** Zeroing the trained third pass at the selected states collapsed F1 to 0.12–0.30, with all covers still valid. The restore was verified exactly. The trained network has co-adapted to the pass. The ablation does not measure the pass's marginal contribution, which is given by the contrasts above.

## Checks

All gates passed:

- **Start identity.** Look-0 raw and EMA NLL equal E0038's exactly, and the development encoder output is bitwise equal to the two-pass encoder's.
- **Optimizer.**
  - A single Adam group holds every E0038 parameter plus the 512-parameter `neighbor_residual_third`, which is zero at start and receives a finite, nonzero first gradient.
  - Every parameter took 34,560 Adam steps, including the new one.
- **Training schedule.**
  - The full 34,560-batch trace and sources equal E0038's.
  - Each graph had 90 presentations per orientation.
- **Inherited checks.**
  - Perturb-and-restore covers the new parameter.
  - The decoder stayed bitwise frozen.
  - The E0038 grids replayed exactly.
  - Callback equivalence, free target substitution and cover validity passed.
- **Test data.** The pilot test payloads stayed unused.

## Contrasts

| Contrast | Mean | 95% interval |
| --- | ---: | --- |
| Raw matched − shuffled | +0.77471 | [0.7674, 0.7822] |
| Raw − E0038 raw, split-half cutoff cross-fit | +0.002213 | [−0.000572, 0.004962] |
| Raw − E0038 raw, leave-one-out cutoffs | +0.000955 | [−0.002025, 0.004049] |
| EMA − E0038 raw, leave-one-out cutoffs | +0.003563 | [0.000543, 0.006527] |

## Run and deviations

The [plan](plan.md) was pushed at launch commit `0b71867`, SHA-256 `b5a3ca985bc5ad4640959d42e637144a176b2e5a5ce7777c4f2f15e707d57f52`. A fresh Claude Sonnet 5.5 worker at low effort ran it.

| Stage | Duration |
| --- | ---: |
| Preflight | 86 s |
| Parallel fits | about 753 s per seed |
| Scoring with the ablation | about 50 s per run (50.3 s, then 50.9 s for the relabelled rerun); the run clock ended at 1,093 s |

The sealed `deviations.json` and `repair-log.json` record two repairs:

1. **The first fit launch failed at look 0, before any update.** The descriptive F1-curve scorer built a two-pass model and rejected the third-pass state key. The repair changed one token and touched no training, selection or scoring logic. The fit was then rerun fresh.
2. **The first scoring run was relabelled.** Its summary carried an `experiment_id` of E0041 left over from the copied runner, and the sealer refused it. Two string literals were fixed, and scoring was rerun from the same fitted checkpoints. The superseded outputs are preserved in `score-01-superseded/`.

The three runner versions are recorded: preflight `feff1872…`, fit `af6e9128…`, and scoring and seal `f4f59f2d…`.

## Archive

The coordinator re-verified `E0042/attempt-01/artifact-manifest.json` under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`. Its SHA-256 is `d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169`, and it covers 155 artifacts totalling 36,092,577 bytes, all verified.

| Source | SHA-256 |
| --- | --- |
| `run_experiment.py` (final) | `f4f59f2d3a9ec220b9efe7e72a20bba3459856e077555f933cfe77489508313a` |
| `launch.py` | `0ff9f1eeeae7c362d10ca3997b00dd7079dca23b2dca0383b37c6777f23a0fb1` |
| `seal.py` | `7b7de9e0a73a60a4ec5bf33935c91bb4a9973d866ba2b733505cc6e2086af2ef` |
| `verify_seal.py` | `2306c60773f7fbde6f8990de4867034545aa615af7b0ff0539ae0047b4233ac2` |
