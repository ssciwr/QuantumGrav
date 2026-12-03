# E0022 result: further standard continuation from the E0021 candidate

**Decision: valid non-improvement, cleared by batch-05 review.** The candidate gained +0.0049031 mean development F1 over E0019. Both seeds favored it and the interval excludes zero, but the gain falls 0.0000969 short of the 0.005 threshold. The block added only +0.0003354 over its E0021 start, with seed 7 negative and the interval spanning zero. The standard-continuation trajectory has plateaued. E0019 remains incumbent. The consecutive valid non-improvement count rises to 3.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `bf3e90f7…2d78`) at launch HEAD `1a3b03f`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:** copied from E0021 with the planned changes only.
  - `run_experiment.py` `58a554150785f74b6304feb1603966f6868bec20d1951fbf53b55b75e15a44aa`
  - `run_attempt.sh` `e6fcea4eefb5b53fa22559c76be24b40d55043fb692ddf61fa63e1a107baa04e`
  - `seal.py` `ee9e7d2aa397de23ef3347b6844e2f25bfc2dcabf926a6e8014e606629886bdd`
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0022/attempt-01/`. Its `artifact-manifest.json` has SHA-256 `bb6549954342852d3654e052ebd4924df6c1efb4b21ccb445e36c536cdf3796a`. It lists 47 artifacts (4,675,374 bytes), all read back. The fit and scoring run took 46.3 s.
- **Preflight:** passed before fitting.
  - Mount, device, capacity and write/fsync/read-back probe.
  - Manifest and checkpoint digests. The E0021 epochs read from the checkpoints are 48 and 59.
  - Locked F1 replay of E0019 and the E0021 candidate, with absolute error 0.0.
  - Epoch-zero vector and scalar diagnostic, with maximum error 0.0.
  - Encoder perturbation and restore.
  - An earlier preflight failed before any fitting. A global ID replacement had changed the expected E0021 manifest ID. Its log is preserved as `failed-preflight-1/run.log` and is listed in the manifest.

## Development results

Each cell gives selected epoch / threshold → development F1.

| Seed | Candidate | E0021 candidate | E0019 |
| --- | --- | --- | --- |
| 7 | 37 / 0.53 → 0.8621796 | 48 / 0.58 → 0.8627260 | 60 / 0.60 → 0.8562337 |
| 17 | 56 / 0.54 → 0.8527497 | 59 / 0.57 → 0.8515326 | 51 / 0.57 → 0.8488895 |
| Mean | 0.8574647 | 0.8571293 | 0.8525616 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| Candidate − E0019 (primary) | +0.0049031 | +0.0059459 | +0.0038603 | [0.0019444, 0.0079086] |
| Candidate − E0021 candidate | +0.0003354 | −0.0005464 | +0.0012171 | [−0.0017544, 0.0024133] |
| E0021 candidate − E0019 | +0.0045677 | +0.0064923 | +0.0026432 | [0.0022849, 0.0069307] |
| Candidate matched − shuffled | +0.7266868 | +0.7309190 | +0.7224546 | [0.7173296, 0.7360346] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the two seed differences within each graph.
- **Updates:** each seed executed 720 updates, and the trace equals the E0021 candidate's update order.
  - Since the E0021 candidate, the selected checkpoints retained 444 updates (seed 7) and 672 (seed 17).
  - Since E0019 they retained 1,608 and 2,052, of 2,160 planned.
- **Checks:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches. The selected-state diagnostics, strict reload, sequential likelihood and target-substitution checks passed. The E0021 − E0019 contrast reproduces E0021 exactly.

## Deviations

- E0021's deviations are inherited: reimplemented E0019 closures and no separate `verify_cached` run.
- The seal's 30-minute clock started before preflight, which makes it conservative.

## Batch-05 review annotations

[Batch 05](../../reviews/batch-05.md) cleared this record. The runner hard-coded `target_substitution_predictions_unchanged`, which reflects rollout replay determinism only. The free rollout is target-free by static trace.
