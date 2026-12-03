# E0023 result: weight averaging over the E0022 continuation

**Decision: promoted, cleared by batch-05 review. EMA attribution not established.** The EMA candidate gained +0.0063169 mean development F1 over E0019, with interval [0.0035725, 0.0090202]. Both seeds favored it and every check passed, which meets the standard rule. E0023 becomes the incumbent at 0.8588785 and the consecutive valid non-improvement count resets to 0.

The gain is cumulative over three blocks since E0019: the E0020 control, E0021 and E0022 blocks, with averaging over the third. On the identical trajectory, the averaging alone added +0.0014139 over E0022's raw selection, and its interval [−0.0002408, 0.0030442] spans zero. This matches the E0016/E0019 precedent of cumulative promotion with uncertain attribution of the final step.

## Run

- **Handoff:** [plan.md](plan.md) (SHA-256 `9204f4eb…0f1`) at launch HEAD `e3b7ed1`. The worker was a fresh Claude Sonnet 5.5 at low effort.
- **Sources:**
  - `run_experiment.py` `97b0f727ccac38751ec1e33863ac8a8fcf5b8b2d851e7644fcb91d6fc258bcca`, byte-identical to the archived `launch-run_experiment.py`.
  - `run_attempt.sh` `3336dcb4d7b97f81070666e59dc4cb3b3285b19d196d28d0f34539aa9b7023e5`.
  - `seal.py` `d8109617c40d0050f13500e6da351196690d63f7481b198fbfecd6b1c4690c5e`.
- **Archive:** `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0023/attempt-01/`.
  - `artifact-manifest.json` SHA-256 `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`. It lists 50 artifacts (4,779,345 bytes), all read back.
  - Selected EMA checkpoints: `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee` and `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`.
  - The fit and scoring run took 44.8 s.
- **EMA:** decay 0.99 over the trainable encoder and scorer parameters.
  - It is updated after each optimizer step and applied lazily before the next train step or validation call.
  - It draws no random numbers and never feeds the optimizer.
  - Epoch-end validation swaps the EMA weights in place and restores the raw weights exactly.
  - Selection takes the earliest minimum of EMA development NLL, including epoch 0. Calibration and scoring use the selected EMA state.
- **Preflight:** passed.
  - Mount and write probe.
  - All digests, including E0022's checkpoints and traces.
  - E0019 and E0022 locked replays.
  - The EMA at epoch 0 equals the start state exactly, with a callback vector equal to the raw vector.
  - The swap restores exactly, and a perturbed EMA changes the evaluation.
  - Encoder perturbation and restore.
- **Raw-trajectory identity:** passed for both seeds.
  - The batch order equals E0022's trace.
  - The train-NLL learning-curve column equals E0022's string for string.
  - The raw state at E0022's selected epoch (37 and 56) equals E0022's checkpoint under `torch.equal` on every key.
  - E0022's trace stores only batch indices, so the loss check used the learning-curve column.

## Development results

Each cell gives selected epoch / threshold → F1.

| Seed | EMA candidate | E0022 candidate | E0019 |
| --- | --- | --- | --- |
| 7 | 60 / 0.56 → 0.8632742 | 37 / 0.53 → 0.8621796 | 60 / 0.60 → 0.8562337 |
| 17 | 59 / 0.56 → 0.8544829 | 56 / 0.54 → 0.8527497 | 51 / 0.57 → 0.8488895 |
| Mean | 0.8588785 | 0.8574647 | 0.8525616 |

| Contrast | Mean | Seed 7 | Seed 17 | 95% interval |
| --- | ---: | ---: | ---: | --- |
| EMA − E0019 (primary) | +0.0063169 | +0.0070405 | +0.0055934 | [0.0035725, 0.0090202] |
| EMA − E0022 (equal budget) | +0.0014139 | +0.0010946 | +0.0017331 | [−0.0002408, 0.0030442] |
| E0022 − E0019 | +0.0049031 | +0.0059459 | +0.0038603 | [0.0019444, 0.0079086] |
| EMA matched − shuffled | +0.7291229 | +0.7332415 | +0.7250044 | [0.7194985, 0.7385498] |

- **Bootstrap:** 10,000 resamples of the 64 graphs with seed 20261202, after averaging the seed differences within each graph.
- **Validity:** every arm had 64/64 valid ordered covers under matched and shuffled codes, with zero exact matches.
- **Selected-state checks:** strict reload, sequential likelihood, target-substitution invariance and the vector and scalar diagnostics passed on the selected EMA states.
- **Reproduction:** E0022 − E0019 reproduces E0022 exactly.
- **Boundary selection:** seed 7 selected the final epoch, so its EMA NLL was still improving at the end of the budget.

## Deviations

- The retained-update fields reuse E0022's epoch × 12 formula. For an averaged state this counts the updates executed before the selected epoch, not retained raw updates.
- The trace JSON omits E0022's extra `matches_E0021_candidate_order` key, so its digest differs from E0022's even though the batches are equal.
- E0021's deviations are inherited: reimplemented E0019 closures and no separate `verify_cached` run.

## Batch-05 review annotations

[Batch 05](../../reviews/batch-05.md) cleared this record. The runner hard-coded `target_substitution_predictions_unchanged`, which reflects rollout replay determinism only. The free rollout is target-free by static trace. The preflight field `epoch_zero_callback_max_abs_error` (6.2458 and 10.9640) was computed against the E0022 state and is mislabeled. The governing assertion against the start state passed. The three blocks since E0019 are the E0020 control, E0021 and E0022 blocks (2,160 updates), with averaging over the third. The promotion establishes a cumulative-budget gain selected through an EMA, not an averaging effect.
