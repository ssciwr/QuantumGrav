# E0026 cosine learning-rate annealing over the E0025 budget

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0026/`. The coordinator owns Git and the ledger. This is the first priority of [batch 05](../../reviews/batch-05.md).

## Question and the single change

E0025's uninterrupted 180-epoch fit from E0023 at a constant Adam rate of 1e-3 was still descending at epoch 180. Its EMA selection tied raw selection. Does an explicit annealing schedule over the same budget improve the incumbent?

**Candidate.** Repeat E0025's fit exactly:

- the same E0023 start states and seeds;
- `e0002.EPOCHS = 180`, with 2,160 updates in one uninterrupted fit;
- the same order generator, batch size, loss, clip and EMA tracking.

The only change is the Adam learning rate at update `t` (0-based):

`lr_t = 1e-3 · 0.5 · (1 + cos(π · t / 2160))`

The first update uses 1e-3 and the rate approaches 0 at the end. Implement this without editing E0002's file. Inside the E0026 runner, replace the `torch.optim.Adam` that the imported E0002 module resolves with a subclass. Before each `step()`, the subclass sets every param group's `lr` from its own update count. Assert that the count reaches exactly 2,160.

**Selections.**

- **Primary candidate:** the earliest minimum of raw development NLL over epochs 0–180.
- **Secondary:** the earliest minimum of EMA development NLL, with decay 0.99 and E0025's lazy update and swap.
- Calibrate each on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold.

**Equal-budget controls.** These are E0025's archived arms from the same start, orders and budget. Never refit them.

- the **E0025 raw arm** (epochs 173 and 165);
- the E0025 EMA candidate.

**Identity with E0025 (stop before scoring if any check fails):**

1. The full 2,160-entry batch trace equals E0025's `actual_update_trace.json`.
2. The epoch-0 raw state equals the E0023 start state.
3. After the first optimizer step, the parameters equal those E0025 would produce. The worker checks this by rerunning that single first update in preflight, once at a constant 1e-3 and once with the schedule. The two must be `torch.equal`.

**Contrasts.**

- **Primary:** raw candidate − E0023, under the standard rule.
- **Secondary:**
  - raw candidate − E0025 raw, which isolates the schedule;
  - EMA secondary − E0025 EMA;
  - raw candidate − E0025 EMA.
- Matched − shuffled for the primary candidate.

## Review-driven runner fixes

These follow from batch 05 and must be in the E0026 runner.

1. **Altered-target scoring.** Restore E0019's assertion, as in E0019/run_experiment.py around lines 364–366. Rescore each saved free cover against altered development targets, and assert that F1 changes while the prediction itself stays identical. Report it as `target_substitution_rescore_changes_f1`. Remove the hard-coded `target_substitution_predictions_unchanged: True`.
2. **Frozen tensors.** Assert that every loaded or selected state's non-trainable tensors (`base.*`, `latent`, buffers) are `torch.equal` to those of the model that built the likelihood caches.
3. **Correct ID.** `summary.json` and the manifest must both say E0026.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0023 incumbent and start:**
  - `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.
  - `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee`, locked 0.56 / 0.8632742138579488.
  - `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`, locked 0.56 / 0.8544828649610281.
- **E0025 controls:**
  - `E0025/attempt-01/artifact-manifest.json` `5c60e7a5f0dd5f7a2495f636c5812c8a94c842ce9d345a7640a730dd2a82c68c`.
  - Raw `7/raw/checkpoint.pt` `11bbde9d6df9cc5bf2855a91eccea43340e4fc1c9744898d7b9704aebab78517`, epoch 173, locked 0.53 / 0.8674639714881778.
  - Raw `17/raw/checkpoint.pt` `f54bde9c8b7f93570ff484a087421eb38443eee99bdddf6148e01cee84e444a3`, epoch 165, locked 0.51 / 0.8584504285827279.
  - EMA `7/candidate/checkpoint.pt` `cc65abbd5804987d09b82599546ac137715985a5b3fecc7c0984892d9514fab7`, locked 0.61 / 0.8685897.
  - EMA `17/candidate/checkpoint.pt` `6f1ea1b9a02f21412e5710ad3bd1206ba34cc179551c203981894dd0b575a7ac`, locked 0.57 / 0.8572499. Take full-precision values from E0025's `summary.json`.
  - Traces `7/candidate/actual_update_trace.json` `a451ad20576730e0e74dda9ecaa7976eca4487d4030ed67b7e1f5c8dad7d2772` and `17/candidate/actual_update_trace.json` `2196efa48737751398ca98a51fbc5236cd927a9031d21b12ad60a34f246d4b69`.
- **Frozen sources:**
  - E0025's runner `c54bdff34a1d800895ecade3e6cfe6c590f621b8ed1b5459abfe269819b3308e` is the code base to copy.
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.**
   - Copy E0025's `run_experiment.py`, `run_attempt.sh` and `seal.py`. Change only the IDs and paths, the schedule, the references, the arm roles and the review fixes above.
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0026/attempt-01/`. Name the probe file for E0026. Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight, then proceed autonomously on success.**
   - Replay E0023 and both E0025 arms at their locked thresholds to 1e-6.
   - Check the frozen tensors.
   - Run the epoch-zero raw and EMA diagnostics, the swap checks, the encoder perturbation and restore, and the first-update schedule identity check.
3. **Fit.** Run one 180-epoch fit per seed with deterministic CPU and one thread.
   - Before scoring, save the trace, the per-update learning rates, the raw and EMA curves, the fit time, both selected checkpoints and the identity results.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0025's protocol, with the review fixes, for the raw candidate, the EMA secondary, E0023 and both E0025 arms.
   - Report the contrasts above with per-graph seed averaging and a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0023.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches.
   - Seal `artifact-manifest.json` with ID E0026 and read back every artifact.
   - Report as E0025 did, plus the schedule check, the review-fix assertions and where each curve reaches its minimum.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
