# E0027 extend the E0025 constant-rate trajectory to 360 epochs

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0027/`. The coordinator owns Git and the ledger. This is the second priority of [batch 05](../../reviews/batch-05.md).

## Question and the single change

E0025's uninterrupted constant-rate fit from E0023 gained +0.0031005 over its own 60-epoch truncation and was still descending at epoch 180. E0026 showed that annealing the same budget is worse. Does doubling the constant-rate budget improve the incumbent?

**The single change is the budget.** Rerun E0025's fit exactly:

- the same E0023 start states and seeds;
- one uninterrupted fit with no Adam reset;
- the same order generator, batch size, loss, clip, constant Adam rate of 1e-3 and EMA tracking (decay 0.99).

Set `e0002.EPOCHS = 360`, which gives 4,320 updates. Do not inject any learning-rate schedule.

**Selections** follow the batch-05 recommendation:

- **Primary candidate:** the earliest minimum of raw development NLL over epochs 0–360.
- **Secondary:** the earliest minimum of EMA development NLL.
- Calibrate each on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold.

**Nested identity with E0025 (stop before scoring if any check fails).** Epochs 0–180 must reproduce E0025 exactly:

1. The first 2,160 batch-trace entries equal E0025's `actual_update_trace.json`.
2. The raw state at E0025's raw-selected epoch (seed 7: 173, seed 17: 165) equals E0025's `<seed>/raw/checkpoint.pt`, compared with `torch.equal`.
3. The EMA state at epoch 180 equals E0025's `<seed>/candidate/checkpoint.pt`, compared with `torch.equal`.
4. The raw and EMA validation curves for epochs 0–180 equal E0025's archived curves exactly.

**Contrasts.**

- **Primary:** raw candidate − E0023, under the standard rule.
- **Secondary:**
  - raw candidate − E0025 raw: the budget step from 180 to 360 epochs on the identical trajectory, an equal-trajectory truncation control;
  - EMA secondary − E0025 EMA;
  - EMA − raw.
- Matched − shuffled for the primary candidate.

E0023 and both E0025 arms are references only. Never refit them.

## Runner requirements

Copy E0026's runner, launch script and sealer (`0e991c5b…94db`, `9e588d16…8dee`, `51dcbba2…3426`), which already implement the batch-05 fixes. Then make these changes:

- **Remove** the schedule injection entirely. Assert that the optimizer in fit is the unmodified `torch.optim.Adam` with a learning rate of 1e-3 throughout, and record the rate at every update.
- **Keep** altered-target rescoring with its changed-F1 assertion, the frozen-tensor equality assertion and correct E0027 IDs.
- **Replace** hard-coded identity flags with computed ones.
- **Reference arms** are E0023 (incumbent), the E0025 raw arm and the E0025 EMA arm.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0023 incumbent and start:**
  - `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.
  - `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee`, locked 0.56 / 0.8632742138579488.
  - `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`, locked 0.56 / 0.8544828649610281.
- **E0025 truncation references:**
  - `E0025/attempt-01/artifact-manifest.json` `5c60e7a5f0dd5f7a2495f636c5812c8a94c842ce9d345a7640a730dd2a82c68c`.
  - Raw `7/raw/checkpoint.pt` `11bbde9d6df9cc5bf2855a91eccea43340e4fc1c9744898d7b9704aebab78517`, locked 0.53 / 0.8674639714881778.
  - Raw `17/raw/checkpoint.pt` `f54bde9c8b7f93570ff484a087421eb38443eee99bdddf6148e01cee84e444a3`, locked 0.51 / 0.8584504285827279.
  - EMA `7/candidate/checkpoint.pt` `cc65abbd5804987d09b82599546ac137715985a5b3fecc7c0984892d9514fab7`, locked 0.61 / 0.8685897495597601.
  - EMA `17/candidate/checkpoint.pt` `6f1ea1b9a02f21412e5710ad3bd1206ba34cc179551c203981894dd0b575a7ac`, locked 0.57 / 0.8572499481961131.
  - Traces `7/candidate/actual_update_trace.json` `a451ad20576730e0e74dda9ecaa7976eca4487d4030ed67b7e1f5c8dad7d2772` and `17/candidate/actual_update_trace.json` `2196efa48737751398ca98a51fbc5236cd927a9031d21b12ad60a34f246d4b69`.
  - EMA curves `7/candidate/ema_validation_curve.json` `f49154017709eed052c156b3055cf768320ad2d67fa3885bc3b2d679ac06c6ac` and `17/candidate/ema_validation_curve.json` `acfaf5fe823d7d8f8e7e3c6be25de49023e36abbc97627bb8a122fd481f6b5c8`. Locate the raw curves through E0025's manifest.
- **Frozen sources:**
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.** Probe the mount, device, capacity and write/fsync/read-back in the unused `E0027/attempt-01/`. Name the probe file for E0027. Send all outputs, scratch, temporary files and caches there, with `python -B`. Archive the launch bytes, commands, environment and plan hash.
2. **Preflight, then proceed autonomously on success.**
   - Replay E0023 and both E0025 arms at their locked thresholds to 1e-6.
   - Check the frozen tensors.
   - Run the epoch-zero raw and EMA diagnostics, the swap checks, and the encoder perturbation and restore.
3. **Fit.** Run one 360-epoch fit per seed with deterministic CPU and one thread.
   - Before scoring, save the trace, the per-update learning rates, the raw and EMA curves, the fit time, both selected checkpoints and the identity results.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0026's protocol, with the review fixes, for the raw candidate, the EMA secondary, E0023 and both E0025 arms.
   - Report the contrasts above with per-graph seed averaging and a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0023.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches.
   - Seal `artifact-manifest.json` with ID E0027 and read back every artifact.
   - Report as E0026 did, plus the nested identity results, both curve minima and whether each curve was still decreasing at epoch 360.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
