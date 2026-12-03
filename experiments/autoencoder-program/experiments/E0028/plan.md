# E0028 extend the E0027 constant-rate trajectory to 720 epochs

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0028/`. The coordinator owns Git and the ledger.

## Question and the single change

Each doubling of the uninterrupted constant-rate budget from E0023 has helped:

- 60 → 180 epochs: +0.0031005 (EMA selection);
- 180 → 360 epochs: +0.0043403 (raw selection).

Development NLL was still trending down at epoch 360. Does doubling again to 720 epochs improve the E0027 incumbent?

**The single change is the budget.** Rerun E0027's fit exactly:

- the same E0023 start states and seeds;
- one uninterrupted fit with no Adam reset;
- the same order generator, batch size, loss and clip;
- the unmodified `torch.optim.Adam` at a constant 1e-3, observed by the same step-pre-hook;
- the same EMA tracking (decay 0.99).

Set `e0002.EPOCHS = 720`, which gives 8,640 updates.

**Selections:**

- **Primary candidate:** the earliest minimum of raw development NLL over epochs 0–720.
- **Secondary:** the earliest minimum of EMA development NLL.
- Calibrate each on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold.

**Nested identity with E0027.** Epochs 0–360 must reproduce E0027 exactly. Compute every flag, and stop before scoring if any check fails.

1. The first 4,320 batch-trace entries equal E0027's `<seed>/fit/actual_update_trace.json`.
2. The raw state at E0027's raw-selected epoch (seed 7: 340, seed 17: 356) equals E0027's `<seed>/raw/checkpoint.pt` under `torch.equal`.
3. The EMA state at E0027's EMA-selected epoch (seed 7: 357, seed 17: 360) equals E0027's `<seed>/ema/checkpoint.pt` under `torch.equal`.
4. The raw and EMA validation curves and the per-epoch raw-state hashes for epochs 0–360 equal E0027's archived values exactly.

**Contrasts:**

- **Primary:** raw candidate − E0027 raw, the incumbent, under the standard rule. This is also the equal-trajectory budget step, as batch-05 finding 7 requires.
- **Secondary:**
  - EMA − E0027 EMA;
  - EMA − raw;
  - raw candidate − E0023.
- Matched − shuffled for the primary candidate.

E0027 and E0023 are references only. Never refit them.

## Runner requirements

Copy E0027's runner, launch script and sealer (`c0a7098e…fdad`, `a694be21…1731`, `41b86634…a4d7`). Change only:

- the IDs and paths;
- the epoch count;
- the references and arm roles: E0027 raw (incumbent), E0027 EMA and E0023;
- the nested identity targets.

Keep everything else unchanged:

- altered-target rescoring with its changed-F1 assertion;
- frozen-tensor equality on every loaded, selected and scored state;
- computed identity flags;
- the constant-rate assertion over all 8,640 updates;
- correct E0028 IDs.

Archive the exact executed runner bytes as `launch-run_experiment.py`. If a pre-fit fix is needed, archive the failed bytes separately and re-archive the launch copy, so that `launch-run_experiment.py` always equals `launch-runner.sha256`.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0027 incumbent and nested reference:**
  - `E0027/attempt-01/artifact-manifest.json` `3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85`.
  - Raw `7/raw/checkpoint.pt` `f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c`, epoch 340, locked 0.54 / 0.8730546608567238.
  - Raw `17/raw/checkpoint.pt` `1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578`, epoch 356, locked 0.62 / 0.8615403044968843.
  - EMA `7/ema/checkpoint.pt` `17fb9e1fe7effad14f25683e689e688d2a74a4d23624a51cbb2d602f171c2ebb`, epoch 357, locked 0.58 / 0.8721536314114928.
  - EMA `17/ema/checkpoint.pt` `7a688f61f93c75b55fc4f82975831dd9d4335aaac0d1ee03a8a0ab8de07184fb`, epoch 360, locked 0.59 / 0.8604461010545492.
  - Traces `7/fit/actual_update_trace.json` `9516d4b5e4ea9a06de6538d499073bf5266fe51695e0ff645b1b1d0059a946c1` and `17/fit/actual_update_trace.json` `dc7f90b5343711fc91c8b9b6a079cda465b935136b9940079fd1bfe68b5cb2e4`.
  - EMA curves `7/fit/ema_validation_curve.json` `d9aff506b3a1f59bd3084c2c8be50465a09ec8b521d609d71cb82f14b9ad8f35` and `17/fit/ema_validation_curve.json` `e377f2a3f2713e923b80015a4a3ca8d85e7ac826b59dd4fbcc20595d64337d40`.
  - Raw learning curves `7/fit/raw_fit/learning_curve.csv` `5c19f39a0e3b730754339f0402456c72d37edb68b619480f166f4e4f89487fde` and `17/fit/raw_fit/learning_curve.csv` `5b819fdf211be0d15f8eb945a1761cedafc06a77b2d2fba625f923de0ce61d7d`. Use E0027's archived raw curve and raw-hash fields wherever the runner stores them.
- **E0023 start and earlier incumbent:**
  - `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.
  - `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee`, locked 0.56 / 0.8632742138579488.
  - `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`, locked 0.56 / 0.8544828649610281.
- **Frozen sources:**
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.**
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0028/attempt-01/`. Name the probe file for E0028.
   - Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight.** Proceed autonomously on success.
   - Replay E0027 raw, E0027 EMA and E0023 at their locked thresholds to 1e-6.
   - Check the frozen tensors.
   - Run the epoch-zero raw and EMA diagnostics, the swap checks, and the encoder perturbation and restore.
3. **Fit.** Run one 720-epoch fit per seed with deterministic CPU and one thread, about 200 s per seed.
   - Before scoring, save the trace, the per-update learning rates, the raw and EMA curves, the fit time, both selected checkpoints and the identity results.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0027's protocol for the raw candidate, the EMA secondary, E0027 raw, E0027 EMA and E0023.
   - Report the contrasts above, averaging the seed differences within each graph, with a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0027 raw.
5. **Caps and seal.**
   - Stay within 30 minutes and 500 MiB, with no other fits or searches. If the projected fit time would breach the cap, stop before fitting and report.
   - Seal `artifact-manifest.json` with ID E0028 and read back every artifact.
   - Report as E0027 did, plus the nested identity results and both curve minima.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
