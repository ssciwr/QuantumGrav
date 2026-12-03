# E0029 extend the constant-rate trajectory to 1,440 epochs

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0029/`. The coordinator owns Git and the ledger.

## Question and the single change

The uninterrupted constant-rate trajectory from E0023 keeps improving with budget, but the gains are shrinking:

| Budget step | Primary gain | 95% interval |
| --- | ---: | --- |
| 180 → 360 epochs | +0.0043403 | |
| 360 → 720 epochs | +0.0028404 | [0.0003278, 0.0052829] |

Seed 17's development NLL was still falling near epoch 720. Seed 7 reached its minimum at epoch 610. Does doubling to 1,440 epochs improve the E0027 incumbent by the qualifying margin? This is the last planned step on the budget axis. If it fails, the next experiments move to other factors.

**The single change is the budget.** Rerun E0028's fit exactly:

- the same E0023 start states and seeds;
- one uninterrupted fit with no Adam reset;
- the same order generator, batch size, loss and clip;
- the unmodified `torch.optim.Adam` at a constant 1e-3, observed by the step-pre-hook;
- EMA tracking with decay 0.99.

Set `e0002.EPOCHS = 1440`, which gives 17,280 updates.

**Selections:**

- **Primary candidate:** the earliest minimum of raw development NLL over epochs 0–1,440. This is the registered primary, kept unchanged from batch 05.
- **Secondary:** the earliest minimum of EMA development NLL.
- Calibrate each on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold.

**Nested identity with E0028.** Epochs 0–720 must reproduce E0028 exactly. Compute every flag, and stop before scoring if any check fails.

1. The first 8,640 batch-trace entries equal E0028's `<seed>/fit/actual_update_trace.json`.
2. The raw state at E0028's raw-selected epoch (seed 7: 610, seed 17: 709) equals E0028's `<seed>/raw/checkpoint.pt` under `torch.equal`.
3. The EMA state at E0028's EMA-selected epoch (seed 7: 615, seed 17: 718) equals E0028's `<seed>/ema/checkpoint.pt` under `torch.equal`.
4. The raw and EMA curves and the per-epoch raw-state hashes for epochs 0–720 equal E0028's archived values exactly.

**Contrasts:**

- **Primary:** raw candidate − E0027 raw (the incumbent), under the standard rule.
- **Secondary:**
  - raw candidate − E0028 raw, the equal-trajectory budget step from 720 to 1,440 epochs;
  - EMA − E0028 EMA;
  - EMA − raw;
  - EMA − E0027 raw.
- Matched − shuffled for the primary candidate.

E0027, E0028 and E0023 are references only. Never refit them.

## Runner requirements

Copy E0028's runner, launch script and sealer (`2e001494…0513`, `03f54b77…feb4`, `70190e9e…d9c0`). Change only:

- the IDs and paths;
- the epoch count;
- the references and arm roles: E0027 raw (incumbent), E0028 raw, E0028 EMA and E0023;
- the nested identity targets.

Keep unchanged:

- altered-target rescoring with its changed-F1 assertion;
- frozen-tensor equality everywhere;
- computed identity flags;
- the constant-rate assertion over all 17,280 updates;
- correct E0029 IDs;
- the rule that the launch copy equals the executed runner.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0028 nested reference:**
  - `E0028/attempt-01/artifact-manifest.json` `7bdacd4ba4509454ca80c2447bb1ea9c2b614aa38f1e94c6986fb62698f20449`.
  - Raw `7/raw/checkpoint.pt` `088efe758868746031611493dddfb653aeec886fdf5b3253ea003732a585c85e`, epoch 610, locked 0.45 / 0.8746602507308125.
  - Raw `17/raw/checkpoint.pt` `c2d66e6f14248d78e228fbe6be5e069289761d2c8953bf081f6555db40c6fc78`, epoch 709, locked 0.58 / 0.8656154405325651.
  - EMA `7/ema/checkpoint.pt` `61d4472d5e8742012a9dd18dfb4f10c2e3a035073690ce3296094f8aef99beec`, epoch 615, locked 0.52 / 0.8765562465414405.
  - EMA `17/ema/checkpoint.pt` `68e8e522a6a3ea404d1083434e2a5fb094bdcdc501b523de751a7cfe2bd86884`, epoch 718, locked 0.60 / 0.8661943357437849.
  - Traces `7/fit/actual_update_trace.json` `0d0cddf3733da0bc33eb188c7f37336f30cb6b5ddc3c1ddf4dd81030444cf240` and `17/fit/actual_update_trace.json` `be27c72b33ef27347edc6d8447d0ba880e85f3cd54e21250490cff9338fc7173`.
  - EMA curves `7/fit/ema_validation_curve.json` `e91fd49a09aa0e9cfde2de7545d3338194b3bf0d84d44ff2279951b48bdb2dc5` and `17/fit/ema_validation_curve.json` `e61b934d81f82f952197a87212736af94e36d63a7d362f9ed47ae8375dbdc500`.
  - Raw learning curves `7/fit/raw_fit/learning_curve.csv` `a879776292631d3763e76b1c5266aeffea48176aac0f8bbe4f14dd63d758bbfb` and `17/fit/raw_fit/learning_curve.csv` `00bd5bdbc9ea07100f17085dfca9c6db8ac5ac003437df75f19c3ebdc46dda6b`.
- **E0027 incumbent:**
  - `E0027/attempt-01/artifact-manifest.json` `3cb6f338314fa35b724cb60ccb1772d79162c987ce874cf50f46ecf85e96bd85`.
  - Raw `7/raw/checkpoint.pt` `f68cf61dfa92da3209342075aff56ec604bd83358029510fe5fe33c6418eab7c`, locked 0.54 / 0.8730546608567238.
  - Raw `17/raw/checkpoint.pt` `1005b6081f6106aa37c0b149e77fb8f2613002ac4715b53d942c296d219c5578`, locked 0.62 / 0.8615403044968843.
- **E0023 start:**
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
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0029/attempt-01/`. Name the probe file for E0029.
   - Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight.** Proceed autonomously on success.
   - Replay E0028 raw, E0028 EMA, E0027 raw and E0023 at their locked thresholds to 1e-6.
   - Check the frozen tensors.
   - Run the epoch-zero raw and EMA diagnostics, the swap checks, and the encoder perturbation and restore.
3. **Fit.** Run one 1,440-epoch fit per seed with deterministic CPU and one thread, about 380 s per seed.
   - Before scoring, save the trace, the per-update learning rates, the raw and EMA curves, the fit time, both selected checkpoints and the identity results.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0028's protocol for the raw candidate, the EMA secondary, E0028 raw, E0028 EMA, E0027 raw and E0023.
   - Report the contrasts above, averaging the seed differences within each graph, with a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0027 raw.
5. **Caps and seal.**
   - Stay within 30 minutes and 500 MiB, with no other fits or searches. If the projected time would breach the cap after the first seed, stop and report.
   - Seal `artifact-manifest.json` with ID E0029 and read back every artifact.
   - Report as E0028 did, plus the nested identity results and both curve minima.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
