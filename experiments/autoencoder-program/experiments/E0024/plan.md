# E0024 EMA continuation from the E0023 incumbent

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0024/`. The coordinator owns Git and the ledger.

## Question and arms

E0023 promoted the EMA-selected state of a standard block, but the averaging's own equal-budget gain was +0.0014139 [−0.0002408, 0.0030442]. Does one more block of the same recipe, started from the E0023 incumbent, improve it? On a fresh trajectory, does EMA selection beat raw selection?

**Fit once per seed.** Start from the E0023 EMA-selected checkpoint: strict load and a full detached clone into the complete two-residual model.

- Run one standard 60-epoch block with E0023's code path: fresh Adam 0.001, clip 10, batch 32, and the same loss, data order convention and RNG convention.
- Maintain an EMA of the trainable parameters with decay 0.99, initialized to the start state and updated after each optimizer step. Use E0023's lazy update and in-place swap exactly. The EMA never feeds the optimizer.

**Two selections from the same trajectory.**

- **Candidate (EMA):** the earliest minimum of EMA development NLL, including epoch 0.
- **Equal-budget control (raw):** the earliest minimum of raw development NLL, including epoch 0.

Calibrate each selected state separately on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold. Save both checkpoints before scoring.

**Contrasts.**

- **Primary:** EMA candidate − E0023, for promotion under the standard rule.
- **Secondary:** EMA candidate − raw control (equal budget and trajectory), and raw control − E0023.
- Matched − shuffled for the EMA candidate.

Make no other change.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0023 incumbent and start:**
  - `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.
  - `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee`, EMA epoch 60, locked 0.56 / 0.8632742138579488.
  - `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`, EMA epoch 59, locked 0.56 / 0.8544828649610281.
- **Frozen sources:**
  - E0023's runner `97b0f727ccac38751ec1e33863ac8a8fcf5b8b2d851e7644fcb91d6fc258bcca` is the code base to copy.
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.** Copy E0023's `run_experiment.py`, `run_attempt.sh` and `seal.py`.
   - Change only the IDs and paths, the start and reference (both E0023), and the second selection with its arm. Drop the E0022 identity checks, since there is no prior trajectory to match.
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0024/attempt-01/`. Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight, then proceed autonomously on success.**
   - Replay E0023 at its locked thresholds to 1e-6.
   - The epoch-zero EMA and raw states both equal the start state exactly, and their callback vectors match the original per-graph vector and saved scalar (rtol 1.3e-6, atol 1e-5).
   - The swap restores exactly, and a perturbed EMA changes the evaluation.
   - Run the encoder perturbation and restore.
3. **Fit.** Run one 60-epoch fit per seed with deterministic CPU and one thread.
   - Before scoring, save the update trace, raw and EMA validation curves, fit time and both selected checkpoints.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0023's scoring protocol for the EMA candidate, the raw control and E0023: matched and donor `(i−1) mod 64` covers, per-graph metrics, teacher-forced NLL, timing, validity and the invariance checks.
   - Report the contrasts above with per-graph seed averaging and a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0023.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches.
   - Seal `artifact-manifest.json` with ID E0024 and read back every artifact.
   - Report as E0023 did, including both selected epochs per seed.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
