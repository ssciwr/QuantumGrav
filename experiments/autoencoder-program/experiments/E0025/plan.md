# E0025 extend the E0024 EMA trajectory to 180 epochs

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records the plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0025/`. The coordinator owns Git and the ledger.

## Question and the single change

In E0023 and E0024 the EMA selected the last epoch of its 60-epoch block in three of four seed fits, so averaged development NLL was still decreasing at the boundary. Does a longer uninterrupted block improve the incumbent? E0024's EMA block gained only +0.0009408.

**The single change is the budget.** Rerun E0024's fit from the same E0023 start with everything identical except the epoch count: 180 epochs and 2,160 optimizer updates in one uninterrupted fit, with no Adam reset. Set the epoch count by assigning the imported E0002 module's `EPOCHS` constant in the E0025 runner; never edit E0002's file. The order generator, which is seeded per seed, continues across all 180 epochs. The EMA (decay 0.99, E0024's lazy update and swap) and raw validation run at epoch 0 and after every epoch.

- **Candidate:** the earliest minimum of EMA development NLL over epochs 0–180.
- **Secondary arm:** the earliest minimum of raw development NLL over epochs 0–180.
- Calibrate each separately on the grid 0.01–0.99 in steps of 0.01, keeping the highest mean development F1 and breaking ties to the lowest threshold.

**Nested identity with E0024 (stop before scoring if any check fails).** Epochs 0–60 of this trajectory must reproduce E0024 exactly:

1. The first 720 entries of the update trace equal E0024's `actual_update_trace.json` batches.
2. The raw state at E0024's raw-selected epoch (seed 7: 35, seed 17: 59) equals E0024's `<seed>/raw/checkpoint.pt` tensors.
3. The EMA state at epoch 60 equals E0024's `<seed>/candidate/checkpoint.pt` tensors. Both seeds selected epoch 60.

All comparisons use `torch.equal`.

**Contrasts.**

- **Primary:** EMA candidate − E0023, under the standard rule.
- **Secondary:** EMA candidate − E0024 EMA candidate. E0024's candidate is the 60-epoch truncation of the same trajectory, which gives the budget effect.
- Raw 180-epoch selection − E0023.
- Matched − shuffled for the candidate.

E0023 and E0024 are references only. Never refit them.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0023 incumbent and start:**
  - `E0023/attempt-01/artifact-manifest.json` `1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6`.
  - `7/candidate/checkpoint.pt` `c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee`, locked 0.56 / 0.8632742138579488.
  - `17/candidate/checkpoint.pt` `cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9`, locked 0.56 / 0.8544828649610281.
- **E0024 truncation reference:**
  - `E0024/attempt-01/artifact-manifest.json` `9b1f20176e1b4221402089abbe5b3891523b8101a206f0377869da6af2fc3735`.
  - EMA `7/candidate/checkpoint.pt` `5944c1df23bef390dc7233b5d2bd7abb5b92f6ac7b62157ba5ad18a90efe9115`, locked 0.58 / 0.8640683842822909.
  - EMA `17/candidate/checkpoint.pt` `e8c115ab358a1bba13bd9af41441365503a181cae5c040e50c8d4dcdbf699b1b`, locked 0.55 / 0.8555702911689878.
  - Raw `7/raw/checkpoint.pt` `9d6403e2585e959c92126034432f3617d4f25ce76c10b09bf2cfb6c24e3b2e55` and `17/raw/checkpoint.pt` `4d98c444c1d988a031ba7e67b4b327cb2d4db0c6d08f29da13603126e01c0b4a`.
  - Traces `7/candidate/actual_update_trace.json` `ebd14611974e373f388b00462cf86f483874a0708d0a2c10ad7c9ff60c0020f6` and `17/candidate/actual_update_trace.json` `0a2a0edf709895af0237080c13f2000a238b8bb9f18fdb93423f1d6b42141447`.
- **Frozen sources:**
  - E0024's runner `c092e08fb36e186e21f0f2ba0a86272cda4160358a93977b21c62fc5ad25c402` is the code base to copy.
  - E0019/run_experiment.py `3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`, imported unchanged.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036`, and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
- **Data access:** read only the allowlisted original 384 training and 64 development payloads. Never touch the pilot test fold or any confirmation data.

## Ordered execution

1. **Archive setup.** Copy E0024's `run_experiment.py`, `run_attempt.sh` and `seal.py`.
   - Change only the IDs and paths, the epoch count, the references (E0023 and E0024) and the nested identity checks. Relax E0024's `EPOCHS == 60` assertion to the registered 180 for this run.
   - Probe the mount, device, capacity and write/fsync/read-back in the unused `E0025/attempt-01/`. Send all outputs, scratch, temporary files and caches there, with `python -B`.
   - Archive the launch bytes, commands, environment and plan hash.
2. **Preflight, then proceed autonomously on success.**
   - Replay E0023 and E0024's EMA candidate at their locked thresholds to 1e-6.
   - Run E0024's epoch-zero EMA and raw diagnostics, the swap checks, and the encoder perturbation and restore.
3. **Fit.** Run one 180-epoch fit per seed with deterministic CPU and one thread.
   - Before scoring, save the trace, raw and EMA validation curves, fit time and both selected checkpoints, plus the identity results.
   - Repeat the vector and scalar diagnostic on both selected states.
4. **Score.** Follow E0024's protocol for the candidate, the raw arm, E0023 and E0024's EMA candidate.
   - Report the contrasts above with per-graph seed averaging and a 10,000-resample bootstrap at seed 20261202 over the 64 graphs.
   - The standard qualifying rule applies against E0023.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches.
   - Seal `artifact-manifest.json` with ID E0025 and read back every artifact.
   - Report as E0024 did, plus the identity results and the full EMA curve minimum location.
   - Stop on failure with the evidence saved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
