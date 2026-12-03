# E0022 continue the standard E0021 candidate

Checkout `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. The launch HEAD is the first commit adding this plan. The worker is a fresh Claude Sonnet 5.5 at low effort. It reads AGENTS_claude.md and guidelines_claude.md first, records this plan's commit and SHA-256 in the attempt, and writes new source only under `experiments/autoencoder-program/experiments/E0022/`. The coordinator owns Git and the ledger.

## Question and arms

Can one more standard block lift the E0021 trajectory past the 0.005 promotion threshold over E0019? E0021 gained +0.0045677 [0.0022849, 0.0069307] over E0019, and its own block added +0.0024517 over the E0020 control. Start from the archived E0021 candidate and fit once per seed for one more standard 60-epoch block.

- **Primary:** new candidate vs untouched E0019, for promotion.
- **Secondary:** new candidate vs untouched E0021 candidate, for the incremental effect.
- **Also report:** E0021 candidate vs E0019, and both planned and retained updates since E0019.

Everything except the starting state is E0021's protocol, which ran under its [plan](../E0021/plan.md) and [amendment](../E0021/amendment.md):

- the complete two-residual E0019 model, with no dropout or auxiliary head;
- the strict load of the full detached cloned start state, including both residual matrices, into unchanged E0002.fit at Adam 0.001;
- eligible NLL plus 0.25 omitted-train-negative NLL;
- the frozen base decoder and global latent;
- the unchanged newest-first free rollout.

Make no other change. Copy E0021's runner, launch script and sealer (`run_experiment.py` `5d5e73a2…fa7d`, `run_attempt.sh` `d0656230…c7e`, `seal.py` `3e56cda0…c58`) into E0022/. Change only:

- the experiment ID and archive paths;
- the starting arm, which is the E0021 candidate;
- the reference arms, which are E0019 and the E0021 candidate;
- the contrast names.

Keep E0019/run_experiment.py (`3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5`) imported unchanged.

## Locked references

All paths are under `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/`.

- **E0021 start and reference:**
  - `E0021/attempt-01/artifact-manifest.json` SHA-256 `ada393e381fd2f8ed6093b4e703b85c473ab70f9efec9bbeff16a983c5e08b8d`.
  - `7/candidate/checkpoint.pt` SHA-256 `f625d25ddcbd167bbdc273f080b3a195543a3efe472f6116a29fa36047f12984`, epoch 48, locked threshold/F1 0.58 / 0.8627259861677885.
  - `17/candidate/checkpoint.pt` SHA-256 `4c4bf63f2720006d9fb07df56f4626a3c4c8c6b8d90ef45b60e0e048c2452d80`, epoch 59, locked threshold/F1 0.57 / 0.8515326129272580.
  - Read epochs from the checkpoints. The traces are `<seed>/candidate/actual_update_trace.json`.
- **E0019 incumbent:**
  - `E0019/attempt-01/artifact-manifest.json` SHA-256 `0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4`.
  - `7/candidate/checkpoint.pt` `a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c`, locked 0.60 / 0.8562337234616280.
  - `17/candidate/checkpoint.pt` `50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a`, locked 0.57 / 0.8488894598558545.
- **Frozen sources and cohort:**
  - B0000 `artifact-manifest.json` `542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036` and `baseline/run.py` `441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a`.
  - Decoder `6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf`, with B0000 `results/<seed>/decoder.yaml`.
  - Split `6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5` and the identical ordered cohort.
  - Read only the original 384 training and 64 development graph payloads from the allowlist. Never touch the pilot test fold or any confirmation data. Read the untracked `analysis/atom_tables/autoencoder/` helpers in place, check their digests and never stage them.

## Ordered execution

1. **Storage and launch record.** In the unused `E0022/attempt-01/`, run the mount, distinct-device, capacity and write/fsync/read-back probe. All outputs, scratch, temporary files and caches go there, with `python -B`. Archive the launch bytes, commands, environment and the plan hash.
2. **Preflight before fitting.**
   - Verify the inherited E0021 candidate states and replay their F1 at the locked thresholds to 1e-6, and do the same for E0019.
   - Exercise the epoch-zero callback against the original per-graph NLL vector and the saved scalar, at float32 rtol 1.3e-6 and atol 1e-5.
   - Perturb an encoder parameter, check that current-code validation differs from stale-code validation, then restore the exact state.
   - Proceed autonomously on success.
3. **Fit.** For each of seeds 7 and 17, run one 60-epoch fit with deterministic PyTorch on CPU, one thread, batch 32, fresh Adam 0.001, clip norm 10 and E0021's standard data order and RNG convention.
   - Select the earliest minimum original eligible development NLL, including epoch 0.
   - Save the actual 720-update trace, fit time and checkpoint before scoring.
   - Repeat the vector and scalar diagnostic on the selected state.
   - Calibrate the threshold on the grid 0.01–0.99 in steps of 0.01, keeping the highest development mean F1 and breaking ties to the lowest threshold.
4. **Score.**
   - Save matched and one-step donor-rotated covers for each seed and arm, with donor `(i−1) mod 64`. Shuffled NLL uses the active code with the recipient's target and mask.
   - Record per-graph F1, precision, recall, exact match, validity, eligible teacher-forced NLL and warm 64-graph timing.
   - Check strict reload, code shape 64×16 float32, the sequential likelihood, free target-substitution invariance and ordered validity.
   - Report candidate − E0019, candidate − E0021 candidate, E0021 candidate − E0019, and matched − shuffled.
   - Average the seed differences within each graph, then resample the 64 graphs 10,000 times with seed 20261202 for 95% percentile intervals.
   - The standard qualifying rule applies: at least +0.005 mean matched free F1 over E0019, both seeds favoring the candidate, a lower interval endpoint above zero, and every correctness guard passing.
5. **Caps and seal.** Stay within 30 minutes and 500 MiB, with no other fits or searches. Seal `artifact-manifest.json` with ID E0022 and read back every size and SHA-256 independently.
   - Return the commands, source changes, checks, scores, selected checkpoints, archive path and digest, and deviations.
   - On failure, stop with the evidence saved and report the issue, the last completed phase and the update count.
   - Routine pre-fit fixes may proceed, with the failed evidence preserved. Ask the coordinator before any replacement fit.
   - Do not stage, commit, push or edit the ledger.
