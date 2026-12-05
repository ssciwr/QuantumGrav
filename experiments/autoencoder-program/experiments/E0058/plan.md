# E0058 constant learning rate 0.002 on E0055's recipe

## Question and control

E0053 doubled the constant Adam rate on E0051's recipe and gained +0.002566 [−0.000277, 0.005389]. Its seeds split (−0.000011 and +0.005143), so it missed E0055's set Q by 1.1 × 10⁻⁵ on seed 7. EMA minus own raw rose to +0.0044, the largest of any sealed record from E0033 onward: the higher rate adds iterate noise that EMA absorbs. The gradient clip at 10 is active on every update, so progress per update scales with the rate.

E0057 then showed that the incumbent's gains come from fitting: the branch lowers both training and development NLL by 6–10 nats, and E0055's F1 curves are still rising. A faster rate may buy more of that progress inside the same budget.

Does a constant Adam rate of 0.002, instead of 0.001, improve free ordered cover-link F1 on E0055's recipe? This is E0058 of the [re-ranked batch 12](../../proposals/batch-11-12.md), the batch-11 review's follow-up 4.

**Control.** E0055's EMA states, the incumbent.

**The single factor.** Adam's learning rate goes from 0.001 to 0.002, constant, in the single group of 25 tensors. Everything else is E0055's recipe:
- the three-pass model, with the third pass on cover neighbors, `cat(incoming@z, outgoing@z)`;
- the first widening block, the global causal-order block and the pair-scorer branch;
- the 6,144-graph pool and its per-seed permutation stream, 1,440 passes of 192 batches of 32;
- duals on even passes, giving each graph 1,440 presentations, 720 per orientation (276,480 × 32 / 6,144 = 1,440);
- no weight decay and clip 10;
- 276,480 updates, a look every 192 updates, 1,441 looks;
- the loss, EMA 0.99, and the scoring rules.

## Primary rule

The EMA-primary amendment applies.

**Candidate.** The EMA state at its earliest EMA development-NLL minimum over all 1,441 looks. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.

**Control.** E0055 EMA:

| Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
| --- | --- | ---: | ---: | ---: |
| 7 | `c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb` | 1435 | 0.54 | 0.9435682 |
| 17 | `5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d` | 1434 | 0.64 | 0.9461759 |

The mean is 0.9448721.

**Registered secondary.** E0058 raw minus E0055 raw at E0055's locked raw values:
- seed 7 at look 1420, cutoff 0.66 (`558c22d43ce54697078ec355d20833c4cdb7b9ad3589d763301d9c9173131c55`);
- seed 17 at look 1371, cutoff 0.52 (`2e6e2adc3cc55ac6bf83fe64efee91b60b826512d44871d7680fbfa0244ff2a6`).

The raw mean is 0.9430187.

**Descriptive.** E0058 EMA minus E0053 EMA is not a valid contrast (different recipe and budget) and is not reported. Report the rate effect here against E0053's at 138,240 updates only as a comparison of two primary contrasts.

## Inputs and ownership

- **Checkout.** The ordinary local QuantumGrav checkout at `/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav` on `autoencoder-audit-fixes`. Record the launch commit and this plan's SHA-256. Create no worktree and switch no branch.
- **Worker.** Claude Sonnet 5.5 at low effort. Reload `AGENTS_claude.md` and `guidelines_claude.md`.
- **Ownership.** The worker owns new source under `experiments/autoencoder-program/experiments/E0058/`. The coordinator owns Git and the ledger. Never stage, move or delete `analysis/`.
- **Reference code.**
  - Build from E0056's `run_experiment.py` (SHA-256 `5082cd6f3eb351decda1bf36899f8b1d49a14057a08100436c8faa1197b697d1`) with its `launch.py`, `seal.py` and `verify_seal.py`. It has E0055's model with the branch, E0055 as the control and the standing additions. Restore the third pass to cover neighbors (E0056's `install_third_local`, which is E0055's third pass), set the rate to 0.002, and set the labels.
  - E0053's runner (`14dac84648de1e6cb77e83fd15d32fd0dda397e2847aefbd78042295b2e2e8e4`) has the rate-change gates: update-1 gradient equality, the step-norm ratio, the gradient-norm and clip logging, and the numerical-failure writer.
  - Generate no data. Keep historical sources and archives read-only.
- **Locked manifests.** Verify these against their recorded digests, together with every manifest E0056's runner consumes:

  | Manifest | SHA-256 |
  | --- | --- |
  | `E0056/attempt-01/artifact-manifest.json` | `af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961` |
  | `E0055/attempt-01/artifact-manifest.json` | `c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827` |
  | `E0053/attempt-01/artifact-manifest.json` | `2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed` |

- **Grid layout.** E0051's, E0052's and E0055's sealed grids are 99 × 64 (cutoffs × graphs); E0056's and E0057's are 64 × 99. Orient by shape when comparing. Save this record's grids as 64 × 99.
- **Run setup.** Deterministic CPU, one thread per seed, with the two seeds as parallel processes. The same 64 development recipients in exact order. Keep the historical test payloads and metrics unread.

## Standing additions

As registered for batch 12, unchanged from E0056:
- the training-subset NLL, raw and EMA, on the first 64 pool rows in original orientation, every 12th look and at the selected looks;
- the resumable end state per seed;
- the resume-equality gate in preflight (192 continuous updates against 96 + 96 with a save and reload), at the new rate.

## Ordered execution and gates

1. **Storage and provenance.**
   - Check the mount: a device distinct from the checkout's, at least 1 GiB free, and the write probe inside `E0058/attempt-01/`.
   - Set every `experiment_id` label to E0058 before the first launch.
   - Scan the copied sources for stale E0056 labels, any `P̄@z` / `F̄@z` third-pass messages in the training path, and any remaining hard-coded 0.001 rate in the training path.
   - Save launch snapshots, hashes, environment and command lines.
   - Preserve every failed launch directory, smoke ones included. Never edit archived files in place; use sidecar files.
   - If this plan is inconsistent or impossible as written, **stop before launch and report to the coordinator.** Do not resolve inconsistencies yourself.
2. **Smoke test.** Run the complete path at a tiny budget in `smoke-test/`. Write `"non_evidential": true` into every smoke output JSON when it is written, or as a sidecar.
3. **Preflight.**
   - **Start identity against E0055,** built with E0055's sealed runner, all bitwise: the model state after construction, the encoder output, the development residual matrix, look-0 raw and EMA NLL, and the global RNG state.
   - **Optimizer.** One Adam group of exactly 25 tensors with `lr` equal to 0.002 and zero weight decay.
   - **Update 1.**
     - The gradients of all 25 tensors at update 1 are bitwise equal to E0055's rebuilt in memory, because the rate does not enter them. Log the pre-clip norm and clip coefficient.
     - The parameters after update 1 differ from E0055's; this divergence is declared.
     - Report each tensor's update-1 step-norm ratio to E0055's; it is expected to be 2 up to float rounding.
   - **Batches.** The batches and orientation of the first 192 updates equal E0055's archived trace.
   - **Inherited checks:** frozen tensors, closure and input gates; perturb-and-restore on all 25 parameters; replay of E0055 raw and EMA at their locked cutoffs within `1e-6`, with grids equal to the archive.
   - **Resume-equality gate,** as above.
   - **Time projection.** E0055's fit took 10,582 s per seed; the rate does not change the cost per update. Project from the smoke and preflight timing; stop and report before the real fit if it exceeds the 11 h 50 min run-stage deadline.
   - Halt on any unresolved gate.
4. **Fit.**
   - Run each seed once, continuously, for 276,480 Adam calls, validating every 192 updates for 1,441 looks.
   - Write every fit output before any post-fit assertion, under launch-specific paths.
   - Watch for numerical instability: log any non-finite loss, gradient or parameter. A non-finite value is a valid failure of the factor. Seal and report it; do not retry.
   - Save the EMA and raw states needed for the selected looks and the resumable end state. Do not save every look.
   - **Post-fit checks:** the full trace and orientation log equal E0055's archive; 1,440 passes, each covering all 6,144 rows once, 720 presentations per orientation; every parameter took 276,480 Adam steps at a constant 0.002 with zero weight decay; the decoder stayed bitwise frozen.
   - **Descriptive outputs,** never used for selection: free F1 at E0055's EMA cutoffs (0.54 and 0.64) every 6th look, for raw and EMA; training loss and development NLL per look; the training-subset NLL; the pre-clip gradient norm and clip coefficient summarized per look (median, maximum, and the count above 10⁴); norms of `branch_out`, `first_glob`, `second_glob`, `second_wide` and the third pass every 12th look.
   - Expect about 3.0 hours.
   - Stay alive until the fit finishes, then complete scoring and sealing yourself. Wait with a blocking foreground loop, not a short-lived monitor.
   - Do not retry a failed fit without a coordinator decision.
5. **Select and score.**
   - Select the primary EMA state at its earliest EMA-NLL minimum and the secondary raw state at its earliest raw-NLL minimum, both over all 1,441 looks. Calibrate each on 0.01–0.99, ties toward the lowest.
   - Score E0055 EMA and raw at their locked cutoffs.
   - Run callback equivalence, free target substitution, cyclic shuffle and cover validity.
   - **Diagnostics** (descriptive, E0051's definitions), on the selected E0058 EMA states: the true-prefix against free-rollout gap, and the error taxonomy with margins.
   - Create every output directory before writing. Save all grids as graphs × cutoffs (64 × 99), and all per-graph rows.
6. **Analyse and seal.**
   - **Primary.** E0058 EMA minus E0055 EMA. Use graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and the seed deltas.
   - **Secondaries:** raw minus E0055 raw (registered); EMA minus own raw; raw matched minus shuffled.
   - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out on the threshold only, with checkpoints fixed, for the primary and the raw secondary, under both conventions (control cutoff re-calibrated, and locked).
   - **Curves and NLL.** Raw and EMA development NLL medians over looks 300–360, 660–720 and 1,320–1,440, against E0055's; training-loss and training-subset NLL medians over the same blocks, with E0056's and E0057's subset NLL for reference; per-seed minima and their looks; F1-curve slopes over looks 960–1,440 and 1,200–1,440.
   - **Caps.** Twelve hours, a run-stage deadline of 11 h 50 min, and 1 GiB.
   - **Seal.** Keep the sealer's stdout outside the manifested set. The sealer checks that every launch directory named in `repair-log.json` exists. Include `base_commit` and `launch_commit` in the manifest. List the checkpoint SHA-256s in the report. Seal, then read back.
   - **Report.** Commands, paths, digests, runtime, bytes, every gate, all contrasts, the diagnostics, deviations, and the first unresolved failure. Send it once and leave no background watchers.

## Counting

Promote only if the primary EMA gain is at least 0.005, both seeds favor the candidate, and the paired interval's lower bound is positive. Promotion resets the count to zero. Any other valid completion, including a numerically unstable fit, raises it from two to three. A non-promoted result with a positive mean and both seeds positive enters E0059's set Q.
